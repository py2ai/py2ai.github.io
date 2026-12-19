---
layout: post
title: "factory_boy Internals: Metaclass, Declarations and build vs create"
description: "A source tour of factory_boy: how FactoryMetaClass parses class bodies, how StepBuilder resolves Sequence and SubFactory, and where build and create split."
date: 2026-12-19
header-img: "img/post-bg.jpg"
permalink: /factory-boy/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/factory-boy/factoryboy-factory-boy-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Testing]
keywords: factory_boy internals, FactoryMetaClass, factory declarations, SubFactory, Sequence, DjangoModelFactory, SQLAlchemyModelFactory, test fixtures, create vs build
author: "PyShine"
---

Every test suite eventually grows a folder of helper functions that build model instances. The helpers start honest enough, then someone needs a unique email, someone else needs a related order row, and within a month you have `make_user(...)` with eleven keyword arguments and a boolean flag that means "actually write it to the database". The fixtures rot quietly, because nothing fails until an assertion somewhere else breaks for an unrelated reason.

factory_boy exists to move that pile of helper functions into declarative class bodies. You write a factory class once, list the attributes you care about, and call `UserFactory.create()` or `UserFactory.build()`. The tempting part is that it looks like configuration, when it is really a small interpreter: a metaclass parses your class body, declarations become lazy objects, and a step-based resolver computes values on demand.

That design explains most of the questions people actually ask. Why does `build()` skip my post-generation hook's saves? Why does a `SubFactory` make two rows instead of one? Why is my `Sequence` numbering shared between two unrelated factories? This tour follows the real source tree, the branch the project ships from, and the files that answer those questions.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/factory-boy/factoryboy-factory-boy-overview-architecture.svg" alt="factory_boy overview: package facade, FactoryMetaClass, FactoryOptions, declarations, StepBuilder and ORM adapters" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The overview graph: declarations are collected by the metaclass, then consumed by the step builder at call time.</em></p>

Reading the overview from left to right:

- [FactoryMetaClass, L31](https://github.com/FactoryBoy/factory_boy/blob/master/factory/base.py#L31) — the metaclass that runs on every factory class definition and routes `Factory(...)` calls to a strategy.
- [FactoryOptions, L140](https://github.com/FactoryBoy/factory_boy/blob/master/factory/base.py#L140) — the object that actually stores `Meta` values, base declarations, parameters and two declaration sets.
- [BaseDeclaration, L13](https://github.com/FactoryBoy/factory_boy/blob/master/factory/declarations.py#L13) — the base class for every lazy value; its `FACTORY_BUILDER_PHASE` decides whether it runs before or after instantiation.
- [Sequence, L276](https://github.com/FactoryBoy/factory_boy/blob/master/factory/declarations.py#L276) — a declaration that receives the integer sequence of the current step.
- [SubFactory, L419](https://github.com/FactoryBoy/factory_boy/blob/master/factory/declarations.py#L419) — a declaration that recurses into another factory through `step.recurse`.
- [StepBuilder, L234](https://github.com/FactoryBoy/factory_boy/blob/master/factory/builder.py#L234) — one builder per instantiation request; it merges overrides, picks a sequence and drives the build.
- [Resolver, L303](https://github.com/FactoryBoy/factory_boy/blob/master/factory/builder.py#L303) — a write-protected namespace that computes attribute values lazily and detects cycles.
- [DjangoModelFactory, L76](https://github.com/FactoryBoy/factory_boy/blob/master/factory/django.py#L76) and [SQLAlchemyModelFactory, L46](https://github.com/FactoryBoy/factory_boy/blob/master/factory/alchemy.py#L46) — the two adapters where persistence actually happens.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/factory-boy/factoryboy-factory-boy-architecture.svg" alt="factory_boy detailed architecture: declarations, resolution engine, value sources and framework adapters with file paths and line references" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail graph adds the declaration family, the value sources and the line-level entry points used below.</em></p>

## The metaclass turns a class body into plain data

A factory class is never instantiated the normal way. `FactoryMetaClass.__new__` pops `Meta` and `Params` out of the class attributes, creates the class, and then hands the leftovers to `FactoryOptions.contribute_to_class` (base.py, L206). That method does three things worth knowing about.

First it fills the options: `_build_default_options` returns a list of `OptionDefault` records for `model`, `abstract`, `strategy`, `inline_args`, `exclude` and `rename`. Each record knows whether it inherits from a parent factory and can carry a checker callable — that is where an unknown `class Meta` attribute becomes a `TypeError` instead of a silent typo.

Second it walks the inheritance chain. The loop over `reversed(self.factory.__mro__[1:])` copies `base_declarations` and `parameters` from every parent that has a `_meta`, so a subclass extends its parent's declarations instead of replacing them. Then `vars(self.factory)` is scanned, and `_is_declaration` accepts anything with a `FACTORY_BUILDER_PHASE` plus any public name that is not a `classmethod` or `staticmethod`.

Third it splits the merged mapping into `pre_declarations` and `post_declarations` by calling `parse_declarations` (builder.py, L145). That single split is why a scalar override passed at call time can be reinterpreted as deep context for a post-generation hook.

## Declarations are lazy objects, not values

Nothing in the class body is evaluated at import time. `LazyAttribute` stores a function and calls it with the resolver; `Sequence` stores a function and calls it with `int(step.sequence)`; `SubFactory` stores a `_FactoryWrapper` that only imports a dotted factory path on first use. Every one of them converges on two methods: `evaluate_pre` for the attribute phase and `evaluate_post` for the post-instantiation phase.

The escape hatches live in the same module. `Transformer` sets `CAPTURE_OVERRIDES = True` so a call-time value is routed into its `overrides` dict under the empty key rather than replacing the declaration; that is what makes `factory.django.Password` hash a password you passed explicitly. `Trait` implements `as_declarations` and `get_revdeps`, letting `Params` group overrides behind a flag and letting the options object detect cyclic parameter dependencies with a reverse-dependency walk.

`Maybe` is the clearest example of the two-phase split. It has both `evaluate_pre` and `evaluate_post`, because a decider can be a plain boolean or something that needs the instance to exist first.

## One StepBuilder per instance, one Resolver per step

`BaseFactory._generate` (base.py, L454) refuses to run on an abstract factory, then constructs `builder.StepBuilder(cls._meta, params, strategy)` and calls `build()`. `StepBuilder.build` is short and worth reading in full: it re-parses the extras, decides the sequence (forced, explicit `__sequence`, or taken from `next_sequence`), creates a `BuildStep`, resolves the pre declarations into `step.attributes`, calls `prepare_arguments`, then `instantiate`.

The sequencing deserves attention. `FactoryOptions._initialize_counter` keeps a single `_Counter` object shared along an inheritance chain, and `_get_counter_reference` walks up to the top-level factory that actually owns a model class. Two subclasses of one abstract base therefore continue one numbering rather than restarting, which is the behaviour people either rely on or file a bug about.

`prepare_arguments` is where the four documented features are implemented in order: the `_adjust_kwargs` hook, removal of `exclude`d fields and `SKIP` sentinels, the `rename` mapping, and `inline_args` popped positionally out of the kwargs dict.

The last step is the interesting one for mocking. `instantiate` dispatches on the strategy: `_build` for build, `_create` for create, and for stub it returns a bare `StubObject` with attributes set on it, never touching your model class at all. Stub is the cheapest way to get a fake instance with the right attribute shape in a unit test.

## From a class statement to a saved row

Following one `UserFactory.create()` end to end, the exact call order in the source is:

1. `FactoryMetaClass.__call__` (base.py, L34) inspects `cls._meta.strategy` and forwards to `create`, `build` or `stub`; an unknown value raises `errors.UnknownStrategy`.
2. `BaseFactory.create` calls `_generate(enums.CREATE_STRATEGY, kwargs)`.
3. `StepBuilder.build` calls `parse_declarations` with the extras and the stored pre/post sets, then `BuildStep.resolve`.
4. `Resolver.__getattr__` (builder.py, L338) pops a value from the declarations, checks the pending list for cycles, and only evaluates declarations whose builder phase is attribute resolution.
5. `FactoryOptions.instantiate` (base.py, L314) calls `_create`, which in the base factory is literally `model_class(*args, **kwargs)`.
6. The post loop iterates `post.sorted()` and calls `evaluate_post` on each declaration — `PostGenerationDeclaration.evaluate_post` at declarations.py, L645.
7. `use_postgeneration_results` forwards to `_after_postgeneration` (base.py, L471), a no-op hook on the base class.

The size of the codebase makes the shape concrete: `declarations.py` is 806 lines and `base.py` is 746, while the whole `factory` package is 2454 lines across fifteen modules including `py.typed`. The bestiary of 17 declarations is re-exported from `factory/__init__.py`, and the optional adapters are imported inside `try` blocks so a project without Django never pays for the import.

There is a second entry point that skips the class statement entirely. `factory.helpers.make_factory` calls the metaclass by hand — `type(base.Factory).__new__(type(base.Factory), factory_name, (base_class,), kwargs)` — so `factory.build(SomeModel, name="x")` builds a throwaway factory class, uses it once, and discards it. That is the whole implementation of `factory.build`, `factory.create` and their batch variants: ten thin wrappers around `make_factory`.

Typing is part of the public surface here rather than an afterthought. `BaseFactory` is generic over the model type, `build` and `create` are annotated with `-> T`, and the package ships a `py.typed` marker, so a checker sees `UserFactory.create()` as a `User` rather than `Any`. If strict annotation discipline is what you are after, the [mypy source tour](/mypy/) shows what the checker does with those annotations downstream.

## Where Django, SQLAlchemy and MongoEngine diverge

The adapters only override the tail of that sequence, which is why the core stays small.

`DjangoModelFactory` adds three `Meta` options via `DjangoOptions`: `django_get_or_create`, `database` and `skip_postgeneration_save`. Its `_create` (django.py, L169) resolves the manager through `objects` or `_default_manager`, applies `.using()` when a database alias is set, and either calls `get_or_create` or `manager.create`. When `get_or_create` raises `IntegrityError`, `_original_params`, stashed in `_generate`, is reused to look the row up instead of failing. The manager, the queryset and the `using()` routing all come from the ORM itself, which the [Django source tour](/django/) walks through in detail.

`SQLAlchemyModelFactory` has no manager. `_create` (alchemy.py, L104) builds the session from `sqlalchemy_session` or `sqlalchemy_session_factory`, and `_save` (alchemy.py, L119) adds the object then either flushes or commits depending on the literal strings `flush` and `commit` — those two values are validated at class definition time by a checker on the option. Building without a session raises `RuntimeError`, which is exactly the failure people hit when they forget `sqlalchemy_session_persistence`. Because `_save` only calls `session.add` and then a single flush, identity mapping and autoflush behaviour are entirely the ORM's business — the [SQLAlchemy source tour](/sqlalchemy/) is the right place to read about that.

`MongoEngineFactory._create` (mongoengine.py, L21) is four lines: instantiate, and save only if `instance._is_document`. That guard exists because mongoengine returns plain field objects for embedded documents.

The value sources follow the same pattern. `factory.Faker` caches one `faker.Faker` per locale in `_FAKER_REGISTRY` and calls `subfaker.format(provider, **extra)`. The fuzzy declarations in `fuzzy.py` all share module-level randomness from `factory/random.py`, and `FuzzyDate` warns when an open-ended range meets a seeded random state, because the result then depends on the wall clock.

## Honest Limits

The design is deliberately static. Declarations are collected at class creation, so mutating a factory's declarations at runtime works only through the supported `Params` and `Trait` machinery; reaching into `_meta.base_declarations` directly is unsupported and unsynchronised. The underscore-and-double-underscore routing (`field__subfield`) is elegant but surprising the first time a call-time scalar silently becomes context for a post-generation hook.

Sequences are process-global counters, not database sequences. Any test that asserts on a specific generated id will pass alone and fail in a full run, and a shared counter across an inheritance chain means reordering tests can change values. `reset_sequence` guards against resetting a descendant without `force=True`, but it cannot protect you from calling it in the wrong fixture.

Post-generation hooks in `DjangoModelFactory` still re-save the instance, and the source emits a `DeprecationWarning` saying so at django.py, L179. Treat that as a real deadline, because the next major release drops the extra save and any hook that relies on it will need its own save call.

Finally, the adapters stay thin on purpose, so anything an ORM does implicitly — Django's `pre_save` signals, SQLAlchemy's flush ordering, mongoengine reference dereferencing — happens behind factory_boy's back. `factory.django.mute_signals` exists precisely because that implicit layer sometimes fires during fixture setup, and it swaps the receiver list on each signal rather than disconnecting handlers one by one.

The honest summary: read `builder.py` and `declarations.py` once, and the rest of the library becomes predictable. The adapters are thin by design, and the surprising behaviours are all consequences of two decisions made early — parse at class creation, resolve lazily at call time.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "factory_boy Internals: Metaclass, Declarations and build vs create",
  "description": "A source tour of factory_boy: how FactoryMetaClass parses class bodies, how StepBuilder resolves Sequence and SubFactory, and where build and create split.",
  "datePublished": "2026-12-19",
  "dateModified": "2026-12-19",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "mainEntityOfPage": "https://pyshine.com/factory-boy/",
  "about": "factory_boy internals architecture"
}
</script>
