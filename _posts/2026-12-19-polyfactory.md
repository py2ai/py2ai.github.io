---
layout: post
title: "How polyfactory Generates Fake Test Data From Type Hints: A Source Tour"
description: "A code-level tour of polyfactory: the factory base class, FieldMeta trees, the provider registry, five model adapters and the pytest fixture plugin."
date: 2026-12-19
header-img: "img/post-bg.jpg"
permalink: /polyfactory/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/polyfactory/litestar-org-polyfactory-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Testing]
keywords: polyfactory, fake data, test fixtures, pytest plugin, pydantic, dataclass, msgspec, attrs, TypedDict, mock data generation, python testing
author: "PyShine"
---

Every test suite eventually grows a `fixtures.py` that nobody wants to own. Someone hand-writes a forty-line dictionary, copies it into three modules, and then a new non-nullable column lands on the model while the copy inside `test_order_export` still says `None`. The data is fake, but the maintenance is entirely real, and the failure mode is the worst kind: the test still passes because it never touches the field that changed.

polyfactory takes the opposite position. Your annotations already describe what a valid instance looks like, so the library reads them and produces the values itself. No fixture factory to keep in sync, no sampled JSON checked into the repository, no `# type: ignore` on a dict that was only ever meant to satisfy a signature.

The library began life as `pydantic-factories` and was renamed at 2.0, when the maintainers decided the generator should stop being welded to a single model library. That rename is the whole story of the architecture: one abstract base class now drives dataclasses, `TypedDict`s, Pydantic models, attrs classes, msgspec `Struct`s, and the ODM and [SQLAlchemy](/sqlalchemy/) adapters layered on top of it. This tour follows that machinery through the real source tree.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/polyfactory/litestar-org-polyfactory-overview-architecture.svg" alt="polyfactory overview: package exports feed BaseFactory, which threads a BuildContext through field metadata, the provider registry and the model adapters" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The public surface is thin; almost everything that matters lives inside one abstract class and the metadata tree it walks.</em></p>

Reading the overview from left to right:

- [BaseFactory, L108](https://github.com/litestar-org/polyfactory/blob/main/polyfactory/factories/base.py#L108) — the abstract generic class that owns configuration classvars, subclass registration and every build variant. Its module is 1338 lines long and does nearly all of the work in the library.
- [BuildContext, L102](https://github.com/litestar-org/polyfactory/blob/main/polyfactory/factories/base.py#L102) — a `TypedDict` carrying `seen_models`, the cycle guard, and `provider_maps`, a per-build cache so a nested model does not rebuild its provider table for every field.
- [build, L1234](https://github.com/litestar-org/polyfactory/blob/main/polyfactory/factories/base.py#L1234) — the entry point is literally one expression: `cls.__model__(**cls.process_kwargs(**kwargs))`. `batch` at L1245 wraps it in a list comprehension.
- [get_field_value, L764](https://github.com/litestar-org/polyfactory/blob/main/polyfactory/factories/base.py#L764) — the dispatcher. Examples, `Literal`, `Enum`, unions, constraints, provider lookup, nested models and collections all branch from here in that order.
- [FieldMeta, L68](https://github.com/litestar-org/polyfactory/blob/main/polyfactory/field_meta.py#L68) — a slot-based record of one field: name, annotation, default, constraints, examples and a `children` list for generic arguments.
- [FieldMeta.from_type, L120](https://github.com/litestar-org/polyfactory/blob/main/polyfactory/field_meta.py#L120) — the builder that normalizes an annotation, harvests metadata and recurses into `List[Address]` style children.
- [get_provider_map, L550](https://github.com/litestar-org/polyfactory/blob/main/polyfactory/factories/base.py#L550) — the built-in table mapping types to zero-argument callables, merged from three sources.
- [DataclassFactory, L12](https://github.com/litestar-org/polyfactory/blob/main/polyfactory/factories/dataclass_factory.py#L12) and [ModelFactory, L339](https://github.com/litestar-org/polyfactory/blob/main/polyfactory/factories/pydantic_factory.py#L339) — two of the base factories that `_get_or_create_factory` picks between when a model contains another model.
- [register_fixture, L107](https://github.com/litestar-org/polyfactory/blob/main/polyfactory/pytest_plugin.py#L107) — the pytest integration, a decorator that injects a factory into your test module's globals.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/polyfactory/litestar-org-polyfactory-architecture.svg" alt="polyfactory detail: build loop, field metadata, provider registry, model adapters, value generators, coverage containers and the pytest plugin" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view separates the build loop from the registry: adapters only translate a model into FieldMeta objects, and generators only turn FieldMeta into values.</em></p>

## What the factory actually does with your annotations

`process_kwargs` at L1134 is the loop everything else supports. It walks `get_model_fields()` — one `FieldMeta` per model field — and for each one decides whether to set a value at all. A factory-level attribute named after the field is checked first, which is how the marker types in `fields.py` get their meaning: `Ignore` at L21 means skip, `Require` at L17 raises if the kwarg is missing, `Use` at L25 wraps a callable that is invoked immediately, and `PostGenerated` at L56 is parked in a `generate_post` dictionary.

That dictionary is drained at the very end of `process_kwargs` (L1179), which is why post-generators can see sibling values: `to_value(name, values)` receives the partially built result. The `@post_generated` decorator in `decorators.py` at L10 is a thin descriptor around the same mechanism — it refuses anything that is not a `classmethod`, narrows the callback signature to the model's own fields with `getfullargspec`, and memoizes one `PostGenerated` instance per owning class.

Before any of that, `__init_subclass__` at L214 has already done the validation an ordinary library would defer to runtime errors. It rejects a factory whose minimum collection length exceeds its maximum, calls `_init_model` for non-base factories, appends base factories to the global list, and — critically — seeds the class if `__random_seed__` is defined anywhere in the hierarchy (L237).

## Determinism: seeds, providers and the shared cache

Random data is only useful in a test suite if you can reproduce a failure. `seed_random` at L525 does exactly two things: `cls.__random__ = Random(seed)` and `cls.__faker__.seed_instance(seed)`. Because there is no global state involved, two factory classes can hold different seeds in the same process, and a test that pins a seed only affects its own class.

Value generation itself is a dictionary lookup, not a chain of `isinstance` calls. `get_provider_map` at L550 returns a table whose keys are types and whose values are zero-argument callables: `int` maps to `faker.pyint`, `str` to `faker.pystr`, `bytes` to a partial over `create_random_bytes`, `Decimal` to `faker.pydecimal`, `UUID` to a lambda wrapping `faker.uuid4`, `Path` to the library's own file path, and all six `ipaddress` classes to the corresponding Faker or `ip_address` call. The table ends with `**_providers` and `**_extra_providers`, so `add_provider` at L462 — a one-line write into the class-level `_providers` dict — is genuinely global to every factory that inherits from `BaseFactory`.

`get_field_value` looks the annotation up at L822 and calls the provider if one exists. Only after that does it consider nested models, at L825, which is where `BuildContext` earns its keep: `_get_provider_map_for_build` at L281 memoizes the result inside `build_context["provider_maps"]`, so a deeply nested model pays for the provider table once per factory rather than once per field.

## Five adapters, one FieldMeta tree

Every adapter implements the same two methods: `is_supported_type` and `get_model_fields`. That contract is why `_get_or_create_factory` at L417 can resolve a nested model generically — mapping cache first, then `__base_factory_overrides__` walked through `model.mro()`, then a reversed scan of the registered base factories.

`DataclassFactory` at L27 is the most readable. It iterates `dataclasses.fields`, skips anything with `init=False`, resolves defaults (including `default_factory`, which it calls), and hands each annotation to `FieldMeta.from_type`. The line worth noticing is L36: `get_type_hints(cls.__model__, include_extras=True)` is what keeps `Annotated[int, Ge(0)]` intact through a dataclass, because without `include_extras` the metadata would be stripped before the factory ever saw it.

`TypedDictFactory` at L37 has a different problem: `Required`, `NotRequired` and (on newer `typing_extensions`) `ReadOnly` are wrappers around the annotation. It peels them in a `while` loop at L48 and records `field_name in cls.__model__.__required_keys__` as the `required` flag, which later lets `get_field_value` decide whether a missing key is allowed to become `Null`.

`ModelFactory` at L339 is the largest adapter and the only one that ships two field-metadata paths. On Pydantic v2 it builds `PydanticFieldMeta` through `from_field_info` at L145, merging the declared `FieldInfo` with one derived from the raw annotation; on v1 it goes through `from_model_field` at L202, which has to scrape `ge`, `gt`, `min_length`, `pattern` and eleven other attributes off `outer_type_` by hand (L239). Both branches converge on the same `FieldMeta` subclass, so the rest of the library never learns which Pydantic major version is installed.

The [attrs](/attrs/) adapter resolves forward references with `attrs.resolve_types` at L74 before reading `attrs.fields`, unwraps an `attr.Factory` default to its underlying callable, and uses `field.alias` rather than `field.name` so aliased attributes round-trip. The [msgspec](/msgspec/) adapter detects Structs by the presence of `__struct_fields__` at L46 and adds exactly two providers: `UnsetType` and `msgpack.Ext`, the latter built from a constrained int in `-128..127` and a random byte payload.

## From hand-written fixtures to a type-driven generator

The build path is short enough to state exactly. `build` at L1234 calls `process_kwargs`, which at L1142 pulls `_get_initial_variables`; that helper adds the current model to `seen_models` so a self-referential schema terminates. Each field then passes through `extract_field_build_parameters` at L490, `should_set_field_value`, and `should_use_default_value` at L1049 before any value is generated — the last of those is why a model field with a plain default is not overwritten by random noise.

If the field has a `Literal`, the factory picks from `get_args`; if it is an `EnumMeta`, it picks a member; if it is a union, it picks a child and recurses. Constraints are delegated to `get_constrained_field_value` at L658, which routes to `handle_constrained_int` at L268 of `constrained_numbers.py` — a function that clamps to `ge`/`le`, honours `multiple_of` through a Pydantic-compatible validator, and redraws until the value passes. Collections fall through to `handle_collection_type` at L16 of `complex_types.py`, which zips children pairwise for mappings and returns an empty container immediately if any child type is already in `seen_models`.

Two defaults are worth quoting because they surprise people: `RANDOMIZE_COLLECTION_LENGTH` is `False` and the collection bounds are `0` to `5` in `constants.py` L37. Out of the box you get *one* element per collection, not a random length, which keeps diffs small when a test fails.

The coverage mode is the other half of the design. `coverage` at L1257 swaps `process_kwargs` for `process_kwargs_coverage`, which wraps candidate values in a `CoverageContainer` (L35 of `model_coverage.py`). The container is a cursor with modulo wrap-around, and `next_value` at L52 will not advance its parent until a nested container reports `is_done`. `resolve_kwargs_coverage` at L145 keeps yielding resolved dictionaries until every container is exhausted, so one call enumerates the union members and optional branches the random path would sample only by luck.

## The pytest plugin: 96 lines that end fixture boilerplate

`register_fixture` at L107 is the whole integration. It constructs a `FactoryFixture` (L44), which holds `scope`, `autouse` and an optional name, rejects anything that is not a `BaseFactory` subclass at L66, and then calls `pytest.fixture` with a factory-returning closure. The interesting line is L81: the fixture is written directly into `inspect.stack()[depth][0].f_globals`, so the test module sees a fixture without any `conftest.py` wiring. The name comes from `_get_fixture_name` at L30, which applies two regexes to convert `CamelCase` to `snake_case` — the same pair of patterns the `inflection` library uses.

That means a `PersonFactory` becomes a `person_factory` fixture you can request by name, with Faker and `Random` state scoped exactly like any other pytest fixture. That is a small change with a large effect on how test files read.

## Honest Limits

The provider registry is a dictionary keyed by exact type, not by protocol. A field annotated with a third-party class that happens to implement `__int__` will not receive an integer; it will raise `ParameterException` with a message telling you to call `add_provider`. That error is clear, but the resolution is manual, and every custom type needs either a provider, a factory method on the class, or a `Use` wrapper.

Adapters also inherit the quirks of their model libraries rather than smoothing them over. `AttrsFactory` is deliberately excluded from `_register_builtin_factories` at L1315 — the call is commented out at L1330 with a link to issue 356 — so you must import it explicitly. The Pydantic adapter carries two metadata extractors and a version check, and the v1 branch reaches into private attributes that Pydantic v2 only keeps alive inside `pydantic.v1`. `normalize_type` at L18 exists to translate PEP 695 `type` aliases before anything else runs, which is a reminder that the model libraries are not all on the same annotation footing.

Finally, determinism stops at the class boundary. Two factories seeded with the same integer produce identical data only while their provider maps are identical; adding a provider changes the call sequence and therefore every downstream value. Treat the seed as a debugging aid for a specific factory revision, not as a cross-version contract.

<script type="application/ld+json">
{"@context":"https://schema.org","@type":"TechArticle","headline":"How polyfactory Generates Fake Test Data From Type Hints: A Source Tour","description":"A code-level tour of polyfactory: the factory base class, FieldMeta trees, the provider registry, five model adapters and the pytest fixture plugin.","datePublished":"2026-12-19","dateModified":"2026-12-19","author":{"@type":"Person","name":"PyShine"},"publisher":{"@type":"Organization","name":"PyShine","url":"https://pyshine.com"},"mainEntityOfPage":"https://pyshine.com/polyfactory/"}
</script>
