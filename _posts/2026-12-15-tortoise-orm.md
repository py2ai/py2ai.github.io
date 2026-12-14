---
layout: post
title: "Tortoise ORM Internals: How an Async Python ORM Turns Model Classes into SQL"
description: "A source-level tour of Tortoise ORM: how ModelMeta builds MetaInfo, how QuerySet compiles filter lookups, and how ContextVar connections follow each task."
date: 2026-12-15
header-img: "img/post-bg.jpg"
permalink: /tortoise-orm/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/tortoise-orm/tortoise-tortoise-orm-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Database Access]
keywords: tortoise orm, async python orm, asyncio orm, tortoise orm internals, python database access, queryset, foreign key, many to many, contextvars, sqlite, postgres
author: "PyShine"
---

In an asyncio service the ORM is usually the last blocking thing left. Django-style models are pleasant to declare, but that API is synchronous end to end, so an async handler hops through a thread pool for every read. Tortoise ORM closes that gap: the same declarative model classes, the same filter and create vocabulary, rewritten so every round trip is an await on the loop you already run.

Synchronous intuition still fails here. A QuerySet is not a result set; it is a description of an uncompiled query. Awaiting it is the moment filters resolve into SQL terms, a connection alias is chosen, and a driver cursor executes.

This tour reads tortoise-orm 1.1.9 at the head of the develop branch, with paths and line numbers you can open yourself. Where the code surprises, the surprise is the design: a metaclass that rewrites a field's own base class, and a connection store kept inside a context variable.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/tortoise-orm/tortoise-tortoise-orm-overview-architecture.svg" alt="Tortoise ORM architecture overview" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>Overview: configuration flows into model metadata, metadata indexes field instances, queries are built against that metadata, and only the executor layer touches a driver.</em></p>

Reading the overview from left to right:

- [Tortoise.init, L277](https://github.com/tortoise/tortoise-orm/blob/develop/tortoise/__init__.py#L277) turns a dict of database configs into live clients and an app registry.
- [MetaInfo, L183](https://github.com/tortoise/tortoise-orm/blob/develop/tortoise/models.py#L183) is the metadata every later stage reads: field map, column projection, table object and filter table.
- [Field, L176](https://github.com/tortoise/tortoise-orm/blob/develop/tortoise/fields/base.py#L176) defines two conversions, Python value to database value and back, plus validation.
- [ForeignKeyFieldInstance, L324](https://github.com/tortoise/tortoise-orm/blob/develop/tortoise/fields/relational.py#L324) and [ManyToManyFieldInstance, L402](https://github.com/tortoise/tortoise-orm/blob/develop/tortoise/fields/relational.py#L402) are relation descriptors that also generate reverse accessors.
- [AwaitableQuery._make_query, L363](https://github.com/tortoise/tortoise-orm/blob/develop/tortoise/queryset.py#L363) is the abstract seam where a description becomes a concrete pypika statement.
- [BulkUpdateQuery._make_queries, L2139](https://github.com/tortoise/tortoise-orm/blob/develop/tortoise/queryset.py#L2139) is where batch size changes SQL shape, emitting a CASE expression per chunk.
- [BaseExecutor.execute_insert, L327](https://github.com/tortoise/tortoise-orm/blob/develop/tortoise/backends/base/executor.py#L327) picks between a prepared INSERT and a rebuilt one when database defaults exist.
- [ConnectionHandler, L35](https://github.com/tortoise/tortoise-orm/blob/develop/tortoise/connection.py#L35) stores clients per alias in a context variable, which enables per-task isolation.
- [atomic, L47](https://github.com/tortoise/tortoise-orm/blob/develop/tortoise/transactions.py#L47) is the decorator form of the same context manager, resolving the alias when one is configured.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/tortoise-orm/tortoise-tortoise-orm-architecture.svg" alt="Tortoise ORM detailed module map" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>Detailed map: six clusters, from the runtime facade and metadata layer through the field hierarchy, query construction, executors and the connection store.</em></p>

## From Class Body to Table Metadata

Work starts before any query exists. `ModelMeta.__new__` at line 511 of `models.py` runs with the raw attribute dict of the class body, calls `_search_for_field_attributes`, then `_dispatch_fields` at line 641 to separate field instances from plain attributes and the nested `Meta` object, and `build_meta` at line 697 constructs the metadata.

`MetaInfo` is slotted, and its 39 names read like the framework's table of contents: `fields_map` maps attribute names to field objects, `fields_db_projection` maps attributes to columns, `basetable` caches the pypika table, `fetch_fields` records every relation-typed name. Slots keep metadata out of per-instance dictionaries, so constructing a model object stays cheap and metadata cannot be shadowed by accident.

Registration is incremental. `add_field` at line 271 rejects duplicate names, wires the field back to its model, records the column projection and calls `get_filters_for_field` from `filters.py`. That call is why every declared field silently gains `__gt`, `__in`, `__isnull`, `__range` and `__contains`: operators are registered at class creation, not at query time.

`finalise_fields` at line 330 recomputes the derived sets, including `fetch_fields` as the union of the five relation sets, plus `generated_db_fields` and `db_default_db_columns`. Those two tuples are read much later by the executor, so insert behaviour is effectively decided here.

`Model.describe` at line 1729 returns a fifteen-key dictionary with each field described through its own `describe` method. The same payload backs the schema tooling, and because the annotations are real and `py.typed` ships, [mypy](/mypy/) sees field types rather than `Any`.

## The Field Hierarchy Is a Metaclass Trick

In `fields/data.py` the integer type is declared as `class IntField(Field[T_INT], int)`. That looks impossible until you read `_FieldMeta.__new__` at line 165 of `fields/base.py`: when there is more than one base and the first is `Field`, it builds the class with only that first base and folds the rest into one attribute, `cls.field_type = bases[1] if len(bases) == 2 else reduce(operator.or_, bases[1:])`.

So `IntField` is not an `int` subclass. It is a `Field` subclass advertising `field_type = int`, and the union machinery lets one field span several Python types without multiplying classes.

The conversion pair is small. `to_db_value` at line 370 runs on every write and receives the instance, so a field can consult sibling attributes; `to_python_value` at line 389 runs on every row coming back. Around them, `validate` raises `ValidationError`, `has_db_default` bridges to the `DatabaseDefault` sentinels in `fields/db_defaults.py`, and `get_for_dialect` overlays per-dialect SQL types on the generic ones.

`RelationalField` at line 272 adds what needs two models. `ForeignKeyFieldInstance` stores the target model name, the `to_field` and the `on_delete` action; `ManyToManyFieldInstance` stores the through table plus forward and backward keys, which are the ingredients a join needs. Neither fetches anything. Access happens through `ReverseRelation` at line 41, which is awaitable, iterable, sliceable and filterable, and builds a `QuerySet` only when touched.

## QuerySets That Refuse to Change

`QuerySet` at line 370 of `queryset.py` is slotted with 23 names covering filters, orderings, limits, the prefetch map, the select-related index list and four `select_for_update` flags. Every builder routes through `_clone` at line 424, so `filter(...).order_by(...).limit(10)` produces three objects and mutates none. `filter` and `exclude` both delegate to `_filter_or_exclude` at line 459, with `exclude` flipping the negate flag.

The parent `AwaitableQuery` at line 128 owns resolution. `resolve_filters` at line 160 walks the `Q` trees, expands `related__field` lookups through `get_joins_for_related_field` in `query_utils.py`, and rewrites each field-operator pair into a pypika criterion using the table that `MetaInfo` populated. `resolve_ordering` at line 240 handles `-field` prefixes and validates names.

Then comes the seam. `_make_query` at line 363 raises `NotImplementedError` in the base class, and every concrete query type overrides it. `QuerySet.__await__` at line 1360 picks a connection if none is bound, calls `_make_query`, and hands the parameterised SQL to `_execute` at line 1370, which instantiates the backend executor. `sql` at line 347 offers the same compilation without execution, inlining binds when asked, so tests can assert on generated SQL without a server. Tortoise ships its own [pytest](/pytest/) fixtures for exactly that.

`QuerySet` also carries `_single` and `_raise_does_not_exist`, the two flags that let `get` reuse the list machinery: after `_execute` returns, a single element is unwrapped, an empty list raises `DoesNotExist` when the flag is set, and more than one raises `MultipleObjectsReturned`.

## Where the Rows Actually Come Back

`BaseExecutor.execute_select` at line 110 of `backends/base/executor.py` is where rows stop being rows. It runs `execute_query`, then iterates cursor results. With `select_related`, the flat row is split positionally: `select_related_idx` records the model, column count and attribute path per joined level, and instances are attached with `object.__setattr__`. Without joins it is one call to `Model._init_from_db` at line 831, a constructor that skips `__init__` so no defaults or validators run on data that already came from the database.

The loop has a yield point. `CHUNK_SIZE` is 2000, and every 2000 rows the executor awaits `asyncio.sleep(0)` so a large select does not monopolise the event loop.

Inserts have two shapes. `execute_insert` at line 327 checks `_custom_generated_pk`, then asks `_has_db_default_values` whether any column still holds a `DatabaseDefault` sentinel. If not, it converts values and runs the precompiled `insert_query` with positional parameters from `parameter` at line 220. Otherwise it falls back to `_build_insert_with_defaults` at line 233, which omits those columns, appends a `RETURNING` clause through the `_add_returning_to_insert` hook at line 298, and lets the server fill them in.

Bulk updates are the most SQL-generous path. `_make_queries` chunks the object list with `chunk(objects, batch_size)` from `utils.py`, builds one `CASE WHEN` per field per chunk — casting values to the field's SQL type on PostgreSQL specifically — and emits a single `UPDATE ... WHERE pk IN (...)`. One statement per chunk instead of one per object is a large win, but statement text grows with rows times fields, which is why `batch_size` exists.

Relations never join automatically. `prefetch` is a second phase: `_execute_prefetch_queries` runs after instances are built, and the executor has four handlers — reverse foreign key, reverse one-to-one, many-to-many and direct — each issuing one query per relation level and stitching results into per-instance caches. Each dialect directory under `tortoise/backends` supplies its own executor subclass, schema generator and client, which is why the base classes can stay abstract.

## Connections That Follow the Task

A process-wide connection dictionary is fine until two coroutines interleave. `ConnectionHandler.__init__` at line 42 creates `self._storage_var` as a `contextvars.ContextVar` holding the alias-to-client mapping, and the `_storage` property reads and writes through it, so each task sees its own copy.

`set` at line 195 copies the mapping, installs the replacement client, and calls `self._storage_var.set(storage_copy)`, which returns a token wrapped in a `ConnectionToken` with the previous value. `reset` at line 229 replays `self._storage_var.reset(token._cv_token)` to restore the exact prior state, and refuses a second call by checking `_used`. Transactions rely on this: swap in a transaction-bound client, run the body, restore.

`in_transaction` at line 33 of `transactions.py` wraps `connection._in_transaction()`, and `_get_connection` at line 18 is strict about ambiguity — with several aliases configured and no `connection_name`, it raises `ParamsError` listing the names rather than guessing. `atomic` at line 47 reuses it as a decorator. Because everything leans on asyncio primitives, the event loop is a legitimate lever: running this stack under [uvloop](/uvloop/) changes nothing about the ORM's semantics.

## Honest Limits

Tortoise is not a query planner and does not pretend to be. There is no cost-based join reordering; index hints are yours to supply. Lazy loading applies to relations only — scalar columns are selected or absent.

The async-only API is absolute. Every terminal operation must be awaited, and `run_async` at line 537 of `__init__.py` exists because scripts and notebooks otherwise need their own loop wrapper. Multi-database projects carry a burden: because the resolver refuses to guess, every transaction needs an explicit `connection_name`.

Schema migrations are not this package's headline job the way Django's `migrate` is; the tree carries `tortoise/migrations` with a planner and autodetector, but production workflows tend to drive them through a separate tool. And the `CASE WHEN` bulk update is fast yet not free at high field counts, because the statement grows and the planner sees a long expression list instead of a simple assignment.

None of that undermines the core bet. Metadata is built once at class creation, queries are immutable descriptions, and execution is a narrow dialect-aware layer. That is a small enough surface to hold in your head, which is more than most ORMs can claim.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "Tortoise ORM Internals: How an Async Python ORM Turns Model Classes into SQL",
  "description": "A source-level tour of Tortoise ORM: how ModelMeta builds MetaInfo, how QuerySet compiles filter lookups, and how ContextVar connections follow each task.",
  "datePublished": "2026-12-15",
  "dateModified": "2026-12-15",
  "author": { "@type": "Organization", "name": "PyShine" },
  "publisher": { "@type": "Organization", "name": "PyShine" },
  "mainEntityOfPage": { "@type": "WebPage", "@id": "https://pyshine.com/tortoise-orm/" },
  "about": { "@type": "SoftwareSourceCode", "name": "tortoise-orm", "codeRepository": "https://github.com/tortoise/tortoise-orm", "programmingLanguage": "Python" }
}
</script>
