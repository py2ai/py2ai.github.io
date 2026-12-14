---
layout: post
title: "SQLAlchemy Internals: Session, Core Expression Tree and Pool Explained"
description: "A source tour of SQLAlchemy 2.1.11: Session identity map and unit of work, the Core expression tree, compiler cache, Engine, pool and dialect layers."
date: 2026-12-15
header-img: "img/post-bg.jpg"
permalink: /sqlalchemy/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/sqlalchemy/sqlalchemy-sqlalchemy-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Database Access]
keywords: SQLAlchemy internals, Python ORM, session identity map, unit of work, SQL compiler cache, connection pool, dialect
author: "PyShine"
---

The failure modes of an ORM are quiet ones. A lazily loaded relationship fires one query per row inside a `for` loop, and a page that took tens of milliseconds locally takes seconds under load. A session opened in a request handler is never closed, and a worker starts timing out once it hits the pool limit. An object edited in one code path still shows its old values in another, because it was loaded by a different session and lives in a different identity map.

None of those are bugs in SQLAlchemy, and none of them are fixed by sprinkling `expire_on_commit=False` over the codebase. They are consequences of a layered design that becomes legible once you know where each boundary sits: an ORM layer that owns object identity, state tracking and flush ordering; a Core layer that represents SQL as a tree of Python objects; a compiler that renders that tree into dialect-specific text behind a structural cache; and an engine layer that owns a connection pool plus a dialect object wrapping the DBAPI.

This tour follows a single query from the top down, against the repository at version 2.1.11, which requires Python 3.11 or newer. Every file and line reference below was checked against the tree.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/sqlalchemy/sqlalchemy-sqlalchemy-overview-architecture.svg" alt="SQLAlchemy layered architecture: Session and Query above the ORM interior, Core expression tree, Engine and Pool, and the Dialect contract" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>The five layers a Python query crosses: Session surface, ORM interior, Core expression tree, Engine and Pool, and the Dialect contract.</em></p>

Reading the overview from left to right: user code only ever touches the Session surface, the Session hands a statement down through the ORM's tree and state machinery, Core renders that statement through a compiler, and the engine borrows a pooled DBAPI connection whose behaviour is defined by the dialect.

- **[Session, L1554](https://github.com/sqlalchemy/sqlalchemy/blob/main/lib/sqlalchemy/orm/session.py#L1554)** is the unit-of-work entry point: it owns the identity map, the transaction stack and the flush call.
- **[Query, L165](https://github.com/sqlalchemy/sqlalchemy/blob/main/lib/sqlalchemy/orm/query.py#L165)** is the legacy 1.x facade; it builds a Core `Select` rather than executing anything itself.
- **[Mapper, L169](https://github.com/sqlalchemy/sqlalchemy/blob/main/lib/sqlalchemy/orm/mapper.py#L169)** holds the persistent, column and relationship properties that describe one class-to-table mapping.
- **[UOWTransaction, L156](https://github.com/sqlalchemy/sqlalchemy/blob/main/lib/sqlalchemy/orm/unitofwork.py#L156)** collects flush actions and their dependencies, then sorts them into an executable order.
- **[IdentityMap, L37](https://github.com/sqlalchemy/sqlalchemy/blob/main/lib/sqlalchemy/orm/identity.py#L37)** maps an identity key to an instance so that one row is never represented by two objects in the same session.
- **[Select, L5484](https://github.com/sqlalchemy/sqlalchemy/blob/main/lib/sqlalchemy/sql/selectable.py#L5484)** is the 2.0 construct that a statement is composed from, sharing the same node base as Core.
- **[SQLCompiler, L1149](https://github.com/sqlalchemy/sqlalchemy/blob/main/lib/sqlalchemy/sql/compiler.py#L1149)** walks the tree and emits a SQL string plus an ordered parameter collection.
- **[Connection, L90](https://github.com/sqlalchemy/sqlalchemy/blob/main/lib/sqlalchemy/engine/base.py#L90)** is the per-unit-of-work checkout: it holds one DBAPI connection and a stack of transactions.
- **[QueuePool, L44](https://github.com/sqlalchemy/sqlalchemy/blob/main/lib/sqlalchemy/pool/impl.py#L44)** is the default pool that limits how many real connections exist at once.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/sqlalchemy/sqlalchemy-sqlalchemy-architecture.svg" alt="SQLAlchemy detail map: Query and sessionmaker over Session, InstanceState, IdentityMap and UOWTransaction, the SQL expression classes, compiler and cache, Engine, QueuePool and Dialect" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>The detail map: 33 classes and modules, with the arrows a real flush and a real SELECT take.</em></p>

## The Session Is a Transaction Scope, Not a Connection

The most common misconception is that `Session` wraps a database connection. It does not. A session holds no connection between operations; it borrows one from the engine only when a statement needs to run, and gives it back when the transaction ends. That is why a long-lived session is cheap, and also why a session that is never closed is not the same bug as a leaked connection.

`Session._flush()` at `orm/session.py:4653` makes the design explicit: it reads `self._dirty_states` and returns immediately when nothing is new, dirty or deleted, clearing the identity map's modified set first. Nothing touches the database on a no-op flush. When there is work, it constructs a `UOWTransaction(self)` at line 4659, fires the `before_flush` event, then collects states into the flush context.

The 2.1 line keeps both statement styles alive. `session.execute(select(...))` and `session.query(...)` converge on the same Core objects, but `Query` is retained as a legacy surface that you should not build new code on. For process-wide access, `scoped_session` at `orm/scoping.py:158` wraps a `sessionmaker` in a registry so each thread or task gets its own session instead of sharing one.

Objects from session A being invisible in session B is the design working: identity and transaction scope are session-local.

## Identity, State and the Dirty Diff

Every mapped class gets instrumented descriptors. `InstrumentedAttribute` at `orm/attributes.py:512` intercepts attribute writes, and each write calls `_modified_event` at `orm/state.py:895` on the object's `InstanceState` (line 105). The state keeps a committed snapshot of loaded values, and `_commit_all` at line 996 replaces that snapshot after a successful flush. The dirty set is therefore a dictionary diff, not a flag, which is why reassigning a value back to its original makes an object clean again.

The identity map is subtler than a dict cache. `IdentityMap` at `orm/identity.py:37` keeps `_dict` plus the `_modified` set, and the standard implementation `_WeakInstanceDict` at line 126 stores *states*, resolving `state.obj()` on lookup and raising `KeyError` when the object has been collected. Instances are held weakly, so a row that no live code references quietly falls out of the map instead of pinning memory. That is also the origin of the detached-instance error class: the object exists, but the session no longer knows it.

Rows become objects in one place. `loading.instances()` at `orm/loading.py:82` builds instances and reconciles them against the map through `get_from_identity` at line 460, which returns an existing object if the key is already present. Relationship loading is a separate decision delegated to loader strategies: `_SelectInLoader` at `orm/strategies.py:3007` is registered for `lazy="selectin"` and uses a class-level `_chunksize = 500` at line 3029, so a parent result set is walked in batches of 500 keys rather than one query per parent.

## From Object Graph to Ordered Statements

This is the part worth reading the source for, because the ordering is not incidental. `_flush` hands the work to `UOWTransaction`, whose `_generate_actions` at `orm/unitofwork.py:390` runs presort actions to a fixpoint first: a presort action can register more states, so the loop repeats while any action reports progress. Only then does it look for cycles with `topological.find_cycles` at line 407.

If the mapper dependency graph has cycles, per-mapper actions are split into per-state actions and the dependency edges are rewritten to point at those finer actions, lines 411 to 436. `execute()` at line 442 then sorts everything by `sort_key`, and branches: with cycles it iterates `topological.sort_as_subsets` (line 458) and calls `execute_aggregate`, without cycles it walks `topological.sort` (line 466) and calls each action. The helpers themselves live in `util/topological.py`, where `sort_as_subsets` starts at line 30 and `find_cycles` at line 77.

The actual SQL is built one mapper at a time. `_collect_insert_commands` at `orm/persistence.py:338` groups parameter dictionaries per table, and `_emit_insert_statements` at line 979 hands them to the dialect. For multi-row inserts the compiler uses the `_InsertManyValues` struct at `sql/compiler.py:527`, and `_deliver_insertmanyvalues_batches` at line 5974 splits a single logical INSERT into batches sized to the driver's parameter limits, which is why inserting a thousand rows does not build one thousand-placeholder statement.

## Compiling and Caching the Statement

Core represents SQL as nodes. `ClauseElement` at `sql/elements.py:338` is the base of everything with a `__visit_name__`, `ColumnElement` at line 1288 adds operators and typing, and `BindParameter` at line 2018 is the node a literal is coerced into. Argument handling is table-driven: `sql/coercions.py:351` looks up an implementation by role, and the registry at line 1358 is populated per role and Python type. Callables get special treatment at line 342, becoming a `LambdaElement` (`sql/lambdas.py:154`) that stays unresolved until compilation, which is what keeps `lambda: User.name == name` cache-safe.

Rendering is a visitor walk. `SQLCompiler` at `sql/compiler.py:1149` implements `visit_select` at line 5202 and `visit_bindparam` at line 4031, and post-compile parameter handling happens in `_process_parameters_for_postcompile` at line 2183, the hook that expands "IN" lists and sentinel-based multi-values clauses. Because compilation is expensive, results are cached by a structural key: `HasCacheKey` at `sql/cache_key.py:74` with `CacheKey` at line 275, generated by `_gen_cache_key` at `sql/elements.py:847`. The engine's compiled cache defaults to 500 entries; `create_engine` documents that it grows to 750 and is pruned back to 500 by evicting the 250 least recently used statements (`engine/create.py:487`).

## The Pool, the Fairy and the Dialect Contract

`QueuePool` is not a reinvented event loop. At `pool/impl.py:75` it takes `pool_size=5`, `max_overflow=10` and `timeout=30.0`, and it initialises `self._overflow = 0 - pool_size` at line 136, so the first five checkouts are not counted as overflow. `_do_get` at line 150 asks the queue with a blocking wait capped by the timeout, and `_do_return_conn` at line 141 destroys a connection that cannot be returned because the queue is full. The docstring at lines 48 to 50 notes that this is the default for every engine except SQLite with `:memory:`, and `AsyncAdaptedQueuePool` at line 258 swaps the queue implementation for asyncio.

Each checkout is wrapped in a `_ConnectionFairy` at `pool/base.py:1265`, a proxy that implements `PoolProxiedConnection` (line 1128) and knows how to put its `_ConnectionRecord` (line 648) back. Return is not a plain push: `ConnectionCharacteristic` at `engine/characteristics.py:20` defines reset agents that live in `DefaultDialect.connection_characteristics`, and `IsolationLevelCharacteristic` at line 95 restores the isolation level through `dialect.reset_isolation_level` before the connection goes back into the queue. This is why an unusual isolation level set on a connection can leak into the next checkout when a dialect does not implement the reset.

Execution itself is thin. `Connection._exec_single_context` at `engine/base.py:1872` prepares `setinputsizes` when the dialect reports `SETINPUTSIZES` at line 1883, runs `before_cursor_execute` listeners, then calls the dialect. Failures funnel into `_handle_dbapi_exception` at line 2220, which decides whether the pooled connection must be invalidated. The dialect side is an abstract contract: `Dialect` at `engine/interfaces.py:654` declares `create_connect_args` (line 1403), `do_execute` (line 2418) and `do_ping` (line 2247), `DefaultDialect` at `engine/default.py:261` supplies generic ANSI behaviour, and a backend such as `SQLiteDialect_pysqlite` at `dialects/sqlite/pysqlite.py:652` implements only what differs (see its `create_connect_args` at line 789). Results come back as a `CursorResult` (`engine/cursor.py:1606`) that fetches lazily per row, with metadata in `CursorResultMetaData` at line 156.

The same Session and Core code runs against [SQLite](/sqlite/) in tests, [PostgreSQL](/postgres/) in production, or [MySQL Server](/mysql-server/) behind a legacy service, with the differences absorbed by the dialect.

## Honest Limits

The ORM does not optimise queries for you. Nothing in the layers above decides that a joined load would beat fifty lazy loads; loader strategies and explicit `select()` statements are the tools, and `EXPLAIN` remains the only real authority. Async support is a greenlet bridge over blocking drivers, so a dialect that blocks in C still blocks the event loop's threads, and the caveat that `QueuePool` is not asyncio-compatible is documented right in its class docstring.

Type coverage across exotic column types and vendor quirks is uneven by nature, which is why the dialect package exists at all and why behavioural differences between engine versions show up as subtle result-shape changes rather than loud errors. The identity map is weak by design, so code that keeps a key but drops the object will silently re-fetch it. And 2.1.11 requires Python 3.11 or newer, with Cython speedups built only on CPython, so a pinned old interpreter or a pure-Python install changes performance characteristics without changing semantics.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "SQLAlchemy Internals: Session, Core Expression Tree and Pool Explained",
  "description": "A source tour of SQLAlchemy 2.1.11: Session identity map and unit of work, the Core expression tree, compiler cache, Engine, pool and dialect layers.",
  "datePublished": "2026-12-15",
  "dateModified": "2026-12-15",
  "author": {"@type": "Organization", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/sqlalchemy/"},
  "keywords": "SQLAlchemy internals, Python ORM, session identity map, unit of work, SQL compiler cache, connection pool, dialect"
}
</script>
