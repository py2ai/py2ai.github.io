---
layout: post
title: "encode/databases Internals: Async Connections, Transactions and Backends"
description: "A source tour of encode/databases 0.9.0: task-local connections, savepoint transactions, numbered placeholders and the Postgres, SQLite and MySQL backends."
date: 2026-12-15
header-img: "img/post-bg.jpg"
permalink: /databases/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/databases/encode-databases-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Database Access]
keywords: encode databases, async database Python, FastAPI database pool, asyncpg connection, savepoint transaction, aiosqlite, aiomysql, SQLAlchemy Core
author: "PyShine"
---

The first symptom is rarely an exception that names the library you installed. It is a request handler that passes every test and then fails under load with `InterfaceError: cannot perform operation: another operation is in progress`, thrown out of the driver. A second, quieter bug looks like data loss, when a fixture written by one test shows up in the next run. A third looks like a transaction that never rolls back.

All three come from the same place: two coroutines reaching one connection, or a scope closed by the wrong task. `encode/databases` is small enough to read in one sitting, and its design is an answer to exactly that failure. It keeps one object per process, one connection per asyncio task, a reference count so nesting does not re-acquire, three locks so statements and transactions cannot interleave badly, and a four-class contract that each driver implements on its own.

This tour follows version 0.9.0, whose only mandatory dependency is `sqlalchemy>=2.0.7`, which supports Python 3.8 and newer through driver extras, and which registers exactly six URL schemes. Every file, symbol and line below was checked against the tree.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/databases/encode-databases-overview-architecture.svg" alt="encode/databases overview: the Database object and DatabaseURL parser, the per-task Connection and Transaction scope, the DatabaseBackend and ConnectionBackend contract, and the Postgres, SQLite and MySQL backends over their async drivers" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>The macro view: application code holds a Database, the Database hands each asyncio task a Connection, transactions ride on that connection, and every statement ends in one of five backends talking to a third-party driver.</em></p>

Reading the overview from left to right: your code touches only the `Database` and `DatabaseURL` objects, the `Database` resolves a backend class from the URL scheme, each task gets its own `Connection`, that connection binds values and forwards work to a `ConnectionBackend`, and the backends turn driver rows into one shared `Record`.

- **[Database, L44](https://github.com/encode/databases/blob/master/databases/core.py#L44)** is the public entry point, holding the URL, the backend instance and a weak map from task to connection.
- **[Connection, L245](https://github.com/encode/databases/blob/master/databases/core.py#L245)** is the per-task proxy: a counter, `_connection_lock`, `_transaction_lock` and `_query_lock`, all created in `__init__`.
- **[_connection_map, L54](https://github.com/encode/databases/blob/master/databases/core.py#L54)** is the `WeakKeyDictionary` keyed by the running `asyncio.Task`, so a connection never crosses a task boundary.
- **[Transaction, L367](https://github.com/encode/databases/blob/master/databases/core.py#L367)** is one object usable as `async with`, as `await` and as a decorator, all landing in the same start, commit and rollback.
- **[_ACTIVE_TRANSACTIONS, L39](https://github.com/encode/databases/blob/master/databases/core.py#L39)** keeps each scope's driver handle in a context variable instead of on the instance, which is what makes a shared decorator safe.
- **[_build_query, L351](https://github.com/encode/databases/blob/master/databases/core.py#L351)** turns a plain string into a SQLAlchemy `text()` clause and binds the values dict onto it.
- **[ConnectionBackend, L18](https://github.com/encode/databases/blob/master/databases/interfaces.py#L18)** is the whole driver contract: `fetch_all`, `fetch_one`, `fetch_val`, `execute`, `execute_many`, `iterate`, `transaction` and `raw_connection`.
- **[PostgresConnection._compile, L164](https://github.com/encode/databases/blob/master/databases/backends/postgres.py#L164)** compiles against a psycopg dialect and rewrites pyformat placeholders into `$1`, `$2` for asyncpg.
- **[create_column_maps, L105](https://github.com/encode/databases/blob/master/databases/backends/common/records.py#L105)** builds the three lookup dicts that let a `Record` be read by name, by index or by `Column` object.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/databases/encode-databases-architecture.svg" alt="encode/databases detail map: Database, DatabaseURL, force_rollback and the backend importer, the Connection with its task map, query lock and transaction stack, the Transaction and its context variable, the four contract classes, the Postgres, aiopg, SQLite, MySQL and asyncmy backends with their compile and transaction classes, and the Record, Row and column maps" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>The detail map: 33 classes and modules across five groups, with the arrows a real request and a real rollback take.</em></p>

## One Object, One Connection per Task

`Database.__init__` at `core.py:56` wraps the URL, stores keyword options, asserts the imported class is a `DatabaseBackend` subclass at line 72, and instantiates it at line 73. Backend selection happens in `_get_backend` at line 239, and the expression deserves a second look: `SUPPORTED_BACKENDS.get(self.url.scheme, SUPPORTED_BACKENDS[self.url.dialect])`. The table at lines 45 to 52 holds six entries, so `postgresql://` resolves directly while `postgresql+asyncpg://` misses and falls back to the dialect half of the scheme.

Connections are per task, not per database. `_connection_map` at line 54 is a `WeakKeyDictionary` keyed by `asyncio.current_task()`, and the property pair at lines 87 to 102 pops or stores the entry. One `Database` serves an entire ASGI app, and two handlers in two tasks must never see the same driver connection. There is a consequence: `_current_task` at line 81 raises `RuntimeError` when no task is running, so calling `fetch_all` from a plain thread cannot work.

The `Connection` is reference counted. `__aenter__` at line 259 takes `_connection_lock`, increments `_connection_counter`, and calls the backend's `acquire` only when the counter hits one; `__aexit__` at line 270 decrements and releases at zero, clearing the task entry. Nesting `async with database.connection()` twice in one task therefore acquires once, which is what lets a transaction and an explicit connection block coexist against a pool of size one.

## Nested Scopes Become Savepoints

`Transaction.start` at line 448 decides the nesting model. It asks the connection for a driver transaction, computes `is_root = not self._connection._transaction_stack` under `_transaction_lock`, enters the connection, starts the driver transaction with that flag plus extra options, and appends itself to the stack. `__aexit__` at line 416 rolls back when an exception is present or `force_rollback` is set, and commits otherwise; `commit` and `rollback` assert the closing scope is the top of the stack, so unbalanced blocks fail loudly instead of committing out of order.

On SQLite the flag becomes literal SQL: a root scope sends `BEGIN` at `sqlite.py:230`, a nested one sends `SAVEPOINT STARLETTE_SAVEPOINT_<uuid>` at line 235, and commit or rollback sends `RELEASE SAVEPOINT` or `ROLLBACK TO SAVEPOINT` at lines 246 and 257. MySQL mirrors it with `begin()`, `commit()` and `rollback()` at `mysql.py:261` plus the same savepoint name at line 264. Postgres is the exception: `PostgresTransaction.start` at `postgres.py:205` accepts `is_root` and ignores it, because asyncpg's transaction object already nests with savepoints.

The driver handle lives in `_ACTIVE_TRANSACTIONS` at `core.py:39`, a context variable holding a weak map from `Transaction` to `TransactionBackend`. That placement makes sense once you see the decorator at line 436: one `Transaction` can wrap a function running in many tasks at once, so per-instance state would be shared, while a context variable is copied per task. The test helper follows the same logic - with `force_rollback=True`, `connect` at line 118 builds one global connection and one global transaction, and `connection()` at line 216 hands it to every task.

## The Contract Is Four Classes

`interfaces.py` is 78 lines and holds the entire contract: `DatabaseBackend` at line 7 with `connect`, `disconnect` and `connection`; `ConnectionBackend` at line 18 with the eight query methods; `TransactionBackend` at line 59 with `start`, `commit` and `rollback`; and `Record` at line 72, a `Sequence` promising only `_mapping` and item access. One default is real rather than abstract: `fetch_val` at line 31 calls `fetch_one` and indexes the result.

Backends bend the contract where the driver demands it. Postgres overrides `fetch_val` at `postgres.py:123` to avoid asyncpg's `fetchval`, which leaves JSON as a string instead of a decoded object. MySQL turns autocommit on at `mysql.py:75`, defaults the port to 3306 at line 71, and falls back to `getpass.getuser()` at line 72. SQLite breaks the shape hardest: `SQLitePool.acquire` at `sqlite.py:61` opens a new `aiosqlite.connect(..., isolation_level=None)` per checkout and `release` at line 68 closes it, so there is no pool in the usual sense; a single `sqlite3` handle survives in `_memref` at line 57 only to keep a cached in-memory database alive.

That difference is not academic. A Postgres `Database` with `min_size` and `max_size` keeps warm sockets, while a SQLite one pays connection setup per checkout. It is the same API over two cost models, which is also true of an async client like [Redis](/redis/), where pooling and reconnection policy are library decisions rather than protocol ones.

## From ClauseElement to Dollar-Numbered Args

Everything funnels through `Connection._build_query` at `core.py:350`: a string becomes `text(query)` and, when values are supplied, `query.bindparams(**values)`; a SQLAlchemy expression receives `.values(**values)` instead. From there each backend compiles, and they diverge.

Postgres compiles with `compile_kwargs={"render_postcompile": True}` at `postgres.py:165`, sorts `compiled.params.items()` so parameter order is deterministic, maps each name to a numbered placeholder, and applies `compiled.string % mapping` at line 175. The dialect was built with `paramstyle="pyformat"` at line 32, so `%(name)s` placeholders become `$1`, `$2` in the order asyncpg expects, with arguments run through `_bind_processors` at line 178. `DDLElement` statements skip the rewrite and execute as written.

SQLite does the arithmetic and throws it away. `SQLiteConnection._compile` at `sqlite.py:167` builds the same numbered mapping at line 197, uses it only for the log message at line 206, and returns `compiled.string` at line 210 - the original qmark statement - with arguments ordered by `compiled.positiontup` at line 181. MySQL returns `compiled.string` with a dict from `construct_params()` at `mysql.py:213`, because aiomysql speaks pyformat. So one `fetch_all` becomes numbered placeholders on Postgres, question marks on SQLite and named placeholders on MySQL, and only the Postgres file rewrites the text.

Return values diverge too. Postgres `execute` returns whatever `fetchval` gives at line 141, so `INSERT ... RETURNING id` needs no special casing. SQLite and MySQL return `lastrowid` when non-zero and `rowcount` otherwise, at `sqlite.py:136` and `mysql.py:162`. `execute_many` is a loop everywhere: Postgres compiles per row at `postgres.py:148` because asyncpg prepares statements, so the loop reuses one prepared statement rather than building a multi-row insert.

## Records, Rows and Lazy Type Processors

Rows arrive as `Record` objects with six fixed slots at `records.py:18`: the driver row, result columns, dialect and three column maps. `__getitem__` at line 53 picks a strategy - no column map indexes the row directly, a `Column` uses the full map, an integer the index map, a string the name map - then applies `datatype._cached_result_processor(self._dialect, None)`, but only when the dialect name sits in `DIALECT_EXCLUDE`, which is `{"postgresql"}` at line 14. asyncpg returns typed values that still need processors; the cursor-based drivers already ran theirs through `CursorResultMetaData`.

`create_column_maps` at line 105 walks `result_columns` once and records each column by identifier, by index and by `str(column)`; lines 132 to 135 handle a SQLAlchemy 2.0 change where a `_CompileLabel` in the first position moves the key to the third. Non-asyncpg backends feed SQLAlchemy their cursor description - `CursorResultMetaData(context, cursor.description)` at `sqlite.py:100` and `mysql.py:120` - and hand raw rows to the local `Row` at line 85, which resolves a name to an index before delegating. That is why `row["name"]` and `record["name"]` both work but travel different code.

## Honest Limits

SQLite has no connection pool: every checkout opens a file handle and every release closes it, so a request-heavy workload spends real time in `sqlite3.connect`. Iteration holds a transaction open, since `Connection.iterate` at `core.py:327` wraps the generator in `async with self.transaction()`, which is correct for consistency but keeps a write lock on SQLite and MySQL while a slow consumer reads. And `execute_many` is a Python loop on all five backends, so bulk loading never matches a native COPY or a batched executemany.

Registration is explicit: only six schemes exist in `SUPPORTED_BACKENDS`, so a new driver means editing that table. Type conversion at the `Record` layer applies to Postgres only, so a custom type on MySQL has to be handled at the SQLAlchemy type level. And the library is asyncio-specific - `asyncio.current_task`, `asyncio.Lock`, task-keyed weak maps - so it will not run under [trio](/trio/) unless an adapter such as [anyio](/anyio/) supplies the asyncio objects it expects.

Finally, the version story. 0.9.0 shipped in February 2024 and is still the current release. The weak map that makes per-task connections safe also means a `Connection` cannot be parked in a global for later use; it belongs to the task that created it.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "encode/databases Internals: Async Connections, Transactions and Backends",
  "description": "A source tour of encode/databases 0.9.0: task-local connections, savepoint transactions, numbered placeholders and the Postgres, SQLite and MySQL backends.",
  "datePublished": "2026-12-15",
  "dateModified": "2026-12-15",
  "author": {"@type": "Organization", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/databases/"},
  "keywords": "encode databases, async database Python, FastAPI database pool, asyncpg connection, savepoint transaction, aiosqlite, aiomysql, SQLAlchemy Core"
}
</script>
