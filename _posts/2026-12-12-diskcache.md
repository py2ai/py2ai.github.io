---
layout: post
title: "DiskCache Source Tour: How Python's SQLite-Backed Disk Cache Works"
description: "Inside python-diskcache: the Cache class, Settings pragmas, sharded .val files, pickle row encoding, and how cull, expire and FanoutCache keep writes fast."
date: 2026-12-12
header-img: "img/post-bg.jpg"
permalink: /diskcache/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/diskcache/grantjenks-diskcache-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Caching]
keywords: diskcache, python disk cache, sqlite cache, grantjenks, fanout cache, persistent deque, cache eviction, pickle serialization
author: "PyShine"
---

You have probably done this dance already. A function takes 900 milliseconds, so you wrap it in `functools.lru_cache` and watch the memory graph climb. You move it to [Redis](/redis/) and now you own a daemon, a socket hop, and a serialization boundary for bytes that only this single process will ever read. You try a file-based cache and a thousand entries suddenly cost sixty milliseconds per write because the backend rescans a directory on every store.

`python-diskcache` takes the fourth position: keep the data in one SQLite database and spill large values to files on the same disk, in pure Python, with no server process and no C compiler. Grant Jenks wrote it as a direct answer to Django's file-based cache backend, which the README calls essentially broken: random culling, and directory scans that slow down linearly as the cache grows. It ships as `diskcache` 5.6.3 under Apache 2.0, exporting a dict-like `Cache`, a sharded `FanoutCache`, persistent `Deque` and `Index` containers, locking recipes, and a Django backend.

Almost every design decision is visible in about 2,400 lines of [`diskcache/core.py`](https://github.com/grantjenks/python-diskcache/blob/master/diskcache/core.py). There is no hidden storage engine and no extension module doing the interesting work: the schema, the write path, the eviction budget and the file naming scheme are plain Python strings. This tour walks that code in the order a write travels through it.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/diskcache/grantjenks-diskcache-overview-architecture.svg" alt="DiskCache architecture: Cache API, Settings and transactions, the SQLite Cache table, Disk serialization, sharded .val files, eviction, and the FanoutCache, Deque and Index layers" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The whole library in one screen: one public Cache object owns one directory, one SQLite index, one Disk serializer, and one eviction budget.</em></p>

Reading the overview from left to right:

- [Cache, L417](https://github.com/grantjenks/python-diskcache/blob/master/diskcache/core.py#L417) — the single entry point; its constructor creates the directory, the Settings table, the Cache table and the five metadata triggers.
- [DEFAULT_SETTINGS, L48](https://github.com/grantjenks/python-diskcache/blob/master/diskcache/core.py#L48) — the tuning surface: a 1 GB size limit, a cull limit of 10, WAL journaling, and a 32 KB threshold for spilling to files.
- [_transact, L709](https://github.com/grantjenks/python-diskcache/blob/master/diskcache/core.py#L709) — the writer lock. It issues `BEGIN IMMEDIATE`, allows nesting by thread id, and unlinks orphaned value files after the commit.
- [Disk, L103](https://github.com/grantjenks/python-diskcache/blob/master/diskcache/core.py#L103) — key and value codec; `put`/`get` handle keys, `store`/`fetch` pick between inline BLOBs, pickles and files.
- [filename, L286](https://github.com/grantjenks/python-diskcache/blob/master/diskcache/core.py#L286) — generates the 28-hex-character `.val` name, spread across two directory levels so no single folder grows huge.
- [_cull, L877](https://github.com/grantjenks/python-diskcache/blob/master/diskcache/core.py#L877) — the per-write eviction budget: expired rows first, then policy rows only if the cache is over its size limit.
- [expire, L2074](https://github.com/grantjenks/python-diskcache/blob/master/diskcache/core.py#L2074) — bulk removal in slices of 100 rows, resuming from the last `expire_time` it deleted.
- [FanoutCache, L16](https://github.com/grantjenks/python-diskcache/blob/master/diskcache/fanout.py#L16) — eight Cache objects in subdirectories `000` to `007`, each with one eighth of the size limit.
- [Deque, L49](https://github.com/grantjenks/python-diskcache/blob/master/diskcache/persistent.py#L49) — a persistent sequence that reuses the same Cache with `eviction_policy='none'` so nothing is ever culled behind your back.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/diskcache/grantjenks-diskcache-architecture.svg" alt="DiskCache detail diagram: get and set fast paths, row insert and update, the Cache and Settings tables with triggers, Disk.store modes, file sharding, cull and expire loops, and the FanoutCache shard selector" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: eleven bound parameters per row, a two-tier value store, and three separate deletion paths that all end in `Disk.remove`.</em></p>

## One directory, one SQLite file

`Cache.__init__` is where the contract is set. Given a directory it expands `~` and environment variables and creates it with mode `0o755`; given nothing it calls `tempfile.mkdtemp(prefix='diskcache-')`. Then it opens `cache.db` and reconciles three sources of configuration. Defaults are copied, values already stored in the `Settings` table are layered on top, and finally your keyword arguments win. That ordering matters: a directory keeps its tuning across processes, but an explicit argument still overrides it for one process.

Settings keys are namespaced by prefix, and the prefix is the dispatch rule. Anything starting with `sqlite_` is executed as a PRAGMA — the code sorts the keys so pragmas run before any table exists. Anything starting with `disk_` is truncated and assigned onto the `Disk` instance, so `disk_min_file_size` becomes `Disk.min_file_size`. Everything else lands directly on the Cache object, and `reset()` implements all three cases.

The schema itself is deliberately flat — plain [SQLite](/sqlite/) DDL, no ORM. One `Cache` table holds a `rowid` primary key plus eleven columns: `key`, `raw`, `store_time`, `expire_time`, `access_time`, `access_count`, `tag`, `size`, `mode`, `filename`, and `value`. A unique index on `(key, raw)` is what stops a pickled key from colliding with a byte string that happens to pickle to the same bytes — `raw` is the flag saying "this key is stored natively". A partial index on `expire_time` covers only rows where it is not null.

Metadata is never recomputed. Five `AFTER INSERT`/`UPDATE`/`DELETE` triggers on the Cache table maintain `count` and `size` rows inside Settings, so `len(cache)` is a single-row read and `volume()` is `PRAGMA page_count` times the cached page size plus the tracked file bytes. `stats()` just resets two more rows, `hits` and `misses`.

## From a Python dict to two storage tiers

`Disk.store` returns a four-tuple of `(size, mode, filename, value)` and decides between four modes by inspecting the type and length of the value. Small integers, floats and short strings become `MODE_RAW` with zero size and no filename: native SQLite numbers and text. Bytes and pickles below the 32 KB default stay inline as BLOBs. Cross that threshold and the value is written to a file, the row keeps only `size`, `mode`, and a relative `filename`, and `value` goes null.

The file path comes from `Disk.filename`, and it explains the sharding. Sixteen random bytes become 32 hex characters; the first two become a directory, the next two a subdirectory, and the remaining 28 become the file name with a `.val` suffix. Two levels of two hex characters gives 256 leaf directories, so concurrent writers never contend on a path. `Disk._write` makes the directory, opens in exclusive create mode, and retries up to ten times because another process may have removed the empty directory in between.

Keys go through `Disk.put` instead. Bytes, strings, any int inside the signed 64-bit range, and floats are stored natively with `raw=True`. Everything else — tuples, frozensets, custom objects — is pickled with the configured protocol and then passed through `pickletools.optimize` to shrink the opcode stream. `Disk.hash` then runs `zlib.adler32` over the stored key and masks it with `0xFFFFFFFF`; that 32-bit number is what `FanoutCache` uses to choose a shard.

## Writes, transactions, and the sixty-second retry

Every mutation funnels into `_transact`, a context manager that yields the `execute` callable plus a `cleanup` function. The lock is `BEGIN IMMEDIATE`, which takes the write lock up front instead of hoping a later statement will not deadlock. Nesting is handled with a thread id: if the current thread already owns the transaction, the context manager sets `begin = False` and simply yields, so inner blocks neither commit nor roll back. On exception it rolls back; on success it commits and then unlinks any file names that were queued for cleanup — files are deleted only after the row referencing them is gone.

Timeouts are where the interesting bug history lives. When `BEGIN IMMEDIATE` raises `OperationalError` and `retry` is false, the code removes the just-written value file and raises `Timeout`. Separately, `_sql_retry` wraps statements used during construction and settings changes and loops for sixty seconds on the literal message `database is locked`, sleeping one millisecond between attempts. The comment cites issue 85: SQLite builds disagree about how the connection timeout parameter interacts with the busy handler, so the library keeps its own clock.

Writes take one of two row paths. `_row_insert` issues a single `INSERT INTO Cache` with eleven bound parameters. `_row_update` updates by `rowid` and resets `store_time` and `access_time` to now. Both are called inside a transaction that immediately ends with `_cull`, so eviction is not a background chore — it is part of the write.

## Eviction is a budget, not a sweep

`_cull` is called with `cull_limit`, which defaults to 10. It first selects up to that many rows whose `expire_time` is in the past, deletes them by rowid, and subtracts however many it found from the remaining budget. Only then does it consult `EVICTION_POLICY` — and only if `volume()` has actually crossed `size_limit`. The policy table itself is a dictionary of SQL fragments: `least-recently-stored` orders by `store_time`, `least-recently-used` orders by `access_time` and also rewrites `access_time` on every read, `least-frequently-used` orders by `access_count` and increments it, and `none` disables both hooks.

Reads have a fast path. When statistics are off and the chosen policy has no `get` hook, `Cache.get` executes a single `SELECT` with no transaction at all. Enable statistics, or pick LRU or LFU, and the same call moves into a transaction that updates the hit or miss counter and stamps the access column.

Bulk operations loop rather than sweep. `expire` selects 100 rows at a time and passes the last deleted `expire_time` back in as the next lower bound. `cull` calls `expire` first, then deletes ten policy rows per transaction until `volume()` fits. Both re-raise `Timeout` with the running count as the first argument, so a caller can tell how much work completed. `check()` is the audit: `PRAGMA integrity_check`, a comparison of each row's `size` against `os.path.getsize`, a walk for files no row points at, and a walk for empty directories.

## Shards, deques, and indexes

`FanoutCache` is the concurrency answer. Its constructor takes `shards=8` and a default timeout of ten milliseconds, divides `size_limit` by the shard count, and creates each shard as `Cache(directory=os.path.join(directory, '%03d' % num))`. Every method computes `self._hash(key) % self._count` and delegates to one shard, so unrelated keys write to different SQLite databases and stop fighting over a single write lock. `transact` on the fanout object opens all eight shard transactions through an `ExitStack`, which is why it forces `retry=True` internally.

The containers reuse the same machinery. `Deque` wraps `Cache(directory, eviction_policy='none')`, appends with `cache.push(value)`, and pops with `cache.pull(...)`; a `maxlen` setter trims by popping from the left inside a transaction. `Index` is a `MutableMapping` over one Cache, with `push` and `pull` delegating straight through so the same queue primitive backs both the deque and the ordered-mapping use case. `Cache.push` is where the ordering comes from: keys are integers starting at 500000000000000 and stepping by one, or `prefix-NNNNNNNNNNNNNNN` with fifteen digits, so lexical order on the key column is queue order and `ORDER BY key LIMIT 1` finds an end in one index lookup.

## Honest Limits

The performance numbers in the README are honest but dated: `get` around 25 microseconds, `set` around 198, `delete` around 248, against `dbm`, `shelve`, `sqlitedict` and `pickleDB`. The comparison against `pylibmc` at 11.8 versus 25.4 microseconds is a micro-benchmark, and the author says so in bold. SQLite is still SQLite: every write is a `BEGIN IMMEDIATE`, a page write, and a WAL append, so a high-churn counter will not match a shared-memory store. There are no atomic multi-key operations across shards in `FanoutCache` beyond locking all of them, and no cross-process notification. `check()` can hold a writer lock for a noticeable time on caches with many file references, and the README's own figure is about 60 ms for a thousand. The library is deliberately synchronous, so calling it from an event loop means accepting blocking I/O. The test suite is a large [pytest](/pytest/) tree with stress tests in separate processes. None of that disqualifies the design; it just narrows the cases where one SQLite file plus a pile of `.val` files beats what you already run.

<script type="application/ld+json">
{"@context":"https://schema.org","@type":"TechArticle","headline":"DiskCache Source Tour: How Python's SQLite-Backed Disk Cache Works","description":"Inside python-diskcache: the Cache class, Settings pragmas, sharded .val files, pickle row encoding, and how cull, expire and FanoutCache keep writes fast.","datePublished":"2026-12-12","dateModified":"2026-12-12","author":{"@type":"Organization","name":"PyShine"},"publisher":{"@type":"Organization","name":"PyShine","logo":{"@type":"ImageObject","url":"https://pyshine.com/assets/img/diagrams/diskcache/grantjenks-diskcache-overview-architecture.svg"}},"image":"https://pyshine.com/assets/img/diagrams/diskcache/grantjenks-diskcache-overview-architecture.svg","mainEntityOfPage":{"@type":"WebPage","@id":"https://pyshine.com/diskcache/"},"about":["Python caching","SQLite","python-diskcache","disk cache"],"keywords":"diskcache, python disk cache, sqlite cache, grantjenks, fanout cache, persistent deque"}
</script>
