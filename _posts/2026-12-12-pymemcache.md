---
layout: post
title: "pymemcache Source Tour: Inside Pinterest's Pure-Python memcached Client"
description: "Inside pymemcache: the Client command methods, the _fetch_cmd/_readline state machine, pickle serde flag bits, and how PooledClient and HashClient scale it."
date: 2026-12-12
header-img: "img/post-bg.jpg"
permalink: /pymemcache/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/pymemcache/pinterest-pymemcache-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Caching]
keywords: pymemcache, python memcached client, memcached text protocol, HashClient, PooledClient, pinterest, cache serialization
author: "PyShine"
---

The moment a second process needs the same cached value, your in-process dict stops being a cache and becomes a copy. The usual next step is a shared server, and the usual surprise is that the client library, not the server, sets your latency floor. A client that reconnects on every call, or that pickles the integer `42` on every write, turns a 100 microsecond lookup into a 2 millisecond query.

`pymemcache` is the boring answer done properly. Pinterest's pure-Python [memcached](/memcached/) client ships 4.0.0 under Apache 2.0 and advertises a complete implementation of the memcached text protocol: UNIX or TCP sockets, IPv4 and IPv6, configurable timeouts, the `noreply` flag, a pluggable serde, and an option to treat network errors as cache misses. No C extension, no libmemcached — every interesting decision is Python.

`pymemcache/client/base.py` is 1,818 lines and holds both `Client` and `PooledClient`; `client/hash.py` adds `HashClient`, backed by `rendezvous.py` and `murmur3.py`; `pool.py` is 135 lines of object pool, `serde.py` 193 lines of serialization; `retrying.py` and `fallback.py` cover the two failure modes Pinterest actually hit. The test tree carries 268 test functions, which is where the protocol edge cases live.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pymemcache/pinterest-pymemcache-overview-architecture.svg" alt="pymemcache architecture: the Client API, the _store_cmd and _fetch_cmd command builders, the _readline and _readvalue wire parsers, the PickleSerde flag encoder, the ObjectPool borrow path, and the HashClient and RendezvousHash routing layer" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>One Client owns one socket and one serde; PooledClient borrows Clients from an ObjectPool; HashClient decides which Client owns a key.</em></p>

Reading the overview from left to right:

- [Client, L179](https://github.com/pinterest/pymemcache/blob/master/pymemcache/client/base.py#L179) — the single-server client; fifteen constructor arguments, including a serde, `socket_keepalive`, `key_prefix` and `default_noreply`, and no connection until the first command.
- [_store_cmd, L1217](https://github.com/pinterest/pymemcache/blob/master/pymemcache/client/base.py#L1217) — builds `set key flags expire length\r\nvalue\r\n` per pair, joins them into one `sendall`, then reads one status line per key.
- [_fetch_cmd, L1155](https://github.com/pinterest/pymemcache/blob/master/pymemcache/client/base.py#L1155) — one `get k1 k2 ...` line for any number of keys, then a loop over response lines until `END` or `OK`.
- [_readline, L1678](https://github.com/pinterest/pymemcache/blob/master/pymemcache/client/base.py#L1678) — the CRLF scanner that carries leftover bytes forward, so a line straddling two 4,096-byte reads survives.
- [PickleSerde, L97](https://github.com/pinterest/pymemcache/blob/master/pymemcache/serde.py#L97) — the default serde, a two-method wrapper over the module-level encoder and decoder.
- [ObjectPool, L26](https://github.com/pinterest/pymemcache/blob/master/pymemcache/pool.py#L26) — used and free deques behind one lock, enforcing `max_size` and dropping entries past `idle_timeout`.
- [PooledClient, L1360](https://github.com/pinterest/pymemcache/blob/master/pymemcache/client/base.py#L1360) — the thread-safe facade where every verb is one `with client_pool.get_and_release(destroy_on_fail=True)` line.
- [HashClient, L18](https://github.com/pinterest/pymemcache/blob/master/pymemcache/client/hash.py#L18) — one client per server, `retry_attempts=2`, `retry_timeout=1`, `dead_timeout=60`, optional pooling.
- [RendezvousHash, L4](https://github.com/pinterest/pymemcache/blob/master/pymemcache/client/rendezvous.py#L4) — scores every node with `hash(f"{node}-{key}")` and keeps the highest.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pymemcache/pinterest-pymemcache-architecture.svg" alt="pymemcache detail diagram: Client verbs feeding _fetch_cmd, _store_cmd and _misc_cmd, the _readline, _readvalue and _readsegment parsers over an EINTR-safe recv, the PickleSerde and CompressedSerde pair, ObjectPool borrow and release, and HashClient failure bookkeeping" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: three command builders share three parsers, and every reader funnels into one EINTR-safe recv loop.</em></p>

## One socket, one serde

`Client.__init__` sets the contract in a line: `self.serde = serde or LegacyWrappingSerde(serializer, deserializer)`, so the deprecated `serializer` and `deserializer` arguments still work by being wrapped into an object with `serialize` and `deserialize` methods. The wrapper defaults to `(value, 0)` and identity, which is why a bare `Client(('127.0.0.1', 11211))` only really accepts bytes.

`_connect` is where network reality lives. It closes any open socket, then branches: a string spec becomes an `AF_UNIX` stream socket; a tuple goes through `getaddrinfo` with `AF_UNSPEC` and the candidates are tried in order, so a host with an AAAA record tries IPv6 first. Each candidate gets `TCP_NODELAY` when `no_delay` is set, optionally a TLS wrap, then three keepalive sockopts — `TCP_KEEPIDLE`, `TCP_KEEPINTVL`, `TCP_KEEPCNT`. The module declares `SOCKET_KEEPALIVE_SUPPORTED_SYSTEM = {"Linux"}`, an honest admission that the path is Unix-shaped. Both timeouts default to forever, which is why real deployments always pass them.

Keys are validated once, in `check_key_helper`: the prefix is prepended, and whitespace or anything over 250 bytes raises `MemcacheIllegalInputError` before a byte reaches the wire.

## The read state machine

`_fetch_cmd` is the heart of the library. It prefixes every key, keeps a `remapped_keys` dict from prefixed bytes back to your original key objects, and builds one command line — `get`, `gets`, `gat` or `gats`, with an optional expire after the verb. Then `sendall`, then a `while True` loop. `_readline` returns the next line plus whatever bytes it already consumed. `_raise_errors` turns `ERROR`, `CLIENT_ERROR` and `SERVER_ERROR` into the matching exception. `END` and `OK` return the accumulated dict. `VALUE ...` hands off to `_extract_value`, which splits the header into four fields, or five when a CAS token was requested, reads exactly the advertised byte count, maps the prefixed key back and deserializes with the header's flags. `STAT` and `ITEM` lines are parsed only for `stats`. Anything else raises `MemcacheUnknownError(line[:32])`, truncated so the message stays readable.

That block sits inside a `try` which closes the socket on any exception and returns `{}` when `ignore_exc` is set. One line is the difference between "memcached is down" and "everything is a miss".

The parsers hold the subtlety. `_readline` handles the case where the previous chunk ended in `\r` and the new buffer starts with `\n` — the only way to find a delimiter split across a 4 KB boundary without another state flag. `_readvalue` computes `rlen = size + 2` and loops until the buffer covers it, then trims the CRLF with a special case for `rlen == 1`, where the CR sits in the penultimate chunk and only the LF arrived last. `_readsegment` does the same for arbitrary end tokens, and `_recv` retries only on `EINTR`.

## From Python objects to flag bits

Type decisions are made with five bits: `FLAG_PICKLE` 1, `FLAG_INTEGER` 2, `FLAG_LONG` 4, `FLAG_COMPRESSED` 8, `FLAG_TEXT` 16 — a vocabulary small enough that the stored value stays readable by any client that knows the convention.

`_python_memcache_serializer` dispatches on `type(value)` rather than `isinstance`, so a subclass of `int` never silently degrades to a base type; it takes the pickle path and comes back as itself. Bytes pass through at flags 0. A `str` is UTF-8 encoded and tagged `FLAG_TEXT`. An `int` is formatted with `"%d" % value` and tagged `FLAG_INTEGER`, so counters stay ASCII digits — memcached's own `incr` only works on text, and this keeps that door open. Everything else becomes `pickle.Pickler(output, pickle_version)`, defaulting to `pickle.HIGHEST_PROTOCOL`.

`python_memcache_deserializer` walks the same bits: 0 means raw bytes, `FLAG_TEXT` decodes UTF-8, integer and long both `int()`, `FLAG_PICKLE` runs an `Unpickler`. That branch is wrapped in a bare `except Exception` that logs and returns `None`, so a payload written by a different Python version becomes a cache miss instead of a 500. An unmatched flag returns the raw bytes.

`CompressedSerde` wraps any serde and adds the one heuristic the tests settled on: compress with zlib only above `min_compress_len=400`, and keep the original whenever compression made the payload larger. The comment credits `test_optimal_compression_length` for that constant.

## Writes that batch and skip the reply

`_store_cmd` inverts the loop. It walks the values dict, serializes each, optionally overrides the flags the serde returned, encodes strings with the client's `encoding`, and appends a complete command — verb, key, flags, expire, byte length, CRLF, payload, CRLF — to a list. One `sendall(b"".join(cmds))` at the end means a hundred-key `set_many` is a single write syscall, with replies matched back positionally.

With `noreply` the method returns `{key: True}` for every key without reading a byte, and `default_noreply=True` is the constructor default. That is the most surprising line in the library: a `set` returning `True` is a claim about the socket write, not about the server accepting the item.

Without `noreply` the client reads one status line per key and maps it through two tables. `VALID_STORE_RESULTS` says which replies are legal per verb — `STORED` and `NOT_STORED` for set, add, replace, append and prepend, plus `EXISTS` and `NOT_FOUND` for cas. `STORE_RESULTS_VALUE` then maps `STORED` to `True`, `NOT_STORED` to `False`, `NOT_FOUND` to `None`. That three-valued result is what lets a compare-and-swap caller tell "another writer won" from "the key expired underneath me".

Everything else goes through `_misc_cmd` — delete, incr, touch, version, flush_all, `raw_command`. Its trick is `end_tokens`: when set, the reader becomes `functools.partial(_readsegment, end_tokens=...)`, which is how `raw_command` reads a response that does not end in CRLF. `stats()` then post-processes through `STAT_TYPES`: octal for `umask`, a `_parse_float` that swaps `:` for `.`, booleans for `yes`, `int` as fallback.

## Pools on one server, HRW across many

A single `Client` owns one socket, so it is not thread-safe. `ObjectPool` is the fix: two deques, one used and one free, guarded by `threading.Lock` or a `lock_generator` you supply for eventlet and gevent. `get()` pops from the free deque after checking `now - obj._last_used <= idle_timeout`, runs `after_remove` on stale entries, creates an object when the deque is empty, and raises `RuntimeError` once `max_size` is reached. `get_and_release` is the context manager that makes the pattern hard to misuse.

`PooledClient` builds `ObjectPool(self._create_client, after_remove=lambda client: client.close(), ...)` and makes every public method a two-line borrow. `_create_client` forces `ignore_exc=False` on the inner clients, because the pool must see a failure in order to destroy the socket instead of reusing it, and the docstring warns that one serde is shared across the pool and must be thread-safe.

`HashClient` scales that horizontally. It keeps a dict of clients keyed by `"host:port"`, registers each with `hasher.add_node`, and stores `retry_attempts`, `retry_timeout` and `dead_timeout`. `_get_client` validates the key, polls `_retry_dead` when anything is quarantined, asks `hasher.get_node` for the owner, and raises `MemcacheError` when it returns `None`. `_safely_run_func` wraps every operation: retry a known-bad server while attempts remain inside the timeout, then `remove_server` into `_dead_clients` with a timestamp. `_retry_dead` re-adds servers once `dead_timeout` has passed, so a recovered node rejoins without a deploy.

The default hasher is `RendezvousHash`, which needs no ring. For each key it scores every node with `hash_function(f"{node}-{key}")` and keeps the maximum; ties break on `max(str(node), str(winner))`, so two processes agree without coordination. `murmur3_32` supplies the hash in 47 lines: `0xCC9E2D51`, `0x1B873593`, `ROTL32` by 15 and 13, an `h1 * 5 + 0xE6546B64` mix, and an `fmix` finalizer using `0x85EBCA6B` and `0xC2B2AE35`. Removing a node only moves the keys that scored on it, and `client/ext/aws_ec_client.py` builds `AWSElastiCacheHashClient` on top to rebuild the node list from DynamoDB.

## Honest Limits

`noreply` first: most writes return `True` without a server round trip, so a full cache or a rejected value is invisible to your application. Turn it off for anything you care about and pay the trip.

The socket API is blocking. There is no asyncio client; `socket_module` exists so gevent, eventlet or a wrapper can be dropped in, and keepalive is hard-gated to Linux. `PooledClient` gives thread safety by borrowing a `Client` per call, which costs a lock and pool churn on every read.

Type fidelity is cooperative. Anything you store must survive a pickle round trip, and unpickling bytes you did not write is a remote-code hazard — [Redis](/redis/) clients carry the same rule. The deserializer turning pickle failures into `None` hides corruption without sanitizing it.

`get_many` builds one line, so a huge key list means one huge buffer and one huge reply; there is no streaming. Values are bounded by the server's slab limits, and the 400-byte compression threshold is a measured guess whose zlib cost lands on your CPU.

Testing needs a real server: 268 test functions across a [pytest](/pytest/) tree with unit, integration and benchmark markers, and the README asks for a local memcached before `tox`. That is the price of speaking the protocol by hand, and it is why the parsers are this defensive.

<script type="application/ld+json">
{"@context":"https://schema.org","@type":"TechArticle","headline":"pymemcache Source Tour: Inside Pinterest's Pure-Python memcached Client","description":"Inside pymemcache: the Client command methods, the _fetch_cmd/_readline state machine, pickle serde flag bits, and how PooledClient and HashClient scale it.","datePublished":"2026-12-12","dateModified":"2026-12-12","author":{"@type":"Organization","name":"PyShine"},"publisher":{"@type":"Organization","name":"PyShine","logo":{"@type":"ImageObject","url":"https://pyshine.com/assets/img/diagrams/pymemcache/pinterest-pymemcache-overview-architecture.svg"}},"image":"https://pyshine.com/assets/img/diagrams/pymemcache/pinterest-pymemcache-overview-architecture.svg","mainEntityOfPage":{"@type":"WebPage","@id":"https://pyshine.com/pymemcache/"},"about":["Python caching","memcached","pymemcache","text protocol client"],"keywords":"pymemcache, python memcached client, memcached text protocol, HashClient, PooledClient"}
</script>
