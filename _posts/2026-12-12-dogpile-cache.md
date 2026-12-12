---
layout: post
title: "dogpile.cache Source Tour: How the Dogpile Lock Kills Cache Stampedes"
description: "Inside dogpile.cache: the CacheRegion API, the dogpile lock that elects one creator, key manglers, proxy wrapping and the memcached, Redis and DBM backends."
date: 2026-12-12
header-img: "img/post-bg.jpg"
permalink: /dogpile-cache/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/dogpile-cache/sqlalchemy-dogpile-cache-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Caching]
keywords: dogpile.cache, python cache stampede, dogpile lock, cache region, sqlalchemy caching, memcached backend, redis cache backend, key mangler
author: "PyShine"
---

The first request after a TTL expires is cheap. The ten thousand that land in the same second are not. Each one misses, each one decides it is the lucky thread that gets to recompute, and your database sees a spike shaped exactly like the traffic spike that caused it. The pattern has a name in every language — thundering herd, cache stampede, dog-piling — and the usual fix is a mutex scoped to the key, which is easy to write and surprisingly hard to write correctly.

`dogpile.cache` is the correct version, published under the SQLAlchemy organisation, currently `__version__ = "1.5.1"`. Its locking core used to be a separate package: `dogpile/core.py` notes that as of 0.6.0 `dogpile.core` is no longer used, and the algorithm now lives in `dogpile/lock.py`. Around it sits a region abstraction that speaks to memcached, Redis, DBM files or a plain dict. The interesting part is not that it caches. It is that exactly one caller regenerates a value while everyone else keeps being served the old one, and that this promise still holds when the "everyone else" is in a different process on a different machine.

The whole thing is a small, readable Python tree — just over six thousand lines under `dogpile/`, and `dogpile/cache/region.py` alone is 1,927 lines, most of it docstrings that explain the contract. This tour follows the order a read travels: region, lock, backend, key.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/dogpile-cache/sqlalchemy-dogpile-cache-overview-architecture.svg" alt="dogpile.cache overview: the CacheRegion API and decorator, the dogpile Lock with its creator election, key generation and SHA1 mangling, the CacheBackend contract with ProxyBackend wrapping, and the memory and Redis backends" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The whole library on one screen: one region object owns a backend, a key mangler and a set of per-key mutexes; one Lock turns those mutexes into a single-creator election.</em></p>

Reading the overview from left to right:

- [make_region, L1919](https://github.com/sqlalchemy/dogpile.cache/blob/main/dogpile/cache/region.py#L1919) — the factory that returns a bare `CacheRegion()` before any backend exists.
- [CacheRegion, L235](https://github.com/sqlalchemy/dogpile.cache/blob/main/dogpile/cache/region.py#L235) — the front end that owns `backend`, `key_mangler`, `serializer` and `expiration_time`.
- [get_or_create, L939](https://github.com/sqlalchemy/dogpile.cache/blob/main/dogpile/cache/region.py#L939) — the read-through path: mangles the key, defines the getter and the creator, then enters a `Lock`.
- [cache_on_arguments, L1444](https://github.com/sqlalchemy/dogpile.cache/blob/main/dogpile/cache/region.py#L1444) — the decorator that turns any function into a `get_or_create` call.
- [Lock, L18](https://github.com/sqlalchemy/dogpile.cache/blob/main/dogpile/lock.py#L18) — takes a mutex, a creator, a getter and an `expiretime`; that is the entire algorithm.
- [_enter_create, L118](https://github.com/sqlalchemy/dogpile.cache/blob/main/dogpile/lock.py#L118) — the three-way decision: not expired, try-lock and serve stale, or block.
- [function_key_generator, L12](https://github.com/sqlalchemy/dogpile.cache/blob/main/dogpile/cache/util.py#L12) — builds `module:function|namespace|arg1 arg2` from the call itself.
- [ProxyBackend, L28](https://github.com/sqlalchemy/dogpile.cache/blob/main/dogpile/cache/proxy.py#L28) — ten methods that forward to `self.proxied`, so proxies stack.
- [CacheBackend, L187](https://github.com/sqlalchemy/dogpile.cache/blob/main/dogpile/cache/api.py#L187) — the contract every backend satisfies, including the optional `get_mutex` hook.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/dogpile-cache/sqlalchemy-dogpile-cache-architecture.svg" alt="dogpile.cache detail diagram: CacheRegion methods including get, get_or_create and get_or_create_multi, the Lock _enter and _enter_create path with expiry and mutex checks, key generators and SHA1 mangling, the CacheBackend contract with CachedValue and NO_VALUE, the memory, DBM and Redis backends, the proxy chain and the PluginLoader registry" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: the getter raises a control-flow exception on a miss, the mutex comes from the backend when it can supply one, and every stored value carries its own creation timestamp.</em></p>

## A region is configuration, not storage

`CacheRegion` is deliberately dumb. Its constructor at L399 accepts a name, a function key generator, a multi-key generator, a `key_mangler`, a `serializer`, a `deserializer` and an `async_creation_runner`, and stores all of them as attributes. No I/O happens there. The backend arrives later through `configure` at L421, and `configure` is where the object becomes useful: it asks `_backend_loader.load(backend)` for a class, instantiates it with the `arguments` mapping or through `from_config_dict`, then does something easy to miss at L517 — if you did not pass a `key_mangler` or a `serializer`, it copies the backend's. That is why a Redis region transcodes to bytes while a memory region stores `CachedValue` tuples, with no configuration from you at all.

`configure` also refuses to be called twice. If `"backend"` is already in the instance dictionary and `replace_existing_backend` is false, it raises `RegionAlreadyConfigured` rather than silently swapping storage out from under live callers. Expiration accepts either a number of seconds or a `datetime.timedelta`, which is converted with `int(total_seconds())` at L511; anything else raises `ValidationError`. Fifteen lines after that the region builds a `NameRegistry` around `self._create_mutex` at L526, and the region is ready.

## From one stale read to one elected creator

`get_or_create` is the heart. The first thing it does at L1029 is apply `self.key_mangler` to the key and keep `orig_key` for logging. Then it defines two closures. `get_value` at L1032 reads the backend, raises `NeedRegenerationException` when `_is_cache_miss` says the entry is unusable, and otherwise returns `(payload, metadata["ct"])` — the value plus the epoch at which it was created. `gen_value` at L1048 times the creator call, wraps the result with `self._value`, honours `should_cache_fn`, and writes it back.

Both closures are handed to `Lock` at L1097, which is where the concurrency argument lives. `Lock.__enter__` calls `_enter` at L83, which calls the getter and catches `NeedRegenerationException` to substitute a sentinel called `NOT_REGENERATED` with `createdtime = -1`. Then `_enter_create` at L118 makes the decision that gives the library its name. If `_is_expired` at L69 says the value is still fresh, it returns `NOT_REGENERATED` and the caller gets the cached value with no locking at all. If the value exists but is stale, it calls `self.mutex.acquire(False)` — a non-blocking attempt. Fail, and it returns the stale value immediately, logging "creation function in progress elsewhere, returning". Succeed, and it becomes the one thread allowed to regenerate.

The case with no value at all is the exception: `has_value` is false, so `_enter_create` calls the blocking `self.mutex.acquire()` at L132 because returning nothing is not an option. Either way, after acquiring it re-runs the getter once at L145 to find out whether someone else finished while it waited; if the value is now present and fresh it returns it without calling the creator at all. The mutex is released in a `finally` block at L180 — unless `async_creator` was used, in which case the lock is deliberately handed off and released by whoever runs the background regeneration, which is exactly what the closure at L1082 does when `async_creation_runner` is configured.

Where the mutex comes from is the other half of the design. `_create_mutex` at L573 asks `self.backend.get_mutex(key)`; if the backend returns `None`, the default in `api.py` at L248, the region falls back to `_LockWrapper` at L558, a thin wrapper over `threading.Lock`. Those wrappers are stored in a `NameRegistry` whose backing store is a `WeakValueDictionary` at `nameregistry.py` L48, so a key that stops being touched loses its mutex to garbage collection instead of leaking one lock per cache key forever.

## Backends agree on bytes, not on values

The contract in `api.py` has two layers. `get`/`set`/`delete` operate on whatever the backend natively holds, and `get_serialized`/`set_serialized` operate on raw bytes. `BytesBackend` at L504 mixes in `DefaultSerialization` from L499, which is pickle, so a network backend only ever sees bytes. The framing is a single line at L1288: `b"%b|%b"` joining the JSON-encoded metadata, a literal pipe, and the serializer output. The metadata itself comes from `_gen_metadata` at L1368 and is `{"ct": time.time(), "v": value_version}` with `value_version = 2` declared at L52. That integer is a compatibility trapdoor: `_is_cache_miss` at L916 treats a stored `v` that does not match the running version as a miss, so upgrading dogpile.cache invalidates old blobs rather than misparsing them.

Concrete backends are thin. `MemoryBackend` at L18 is six methods over a dict, with `get` returning `NO_VALUE` on a miss and nothing ever evicted. The [Redis](/redis/) backend at L28 splits `reader_client` and `writer_client`, returns `NO_VALUE` instead of `None` at L264, and uses `setex` at L275 when `redis_expiration_time` is configured. `DBMBackend` at L21 keeps two sidecar files next to the database, a `.rw.lock` and a `.dogpile.lock`, and wraps the latter in `KeyReentrantMutex.factory` so a bulky cache with many keys still gets one mutex rather than a million lock files.

Memcached gets the most interesting locking code. `MemcachedLock` at L44 names its key `"_lock" + key` and acquires with `client.add`, the only atomic primitive [memcached](/memcached/) offers. On failure it sleeps for `(((i + 1) * random.random()) + 2**i) / 2.5` seconds, incrementing `i` only up to 15, so contention backs off exponentially with jitter instead of hammering the server. Fourteen names are registered at import time in `backends/__init__.py`, from `dogpile.cache.memory` through the pylibmc, pymemcache and Redis cluster variants to `valkey_cluster`, and `PluginLoader` at `langhelpers.py` L31 checks that registry before falling back to stevedore entry points.

## Proxies stack, keys get mangled

`ProxyBackend` at L28 implements all ten backend methods as one-line delegations to `self.proxied`, which means a proxy only overrides what it cares about. `CacheRegion.wrap` at L537 validates the type and reassigns `self.backend = proxy_instance.wrap(self.backend)`; `configure` applies the `wrap=` list in `reversed(wrap)` order at L529 so the first class you list ends up outermost. If you ever need to know what is really underneath, `actual_backend` at L584 walks the `.proxied` chain and caches the answer.

Keys are the other extension point. `function_key_generator` at L12 joins the module name, function name, optional namespace and stringified arguments with pipes and spaces — the docstring's own example is `myapp.tools:one|foo|3 4`. It rejects keyword arguments with a `ValueError` rather than guessing an order, and it drops a leading `self` or `cls`. If you need kwargs, `kwarg_function_key_generator` at L79 merges defaults into a dict and sorts the names before joining. For backends with key-length limits there is `sha1_mangle_key` at L141, which hex-digests the key, and `length_conditional_mangler` at L149, which only mangles keys past a threshold so short keys stay readable in `redis-cli`.

Invalidation is the last piece. `DefaultInvalidationStrategy` at L210 holds a single timestamp, and `is_hard_invalidated` makes everyone wait for regeneration while `is_soft_invalidated` is served by pushing the creation time back — `ct = time.time() - expiration_time - 0.0001` at L1044, which is why soft invalidation raises `DogpileCacheException` when the region has no expiration time.

## Honest Limits

The dogpile promise only covers regeneration, not delivery. Every caller still performs a backend read on every call; the lock saves the expensive computation, not the network round trip. The default mutex is a `threading.Lock`, which coordinates threads inside one process and nothing else — cross-process safety requires `distributed_lock=True` on Redis or memcached, and the Redis backend warns at L180 that `thread_local_lock` should be turned off when you do. Expiration is based on wall-clock timestamps written into the value, so a skewed client clock can make fresh values look ancient, and `MemoryBackend` never evicts, so an unbounded key space is an unbounded dict — if you want a single-file store that does reclaim space, a [SQLite](/sqlite/)-backed cache is a different trade entirely. Soft invalidation silently requires a non-`None` expiration and raises at runtime if you forget. The `get_or_create_multi` path at L1205 acquires a mutex per missing key and only then calls the creator once with the sorted key list, so one slow batch creator blocks every key it covers. Finally, `invalidate()` is local to a region instance in one process unless you inject a custom `RegionInvalidationStrategy` — the docstring at L612 says so in bold, and it is the single most common surprise. None of this is a design flaw; it is a small library choosing to make its assumptions visible in the source, which is why reading it takes an afternoon.

<script type="application/ld+json">
{"@context":"https://schema.org","@type":"TechArticle","headline":"dogpile.cache Source Tour: How the Dogpile Lock Kills Cache Stampedes","description":"Inside dogpile.cache: the CacheRegion API, the dogpile lock that elects one creator, key manglers, proxy wrapping and the memcached, Redis and DBM backends.","datePublished":"2026-12-12","dateModified":"2026-12-12","author":{"@type":"Organization","name":"PyShine"},"publisher":{"@type":"Organization","name":"PyShine","logo":{"@type":"ImageObject","url":"https://pyshine.com/assets/img/diagrams/dogpile-cache/sqlalchemy-dogpile-cache-overview-architecture.svg"}},"image":"https://pyshine.com/assets/img/diagrams/dogpile-cache/sqlalchemy-dogpile-cache-overview-architecture.svg","mainEntityOfPage":{"@type":"WebPage","@id":"https://pyshine.com/dogpile-cache/"},"about":["Python caching","cache stampede","dogpile.cache","SQLAlchemy"],"keywords":"dogpile.cache, python cache stampede, dogpile lock, cache region, memcached backend, redis cache backend"}
</script>
