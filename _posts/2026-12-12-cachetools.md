---
layout: post
title: "cachetools Internals: How Python's LRU, TTL and LFU Caches Evict Keys"
description: "Read cachetools from source: the Cache mapping contract, FIFO, LRU, LFU and RR eviction, TTL and TLRU timers, and the cached decorators that wrap them."
date: 2026-12-12
header-img: "img/post-bg.jpg"
permalink: /cachetools/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/cachetools/tkem-cachetools-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Caching]
keywords: cachetools source code, Python LRU cache, TTLCache, LFUCache, cachedmethod, memoization, Python caching library internals
author: "PyShine"
---

Every Python service grows a cache eventually, and the first version is always `functools.lru_cache`. It is one line, it is in the standard library, and it silently keeps references to every argument tuple you ever passed. The day you need a size budget measured in bytes, a per-item expiry, or a lock that you can actually reason about, that one line stops being enough and you go looking for something with a real eviction policy.

`cachetools` is what most of the Python ecosystem reaches for at that point. It is a single small package with no dependencies, yet it ships five eviction strategies, two time-aware variants, and decorators for both plain functions and methods. The public surface is deliberately tiny: ten names in `__all__`, from `Cache` to `cachedmethod`.

What makes it worth reading is that it is not one cache but one *contract* plus a family of implementations that each pick a different data structure to satisfy the same contract. Reading the source is a compact lesson in how far you can get with `collections.OrderedDict`, a doubly linked list, and a binary heap before you need anything more exotic.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/cachetools/tkem-cachetools-overview-architecture.svg" alt="cachetools overview: the Cache base class, the FIFO, LFU, LRU and RR eviction policies, the time-aware TTL and TLRU caches, the cached decorators and the key functions" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The public surface in one picture: one mapping base class, four unbounded-policy subclasses, two timed subclasses, the decorator entry points, and the key functions they default to.</em></p>

Reading the overview from left to right:

- [Cache, L28](https://github.com/tkem/cachetools/blob/master/src/cachetools/__init__.py#L28) is a `collections.abc.MutableMapping` that owns `__data`, an optional `__size` dict of per-key sizes, `__currsize` and `__maxsize`. Everything else in the library is a subclass or a decorator layered on this one class.
- [Cache.__setitem__, L60](https://github.com/tkem/cachetools/blob/master/src/cachetools/__init__.py#L60) is where the contract lives: it computes `diffsize`, then loops `while self.__currsize + diffsize > maxsize: self.popitem()`, so subclasses only have to define *which* key dies.
- [FIFOCache.popitem, L210](https://github.com/tkem/cachetools/blob/master/src/cachetools/__init__.py#L210) reads the first key of a private `OrderedDict` called `__order`; re-setting an existing key moves it to the end, so the dict literally encodes insertion order.
- [LFUCache._Link, L229](https://github.com/tkem/cachetools/blob/master/src/cachetools/__init__.py#L229) is a bucket in a doubly linked list with `__slots__` of `count`, `keys`, `next` and `prev`; the buckets are sorted by use count and each holds an `OrderedDict` of the keys at that count.
- [RRCache.__delitem__, L416](https://github.com/tkem/cachetools/blob/master/src/cachetools/__init__.py#L416) keeps a plain list of keys plus an index map, so deleting an arbitrary key is a swap with the last element instead of a scan.
- [_TimedCache._Timer, L444](https://github.com/tkem/cachetools/blob/master/src/cachetools/__init__.py#L444) wraps the clock in a context manager with a nesting counter, which is how every timed operation sees one frozen timestamp even when it calls other expired-aware methods.
- [TTLCache.expire, L658](https://github.com/tkem/cachetools/blob/master/src/cachetools/__init__.py#L658) walks an expiry-ordered linked list from the sentinel and unlinks entries until it meets one that has not expired, returning the evicted pairs as a list.
- [TLRUCache.expire, L804](https://github.com/tkem/cachetools/blob/master/src/cachetools/__init__.py#L804) pops a `heapq` of `_Item` objects and tolerates lazy deletion, re-heapifying only when the heap grows past twice the number of live items.
- [cached, L873](https://github.com/tkem/cachetools/blob/master/src/cachetools/__init__.py#L873) is the decorator factory; it validates the cache, then hands off to a private wrapper builder, while `cachedmethod` on the next line requires a *callable* cache accessor because the cache belongs to the instance.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/cachetools/tkem-cachetools-architecture.svg" alt="cachetools detail: Cache internals, the four eviction policies with their buckets and index maps, the TTL and TLRU expiry machinery, the six decorator wrappers, the method descriptor, the key functions and the functools-style facade" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The same library at class granularity, including the wrapper mixins, the method descriptor and the `cachetools.func` facade that mirrors the standard library API.</em></p>

## The mapping contract every policy inherits

`Cache.__init__` takes `maxsize` and an optional `getsizeof`. If you do not pass one, a `__size` dict is never allocated and each entry is counted as 1, which is the fast path that makes the default case cheap. Pass a real `getsizeof` and the cache starts tracking a size per key, raises `ValueError` when a single value exceeds `maxsize`, and recomputes the delta when a key is updated in place rather than appended.

The class also overrides `get`, `pop` and `setdefault` instead of inheriting them, and the comment in the source explains why: the `MutableMapping` defaults assume `__getitem__` raises `KeyError` on a miss, which stops being true as soon as a subclass implements `__missing__` to store computed values. The same reasoning drives a custom `clear()`, because the inherited version calls `popitem()` in a loop and turns an O(1)-ish reset into O(n).

The accounting is what feeds `CacheInfo`, a named tuple of `hits`, `misses`, `maxsize` and `currsize` that was made public in v8.0.0. Its `_make_info` class method accepts any mapping, not just a `Cache`, and falls back to `len(cache)` with a `None` maxsize, which is how a plain `dict` used as a cache still produces a usable `cache_info()`. The whole package is 1730 lines of Python across seven modules, with `__init__.py` accounting for 910 of them, against 4417 lines of tests — a ratio above 2.5 to 1 that explains why the edge cases in this library tend to stay fixed once they are fixed.

## Four policies, three data structures

FIFO and LRU are nearly the same code with different vocabulary. Both keep one `OrderedDict`; the difference is that `LRUCache.__getitem__` calls `move_to_end` on every hit, while `FIFOCache` only touches order on write. That single line is the entire semantic gap between "throw away the oldest" and "throw away the coldest".

LFU cannot be expressed that way, because keys have a use count and the counts change independently of insertion order. The implementation keeps a circular doubly linked list of `_Link` buckets ordered by count, each bucket holding an `OrderedDict` of its keys. `__touch` is the interesting part: if the target bucket for `count + 1` does not exist and the current bucket holds exactly one key, it mutates `link.count += 1` in place rather than allocating a new bucket, which keeps the list short in the common case of a cache where most keys are used a handful of times.

RR relaxes the problem completely: it stores a list of keys and a dict from key to position, and on deletion it moves the last key into the vacated slot. Eviction is a single call to `self.__choice(keys)`, with `random.choice` as the default and anything callable accepted in its place, which makes RR the easiest policy to test deterministically.

## Time without threads: the timer as a context manager

Both timed caches need one thing from the rest of the code: a consistent notion of "now" for the duration of a single operation. `_TimedCache._Timer` provides it with a nesting counter, so entering the context on an outer call captures the timestamp and an inner call reads the captured one back. `__getattr__` forwards anything else to the wrapped timer, which means a custom clock can expose extra attributes without the wrapper knowing about them.

`TTLCache` stores an absolute expiry on every link and keeps the links sorted by expiry, so `expire()` inspects the head only: if `time < curr.expires` it returns immediately, and otherwise it walks forward unlinking entries. `TLRUCache` replaces the fixed `ttl` with a `ttu(key, value, time)` callable and uses a heap instead, which allows arbitrary per-item lifetimes. Removing from a heap is expensive, so deletion just sets `item.removed = True` and lets `expire()` skip the tombstones. Issue #67 is visible in the code as a deliberate choice not to call `expire()` from `__delitem__`, because eviction would otherwise pay an O(log n) cost on every insert.

## From `functools.lru_cache` to `cachetools.func`

The facade in `cachetools/func.py` exists so you can swap in a decorator without rewriting call sites, and the build facts there are concrete. A shared `_cache` helper creates one `RLock`, wraps it in a `Condition`, and passes both plus `info=True` into `cached()`. The condition is what prevents a cache stampede: `_ConditionMixin` keeps a `__pending` dict mapping each key to the thread ident that is currently computing it, and any second thread that asks for the same key waits on the condition instead of duplicating work. A thread that re-enters with the same key deliberately recomputes rather than waiting for itself, a deadlock that was fixed in v8.0.3.

`ttl_cache` defaults to `maxsize=128` and `ttl=600`, matching the shape of the standard library decorator, and there is a `_UnboundTTLCache` with `math.inf` for maxsize whose `maxsize` property reports `None` so that `cache_info()` looks like the standard library's unbounded case.

## Six wrappers, one descriptor, and the copy discipline

`cached` and `cachedmethod` do not branch at call time. The builder in `_cached.py` instantiates one of six classes chosen from the `lock`, `condition` and `info` flags, each a thin base plus a mixin from `_decorator.py`. Every call therefore goes through exactly one `__call__`, with no `if` on the hot path. Methods cannot be wrapped the same way because the cache is per instance, so `_cachedmethod.py` builds a per-instance wrapper factory and `_MethodDescriptor.__get__` stores the result in the instance `__dict__` with `setdefault`, which also makes the two lookups race-safe. Wrappers that need to survive `super()` lookups land in a separate `__cachetools_cachedmethods` dict keyed by descriptor.

Copy and pickle behaviour is treated as part of the API rather than an afterthought: `Cache.__copy__` duplicates only the cache's own dicts, subclasses extend it to clone their order structures, and the LFU and TTL variants rebuild their linked lists link by link so the copy does not share nodes with the original.

Keys get the same treatment in `keys.py`. `hashkey` simply returns `args` unchanged when there are no keyword arguments, and once there are, it appends `_kwmark` followed by the sorted keyword items. `_kwmark` is a one-element tuple holding the `_HashedTuple` class itself rather than a string or an `object()` instance, so the separator survives pickling with identity intact and can never collide with a value a caller passed. The docstring for `_HashedTuple` records the optimisation behind it: keys used to be copied into a tuple subclass and are now plain tuples, so the common call pays no allocation beyond the argument tuple Python already built. `typedkey` appends the type of every positional and keyword value on top of that, which is the only difference between `functools.lru_cache(typed=True)` and its default.

## Honest Limits

This is a client-side library, and it does not pretend otherwise. There is no persistence, no eviction to disk, no cross-process invalidation, and no async awareness — the lock support is `threading` primitives, so an `async def` function wrapped with `cached` will serialise on a lock it should not be holding. Most production deployments put something like [Redis](/redis/) or memcached behind it as a second tier.

The size accounting is per value and as accurate as your `getsizeof` callable; it is not a real memory measurement, and keys are stored by reference, so a cache of large keys can occupy far more memory than `currsize` suggests. LFU's bucket list is elegant but rebuilding it during unpickling is O(buckets log buckets), and TLRU's heap grows until the cleanup threshold is crossed, so peak memory can briefly exceed the logical size.

Version 8 dropped Python 3.10 and removed the old `cache=None` behaviour, so code that relied on a null cache as a "disable" switch needs a shim. Finally, if you want to see the same test-first culture applied to a much larger codebase, the [pytest](/pytest/) tour is a good companion, and for the design instinct behind these small `__slots__` classes, [attrs](/attrs/) makes a similar argument about keeping the core tiny.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "cachetools Internals: How Python's LRU, TTL and LFU Caches Evict Keys",
  "description": "Read cachetools from source: the Cache mapping contract, FIFO, LRU, LFU and RR eviction, TTL and TLRU timers, and the cached decorators that wrap them.",
  "datePublished": "2026-12-12",
  "dateModified": "2026-12-12",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "url": "https://pyshine.com/"},
  "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/cachetools/"},
  "image": "https://pyshine.com/assets/img/diagrams/cachetools/tkem-cachetools-overview-architecture.svg",
  "keywords": "cachetools source code, Python LRU cache, TTLCache, LFUCache, cachedmethod, memoization",
  "articleSection": "Python Caching",
  "inLanguage": "en"
}
</script>
