---
layout: post
title: "CacheControl Source Tour: HTTP Freshness and ETags Inside requests"
description: "Inside CacheControl for requests: the adapter, the age-versus-lifetime freshness rules, msgpack entry format, and the dict, file and Redis storage backends."
date: 2026-12-12
header-img: "img/post-bg.jpg"
permalink: /cachecontrol/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/cachecontrol/ionrock-cachecontrol-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Caching]
keywords: cachecontrol, requests http cache, cache-control directives, etag revalidation, requests adapter, python http caching, filecache, rediscache
author: "PyShine"
---

You have shipped the small cache already. It was a dictionary keyed on the URL, it had one `time.time()` comparison, and it held up right until the origin started answering `304 Not Modified`, or a CDN began varying on `Accept-Language`, or a response carrying `no-store` got stored anyway. The repair is always the same: implement another slice of HTTP caching, badly, in a codebase that has nothing to do with HTTP.

`CacheControl` is that work already done. It ports httplib2's caching algorithms onto a [requests](/requests/) session, keeps storage pluggable, and exposes one adapter you mount on a URL prefix. Version 0.15.0, Apache 2.0, two runtime dependencies, `requests >= 2.16.0` and `msgpack`, and Python 3.10 or newer. The only console script is `doesitcache`, which stores a URL in a `DictCache` and then asks the controller whether it can read the entry back.

What makes it worth reading is how little code the protocol needs. `cachecontrol/controller.py` is 523 lines and carries the entire decision surface: directive parsing, URL normalization, freshness arithmetic, ETag revalidation and the storage rules. `adapter.py` is 171 lines, `serialize.py` is 151, `cache.py` is 75. There is no plugin registry and no storage engine underneath, because HTTP caching is a protocol to follow rather than a framework to extend.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/cachecontrol/ionrock-cachecontrol-overview-architecture.svg" alt="CacheControl architecture: the CacheControl helper and CacheControlAdapter, the CacheController with directive parsing and freshness rules, the msgpack Serializer, CallbackFileWrapper streaming, and the DictCache, FileCache and RedisCache backends" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>One adapter, one controller, one serializer, and a storage interface with three implementations — the whole library fits on a screen.</em></p>

Reading the overview from left to right:

- [CacheControl, L20](https://github.com/ionrock/cachecontrol/blob/master/cachecontrol/wrapper.py#L20) — the public helper: construct one adapter, then `mount` it for `http://` and `https://`.
- [CacheControlAdapter.send, L50](https://github.com/ionrock/cachecontrol/blob/master/cachecontrol/adapter.py#L50) — the read path; on a hit it builds a response with `from_cache=True` and never opens a socket.
- [CacheControlAdapter.build_response, L80](https://github.com/ionrock/cachecontrol/blob/master/cachecontrol/adapter.py#L80) — the write path; 304 handling, unconditional storage of 301 and 308, and the tee wrapper for everything else.
- [CacheController.cached_request, L176](https://github.com/ionrock/cachecontrol/blob/master/cachecontrol/controller.py#L176) — the yes-or-no decision, including the request-side `no-cache` and `max-age=0` bypasses.
- [CacheController._is_fresh, L226](https://github.com/ionrock/cachecontrol/blob/master/cachecontrol/controller.py#L226) — freshness arithmetic: response `max-age`, then `Expires`, then the permanent-redirect fallback.
- [Serializer.dumps, L20](https://github.com/ionrock/cachecontrol/blob/master/cachecontrol/serialize.py#L20) — the entry format: one msgpack map behind a literal `cc=4,` prefix.
- [Serializer.prepare_response, L88](https://github.com/ionrock/cachecontrol/blob/master/cachecontrol/serialize.py#L88) — the reverse, including the `Vary` comparison that decides whether an entry applies at all.
- [CallbackFileWrapper, L15](https://github.com/ionrock/cachecontrol/blob/master/cachecontrol/filewrapper.py#L15) — the tee that lets a streamed body be cached without stopping the stream.
- [DictCache, L35](https://github.com/ionrock/cachecontrol/blob/master/cachecontrol/cache.py#L35) — the default backend, a dictionary behind a `Lock`.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/cachecontrol/ionrock-cachecontrol-architecture.svg" alt="CacheControl detail: send and build_response, cached_request and _is_fresh, parse_cache_control, cache_response and update_cached_response, Serializer dumps and loads, the CacheController key normalization, and the BaseCache, FileCache, SeparateBodyFileCache and RedisCache implementations" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: two adapter hooks, one decision object with nine methods, a versioned entry format, and a four-method storage contract.</em></p>

## The adapter only has two jobs

`send` is the read path and it is deliberately short. If the method is in `cacheable_methods`, which defaults to `("GET",)`, it asks `cached_request` for an answer, catches `zlib.error` in case a stored entry is corrupt, and returns a synthesized response on a hit. On a miss it merges `conditional_headers` into the outgoing request — `If-None-Match` from a stored `ETag`, `If-Modified-Since` from `Last-Modified` — and hands control to `requests`. That is the entire lookup half.

`build_response` is the write path. A configured heuristic runs first, then the status decides the branch. A `304` goes to `update_cached_response`, and the raw server response is drained with `read(decode_content=False)` and its connection released before the cached copy is substituted. A `301` or `308` is stored immediately, with no freshness question asked, because `PERMANENT_REDIRECT_STATUSES` is a two-element tuple. Everything else gets `CallbackFileWrapper` attached over `response._fp`, with the callback being a `functools.partial` of `cache_response` bound to a weak reference to the response.

The weak reference is the interesting choice. If a caller streams a response and never consumes or closes it, the reference resolves to `None` and nothing is cached — a stream you abandoned is a body you never finished, so storing a truncated entry would be worse than storing nothing. There is a second subtlety for chunked responses: the adapter replaces the bound `_update_chunk_length` with a closure that closes the tee wrapper the moment `chunk_left` reaches zero, because otherwise the final chunk would leave the temporary file waiting for a `read` that never comes.

Invalidation is four lines at the bottom. If the method is in `invalidating_methods`, the set `{"PUT", "PATCH", "DELETE"}`, and the response is ok, the normalized URL key is deleted from the cache. The response object also gets a `from_cache` attribute so application code can tell where the bytes came from.

## From a URL string to a cache-key path

The key is not the URL you typed. `_urlnorm` parses the URI with a regex lifted from Appendix B of RFC 3986, lowercases the scheme and the host while preserving any userinfo, rewrites an empty path to `/`, appends the query string when there is one, and discards the fragment. So `HTTP://Example.COM:80/Path?q=1#frag` and `http://example.com:80/Path?q=1` share one entry, while two different query strings never collide.

Backends that touch a filesystem then hash that string. `_FileCacheMixin.encode` runs `hashlib.sha224` and returns 56 hex characters; `_fn` splits the first five characters into five single-character directory levels and uses the full digest as the file name. Five levels of fan-out keeps any single directory small even when the cache holds hundreds of thousands of entries, and the comment above `_fn` warns that the layout must not change because downstream code depends on the paths.

Writes are atomic on purpose. `_write` creates the directory with mode `0o700`, takes a `filelock` on a `.lock` sibling, writes to a `tempfile.mkstemp` file inside the same directory, applies `0o600`, and calls `os.replace`. Readers therefore either see the old bytes or the new ones, and a crash mid-write leaves a temporary file rather than a half-written entry. `SeparateBodyFileCache` adds one twist: metadata goes to the hashed path and the payload to the same path with a `.body` suffix, so `get_body` can return an open file handle and the response body never has to sit in memory.

## The decision: age versus lifetime

`cached_request` starts by parsing the request's own `Cache-Control`. `no-cache` or `max-age=0` returns `False` immediately, which is the mechanism behind a hard refresh in a browser. Otherwise it deserializes any stored entry and asks `_is_fresh`.

Freshness is one comparison with a few rules stacked on top. Current age is `max(0, time.time() - date)`, where the date comes from the stored response's `Date` header. Freshness lifetime starts at zero, takes the response's `max-age` when present, falls back to `Expires` minus `Date` when it is not, and falls back again to `True` for a permanent redirect with neither header — the one place where a redirect is allowed to be cached without an explicit lifetime. Request directives then override the response: a request `max-age` replaces the lifetime outright, and `min-fresh` is added to the current age so an entry must survive that much longer to count.

Two cleanup paths are worth knowing. A cached entry that is stale and carries no `ETag` is deleted on sight, because there is no way to revalidate it. An entry whose `Date` header is present but unparseable is kept rather than deleted, so it still has a chance at revalidation. Entries with no `Date` at all are simply ignored.

When the origin does answer `304`, `update_cached_response` merges the new headers onto the stored copy, skipping `content-length` because the cached body is still the old one and its length is still correct, and forces the status back to `200`. The refreshed entry is then rewritten through `_cache_set`.

## What an entry actually contains

`Serializer.dumps` builds a plain dictionary. Under `response` sit the body, headers, status, HTTP version, reason phrase and the `decode_content` flag; under `vary` sits one entry per header named in the response's `Vary` line, holding the value the original request sent. If no body was passed in, `dumps` reads it and then replaces `response._fp` with an `io.BytesIO` of those bytes, resetting `length_remaining` so the response behaves as though it had never been read. The two halves are joined with a `cc=4,` version prefix.

`loads` refuses anything that does not start with that exact prefix and slices off the first five bytes before calling the v4 reader. Old pickle-based formats are not migrated; they are treated as a miss. `prepare_response` then does the real work: a `Vary` value of `*` returns `None` because no request can ever match, each recorded header value must equal the incoming one, `transfer-encoding: chunked` is stripped because the reconstructed object is not chunked, and the result becomes a real [urllib3](/urllib3/) `HTTPResponse` with `preload_content=False` over either an in-memory buffer or the separate body file it was handed.

## Three backends, one four-method contract

`BaseCache` is `get`, `set`, `delete`, `close`, and nothing else. `DictCache` is the fallback whenever no cache is supplied, and it is a dictionary guarded by a `Lock` on writes and deletes — fast, process-local, and unbounded. `RedisCache` is the shared option: `set` uses `SET` when no expiry is given and `SETEX` when one is, converting a `datetime` into a TTL in seconds, and its `clear` loops over every key in the database and deletes it one at a time.

`SeparateBodyBaseCache` is not a backend but an optional extra protocol of `set_body` and `get_body`. The controller checks `isinstance` on that class in both directions: when writing, it stores metadata with an empty body placeholder and then stores the payload separately; when reading, it fetches the body file and hands it to the serializer. The payoff is memory: the docs estimate `FileCache` at two to three times the size of a download in peak memory, against fixed usage for the split variant.

Heuristics are the last option. `BaseHeuristic.apply` merges whatever `update_headers` returned and adds a `Warning` header so the modification is visible on the wire. `OneDayCache` writes an `Expires` one day past the response date, `ExpiresAfter` caches everything for a caller-supplied `timedelta`, and `LastModified` implements the RFC heuristic of ten percent of the gap between `Date` and `Last-Modified`, capped at 24 hours, and only for a fixed list of eleven status codes.

## Honest Limits

It is a [requests](/requests/) adapter, so it is synchronous end to end; an async client such as [httpx](/httpx/) needs its own implementation. `DictCache` has no eviction, no size cap and no TTL, which makes it a development default rather than a production store. `FileCache.set` accepts an `expires` argument and ignores it, so files stay on disk until the controller decides to delete them; a `forever=True` cache disables that deletion entirely. Redis is the only backend that lets the store expire entries on its own.

There is no request coalescing, so two threads that miss the same key will both hit the origin, and no cross-process invalidation beyond whatever the shared backend offers. `Vary` matching is strict string equality with no normalization of header casing or whitespace. Heuristics are explicitly guesses: `ExpiresAfter` will happily cache an error page for a day. And the project's own security page is blunt about scope: this is a private cache, it must not be used where one store is shared between logical users, and cached data has to be treated as sensitive, because anything that can read the store can read every cached response in it. None of that is a defect in the design; it is the boundary of what an in-session HTTP cache can promise.

<script type="application/ld+json">
{"@context":"https://schema.org","@type":"TechArticle","headline":"CacheControl Source Tour: HTTP Freshness and ETags Inside requests","description":"Inside CacheControl for requests: the adapter, the age-versus-lifetime freshness rules, msgpack entry format, and the dict, file and Redis storage backends.","datePublished":"2026-12-12","dateModified":"2026-12-12","author":{"@type":"Organization","name":"PyShine"},"publisher":{"@type":"Organization","name":"PyShine","logo":{"@type":"ImageObject","url":"https://pyshine.com/assets/img/diagrams/cachecontrol/ionrock-cachecontrol-overview-architecture.svg"}},"image":"https://pyshine.com/assets/img/diagrams/cachecontrol/ionrock-cachecontrol-overview-architecture.svg","mainEntityOfPage":{"@type":"WebPage","@id":"https://pyshine.com/cachecontrol/"},"about":["Python caching","HTTP caching","requests","cachecontrol"],"keywords":"cachecontrol, requests http cache, cache-control directives, etag revalidation, python http caching"}
</script>
