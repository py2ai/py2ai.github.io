---
layout: post
title: "requests-cache Source Tour: How a Persistent CachedSession Stores HTTP Responses"
description: "Inside requests-cache 1.3.4: the CachedSession send path, CacheActions decisions, seven backends, serializer stages, and how expiry and 304 revalidation work."
date: 2026-12-12
header-img: "img/post-bg.jpg"
permalink: /requests-cache/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/requests-cache/requestscache-requests-cache-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Caching]
keywords: requests-cache, persistent cache python requests, cachedsession, sqlite http cache, redis cache backend, etag revalidation, cache expiration, response serialization
author: "PyShine"
---

The first cache is a dictionary in module scope. The second is `lru_cache` on a function that takes a URL. Both die with the process, both ignore `Cache-Control`, and neither survives the moment you need to run the same job twice because the first run crashed halfway through a paginated crawl and you cannot afford to refetch four thousand pages to get back to page nine hundred.

`requests-cache` is the library most Python codebases reach for at that point. Version 1.3.4, BSD-2-Clause, Python 3.8 and up, six runtime dependencies — the two that matter being `attrs` and `cattrs`, because the stored object is deliberately not a `requests.Response`. It is a lookalike built to be serialized, and that single decision is what makes a persistent cache possible at all.

The design payoff is in the layering. `CachedSession` subclasses `requests.Session`, so you change one import and [requests](/requests/) keeps owning auth, proxies, redirects and timeouts. Underneath, one policy object decides what to do, one key function decides identity, and one backend decides where bytes go. Read the four modules once and you stop needing the documentation.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/requests-cache/requestscache-requests-cache-overview-architecture.svg" alt="requests-cache architecture: install_cache patching requests.Session with CachedSession, CacheMixin building CacheActions from create_key, BaseCache over the SQLiteCache and RedisCache backends, CachedResponse as the stored model, and init_serializer resolving the format" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>One session class, one decision object, one key function, one backend contract, one response model, one serializer resolver.</em></p>

Reading the overview from left to right:

- [CachedSession, L411](https://github.com/requests-cache/requests-cache/blob/main/requests_cache/session.py#L411) — the public class: `CacheMixin` plus `requests.Session`, with the backend built and the settings object attached before the first request.
- [CacheMixin.send, L191](https://github.com/requests-cache/requests-cache/blob/main/requests_cache/session.py#L191) — the whole library in one overridden method, because `send` is where a session finally hands a prepared request to an adapter.
- [CacheActions, L41](https://github.com/requests-cache/requests-cache/blob/main/requests_cache/policy/actions.py#L41) — the per-request verdict: nine output flags that say read, skip, resend, refresh in the background, or answer 504.
- [CacheSettings, L28](https://github.com/requests-cache/requests-cache/blob/main/requests_cache/policy/settings.py#L28) — one `attrs` class holding every default, mutable after construction and shared between session, key function and actions.
- [create_key, L55](https://github.com/requests-cache/requests-cache/blob/main/requests_cache/cache_keys.py#L55) — normalizes the request, then hashes method, URL, body, the `verify` flag, matched headers and the serializer name.
- [BaseCache, L33](https://github.com/requests-cache/requests-cache/blob/main/requests_cache/backends/base.py#L33) — backend-agnostic response API over two storages, one for responses and one for redirect aliases.
- [SQLiteCache, L34](https://github.com/requests-cache/requests-cache/blob/main/requests_cache/backends/sqlite.py#L34) — the default backend, and the one that replaces generic `filter` and `delete` with SQL.
- [CachedResponse, L103](https://github.com/requests-cache/requests-cache/blob/main/requests_cache/models/response.py#L103) — an `attrs` model that emulates `Response` while keeping every field serializable.
- [init_serializer, L75](https://github.com/requests-cache/requests-cache/blob/main/requests_cache/serializers/__init__.py#L75) — resolves `pickle`, `json`, `orjson`, `ujson`, `bson` or `yaml` into a reusable chain of stages.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/requests-cache/requestscache-requests-cache-architecture.svg" alt="requests-cache detail: the patcher entry points, CacheMixin.send with CacheActions, is_usable and update_from_cached_response, the validation header path, CacheSettings and get_expiration_datetime, create_key over normalize_request and redact_response, BaseCache and BaseStorage with SQLite, Redis, filesystem, MongoDB and DynamoDB backends, CachedResponse and CachedRequest, and init_serializer resolving CattrStage" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: two entry points, one decision record, the freshness arithmetic, two storages per backend, and the model that gets encoded.</em></p>

## One send method, four outcomes

`CacheMixin.send` documents its own order of operations, and it is worth reading as a contract: `request` builds headers, `Session.request` prepares, this `send` reads the cache, plain `Session.send` goes to the network, and `save_response` writes. The first line that matters builds the key and the actions together, `CacheActions.from_request(self.cache.create_key(request, **kwargs), request, self.settings)`, so nothing downstream has to recompute identity.

Then it branches. `error_504` returns a synthetic `504 Not Cached` response when `only_if_cached` is set and nothing usable was found. `resend_async` returns the stale response immediately and starts a `Thread` to refresh it. `resend_request` sends again, with `If-None-Match` and `If-Modified-Since` already on the request, and falls back to the stale entry through `_handle_error` when the attempt raises and `stale_if_error` permits it. `send_request` is the plain miss. The fourth outcome is the quiet one: return the cached response untouched.

Two details in that method are easy to miss. Before any of the branches, if the actions expose a `vary_cache_key`, the session performs a second lookup with a key that includes the response's `Vary` headers. If that key hits, the decision flags from the failed primary lookup are reset and the variant is re-evaluated, so a `Vary` mismatch costs one extra read instead of a wasted round trip. And hooks are dispatched at the end of `send` rather than inside it, with a comment explaining why: they are removed during serialization and would not survive a cache hit.

Revalidation lives one level down. `_send_and_cache` applies the validation headers, sends, and on a `304` calls `update_revalidated_response`, which compares headers and expiration with the stored copy and sets `skip_write` when nothing changed. It also deletes `Content-Length` when `Transfer-Encoding` is also present, because the original body is being reused while the 304 headers describe a bodiless response.

Global patching is the other door into the same method. `install_cache` builds the backend once, defines a private subclass that takes no arguments and hands that backend to the parent constructor, then rebinds `requests.Session` and `requests.sessions.Session` to it. One keyword default changes there on purpose: `autoclose` becomes `False`, because a bare `requests.get` creates a session, uses it and closes it, and closing the backend on every call would defeat the point. The module docstring states plainly that none of this is thread-safe.

## Two storages, seven backends

Every backend implements the same pair of storages. `BaseCache` owns `responses` and `redirects`, both `BaseStorage` instances, and `get_response` quietly follows a redirect alias when the direct key misses. `save_response` converts the live response, redacts ignored parameters, writes it, then records one alias per entry in `response.history` — skipped for revalidations, since the redirects were already recorded the first time.

`delete` shows the same shape. It collects explicit keys, keys derived from URLs or prepared requests, and everything `filter` yields, then calls `bulk_delete` once and prunes orphaned redirects. `SQLiteCache` overrides all of it: expired rows go with a single `DELETE ... WHERE expires <= ?`, orphaned aliases go with a `LEFT JOIN`, and counting and sorting use the `expires_idx` index instead of walking every row.

The backend registry has seven names: `sqlite`, `filesystem`, `mongodb`, `gridfs`, `redis`, `dynamodb` and `memory`. Optional drivers are imported behind `try` blocks at module import time, and a missing one is replaced with a placeholder class that raises `ImportError` only when instantiated, which is why `from requests_cache.backends import RedisCache` never fails on a machine without the Redis client. SQLite is the default when it is importable, and `memory` otherwise.

The two most instructive implementations invert each other. `SQLiteDict` writes `(key TEXT PRIMARY KEY, value BLOB, expires INTEGER)` and is careful about a single connection: every write takes the lock and retries `BEGIN IMMEDIATE` in a loop sleeping 100 microseconds, because a competing writer raises `OperationalError` rather than waiting, and [sqlite](/sqlite/) has no `busy_timeout` set by default here. Bulk deletes are chunked at 999 parameters to stay under the old SQLite variable limit. `fast_save` sets `PRAGMA synchronous=OFF`, and `wal` sets `journal_mode=WAL` plus `synchronous=NORMAL`, since WAL already gives durability without the full fsync.

`RedisCache` hands expiry to the server. `RedisDict.__setitem__` reads `expires_delta` off the item and calls `SETEX` with the remaining seconds plus a one hour offset, so Redis reclaims the key even if Python never runs again; keys are scanned as `namespace:*` for iteration. `FileCache` puts one response per file with a JSON or pickle extension, keeps redirects in a SQLite file inside the cache directory anyway, and switches `FileDict` to `LRUFileDict` the moment you pass `max_cache_bytes`.

Decoding is where a storage layer usually gets brittle, and this one treats it as a miss. `BaseStorage.deserialize` catches a fixed tuple of six exception types — `AttributeError`, `EOFError`, `ImportError`, `PickleError`, `TypeError`, `ValueError` — logs the failure and returns `None`, which `get_response` passes back as its default. A cache written by an older version, or by a serializer that is no longer installed, therefore degrades into a normal refetch instead of an exception in production. The in-memory `DictStorage` needs one extra step in `__getitem__`: it resets the stored file-like body before returning the item, because those objects never went through a serialize round trip and their buffers are already consumed.

## From a socket response to bytes on disk

The key starts as a request and ends as sixteen hex characters. `normalize_request` prepares the object, uppercases the method, runs `url_normalize`, sorts and re-encodes query parameters, decodes and sorts headers, and rewrites multi-value headers so that `a, b` and `b,a` hash identically. JSON bodies up to ten mebibytes are parsed, filtered and re-dumped with sorted keys; form-encoded bodies are sorted the same way. Ignored parameters are not removed — their values are replaced with the literal string `REDACTED`, deliberately, so a key still matches whether or not the caller sent the parameter. The digest is `blake2b` with a digest size of eight bytes, with a SHA-256 fallback for OpenSSL builds where that parameter raises, which is a real bug on old FIPS installations.

The value side is `CachedResponse`. It is declared with `auto_attribs=False` and `slots=False` because it has to survive `cattrs` structure and unstructure cycles, and it keeps `_content` as bytes always, with a separate `_decoded_content` holding human-readable JSON or text when that option is on. On construction after deserialization it rebuilds `raw`, a `CachedHTTPResponse` subclassing the [urllib3](/urllib3/) response, because the rest of `requests` expects `response.raw` to exist even for an object that never touched a socket.

Serialization is a chain of stages, resolved once per storage. `init_serializer` looks a string up in a six-entry `SERIALIZERS` dictionary, copies the chain if it is already built, and sets `decode_content`. The base stage uses `cattrs` to turn the model into plain dictionaries; a format-specific stage then encodes binary bodies and calls `dumps`. Defaults follow the substrate: `SQLiteDict` and `RedisDict` default to pickle, `FileDict` to JSON with `decode_content=True`, and MongoDB and DynamoDB to document-shaped encodings that other clients can read. The serializer's name is part of the cache key, so changing format does not silently reuse entries written by the old one.

## Honest Limits

Expiry is bookkeeping, not enforcement. SQLite and the filesystem have no TTL, so an expired row stays on disk until something calls `delete(expired=True)`; only the Redis and DynamoDB backends let the server evict on its own. `is_expired` is computed on read, which means a large cache accumulates dead weight between maintenance runs and `filter(expired=True)` is the only way to see it.

`CachedSession` explicitly refuses to pickle itself, raising `NotImplementedError` in `__getstate__`, because the backend holds live connections — so you cannot hand a session to a worker pool or a multiprocessing queue and expect the cache to follow. `cache_disabled` carries a plain warning in its docstring that it is not thread-safe, since it flips a flag on shared settings. Background refresh via `stale_while_revalidate` starts one unbounded `Thread` per stale hit, with no pool and no deduplication of concurrent refreshes of the same key.

The `Vary` path is a retry, not an index: a mismatch costs a second lookup and is resolved by re-deriving a key, so a response varying on many headers means more key building per miss. And the parameter filtering that makes keys stable is a substitution, not a removal, which is the right trade for hit rate but means a server that changes behaviour when a token is absent will see the same key either way. These are all visible choices with comments next to them, which is the honest kind of limit.

<script type="application/ld+json">
{"@context":"https://schema.org","@type":"TechArticle","headline":"requests-cache Source Tour: How a Persistent CachedSession Stores HTTP Responses","description":"Inside requests-cache 1.3.4: the CachedSession send path, the CacheActions decisions, seven backends, serializer stages, and how expiry and 304 revalidation work.","datePublished":"2026-12-12","dateModified":"2026-12-12","author":{"@type":"Organization","name":"PyShine"},"publisher":{"@type":"Organization","name":"PyShine","logo":{"@type":"ImageObject","url":"https://pyshine.com/assets/img/diagrams/requests-cache/requestscache-requests-cache-overview-architecture.svg"}},"image":"https://pyshine.com/assets/img/diagrams/requests-cache/requestscache-requests-cache-overview-architecture.svg","mainEntityOfPage":{"@type":"WebPage","@id":"https://pyshine.com/requests-cache/"},"about":["Python caching","HTTP caching","requests","requests-cache"],"keywords":"requests-cache, persistent cache python requests, cachedsession, sqlite http cache, redis cache backend, etag revalidation, cache expiration, response serialization"}
</script>
