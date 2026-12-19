---
layout: post
title: "responses: Source Tour of Python's requests Mocking Library (Registries, Matchers, Adapter Patching)"
description: "Read the responses source: how it swaps HTTPAdapter.send, matches calls through registries and matchers, and turns recorded traffic into YAML fixtures."
date: 2026-12-19
header-img: "img/post-bg.jpg"
permalink: /responses/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/responses/getsentry-responses-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Testing]
keywords: responses library, requests mocking, HTTPAdapter patch, python test fixtures, call matchers, registry, recorder, yaml fixtures
author: "PyShine"
---

A test suite that talks to a real HTTP API is three bugs away from worthless: the network times out, the vendor rotates a token, staging returns 503, and the build goes red for reasons nobody can reproduce. So people reach for `responses`, add a couple of `responses.add()` lines, and discover the hard part is not stubbing one GET. It is stubbing the same URL twice with different bodies, proving the client sent the right JSON payload, and keeping the failure readable when a matcher rejects a request at 2 a.m.

That is where most mocking helpers fall apart. Monkeypatching `requests.get` works until code calls `session.get()`, `Session.request()`, or a client library that builds its own adapter — anything pooled sails past a patched verb. This library instead patches one bound method on the transport class, below every verb and session, so the same replacement catches `GET`, `POST`, `PATCH` and whatever exotic verb your SDK invents.

This tour follows the real code in the `getsentry/responses` tree at version 0.26.3: 1,388 lines in the main module, 459 of matchers, 117 of registry logic, a 200-line recorder, and 196 test functions. Every symbol and line number was checked against the checked-out source. If you have wondered why an extra mock "disappeared" after one call, or why a mocked response carried a duplicated `Content-Type`, the answer is in these four files.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/responses/getsentry-responses-overview-architecture.svg" alt="Overview of the responses library: RequestsMock, activate decorator, _on_request, registries, BaseResponse, matchers and the HTTPAdapter.send hook" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The overview: one patched transport method feeds a registry, which hands matched requests to response objects that render urllib3 responses.</em></p>

Reading the overview from left to right:

- [RequestsMock, L743](https://github.com/getsentry/responses/blob/master/responses/__init__.py#L743) — owns the registry, the call log, passthru prefixes and the patcher.
- [activate(), L1058](https://github.com/getsentry/responses/blob/master/responses/__init__.py#L1058) — decorator and context manager that starts the patcher around one test, sync or async.
- [_on_request(), L1120](https://github.com/getsentry/responses/blob/master/responses/__init__.py#L1120) — the replacement body for `HTTPAdapter.send`: match, build, record, retry.
- [_find_match(), L1078](https://github.com/getsentry/responses/blob/master/responses/__init__.py#L1078) — takes a thread lock and delegates to whichever registry class is installed.
- [FirstMatchRegistry, L14](https://github.com/getsentry/responses/blob/master/responses/registries.py#L14) — default registry; scans in insertion order and pops a consumed match.
- [FirstMatchRegistry.find(), L25](https://github.com/getsentry/responses/blob/master/responses/registries.py#L25) — returns the match plus the accumulated list of rejection reasons.
- [OrderedRegistry, L75](https://github.com/getsentry/responses/blob/master/responses/registries.py#L75) — strict first-in-first-out variant, the one the recorder uses.
- [BaseResponse.matches(), L544](https://github.com/getsentry/responses/blob/master/responses/__init__.py#L544) — the three-gate decision: method, URL, then every custom matcher.
- [_form_response(), L566](https://github.com/getsentry/responses/blob/master/responses/__init__.py#L566) — wraps bytes in a `BytesIO` and fabricates the urllib3 response the stack expects.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/responses/getsentry-responses-architecture.svg" alt="Detailed architecture of responses: mock core, both registries, matcher predicates, response subclasses, recorder and support helpers with call paths" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: mock core, two registries, nine matcher predicates, three response subclasses, the recorder and support helpers.</em></p>

## The one bound method that gets replaced

`RequestsMock.__init__` accepts a `target` string defaulting to `"requests.adapters.HTTPAdapter.send"` ([L764](https://github.com/getsentry/responses/blob/master/responses/__init__.py#L764)). `start()` builds `std_mock.patch(target=self.target, new=self.unbound_on_send())` ([L1257](https://github.com/getsentry/responses/blob/master/responses/__init__.py#L1257)) and starts it. Because the patch lands on the class attribute, every `Session`, adapter instance and verb helper routes through one function — the reason `session.get()` is covered though no `requests.get` name is touched.

Two details matter more than they look. `start()` begins with `if self._patcher: return`, so a decorated test calling another decorated test does not stack patchers; `stop()` clears the patcher back to `None`. And the original implementation is captured once at import time as `_real_send = HTTPAdapter.send` ([L136](https://github.com/getsentry/responses/blob/master/responses/__init__.py#L136)). That alias is what makes `add_passthru()` and `PassthroughResponse` possible: inside a mocked test the library can still reach real socket code and let one endpoint through while the rest stays canned.

`unbound_on_send()` ([L1224](https://github.com/getsentry/responses/blob/master/responses/__init__.py#L1224)) shims a compatibility gap. Its inner `send` checks `if args:` and, when positional arguments appear, copies them into `kwargs` as `stream`, `timeout`, `verify`, `cert` and `proxies`, because third-party adapters sometimes call `send` positionally instead of by keyword (issue #642 in the source comment). [httpx](/httpx/) solves the same problem with transport classes rather than a patched method — cleaner, but not something you can bolt onto code that already hard-codes `requests`.

## From a list of mocks to a registry object

Every registered mock is a `BaseResponse`. Two registries manage them. `FirstMatchRegistry` keeps a plain list exposing `registered`, `reset`, `add`, `remove`, `replace` and `find`. `find()` walks the list, calls `response.matches(request)` on each entry and collects a reason string per miss. If exactly one response matches it is returned but not removed. If a second matches, the code pops the earlier one, because `self.registered[found].call_count > 0` implies that mock was already consumed and new ones were appended since ([L38](https://github.com/getsentry/responses/blob/master/responses/registries.py#L38)).

That pop explains the "my mock vanished" confusion: the registry is one-shot per URL, so registering a URL twice gives a queue of two, and a third call raises `ConnectionError` listing what remains and why it failed. `add()` has its own subtlety — if the exact same object instance is registered twice it is deep-copied first ([L54](https://github.com/getsentry/responses/blob/master/responses/registries.py#L54)), per issue #479. Without that copy, two list slots would share one call counter.

`OrderedRegistry` replaces `find()` outright. It returns `None, ["No more registered responses"]` on an empty list, otherwise pops index 0 and tests it. On a mismatch it resets the registry, re-adds the offending response and returns a reason beginning `"Next 'Response' in the order doesn't match"` ([L111](https://github.com/getsentry/responses/blob/master/responses/registries.py#L111)). Its docstring calls the policy first in - first out.

Thread safety is one lock and nothing else: `_find_match()` wraps `self._registry.find(request)` in `with self._thread_lock:` ([L1089](https://github.com/getsentry/responses/blob/master/responses/__init__.py#L1089)), and that lock is a `threading.Lock` created in the constructor. Matching is serialised; rendering and call recording happen outside it. `test_multithreading.py` exists because early versions raced on list mutation.

## Three gates and a list of reasons

`BaseResponse.matches()` runs three checks in order: `request.method != self.method` returns `"Method does not match"`; `_url_matches()` returns `"URL does not match"`; then `_req_attr_matches()` walks the matcher tuple and returns the first failure's reason ([L544](https://github.com/getsentry/responses/blob/master/responses/__init__.py#L544)). Reasons are accumulated by the registry instead of raised immediately, which is why a failed lookup can print every candidate URL with its own complaint.

URL comparison is stricter than `==`. `_url_matches()` reduces both sides to scheme, netloc and path via `_get_url_and_path()`, so a mock for `https://api.example.com/v1/users` matches a request carrying `?page=2` only if you opt into querystring matching. The legacy `match_querystring` argument still parses but emits a `DeprecationWarning` pointing at `query_param_matcher`. A compiled regex is applied with `.match()`, anchored at the start of the URL.

Unicode URLs take their own path: `_clean_unicode()` punycodes any non-ASCII netloc label with the `xn--` prefix and percent-encodes path and query characters above codepoint 128, so a mock written in Cyrillic or Chinese matches the URL `requests` actually sends.

The `matchers` module holds nine predicate factories — `body_matcher`, `urlencoded_params_matcher`, `json_params_matcher`, `fragment_identifier_matcher`, `query_param_matcher`, `query_string_matcher`, `request_kwargs_matcher`, `multipart_matcher` and `header_matcher`. Each returns a closure over `(request) -> (bool, reason)`, which is why `_req_attr_matches` treats them uniformly. The clever one is `urlencoded_params_matcher` with `strict_match=False`: it filters actual form data down to the keys you declared via `_filter_dict_recursively()`, then compares; `json_params_matcher` does the same for nested dicts, fixing a `TypeError` in 0.26.3 when a nested object met an expected scalar.

Response construction has two flavours. `Response.get_response()` raises an exception body rather than returning it — the way to simulate a `requests.exceptions.Timeout` — and optionally derives `Content-Length` from the `BytesIO` buffer when `auto_calculate_content_length=True`. `CallbackResponse.get_response()` calls your function, unpacks `(status, headers, body)`, and pops the declared `Content-Type` if the callback supplied one so the response never carries two. `get_headers()` merges into an `HTTPHeaderDict` only when user headers lack a `Content-Type` key, comparing header names case-insensitively — a fix called out in the unreleased changelog.

## From live API traffic to a YAML fixture

The recorder is a `RequestsMock` subclass whose purpose is the opposite of mocking. `Recorder._on_request()` calls `_real_send(adapter, request, **kwargs)`, lets the real HTTP call happen, converts the returned `requests` response into a `Response` object and adds it to the registry ([L180](https://github.com/getsentry/responses/blob/master/responses/_recorder.py#L180)). Since the recorder's default registry is `OrderedRegistry`, replay order is pinned to recording order — replaying out of sequence fails loudly instead of matching the wrong entry.

`record()` is a decorator wrapping your function in `with self:`, then dumping the registry to `response.yaml` through `yaml.dump`. `dump_to_file()` runs the data through `_remove_nones()` and `_remove_default_headers()` first, stripping noisy defaults while preserving anything named in `keep_headers` — the mechanism you want when a signature header must survive. The output is the same shape `_add_from_file()` reads back with `yaml.safe_load`, so record and replay are two halves of one format.

The numbers explain the design pressure: 196 test functions, 42 of them in `test_matchers.py` alone, and a `test_responses.py` that runs to 2,876 lines. Three small files support that surface because every matcher has the signature `(request) -> (bool, str)` and every response implements `get_response()` and `matches()`.

Wiring in takes one line, and the important part is where the assertion lives. Pass `assert_all_requests_are_fired=True` to the decorator form if you want every mock consumed, because the module-level default mock is built with that flag set to `False` ([L1300](https://github.com/getsentry/responses/blob/master/responses/__init__.py#L1300)) so a stray registration does not break unrelated tests. The retry path is equally deliberate: after building a response, `_on_request()` asks `retries.is_retry(...)`, and if true calls `retries.increment(...)` and recurses, translating `MaxRetryError` into `requests.exceptions.RetryError` the way real adapters do. Mocking an endpoint that returns 503 twice and 200 on the third attempt therefore exercises your retry code for real, without a socket.

All of this only holds if your code goes through `requests`. For anything layered on top, the same technique appears in [urllib3](/urllib3/) at the connection-pool level and in [requests](/requests/) at the session level; `responses` sits at the adapter seam between the two, the narrowest point where a mocked call still looks like a genuine HTTP round trip to the caller.

## Honest Limits

The library mocks `requests`, and only `requests`. Anything built on `aiohttp`, `httpx` or a raw socket sails past the patched adapter and hits the network. That is a design boundary, not a bug, but a codebase with two HTTP clients needs two mocking strategies.

Matching is URL-plus-predicates, not routing. There is no scenario concept, no state machine, and no built-in way to say "second call returns 404" other than registering two responses and relying on registry order. `OrderedRegistry` helps, and it resets itself destructively on a mismatch, which can make a failing test harder to diagnose than a permissive one.

Failure messages are good but shallow: you get `"Method does not match"`, `"URL does not match"`, or a matcher's own string, concatenated into a `ConnectionError`. Nothing reports which specific header diverged beyond what the matcher chose to include, and `header_matcher` compares only the subset you pass, so an unexpected extra header is invisible.

Finally, the recorder is a convenience, not a cassette system. It records indiscriminately, has no request-body hashing and no scrubbing beyond the header names you filter, and the YAML can contain full response bodies. Recording against production and committing the file is a data-leak waiting to happen; record against a sanitised environment and review the diff.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "responses: Source Tour of Python's requests Mocking Library",
  "description": "How the responses library patches HTTPAdapter.send, resolves calls through registries and matchers, and records live traffic into YAML fixtures.",
  "datePublished": "2026-12-19",
  "dateModified": "2026-12-19",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "url": "https://pyshine.com"},
  "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/responses/"},
  "about": {"@type": "SoftwareSourceCode", "name": "responses", "codeRepository": "https://github.com/getsentry/responses", "programmingLanguage": "Python"}
}
</script>
