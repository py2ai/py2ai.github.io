---
layout: post
title: "HTTPretty Internals: How a Fake Socket Mocks HTTP in Python Tests"
description: "HTTPretty source tour: how a fake socket replaces CPython's socket module, parses raw HTTP requests, matches URIs, and records and replays real traffic."
date: 2026-12-19
header-img: "img/post-bg.jpg"
permalink: /httpretty/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/httpretty/gabrielfalcao-httpretty-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Testing]
keywords: httpretty, python http mock, fake socket, monkey patch socket, register_uri, record playback, UnmockedError, requests testing, source tour
author: "PyShine"
---

Every suite that talks to a real API pays the same tax: CI goes red because a third-party endpoint was slow or rate limited, and the failure has nothing to do with your code.

Client-level mocks only cover the client you remembered to patch. A background thread using `urllib`, or an SDK with its own transport, slips past and hits the network anyway. HTTPretty replaces the `socket` module itself, so `requests`, `urllib3` and plain `urllib` all talk to the same fake. Created in 2011 by Gabriel Falcão after Ruby's FakeWeb, it has survived Python 2 to 3, the removal of `six`, and `requests` vendoring its own `urllib3`.

This tour reads `main` at commit `baacaae`, version 1.1.4: six modules, about 2,475 lines, zero runtime dependencies, 74 tracked files. `core.py` alone is 2,082 lines, and everything below is grep-verified.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/httpretty/gabrielfalcao-httpretty-overview-architecture.svg" alt="HTTPretty overview: API, registry, matching, fake socket, responses, patching" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Overview: register_uri stores responses in a matcher-keyed registry, enable() swaps the socket module, and the fake socket turns written bytes into a matched Entry serialized back as an HTTP response.</em></p>

Reading the overview from left to right:

- [__init__.py re-exports, L31](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/__init__.py#L31) flattens core into `httpretty.GET`, `register_uri`, `enable`, `enabled` and `activate`.
- [register_uri, L1630](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1630) builds one `Entry` per response, wraps them in a `URIMatcher`, and stores it in `httpretty._entries`, merging with an existing equal matcher.
- [get_next_entry, L1349](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1349) cycles responses registered for the same URL, sticks on the last one forever, and copies the `Entry` so callable bodies cannot mutate shared state.
- [fakesock.socket, L514](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L514) is the drop-in socket class: a `truesock` for passthrough, a `FakeSockFile` buffer for replies, and `is_http`/`is_secure` flags set at connect time.
- [sendall, L756](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L756) parses the request line, records an `HTTPrettyRequest`, resolves a matching `Entry`, and falls back to `real_sendall` when nothing is registered.
- [apply_patch_socket, L1821](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1821) rebinds `socket.socket`, `SocketType`, `_socketobject`, `socketpair`, `create_connection`, the DNS helpers, and the `ssl` and `urllib3` hooks.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/httpretty/gabrielfalcao-httpretty-architecture.svg" alt="HTTPretty detail: registry, matcher, fakesock sendall and makefile, Entry serialization, patching, record and playback, UnmockedError" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Detail view: thirty nodes across eight groups, tracing one registered response from the registry through the matcher into a file object the client reads back.</em></p>

## One switch that rewires the socket module

`httpretty.enable` at [L1784](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1784) stores `allow_net_connect`, calls `apply_patch_socket`, and flips `_is_enabled`.

`socket.socket` is also exported through `socket.__dict__`, and on some builds `socket.socket is not socket.SocketType` — a CPython bug fixed in bpo-20386. So [L1824](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1824) computes `bad_socket_shadow`, rewrites `SocketType` only when the shadow is absent, and writes every replacement twice, as an attribute and in `__dict__`, because `from socket import socket` keeps its own binding.

Everything on top needs patching: pyopenssl overrides are extracted at [L1851](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1851), `requests`' vendored `urllib3.connection.ssl_wrap_socket` is patched separately at [L1854](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1854), and `socks.socksocket` is swapped at [L1866](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1866).

The Python 3 wrapper difference bites twice. `ssl.SSLSocket` becomes `FakeSSLSocket` at [L1872](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1872), but `ssl.SSLContext` stays the original class at [L1873](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1873) with only `wrap_socket` patched, because replacing the context class breaks `requests` adapters. And since `urllib3 >= 1.26` probes `hasattr(sock, "version")`, `__getattr__` at [L887](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L887) synthesizes a precise `AttributeError` instead of leaking an `UnmockedError`. `undo_patch_socket` at [L1884](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1884) restores every saved `old_*` global; `disable()` unpatches but never clears your registered URIs.

## Inside the fake socket, bytes become a request

The fake is `fakesock` at [L510](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L510), whose inner `socket` class sets `_bufsize = 32 * 1024` at [L545](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L545). `connect` at [L593](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L593) decides policy: a port in `POTENTIAL_HTTP_PORTS` or `POTENTIAL_HTTPS_PORTS` makes the socket "http", otherwise it opens a real connection immediately. Those sets are seeded with 80 and 443 and grow when `sendall` adds the port it sees at [L806](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L806).

`sendall` at [L756](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L756) is the parser. It splits the first `\r\n` and calls `parse_requestline`, whose regex at [L137](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/http.py#L137) accepts only `HTTP/1.0` and `HTTP/1.1`. If splitting fails it checks for a leftover `_entry` and treats the bytes as a chunked body continuation, appending at [L797](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L797) with `append=False`, so history keeps one logical request.

With a parsed request line it builds a `URIInfo` at [L816](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L816), asks `match_uriinfo`, and either stores `matcher.get_next_entry(...)` or, when nothing matches, clears `_entry` and calls `real_sendall`. That is the `allow_net_connect` contract: no match means a proxied request or an `UnmockedError` at [L731](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L731), carrying the offending request and a hint about `allow_net_connect=True`.

Reading is stranger. `makefile` at [L680](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L680) returns a temporary file but first runs `Entry.fill_filekind` in a thread joined with the socket timeout, falling back to the 0.1 seconds in `__internals__.thread_timeout` at [L77](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L77); a slow body raises `socket.timeout` at [L709](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L709). `recv` at [L864](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L864) fills a separate `BytesIO` on demand, and `fill_filekind` tees streaming generators at [L1138](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1138), so each read takes the next chunk.

## Matchers, priorities, and response lists

`Entry` at [L960](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L960) is a data holder whose `validate` at [L1018](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1018) raises `HTTPrettyError` when a registered `Content-Length` promises more than the body delivers. `fill_filekind` at [L1070](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1070) writes the wire format by hand: a status line from the 74-entry `STATUSES` table at [L33](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/http.py#L33), a `date` header, `server: Python/HTTPretty`, and `connection: close`. Callable bodies are invoked at [L1097](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1097) with `(request, uri, headers)` and may return their own status, headers and body.

`URIMatcher` at [L1305](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1305) must accept strings and compiled regexes, and it detects regexes by *type name* at [L1314](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1314) — `SRE_Pattern`, Jython's `PatternObject`, or `Pattern` — because `isinstance` against one implementation does not survive across interpreters. String URIs become `URIInfo` objects through `from_uri` at [L1284](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1284), which normalizes host, query and fragment.

`match_uriinfo` sorts `_entries.items()` by `priority` descending on every lookup at [L1411](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1411). Since `register_uri` merges equal matchers at [L1695](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1695), re-registering a URL builds a response sequence, and `get_next_entry` walks it with a per-method cursor at [L1329](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1329). Once exhausted the cursor becomes `-1` at [L1360](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1360), and a negative index re-reads the final response, so a third call to a two-response URL returns response two, forever. One regex at [L1675](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1675) appends a slash when a URI has a host but no path, since both spellings are the same request.

## From a FakeWeb clone to record and playback: build facts

`install_requires = []` at [L43](https://github.com/gabrielfalcao/HTTPretty/blob/main/setup.py#L43): zero runtime dependencies, with `python_requires='>=3'` at [L69](https://github.com/gabrielfalcao/HTTPretty/blob/main/setup.py#L69). Recording is optional — `record` at [L1488](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1488) imports `urllib3` inside the function and raises a `RuntimeError` saying recording needs it.

Record mode inverts the machinery. It registers the catch-all `MULTILINE_ANY_REGEX` from [L143](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L143) for each of the eight methods at [L1553](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1553); the body callback *disables* mocking at [L1524](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1524), performs the real call through a `urllib3.PoolManager` at [L1518](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1518), records the call, re-enables, and returns the real bytes. On exit it dumps everything with `json.dumps(calls, indent=indentation)` at [L1557](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1557). `playback` at [L1562](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L1562) re-registers each URI with `forcing_headers` so the recorded status and headers win.

Request parsing is borrowed, not written. `HTTPrettyRequest` at [L216](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L216) subclasses `BaseHTTPRequestHandler`, stuffs headers and body into a `BytesIO` joined by `\r\n\r\n` at [L266](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L266), and calls the standard `parse_request()` at [L280](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L280). That buys correct duplicate-header handling and path decoding for free. `compat.py` is 60 lines of direct `urllib.parse` and `http.server` imports — no `six`, no Python 2 branches — while `core.py` still patches `socket._socketobject`, absent from modern CPython.

Per-test isolation is what keeps a global socket patch sane, and the same discipline shapes [pytest](/pytest/) fixture design and the way [coverage](/coveragepy/) gets numbers out of code that never touches a real descriptor. Tools that wrap HTTP in a command line interface feel the pressure from the other side, which is why projects like [Click](/click/) invest in a test runner that never shells out.

## Honest Limits

`parse_requestline` accepts `HTTP/1.0` and `HTTP/1.1` only, so HTTP/2 traffic never matches and falls through to a real connection or an `UnmockedError`. TLS is faked, not implemented: `fake_wrap_socket` marks the socket secure and stores keyword arguments, and `getpeercert` at [L557](https://github.com/gabrielfalcao/HTTPretty/blob/main/httpretty/core.py#L557) returns a synthesized certificate valid for 360 days — enough for clients checking expiry loosely, useless for real chain verification.

Global patching is a sharp tool. Because `enable()` mutates the `socket` module for the whole process, tests running concurrently in threads share one registry. The decorator resets before and after each test, but nothing prevents misuse. Async code needs care too: `makefile` blocks on a thread join with a default timeout as short as 0.1 seconds, fine for instant fakes and tight for slow callable bodies.

Maintenance is uneven. The README advertises Python 3.6 through 3.9 while `setup.py` says `>=3`, badge URLs still point at `master` while the default branch is `main`, and `core.py` keeps branches for interpreters nobody runs. Line numbers will drift; the symbol names are the stable reference, and the diagrams compress control flow that only the tests document.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "HTTPretty Internals: How a Fake Socket Mocks HTTP in Python Tests",
  "description": "A source tour of HTTPretty: the fake socket that replaces CPython's socket module, raw request parsing, URI matching and priorities, response serialization, and record and playback.",
  "datePublished": "2026-12-19",
  "dateModified": "2026-12-19",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "mainEntityOfPage": "https://pyshine.com/httpretty/",
  "keywords": "httpretty, python http mock, fake socket, register_uri, URIMatcher, record playback, UnmockedError",
  "codeRepository": "https://github.com/gabrielfalcao/HTTPretty",
  "programmingLanguage": "Python"
}
</script>
