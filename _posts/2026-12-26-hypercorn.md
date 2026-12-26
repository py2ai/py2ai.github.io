---
layout: post
title: "Hypercorn Internals: asyncio, trio and uvloop Workers, HTTP/2 and HTTP/3"
description: "Hypercorn 0.18 source tour: one socket shared by asyncio, uvloop and trio workers, ALPN choosing h11 or h2, QUIC carrying HTTP/3, and the lifespan handshake."
date: 2026-12-26
header-img: "img/post-bg.jpg"
permalink: /hypercorn/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/hypercorn/pgjones-hypercorn-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Web Servers]
keywords: "hypercorn internals, hypercorn asgi server, hypercorn trio worker, hypercorn uvloop, hypercorn http/2, hypercorn http/3 quic, asgi lifespan protocol, hypercorn source code"
author: "PyShine"
---

Every ASGI tutorial ends the same way: `hypercorn app:app` starts, curl returns 200, and nobody opens the package again until a deployment needs HTTP/3 or a second event loop library. Then the questions arrive in a batch. Why does the same application behave differently under `--worker-class trio`? Where does ALPN decide that a TLS connection speaks HTTP/2? What runs before the first request is accepted?

This clone is Hypercorn 0.18.0. The answer is 39 Python modules under `src/hypercorn/`, four dependencies on the wire (h11, h2 4.3 or newer, priority, wsproto) and three optional extras: `aioquic` for HTTP/3, `trio` for the second backend, `uvloop` for the faster loop. Python 3.13 is the floor.

Sockets are bound once, before any worker exists, then handed to children. What follows walks a connection from those sockets to the ASGI scope, then reads the numbers in `Config` and the lifespan handshake.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/hypercorn/pgjones-hypercorn-overview-architecture.svg" alt="Hypercorn architecture overview: the CLI and Config, run() as process manager, asyncio and trio worker loops, TCPServer and ProtocolWrapper, H11Protocol, H2Protocol, QuicProtocol, HTTPStream and Lifespan" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Six layers: the argument parser and its defaults, the process manager, the two worker loops, the connection wrapper, the three protocol versions and the ASGI boundary.</em></p>

Reading the overview from left to right:

- The entry point is [main, L25](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/__main__.py#L25), which parses flags and returns `run`.
- Processes are chosen in [run, L19](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/run.py#L19), which imports a worker function by class name.
- The asyncio supervisor is [worker_serve, L40](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/asyncio/run.py#L40), nesting task groups around the servers.
- A connection becomes [TCPServer, L19](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/asyncio/tcp_server.py#L19), one task reading a stream.
- Version selection lives in [ProtocolWrapper, L12](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/protocol/__init__.py#L12), keyed on the ALPN result.
- HTTP/2 is [H2Protocol, L81](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/protocol/h2.py#L81), with a priority tree and its own send task.
- QUIC arrives through [QuicProtocol, L33](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/protocol/quic.py#L33), one object per connection id.
- Every version converges on [HTTPStream, L50](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/protocol/http_stream.py#L50), which builds the scope.
- Startup is gated by [Lifespan, L17](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/asyncio/lifespan.py#L17), which runs before any listener serves.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/hypercorn/pgjones-hypercorn-architecture.svg" alt="Hypercorn detail diagram: CLI sentinel flags, Config and Sockets, run and _populate, load_application, asyncio worker_serve with Lifespan, TCPServer, UDPServer, TaskGroup and WorkerContext, the trio nursery stack, ProtocolWrapper, H11Protocol, H2Protocol and StreamBuffer, QuicProtocol and H3Protocol, HTTPStream, WSStream and Handshake, the ASGI and WSGI wrappers, dispatcher, proxy fix, HTTP to HTTPS redirect, statsd and access logging" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: one process manager, two backends that reimplement the same file names, three protocol versions, and the middleware that wraps the app.</em></p>

## One Socket, Three Worker Flavours

`run` refuses to import what you did not ask for. [L24 through L37](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/run.py#L24) branch on `config.worker_class`: `asyncio` gives `asyncio_worker`, `uvloop` gives `uvloop_worker`, `trio` gives `trio_worker`, anything else raises `ValueError`. The imports sit inside the branches, so a trio deployment never loads asyncio's server code.

Sockets exist before workers do. [create_sockets, L198](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/config.py#L198) builds three lists — secure, insecure, QUIC — and only creates the secure and QUIC ones when both a certificate and a key are configured. Four address forms are accepted: `host:port`, a bare `host` defaulting to port 8000, `unix:path` where an existing socket file is unlinked, and `fd://num` where the descriptor type is checked. TCP binds get `TCP_NODELAY`, and when `workers` is greater than one the code tries `SO_REUSEPORT` and swallows `AttributeError`, which is how one port ends up shared on Linux.

Processes spawn from a spawn context: [L57](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/run.py#L57) calls `get_context("spawn")`, so `Config` must be picklable and a `PicklingError` becomes a `RuntimeError` pointing at the pickle docs. [_populate, L124](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/run.py#L124) hands the socket lists and a shared shutdown event to each child.

The two backends mirror each other file by file: `asyncio/run.py` and `trio/run.py`, `asyncio/tcp_server.py` and `trio/tcp_server.py`, `asyncio/lifespan.py` and `trio/lifespan.py`. The asyncio version nests `asyncio.TaskGroup` objects for lifespan, servers and shutdown, then reschedules a timeout to `loop.time() + graceful_timeout` before closing clients. The trio version does the same work with `trio.open_nursery`, `strict_exception_groups=True`, and expresses the grace period as a cancel scope deadline.

`uvloop` is not a separate backend. [uvloop_worker, L203](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/asyncio/run.py#L203) imports uvloop, fails loudly when the extra is missing, and calls the same `worker_serve` through `asyncio.Runner(loop_factory=uvloop.new_event_loop)`.

## ALPN Decides, and h11 Keeps the Door Open

A connection is a reader loop. [TCPServer.run, L44](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/asyncio/tcp_server.py#L44) pulls the client and server addresses from the socket, asks the SSL object for `selected_alpn_protocol()`, and falls back to the string `http/1.1` when there is no TLS. Reads use `MAX_RECV = 2**16`, honour `read_timeout`, and every write goes through a lock so two protocol tasks cannot interleave bytes.

That ALPN string is the only input to the version switch. [ProtocolWrapper, L36](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/protocol/__init__.py#L36) builds `H2Protocol` when the value is `h2` and `H11Protocol` otherwise. Two exceptions undo that decision later: `H2ProtocolAssumedError` for a client sending `PRI * HTTP/2.0`, and `H2CProtocolRequiredError` for an HTTP/1.1 upgrade. The wrapper catches both, builds an `H2Protocol`, calls `initiate` with the captured settings and replays the trailing bytes.

The h2c check is strict on purpose. [_check_protocol, L300](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/protocol/h11.py#L300) requires the `h2c` token, exactly one `http2-settings` header, both `upgrade` and `http2-settings` in the `Connection` tokens, and no request body. A body-carrying upgrade is answered in HTTP/1.1, because the body would have to be consumed before HTTP/2 takes over.

HTTP/2 output is scheduled, not written. [H2Protocol, L81](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/protocol/h2.py#L81) creates a `priority.PriorityTree` and one `StreamBuffer` per stream; a separate [send_task, L143](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/protocol/h2.py#L143) asks the tree for the next stream id and sends only from that stream. Chunk size is the smaller of the stream's flow-control window and the peer's maximum frame size, so a stalled stream never blocks a fast one. Buffers pause a producer at `BUFFER_HIGH_WATER`, twice the default 16 KiB frame, and unblock once half has drained.

Everything normalises into `HTTPStream`, a four-state machine — request, response, trailers, closed — that rejects messages illegal for its state. The scope declares `spec_version` 2.4 and adds extensions conditionally: trailers for HTTP/2 and HTTP/3, push for HTTP/2 only, early hints for both. If the application returns without sending `http.response.start`, the stream answers 500 instead of hanging.

WebSockets reuse the path. HTTP/1.1 detects the upgrade in `_create_stream`, swaps h11 for a pass-through `H11WSConnection`, and hands `WSStream` the connection. Over HTTP/2 and HTTP/3 it is reached through `CONNECT` plus `:protocol: websocket`, where the handshake returns 200 instead of 101, as RFC 8441 requires.

## QUIC Waits for 1200 Bytes

HTTP/3 is advertised before it is used. [response_headers, L288](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/config.py#L288) appends one `alt-svc` header per ALPN version and QUIC address with `ma=3600`, so a browser on the TCP listener learns the UDP port without configuration.

The UDP side is deliberately lossy. `datagram_received` pushes into a queue of 10 with `put_nowait` and discards the datagram on `QueueFull`, with the comment "Just throw the data away, is UDP".

Inside, `QuicProtocol` maps connection ids to connections. It decodes the header, answers unknown versions with a version negotiation packet, and refuses to allocate a connection unless the datagram is a client INITIAL of at least 1200 bytes — the QUIC minimum, which stops a spoofed short packet from creating state. Each connection registers two ids and keeps one restartable task for timers, which sleeps until aioquic's next deadline.

`H3Protocol` consumes aioquic events: `ProtocolNegotiated` creates it, `HeadersReceived` creates an `HTTPStream` or `WSStream`, `DataReceived` feeds the same handler interface HTTP/2 uses. A plain `CONNECT` without a websocket protocol gets a 501 here, while its HTTP/2 twin resets the stream — a real asymmetry between the two adapters.

## From Hypercorn 0.18.0 Defaults to a Lifespan Handshake

`Config` is a flat attribute table, and the values are the shipped behaviour. `bind` is `127.0.0.1:8000`, `workers` 1, `worker_class` `asyncio`, `backlog` 100, `alpn_protocols` `["h2", "http/1.1"]`. Keep-alive allows 5 seconds idle and 1000 requests. `graceful_timeout` is 3 seconds while `startup_timeout`, `shutdown_timeout` and `ssl_handshake_timeout` are 60 each. `max_app_queue_size` is 10. h11 caps an incomplete event at 16 KiB; HTTP/2 allows 100 concurrent streams, a 64 KiB header list and 16 KiB inbound frames; WebSocket messages cap at 16 MiB and the WSGI body at 16 MiB.

TLS is not left to OpenSSL defaults. [create_ssl_context, L168](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/config.py#L168) sets `TLSv1_2` as the minimum citing RFC 7540 section 9.2, disables compression for the same reason, then applies ciphers, ALPN, the certificate chain and any verify mode.

Lifespan is a queue and two events. [Lifespan, L17](https://github.com/pgjones/hypercorn/blob/main/src/hypercorn/asyncio/lifespan.py#L17) holds an `asyncio.Queue(config.max_app_queue_size)`, a startup event and a shutdown event, and runs the application as a task in the same group as the servers. If the application raises before startup completes, the server logs "continuing without Lifespan support" and serves anyway — forcing a crash would break every app written before lifespan existed. Timeouts raise `LifespanTimeoutError` with the stage name. The trio twin swaps the queue for a memory channel pair of the same size.

WSGI is a wrapper rather than a mode. `load_application` accepts `module:attr` and also `asgi:module:attr` or `wsgi:module:attr`, and otherwise sniffs with `inspect.iscoroutinefunction`. `WSGIWrapper` buffers the whole body, rejects anything above `wsgi_max_body_size` with a 400, builds an environ with the eight `wsgi.*` keys plus rewritten headers, and hops to a thread. Headers go out only after the first non-empty byte of the iterable, which is what PEP 3333 demands.

Telemetry is more of the same: `StatsdLogger` overrides `access` to emit a `hypercorn.request.duration` histogram, a `hypercorn.requests` counter and one counter per status code. One quirk survives in the CLI — `--max-requests-jitter` assigns `args.max_requests` to `max_requests_jitter` at line 279, so the flag reads the wrong variable.

## Honest Limits

Supervision stops at process boundaries. `run` joins workers with a timeout, then calls `terminate`, and that is the whole health model: no resident memory reporting, no per-worker request accounting. A worker that accepts connections but never answers is invisible until the load balancer notices.

The HTTP/2 layer is real but thin. There is a priority tree, yet no per-stream timeout and no memory cap on `StreamBuffer`. A large response the client stops reading parks bytes in memory until flow control or teardown ends it.

HTTP/3 is skippable but not free. QUIC needs `aioquic` as an extra, needs a certificate and key because there is no insecure QUIC socket, and exposes almost no tuning: no idle timeout knob, no `0-RTT` switch, no queue depth above the hardcoded 10.

Backpressure is a queue of ten. `max_app_queue_size` bounds how many ASGI events wait per application instance, so a slow consumer slows the protocol reader rather than the socket — safe, and also how a stuck request turns into a connection that looks hung. Proxy trust is a separate footgun: `ProxyFixMiddleware` defaults to `trusted_hops=1` and picks the value at negative index, so a wrong hop count silently believes a forged header.

None of this is a flaw so much as the shape of the design: one readable server, three protocols, two loop libraries, and constants that explain most production behaviour. To see what sits on top of the scope dictionary, [FastAPI](/fastapi-source/) is the ASGI consumer most readers meet first, [Flask](/flask-source/) is the WSGI side this package still supports, and [Django](/django/) speaks both.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "Hypercorn Internals: asyncio, trio and uvloop Workers, HTTP/2 and HTTP/3",
  "description": "Hypercorn 0.18 source tour: one socket shared by asyncio, uvloop and trio workers, ALPN choosing h11 or h2, QUIC carrying HTTP/3, and the lifespan handshake.",
  "datePublished": "2026-12-26",
  "dateModified": "2026-12-26",
  "author": { "@type": "Person", "name": "PyShine" },
  "publisher": { "@type": "Organization", "name": "PyShine" },
  "keywords": "hypercorn internals, hypercorn asgi server, hypercorn trio worker, hypercorn uvloop, hypercorn http/2, hypercorn http/3 quic, asgi lifespan protocol, hypercorn source code",
  "mainEntityOfPage": "https://pyshine.com/hypercorn/"
}
</script>
