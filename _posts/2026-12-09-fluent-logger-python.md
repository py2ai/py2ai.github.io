---
layout: post
title: "fluent-logger-python Internals: How Python Logs Reach Fluentd"
description: "Inside fluent-logger-python: how FluentSender packs records into MessagePack frames, buffers on failure, and bridges Python logging to Fluentd."
date: 2026-12-09
header-img: "img/post-bg.jpg"
permalink: /fluent-logger-python/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/fluent-logger-python/fluent-fluent-logger-python-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Observability]
keywords: fluent-logger-python, fluentd python, structured logging python, msgpack forward protocol, FluentSender, FluentHandler
author: "PyShine"
---

A Python service rarely fails because it cannot write a log line. It fails because the log line ended up somewhere nobody can query: a stdout buffer that the container runtime rotated away, a file on an ephemeral disk, a JSON blob that only looks structured until you need to filter on a field. fluent-logger-python is the small client that closes that gap. It takes a plain dict from your application, encodes it the way the Fluentd forward protocol expects, and ships it to an agent that already knows how to buffer, fan out, and deliver.

Most introductions stop at `sender.FluentSender('app')` and a single `emit` call. The decisions that actually matter are lower down: what exactly goes on the wire, what happens to an event when the agent restarts at 3 a.m., why the synchronous sender keeps a byte string around after a failure, and why the asynchronous variant can keep your process alive after `main` returns. Those answers live in about 700 lines of readable Python spread across five modules in `fluent/`, and they are worth reading before you depend on the library in production.

The repository is deliberately small: `sender.py` is 265 lines, `handler.py` is 279, `asyncsender.py` is 149, and `event.py` plus `asynchandler.py` together add 23 more. Package version 0.11.1, Python 3.7 or newer, one runtime dependency (`msgpack>=1.0`). Small surface area, but every design choice there is load-bearing, and several of them are things a logging wrapper cannot hide.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/fluent-logger-python/fluent-fluent-logger-python-overview-architecture.svg" alt="Architecture overview of fluent-logger-python: client API, wire encoding, delivery, async thread, and test harness" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The overview: a logging call enters through FluentHandler or the Event wrapper, gets encoded into a three-element MessagePack array, and is written to the agent socket, with an optional queue and worker thread in the async variant.</em></p>

Reading the overview from left to right:

- [FluentSender, L49](https://github.com/fluent/fluent-logger-python/blob/master/fluent/sender.py#L49) is the synchronous client: it owns the tag, the socket, the lock, and the pending byte buffer.
- [_make_packet, L136](https://github.com/fluent/fluent-logger-python/blob/master/fluent/sender.py#L136) joins tag and label with a dot and encodes the `(tag, timestamp, record)` tuple with `msgpack.packb`.
- [EventTime, L32](https://github.com/fluent/fluent-logger-python/blob/master/fluent/sender.py#L32) is a `msgpack.ExtType` subclass with code 0 wrapping two big-endian 32-bit fields: seconds and nanoseconds.
- [_send_internal, L154](https://github.com/fluent/fluent-logger-python/blob/master/fluent/sender.py#L154) prepends any leftover bytes, attempts the write, and parks the payload when the socket raises `OSError`.
- [_send_data, L197](https://github.com/fluent/fluent-logger-python/blob/master/fluent/sender.py#L197) reconnects if needed and loops over `socket.send` until the whole payload is written.
- [FluentHandler, L179](https://github.com/fluent/fluent-logger-python/blob/master/fluent/handler.py#L179) adapts `logging.Handler` to the sender, creating one sender lazily and sharing it across records.
- [FluentRecordFormatter, L8](https://github.com/fluent/fluent-logger-python/blob/master/fluent/handler.py#L8) turns a `LogRecord` into a dict and can merge a JSON message body into it.
- [Async FluentSender, L36](https://github.com/fluent/fluent-logger-python/blob/master/fluent/asyncsender.py#L36) keeps the same public API but hands bytes to a bounded queue instead of the socket.
- [_send_loop, L132](https://github.com/fluent/fluent-logger-python/blob/master/fluent/asyncsender.py#L132) is the worker thread body: it drains the queue, reuses the parent retry logic, and stops on a tombstone sentinel.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/fluent-logger-python/fluent-fluent-logger-python-architecture.svg" alt="Detailed diagram of fluent-logger-python modules, classes, buffering paths, and async queue handoff" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view separates the entry points (sender, handler, formatter, event), the encoding layer, the transport with its retry buffer, the async queue, and the failure-handling paths that decide whether bytes survive.</em></p>

## From a Python dict to a MessagePack frame

Fluent's forward protocol is deliberately boring, and that is a feature. Each message is a MessagePack array of exactly three elements: a tag string, a timestamp, and a record object. `_make_packet` builds that tuple literally at lines 136 to 146 of `fluent/sender.py`. The tag is computed as `f"{self.tag}.{label}"` when a label is present (line 138), so a sender created with tag `app` that emits label `follow` produces `app.follow`. There is no length prefix, no JSON envelope, and no newline terminator; the receiver simply decodes MessagePack values back to back from the byte stream. The test harness confirms that reading model with `list(Unpacker(self._buf))` at `tests/mockserver.py:67`.

Timestamps are where implementations usually diverge. With the default `nanosecond_precision=False`, `emit` passes `int(time.time())` (line 89) and the timestamp is an ordinary MessagePack integer of epoch seconds. Flip the flag and `emit` uses `time.time_ns()` (line 87) wrapped in `EventTime`. That class subclasses `msgpack.ExtType` with `code=0` and packs `struct.pack(">II", seconds, nanoseconds)` (lines 32 to 41): two big-endian unsigned 32-bit integers, eight bytes, matching the event-time extension the forward protocol defines. `from_unix_nano` (line 44) splits a nanosecond epoch with `divmod(unix_nano, 10**9)`, and `test_sender.py:317` pins the exact byte layout for a known input.

Encoding failure has a defined answer too. `emit_with_time` (line 92) wraps packet construction in a `try`, stores the exception on a thread-local `last_error`, and, because `forward_packet_error` defaults to `True` (line 62), packs a substitute record with `level: CRITICAL`, a generic message, and the formatted traceback (lines 99 to 107). You lose the original object, but you do not lose the fact that logging failed. Setting `forward_packet_error=False` restores the raise, which is what you want in tests.

## When the daemon disappears: pendings and bufmax

The synchronous sender is honest about its limits, and its recovery model is one byte string. `_send_internal` (line 154) starts by checking `self.pendings`; if anything is waiting from a previous failure, it concatenates the old bytes in front of the new ones (lines 156 to 158) so the final stream keeps event order. On success it clears the buffer (line 164). On `OSError` it records the error, closes the socket, and then makes a size decision: if the accumulated buffer is larger than `bufmax` (default 1 MiB, line 55), it calls the buffer overflow handler with the raw bytes and drops them (lines 174 to 176); otherwise it stores the bytes for the next attempt (line 178). The test at `tests/test_sender.py:171` asserts precisely this concatenation, `b"123"` followed by `b"123456"`.

`_send_data` (line 197) does not assume a single `send` writes everything. It reconnects first, verifies the peer is still alive, then loops until `bytes_sent` reaches the payload length (lines 204 to 208). The liveness check is unusual and effective: `_check_recv_side` (line 182) switches the socket to a zero timeout, calls `recv(4096)`, and treats an empty read as `EPIPE`, which catches a server that closed the connection even though the local send buffer still accepts bytes. `_reconnect` (line 211) supports `unix://` addresses, sets `TCP_NODELAY` (line 222) to avoid small-write latency, and applies the timeout configured at line 56, three seconds by default, to both connect and sends.

Shutdown is explicit, not automatic. `close()` (line 122) takes the lock, makes one last attempt at pending bytes, invokes the overflow handler if that attempt fails, then shuts the socket down and closes it. There is no `atexit` registration anywhere in the codebase, so a process that exits without calling `close()` simply loses whatever is buffered. That is the single most common production mistake with this library, and the README repeats the warning for both modes.

## The logging bridge is not a thin wrapper

`FluentHandler` (line 179) subclasses `logging.Handler`, but it does real work. The sender is created lazily behind a property (lines 211 to 225), so importing and configuring a handler never opens a socket. Subclasses change behavior by overriding `getSenderClass` (line 208); `asynchandler.FluentHandler` does exactly one thing, returning the async sender at line 9 of `fluent/asynchandler.py`. The `emit` method (line 252) formats the record, then calls `emit_with_time` with `record.created` rather than the current clock, so a record delayed by a busy logging lock still carries its original timestamp. With nanosecond precision it wraps that float in `sender.EventTime` (line 257).

The formatter is where structured logging actually happens. `FluentRecordFormatter` (line 8) accepts a dict of format strings, a callable, or an exclusion mode that copies every attribute not listed. It injects the hostname into the record at line 100, supports `%`, `{` and `$` styles, and by default tries to parse the message string as JSON: if `logging.getLogger(...).info('{"from": "userC", "to": "userD"}')` receives a JSON object, those keys become top-level fields; otherwise the formatted text lands under `message` (lines 129 to 140). A dict passed directly as the message is merged key by key by `_structuring` (line 111). Non-string keys are skipped in `_add_dic` (line 175), which quietly prevents MessagePack map keys from becoming something the agent cannot index.

This is also the layer that decides your query experience downstream. Because the tag is a dotted string, routing in the agent is prefix matching, and because the record is a MessagePack map, the storage backends that index those keys — [Elasticsearch](/elasticsearch/) being the one the formatter docstring calls out, or [Loki](/loki/) when you prefer label-based log storage — can only filter on fields you actually put there. Adding `service`, `env`, and `version` at the formatter level costs nothing and saves an afternoon later.

## Async mode: one queue, one tombstone

`asyncsender.FluentSender` (line 36) keeps the same constructor shape and the same `emit` contract, but overrides `_send` (line 113) so that encoding happens on the caller's thread while network I/O happens elsewhere. The queue is a `Queue(maxsize=100)` (lines 9 and 80) and the worker is a daemon thread named after the instance (lines 81 to 85). `_send_loop` (line 132) grabs bytes, delegates to the parent's `_send_internal`, and breaks only when it dequeues the module-level tombstone object (line 12).

That sentinel explains the shutdown story. `close(flush=True)` (line 87) marks the sender closed, optionally drains the queue when `flush=False`, enqueues the tombstone, and joins the thread (lines 91 to 99). If you skip it, the daemon thread will not block interpreter exit, but queued events are discarded — and if you used a non-daemon configuration or a subclass, the README warns the process may hang waiting on the join.

Backpressure is a deliberate choice, not an accident. In the default mode the queue is blocking, so a slow or dead agent eventually stalls your logging call, which is the correct behavior when losing events is worse than slowing down. Set `queue_circular=True` and `_send` discards the oldest queued item with a non-blocking `get` before inserting the new one (lines 117 to 124), routing the discarded bytes to `queue_overflow_handler`, whose default implementation at line 145 does nothing at all. Silent loss becomes the price of never blocking. If you enable circular mode, wire that handler to a counter and expose it to [Prometheus](/prometheus/), because otherwise nobody will ever know.

## Honest Limits

The synchronous path fails in the caller's thread and can spend up to the 3.0 second timeout per attempt, plus the time to reconnect. There is no background retry and no exponential backoff; the pending buffer is a single `bytes` object that grows until it passes `bufmax` and is then handed to your overflow handler and dropped. One MiB of MessagePack frames is not much once records carry tracebacks.

The async path fixes latency but not durability. The queue lives in memory, the default capacity is 100 items, and process exit without `close()` loses everything still queued. Circular mode trades events for availability by design. Neither mode writes to disk, so a crash at the wrong moment is data loss no matter which import you chose.

Transport is plain TCP or a local Unix socket. There is no TLS, no authentication, and no support for the forward protocol's acknowledgement mode, so `emit` returning `True` means the bytes reached the local socket buffer, not that the server persisted them. Delivery guarantees come from the agent's own buffering, which is exactly the division of responsibility Fluentd was designed around — but it does mean the client cannot promise more than a handoff.

Finally, the format is fixed at three elements with map-shaped records. If you need nested event envelopes, multiple records per packet, or custom extension types beyond event time, you are writing your own encoder. Within those bounds, the library does very little and does it predictably, which is the right trade for a component that sits on the hot path of every log line your service emits.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "fluent-logger-python Internals: How Python Logs Reach Fluentd",
  "description": "Inside fluent-logger-python: how FluentSender packs records into MessagePack frames, buffers on failure, and bridges Python logging to Fluentd.",
  "datePublished": "2026-12-09",
  "dateModified": "2026-12-09",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "mainEntityOfPage": "https://pyshine.com/fluent-logger-python/",
  "about": {"@type": "SoftwareSourceCode", "name": "fluent-logger-python", "codeRepository": "https://github.com/fluent/fluent-logger-python"}
}
</script>
