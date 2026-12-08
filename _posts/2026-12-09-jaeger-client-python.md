---
layout: post
title: "Jaeger Client for Python, Line by Line: Spans, Sampling and UDP Thrift"
description: "Inside the archived jaeger-client-python tracer: how a root span is sampled, queued, Thrift-encoded and sent as one UDP datagram to the local Jaeger agent."
date: 2026-12-09
header-img: "img/post-bg.jpg"
permalink: /jaeger-client-python/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/jaeger-client-python/jaegertracing-jaeger-client-python-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Observability]
keywords: [jaeger-client-python, opentracing python, distributed tracing python, jaeger agent udp, thrift tracing, python observability, jaeger sampling]
author: "PyShine"
---

You inherit a Python service where tracing "already works". The Jaeger UI shows some requests and silently swallows others, nobody knows which sampler is active, and a lapping flame graph tells you nothing about why a finished span never reached the agent. The tracer library is the thing you actually have to reason about, and for a decade that library was `jaeger-client`.

This repository is the reference OpenTracing implementation for Python that Uber maintained and later `jaegertracing` archived. It is still installed by a large number of legacy services and still appears first in most tutorials, which makes its internals worth reading even now. The README opens with a blunt warning: the library is deprecated, there will be no new releases, and users should migrate to OpenTelemetry. The code, however, remains a compact and unusually readable example of how a tracing client is built: 16 modules and 3,355 lines in `jaeger_client/`, plus 3,280 lines of generated Thrift bindings under `jaeger_client/thrift_gen/`.

The interesting part is not the public API surface but the handoff chain behind it. A span is created, a sampler decides whether it survives, the span is finished, pushed through a bounded queue, packed into a Thrift struct, and written as a UDP datagram to a local agent that you never wrote. Every stage has a visible seam where traces disappear, and reading those seams is the fastest way to diagnose a trace gap in an app you did not write.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/jaeger-client-python/jaegertracing-jaeger-client-python-overview-architecture.svg" alt="jaeger-client-python architecture overview: Config builds Tracer, sampler, reporter and UDP transport" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The overview map: Config assembles the tracer, the sampler answers one question at span creation, and the reporter owns everything after finish.</em></p>

Reading the overview from left to right:

- [`Config`, L382](https://github.com/jaegertracing/jaeger-client-python/blob/master/jaeger_client/config.py#L382) — `new_tracer()` turns a plain dict into a channel, a sampler, a reporter and a tracer, defaulting to an agent on `localhost:6831`.
- [`Tracer.start_span`, L184](https://github.com/jaegertracing/jaeger-client-python/blob/master/jaeger_client/tracer.py#L184) — the branch that decides whether this span is a new root trace or a child inheriting its parent's flags.
- [`ProbabilisticSampler.__init__`, L127](https://github.com/jaegertracing/jaeger-client-python/blob/master/jaeger_client/sampler.py#L127) — the decision boundary is precomputed once as `rate * 2^64`, so sampling costs a single integer comparison.
- [`Span.finish`, L76](https://github.com/jaegertracing/jaeger-client-python/blob/master/jaeger_client/span.py#L76) — the gate that returns immediately for unsampled spans and otherwise stamps `end_time` and reports.
- [`Tracer.report_span`, L314](https://github.com/jaegertracing/jaeger-client-python/blob/master/jaeger_client/tracer.py#L314) — a one-line delegate that also increments the `jaeger:finished_spans` counter.
- [`Reporter._consume_queue`, L162](https://github.com/jaegertracing/jaeger-client-python/blob/master/jaeger_client/reporter.py#L162) — the batch loop that pulls up to `batch_size` spans, with a timeout so partial batches still leave.
- [`make_jaeger_batch`, L199](https://github.com/jaegertracing/jaeger-client-python/blob/master/jaeger_client/thrift.py#L199) — converts Python spans into Thrift `ttypes.Span` records with microsecond timestamps.
- [`TUDPTransport.write`, L53](https://github.com/jaegertracing/jaeger-client-python/blob/master/jaeger_client/TUDPTransport.py#L53) — the final `sendto` on a datagram socket, with no acknowledgement and no retry.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/jaeger-client-python/jaegertracing-jaeger-client-python-architecture.svg" alt="jaeger-client-python detail architecture: sampling strategies, codecs, report queue, Thrift wire and transport" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail map keeps the strategies, codecs and transport classes separate, because each one is an independent failure domain.</em></p>

## What the package really contains

`jaeger_client/` is flat by design: `tracer.py`, `span.py`, `span_context.py`, `sampler.py`, `reporter.py`, `config.py`, `codecs.py`, `thrift.py`, `constants.py`, `rate_limiter.py`, `throttler.py`, `ioloop_util.py`, `local_agent_net.py`, `TUDPTransport.py`, `utils.py` and `__init__.py`. There is no asynchronous client, no collector HTTP path in the core, and no background worker beyond the Tornado IOLoop that `threadloop` starts for non-Tornado apps.

The version string lives in `__init__.py` as `'4.8.1.dev0'`, and `setup.py` reads it with a regex rather than importing the package, so the packaged metadata and the module cannot drift. Runtime dependencies are small: `threadloop`, `thrift`, `tornado` and `opentracing` between 2.1 and 3.0. Thrift structures are not vendored as a third-party tree; they are generated from the `jaeger-idl` submodule into `jaeger_client/thrift_gen/`, with `agent`, `jaeger`, `sampling` and `zipkincore` subpackages.

Reporters are pluggable in a way that is easy to overlook: `NullReporter` discards everything, `InMemoryReporter` keeps spans in a list for assertions, `LoggingReporter` writes each span to a logger, and `CompositeReporter` forwards every span to all of them. `Config` wires the composite only when `logging: true`, which is the cheapest way to see what a tracer believes it is emitting.

The test suite has 20 modules under `tests/`, including `test_prometheus.py`, which is a reminder that the client ships a metrics adapter next to the default no-op factory. That adapter is the reason a tracing setup often ends up wired into a [Prometheus](/prometheus/) scrape target and rendered beside traces in [Grafana](/grafana/), instead of living in isolation.

## How the sampling decision is made

Only root spans consult a sampler. In `start_span`, a span is a root when there is no parent or the parent context has no trace; the branch at L184 generates a fresh `trace_id` — 128 bits when `generate_128bit_trace_id` is enabled, otherwise 64 — and asks `sampler.is_sampled(trace_id, operation_name)`. Child spans copy `parent.flags`, so a trace is either entirely recorded or entirely dropped by one decision made at the top. Debug requests are the exception: a propagated `jaeger-debug-id` forces `SAMPLED_FLAG | DEBUG_FLAG` on the child, subject to the throttler.

`ProbabilisticSampler` never draws a random number at decision time. Its constructor stores `max_number = 1 << 64` and `boundary = rate * max_number`; `is_sampled` masks the trace id to 64 bits and returns `trace_id < boundary`. Because trace ids are themselves uniform random integers, that comparison is statistically identical to Bernoulli sampling for any rate in [0, 1].

`RateLimitingSampler` wraps the leaky-bucket `RateLimiter`: each `check_credit(1.0)` first refills the balance by `elapsed * credits_per_second`, caps it at `max_balance`, then spends one credit. The initial balance is randomised in the constructor so that a fleet of identical processes does not burst in lockstep. `AdaptiveSampler` composes both ideas per operation: a `GuaranteedThroughputProbabilisticSampler` per operation name, capped at 2,000 operations, falling back to a default probability of 0.001 once the map is full.

`RemoteControlledSampler` is what `Config` builds when no sampler is configured. It polls the agent's `/sampling?service=...` endpoint every 60 seconds, but first waits a random fraction of that interval, and `PeriodicCallback` receives the interval multiplied by 1000 because Tornado counts milliseconds. A successful response replaces the active sampler in place: `PROBABILISTIC` strategies become a `ProbabilisticSampler`, `RATE_LIMITING` strategies must fall in [0, 500) traces per second, and `perOperationStrategies` upgrade to `AdaptiveSampler`. Requests go through Tornado's async HTTP client with a 15-second default timeout against `http://host:5778/sampling?service=<name>`, an endpoint that the agent answers from its own cached strategy. A failed request leaves the previous sampler serving traffic, which is a reasonable default and also why a stale sampling rate can persist for hours.

## From `start_span` to a UDP datagram

Trace one root span through the code and the whole client becomes legible.

**Creation.** `start_span` allocates `SpanContext(trace_id, span_id, parent_id, flags, baggage)` and constructs a `Span`. The span stores tags and logs as Thrift objects immediately, not Python dicts, to avoid a later conversion pass; `set_tag` and `log_kv` append `ttypes.Tag` and `ttypes.Log` to plain lists guarded by a per-span lock.

**Sampling.** If the sampler returns true, `flags` becomes `SAMPLED_FLAG` (0x01) and the sampler's tags, typically `sampler.type` and `sampler.param`, are merged into the span tags. If it returns false, the span still exists and still propagates a context; it simply will never be serialised.

**Finishing.** `Span.finish` checks `is_sampled()` first and returns without touching anything when the flag is clear, so unsampled paths cost almost nothing. For a sampled span it takes the update lock, rejects double finishes, records `end_time`, then calls `tracer.report_span`, which delegates to the reporter and bumps the finished-spans counter.

**Queueing.** `Reporter.report_span` does not enqueue directly; it schedules `_report_span_from_ioloop` on the IOLoop, which puts the span into a `tornado.queues.Queue` with `maxsize=queue_capacity` (100 by default) and swallows `QueueFull` by incrementing the dropped counter. Batching defaults are 10 spans and a 1-second flush interval, so a low-traffic service waits at most a second and a busy one sends full batches.

**Serialisation.** `_submit` calls `make_jaeger_batch`, which splits 128-bit trace ids into low and high `i64` halves, converts negative-looking ids above 2^63 by subtracting 2^64, writes parent id as `0` when absent, and computes `duration` as `end_time - start_time` in microseconds. `Reporter.getProtocol` returns a `TCompactProtocol`, so field headers are compact rather than binary Thrift.

**Sending.** The generated `Agent.Client.emitBatch` writes through `LocalAgentSender`, which subclasses `TBufferedTransport` over `TUDPTransport` — so nothing hits the socket until the Thrift call finishes and the transport flushes. `TUDPTransport.write` is a single `sendto` to the agent host and port. There is no response to wait for, which is precisely why the reporter can be non-blocking.

**Shutdown.** `Tracer.close` closes the sampler first, then returns the reporter's close future, which stops accepting new spans, enqueues a sentinel, and waits for `queue.join()`. Skip that call and the last batch dies with the process — the README's two-second sleep exists for exactly this reason.

## Configuration surface and the archived state

The config dict accepts a fixed set of keys and rejects unknown ones when `validate=True`: `service_name`, `sampler`, `reporter_batch_size`, `reporter_queue_size`, `propagation`, `tags`, `logging`, `local_agent`, `throttler`, and the length limits. Defaults are visible in code rather than hidden in docs: reporting port 6831, sampling port 5778, batch size 10, queue size 100, tag values truncated at 1,024 characters, tracebacks at 4,096.

Environment variables provide the container-friendly overrides: `JAEGER_AGENT_HOST` and `JAEGER_AGENT_PORT` change the agent address, `JAEGER_TAGS` appends `key=value` pairs to process tags, and `JAEGER_TRACEID_128BIT=true` enables 128-bit trace ids when the config key is absent. Context propagation is handled by `TextCodec` using the `uber-trace-id` header in `trace:span:parent:flags` hex form, with `uberctx-` prefixed baggage headers; setting `propagation: b3` swaps in `B3Codec` for `X-B3-*` interoperability, which matters when a Python hop has to travel alongside Zipkin-instrumented or [httpx](/httpx/)-based clients.

The archive status is not a footnote. The README declares the library deprecated, states there will be no new releases, and directs users to OpenTelemetry, whose Jaeger exporter and OTLP path replace this UDP Thrift wire entirely. For new code, that migration is the correct answer; for code already in production, understanding this client is still the only way to explain its traces.

## Honest Limits

The design is honest about UDP: datagrams can be lost, reordered or dropped by the kernel, and the client will never tell you. Loss is only visible as a gap between `jaeger:finished_spans` and what the agent receives. The queue is bounded by design, so a slow or blocked agent turns into silent drops counted in `jaeger:reporter_spans{result=dropped}` rather than backpressure — an intentional trade that keeps application latency flat.

Tag truncation is aggressive: 1,024 characters for values and 4,096 for tracebacks, with no warning at the call site. Large exception payloads quietly become partial strings. Remote sampling is another soft spot: if the agent's HTTP endpoint is unreachable, the client keeps the last strategy forever, so a percentage change made in the UI may never reach a pod that lost network access to the agent.

Finally, the project is archived. There will be no security fixes, no support for newer Python releases beyond what the pinned dependencies allow, and no response to issues. It remains a clean, small reference implementation of OpenTracing-era tracing and a useful map for reading other clients, but it is not a foundation for new instrumentation.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "Jaeger Client for Python, Line by Line: Spans, Sampling and UDP Thrift",
  "description": "Inside the archived jaeger-client-python tracer: how a root span is sampled, queued, Thrift-encoded and sent as one UDP datagram to the local Jaeger agent.",
  "datePublished": "2026-12-09",
  "dateModified": "2026-12-09",
  "author": { "@type": "Person", "name": "PyShine" },
  "publisher": { "@type": "Organization", "name": "PyShine", "logo": { "@type": "ImageObject", "url": "https://pyshine.com/assets/img/logo.png" } },
  "mainEntityOfPage": { "@type": "WebPage", "@id": "https://pyshine.com/jaeger-client-python/" },
  "image": "https://pyshine.com/assets/img/diagrams/jaeger-client-python/jaegertracing-jaeger-client-python-overview-architecture.svg"
}
</script>
