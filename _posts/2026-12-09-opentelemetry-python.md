---
layout: post
title: "OpenTelemetry Python Source Tour: How the API/SDK Split Turns No-Op Spans Into Real Traces"
description: "Follow opentelemetry-python from abstract API spans to SDK recording, sampling, BatchSpanProcessor and contextvars propagation, with verified line numbers."
date: 2026-12-09
header-img: "img/post-bg.jpg"
permalink: /opentelemetry-python/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/opentelemetry-python/open-telemetry-opentelemetry-python-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Observability]
keywords: opentelemetry python, opentelemetry-api, opentelemetry-sdk, tracer provider, span processor, contextvars, distributed tracing, python observability, w3c traceparent
author: "PyShine"
---

You add tracing to a service. You install `opentelemetry-api` because some library pulled it in, you create a tracer, you wrap a request in `start_as_current_span`, and you ship it. A week later the trace backend is still empty. The spans look fine in logs, the code runs without errors, and nobody can explain why nothing arrives. This is the single most common OpenTelemetry Python failure, and it is not a bug: the API package is designed to succeed silently while recording nothing at all.

The second surprise comes when you open your virtualenv. Both `opentelemetry-api` and `opentelemetry-sdk` install into the same `opentelemetry` namespace, and `from opentelemetry import trace` resolves to whichever provider won a one-shot global installation race at import time. Understanding what your process actually holds means reading both packages together, because they cooperate through the same module names, the same `Context`, and the same `Span` contract.

This tour follows the real tree on `main` (clone commit `9a2feb6`, both packages at `1.47.0.dev`) and cites full paths from the repository root. Nothing below is inferred from documentation; every symbol and line number was checked in the source.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/opentelemetry-python/open-telemetry-opentelemetry-python-overview-architecture.svg" alt="OpenTelemetry Python overview: API no-op span, ProxyTracerProvider, SDK TracerProvider, sampler, recording span and batch export chain" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The two-package architecture: the API defines contracts and silent fallbacks, while the SDK provides the tracer provider, sampler, recording span and background exporter.</em></p>

Reading the overview from left to right: the API package owns the abstract `Span` and its no-op twin, the proxy provider stands in until an SDK provider is installed, and from there the SDK generates identifiers, asks a sampler, builds either a recording span or a `NonRecordingSpan`, and finally hands ended spans to a batch processor that drains them from a bounded queue.

* [Span (abstract), L60](https://github.com/open-telemetry/opentelemetry-python/blob/main/opentelemetry-api/src/opentelemetry/trace/span.py#L60)
* [NonRecordingSpan, L522](https://github.com/open-telemetry/opentelemetry-python/blob/main/opentelemetry-api/src/opentelemetry/trace/span.py#L522)
* [SpanContext, L439](https://github.com/open-telemetry/opentelemetry-python/blob/main/opentelemetry-api/src/opentelemetry/trace/span.py#L439)
* [ProxyTracerProvider, L247](https://github.com/open-telemetry/opentelemetry-python/blob/main/opentelemetry-api/src/opentelemetry/trace/__init__.py#L247)
* [NoOpTracer.start_span, L475](https://github.com/open-telemetry/opentelemetry-python/blob/main/opentelemetry-api/src/opentelemetry/trace/__init__.py#L475)
* [sdk TracerProvider, L1377](https://github.com/open-telemetry/opentelemetry-python/blob/main/opentelemetry-sdk/src/opentelemetry/sdk/trace/__init__.py#L1377)
* [sdk Tracer.start_span, L1254](https://github.com/open-telemetry/opentelemetry-python/blob/main/opentelemetry-sdk/src/opentelemetry/sdk/trace/__init__.py#L1254)
* [BatchSpanProcessor.on_end, L217](https://github.com/open-telemetry/opentelemetry-python/blob/main/opentelemetry-sdk/src/opentelemetry/sdk/trace/export/__init__.py#L217)

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/opentelemetry-python/open-telemetry-opentelemetry-python-architecture.svg" alt="Detailed OpenTelemetry Python architecture: API trace surface, context and propagation, SDK trace, export chain, resource and span limits" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Detail view: abstract span types, the proxy tracer path, contextvars storage, sampler hierarchy, recording span lifecycle and the shared batch processor.</em></p>

## One Namespace, Two Packages

The API package declares `name = "opentelemetry-api"` in `opentelemetry-api/pyproject.toml`, and the SDK declares `name = "opentelemetry-sdk"`. They are published independently but released in lockstep: the SDK pins `opentelemetry-api == 1.47.0.dev` in `opentelemetry-sdk/pyproject.toml#L30`, and `eachdist.ini#L13` sets the shared version once. That pin is the practical reason a mismatched pair breaks: the abstract classes changed shape between minor releases, and the SDK subclasses them directly.

Inside the API, `opentelemetry-api/src/opentelemetry/trace/span.py` defines a contract of nine abstract methods on `Span` (`end`, `get_span_context`, `set_attributes`, `set_attribute`, `add_event`, `update_name`, `is_recording`, `set_status`, `record_exception`). The SDK's recording span in `opentelemetry-sdk/src/opentelemetry/sdk/trace/__init__.py` subclasses it, so any missing override fails at import time rather than in production.

The global installation is deliberately one-shot. `_TRACER_PROVIDER_SET_ONCE = Once()` sits in `opentelemetry-api/src/opentelemetry/trace/__init__.py#L547`, and `set_tracer_provider` funnels through `_set_tracer_provider`, which logs "Overriding of current TracerProvider is not allowed" when the race is lost (`#L584`). Before that happens, `get_tracer_provider` returns `_PROXY_TRACER_PROVIDER` (`#L549`, `#L602`), and `ProxyTracerProvider.get_tracer` either forwards to the real provider or hands out a `ProxyTracer` that resolves later (`#L256`). This is why library code can call `trace.get_tracer(__name__)` at import time and still end up with the application's SDK: the proxy object is a promissory note, not a dead end.

The tests mirror this split: `opentelemetry-api/tests/trace/test_defaultspan.py` covers the no-op behavior, while `opentelemetry-sdk/tests/trace/test_sampling.py` covers decisions. There is no single installed package that contains both layers, which is exactly why `pip show` alone rarely explains a silent tracer.

## From No-Op Spans to Recording Spans

`NonRecordingSpan` is short enough to read in full. It stores one `SpanContext` (`opentelemetry-api/src/opentelemetry/trace/span.py#L528`), `get_span_context` returns it (`#L531`), `is_recording` returns `False` (`#L534`), and every mutator is a literal `pass` (`#L537` through `#L578`). No error, no warning, no log line. The API's `NoOpTracer.start_span` is equally quiet: it reads the current span from the passed context (`opentelemetry-api/src/opentelemetry/trace/__init__.py#L489`), returns that same `NonRecordingSpan` if the parent already is one (`#L490`), returns `INVALID_SPAN` when the parent context is not a real `SpanContext` (`#L499`), and otherwise constructs a new `NonRecordingSpan` carrying the parent's context (`#L501`). A child span in a no-op setup therefore keeps propagating a valid trace id while recording nothing.

`SpanContext` is a tuple subclass, not a dataclass (`opentelemetry-api/src/opentelemetry/trace/span.py#L439`). `__new__` computes `is_valid` by comparing the trace and span ids against `INVALID_TRACE_ID` and `_TRACE_ID_MAX_VALUE` (`#L466`) and stores six fields in the tuple (`#L470`). Immutability is enforced by overriding `__setattr__` and `__delattr__` to log and ignore (`#L509`, `#L512`). The flags vocabulary is three constants: `DEFAULT = 0x00`, `SAMPLED = 0x01`, `RANDOM_TRACE_ID = 0x02` (`#L214`), so a sampled flag is one bit in a byte that also carries where the id came from.

The SDK provider constructor in `opentelemetry-sdk/src/opentelemetry/sdk/trace/__init__.py#L1380` decides everything that matters: the active processor defaults to `SynchronousMultiSpanProcessor()` (`#L1392`), the id generator defaults to `RandomIdGenerator()` (`#L1394`), the resource defaults to `Resource.create({})` (`#L1398`), the sampler falls back to `sampling._get_from_env_or_default()` (`#L1402`), and `OTEL_SDK_DISABLED` is read once into `self._disabled` (`#L1405`). It also registers an `atexit` shutdown hook (`#L1411`) and an `os.register_at_fork` hook that rebuilds the tracer lock and merges process-dependent resource attributes in the child (`#L1416`, `#L1425`).

`Tracer.start_span` (`#L1254`) is the pivot from no-op to real. It reads the parent span context from the current context (`#L1271`), returns a `NonRecordingSpan` immediately when the provider is disabled (`#L1277`), generates a fresh trace id only when there is no valid parent (`#L1280`), and then calls `self.sampler.should_sample(...)` with the context, trace id, name, kind, attributes and links (`#L1292`). The sampled bit is set from the decision (`#L1294`), the span context is constructed with a new span id (`#L1308`), and only when `decision.is_recording()` is true does it build the real `_Span` with resource, limits and instrumentation scope (`#L1319`, `#L1326`); otherwise it returns a `NonRecordingSpan` with the freshly minted context (`#L1346`).

Ending is where data becomes visible. `Span.end` (`#L1032`) records `end_time`, runs `_on_ending` callbacks, freezes attributes by setting `_immutable = True` (`#L1053`), and then calls `self._span_processor.on_end(self._readable_span())` (`#L1054`). Everything the processor sees is a `ReadableSpan`, a read-only projection, so a late mutation cannot corrupt an already-submitted record.

## From a Sampling Coin Flip to the Export Chain

Sampling is a three-valued enum in `opentelemetry-sdk/src/opentelemetry/sdk/trace/sampling.py#L148`: `DROP = 0`, `RECORD_ONLY = 1`, `RECORD_AND_SAMPLE = 2`, with `is_recording()` true for the latter two and `is_sampled()` true only for `RECORD_AND_SAMPLE` (`#L156`, `#L159`). This is the detail most tutorials miss: a span can be recorded locally and still not be exported, which is exactly how `AlwaysRecordSampler` counts every span in a service without raising the sampling rate.

Built-in samplers are small and composable. `TraceIdRatioBased` (`#L245`) derives a deterministic threshold from the trace id so the same trace is treated identically in every process, and `ParentBased` (`#L298`) delegates to separate samplers for root, remote-parent and local-parent cases. `BatchSpanProcessor` in `opentelemetry-sdk/src/opentelemetry/sdk/trace/export/__init__.py#L143` checks that flag twice: `on_end` returns early unless `span.context.trace_flags.sampled` is true (`#L218`), then hands the span to the shared batch machinery (`#L220`).

The batching layer is shared with logs. `BatchProcessor.__init__` in `opentelemetry-sdk/src/opentelemetry/sdk/_shared_internal/__init__.py#L84` creates a `collections.deque([], max_queue_size)` (`#L104`) and a daemon thread named `OtelBatch{exporting}RecordProcessor` (`#L105`), then registers a fork hook that clears the queue in the child (`#L117`). `emit` rejects data after shutdown (`#L197`), warns "Queue full, dropping" once the deque is at capacity (`#L203`), and `appendleft`s the newest item (`#L207`) while waking the worker only when the queue crosses `max_export_batch_size` or the delay is zero (`#L208`). Defaults come from four constants at `#L41`: a 5000 ms schedule delay, a 512 item export batch, a 30000 ms timeout and a 2048 item queue.

The worker loop (`#L154`) waits on an `Event` rather than sleeping blindly, clears the event before exporting (`#L165`), and picks a batch strategy from whether the wait was interrupted. Export happens under a lock (`#L176`), pops the oldest records from the back of the deque (`#L188`), and catches every exporter exception, logging it and moving on (`#L191`). There is no retry and the popped batch is gone, which is a deliberate availability trade-off and a real source of missing spans in flaky networks.

## From Thread-Local State to ContextVars

Propagation is where the two packages meet most intimately. `Context` in `opentelemetry-api/src/opentelemetry/context/context.py#L10` is a `dict` subclass whose mutators all raise `ValueError` (`#L11`), so a context snapshot can be shared across threads and coroutines without copying. `ContextVarsRuntimeContext` (`contextvars_context.py#L11`) wraps exactly one `ContextVar` named `current_context` (`#L19`) and maps `attach` to `set` returning a token (`#L21`), `get_current` to `get` (`#L30`), and `detach` to `reset` (`#L34`).

Spans ride inside that context under a private key. `opentelemetry-api/src/opentelemetry/trace/propagation/__init__.py#L9` creates `_SPAN_KEY` with `create_key("current-span")`; `set_span_in_context` writes the span with `set_value` (`#L20`), and `get_current_span` (`#L24`) reads it back, returning `INVALID_SPAN` when the value is missing or not a `Span` (`#L36`). That sentinel is itself a `NonRecordingSpan` built from `INVALID_SPAN_CONTEXT` (`span.py#L594`). The `use_span` context manager in `opentelemetry-api/src/opentelemetry/trace/__init__.py#L611` is the glue: it attaches the context, yields, then detaches the token in `finally` and ends the span when `end_on_exit` is set. Because `attach` and `detach` are token-based, nesting and exceptions unwind correctly even in async code.

Across process boundaries the W3C propagator takes over. `TraceContextTextMapPropagator` (`opentelemetry-api/src/opentelemetry/trace/propagation/tracecontext.py#L19`) parses `traceparent` with a regex demanding two hex version chars, 32 hex trace id chars, 16 hex span id chars and two flag chars (`#L24`), and caps the header at 512 characters (`#L28`). `CompositePropagator` (`propagators/composite.py#L14`) chains it with baggage extraction so one carrier round-trip restores both.

## Honest Limits

The no-op design is friendly but blunt. A child of a `NonRecordingSpan` inherits a valid `SpanContext`, so `span.get_span_context().is_valid` is `true` and trace ids look healthy while `is_recording()` is `False`. Code that checks only validity will believe it is tracing. Check `is_recording()` instead.

The global provider cannot be swapped after the first successful `set_tracer_provider`, and the warning goes to the logging module, which many services configure to drop `WARNING` output from library namespaces. Test fixtures that install a provider in one test and a different one in the next will silently keep the first.

Batching is lossy by construction: the queue drops new items when full, the worker pops before exporting, and exporter errors are swallowed with a log line. The export timeout is also not wired yet — both `opentelemetry-sdk/src/opentelemetry/sdk/trace/export/__init__.py#L179` and `_shared_internal/__init__.py#L100` carry the comment that there is no way to pass a timeout through to export. If you need guaranteed delivery, that guarantee lives in your collector or backend, not here.

Finally, this tour covers traces only. Metrics and logs mirror the same split — an API package of interfaces and no-ops, an SDK package of implementations — but their internals differ enough that mapping trace concepts onto them will mislead you. If you are comparing this with adjacent Python infrastructure, the same contextvar discipline shows up in [uvicorn](/uvicorn/), the request-scoped state model in [starlette](/starlette/), and the metric naming conventions you will pair with traces in [prometheus](/prometheus/).

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "OpenTelemetry Python Source Tour: How the API/SDK Split Turns No-Op Spans Into Real Traces",
  "description": "A source-level tour of opentelemetry-python: abstract API spans, the SDK tracer provider, sampling decisions, BatchSpanProcessor and contextvars propagation.",
  "datePublished": "2026-12-09",
  "dateModified": "2026-12-09",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "logo": {"@type": "ImageObject", "url": "https://pyshine.com/assets/img/logo.png"}},
  "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/opentelemetry-python/"},
  "image": "https://pyshine.com/assets/img/diagrams/opentelemetry-python/open-telemetry-opentelemetry-python-overview-architecture.svg"
}
</script>
