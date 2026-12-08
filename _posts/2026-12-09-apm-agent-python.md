---
layout: post
title: "Elastic APM Python Agent Internals: Client, Tracer and Transport Thread Explained"
description: "A source tour of elastic/apm-agent-python 6.26.3: how the Client wires the Tracer, how ContextVars track spans, and how the transport thread ships gzip NDJSON."
date: 2026-12-09
header-img: "img/post-bg.jpg"
permalink: /apm-agent-python/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/apm-agent-python/elastic-apm-agent-python-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Observability]
keywords: elastic apm python agent, apm-agent-python source, elasticapm Client, Tracer Transaction Span, disttracing traceparent, elastic apm transport, apm python instrumentation, web framework instrumentation
author: "PyShine"
---

When an endpoint that used to answer in 40 ms starts taking 900 ms, the trace view tells you more in ten seconds than an afternoon of print statements: one transaction, six database spans, one outbound HTTP call, and a gap where nobody expected a gap. Getting that view requires an agent that hooks a framework without editing application code, remembers which span is active inside threads and coroutines, and ships the result without stalling the request. `elastic/apm-agent-python`, the Python agent behind Elastic APM, does all three in a few thousand lines split across a deliberately small set of modules.

The repository is flatter than the AWS-style agents many people expect. There is no top-level `client.py` and no `instrument/` directory. `elasticapm/base.py` holds the `Client`; `elasticapm/traces.py` holds `Transaction`, `Span`, `Tracer` and the `capture_span` helper; `elasticapm/context/` holds the execution context; `elasticapm/instrumentation/` holds the patch machinery plus one module per instrumented library; `elasticapm/contrib/` holds framework glue for Django, Flask, Starlette, ASGI and Celery; and `elasticapm/transport/` holds the background sender. The version checked out here is 6.26.3 from `elasticapm/version.py`, and `setup.cfg` still declares `python_requires = >=3.6, <4`.

The interesting part is not any single file. It is the contract between them: instrumentation never edits a request handler, the context never relies on thread locals when context variables exist, and the network never runs on the request thread. Once you see those three boundaries, the rest of the agent reads like a set of small, testable pieces.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/apm-agent-python/elastic-apm-agent-python-overview-architecture.svg" alt="Elastic APM Python agent overview: Client, Tracer, Transaction, Span, execution context, instrumentation register, processors and transport" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>Overview of the agent: the Client owns the Tracer and the Transport, instrumentation feeds span events into the context-bound Transaction, and the transport thread is the only component that performs I/O.</em></p>

Reading the overview from left to right:

- [Client, L65](https://github.com/elastic/apm-agent-python/blob/main/elasticapm/base.py#L65) is constructed once, reads `Config`, loads the processors, and builds both the `Tracer` and the transport.
- [begin_transaction, L297](https://github.com/elastic/apm-agent-python/blob/main/elasticapm/base.py#L297) is the public entry point; it is a thin guard that delegates to the tracer only when `config.is_recording` is true.
- [execution_context, L62](https://github.com/elastic/apm-agent-python/blob/main/elasticapm/traces.py#L62) is a module-level singleton created by `init_execution_context()` before any tracing class is defined.
- [Tracer.begin_transaction, L940](https://github.com/elastic/apm-agent-python/blob/main/elasticapm/traces.py#L940) makes the sampling decision and returns a `Transaction` that is then bound to the current execution context.
- [Transaction._begin_span, L278](https://github.com/elastic/apm-agent-python/blob/main/elasticapm/traces.py#L278) reads the active parent span from the context, enforces the span budget, and activates the new span.
- [capture_span.handle_exit, L1113](https://github.com/elastic/apm-agent-python/blob/main/elasticapm/traces.py#L1113) ends the span and, if the block raised, stamps the exception with the span id at L1129.
- [Transport.queue, L102](https://github.com/elastic/apm-agent-python/blob/main/elasticapm/transport/base.py#L102) performs a non-blocking put and silently drops the event when the queue is full.
- [HTTPTransport.send, L74](https://github.com/elastic/apm-agent-python/blob/main/elasticapm/transport/http.py#L74) POSTs the gzipped NDJSON body with `Content-Type: application/x-ndjson` set at L84.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/apm-agent-python/elastic-apm-agent-python-architecture.svg" alt="Detailed Elastic APM Python agent architecture: client, tracing core, execution context, instrumentation modules, framework contrib and transport thread" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>Detail view: every arrow that ends in the transport crosses a thread boundary, and every arrow into a span passes through the same parent lookup in the execution context.</em></p>

## The client is a wiring harness, not a worker

`Client.__init__` at `elasticapm/base.py` L96 does almost no tracing work of its own. It validates and wraps configuration (`Config` at L118, `VersionedConfig` at L129), registers a logging record factory unless disabled (L132-L143), assembles transport kwargs including the processor list (L149-L156), resolves the configured transport class with `import_string` (L165), and stores it under `_thread_managers["transport"]` (L168). Then it builds the `Tracer` with three callbacks: a frame collector, a frame processor that honors `source_lines_*` and `collect_local_variables`, and `queue_func=self.queue` (L181-L205). Metrics are registered next (L208-L216), `compat.atexit_register(self.close)` guarantees a flush on interpreter exit (L217), and only then does `start_threads()` run (L226).

`start_threads` (L231) is worth reading because it explains a whole class of production surprises. It compares `os.getpid()` with a stored `_pid`; when the value changes, meaning the process forked, it restarts every thread manager in `start_stop_order`. The transport sets that order to `sys.maxsize` (`transport/base.py` L92) so it always starts last and stops first. A worker preload model that forks after the client was created therefore does not inherit a dead queue.

`capture()` (L246), `capture_message()` (L264) and `capture_exception()` (L272) all funnel into `queue()` (L288), which calls `start_threads()` again as a cheap guard against fork, then hands the event dict to the transport. `close()` (L334) stops the managers in reverse order and clears the `CLIENT_SINGLETON` global that `get_client()` returns.

## Where the current transaction lives

The context stack is chosen at import time. `init_execution_context()` in `elasticapm/context/__init__.py` probes for gevent and eventlet monkeypatching of `threading.local` and, when it finds either, returns the `ThreadLocalContext` from `elasticapm/context/threadlocal.py`. Otherwise it imports `ContextVarsContext` from `elasticapm/context/contextvars.py` and falls back to thread locals if `contextvars` is missing entirely.

`ContextVarsContext` (L41) holds two context variables: the transaction, and the span stack. The stack is an immutable tuple, so activation is `spans + (span,)` (L80) and deactivation is `spans[0:-1]` (L98). That detail matters for async code: a task created inside a request inherits a snapshot of the tuple and cannot corrupt the parent's stack by popping a span it did not push. It also means a task created before the request sees an empty stack, which is exactly the behavior you want when a background worker reuses a thread.

`Tracer.end_transaction` consumes the transaction with `execution_context.get_transaction(clear=True)` (L1005), so the end of a request cannot be recorded twice even if a framework fires two finishing hooks.

## From an inbound request to a queued transaction

Take a Starlette app. `ASGITracingMiddleware.__call__` (`elasticapm/contrib/asgi.py` L71) ignores anything whose scope type is not `http` (L72), wraps `send` so the response status can be inspected (L75), and checks `should_ignore_url` (L79). It then calls `client.begin_transaction(transaction_type="request", trace_parent=TraceParent.from_headers(headers))` (L81) and derives a transaction name from the method and URL (L82). For methods in `HTTP_WITH_BODY` it drains `receive()` into a buffer (L83-L102) that it replays to the app, so body capture does not consume the request. The request context is attached at L104. On an exception the middleware calls `capture_exception()` (L111), sets result `HTTP 5xx` (L112), marks the outcome as failure (L113), and re-raises; the `finally` block always calls `end_transaction()` (L117). [Flask](/flask-source/) reaches the same client through signals instead: `request_started` begins the transaction (`contrib/flask/__init__.py` L183-L186) and `request_finished` defers the end until the response is closed with `response.call_on_close(self.client.end_transaction)` (L208). Django's [TracingMiddleware](/django/) (`contrib/django/middleware/__init__.py` L134) splits the work between `process_view` (L168) and `process_response` (L172).

Inside the view, a query hits a DB-API cursor proxy. `CursorProxy` (`instrumentation/packages/dbapi2.py` L222) normalizes the SQL into a signature first (`extract_signature` L160, which rewrites `INSERT`/`DELETE`/`UPDATE`/`SELECT` into stable prefixes at L174-L190), then enters `capture_span` with `span_type="db"` (L257-L268). `handle_enter` (`traces.py` L1096) calls `transaction.begin_span`, which lands in `_begin_span` (L278). The parent is whatever `execution_context.get_span()` returns (L293). If that parent is a leaf span, or the transaction has already started `transaction_max_spans` spans (default 500, `conf/__init__.py` L663), the result is a `DroppedSpan` (L296-L299) and only aggregate statistics are kept. Otherwise a real `Span` is created, frames are collected immediately from the tracer callback (L316), and the span becomes active with `execution_context.set_span(span)` (L319).

On the way out, `capture_span.handle_exit` (L1113) sets the outcome from the presence of an exception, ends the span, and copies `span.id` onto the exception as `_elastic_apm_span_id` (L1129). Later, `Exception.capture` (`events.py` L83) reads that attribute at L148-L150 and writes it as the error document's `parent_id`, which is why an error in Kibana lands on the right span rather than floating at transaction level.

When the request finishes, `Tracer.end_transaction` (L997) ends the transaction, drops names that match `transactions_ignore_patterns` (L1010), skips the payload entirely for unsampled transactions against an 8.x APM Server (L1012-L1013), and finally calls `self.queue_func(TRANSACTION, transaction.to_dict())` (L1016). `Transaction.to_dict` (L396) is where the numbers are frozen: microsecond timestamps (L408), `span_count` split into `started` and `dropped` (L411), and dropped-span statistics if any (L413-L423).

## Instrumentation is patching, not wrapping your app

`elasticapm/instrumentation/register.py` is a set of dotted strings. The base set holds 37 classes, a `sys.version_info >= (3, 7)` block adds 21 async ones (L76-L99), and `_wrapper_register` (L104) adds the three framework integrations that only make sense when the `elasticapm` wrapper script launches the process. `get_instrumentation_objects()` (L122) lazily imports each class and caches one singleton per path, so importing a library the app never uses costs nothing at startup.

`instrument()` in `instrumentation/control.py` L39 takes a lock and calls `instrument()` on each object. `AbstractInstrumentedModule.instrument` (`instrumentation/packages/base.py` L124) resolves every `(module, method)` pair with `wrapt.resolve_path` (L142), skips modules that fail to import, refuses to double-wrap an `ElasticAPMFunctionWrapper` (L159), stores the original for `uninstrument()` (L162), and applies the patch with `wrapt.apply_patch` (L164). The wrapper is `functools.partial(self.call_if_sampling, ...)` (L163).

That dispatch function is the performance gate. If `creates_transactions` is set, the module is called unconditionally (L204); this is how `FlaskInstrumentation` patches `Flask.__init__` to attach an `ElasticAPM` instance, and how `StarletteInstrumentation` patches `Starlette.build_middleware_stack` to insert its middleware. For ordinary instrumented calls, the function returns the original immediately when there is no transaction (L207), calls `mutate_unsampled_call_args` when the transaction is unsampled (L209-L211) so trace headers still propagate, and only then enters `call()`. `RequestsInstrumentation` (`packages/requests.py` L36) is a compact example of the last case: it wraps `Session.send` in a leaf `external`/`http` span (L51-L57) and records the status code on the span context (L62).

## The transport thread does the boring work

`Transport.queue` (`transport/base.py` L102) clears a flushed event, then does a non-blocking put on `_event_queue`, catching `_queue.Full` and logging a dropped event rather than blocking the caller. The queue is a `ChilledQueue` (L365) with a hard maximum of 10,000 entries (L242), and the "chill" parameters `queue_chill_count=500` and `queue_chill_time=1.0` (L65-L66) mean the consumer's `not_empty` condition is only notified after 500 items or a second, so a busy service does not pay a context switch per span.

`_process_queue` (L111) is a single loop. It rebuilds metadata once per process (L114) but writes it lazily into the gzip buffer right before the first event (L151), which lets lambda handlers pick up late environment changes. Each event is pulled with a timeout computed from `api_request_time` (default 10 s, `conf/__init__.py` L659) plus jitter (L119-L121), passed through the processor chain in `_process_event` (L196), and serialized as one JSON object per line with `buffer.write(...)` (L152). The buffer itself is a `gzip.GzipFile` over a `BytesIO` (L222) with compress level 5, clamped to the 0-9 range (L80).

Flushing happens on three triggers: a forced flush flag, an elapsed interval, or `api_request_size` (default 768 KiB, `conf/__init__.py` L658) being exceeded (L158-L178). `_flush` (L246) checks `TransportState.should_try()`, closes the gzip stream, and calls `send()`. Failures are not retried immediately: `TransportState` (L334) squares the retry counter capped at 6 (L347), so back-off grows to roughly 36 seconds before another attempt. `start_thread` (L267) spawns the daemon thread named `eapm event processor thread` (L272), and `close()` (L286) enqueues a sentinel and waits on the flushed event for at most one request timeout.

## Honest Limits

The agent is honest about being a guest in other people's processes. All automatic coverage depends on private library details: `wrapt.resolve_path` silently skips a module whose API moved, and the async set only registers on Python 3.7+, so a 3.6 deployment gets much thinner coverage than the register file implies. Context propagation is correct but not magic; a task or thread created outside the request starts with an empty stack, which is why [Celery](/celery/) and RQ have their own contrib modules to reconstruct the trace. Span fidelity has a ceiling: `transaction_max_spans` defaults to 500, and beyond that only aggregated dropped-span statistics survive, so pathological loops look better than they are. Sampling defaults to 1.0, but on APM Server 8.x an unsampled transaction is not sent at all (`traces.py` L1012), which saves ingest at the cost of losing tail latency for the unsampled slice. Frame collection is also not free; `span_stack_trace_min_duration` defaults to 5 ms (`conf/__init__.py` L669) precisely so short spans skip it, yet every DB-API call still pays for SQL signature extraction on the request thread. None of these are defects so much as the price of instrumenting code you do not own, and the source makes each trade-off visible in a single file.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "Elastic APM Python Agent Internals: Client, Tracer and Transport Thread Explained",
  "description": "A source-level tour of elastic/apm-agent-python: Client wiring, ContextVar span tracking, contrib instrumentation and the gzip NDJSON transport thread.",
  "datePublished": "2026-12-09",
  "dateModified": "2026-12-09",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "url": "https://pyshine.com/"},
  "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/apm-agent-python/"},
  "about": {"@type": "SoftwareSourceCode", "name": "apm-agent-python", "codeRepository": "https://github.com/elastic/apm-agent-python", "programmingLanguage": "Python"}
}
</script>
