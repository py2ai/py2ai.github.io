---
layout: post
title: "sentry-python Internals: How a Flask Exception Becomes a Sentry Envelope"
description: "Trace sentry-python from a Flask exception hook to a serialized Envelope on the wire, with verified Client, Scope, sampling and transport line numbers."
date: 2026-12-09
header-img: "img/post-bg.jpg"
permalink: /sentry-python/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/sentry-python/getsentry-sentry-python-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Observability]
keywords: sentry-python, sentry sdk python, error tracking, observability, python tracing, before_send, envelope, scope
author: "PyShine"
---

You add `sentry_sdk.init(dsn=...)` to a Python service, deploy it, and an hour later an exception that used to vanish into a log file is sitting in a dashboard with a stack trace, request headers, breadcrumbs and a release tag. The two-line setup hides a surprising amount of machinery: a client object, two context-local scopes, a callback chain, a sampling decision, a custom container format, an outbound queue and a background thread. When something does not arrive — or arrives without the tag you set — knowing which of those stages dropped it is the difference between a five-minute fix and an afternoon of guesswork.

The `sentry-python` package is the official Python SDK from Sentry. It is a pure-Python library: a compact core in six or seven files plus a long tail of framework integrations that patch Django, Flask, FastAPI, Starlette, Celery, SQLAlchemy, Redis and dozens of other libraries. This tour walks the real `master` tree, and every file, symbol and line number below was checked against the cloned source rather than assumed.

The most useful way to understand an error-reporting SDK is to follow one exception all the way out. So this post does that: a Flask 500 goes from the framework's signal, through `Scope.apply_to_event`, through sampling and `before_send`, into an `Envelope`, and finally onto a worker thread that speaks HTTP. Along the way we cover what `init()` actually wires up, why version 3.x has no `Hub`, and where the honest failure modes are.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/sentry-python/getsentry-sentry-python-overview-architecture.svg" alt="sentry-python overview: init and api feed a Client and Scope; the Client builds an Envelope that HttpTransport hands to a BackgroundWorker; tracing and framework integrations attach at the edges" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The overview: entry points on the left, the Scope/Client core in the middle, and the Envelope-to-worker wire path on the right, with tracing and integrations as side inputs.</em></p>

Reading the overview from left to right:

- [`_init`, L46](https://github.com/getsentry/sentry-python/blob/master/sentry_sdk/_init_implementation.py#L46) constructs a `Client` and attaches it to the global scope.
- [`capture_event`, L703](https://github.com/getsentry/sentry-python/blob/master/sentry_sdk/client.py#L703) is the single funnel where every error event is sampled, prepared and wrapped.
- [`Scope`, L168](https://github.com/getsentry/sentry-python/blob/master/sentry_sdk/scope.py#L168) stores tags, user, contexts and the breadcrumb buffer.
- [`apply_to_event`, L1539](https://github.com/getsentry/sentry-python/blob/master/sentry_sdk/scope.py#L1539) merges that scope data into the outgoing event dictionary.
- [`Envelope`, L21](https://github.com/getsentry/sentry-python/blob/master/sentry_sdk/envelope.py#L21) is the header-plus-items container that serializes to bytes.
- [`HttpTransport`, L688](https://github.com/getsentry/sentry-python/blob/master/sentry_sdk/transport.py#L688) adds rate-limit tracking and a worker to the abstract transport.
- [`BackgroundWorker`, L50](https://github.com/getsentry/sentry-python/blob/master/sentry_sdk/worker.py#L50) is the thread that drains a bounded queue of send callbacks.
- [`start_span`, L133](https://github.com/getsentry/sentry-python/blob/master/sentry_sdk/traces.py#L133) creates the performance spans that ride alongside errors.
- [`setup_once`, L62](https://github.com/getsentry/sentry-python/blob/master/sentry_sdk/integrations/flask.py#L62) is how the Flask integration installs its exception hook.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/sentry-python/getsentry-sentry-python-architecture.svg" alt="sentry-python detail: framework integrations produce events, Scope and Client prepare them, sampling and before_send gate them, Envelope and HttpTransport deliver them through a BackgroundWorker" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: eight clusters, from framework hooks through the scope merge, the sampling and callback gates, the envelope model, and the transport/worker pair.</em></p>

## What init() really builds

`_init` is small enough to read in one sitting. It registers an agent-hint exit hook, then does `client = sentry_sdk.Client(*args, **kwargs)` and `sentry_sdk.get_global_scope().set_client(client)`. That is the whole wiring step: one client object becomes the destination for every event produced by the process. The `Client` constructor at line 256 of `client.py` parses options, normalizes the DSN and chooses a transport; everything downstream reads those options rather than a global configuration object.

Option handling is also more defensive than it looks. `_get_options` at line 85 accepts a DSN either as the first positional argument or as a keyword, and at line 107 falls back to the `SENTRY_DSN` environment variable when neither is supplied. `make_transport` at line 1108 of `transport.py` then picks the implementation: `HttpTransport` is the default at line 1120, `AsyncHttpTransport` is selected only when the `transport_async` experiment is on, an event loop is already running, and the `AsyncioIntegration` is installed (lines 1123–1139); a custom transport instance or subclass overrides the choice at lines 1147–1150; and a transport is instantiated only when a DSN is actually present, at line 1154. Passing `dsn=None` therefore leaves you with a client that accepts captures and quietly does nothing.

The scoping model is where long-time users get surprised. There is no `hub.py` in this tree, because version 3.x removed the `Hub` abstraction. Instead `scope.py` defines two `ContextVar` objects: `_isolation_scope` at line 100 and `_current_scope` at line 106. `get_current_scope()` at line 285 and `get_isolation_scope()` at line 309 return per-task state, which means async tasks and threads get isolation without an explicit push/pop dance. The practical consequence: `push_scope`/`pop_scope` from 2.x tutorials are the wrong mental model, and a tag set inside one `asyncio` task does not leak into a sibling task.

## From a Flask 500 to bytes on the wire

This is the part worth memorizing, because it tells you exactly where an event can disappear.

The integration's `setup_once` connects Flask's `got_request_exception` signal to its own `_capture_exception` handler at line 80 of `flask.py`. When Werkzeug lets a 500 bubble, the handler at line 210 runs `event_from_exception` (line 213) with `mechanism={"type": "flask", "handled": False}`. `event_from_exception` lives at line 1143 of `utils.py` and returns `(event, hint)`; the hint carries the original exception object, which is what a `before_send` callback later inspects. The integration then calls `sentry_sdk.capture_event(event, hint=hint)` at line 220.

That public function is a thin shim: `api.py` line 142 forwards to `get_current_scope().capture_event(...)` at line 148. `Scope.capture_event` at line 1104 delegates to the client, and the real work starts in `_Client.capture_event`.

The order of operations inside that method is the most instructive detail in the SDK. It first calls `_should_capture` at line 721 (DSN present, client enabled, not ignored), assigns an `event_id` if missing at line 726, then calls `_prepare_event` at line 728. Only after preparation does it call `_should_sample_error` at line 740. In other words, `before_send` runs before the sampling decision: an event that ends up discarded by `sample_rate` still paid the cost of every user callback. That ordering is deliberate — sampling can look at the fully enriched event — but it is the opposite of what most people assume.

Inside `_prepare_event` (line 457), the pivotal call is `scope.apply_to_event(event, hint, self.options)` at line 471. That is where tags, user, request data, contexts and breadcrumbs are merged, and where a returned `None` from an event processor stops the chain (the client report is recorded on the scope). Later in the same method, the `before_send` option is selected at line 554 — `before_send_check_in` for cron check-ins, `before_send` otherwise — and invoked at line 562. If it returns `None`, the transport records a lost event with reason `before_send` at line 576.

Back in `capture_event`, the event is wrapped: `Envelope(headers=headers)` at line 756, `envelope.add_event(event_opt)` at line 760, then attachments are appended as extra items, and finally `self.transport.capture_envelope(envelope)` at line 772. `HttpTransport.capture_envelope` (line 662 of `transport.py`) defines a `send_envelope_wrapper` closure and calls `self._worker.submit(...)` at line 671; if the queue is full, it falls back to `self.on_dropped_event("full_queue")` at line 672 rather than blocking the request thread.

Serialization happens on the worker side. `Envelope.serialize` at line 112 reuses `serialize_into` at line 103: it writes the JSON header, a newline, then each item in turn. `Item` at line 181 owns its own headers and payload reference, so an event, an attachment and a session can share one envelope without being re-encoded together.

## Sampling, callbacks and the scope merge

Sampling is one function, `_should_sample_error` at line 619 of `client.py`. If an `error_sampler` callable exists it is called first; otherwise the static `sample_rate` option is used. The actual decision at line 633 is `not_in_sample_rate = sample_rate < 1.0 and random.random() >= sample_rate`. A dropped event is reported through `self.transport.record_lost_event("sample_rate", ...)` at line 660, which is why the dashboard can show client-side drops separately from network failures. Invalid or raising samplers default to keeping the event, a fail-open choice that is easy to miss.

The scope merge deserves its own note because it is where most "my tag is missing" bugs live. `add_breadcrumb` at line 864 appends into a ring buffer bounded by `DEFAULT_MAX_BREADCRUMBS = 100` in `consts.py` at line 82. When the buffer overflows, `apply_to_event` trims the list and `_prepare_event` reconstructs the pre-truncation count from `scope._n_breadcrumbs_truncated`, so the payload can report that older entries were dropped. `set_tag` at line 751 and `set_context` at line 787 mutate the scope, not the client, which is why scope lifetime — current versus isolation — determines what ends up in the event.

## Transport, rate limits and the worker

`transport.py` has a layered design. `Transport` at line 100 is the abstract contract with `capture_envelope` at line 116 and a no-op body. `HttpTransportCore` at line 187 holds the queue and rate-limit state; `BaseHttpTransport` at line 616 adds the sync request path; `HttpTransport` at line 688 and `AsyncHttpTransport` at line 789 are the two concrete variants. Queue size defaults to `DEFAULT_QUEUE_SIZE = 100` in `consts.py` at line 81, and the sync variant builds a `BackgroundWorker` with that capacity at line 655.

Rate limiting is parsed from response headers, not guessed. `_parse_rate_limits` at line 169 splits `X-Sentry-Rate-Limits` on commas and colons into `(category, timestamp)` pairs, and the transport also honors the `Retry-After` header at line 311 for 429 responses. State is stored in `_disabled_until` at line 198 and consulted by `_is_rate_limited` at line 430, which the submit path uses alongside the worker-full check at line 439. If either says no, the envelope is dropped locally with a recorded reason rather than retried forever.

The worker itself is a plain thread with a bounded queue. `BackgroundWorker` at line 50 subclasses `Worker` from line 19, and `submit` at line 140 returns `False` when the queue is full, which is exactly the signal the transport uses for `on_dropped_event`. Shutdown flushes through `flush` and kills the worker at line 611, so a process that exits without a flush can lose whatever is still queued.

## Tracing and the integration surface

Performance data uses a different entry point but the same delivery path. `start_span` at line 133 of `traces.py` creates a `Span` (line 166), and when tracing is disabled it returns a `NoOpSpan` (line 598) so call sites stay cheap. Spans carry a transaction item into the same `Envelope`, which is why error and performance data share a transport. `tracing_utils.py` supplies the glue: `record_sql_queries` at line 102 and the HTTP request helpers used by the integrations.

The integrations are the wide edge of the package. `flask.py` is a single module, and our [Flask source tour](/flask-source/) covers the request lifecycle it hooks into. Django is a package under `sentry_sdk/integrations/django/` ([Django internals](/django/)); Celery ([task runtime](/celery/)) and Redis are packages too; Starlette, FastAPI, httpx, logging and SQLAlchemy are modules. Each one follows the same shape: a `setup_once` classmethod that patches library internals, then handlers that build an event and call the public capture API. That shared shape is why a bug in one integration rarely implies a bug in the core — and why version-pinning matters, since the patches attach to specific library internals.

## Honest Limits

First, the worker model means delivery is asynchronous by default. A `SIGKILL` or an unclean interpreter exit can drop the queue; only an explicit flush gives you a guarantee. Second, sampling runs after `before_send`, so a heavy callback still executes for events that will be discarded. Third, the serializer is depth-limited and truncates oversized values rather than failing the whole event, which can make a payload look incomplete in the dashboard. Fourth, `AsyncHttpTransport` needs a running event loop; outside one it logs a warning and records the items as lost instead of buffering them. Fifth, integrations are monkeypatches against third-party internals, so an upgrade of Django, Flask or SQLAlchemy can silently disable a hook until the SDK catches up. Finally, the 3.x scoping model is genuinely different from 2.x: code that relied on `Hub.current` needs a migration, not a one-line rename. None of these are reasons to avoid the SDK — they are the boundaries you should know before you blame the network for a missing event.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "sentry-python Internals: How a Flask Exception Becomes a Sentry Envelope",
  "description": "Trace sentry-python from a Flask exception hook to a serialized Envelope on the wire, with verified Client, Scope, sampling and transport line numbers.",
  "datePublished": "2026-12-09",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "url": "https://pyshine.com"},
  "mainEntityOfPage": "https://pyshine.com/sentry-python/"
}
</script>
