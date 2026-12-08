---
layout: post
title: "structlog Source Tour: How a Processor Chain Turns logger.info() Into Structured Columns"
description: "A verified source tour of structlog: how get_logger builds a lazy proxy, BoundLoggerBase runs a processor chain, and ConsoleRenderer prints columns."
date: 2026-12-09
header-img: "img/post-bg.jpg"
permalink: /structlog/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/structlog/hynek-structlog-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Observability]
keywords: structlog, structured logging, python logging, processor chain, contextvars, ConsoleRenderer, observability
author: "PyShine"
---

Every backend engineer eventually inherits a service whose only observability is a stream of `INFO:root:user 42 did a thing` lines. The first incident is fine; the second arrives with a request to count yesterday's occurrences, and suddenly you are writing a regex, then a parser, because one developer logged a dict with `repr` and another logged comma-separated prose. Logs were supposed to be data. Strings made them disposable.

structlog exists to fix that specific disappointment. Instead of asking you to subclass a formatter and hope the framework calls it, it promises that a logging call produces a plain dictionary, and a list of ordinary functions turns that dictionary into whatever you want at the edge. That one decision changes everything downstream: serialize to JSON, render console columns, redact secrets, or attach request identifiers by composing small callables you can unit-test in isolation.

This tour walks the real `hynek/structlog` tree on branch `main`. We will follow one call from the moment `get_logger` hands you an object to the moment bytes reach stdout, citing the files and line numbers that actually do the work. The point is not to sell the library; it is to show you why its shape is different, and where that shape still asks you to make a decision. Projects like [attrs](/attrs/) and [pytest](/pytest/) share this author's taste for small, typed cores, and structlog applies the same philosophy to observability.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/structlog/hynek-structlog-overview-architecture.svg" alt="structlog architecture overview showing the public API, core machinery, context handling, processor library, rendering layer and stdlib integration" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>The six regions of structlog: a thin public API, a small core, context handling, the processor library, the rendering/output layer, and the standard-library bridge.</em></p>

Reading the overview from left to right:

- [merge_contextvars, L82](https://github.com/hynek/structlog/blob/main/src/structlog/contextvars.py#L82) copies every `structlog_`-prefixed `ContextVar` into the event dict as the first default processor.
- [add_log_level, L61](https://github.com/hynek/structlog/blob/main/src/structlog/_log_levels.py#L61) writes the `level` key from the method name, mapping `exception` to `error`.
- [BoundLoggerLazyProxy, L306](https://github.com/hynek/structlog/blob/main/src/structlog/_config.py#L306) defers building the real bound logger until the first attribute access.
- [_process_event, L123](https://github.com/hynek/structlog/blob/main/src/structlog/_base.py#L123) copies context, adds the event, then folds the dict through every processor in order.
- [make_filtering_bound_logger, L86](https://github.com/hynek/structlog/blob/main/src/structlog/_native.py#L86) returns a static, per-level logger class whose disabled methods are bare `return None`.
- [JSONRenderer, L321](https://github.com/hynek/structlog/blob/main/src/structlog/processors.py#L321) delegates to a `json.dumps`-compatible serializer with a fallback handler.
- [ConsoleRenderer, L550](https://github.com/hynek/structlog/blob/main/src/structlog/dev.py#L550) turns the remaining keys into aligned, colored columns.
- [PrintLogger, L39](https://github.com/hynek/structlog/blob/main/src/structlog/_output.py#L39) performs the final `print(..., flush=True)` under a per-file lock.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/structlog/hynek-structlog-architecture.svg" alt="structlog detailed architecture: lazy proxy to BoundLoggerBase, the processor library, contextvars store, ConsoleRenderer column formatters and stdlib integration" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>The detailed view: one lazy proxy, one base class, a library of callables, and two rendering paths (console and JSON) that share the same event dict.</em></p>

## One dict, not a formatter tree

The core contract lives in `_base.py`. `BoundLoggerBase.__init__` at line 52 stores exactly three things: the wrapped logger, the processor iterable, and the context. There is no formatter registry, no handler list, no filter chain object. A bound logger is an immutable context carrier, and `bind()` at line 74 returns a new instance whose context is a copy with new values merged in.

That immutability is why structlog composes so well with frameworks: a child logger handed to a request handler cannot leak its bound `request_id` into another coroutine. The price is allocation, since every `bind()` builds a new object and context dict. For high-volume paths the library nudges you toward context variables instead.

The actual work happens in `_process_event` at `_base.py:123`. It copies the context at line 168, updates it with keyword arguments at line 169, and only then attaches the event string at lines 171-172. The loop at lines 173-174 is the entire architecture:

```python
for proc in self._processors:
    event_dict = proc(self._logger, method_name, event_dict)
```

Every processor receives the same three arguments and returns whatever the next one expects. The first processor sees a dict; the last one usually returns a string or bytes, and lines 176-185 normalize that into `(*args, **kwargs)` for the wrapped logger. A processor may also raise `structlog.DropEvent`, and `_proxy_to_logger` at line 193 catches it and returns `None`. That is how filtering and sampling are expressed: not as a configuration flag, but as a callable that refuses to pass the event on.

Because processors are just callables, the same `add_log_level` function serves both a structlog-native logger and a stdlib adapter; there is no hierarchy to satisfy, which is why the library stays small while offering a large surface.

## From logger.info() to Colored Columns

Here is the concrete journey of a single `logger.info("x", k=v)` call, traced through verified code.

First, `get_logger()` in `_config.py` at line 117 does almost nothing: it returns `wrap_logger(None, ...)` at line 146, and `wrap_logger` at line 158 constructs a `BoundLoggerLazyProxy` at line 194. No logger is created yet. The proxy's `__getattr__` at lines 419-429 is the trigger: the first time you ask for `.info`, it calls `self.bind()`, which assembles a real class from configuration at lines 353-395. That is also where `cache_logger_on_first_use` can replace `bind` with a closure at line 393 so later calls skip the assembly.

Second, the assembled class is `make_filtering_bound_logger(0)` by default (`_config.py` line 61). In `_native.py`, that function at line 86 resolves string levels at lines 132-133 and returns a pre-built class from `LEVEL_TO_FILTERING_LOGGER` at line 282. Six classes are created eagerly at lines 275-280, so their identity is stable and they can be pickled.

Third, `info` is one of those methods. For a level at or above the threshold, `_make_filtering_bound_logger` at line 158 generates a function at lines 174-177 that interpolates `%`-style args and calls `_proxy_to_logger`. For levels below the threshold, `make_method` at lines 169-170 returns `_nop` and `_anop`, which are literal `return None` functions defined at lines 39 and 43.

Fourth, `_proxy_to_logger` calls `_process_event`, which builds the dict: a copy of the bound context, the keyword arguments, and `event`. With the default configuration, the dict then passes through the six processors listed in `_config.py` at lines 40-59: `merge_contextvars`, `add_log_level`, `StackInfoRenderer()`, `set_exc_info`, `TimeStamper(fmt="%Y-%m-%d %H:%M:%S", utc=False)`, and finally `ConsoleRenderer(...)`.

`merge_contextvars` at `contextvars.py:82` calls `contextvars.copy_context()` at line 94 and, for each `structlog_`-prefixed variable, inserts a `setdefault` at line 98. `add_log_level` at `_log_levels.py:61` sets `event_dict["level"]` at line 79. `TimeStamper` at `processors.py:470` injects a formatted timestamp.

Finally `ConsoleRenderer.__call__` at `dev.py:933` takes over. It pops `stack`, `exception` and `exc_info` at lines 936-938, then builds the key-value list at lines 940-947 by walking `self.columns` and popping each column's key. The column order was fixed earlier by `_configure_columns` at line 853: timestamp, level, event, `logger`, and `logger_name`, assembled at lines 886-916. The result is joined at line 950 and returned as a single string. `PrintLogger.msg` at `_output.py:110` then writes it with `print(..., flush=True)` at line 116, guarded by one lock per file from `WRITE_LOCKS` at line 25. That is the whole trip: dict in, colored line out.

## Context without a thread-local

The original way to share request context in Python was `threading.local`, and structlog still ships `threadlocal.py` for compatibility. But threads are the wrong unit under `asyncio`, where many tasks share one thread. `contextvars.py` replaces the single thread-local dict with one `ContextVar` per key: `_CONTEXT_VARS` at line 50 is a module-level mapping, and `bind_contextvars` at lines 119-145 sets a variable per key and returns tokens for `reset_contextvars`.

This design explains the isolation promise: `get_contextvars` at line 53 walks `copy_context()` and strips the `structlog_` prefix at line 64, returning only this library's keys. Because each key owns its own variable, a task cannot erase another task's unrelated values. Async frameworks such as [Starlette](/starlette/) that already run one task per request get request-scoped logging almost for free.

The default `merge_contextvars` has one subtle property worth knowing: it uses `setdefault` at line 98, so an explicit bound value beats a context variable. That ordering is deliberate. If you bind `user_id` on a logger, a stale context variable cannot overwrite it. If you want the opposite priority, reorder your processors; the chain has no hidden opinion about precedence.

## Static loggers that cost nothing when disabled

A logging library is judged partly on what it does when logging is off. structlog's native path is unusually literal about this. In `_native.py`, the generated class is produced by `type(...)` at lines 267-271, with a dictionary of methods assembled at lines 250-261. Every level gets a synchronous method and an `async` sibling, plus aliases like `fatal`, `warn` and `msg`. Disabled levels map to `_nop` or `_anop`, so calling `debug` below the threshold is a function call that returns `None`; there is no string formatting and no dict construction.

The async methods at lines 179-202 and `alog` at lines 218-248 capture `exc_info` early, stash the calling thread and frame, copy the context, and run the real logging call in an executor. That is why callsite information still works under `asyncio`, a feature called out in the `contextvars.py` docstring at lines 14-15.

The trade-off is immutability of level: because the class is chosen once at configuration time, you cannot raise or lower the level at runtime the way `logging.Logger.setLevel` allows. The docstring at `_native.py:102-111` says this plainly and points to the stdlib integration when dynamic levels matter. That is an honest boundary, not an oversight.

## Honest Limits

structlog is not a drop-in replacement for `logging` in every codebase. If you depend on `logging` handlers, `dictConfig`, or third-party libraries that log through the standard module, you end up in `stdlib.py`, where `BoundLogger` at line 156 and `ProcessorFormatter` at line 1015 bridge the two worlds. That bridge is well built, but `ProcessorFormatter` runs structlog processors on a `LogRecord`, so ordering and context semantics can surprise people who expect one model.

The typed surface is thinner than the marketing suggests. `typing.py` defines `BindableLogger` at line 129 and `FilteringBoundLogger` at line 149 as Protocols, which gives editors useful hints, but the actual method set on a generated class is created at runtime. Static analyzers see the Protocol, not the generated dict. If you rely on `mypy` to prove a weird alias exists, you may be disappointed.

Performance claims deserve context too. The native path is fast because it avoids dict construction for disabled levels, but an enabled call still copies context and runs every configured processor; a generous processor list can cost more than the stdlib equivalent. The project also requires Python 3.10 or newer (`pyproject.toml` at line 13). Within those limits the design is coherent: one dict, one ordered set of callables, and an output layer you can swap without touching business logic. That is a better inheritance story than a formatter tree.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "structlog Source Tour: How a Processor Chain Turns logger.info() Into Structured Columns",
  "datePublished": "2026-12-09",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "description": "A verified source tour of structlog: how get_logger builds a lazy proxy, BoundLoggerBase runs a processor chain, and ConsoleRenderer prints columns."
}
</script>
