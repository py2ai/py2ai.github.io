---
layout: post
title: "VizTracer Internals: How a Python Function Call Tracer Records a Million Events"
description: "Inside viztracer: a 1,000,000-slot C ring buffer, RDTSC clock calibration with 20 ns steps, socket-based multiprocess collection, and Perfetto rendering."
date: 2026-12-18
header-img: "img/post-bg.jpg"
permalink: /viztracer/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/viztracer/gaogaotiantian-viztracer-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Profiling]
keywords: viztracer, python function call tracer, python profiling, chrome trace event format, perfetto, sys.monitoring, rdtsc timestamp, ring buffer profiler, free threading profiling, source code tour
author: "PyShine"
---

A request handler slows down once every few minutes and `cProfile` answers with a table of cumulative seconds. The table tells you `load_context` takes forty milliseconds; it cannot tell you whether those milliseconds went into the ORM query, into building a dict, or into a regex that backtracked. Sampling profilers will not answer it either, because a five-millisecond sample interval is wider than the event you are hunting.

VizTracer takes the other trade: record every function call and every return, with a timestamp, and draw them as a timeline. What you get is a Chrome Trace Event Format file that opens in Perfetto, where a call stack is a stack of nested rectangles and a slow frame is a visible gap. That trade is only affordable because the recording path is a C extension that appends a node to a preallocated array and does nothing else.

Reading the code is worth the effort because every decision in it exists to keep that append cheap: how the ring buffer overwrites itself, how timestamps stay strictly increasing on hardware counters that occasionally repeat a value, and how a forked child hands its fragment back to a parent that never sees its memory. This tour follows `master` of gaogaotiantian/viztracer, and every file, symbol and line below was checked against the tree.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/viztracer/gaogaotiantian-viztracer-overview-architecture.svg" alt="VizTracer overview: CLI and VizTracer class feeding the C Tracer object, EventNode ring buffer, RDTSC clock helpers, the ReportServer socket collector, ReportBuilder merging fragments, and the Perfetto viewer served from web_dist" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The runtime layers of viztracer: a Python front end configures a C Tracer object, whose profile hook writes EventNodes into a fixed-size ring; the buffer is dumped as trace events, collected over a socket when child processes are involved, merged by ReportBuilder, and finally served to a bundled Perfetto front end.</em></p>

Reading the overview from left to right:

- [`VizTracer.__init__`, L40](https://github.com/gaogaotiantian/viztracer/blob/master/src/viztracer/viztracer.py#L40) — the public class, whose `tracer_entries` argument defaults to one million and becomes the size of the C array.
- [`--tracer_entries`, L65](https://github.com/gaogaotiantian/viztracer/blob/master/src/viztracer/main.py#L65) — the CLI flag documented in the source as the "size of circular buffer", the same number surfaced to users.
- [`TracerObject`, L106](https://github.com/gaogaotiantian/viztracer/blob/master/src/viztracer/modules/snaptrace.h#L106) — the C struct holding `buffer`, `buffer_head_idx`, `buffer_tail_idx`, `check_flags` and a per-tracer TLS key.
- [`get_next_node`, L107](https://github.com/gaogaotiantian/viztracer/blob/master/src/viztracer/modules/snaptrace.c#L107) — the allocation-free append that every recorded call goes through.
- [`get_ts`, L53](https://github.com/gaogaotiantian/viztracer/blob/master/src/viztracer/modules/snaptrace.c#L53) — the timestamp wrapper that repairs duplicate clock reads.
- [`get_system_ts`, L44](https://github.com/gaogaotiantian/viztracer/blob/master/src/viztracer/modules/quicktime.h#L44) — the header-inline hardware clock read used on the hot path.
- [`tracer_dump`, L1864](https://github.com/gaogaotiantian/viztracer/blob/master/src/viztracer/modules/snaptrace.c#L1864) — writes the ring to disk as JSON, emitting process and thread metadata rows first.
- [`ReportServer.collect`, L109](https://github.com/gaogaotiantian/viztracer/blob/master/src/viztracer/report_server.py#L109) — the selector loop that accepts one connection per process and waits for stragglers.
- [`PerfettoHandler.do_GET`, L69](https://github.com/gaogaotiantian/viztracer/blob/master/src/viztracer/viewer.py#L69) — serves the trace file and source text to the bundled viewer.

The detail diagram below opens the same system one level down:

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/viztracer/gaogaotiantian-viztracer-architecture.svg" alt="VizTracer detail: command line and rcfile handling, patch and attach entry paths, VizTracer API objects such as VizEvent and VizCounter, the EventNode union and ring index math, quicktime calibration, ReportServer socket plumbing, ReportBuilder merge and template rendering, and the Perfetto web assets" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail map: entry points on top, the C capture layer with its node union and clock helpers in the middle, and the two output paths at the bottom — a single-file HTML report and a local server that feeds the shipped Perfetto build.</em></p>

## From sys.setprofile to sys.monitoring

The documentation states the rule plainly in `limitations.rst`: the tracer uses `sys.setprofile()` before Python 3.12 and `sys.monitoring` after it. The code agrees. `tracer_start` asks the interpreter version, and on 3.12 and later calls `enable_monitoring`, while the older path installs `threading.setprofile` and then `PyEval_SetProfile`. That single branch explains why a viztracer session conflicts with coverage tools and with any other profiler that claims the same hook, and why the docs warn about it.

`enable_monitoring` reserves tool id 2 through `use_tool_id`, frees and re-claims it if it is already taken, then walks a static `callback_table` mapping nine interpreter events to vectorcall callbacks: `PY_START`, `PY_RESUME`, `PY_THROW`, `PY_RETURN`, `PY_YIELD`, `PY_UNWIND`, `CALL`, `C_RETURN` and `C_RAISE`. Each event is turned into a bit with a shift, registered individually, and the union of all bits is passed to a single `set_events` call at the end. When `ignore_c_function` is set, the three C events are skipped during the walk rather than filtered afterwards.

Filtering is where most of the per-call cost sits, so it runs before any node is claimed. `tracer_pycall_callback` bails out when the thread is paused, when an ignore depth counter is positive, or when the stack is deeper than `max_stack_depth`; the flag word it consults is maintained by attribute setters, so flipping `max_stack_depth` from Python toggles `SNAPTRACE_MAX_STACK_DEPTH` rather than recompiling anything. Library-internal frames are excluded by comparing the code object's filename against the tracer's own directory prefix, using a helper that compares raw bytes when the string is compact ASCII and falls back to `PyUnicode_Tailmatch` for names containing lone surrogates. Setting `trace_self` turns that check off so the profiler can profile itself.

## One million slots, and what happens when they fill

`EventNode` is a tagged union, not a class hierarchy: a node type, a 64-bit timestamp, a thread id, and one of five payload structs. The type enum has six members — event, function entry/exit, instant, counter, object and raw — and the function entry/exit payload carries the arguments, the return value, a union that is either a code object or a module/method descriptor pair, a duration and the asyncio task that owned the call.

Appending never allocates. `get_next_node` takes the slot at `buffer_tail_idx`, advances the tail by hand, and wraps it with a comparison instead of a modulo, which the comment says is faster. When the new tail meets the head, the head is advanced too: the oldest node is overwritten in place, `clear_node` drops its references, and the entry counter is not incremented, so `total_entries` counts what survived. The overwrite is not hidden. `tracer_dump` recomputes the overflow condition from the head and tail indices and writes `overflow: true` into `viztracer_metadata`, so a timeline that looks suspiciously short is a file that says why.

The dump path writes JSON with `fprintf`, not with a serializer: it opens the file, prints `{"traceEvents":[`, emits a process-name metadata row and one thread-name row per entry in the metadata list, then walks the ring from head to tail. Durations, instants, counters and object events become the `X`, `i`, `C` and `B` phases of the trace format. The opposite direction exists too: `tracer_load` builds the same data as Python objects, with the key strings `ph`, `cat`, `pid`, `tid`, `ts`, `dur`, `name` and `args` interned once as `PyUnicode` values and reused for every event, which is the kind of detail that only matters when you have four million of them.

## Clocks that repeat themselves

A profiler cannot resolve finer than its clock, and `clock_gettime` costs enough to show up in a per-call trace. So the default on x86 is `__rdtsc()`, selected by a macro in `quicktime.h` that also covers MSVC's `intrin.h` and GCC's `x86intrin.h`, with `QueryPerformanceCounter` on Windows and `clock_gettime_ns` against `CLOCK_MONOTONIC_RAW` on macOS as fallbacks.

Cycles are not nanoseconds. `calibrate_quicktime` takes a thousand paired readings, each pair bracketing a nanosecond read with two cycle reads so the midpoint can be estimated, divides one by the other, sorts the thousand ratios and keeps the median as `ts_to_ns_factor`. The median matters because the outliers are exactly the samples where the thread was preempted between the two reads. `system_ts_to_ns` then applies that factor against a fixed origin, and the origin itself is re-measured every time `get_base_time_ns` is called, because the gap between a monotonic counter and the epoch clock drifts by a few parts per million and can be stepped by NTP.

The remaining problem is that a hardware counter can return the same value twice in a row, which produces zero-length events that render as invisible slivers and confuse any code that assumes ordering. `get_ts` compares each reading against the previous one and, if it did not advance, invents a value twenty nanoseconds later — the comment justifies the number by noting that twenty nanoseconds is roughly how long the fallback clock read takes, and notes that Windows, where the unit is too coarse to add one, is exempted from the nudge.

## From a socket per process to a Perfetto timeline

Everything above describes one process. Real programs fork, and a child's ring buffer dies with it. The fix is the `ReportServer`: a socket on a loopback port, started as a subprocess with a pipe for stdout, which the parent reads only after the first connection has reported — a comment in `collect` explains that reading earlier would block on a full pipe and stop the server from accepting children. Each accepted connection is registered with a selector and receives a single newline as an acknowledgement. Clients send a zlib-compressed JSON envelope with a `payload` string and an `output_file`, and the server decompresses, parses twice, and appends the inner report to a list.

`ReportBuilder.combine_json` then merges the fragments: the first report keeps its `traceEvents` list and every later one is extended into it, the `overflow` flag is sticky across all of them, `baseTimeNanoseconds` is taken from whichever fragment carries one, and the `file_info` maps are merged key by key. `align_events` optionally shifts timestamps so a run starts at zero, using the C-side sync marker when one was recorded. Serialisation has two modes: with `minimize_memory` the standard library encoder streams straight to the file, otherwise the whole trace becomes one string first, and a `json` module that resolved to [orjson](/orjson/) wins either way. The repository's [pytest](/pytest/) suite round-trips saved reports through this builder and asserts on individual trace event fields.

Source display is the last trick. `prepare_json` scans every duration event, parses the `function (path:line)` name format with a regular expression, reads the file once with `tokenize.open`, and stores the text plus its line count in `file_info`, letting a report show real source for every frame without shipping a debugger. Frozen modules are resolved by importing them and following `__file__`. The HTML output is a `string.Template` substitution into `trace_viewer_embedder.html`, with the trace JSON inlined, and `</script>` inside string data is rewritten as `<\/script>` so a docstring cannot terminate the script element early.

## Honest Limits

Per-call tracing is not free and the project does not pretend otherwise. Every recorded call costs a timestamp read, a filter comparison and a node write, so code with tens of millions of calls per second slows down by a factor that a sampler would not impose. The ring buffer bounds memory but not truth: once it wraps, the beginning of the run is gone, and although the file is flagged, a long session produces a timeline that starts mid-way through.

Conflicts are structural. On older interpreters the tracer owns `sys.setprofile`, so it cannot coexist with coverage measurement or a second profiler, and the doc file says so. Programs that end through `os._exit` never reach the save path, which is documented as a known trap; WSL1 has a clock resolution bad enough that the docs simply recommend upgrading. Free-threaded [CPython](/cpython/) builds are supported through a per-tracer mutex in the critical sections, but that serialisation is real contention when many threads record at once.

Finally, all line numbers here point at `master` as of this reading, and the extension is a moving target: the struct definitions and the callback table are the two places to look first when something does not line up. If you plan to build on this rather than read it, treat the JSON shape as the stable interface — `traceEvents` plus `viztracer_metadata` — and everything C-side as private.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "VizTracer Internals: How a Python Function Call Tracer Records a Million Events",
  "description": "Inside viztracer: a 1,000,000-slot C ring buffer, RDTSC clock calibration with 20 ns steps, socket-based multiprocess collection, and Perfetto rendering.",
  "datePublished": "2026-12-18",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "keywords": "viztracer, python function call tracer, chrome trace event format, perfetto, sys.monitoring, rdtsc, ring buffer",
  "articleSection": "Profiling"
}
</script>
