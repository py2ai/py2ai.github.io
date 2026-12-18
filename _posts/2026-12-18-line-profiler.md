---
layout: post
title: "line_profiler and kernprof: How Line-by-Line Python Profiling Works"
description: "Inside pyutils/line_profiler 5.1: how kernprof, bytecode block hashing, PEP 523 code caches and RDTSC ticks turn Python line events into per-line timings."
date: 2026-12-18
header-img: "img/post-bg.jpg"
permalink: /line-profiler/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/line-profiler/pyutils-line-profiler-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Profiling]
keywords: line_profiler, kernprof, line-by-line profiling, Python profiling, Cython profiler, RDTSC, sys.monitoring, PEP 523, per-line timings, performance optimization
author: "PyShine"
---

You already know the function is slow, because a call-count profiler told you so. What it did not tell you is which of the eleven lines inside that function quietly eats 60 percent of the wall clock. So you reach for `line_profiler`, decorate the function with `@profile`, and get a table with a row per source line: hits, total time, per-hit time, percent of the function. That table is the difference between rewriting a loop and rewriting the wrong function.

The tool is old and everywhere — `pyutils/line_profiler` is the maintained continuation of Robert Kern's original, and release 5.1.0 is what ships on PyPI today. It is also one of the more interesting small codebases in the ecosystem, because it wants a Python-level event (a line started executing) but refuses to pay Python-level prices for it. The answer is a Cython extension that keeps timings in raw C++ vectors, a code-object cache borrowed from PEP 523 scratch space, and a timer that reads the CPU's timestamp counter.

This is a source tour of that machinery — real files, real tree, at the commit this article was written against. If you write performance-sensitive Python it is worth reading, because every decision there is one you may eventually face: how to hash a code block, how to know that time has passed, and how to keep the measurement cheaper than the thing measured.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/line-profiler/pyutils-line-profiler-overview-architecture.svg" alt="Overview of pyutils/line_profiler: kernprof and the @profile decorator feed a Cython LineProfiler, which maps code blocks through hashes and caches to per-block timing entries driven by trace callbacks and a high-resolution timer" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Overview: two entry points converge on a Cython LineProfiler; the block registry resolves a code object to its timing data, and the callbacks charge elapsed ticks to whichever line was running.</em></p>

Reading the overview from left to right:

- [main, L817](https://github.com/pyutils/line_profiler/blob/main/kernprof.py#L817) parses flags, finds the script, and picks a profiler before user code runs.
- [_kernprof_overwrite, L314](https://github.com/pyutils/line_profiler/blob/main/line_profiler/explicit_profiler.py#L314) swaps the module-level decorator for a live profiler, so decorated functions never change.
- [LineProfiler, L1040](https://github.com/pyutils/line_profiler/blob/main/line_profiler/_line_profiler.pyx#L1040) is the compiled core owning per-block entries and the per-thread manager.
- [add_function, L220](https://github.com/pyutils/line_profiler/blob/main/line_profiler/_profiler_base.pyx#L220) extracts the code object, pads duplicate bytecode, and registers every line number.
- [compute_block_hash, L231](https://github.com/pyutils/line_profiler/blob/main/line_profiler/_line_profiler.pyx#L231) hashes `co_code`, falling back to the code object when every byte is zero, as Cython functions look.
- [get_block, L350](https://github.com/pyutils/line_profiler/blob/main/line_profiler/_line_profiler.pyx#L350) resolves a code object to its `Block` with one scratch-slot read, hashing only on a stale generation.
- [inner_trace_callback, L1499](https://github.com/pyutils/line_profiler/blob/main/line_profiler/_line_profiler.pyx#L1499) is the hot path: it reads the timer and adds the delta to the previous line.
- [get_stats, L1426](https://github.com/pyutils/line_profiler/blob/main/line_profiler/_line_profiler.pyx#L1426) converts raw ticks into the `LineStats` mapping the formatter prints.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/line-profiler/pyutils-line-profiler-architecture.svg" alt="Detailed structure of line_profiler: entry and config, the Python facade, Cython core classes, the block registry with Block ProfileEntry LineIndex and LastLine, the two trace backends, the timer layer and the reporting layer" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Detail: the same flow with the data structures exposed — one <code>Block</code> per bytecode hash, one <code>ProfileEntry</code> per profiler that touched it, and a <code>LineIndex</code> mapping line numbers to slots in a plain array.</em></p>

## Two backends, one hot path

Modern CPython offers two ways to observe line execution, and this project ships both. On 3.12 and newer the default is `sys.monitoring`: the profiler claims a tool id, registers callbacks for `LINE` and for the exit events `RETURN` and `YIELD`, and receives bytecode offsets it converts to line numbers. On older interpreters — and optionally on newer ones via `LINE_PROFILER_CORE` — it falls back to legacy tracing on `PyEval_SetTrace`, with a frame-evaluation hook in `eval_frame_hook.h` that narrows tracing to frames whose code is actually profiled.

Neither backend contains the measurement logic. Both funnel into the same inline function, `inner_trace_callback`, which looks up the block, walks its entries, skips profilers not active on this thread, resolves the line to a slot, and only then reads the clock. The source is blunt about why: the timer is expensive, so it is read once for the event and again to restart the stopwatch, and never for events nobody wants.

On the monitoring side, `on_line_event` returns `sys.monitoring.DISABLE` for locations no profiler cares about. That is a real optimisation: after the first dispatch CPython stops calling the callback at that offset entirely, and the profiler counts what it disabled so it can hand the locations back on shutdown.

## Hashing a code block without hashing it twice

The registry is keyed by a hash of the bytecode, not by code-object identity, so two functions compiled from the same source share one set of timings instead of fighting over two half-filled tables. `compute_block_hash` walks the byte string looking for a non-zero byte. Find one and the block is Python bytecode, hashed as `hash(co_code)`; find none and the object is a Cython stand-in, hashed as `hash(code)`.

Sharing creates a collision problem, solved with padding. If two distinct functions compile to identical bytecode, a profile of one would be polluted by the other, so `add_function` strips trailing NOP bytes, consults a class-level `_all_paddings` dictionary keyed by the stripped bytes, and appends one more two-byte NOP per subsequent occupant. Other instances that already registered the function still expect the old bytecode, so padding accounts for every instance sharing the base bytes, and all of them get their code object replaced.

The reverse direction is not a dictionary either. `compute_line_hash` is literally `block_hash ^ linenum`, documented as "fairly simple, and could use some improvement" but fast enough; and inside a block the line-to-slot mapping is an array plus a small index.

## From a hash map to two pointer dereferences

The header `_profile_data.hpp` summarises the redesign: instead of hash maps keyed by (code block, line number) hashes, each profiler's data for each code block is an array of per-line timings found through a small index, and code objects find their block through a pointer cached on themselves.

`LineIndex` is the compromise inside that. A block's lines are usually dense, so a table indexed by `lineno - first_line` is ideal — one subtraction and one array read. But decorators, generated code and padded functions can spread a dozen real lines across thousands, leaving a table mostly empty. So the index starts dense and converts to a sorted vector of (line number, slot) pairs, binary-searched, whenever the span exceeds `MAX_SPAN_PER_LINE` (four) entries per registered line plus `MIN_DENSE_SPAN` (64). The sparse lookup is marked `noinline` so the inlined fast path stays small.

`ProfileEntry` keeps three things a naive design would fold into one map. `lineless` holds the negative line numbers `PyCode_Addr2Line` returns for bytecode belonging to no line — exception handlers, generator plumbing, the padding above — so bookkeeping stays consistent without making ordinary functions look pathologically sparse. `last_lines` holds one `LastLine` per running frame, and `threads` remembers which thread idents ever had one. Each `LastLine` carries the ident, a frame key (the frame pointer, so recursive calls do not overwrite their parents' stopwatches), the slot of the running line, and the tick when it started.

The cache making lookup constant-time is `CodeCache`, malloc'd and attached to the code object through PEP 523's scratch-slot API — `PyUnstable_Eval_RequestCodeExtraIndex(free_code_cache)` stores the free function, `PyUnstable_Code_GetExtra` retrieves it. It holds a generation counter, the hash it was built from, and a possibly-null block pointer. When blocks are added or removed, `_blocks_generation` increments, invalidating every cache at once without walking the heap. If another extension already took all the scratch slots, the profiler warns and hashes on every event — slower, still correct.

## From clock_gettime to RDTSC: the timer

Here is the number that explains why `timers.c` exists. On x86-64 Linux, reading the CPU's timestamp counter costs roughly 7 nanoseconds; `clock_gettime` costs roughly 17. There are two reads per line event. The file says so in a comment, then implements the fast path with `__rdtsc()` fenced by `LFENCE`, because RDTSC is not serialising and could otherwise be reordered ahead of the code it is meant to bound.

Trusting the counter is not free, and the calibration code is where the engineering shows. `calibrate_tsc` takes `TSC_CALIBRATION_MEASUREMENTS` (5) timed windows against `CLOCK_MONOTONIC_RAW`, over up to `TSC_CALIBRATION_ATTEMPTS` (15) attempts, each window between 0.2 and 2 milliseconds, rejecting the result unless every factor lands within `TSC_CALIBRATION_MAX_UNCERTAINTY` — one part in a thousand — of the first. The header budgets the whole thing at about 1.5 ms, which is why it is deferred until the first profiler is created rather than paid at import. If the kernel later stops using the TSC as its clock source, `hpTimerIsReliable` notices and `get_stats` warns that timings may be off.

Windows fills the same slot with `QueryPerformanceCounter`; other platforms get `clock_gettime` or `gettimeofday`. The rest of the codebase never knows which one it got — it just adds and subtracts `PY_LONG_LONG` values and multiplies by a unit at reporting time.

## Running it without touching your code

Two workflows dominate. `kernprof` wraps an existing script: it injects a profiler into `builtins.__dict__['profile']`, executes the script, and writes a text report plus an `.lprof` file that `python -m line_profiler` can re-examine later. The decorator workflow writes `from line_profiler import profile`, decorates what matters, and switches on with `LINE_PROFILE=1`. In that mode nothing is profiled by default — decorators stay in the source and cost nothing until asked for numbers.

The wrappers are not restricted to plain functions: `add_callable` handles properties, static methods, class methods and already-decorated objects, and `add_module` walks a module namespace. Results are `LineStats` objects supporting `__add__` and `__iadd__`, so several runs can be summed before printing — the honest way to get stable numbers out of a noisy machine.

Formatting is deliberately boring until you install `rich`. `show_func` lazily imports `rich.syntax`, `rich.table` and `rich.console`, falling back to hand-rolled column arithmetic only when the import fails — the difference between a tool you use once and one you keep in the repo.

Cython support is worth knowing about too. `find_cython_source_file` walks up from the compiled module to find the original `.pyx`, `get_code_block` reads source lines around `co_firstlineno`, and the profiler registers a synthetic line range, because Cython functions have no real bytecode to disassemble. That is what makes projects like [Cython itself](/cython/) measurable at line granularity, and it is also why the rendering work in [rich](/rich/) matters here — forty numbers are only useful if you can read them.

## Honest Limits

Line-level timing is wall-clock attribution between two events, so everything that makes attribution ambiguous shows up. The time charged to line N includes whatever happens before line N+1 starts, so a call to a fast helper and a call to a slow one look identical if entering the call is cheap. Async and multi-threaded code are documented as giving unexpected or absent results: last-line records are per thread, but a coroutine that yields across a wait bills its elapsed time to whatever line resumed it. Cython recursive calls lose their inner times, because Cython functions have no frames of their own under `sys.monitoring`.

Overhead is real and uneven. Two timer reads per line event at 7 nanoseconds is nothing beside a line doing real work, and roughly a rounding error beside one that is not — which is exactly the failure mode, because the measurement inflates precisely the cheap lines you hoped to rule out. Free-threaded builds disable the optimisation entirely, since the design relies on the GIL serialising access to the registry and the caches; the source says so in a long comment rather than pretending otherwise.

The biggest limit is the one no profiler can fix: a line profile shows where time went on the input you happened to run. Different shapes exercise different branches, and a line that dominates one workload can be irrelevant in another. That is where test generation pays for itself — a property-based harness such as [hypothesis](/hypothesis/) hands the profiled function a spread of inputs a hand-written script never would, and the table is more trustworthy when it came from more than one shape. Measure, change one thing, measure again; the table is a map, not a verdict.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "line_profiler and kernprof: How Line-by-Line Python Profiling Works",
  "description": "A source tour of pyutils/line_profiler 5.1: how kernprof, bytecode block hashing, PEP 523 code caches and RDTSC ticks turn Python line events into per-line timings.",
  "datePublished": "2026-12-18",
  "dateModified": "2026-12-18",
  "author": { "@type": "Person", "name": "PyShine" },
  "publisher": { "@type": "Organization", "name": "PyShine" },
  "mainEntityOfPage": "https://pyshine.com/line-profiler/",
  "image": "https://pyshine.com/assets/img/diagrams/line-profiler/pyutils-line-profiler-overview-architecture.svg"
}
</script>
