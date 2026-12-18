---
layout: post
title: "memory_profiler Internals: How Python's Line-by-Line Memory Profiler Samples RSS and Charges Each Line"
description: "Inside memory_profiler: psutil RSS sampling from a forked monitor, a code-object memo table for per-line deltas, the %mprun magics, and the mprof .dat grammar."
date: 2026-12-18
header-img: "img/post-bg.jpg"
permalink: /memory-profiler/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/memory-profiler/pythonprofilers-memory-profiler-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Profiling]
keywords: memory_profiler, python memory profiler, mprof, line by line memory profiling, psutil rss, mprun, memit, memory leak python, source code tour
author: "PyShine"
---

A function handles a 2 MB batch in staging and a 200 MB batch in production, and the memory never comes back. `tracemalloc` insists the allocations are gone; `top` says resident memory climbed and stayed. That gap between what Python thinks is free and what the kernel still counts is where teams stop reasoning and start bisecting with `print(len(cache))`.

memory_profiler attacks that gap from the cheap side. It does not hook the allocator. It reads the resident set size through `psutil`, and when you decorate a function it installs a `sys.settrace` callback that takes one RSS reading per executed line. Two numbers per line and a subtraction — that is the whole trick, and it explains the project's size: `psutil` is the only runtime dependency and the profiler is one module.

The constraints are the opposite of a native profiler's. Every measurement is a syscall, it happens inside the interpreter loop being measured, and the result must survive being written to a flat file by a child process and re-read by a plotting command. This tour follows `master` at `0.61.0`: 1343 lines in `memory_profiler.py`, 952 in `mprof.py`, 22 test modules. Every path, symbol and line number was checked against the checkout.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/memory-profiler/pythonprofilers-memory-profiler-overview-architecture.svg" alt="memory_profiler overview architecture: the mprof command dispatcher, the module CLI and IPython magics as entry points, the memory_usage sampler with its forked MemTimer and _get_memory reading, the LineProfiler with its CodeMap table, backend selection, and the .dat reader feeding show_results" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Overview: three entry points — the mprof console script, the module CLI, the IPython magics — converge on two engines, an interval sampler reading RSS from a forked monitor and a trace profiler charging deltas per line through a memo table, with one backend selector and one text report at the end.</em></p>

Reading the overview from left to right:

- [`mprof.main`, L930](https://github.com/pythonprofilers/memory_profiler/blob/master/mprof.py#L930) — pops the action word, then inserts `--` before negative numbers so `mprof plot -1` works without argparse eating the index.
- [`memory_usage`, L270](https://github.com/pythonprofilers/memory_profiler/blob/master/memory_profiler.py#L270) — the public sampler, with three branches: a callable tuple, a `subprocess.Popen` handle, or a bare pid.
- [`MemTimer.run`, L249](https://github.com/pythonprofilers/memory_profiler/blob/master/memory_profiler.py#L249) — a `multiprocessing.Process` that signals readiness on a pipe, then samples the parent until the pipe stops polling.
- [`_get_memory`, L116](https://github.com/pythonprofilers/memory_profiler/blob/master/memory_profiler.py#L116) — one reading, dispatched to `tracemalloc`, `psutil`, psutil full-info or a `ps v` parse, divided by `2**20`.
- [`LineProfiler.trace_memory_usage`, L797](https://github.com/pythonprofilers/memory_profiler/blob/master/memory_profiler.py#L797) — the `settrace` callback, which treats `call`, `line` and `return` differently so each line is paired with its predecessor.
- [`CodeMap.trace`, L674](https://github.com/pythonprofilers/memory_profiler/blob/master/memory_profiler.py#L674) — the memoization table that turns two readings into an increment, a peak, an occurrence count and the latest value.
- [`MemoryProfilerMagics.mprun`, L902](https://github.com/pythonprofilers/memory_profiler/blob/master/memory_profiler.py#L902) — the notebook magic: resolves `-f` targets, installs the profiler on `builtins`, runs the statement, pages the table.
- [`read_mprofile_file`, L345](https://github.com/pythonprofilers/memory_profiler/blob/master/mprof.py#L345) — the reader that turns `MEM`, `FUNC`, `CHLD` and `CMDLINE` lines back into dictionaries for the plot and peak commands.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/memory-profiler/pythonprofilers-memory-profiler-architecture.svg" alt="memory_profiler detail architecture: mprof commands including run, attach, plot and peak, the sampling core with MemTimer and child-process walking, line tracing with CodeMap and TimeStamper, the mprun and memit magics, the dat file reader, the matplotlib plotters, backend fallbacks and script launch" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail map: five mprof actions, the sampling core and child-process walk that feed them, the trace path with its code map and timestamp recorder, the two magics, the `.dat` reader, the matplotlib front ends, and the backend fallback chain they share.</em></p>

## One RSS reading, five backends

`_get_memory` is a dispatcher, not an algorithm: it builds five closures — `tracemalloc`, `psutil`, `psutil_pss`, `psutil_uss`, `posix` — and calls the one named by the backend. The default is `ps_util_tool`, which resolves `psutil.Process(pid)` and reads `memory_info()[0]`, the first field of the platform tuple, RSS in bytes. The divisor is `_TWO_20 = float(2 ** 20)`, so everything printed is MiB and never bytes.

The full-info backends exist because RSS lies about shared pages. `psutil_pss` and `psutil_uss` route into `_ps_util_full_tool`, which asks for `memory_full_info()` and raises `NotImplementedError` with a link to psutil's docs when a platform cannot supply the metric. That is the right failure — silent substitution would be worse.

`choose_backend` keeps a table of five name and availability pairs, moves a requested name to the front, and walks until something is available. Asking for `tracemalloc` where it is missing lands on `psutil` with a warning; asking for `posix` on Windows always lands elsewhere. The `posix` path is the historical escape hatch: `ps v -p <pid>`, find the `RSS` column index in the header, parse the second row.

A separate process is unavoidable — you cannot sample your own memory while a single thread runs. `memory_usage` creates a `Pipe`, starts a `MemTimer`, and blocks on `parent_conn.recv()` until the child reports it has begun. The child then reads, appends, and calls `pipe.poll(interval)`; the parent's `send(0)` after the call returns is the stop signal that makes the child flush its sample list and count.

One refinement: the interval narrows itself. After each iteration the loop breaks when it has more than four measurements, hits the iteration cap, or the interval has fallen below `1e-6`, and otherwise divides it by ten, so a fast function still gets a handful of samples.

## The memoization table keyed by code object

Line numbers need a home, and that home is `CodeMap`, a `dict` subclass keyed by code objects. `add` walks the object graph the way the interpreter laid it out: `inspect.getsourcelines` gives the file's real line range, which goes into `_toplevel`, then it recurses over `filter(inspect.iscode, code.co_consts)` so nested functions, comprehensions and class bodies join the same map — pointing at the *same* inner dictionary, so a nested body is keyed by the outer file's line numbers.

Registration has one guard worth knowing. A `.pyc` or `.pyo` filename loses its suffix; if the file still does not exist it prints an error and returns, and for names that look like IPython input it adds a note that `%mprun` only works on functions defined in real files. That branch explains the most common complaint about the magic.

`trace` runs once per line and writes four values: accumulated increment, historical peak, occurrence count, latest reading. The subtle part is which previous value it subtracts — not the previous line's peak but `prev_line_value[3]`, the previous line's last reading, with a comment citing issue 219. Subtract a peak and a loop that frees memory registers a negative increment forever; subtract the last value and the delta describes the transition that actually happened. Peak and increment answer different questions.

`trace_memory_usage` fills the table. On `call` it pushes the current line onto `prevlines` without measuring, because no line has executed. On `line` it traces with the previous line number and updates both `prev_lineno` and the stack top. On `return` it pops and traces once more, so a function's final statement is charged where it belongs. A nesting counter decides when `sys.settrace` is installed, and disabling restores whatever `sys.gettrace()` returned, so a profiled function inside another does not lose the outer one.

## From two numbers to a printed table

`show_results` is deliberately boring: `linecache.getlines` for source, one template for line number, memory, increment, occurrences and text, and a row per line, blank where nothing was measured. Nothing is sorted or elided — the table is the source file, annotated.

Getting there is where the design shows. `exec_with_profiler` compiles with an explicit `encoding='utf-8'` and runs the code in a namespace built from a copy of the module globals taken at import time, plus `__file__` and `profile`. Injecting `profile` into `builtins` is what makes `@profile` work in a script that imports nothing: the decorator resolves to the profiler the CLI built.

The `__main__` block is a thin argparse shell: `--pdb-mmem` turns the profiler into a breakpoint that fires past a memory threshold, `--precision` defaults to 3, `--backend` offers the same five names, and the program is captured with `REMAINDER` so its own flags pass through untouched. A `.py` target is executed directly; anything else is treated as a module and run through `runpy.run_module` with `run_name="__main__"`.

The magics reuse all of it. `%mprun` parses `rf:T:c`, evaluates each `-f` in the user namespace, traps stdout in a `StringIO`, pages the result and can write it to `-T`. `%memit` parses `r:t:i:coq`, calls `gc.collect()` before measuring because a pending collection would land in the first sample, takes a baseline through `memory_usage()`, then repeats a `max_usage=True` run with `max_iterations=1`. Both restore `builtins['profile']` if they overwrote one. This is the layer most people meet first in [JupyterLab](/jupyterlab/), where `%mprun` is the only memory report they see.

## mprof: forking a monitor, keeping the exit code

`mprof` exists to profile programs you cannot decorate, and its argument handling is plain argparse rather than a [click](/click/) command group — each action builds its own parser. Seven actions are registered; `run_action` is the one that matters. It builds a command line, spawns it with `subprocess.Popen`, opens the output file, writes a `CMDLINE` header, and hands the handle to `memory_usage` with `stream` set. The library then writes `MEM <mib> <timestamp>` per sample and `CHLD <pid> <mib> <timestamp>` when `--multiprocess` is on, so the format is a line log, not a schema.

Two details only appear after production use. `get_cmd_line` escapes embedded newlines, because a multi-line command would split the `CMDLINE` record and corrupt the parse. And the exit code is propagated only with `-E`: without it `mprof run` succeeds even when the child crashed, which is friendly interactively and dangerous in CI.

Reading back is one loop that splits each line on the first space and routes on the field name; a blank line raises `ValueError('Sampling time was too short')` instead of truncating quietly. `plot_file` merges function timestamps into the series, sorts by time, shifts so the first sample is zero, and draws brackets per function. `--flame` swaps in a second y-axis of stacked rectangles with hover and click handlers; `--slope` fits degree one so the trend becomes a number. `peak` skips plotting and prints the maximum plus one line per child pid.

The files are text, so loading them into [polars](/polars/) and joining against a deploy timeline is a few lines — often more informative than one run's plot.

## Honest Limits

The tool measures RSS, not allocations. In a runtime with a buffer pool, freed memory keeps RSS flat while your leak grows; under copy-on-write fork a child's RSS can double-count shared pages. `psutil_pss` and `psutil_uss` are the honest answer, and they are slower and less portable.

Per-line numbers rest on one assumption: that between the previous line and this one, RSS moved because of this line. True for assignment-heavy code, false whenever a GC pass, a lazy import or a background thread lands in between. That is why `trace` records the peak separately — the increment cannot tell you whether the memory was still held afterwards.

Sampling is coarse by design. The ten-fold narrowing stops after four measurements, so short functions get a handful of points and a spike between samples is invisible. On Windows the kill path is `SIGKILL = -1`, chosen only because it is not a console event: a workaround, not a design.

The convenience cuts both ways. There is no exit-code propagation by default, the `.dat` format carries no version field, and `CodeMap` refuses functions with no source file — a real limit for `exec`-generated code and notebook cells. Reading `mprof.py` before trusting its numbers in a CI gate is not optional; the difference between a passing and a failing build can be one missing `-E`. And for allocation-level attribution rather than sampling, this is the wrong shape of tool — pair it with a tracer instead of asking it to be one.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "memory_profiler Internals: How Python's Line-by-Line Memory Profiler Samples RSS and Charges Each Line",
  "description": "Inside memory_profiler: psutil RSS sampling from a forked monitor, a code-object memo table for per-line deltas, the %mprun magics, and the mprof .dat grammar.",
  "datePublished": "2026-12-18",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "keywords": "memory_profiler, mprof, psutil rss, line by line memory profiling, mprun, memit, memory leak python",
  "articleSection": "Profiling"
}
</script>
