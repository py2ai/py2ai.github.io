---
layout: post
title: "Fil Internals: How a Python Memory Profiler Intercepts malloc and Captures the Peak"
description: "Inside Fil: LD_PRELOAD allocator interception, eight-byte allocation records, interval maps for anonymous mmap, OOM exit codes, and peak-memory flame graphs."
date: 2026-12-18
header-img: "img/post-bg.jpg"
permalink: /filprofiler/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/filprofiler/pythonspeed-filprofiler-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Profiling]
keywords: filprofiler, fil memory profiler, python memory profiler, LD_PRELOAD, malloc interception, peak memory, out-of-memory, flame graph, rust, source code tour
author: "PyShine"
---

A batch job trains fine on a laptop and then dies on the cluster, killed by the kernel with no traceback. Resident memory climbed for forty minutes and nobody knows which line was responsible, because the growth happened inside a native extension: a Parquet reader, a BLAS workspace, a column materialised as one huge buffer. `tracemalloc` reports a tidy, innocent number because it only sees CPython's own allocator, and a sampling RSS chart gives you the shape of the disaster but not its address.

Fil, by Itamar Turner-Trauring, was written for data batch workloads. Its pitch is narrow and useful: it does not sample, it does not estimate, and it does not care which language allocated the bytes. It intercepts the C allocation API at startup, attributes every call to the Python line that triggered it, and reports the moment of peak usage instead of a timeline you have to eyeball.

The profiler also has to survive inside the thing it measures: bookkeeping memory must not be counted, the tracker must not hold a lock while calling back into Python, and the process may run out of memory mid-report. This tour follows `master` in pythonspeed/filprofiler; every path and line number was checked against the tree.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/filprofiler/pythonspeed-filprofiler-overview-architecture.svg" alt="Fil overview architecture: the fil-profile launcher that re-execs the interpreter, the C library that interposes malloc, free and mmap, the Python trace callback that supplies frames, the Rust AllocationTracker with its interval map for anonymous mappings, the out-of-memory guard, and the flame graph and HTML report output" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Overview of Fil's layers: a two-stage launcher sets up the preload environment and re-execs Python, the preloaded C library wraps every allocator entry point, a C trace callback keeps Python frames on a thread-local shadow stack, the Rust tracker holds per-callstack byte totals and a peak snapshot, and the flame graph writer plus HTML report make that snapshot clickable.</em></p>

Reading the overview from left to right:

- [`stage_1`, L164](https://github.com/pythonspeed/filprofiler/blob/master/filprofiler/_script.py#L164) — the console entry point computes the preload path, picks API or program mode, then `execve`s a fresh interpreter at [L216](https://github.com/pythonspeed/filprofiler/blob/master/filprofiler/_script.py#L216) so hooks exist before `main()`.
- [`main`, L11](https://github.com/pythonspeed/filprofiler/blob/master/filprofiler/main.c#L11) — a thirteen-line C shim whose only statement is `Py_BytesMain(argc, argv)`, with an alias to `_Py_UnixMain` for interpreters older than 3.8.
- [`constructor`, L194](https://github.com/pythonspeed/filprofiler/blob/master/filpreload/src/_filpreload.c#L194) — resolves the real `mmap`, `pthread_create` and `fork` via `dlsym(RTLD_NEXT, ...)`, primes Rust state, then calls `unsetenv("LD_PRELOAD")` at [L234](https://github.com/pythonspeed/filprofiler/blob/master/filpreload/src/_filpreload.c#L234).
- [`fil_tracer`, L271](https://github.com/pythonspeed/filprofiler/blob/master/filpreload/src/_filpreload.c#L271) — a `PyEval_SetTrace` callback turning trace events into pushes, pops and line updates.
- [`AllocationTracker`, L413](https://github.com/pythonspeed/filprofiler/blob/master/memapi/src/memorytracking.rs#L413) — a map per process from address to allocation, a second for anonymous mappings, and two flat vectors of per-callstack totals: current and peak.
- [`RangeMap`, L44](https://github.com/pythonspeed/filprofiler/blob/master/memapi/src/rangemap.rs#L44) — an interval map, since one `munmap` can free a slice out of the middle of a tracked mapping.
- [`OutOfMemoryEstimator`, L33](https://github.com/pythonspeed/filprofiler/blob/master/memapi/src/oom.rs#L33) — a cheap amortised probe of available memory that writes a partial report before the kernel kills the process.

The detail diagram opens up the individual files:

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/filprofiler/pythonspeed-filprofiler-architecture.svg" alt="Fil detail architecture: launcher stages, ctypes preload handle, interposed malloc and mmap hooks with reentrancy predicates, the C trace function and code-object id cache, the Rust tracker state with allocation records and callstack interning, the memory estimator reading cgroup limits, and the flame graph and report writers" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail map: launch on the left, allocator hooks behind their reentrancy gate, the attribution layer binding allocations to Python frames, the locked tracker core holding records and range spans, and the rendering path that turns the saved snapshot into flame graphs and an index page.</em></p>

## Three languages, one process

Fil ships as a C library, a Rust crate and a Python package in one wheel, and the split is not cosmetic. Python owns the command line and the report; C owns symbol interposition because that is where `__attribute__((constructor))` and `dlsym(RTLD_NEXT)` live; Rust owns the data structures because it must allocate and grow without corrupting the measurements it takes.

The launcher explains why Fil cannot be imported like a normal library. `setup.py` registers one console script, `fil-profile=filprofiler._script:stage_1`, and `stage_1` only arranges the environment: it sets `__FIL_STATUS`, builds the preload path with `library_path("_filpreload")` at [L201](https://github.com/pythonspeed/filprofiler/blob/master/filprofiler/_script.py#L201), and either fills `LD_PRELOAD` or hands the path to the dynamic loader directly. Then it replaces the process image.

Stage two is ordinary Python running under the hooks. `start_tracing` at [L65](https://github.com/pythonspeed/filprofiler/blob/master/filprofiler/_tracer.py#L65) opens a `PyDLL` handle on the already-loaded library — `PyDLL(None)` on Linux, an explicit path on macOS, with a comment admitting that loading by name "breaks stuff" — calls `fil_reset`, then `fil_start_tracking`, then registers the C tracer. No debugger, no ptrace, no signals: it is the same mechanism `coverage.py` uses, pointed at memory rather than lines.

The same design explains the Jupyter kernel: the notebook interpreter itself starts under the hooks, so any [JupyterLab](/jupyterlab/) notebook can be profiled in place.

## Interposing allocators without recursion

The dangerous part of an allocator profiler is that it is itself an allocator. Fil's answer is a thread-local counter and one predicate. `will_i_be_reentrant` is a `_Thread_local uint64_t` at [L117](https://github.com/pythonspeed/filprofiler/blob/master/filpreload/src/_filpreload.c#L117) on Linux and a pthread-specific key on macOS, where the compiler support was not trusted; every wrapper increments it around the call into the real function and around the callback into Rust. `should_track_memory` at [L143](https://github.com/pythonspeed/filprofiler/blob/master/filpreload/src/_filpreload.c#L143) is a three-way `&&`: the constructor ran, `tracking_allocations` — a `_Atomic int` at [L85](https://github.com/pythonspeed/filprofiler/blob/master/filpreload/src/_filpreload.c#L85) — was stored with acquire semantics, and this thread is not already inside the tracker.

Rust adds a second defence: `filpreload/src/lib.rs` installs `tikv_jemallocator::Jemalloc` as the global allocator on Linux ([L22](https://github.com/pythonspeed/filprofiler/blob/master/filpreload/src/lib.rs#L22)). Without it every `Vec` growth would route back through the interposed `realloc`; with it, the profiler's memory is invisible to itself by construction.

Two ordering decisions are worth copying. `free` removes the bookkeeping entry before calling through, because "as soon as the free() happens another thread may allocate the same address, leading to a race condition" ([L502](https://github.com/pythonspeed/filprofiler/blob/master/filpreload/src/_filpreload.c#L502)). `realloc` at [L445](https://github.com/pythonspeed/filprofiler/blob/master/filpreload/src/_filpreload.c#L445) removes first too, for a subtler reason: shrinking can return the same address, so removing after adding would delete the entry just created.

`mmap` is deliberately narrow. `fil_mmap_impl` at [L518](https://github.com/pythonspeed/filprofiler/blob/master/filpreload/src/_filpreload.c#L518) records a mapping only when `MAP_ANONYMOUS` is set, since file-backed mappings are page cache, not heap. On Linux the symbol is reached through `--wrap` rather than a redefinition, which catches both `mmap` and `mmap64` without fighting glibc's macro. The unmap side lives in Rust: `munmap_wrapper` at [L20](https://github.com/pythonspeed/filprofiler/blob/master/memapi/src/mmap.rs#L20) drops tracking metadata first, then calls the real `munmap`, and its unit test asserts that ordering.

## Binding bytes to Python frames

An allocation is only useful if you can name the line that caused it, and Fil never walks a Python stack from inside the allocator — that would need the GIL, which a C extension may hold or may have just released. Instead the C tracer mirrors the stack as events arrive. On `PyTrace_CALL` it maps the code object to an integer id, cached in a code-object extra slot from `_PyEval_RequestCodeExtraIndex` and stored offset by one because the CPython API uses zero to mean "nothing stored yet".

The result is a `FunctionId`, not a string, so the hot path never touches a map of filenames: `pymemprofile_add_function_location` registers each pair once, and `VecFunctionLocations` keeps them in a growable vector.

Per-thread state is a `RefCell<Callstack>` in a `thread_local!` at [L24](https://github.com/pythonspeed/filprofiler/blob/master/filpreload/src/lib.rs#L24). Worker threads inherit their creator's stack because `pthread_create` is wrapped: the wrapper copies the callstack into a heap `NewThreadArgs`, starts a trampoline that installs it, then frees the struct with the real `free`. `threading.settrace` in `_tracer.py` then registers the C tracer inside each new Python thread, since a C-level trace function is not inherited.

For data work this is what makes the output readable. A pandas operation allocating inside Cython still reports its Python call site, and so does a driver such as [uvloop](/uvloop/) allocating buffers for a coroutine — allocations `tracemalloc` never shows.

## From a u32 to a peak snapshot

The tracker's layout is where the engineering sits. `Allocation` at [L370](https://github.com/pythonspeed/filprofiler/blob/master/memapi/src/memorytracking.rs#L370) is two `u32`s: a callstack id and a compressed size. Sizes below 2 GiB are plain bytes; anything larger sets the high bit and stores mebibytes instead, with a comment noting that at that scale "the loss of resolution isn't meaningful". Eight bytes per live allocation is what makes tracking millions of them feasible.

Nothing samples, so the peak must be detected analytically. `check_if_new_peak` at [L500](https://github.com/pythonspeed/filprofiler/blob/master/memapi/src/memorytracking.rs#L500) compares the running byte total against the record and, when it wins, clones the entire per-callstack usage vector. That clone is the cost of the design: proportional to the number of distinct callstacks, on every new peak, which is why it happens at the top of `free_allocation` rather than on allocation.

Anonymous mappings need another structure because `munmap` can cut an arbitrary slice. `RangeMap` holds a flat `Vec<(Range, V)>`, and `remove` at [L61](https://github.com/pythonspeed/filprofiler/blob/master/memapi/src/rangemap.rs#L61) handles four cases: full overlap deletes, a head or tail cut trims, and a middle cut splices one range into two. Each branch reports the exact bytes removed, so totals stay honest when a mapping is partially freed.

The out-of-memory path treats a certain crash as a reporting opportunity. `OutOfMemoryEstimator::new` reserves whichever is larger, 100 MB or two percent of total memory, and `too_big_allocation` at [L112](https://github.com/pythonspeed/filprofiler/blob/master/memapi/src/oom.rs#L112) only probes the kernel once allocations exceed the current budget, after which `are_we_oom` resets it to one percent of available bytes. A swap heuristic catches thrashing: allocated bytes exceeding the resident set by more than what is available, even though `meminfo` looks healthy. When the check fires, `lib.rs` drops the lock, writes a flame graph, and calls `_exit(53)` at [L173](https://github.com/pythonspeed/filprofiler/blob/master/filpreload/src/lib.rs#L173) — a hard exit, because unwinding a process that is out of memory is not a good use of the bytes that remain.

## Honest Limits

Peak-only is the biggest constraint, and the docs say so: Fil answers what was live at the high-water mark, not how usage evolved. A slow leak that stays harmless until hour six may produce a snapshot taken too early, and a temporal profiler is the better tool there.

Subprocesses are unsupported, and the code enforces the limitation rather than hiding it: the `fork` wrapper warns, the child resets `__FIL_STATUS`, and a Python-side `os.register_at_fork(after_in_child=...)` at [L17](https://github.com/pythonspeed/filprofiler/blob/master/filprofiler/__init__.py#L17) does the same through the environment, because either mechanism alone was insufficient. File-backed `mmap`, `mremap`, `memfd_create` and the rare `valloc` family are untracked, so a memory-mapped [DuckDB](/duckdb/) database never appears in the total.

The cost model is another trade. With no sampling, an allocation-heavy loop pays a lock, a hash lookup and occasional vector clones on every `malloc` and `free`; the harness in `_cachegrind.py` exists to quantify that against Valgrind's instruction counts. Reports need source files to annotate, so code running from a stripped container or a `zipimport` archive shows stacks without line text. And every line number here refers to `master` as checked out today.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "Fil Internals: How a Python Memory Profiler Intercepts malloc and Captures the Peak",
  "description": "Inside Fil: LD_PRELOAD allocator interception, eight-byte allocation records, interval maps for anonymous mmap, OOM exit codes, and peak-memory flame graphs.",
  "datePublished": "2026-12-18",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "keywords": "filprofiler, python memory profiler, LD_PRELOAD, malloc interception, peak memory, out-of-memory, flame graph",
  "articleSection": "Profiling"
}
</script>
