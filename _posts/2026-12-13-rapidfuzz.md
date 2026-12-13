---
layout: post
title: "RapidFuzz Source Tour: How Cython and a C ABI Make Fuzzy String Matching Fast"
description: "A source-level tour of RapidFuzz 3.15: the zero-copy RF_String bridge, versioned scorer capsules, Taskflow thread pool and x86-64-v3 wheel builds."
date: 2026-12-13
header-img: "img/post-bg.jpg"
permalink: /rapidfuzz/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/rapidfuzz/rapidfuzz-rapidfuzz-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Text Processing]
keywords: rapidfuzz, fuzzy string matching, levenshtein distance, cython, c api, edit distance, python performance, taskflow, simd, source code tour
author: "PyShine"
---

Any Python developer who has tried to deduplicate a customer table has hit the same wall. You reach for a fuzzy matching library, it works fine on a few thousand rows, and then the table grows to a few hundred thousand records. Every comparison becomes a round trip through the interpreter, and what looked like a data quality problem turns into a throughput problem. The edit distance itself was never the bottleneck. The cost was the boundary between Python and the scoring code, crossed once per pair.

RapidFuzz is the project that treated that boundary as the main design problem. It is MIT licensed, requires Python 3.11 or newer, and ships a compiled extension with a pure-Python reference implementation kept side by side, so the algorithms stay readable without a C++ compiler. What makes it worth reading is not simply that it is fast. It is that the speed is an architectural property you can point at: one C ABI, one scorer struct, one thread pool, and a static table of Unicode character types.

Two diagrams accompany this post. The overview maps the import surface, the backend selection step, and the C ABI everything converges on. The detail diagram goes a level deeper, into the extraction engine and the two compiled variants of the same scorers. Every node links to the real file on GitHub, so you can keep this page in one tab and the source in another.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/rapidfuzz/rapidfuzz-rapidfuzz-overview-architecture.svg" alt="RapidFuzz architecture overview: fuzz, process and distance modules dispatching through a CPU probe into the Cython engine and the versioned C ABI" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>RapidFuzz at a glance: four public modules, one CPU probe that decides which compiled build to import, a Cython engine that drives scoring, and a versioned C header that both sides agree on. Click any node to open its source file.</em></p>

Reading the overview from left to right:

- The package is deliberately thin. [`__init__.py`, L9](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/__init__.py#L9) declares `__version__ = "3.15.0"` and re-exports `distance`, `fuzz`, `process`, `utils` and `get_include`, so a downstream C++ extension can compile against the same headers the wheel was built from.
- [`supports`, L28](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/fuzz.py#L28) is where the first real decision happens. `fuzz.py` asks the feature detector whether the CPU is x86-64-v3, tries to import `fuzz_cpp_x86_64_v3`, suppresses the `ImportError` if that module is absent, and only then walks down to `fuzz_cpp` and finally `fuzz_py`. `process.py` repeats the same ladder a few lines into the file.
- [`convert_string`, L295](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/cpp_common.hpp#L295) is why no string is ever copied on the way in. It switches on `PyUnicode_KIND` and returns an `RF_String` that points straight at `PyUnicode_DATA(py_str)`, tagging the buffer as `RF_UINT8`, `RF_UINT16` or `RF_UINT32` so the scoring templates can instantiate the matching loop.
- [`RF_StringWrapper`, L111](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/cpp_common.hpp#L111) owns that borrowed pointer for the duration of the call, and [`CppExn2PyErr`, L37](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/cpp_common.hpp#L37) is the translator that turns `std::out_of_range` into `IndexError`, `std::domain_error` into `ValueError`, and anything unrecognised into `RuntimeError` on the way back out.
- [`extractOne`, L821](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/process_cpp_impl.pyx#L821) validates the fast path itself: it reads `getattr(scorer, '_RF_Scorer', scorer)`, checks `PyCapsule_IsValid`, and compares `scorer_context.version` against `SCORER_STRUCT_VERSION`. Only when that fails does it drop into a Python-level loop, which is what lets user-defined scorers keep the same public API.
- [`extract_iter`, L1288](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/process_cpp_impl.pyx#L1288) is written as parallel generators per result type, `extract_iter_dict_f64`, `extract_iter_dict_i64` and `extract_iter_dict_size_t`, because a scorer's score type is a property of its C struct rather than something cheap to branch on per element.
- [`run_parallel`, L445](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/process_cpp.hpp#L445) is the concurrency primitive. It calls `PyEval_SaveThread()`, keeps an `exception_ptr` plus an atomic counter to record only the first failure, and polls `future.wait_for(1s)` so a Ctrl-C is still noticed within a second.
- [`ExtractComp`, L65](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/process_cpp.hpp#L65) orders the candidate heap, and its `is_first` helper at L88 flips the comparison direction depending on whether the scorer's optimal score sits above or below its worst score. That single switch is why distances and similarities share one comparator.
- [`__getbuffer__`, L1782](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/process_cpp_impl.pyx#L1782) is the trick behind the batch functions. The `Matrix` class hands the raw C++ buffer to the Python buffer protocol with a `format` string derived from the dtype, so numpy can wrap a large result table without copying a byte.

Because every scorer, built-in or third party, is described by the same struct, the extraction code never needs to know which metric it is running. It asks the scorer for its flags, allocates the right result type, and streams the candidates through. The detail diagram follows those two halves separately: the matching engine on the left, which owns preprocessing, ordering and work distribution, and the scorer layer on the right, which owns the actual arithmetic.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/rapidfuzz/rapidfuzz-rapidfuzz-architecture.svg" alt="RapidFuzz detailed architecture: backend selection, process extraction engine, distance scorers, string bridge and build targets" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detailed view: the three-tier import ladder on top, the Cython extraction engine and its Taskflow fan-out in the middle, and the scorer registry plus the string bridge at the bottom. Dashed edges mark fallbacks and test-only paths.</em></p>

## From a Python Loop to One C Call

The README frames the problem with a concrete number. Levenshtein distance between 1,000 queries and 100,000 strings is 100 million comparisons, and the project benchmarks three ways of computing it: calling `Levenshtein.distance` once per pair from Python, calling `process.cdist` once with one worker, and calling `process.cdist` once with `workers=-1`. The first is already running optimised C++ per call. What changes is how many times the boundary is crossed.

[`cdist`, L1992](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/process_cpp_impl.pyx#L1992) collapses the loop into a single call. Both lists are preprocessed once, up front, and the results land in a `Matrix` whose dtype is chosen at the Cython level through the `MatrixType` enum, mapping `float64`, `int8` through `uint64` onto fixed C element widths. When `workers` is zero or one, `run_parallel` degrades into a plain loop with a keyboard-interrupt check between chunks. When it is negative, `std::thread::hardware_concurrency()` supplies the size of the `tf::Executor` pool and `taskflow.for_each_index` hands out row ranges.

The preprocessing step is the quiet optimisation. [`preprocess_dict`, L157](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/process_cpp_impl.pyx#L157) walks the choice container once, converts each value, and stores it in a `DictStringElem` that keeps both the original Python object and the borrowed `RF_String`. If the processor is a RapidFuzz preprocessor with a valid `_RF_Preprocess` capsule, the normalisation runs through the C-API; otherwise the same function calls back into Python. Either way it happens once per choice, not once per comparison. That is a thousandfold fewer processor calls, which is why the batch numbers differ so much from the per-pair chart.

## The Scorer Capsule Contract

The thing holding this together is a plain C header. [`rapidfuzz.h`, L227](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/rapidfuzz.h#L227) defines `SCORER_STRUCT_VERSION` as 3, and every `RF_Scorer` carries that number in its `version` field. Preprocessors get their own constant, `PREPROCESSOR_STRUCT_VERSION` at L58, currently 1.

Inside a scorer there are function pointers for initialisation and a union of call signatures. The interesting one is the initialiser, because it receives `str_count`. [`RatioInit`, L10](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/fuzz_cpp.hpp#L10) branches on it: when `str_count` is not 1 and the platform defines `RAPIDFUZZ_MULTI_SCORERS`, it calls `multi_similarity_init` with `rf::fuzz::experimental::MultiRatio`; otherwise it falls back to `CachedRatio` for a single string. The same pattern runs through the distance metrics, where `MultiLevenshtein` is selected only when the weight table is one the multi-string kernel supports.

`RAPIDFUZZ_MULTI_SCORERS` itself is decided at compile time in [`cpp_common.hpp`, L13](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/cpp_common.hpp#L13), keyed on x86-64 or NEON. That is the multi-string path the batch functions exploit: one query is scored against many choices in a single vectorised pass rather than restarting the automaton for each pair. It is also why the Cython functions carry a `score_hint` argument. The hint seeds the cutoff the kernel can start pruning with, so an already-good candidate prunes the rest of the batch early. Passing a realistic `score_hint` is one of the few tuning knobs that changes the algorithmic work rather than the constant factor.

## Two Builds of the Same Scorers

Wheels ship two copies of the scoring code. [`CMakeLists.txt`, L77](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/CMakeLists.txt#L77) adds a `fuzz_cpp_x86_64_v3` target by regenerating the same `.pyx` under a name that tells the compiler to target the v3 microarchitecture level, then applies `rf_set_x86_64_v3_flags` at L81. The baseline `fuzz_cpp` is built without those flags. Both are installed into the same package directory.

The guard above that target is a good reminder that this is a delivery mechanism, not a magic trick. The whole block sits behind `if(NOT APPLE)` with a comment pointing at issue 383, because on macOS the v3 build produced illegal instructions on some hardware. The same file also gates the CPU probe itself at L48, compiling `_feature_detector_cpp` from `CpuInfo.cpp` only when `RAPIDFUZZ_ARCH_X64` is set.

At import time, [`_feature_detector.py`, L10](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/_feature_detector.py#L10) catches the compiled probe's `ImportError`, sets `X86_64_V3 = 1` and hands back a `supports()` that always returns `False`. That defensive default matters: a source build on an unusual architecture still imports cleanly, just without the accelerated module. The probe itself is a fifteen-line Cython file, [`supports`, L14](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/_feature_detector_cpp.pyx#L14), forwarding to `CpuInfo::supports` with a feature bitmask.

## Rebuilding CPython's Unicode Table

`utils.default_process` is the function everyone passes as `processor=` without thinking about it. It lowercases and replaces non-alphanumerics with spaces, and it does not call into Python's `unicodedata` at all. [`utils.cpp`, L41](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/utils.cpp#L41) includes a generated `unicodetype_db.h`, and [`gettyperecord`, L43](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/utils.cpp#L43) resolves a codepoint through two index tables named `index1` and `index2`, shifted and masked, exactly the two-level layout CPython itself uses to keep Unicode data compact.

[`UnicodeDefaultProcess`, L70](https://github.com/rapidfuzz/RapidFuzz/blob/main/src/rapidfuzz/utils.cpp#L70) is then six lines: look up the type record, return a space when the flags carry no alphanumeric bit, otherwise apply the lowercase delta. Extended case mappings are deferred to a separate table. The generated header states it was produced by `makeunicodedata.py`, so the behaviour tracks the Unicode version the release was cut against rather than whatever `unicodedata` happens to be in the running interpreter. That is the whole reason the processor can run inside the C loop: the classification is a static array lookup, not an object attribute access.

## Honest Limits

The benchmark chart is the project's own, generated by `bench/benchmark_readme.py` on unnamed hardware, and the README says outright that absolute numbers depend on string lengths, metric and CPU. Treat the ratios as directional. `cdist` is also a materialising API: a 1,000 by 100,000 result at `float64` needs roughly 760 MiB, so the memory ceiling arrives long before the time ceiling does, and `cpdist` exists precisely for the sparse case.

Bridging a third-party scorer is version-locked. A capsule built against struct version 2 will not be used by this release, and the fallback is a Python-level loop that is correct but slow. Building from source requires a C++17 compiler, the `extern/rapidfuzz-cpp` submodule, and the scikit-build-core and Cython versions pinned in `pyproject.toml`, so an offline or shallow checkout is not enough. And Python 3.11 is a hard floor.

Finally, edit distance is not fuzzy search. Search engines such as [Meilisearch](/meilisearch/), [Typesense](/typesense/) and [Tantivy](/tantivy/) embed their own Levenshtein automata and prefix structures because they need to prune a candidate set, not rank a fixed list. RapidFuzz is the component you reach for when you already have the list, and the honest way to use it is to preprocess once, batch once, and stop calling it per pair.

<script type="application/ld+json">
{"@context":"https://schema.org","@type":"TechArticle","headline":"RapidFuzz Source Tour: How Cython and a C ABI Make Fuzzy String Matching Fast","description":"A source-level tour of RapidFuzz 3.15: the zero-copy RF_String bridge, versioned scorer capsules, Taskflow thread pool and x86-64-v3 wheel builds.","datePublished":"2026-12-13","dateModified":"2026-12-13","author":{"@type":"Organization","name":"PyShine"},"publisher":{"@type":"Organization","name":"PyShine","logo":{"@type":"ImageObject","url":"https://pyshine.com/assets/img/diagrams/rapidfuzz/rapidfuzz-rapidfuzz-overview-architecture.svg"}},"image":"https://pyshine.com/assets/img/diagrams/rapidfuzz/rapidfuzz-rapidfuzz-overview-architecture.svg","mainEntityOfPage":{"@type":"WebPage","@id":"https://pyshine.com/rapidfuzz/"},"about":["fuzzy string matching","edit distance","RapidFuzz","Cython"],"keywords":"rapidfuzz, fuzzy string matching, levenshtein distance, cython, c api, taskflow, source code tour"}
</script>
