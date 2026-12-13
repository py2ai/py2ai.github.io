---
layout: post
title: "Levenshtein for Python: Median Strings, Set Ratios and a Zero-Copy Bridge"
description: "Inside the Levenshtein 0.27.6 C extension: a zero-copy RF_String bridge, four median algorithms and a hand-written Hungarian solver for set ratios."
date: 2026-12-13
header-img: "img/post-bg.jpg"
permalink: /levenshtein/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/levenshtein/maxbachmann-levenshtein-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Text Processing]
keywords: levenshtein, python string distance, median string, set ratio, cython extension, edit distance, munkres assignment, hungarian algorithm, source code tour
author: "PyShine"
---

Ten people type the name "Levenshtein" from memory and you get ten different spellings. Recovering the string they meant is not a distance question: distance says how far two spellings sit apart, not which one to keep. The generalised median string minimises the total distance to every input, and it is the operation that fuzzy-matching libraries in Python almost never expose. This package ships four implementations of it.

The distribution is unusual in where the work lives. The pairwise scorers are no longer written here: `distance`, `ratio`, `hamming`, `jaro` and `jaro_winkler` delegate to `rapidfuzz.distance`, and the import block near the top of the file says so. What is still hand-written is everything RapidFuzz does not provide, reached through a Cython module named `levenshtein_cpp`. Two engines, one namespace.

That second half exists because some comparisons do not preserve order. Two records may describe the same address as tokens in a different sequence, and a pairwise ratio cannot be applied until you decide which token corresponds to which. That is an assignment problem, normally solved with a numpy cost matrix and `scipy.optimize.linear_sum_assignment`, a heavy dependency when all you wanted was a string comparison. This package carries its own Hungarian solver in C++, and `setratio` is a thin wrapper around it.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/levenshtein/maxbachmann-levenshtein-overview-architecture.svg" alt="Levenshtein package overview: the typed Python surface, the zero-copy RF_String bridge, the Cython module, the median functions, the set distance functions and the extension build target" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The package at a glance: a typed Python surface, a Cython module that validates arguments and builds borrowed views, C++ functions that never touch a Python object, and one CMake target. Every node links to its file on GitHub.</em></p>

Reading the overview from left to right:

- [`__init__.py`, L21](https://github.com/maxbachmann/Levenshtein/blob/main/src/Levenshtein/__init__.py#L21) declares `__version__ = "0.27.6"` and, sixty lines below, assigns `_RF_OriginalScorer` and `_RF_Scorer` attributes onto the wrapper functions so RapidFuzz can find them.
- [`median`, L64](https://github.com/maxbachmann/Levenshtein/blob/main/src/Levenshtein/levenshtein_cpp.pyx#L64) is the first of six functions exported from the Cython module; each converts its arguments, calls one C function, then rebuilds the result with `PyUnicode_FromKindAndData` forced to `PyUnicode_4BYTE_KIND`.
- [`RF_String`, L24](https://github.com/maxbachmann/Levenshtein/blob/main/src/Levenshtein/Levenshtein-c/_levenshtein.hpp#L24) is three fields: a kind tag, a `void*` that points into somebody else's buffer, and an `int64_t` length in code points. No string is ever copied on the way in.
- [`convert_string`, L76](https://github.com/maxbachmann/Levenshtein/blob/main/src/Levenshtein/Levenshtein-c/_levenshtein.hpp#L76) is the only place that knows CPython's string layout. It switches on `PyUnicode_KIND` and tags the buffer as 8, 16 or 32 bits per unit.
- [`lev_greedy_median`, L144](https://github.com/maxbachmann/Levenshtein/blob/main/src/Levenshtein/Levenshtein-c/_levenshtein.hpp#L144) is the constructor: it grows the answer one symbol at a time, asking every input string how much worse each candidate symbol would make it.
- [`SymMap`, L28](https://github.com/maxbachmann/Levenshtein/blob/main/src/Levenshtein/Levenshtein-c/_levenshtein.cpp#L28) is a 256-bucket chained hash whose first-slot trick avoids a heap allocation per character. It backs the voting median, not the greedy one.
- [`lev_quick_median`, L98](https://github.com/maxbachmann/Levenshtein/blob/main/src/Levenshtein/Levenshtein-c/_levenshtein.cpp#L98) decides the output length before it decides any character, which is the opposite order from the greedy constructor.
- [`lev_set_median`, L478](https://github.com/maxbachmann/Levenshtein/blob/main/src/Levenshtein/Levenshtein-c/_levenshtein.hpp#L478) does the cheap thing well: it scores every input against every other, caches each distance in a packed triangle, and returns the string with the smallest weighted total.
- [`create_cython_target`, L38](https://github.com/maxbachmann/Levenshtein/blob/main/src/Levenshtein/CMakeLists.txt#L38) is the build edge: Cython with `--cplus` unless a generated `.cxx` already exists, then a link against the RapidFuzz C++ headers.

Two properties hold across that map. Nothing is copied on the way in, and nothing below the Cython layer knows what a Python object is. The detail diagram splits the remaining engines apart, with build and tests underneath.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/levenshtein/maxbachmann-levenshtein-architecture.svg" alt="Levenshtein detailed architecture: public functions and stubs, the string bridge, the Cython argument boundary, greedy and voting medians, set distance with the Hungarian solver, and the build and test layer" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detailed view: the public surface and its stubs at the top, validation and the borrowed string view in the middle, then the median family, the voting median, the two sequence distances and the assignment solver. Build, code generation and tests sit underneath.</em></p>

## The Half That Is Still Hand-Written

`__init__.py` is doing two jobs at once. Lines 23 to 33 import five distance modules and two helper classes from RapidFuzz; lines 35 to 42 pull `median`, `median_improve`, `quickmedian`, `seqratio`, `setmedian` and `setratio` out of the compiled extension. The `__all__` list holds seventeen names, so a caller cannot tell which are wrappers and which are new code.

The handshake at the bottom of the file is worth a look. The comment above line 288 explains that attributes are assigned to the function objects rather than copying them, because copying crashes on PyPy. `distance._RF_OriginalScorer` stores the Python function, while `_RF_Scorer` borrows the capsule the compiled scorer exposes, which is what lets `rapidfuzz.process.extract` run this package's function inside its own C loop.

## From Eight Spellings to One String

The greedy constructor is the clearest place to see the cost model. `make_symlist` walks every input, inserts each code point into a `std::set<uint32_t>`, and flattens the result into a dense vector, so the inner loop iterates over the alphabet that actually appears. Per-string row buffers are allocated once and initialised with `std::iota`, which makes row 0 of the distance matrix the string length.

The bound is the interesting part. `stoplen` is set to `2 * maxlen + 1`, and the accumulator `mediandist[0]` is seeded with `length + weight` per string, the cost of answering with the empty string. For each position the loop tries every candidate symbol and computes two numbers: `minsum`, the weighted sum of the best cell in each row, and `totaldist`, the weighted sum of the final cell. `minsum` picks the winner; `totaldist` is stored, because it is the quantity that has to improve.

The loop stops at line 220 when the buffer is full, or when the length has passed `maxlen` and the total distance stopped decreasing. The chosen symbol is replayed into every row, and the answer is `median` truncated to the index of `std::min_element` over the accumulator. It is a hill climb with a memory of one row per input string, and its output is deterministic, which is why the docstring can promise `'Levenshtein'` for a fixed list of eight misspellings and the test suite can assert exactly that.

`median_improve` at line 336 is the local search on top. At each position it tries keeping, replacing, inserting and deleting, calling `finish_distance_computations` to price each probe; that helper strips a common suffix but not a common prefix, since the saved rows only describe prefixes. The docstring admits that one sweep is all you get, and that running it twice on `'spam'` yields `'Levenshtein'`.

## Voting Instead of Optimising

`quickmedian` solves the same problem with a different theory. It computes the weighted mean length, rounds it with `floor(ml / wl + 0.499999)`, and so decides the output length before any character is chosen. Then, for each position, every input string votes for the characters falling in the corresponding slice of itself.

The vote is fractional, which is the part that makes it work. A string of a different length maps its slice onto the output position with `start = len / ml * pos` and `end = start + len / ml`, then adds full weight for characters wholly inside, `1 + istart - start` for the straddling character at the front, and subtracts `iend - end` from the one at the back. Characters that span two positions split their vote instead of being double counted.

Storage for that vote is the 256-bucket map: each slot starts with a self-referential sentinel so an empty bucket costs no allocation, the key is `(c + (c >> 7)) & 0xff`, and collisions chain through `HQItem` nodes. `clear()` resets the scores but keeps the shape, so the structure is built once and reused for every position.

The result is cheap and visibly approximate. The docstring places `quickmedian` between `setmedian` and picking a string at random, and the pinned example makes the gap concrete: the greedy constructor returns `'Levenshtein'`, the voter returns `'Levnshein'` for the same eight inputs.

## The Assignment Problem in Five Steps

`setratio` needs a mapping before it needs a distance. `lev_set_distance` first recurses until the first set is the smaller one, checks `SIZE_MAX / len1 <= len2` before allocating, then fills a dense matrix with `CachedIndel::normalized_distance` for every pair. The assignment itself is `munkres_blackman`, a textbook Hungarian implementation written as five lambdas, each returning the next step to run.

Step 1 subtracts the column minimum and stars zeros; step 2 covers starred columns; step 3 searches uncovered zeros, priming and covering until it can extend the alternating path; step 4 flips the path; step 5 manufactures a new zero from the smallest uncovered entry. Every subtraction snaps anything below `1e-14` to exactly zero, the only floating-point concession in the file.

The final sum is `(len2 - len1) + 2 * sum(normalized_distance)` over the chosen pairs, and `setratio` turns that into a ratio with `(total - dist) / total`. `seqratio` uses the same formula but different machinery: `lev_edit_seq_distance` edits the shorter sequence, strips equal prefixes and suffixes as whole items, and prices a replacement at `D + 2 * d / (len1 + len2)` using Indel distance between the items. On the docstring example the two diverge: `0.281845` for the order-free version against `0.215178` for the order-preserving one.

## What the String Bridge Costs

The bridge has one real rule: never copy. `convert_string` distinguishes bytes from unicode, maps `PyUnicode_1BYTE_KIND` to `RF_UINT8` and `PyUnicode_2BYTE_KIND` to `RF_UINT16`, and points at `PyUnicode_DATA`, with the length from `PyUnicode_GET_LENGTH`, so it counts code points rather than bytes. Above that sits `visit`, a macro-generated `switch` over three cases that turns the runtime tag into a typed range and lets the compiler inline the whole distance loop. That is the same internal layout described in the [CPython](/cpython/) source, used here instead of a copy into a `std::string`.

The output side is where the elegance stops. Every constructor ends with `PyUnicode_FromKindAndData(PyUnicode_4BYTE_KIND, ...)`, so the result is always UCS-4, four bytes per code point even for pure ASCII, and it allocates a fresh object per call.

One more constraint is easy to miss. Searching the extension for `nogil` returns nothing, so the GIL is held for the entire call even though no Python object is touched after conversion. The only nod to threading is the `freethreading_compatible` directive on line 1 of the `.pyx`, which promises the module keeps no global state that would break under free-threaded builds.

## Honest Limits

The GIL means threads do not help: wrapping `setratio` in a `ThreadPoolExecutor` will serialise, so use processes or batch at a higher level.

`setratio` is cubic in the number of items: `munkres_blackman` is the classic O(n^3) solver over a dense `double` matrix, so a hundred tokens per side is fine and a thousand is not. The distance matrix alone is a million doubles before the solver starts.

The voting median has a history of edge cases. Version 0.27.4 records an out-of-bounds read in `quickmedian` for empty strings, an out-of-bounds write in `median_improve`, and an out-of-bounds read in `setmedian` for empty sequences, all in one release. Code that indexes slices by floating-point position is exactly where you expect that bug.

Building from source is not casual. You need a C++17 compiler, the `rapidfuzz-cpp` submodule or a system `rapidfuzz` at 3.3.3 or newer, and the Cython range pinned in `pyproject.toml`. The sdist ships the generated `.cxx`, so a source install without Cython still works, but wheels deliberately exclude `.pyx`, `.cpp` and `.hpp`. Python 3.11 is the floor; 3.10 was dropped in 0.27.5.

Finally, know which layer you are in. If the candidates already live in a dataframe, filter them with [Polars](/polars/) before calling into a per-pair loop; if they sit in a warehouse, a [DuckDB](/duckdb/) join with a cheap prefilter moves far less data than pulling both sides into Python. Levenshtein is what you call once the candidate list is small enough to afford the real comparison.

<script type="application/ld+json">
{"@context":"https://schema.org","@type":"TechArticle","headline":"Levenshtein for Python: Median Strings, Set Ratios and a Zero-Copy Bridge","description":"Inside the Levenshtein 0.27.6 C extension: a zero-copy RF_String bridge, four median algorithms and a hand-written Hungarian solver for set ratios.","datePublished":"2026-12-13","dateModified":"2026-12-13","author":{"@type":"Organization","name":"PyShine"},"publisher":{"@type":"Organization","name":"PyShine","logo":{"@type":"ImageObject","url":"https://pyshine.com/assets/img/diagrams/levenshtein/maxbachmann-levenshtein-overview-architecture.svg"}},"image":"https://pyshine.com/assets/img/diagrams/levenshtein/maxbachmann-levenshtein-overview-architecture.svg","mainEntityOfPage":{"@type":"WebPage","@id":"https://pyshine.com/levenshtein/"},"about":["Levenshtein distance","median string","string similarity","Cython"],"keywords":"levenshtein, python string distance, median string, set ratio, cython extension, edit distance, munkres assignment, source code tour"}
</script>
