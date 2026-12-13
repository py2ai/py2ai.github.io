---
layout: post
title: "TextDistance Source Tour: 36 String Similarity Algorithms Behind One Python Interface"
description: "A source-level tour of TextDistance 4.6.2: the shared Base contract, 36 algorithm classes, q-gram splitting, and the external library speed ranking."
date: 2026-12-13
header-img: "img/post-bg.jpg"
permalink: /textdistance/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/textdistance/life4-textdistance-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Text Processing]
keywords: textdistance, string similarity, edit distance, levenshtein distance, jaccard index, normalized compression distance, fuzzy matching, python source tour
author: "PyShine"
---

Anyone who has built a search box, a deduplication job or a record linkage script ends up in the same place. You have two strings, or two columns of strings, and you need a number that says how alike they are. The obvious answer is Levenshtein distance, and a hundred lines later you discover that Levenshtein is only one of dozens of reasonable choices, each with its own normalisation convention, its own opinion about what counts as a token, and its own favourite C library that happens to be several hundred times faster.

TextDistance is the project that refused to pick one. It is MIT licensed, pure Python by default, and it exposes 36 algorithm classes through a single contract in roughly two thousand lines. The interesting part is not the coverage. It is that `hamming('test', 'text')`, `jaccard.similarity(...)` and `arith_ncd(...)` all answer to the same five methods, so swapping a metric becomes a configuration detail instead of a rewrite of every call site.

Two diagrams accompany this post. The overview maps the import surface, the shared base class, one representative algorithm per family, and the external-library registry that sits behind every call. The detail diagram opens up all six families at once. Every node links to the real file on GitHub, so you can keep this page in one tab and the source in another.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/textdistance/life4-textdistance-overview-architecture.svg" alt="TextDistance architecture overview: package init star-importing six algorithm modules, the shared Base contract, one representative algorithm per family, and the libraries.json backend registry fed by the benchmark" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>TextDistance at a glance: one package file re-exporting six algorithm modules, a single Base contract that every class inherits, representative members of the edit, token, sequence and compression families, and the registry plus speed ranking that decide whether a foreign library answers the call. Click any node to open its source file.</em></p>

Reading the overview from left to right:

- [`__init__.py`, L9](https://github.com/life4/textdistance/blob/master/textdistance/__init__.py#L9) is metadata and nothing else: `__version__ = '4.6.2'`, an author string, an MIT licence line, then two star imports that make the algorithms and the `find_ngrams` helper reachable from the package root.
- [`Base`, L18](https://github.com/life4/textdistance/blob/master/textdistance/algorithms/base.py#L18) is the whole contract in one class. It stores `qval` and `external`, defines `maximum` as `max(map(len, sequences))`, and builds `distance`, `similarity`, `normalized_distance` and `normalized_similarity` out of each other so that no individual algorithm has to think about normalisation.
- [`external_answer`, L59](https://github.com/life4/textdistance/blob/master/textdistance/algorithms/base.py#L59) is the shortcut that makes the pure-Python implementation optional. It skips itself when `external` is false or when a subclass supplies its own `test_func`, then walks the registered libraries for its class name and suppresses every exception from the foreign call.
- [`quick_answer`, L85](https://github.com/life4/textdistance/blob/master/textdistance/algorithms/base.py#L85) returns before any matrix is allocated: zero for no arguments, zero for one argument, zero when `_ident` says all inputs are equal, and `maximum` when any input is empty.
- [`Levenshtein._cycled`, L107](https://github.com/life4/textdistance/blob/master/textdistance/algorithms/edit_based.py#L107) is the textbook dynamic program with one twist: it keeps a single previous row, swaps it with the current row on each pass, and seeds `cur` from `numpy.arange` when numpy is importable.
- [`_pure_python_unrestricted`, L205](https://github.com/life4/textdistance/blob/master/textdistance/algorithms/edit_based.py#L205) implements the full Damerau recurrence with a `da` dictionary remembering the last row each character appeared in, so a transposition can span an arbitrary distance instead of one adjacent swap.
- [`_NCDBase`, L32](https://github.com/life4/textdistance/blob/master/textdistance/algorithms/compression_based.py#L32) turns compression into a distance: it tries every permutation of the inputs, keeps the shortest compressed concatenation, and subtracts the individual compressed sizes.
- [`optimize`, L26](https://github.com/life4/textdistance/blob/master/textdistance/libraries.py#L26) reorders the registry at import time by reading `libraries.json`, discarding registered libraries that are absent from the file and sorting the rest by their position in it.

The base class is where the design decisions concentrate, because all 36 algorithms inherit the same five public methods and the same two private fast exits. Everything else in the repository is either a recurrence or a compression trick bolted onto that skeleton.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/textdistance/life4-textdistance-architecture.svg" alt="TextDistance detailed architecture: Base and BaseSimilarity, the LibrariesManager registry with LibraryBase and TextLibrary, and every algorithm class grouped into edit, token, sequence, phonetic, compression and simple families" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detailed view: the base contracts and the library registry at the centre, surrounded by the six exported families. Edit distance dominates the class count, the compression family shares one permutation loop, and the phonetic family reuses the same cost-based recurrence with letter groups instead of edit operations.</em></p>

## From a README Table to 36 Classes

`algorithms/__init__.py` is six star imports and nothing else, so the public surface is exactly whatever those modules declare in `__all__`. Counting them gives ten classes in `edit_based.py`, eight in `token_based.py`, eight in `compression_based.py`, five in `simple.py`, three in `sequence_based.py` and two in `phonetic.py`, for 36 in total across fourteen Python modules and a little over two thousand lines.

Each module also instantiates its classes at the bottom of the file, which is why `textdistance.hamming` is a ready-to-call object while `textdistance.Hamming` is the configurable class. `edit_based.py` ends with eleven such singletons, and `token_based.py` is generous with aliases: `dice` and `sorensen_dice` are both bound to a `Sorensen` instance, so the statistics naming and the information-retrieval naming share one implementation.

Not every file is exported. `vector_based.py` opens with the comment `IMPORTANT: it's just draft` on L2, and `Manhattan`, `Mahalanobis` and `Kulsinski` raise `NotImplementedError` from `__call__`. That is a useful signal about scope: the published surface is the six modules the `__init__` imports, not the directory listing.

## The Fast-Exit Ladder Before Any Matrix

Every algorithm inherits the same preamble. `quick_answer` at L85 handles the degenerate cases so that no dynamic program ever sees them, and `_ident` at L104 is written defensively: it tries `len(set(elements)) == 1` first, then falls back to a pairwise comparison on `TypeError` so that lists and other unhashable sequences still work.

`BaseSimilarity` at L174 inverts those defaults. It overrides `quick_answer` at L181 so that no arguments or a single argument returns `maximum` rather than zero, and an empty argument returns zero rather than `maximum`. It also swaps the two lines that define the class: for a similarity, `__call__` is the primary method and `distance` becomes `maximum` minus it, while for a plain distance the relationship runs the other way.

That inversion is the only structural difference between a distance and a similarity anywhere in the library. It is also why `maximum` is not cosmetic: the normalised methods divide by it, so a class that reports the wrong maximum produces a normalised score outside the 0 to 1 range without ever failing a test.

## One Flag, Three Input Shapes

`_get_sequences` at L117 is a three-branch function and it is the reason a single class can compare characters, words or n-grams. A falsy `qval` splits each sequence on whitespace. A `qval` of 1 returns the sequences untouched, which for text means a character-by-character comparison. Anything higher routes through `find_ngrams` at L27, which is one `zip` over shifted slices and returns a list of tuples.

The counters sit on top of that. `_get_counters` at L133 wraps the output in `collections.Counter`, and `_count_counters` at L159 asks whether the class sets `as_set`, returning `len(set(counter))` or `sum(counter.values())` accordingly. That single attribute is what makes `Jaccard(as_set=True)` treat `t` and `ttt` as equal while the default correctly counts them as different.

The same machinery explains the shape of the token family. `MongeElkan` at L241 holds a class-level `DamerauLevenshtein` instance at L252 and scores each token against every token of the other sequence, keeping the best pairwise similarity, so a word-level comparison of two phrases silently delegates to a character-level distance internally. Set `qval` to `None` and the counters become word counts, which is the mode most duplicate-detection code actually wants.

Textdistance does not pretend to have invented the sequence primitives. `sequence_based.py` imports `SequenceMatcher` from the standard library, and `LCSStr._standart` at L109 calls `find_longest_match` whenever both inputs are shorter than the 200-character threshold set at L137, dropping to a descending n-gram scan in `_custom` above it. The same reasoning applies to the wider Python ecosystem that [CPython](/cpython/) ships: `difflib` remains the zero-dependency baseline that these classes are measured against.

## How libraries.json Decides Who Runs

`libraries.py` builds a `LibrariesManager` prototype at L166 and exports `register` as `reg`. `base.py` then clones that prototype and calls `optimize()` at import time, which is why the ordering in `libraries.json` matters more than the registrations in the source: a library that is registered but missing from the JSON is silently dropped.

The committed JSON covers five algorithms and 15 library entries. Levenshtein has four candidates in measured order, DamerauLevenshtein has four, Hamming has three, Jaro and JaroWinkler have two each, and rapidfuzz appears first in four of the five lists. `LibraryBase.get_function` at L105 is the lazy half of the contract: import the module once, cache the resolved object on the instance, and return `None` on `ImportError` so the loop simply tries the next candidate.

`TextLibrary.check_conditions` at L131 adds the two constraints that actually bite. Every foreign call must receive exactly two sequences, and for text libraries every sequence must be a real `str` with `qval` equal to 1, because the C libraries do not speak Python lists and have no concept of q-grams.

`LibraryBase.setup` at L96 is a small piece of infrastructure that only the benchmark touches: it renders the registered module and function back into a source line, including any presets and the attribute to reach for, so `timeit` can execute exactly the call the library would have made.

The ordering is measured rather than asserted. `benchmark.py` sets `RUNS = 4000` at L47, times three fixed statement pairs against every installed library and against the pure-Python class constructed with `external=False`, discards any external library slower than the internal one, and `Benchmark.save` at L113 rewrites `libraries.json` with the survivors in measured order. The README table is the output of exactly that run on one machine, which explains the spread: for the same 4000-statement batch, rapidfuzz's Damerau-Levenshtein lands near 0.003 seconds against textdistance's own 0.835.

## Honest Limits

The external path only ever compares two strings. `check_conditions` rejects anything else outright, so the README's promise of comparing more than two sequences is a pure-Python-only feature, and a class configured with `external=True` silently takes the slow route whenever a third input appears. Several classes also require numpy rather than merely preferring it: `NeedlemanWunsch` raises `ImportError` at L480 and `Gotoh` at L594 if numpy is missing, so half of the alignment family is unavailable in a bare install.

Equivalence with the foreign libraries is tested by property rather than by example. `tests/test_external.py` pairs every registered library with its internal counterpart under hypothesis-generated text, compares the results with `math.isclose`, and skips the cases each library declares it cannot handle. That is a strong guarantee for the 15 entries it covers and no guarantee at all for the other 30-odd classes.

Textdistance is a reference implementation with an escape hatch, not a search engine. Systems like [Meilisearch](/meilisearch/) and [Typesense](/typesense/) build their own Levenshtein automata and prefix indexes because typo tolerance needs to prune a candidate set, not rank a fixed list. Reaching for this library is the right call when you already have the two sequences in hand, and the honest way to use it is to decide the metric once, set `external=False` when you need determinism across machines, and let the benchmarked ordering do its job everywhere else.

<script type="application/ld+json">
{"@context":"https://schema.org","@type":"TechArticle","headline":"TextDistance Source Tour: 36 String Similarity Algorithms Behind One Python Interface","description":"A source-level tour of TextDistance 4.6.2: the shared Base contract, 36 algorithm classes, q-gram splitting, and the external library speed ranking.","datePublished":"2026-12-13","dateModified":"2026-12-13","author":{"@type":"Organization","name":"PyShine"},"publisher":{"@type":"Organization","name":"PyShine","logo":{"@type":"ImageObject","url":"https://pyshine.com/assets/img/diagrams/textdistance/life4-textdistance-overview-architecture.svg"}},"image":"https://pyshine.com/assets/img/diagrams/textdistance/life4-textdistance-overview-architecture.svg","mainEntityOfPage":{"@type":"WebPage","@id":"https://pyshine.com/textdistance/"},"about":["string similarity","edit distance","TextDistance","fuzzy matching"],"keywords":"textdistance, string similarity, edit distance, levenshtein distance, jaccard index, normalized compression distance, fuzzy matching, python source tour"}
</script>
