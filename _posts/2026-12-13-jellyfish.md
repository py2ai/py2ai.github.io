---
layout: post
title: "jellyfish: How Python's Rust String Matching Library Implements Jaro-Winkler, Soundex and Levenshtein"
description: "Inside jellyfish 1.3.0: the PyO3 binding layer that exposes eleven Rust string kernels, how Jaro-Winkler, Damerau and Soundex are coded, and the CSV tests."
date: 2026-12-13
header-img: "img/post-bg.jpg"
permalink: /jellyfish/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/jellyfish/jamesturk-jellyfish-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Text Processing]
keywords: jellyfish python, jaro winkler python, levenshtein distance python, soundex metaphone nysiis, pyo3 rust extension, fuzzy string matching, damerau levenshtein, match rating approach
author: "PyShine"
---

Every data team has a table of names that should match and does not. The vendor export spells it `Catherine`, the CRM spells it `Kathryn`, and the join returns nothing. The reflex is a fuzzy matching library, and in Python the short list has barely changed in a decade: `fuzzywuzzy`, `rapidfuzz`, `textdistance`, and `jellyfish`, the quiet one sitting in requirements files long before "fuzzy" became a product category.

`jellyfish` is unusual among those four because it is a Rust library wearing a Python coat. The repository at `jamesturk/jellyfish` holds twelve Rust files in `src/`, four Python files, a directory of CSV fixtures, and essentially nothing else. Version 1.3.0 shipped in October 2026 with a one-line changelog entry fixing Metaphone's handling of word-final `GH`, which tells you how mature the algorithm surface has become: the interesting work now happens at the edges.

That small surface is why the repo is worth reading: eleven callable functions, each a self-contained answer to a well-defined question, with no place to hide a bad decision.

## A Rust core with a Python face

The split is total. The Python package is a facade: `python/jellyfish/__init__.py` is four lines, and the only structural statement in it is `from ._rustyfish import *` on line 3, followed by an import of a deprecated pure-Python twin on line 4. Everything a user calls is a compiled symbol from a `cdylib` crate built by maturin.

The other half is the binding module. `src/rustyfish.rs` is 107 lines and contains eleven `#[pyfunction]` wrappers plus one `#[pymodule]` registration block. Each wrapper does nothing but unwrap arguments and forward to a kernel: `damerau_levenshtein_distance` on line 18 is a single `Ok(_damerau(a, b))`, and `metaphone` on line 87 is `Ok(_metaphone(a))`. Where a kernel can fail, the wrapper translates the error type — `match_rating_codex` maps a `Result<String, String>` into a `PyValueError` on line 61, and `match_rating_comparison` on line 66 returns `Option<bool>` so that an uncomparable pair becomes `None` instead of raising.

Because the kernels are ordinary Rust functions with `&str` inputs and plain return types, they are unit-testable without a Python interpreter, and because the wrappers are trivial, there is almost no place for a Python-semantics bug to hide. The same architecture shows up in every large Rust-backed Python library, from [Polars](/polars/) down to single-purpose crates: a thin `#[pyfunction]` skin over something that would compile on its own. [Rust's extension-module story](/rust/) is why the shape has become the default for performance-sensitive Python code.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/jellyfish/jamesturk-jellyfish-overview-architecture.svg" alt="jellyfish architecture overview: the Python package surface, the PyO3 binding layer, shared FastVec primitives, the similarity kernels and the phonetic encoders" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The six layers of jellyfish: a four-line package facade, the PyO3 binding module, the shared allocation primitive, four similarity kernels, three phonetic encoders, and the CSV harness that drives the tests.</em></p>

Reading the overview from left to right:

- [__init__.py, L3](https://github.com/jamesturk/jellyfish/blob/main/python/jellyfish/__init__.py#L3) — the star import that makes every compiled symbol appear as `jellyfish.<name>`, with no Python wrapper in between.
- [_rustyfish, L93](https://github.com/jamesturk/jellyfish/blob/main/src/rustyfish.rs#L93) — the `#[pymodule]` entry point, followed by eleven `m.add_function` calls that register the public surface.
- [jaro_winkler_similarity, L44](https://github.com/jamesturk/jellyfish/blob/main/src/rustyfish.rs#L44) — `Option<bool>` for `long_tolerance`, so the Python default of `None` selects the plain Winkler path.
- [vec_jaro_or_winkler, L12](https://github.com/jamesturk/jellyfish/blob/main/src/jaro.rs#L12) — one generic scorer over any `PartialEq` slice, which is how graphemes and plain items share a single implementation.
- [FastVec, L5](https://github.com/jamesturk/jellyfish/blob/main/src/common.rs#L5) — the type alias that makes every temporary buffer a stack array until it exceeds 32 elements.
- [vec_damerau_levenshtein_distance, L46](https://github.com/jamesturk/jellyfish/blob/main/src/levenshtein.rs#L46) — the transposition-aware recurrence, kept separate from the two-row Levenshtein loop beside it.
- [jaccard_similarity, L4](https://github.com/jamesturk/jellyfish/blob/main/src/jaccard.rs#L4) — set intersection over union, with `ngram_size` deciding whether the sets hold chunks or words.
- [metaphone, L12](https://github.com/jamesturk/jellyfish/blob/main/src/metaphone.rs#L12) — the ten-letter phonetic table as a single `match` over characters with two-character lookahead.

## What the eleven functions actually compute

Four of the functions are similarity scores. `jaro_similarity`, `jaro_winkler_similarity` and `jaro_winkler_similarity_longtol` all land on the same routine in `src/jaro.rs`, which takes a `JaroVersion` enum on line 6 and converts it into a pair of booleans on lines 83 to 87. The scoring is the textbook version: a search window of `max(len) / 2 - 1` computed with a saturating subtraction on line 26, two `bool` flag arrays, a transposition count that is halved with integer division, and a three-term weight. The Winkler boost only applies above 0.7 and only for the first four characters on line 92, with the long-tolerance correction gated by the condition on line 105.

The Levenshtein file is two algorithms sharing one file. The plain version keeps a single `cur` row and clones it into `prev` at the top of each iteration, so the memory cost is two rows of `usize` rather than a full matrix. The Damerau version cannot do that, because transpositions need to look back at the last row where a character was seen: it allocates a flat vector of `(len1 + 2) * (len2 + 2)` cells on line 57, indexes it through a closure on line 58, and tracks positions in an `AHashMap` sized to the longer input on line 54. The comment above the vector says the flat array is there to replace a `Vec<Vec<usize>>` for speed, which is the kind of note you only write after profiling.

`jaccard_similarity` is the newest addition and the least conventional. It builds two owned `HashSet<String>` values out of `Cow` n-grams, counts the intersection by membership tests, and derives the union by subtraction. The n-gram splitter on line 27 has two modes: when `ngram_size` is `None` it splits on whitespace, and when it is set it uses `chunks(size)` on line 32, which produces non-overlapping character groups rather than the sliding windows most libraries produce. That is a real behavioural difference, and one you only find by reading the source.

The three phonetic encoders each walk the string once. `soundex` uppercases, normalises to NFKD, then applies a closure-based table on line 14, treating `H` and `W` as transparent and breaking at four characters. `metaphone` uses a sentinel `'*'` for positions past the end, skips doubled letters except `C` on line 39, emits `'0'` for `TH`, and silences `G` before a non-vowel `H` — the exact rule that 1.3.0 patched. `nysiis` is written as seven numbered steps, starting with the `MAC` to `MCC` rewrite on line 18, and it is the only kernel that can emit two characters from one input, using `smallvec!["A", "F"]` for the `E` before `V` case.

## From CPython C to PyO3: what the rewrite cost and bought

Before 1.0 this library was a CPython extension in C. The current tree keeps the earlier implementation as `python/jellyfish/_jellyfish.py`, 523 lines of pure Python covering ten of the eleven functions, and the file's own `_check_type` helper warns on every call that the module is deprecated. It is not dead weight: the pytest suite uses it as an oracle.

The migration story is visible in three files. `Cargo.toml` declares a `cdylib` on line 15, pins `pyo3` 0.30.1 on line 18, and adds `unicode-segmentation`, `unicode-normalization`, `smallvec`, `ahash` and `num-traits` on the following lines. `pyproject.toml` wires maturin as the build backend on lines 2 and 3, requires Python 3.11 or newer on line 8, and names the module `jellyfish._rustyfish` on line 28 with the `python` and `pyo3/extension-module` features enabled. `src/lib.rs` then makes the binding module conditional: lines 27 to 30 wrap `mod rustyfish` in `#[cfg(feature = "python")]`, and since the crate defines no default features, a plain `cargo test` never compiles the binding layer at all.

The allocation strategy is the clearest sign that this was tuned rather than transliterated. `FastVec` is `SmallVec<[T; 32]>`, with the comment in `src/common.rs` explaining that most strings are short, and grapheme slices, DP rows and encoder output all use it, so comparing two average names allocates nothing for working buffers. The other deliberate choice is grapheme-cluster iteration: `jaro`, `levenshtein`, `hamming`, `match_rating` and `nysiis` all call `UnicodeSegmentation::graphemes(s, true)`, which is what keeps accented input from producing nonsense distances. The two older encoders, `metaphone` and `soundex`, still flatten through NFKD into a `FastVec<char>` instead. Getting that guarantee in pure Python — combining marks, surrogate pairs — is the work [CPython's own string internals](/cpython/) handle for you.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/jellyfish/jamesturk-jellyfish-architecture.svg" alt="jellyfish detail architecture: Python package files, the PyO3 binding surface, shared FastVec primitives, every similarity and phonetic kernel, the Match Rating pair and the verification harness" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: eleven wrappers fan out to eight kernels, all of them resting on one SmallVec alias, with the Python twin and the CSV fixtures feeding the same assertions.</em></p>

## Where the semantics are decided

The most instructive file is `src/match_rating.rs`, the only algorithm where the return type had to change shape. Match Rating requires alphabetic input; the Python twin raises `ValueError`, the Rust kernel returns `Err(String)`, and the binding converts one into the other on line 61. The comparison has three outcomes — true, false, not comparable — which Rust expresses as `Result<bool, String>` and Python as `True`, `False`, `None`. The arithmetic is on line 95: `6 - max(unmatched_forward, unmatched_backward)`, compared against a threshold of 5 for four characters or fewer, stepping down to 2 above eleven. It is also where the grapheme handling hits a documented limit: the codex is truncated with `chars().take(3)` and `chars().rev().take(3)` because slicing a `String` at a byte boundary would panic.

The verification method is the other thing worth copying. `src/testutils.rs` is 98 lines and holds three comparators: floats with an absolute tolerance of 0.001, integer distances, and string encodings. Every kernel has a `#[cfg(test)]` module naming a CSV file. The fixture directory holds 14 CSV files; the 12 referenced ones contain 198 rows, with Metaphone largest at 61 and Jaro smallest at 5. `tests/test_jellyfish.py` re-reads the same fixtures through a fixture parametrised over `"python"` and `"rust"` on line 11, so each row is asserted twice — except jaccard, which has no Python twin and is covered only by `cargo test`. Two files are leftovers: `testdata/porter.csv` with 23,531 rows and `testdata/wagner_fischer.csv` with 6 have nothing in the tree that reads them.

## Honest Limits

The documentation has drifted from the code. `docs/index.md` tells you to `import jellyfish.rustyfish` and to branch on `jellyfish.library`, but the package exposes `jellyfish._rustyfish`, and the four-line `__init__.py` sets no `library` attribute at all. Anyone following that page gets an `AttributeError`; the stub file `__init__.pyi` is the accurate signature list.

The Jaccard function is also not interchangeable with other implementations: `chunks(size)` never slides a window, so numbers from a search backend's n-gram similarity will not line up, and the docs do not say so.

Metaphone and Soundex are character-based, not grapheme-based. Both normalise with NFKD and then treat each resulting `char` as one unit, so a composed character can expand into a base letter plus combining marks that the tables then have to cope with. The five grapheme-aware kernels will not make that mistake, but the inconsistency between the two families is real and undocumented.

The crate is built for exactly one consumer. `crate-type` is `cdylib` alone, the `python` feature is the only feature declared, and nothing suggests the kernels are meant to be published as a Rust library for other crates to link against. If you want these algorithms in Rust, this is not the dependency you are looking for.

Finally, the test corpus is thin where it matters most. Levenshtein is verified against 6 rows and Jaro against 5, while Metaphone gets 61. Those fixtures are inherited from the original test suite: they cover obvious cases well and edge cases barely at all — no test exercises a combining mark, a zero-width joiner, or a string over 32 graphemes, which is precisely where `FastVec` spills to the heap. The algorithms are correct; the evidence is narrower than the CI matrix, which builds wheels for CPython 3.11 through 3.15 and PyPy 3.11 on Linux x64, aarch64 and armv7, three musllinux targets, Windows x64, x86 and ARM64, and macOS, suggests.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "jellyfish: How Python's Rust String Matching Library Implements Jaro-Winkler, Soundex and Levenshtein",
  "description": "Inside jellyfish 1.3.0: the PyO3 binding layer that exposes eleven Rust string kernels, how Jaro-Winkler, Damerau and Soundex are coded, and the CSV tests.",
  "datePublished": "2026-12-13",
  "dateModified": "2026-12-13",
  "author": { "@type": "Organization", "name": "PyShine" },
  "publisher": { "@type": "Organization", "name": "PyShine", "logo": { "@type": "ImageObject", "url": "https://pyshine.com/assets/img/logo.png" } },
  "mainEntityOfPage": { "@type": "WebPage", "@id": "https://pyshine.com/jellyfish/" },
  "about": { "@type": "SoftwareSourceCode", "name": "jellyfish", "codeRepository": "https://github.com/jamesturk/jellyfish", "programmingLanguage": "Rust" }
}
</script>
