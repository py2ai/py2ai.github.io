---
layout: post
title: "python-slugify: How Python Turns Unicode Titles Into Clean URL Slugs"
description: "Inside python-slugify 9.2.1: the slugify dispatch, a frozen legacy path plus the modern one, transliteration backends and a length budget on output."
date: 2026-12-13
header-img: "img/post-bg.jpg"
permalink: /python-slugify/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/python-slugify/un33k-python-slugify-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Text Processing]
keywords: python-slugify, slugify python, unidecode, text-unidecode, allow_unicode, smart_truncate, url slug unicode, transliteration backend
author: "PyShine"
---

Every product page that ships in more than one language eventually meets the same bug report. A Japanese title becomes `%E5%BD%B1%E5%B8%AB%E5%97%8E` in the address bar. A CMS upgrade silently renumbers every article because `C'est déjà l'été.` used to slug to `cest-deja-lete` and now slugs to `c-est-deja-l-ete`. The page still exists; every inbound link and canonical tag pointing at it does not.

`python-slugify` is the package most Python projects reach for at that boundary: version 9.2.1, MIT, one required dependency (`text-unidecode>=1.3`), `requires-python = ">=3.10"`, shipped as both `from slugify import slugify` and a `slugify` console script. Its one-line description, "A Python slugify application that also handles Unicode", does more work than it looks like: the hard part is not replacing spaces with dashes.

The repository is worth reading because of a decision its maintainer made instead of adding features: version 9 put two implementations behind the same name — a permanently frozen legacy path, and a modern path that must be asked for by name. Both are tested, and the difference between them is where the engineering sits.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/python-slugify/un33k-python-slugify-overview-architecture.svg" alt="python-slugify architecture overview showing the public API, the two algorithm implementations, text normalisation, filtering, the length budget, and the CLI plus substitution tables" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The six groups: public surface, two algorithm implementations, Unicode text handling, filtering, the length budget, and the CLI plus substitution tables.</em></p>

Reading the overview from left to right:

- [slugify, L246](https://github.com/un33k/python-slugify/blob/master/slugify/slugify.py#L246) — the only public entry; thirteen positional parameters keep their historical order, and the three new controls are keyword-only.
- [_modern_slugify, L178](https://github.com/un33k/python-slugify/blob/master/slugify/slugify.py#L178) — the opt-in implementation: literal rules, entity decoding, filtering, then the closing length budget.
- [legacy slugify, L107](https://github.com/un33k/python-slugify/blob/master/slugify/_legacy.py#L107) — the frozen copy; its docstring opens with "DO NOT MODIFY" and says deployed sites depend on its exact output.
- [_decode_entities, L47](https://github.com/un33k/python-slugify/blob/master/slugify/slugify.py#L47) — named, decimal and hexadecimal HTML references, one flag per kind.
- [_transliterate, L57](https://github.com/un33k/python-slugify/blob/master/slugify/slugify.py#L57) — lazily imports `unidecode`, `text_unidecode` or `anyascii`; ASCII input returns before any import.
- [_replace_disallowed_unicode, L82](https://github.com/un33k/python-slugify/blob/master/slugify/slugify.py#L82) — the `allow_unicode=True` filter, the only place combining marks count as word characters.
- [_modern_truncate, L109](https://github.com/un33k/python-slugify/blob/master/slugify/slugify.py#L109) — budgets emitted characters rather than internal dashes, then keeps whole words or hard-cuts.
- [parse_args, L10](https://github.com/un33k/python-slugify/blob/master/slugify/__main__.py#L10) — the argparse front end; three flags use `argparse.SUPPRESS` so an omitted flag cannot override a default.
- [PRE_TRANSLATIONS, L55](https://github.com/un33k/python-slugify/blob/master/slugify/special.py#L55) — Cyrillic, German and Greek lists concatenated; nothing applies them unless a caller passes `replacements=`.

Two of those boxes look like duplicates, and they are: `_legacy.py` re-declares its pattern table along with private `_decode_entities` and `_transliterate`, because importing the modern copies would tie frozen output to code still free to change. That duplication is the compatibility guarantee.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/python-slugify/un33k-python-slugify-architecture.svg" alt="python-slugify detail architecture with 34 nodes across eight groups: API and CLI, dispatch, entity decoding, transliteration, filtering, truncation, substitution tables, and the frozen reference plus tests" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: legacy keeps private copies of the entity and transliteration helpers; the modern path adds argument validation, a combining-mark filter and its own truncation helper.</em></p>

## Two algorithms behind one function name

The signature at line 246 is the whole API: thirteen positional parameters ending in `allow_unicode=False`, then a `*`, then `replacement_stage='both'`, `backend='auto'` and `algorithm='legacy'`. Nothing was reordered; everything new is keyword-only, which is how 9.0.0 shipped without breaking positional calls.

Dispatch is four lines. An unknown `algorithm` raises `ValueError` before the text is touched. The default routes to `_legacy_slugify`; `algorithm='modern'` routes to `_modern_slugify`. The `Algorithm` literal at line 33 and the `Backend` literal at line 31 are the same tuples the runtime checks, so a type checker and a `ValueError` agree.

The modern path validates up front, which the legacy path deliberately does not. Line 197 rejects a `bool` `max_length`, because `bool` is an `int` subclass and `max_length=True` silently meant "truncate to one character" for years. Line 199 rejects a non-`str` separator, and unsupported input types get a `TypeError` naming the type.

`regex_pattern` has its own subtlety, handled by `_custom_regex` at line 163. Callers pass the pattern matching disallowed rather than allowed characters, a meaning that flipped in 6.0.1. Empty input must keep the historical default filter, so the helper treats `None` and `''` as "no override", inspects a compiled pattern's `.pattern` to catch `re.compile('')`, and leaves `(?:)` alone as a genuine caller pattern.

The command line is a thin adapter. `parse_args` at line 10 builds the argument parser, splits `old->new` replacement rules on the arrow, and refuses to mix `--stdin` with positional text. `slugify_params` at line 75 assembles the kwargs dict, adding the three new options only when their flag was present. One deliberate change: `--regex-pattern` used to be parsed and ignored, and now it is forwarded.

## From 2,688 expected outputs to a frozen module

The most interesting number here is not in the library, it is in the harness. `tools/check_algorithms.py` contains `check_differential` at line 34, which takes a corpus of 14 strings — from empty input to `影師嗎` — and expands it across 4 separators (`-`, empty, `::`, `x`), 6 length limits (0, -1, 1, 3, 8, 100), 2 word-boundary settings, 2 save-order settings and 2 Unicode settings. Fourteen times four times six times eight is exactly 2,688, and the counter the function returns proves it.

That grid is why `_legacy.py` can claim its only acceptable edits are non-behavioural and must be "verified byte-for-byte against the frozen 2,688-case differential baseline". The reference is frozen from revision `7b6d5d9`, and each case asserts three things: the default call, the explicit `algorithm='legacy'` call, and agreement with that reference. Iterators are handled separately because reusing a consumed iterator would hide a regression — the same reasoning that makes `_modern_slugify` materialise replacement rules into a tuple at line 211.

Around the harness sits disciplined packaging. Seven test files, 136 test methods, two of them large: `tests/test_legacy.py` is 657 lines across four `unittest` classes, `tests/test_release.py` is 458 lines. `tox.ini` declares 18 environments by pairing each interpreter with each backend — Python 3.10 through 3.14 plus PyPy 3.11, times `unidecode`, `text_unidecode` and `anyascii` — and uninstalls `text-unidecode` inside the Unidecode environment so the "auto prefers Unidecode" branch is genuinely exercised. `pyproject.toml` holds the project to `fail_under = 97`.

## Where Unicode stops being an afterthought

The legacy filter is one line: `re.sub(r'[\W_]+', '-', text)`. In Python, `\w` means letters, digits and underscore, and "letters" excludes combining marks. So a Devanagari word splits at its vowel signs, a Thai word at its tone marks, an Arabic word at its harakat. Nothing raises; every Hindi title simply grows dashes inside a word.

The modern filter at line 82 is a hand-written loop, and its docstring states the contract: a combining mark is a word character when it continues a word, and a zero-width non-joiner is kept only between word parts. `_is_combining_mark` at line 75 tests `unicodedata.category` against `frozenset(('Mn', 'Mc'))` but first excludes U+FE00 to U+FE0F and U+E0100 to U+E01EF, because variation selectors are Mn yet choose glyph styles. The joiner branch at line 99 looks one character ahead. For ASCII the loop is skipped and the C regex runs.

Transliteration is deliberately lazy. `_transliterate` at line 57 returns immediately for ASCII — a fix from 9.1.2 that avoids importing the roughly 3 MB `text-unidecode` table in the common case. Otherwise `backend='auto'` tries `unidecode` first and falls back to `text_unidecode` only if the `ModuleNotFoundError` names that exact module; a missing dependency inside an installed backend propagates instead of being masked. Explicit choices never fall back, and the backends disagree: `影師嗎` is `ying-shi-ma` under the Unidecode family, but `yingshima` under AnyASCII.

Entity ordering follows the same pattern. Legacy transliterates first and decodes afterwards, which is why `a&#39;b` yields `ab`; modern decodes first and then removes quotes, which is why the same input yields `a-b`. Modern also replaces the all-or-nothing numeric substitution of `_legacy.py` with a per-match helper at line 36 that leaves surrogate and overflow values in place so their neighbours still decode. This is ordinary [CPython](/cpython/) machinery — `html.entities`, `unicodedata`, `re` — used with a precision a wrapper library usually skips.

## Budgeting the characters the output really emits

`max_length` is where slug libraries quietly lie. Legacy applies the limit to dash-separated text and only then maps dashes to the chosen separator, so `slugify('a b c', separator='::', max_length=3)` returns `a::b` — four characters for a budget of three. That is documented as preserved behaviour, since applications already persist those strings.

Modern mode budgets the emitted width. `_modern_truncate` at line 109 computes the output length as the text length plus the dash count times one less than the separator width, and returns early when the result already fits. Past the limit it keeps each delimiter run attached to its word, which stops a skipped first word from producing a leading separator. The hard-cut branch subtracts the delimiter width from the remaining budget, cuts the word, and right-strips the joiner characters, because a cut ending on an invisible U+200D would compare unequal forever.

The public `smart_truncate` at `_legacy.py` line 68 was left alone on purpose: it calls `str.strip(separator)`, which strips a character set rather than a suffix, so with `separator='x'` the string `xylophone x` loses its leading `x`. Modern slugify uses the private helper instead, letting the historical function keep its quirks while the new one avoids inheriting them.

Culture-specific letters are separate, because transliteration is not translation. `special.py` holds three small tables, and `add_uppercase_char` at line 4 inserts capitalised variants at the front of each — atomically, so a failure mid-loop leaves the caller's list untouched. Passing `replacements=GERMAN, replacement_stage='pre'` turns `ÜBER` into `ueber`, and the assertion at `tests/test_legacy.py` line 241 pins the expanded table with capitals first, which is why the helper inserts rather than appends. That these tables are opt-in rather than automatic is the library's most defensible design choice.

## Honest Limits

Slugs are not identifiers, and the README says so: not guaranteed unique, not filesystem-safe on every OS, not safe as an entire URL. Uniqueness is your problem, not the library's — a [Django](/django/) `SlugField` with a unique constraint and a retry loop, or the primary key of a [Meilisearch](/meilisearch/) index, imposes a discipline no pure function can.

The frozen legacy path is a long-term commitment with a real cost. Every improvement must be expressed twice or not at all; the contribution policy says unsolicited pull requests are not reviewed because verifying against the frozen output is the expensive part; and the repository carries a 3.6 MB `historical-evidence.json` under `docs/release-9/` as an audit trail. Its stability comes from refusing to fix things.

Modern mode is narrower than "handles Unicode" suggests. It counts Python characters, not graphemes, so a flag or family emoji is several characters and truncation can split a sequence that renders as one glyph. It normalises with NFKC, which does not preserve exact code points, and `allow_unicode=True` does not keep emoji by default. ASCII and curly apostrophes are also distinct, so `Baby’s shoes` needs an explicit pre-replacement to agree with `Baby's shoes`.

The dependencies are the last weak point. `text-unidecode` offers Artistic-or-GPL licensing, Unidecode is GPL, AnyASCII is ISC, and the base install always pulls `text-unidecode` whether or not you select another backend. For a package whose output lands in persisted database keys, pinning the library and the backend together is not optional advice; it is the only way a stored URL keeps resolving after a routine upgrade.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "python-slugify: How Python Turns Unicode Titles Into Clean URL Slugs",
  "description": "Inside python-slugify 9.2.1: the slugify dispatch, a frozen legacy path plus the modern one, transliteration backends and a length budget on output.",
  "datePublished": "2026-12-13",
  "dateModified": "2026-12-13",
  "author": { "@type": "Organization", "name": "PyShine" },
  "publisher": { "@type": "Organization", "name": "PyShine", "logo": { "@type": "ImageObject", "url": "https://pyshine.com/assets/img/logo.png" } },
  "mainEntityOfPage": { "@type": "WebPage", "@id": "https://pyshine.com/python-slugify/" },
  "about": { "@type": "SoftwareSourceCode", "name": "python-slugify", "codeRepository": "https://github.com/un33k/python-slugify", "programmingLanguage": "Python" }
}
</script>
