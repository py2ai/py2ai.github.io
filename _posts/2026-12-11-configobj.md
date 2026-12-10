---
layout: post
title: "configobj Internals: How a Nested INI Reader, List Values, Interpolation and a Validation Schema Round-Trip a File"
description: "A source tour of configobj 5.0.9: nested Section mappings, list and quoting rules, interpolation engines, the VdtParamError schema layer, and write()."
date: 2026-12-11
header-img: "img/post-bg.jpg"
permalink: /configobj/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/configobj/diffsk-configobj-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Configuration]
keywords: configobj python, ConfigObj, configspec, Validator, is_integer, VdtParamError, list_values, interpolation engine, nested ini file, config round trip
author: "PyShine"
---

Every Python project starts with an INI file and a copy of `configparser`. Then someone asks for nested sections, then for a list value, then for the comments to survive a rewrite, then for a schema that fails loudly when a key is misspelled. At that point `configparser` stops being enough and people reach for something heavier — and usually inherit a parser they cannot read.

`configobj` is the library that answered those four questions in 2005 and never needed a grammar file to do it. Its whole model is one sentence: a config file is a `dict`, sub-sections are `dict`s inside it, and everything else the format promises — key order, comments, list values, defaults — is carried by ordinary mapping state plus a handful of parallel lists.

Version 5.0.9 of `DiffSK/configobj` is a small tree. `src/configobj/__init__.py` is 2,490 lines and `src/configobj/validate.py` is 1,445, the tests put 70 functions in `src/tests/test_configobj.py` beside `test_validate.py`, `test_validate_errors.py` and a doctest module, and `pyproject.toml` is four lines long because `setup.cfg` still does the work. The changelog for this release is two bullets, one of which reads "fix CVE-2023-26112, ReDoS attack" — worth keeping in mind, because this reader is built almost entirely out of regular expressions.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/configobj/diffsk-configobj-overview-architecture.svg" alt="Architecture overview of configobj showing ConfigObj, _load, _parse, the _keyword and _sectionmarker regexes, _valueexp, _handle_value, _quote, Section, InterpolationEngine, write and Validator" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>configobj in one picture: one regex-driven parse loop feeds a dict subclass, a writer re-emits that dict, and a schema layer type-checks it in place.</em></p>

Reading the overview from left to right: `ConfigObj` is the object you construct, `_load` is what actually normalises a filename, a `pathlib.Path`, a file-like object or a dict into a list of text lines, `_parse` is the single forward pass over those lines, the three regexes are the grammar, `_handle_value` is where commas become lists, `Section` is the dict subclass that stores the result, `InterpolationEngine` resolves `%(key)s` on read, `write` walks the sections back out, and `Validator` type-checks everything against a configspec. The anchors:

- [ConfigObj, L1067](https://github.com/DiffSK/configobj/blob/release/src/configobj/__init__.py#L1067) — the public class, a `Section` subclass whose constructor takes fifteen parameters including `list_values` and `interpolation`.
- [Section, L454](https://github.com/DiffSK/configobj/blob/release/src/configobj/__init__.py#L454) — the mapping; `_initialise` at L508 creates `scalars`, `sections`, `comments`, `inline_comments`, `defaults` and `extra_values`.
- [_parse, L1548](https://github.com/DiffSK/configobj/blob/release/src/configobj/__init__.py#L1548) — the whole parser: one `while` loop, one cursor called `this_section`, no lookahead and no tree.
- [_valueexp, L1100](https://github.com/DiffSK/configobj/blob/release/src/configobj/__init__.py#L1100) — the single regex that splits a value into list members, a final member, an empty-list comma and a comment.
- [_handle_value, L1854](https://github.com/DiffSK/configobj/blob/release/src/configobj/__init__.py#L1854) — turns those groups into Python data, and the reason a lone comma means `[]`.
- [InterpolationEngine, L282](https://github.com/DiffSK/configobj/blob/release/src/configobj/__init__.py#L282) — the template-method base for `%(key)s` substitution, with loop detection in `recursive_interpolate`.
- [write, L2024](https://github.com/DiffSK/configobj/blob/release/src/configobj/__init__.py#L2024) — walks `scalars` then `sections`, re-quotes every value and joins the result with the newline style it saw on read.
- [Validator, L445](https://github.com/DiffSK/configobj/blob/release/src/configobj/validate.py#L445) — seventeen built-in checks registered in a `functions` dict, plus a cache of parsed check strings.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/configobj/diffsk-configobj-architecture.svg" alt="Detailed architecture of configobj showing ConfigObj, BOMS, _handle_bom, _decode, _keyword, _sectionmarker, _valueexp, _handle_value, _triple_quote, _parse, _match_depth, _multiline, _handle_error, Section, __setitem__, __getitem__, _interpolate, InterpolationEngine, ConfigParserInterpolation, TemplateInterpolation, interpolation_engines, write, _write_line, _write_marker, _quote, _handle_configspec, _set_configspec, ConfigObj.validate, flatten_errors, get_extra_values, Validator, _parse_check, VdtParamError and is_integer" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Detail view: thirty-four symbols in eight clusters, from BOM sniffing through the parse loop and the Section model to the two halves of the schema layer.</em></p>

## A dict subclass that remembers the file

`Section.__init__` at L482 is short. It calls `dict.__init__`, stores `parent`, `depth`, `main` and `name`, then replays whatever `indict` it was handed through `self[entry] = value` — explicitly, so `__setitem__` runs instead of `dict.__init__` swallowing the assignments.

`__setitem__` at L565 does the dispatch. A key must be a `str` or you get a `ValueError`. An existing `Section` is adopted and its key appended to `sections`. A plain `dict` with `unrepr` false becomes a child `Section` at `depth + 1`, key appended to `sections` too. Everything else is a scalar and goes to `scalars`. Because both lists preserve insertion order, iteration follows the file, not the hash table — which is why `write` reproduces key order without storing it anywhere.

Comments live beside the mapping rather than in it: `comments[key]` holds the lines above a key, `inline_comments[key]` holds the text after the `#`, and `_parse` fills both at L1699 and L1700. Section headers get the same treatment at L1626.

## Lists, quoting, and one pass of regex

The grammar is three compiled patterns on the class. `_keyword` at L1070 splits a line into indentation, key and value, and the key alternation tries double quotes, then single quotes, then an unquoted key. `_sectionmarker` at L1083 captures the opening bracket run and the closing bracket run separately, and `_parse` at L1587 simply compares their counts: that count *is* the nesting depth. `_valueexp` at L1100 is the clever one, because it matches quoted list members before unquoted ones, so `a, "b, c", d` splits into three items and not four.

`_handle_value` at L1854 is short but does three distinct jobs. In configspec mode it returns the raw value untouched. With `list_values=False` it falls back to `_nolistvalue` and never unquotes. Otherwise it trusts `_valueexp`, and the two special cases fall straight out of the groups: a lone comma yields `[]` at L1882, and a trailing comma means a one-member list.

Writing back is the inverse and lives in `_quote` at L1763. An empty list writes as `,`, a single-member list as `member,`, and a real list joined with `, `. A string needs no quotes if it neither starts nor ends with whitespace or a quote and contains no comma; otherwise it gets single quotes — unless it contains both `'` and `"` or a newline, in which case it escalates to triple quotes. A value containing both triple delimiters makes `_get_triple_quote` at L1844 raise.

## From a check string to a typed value

A configspec is just another `ConfigObj`, parsed with `_inspec=True` by `_handle_configspec` at L1938 so that `integer(default=3)` stays verbatim. Validation is then a string parser bolted onto a value checker.

`Validator._parse_check` at L633 does the string parsing. `_func_re` at L518 separates the name from the argument list, `_matchfinder` at L533 proves the arguments are well formed against `_paramstring` at L203, and `_paramfinder` pulls each one out. In the loop, a `list(...)` form is handled first by `_list_arg` at L169 and dispatched to `_list_handle` at L680, then a `key=value` form by `_key_arg` at L521, and anything left is positional. A `default` keyword is popped at L669 so the check function never receives it.

Two error classes keep the failure modes apart. `VdtParamError` at L359 subclasses `SyntaxError`: the check *string* is malformed. `VdtTypeError` at L371 subclasses `ValidateError`: the string was fine, your value was not. `_is_num_param` at L719 sits in between, converting `min` and `max` and raising the parameter error when the conversion fails.

The check functions are ordinary callables. The `functions` dict built at L540 holds seventeen names, including the empty string and `pass` for a no-op, `integer` at L756, `list` at L967, `force_list` at L1200 and `option` at L1289. Check strings are memoised in `_cache` by `_parse_with_caching` at L610, which copies arguments out before caching.

`ConfigObj.validate` at L2138 is the driver. It walks `configspec.scalars`, treats any key absent from the file as missing so a `default=` can fill it, calls `validator.check` inside a nested `validate_entry` closure at L2199, and writes the converted value back only when `check != val` or the key was missing. That conditional at L2237 is why re-validating an already-validated object is idempotent. Missing keys that came from a default are recorded in `section.defaults` so `write` knows not to emit them. Repeated sections are handled by reserving `__many__` and `___many___` at L2253, with `RepeatSectionError` at L263 for the section-level case.

Reporting is two functions. `flatten_errors` at L2404 recurses the nested `True`/`False`/exception tree into sorted `([sections], key, result)` tuples, and `get_extra_values` at L2464 does the mirror image: everything in the file the spec never mentioned.

## Writing the file back

`write` at L2024 builds a list of lines and then joins it once. It switches interpolation off at L2047 and restores it at L2092, so `%(home)s` is written as the literal text in the file, not the expansion you saw on read. Then it iterates `section.scalars + section.sections` at L2058, skips anything recorded in `section.defaults` at L2059, re-emits the stored comment block, and either writes a key/value line or emits a section marker and recurses at L2077.

`_write_line` at L1987 and `_write_marker` at L2001 are both one-liners over string formatting. The indentation comes from `self.indent_type * section.depth` at L2057 — and `indent_type` is not something you provide: `_parse` adopts the indentation of the first indented line at L1586, so tabs come back as tabs.

The tail of `write` handles bytes. Newlines default to `os.linesep`, with a Windows-specific hack at L2113 that downgrades to `\n` in text mode to avoid `\r\r\n`. The joined string is encoded with `self.encoding`, then `default_encoding`, then `ascii`, written in binary mode at L2135 and prefixed with a UTF-8 BOM when the original had one. With no filename and no `outfile`, `write` returns the list of lines instead of touching disk.

## Interpolation is a dict lookup

`interpolation_engines` at L444 has exactly two entries, `configparser` and `template`, and `Section._interpolate` at L525 caches whichever class it resolves on first access. An unknown engine name quietly sets `main.interpolation` to false rather than raising.

The base class does the hard part: `_KEYCRE` at L291 matches `%(key)s` and `recursive_interpolate` at L304 walks it depth-first with a `backtrail` keyed by `(key, section.name)`, raising `InterpolationLoopError` on re-entry. `ConfigParserInterpolation._parse_match` at L411 reproduces `configparser`'s lookup order — current section, its `DEFAULT`, then the parent, up to the top — which is why the default engine is named after [CPython](/cpython/)'s stdlib parser. `TemplateInterpolation` at L418 changes only that method.

## Honest Limits

A parsed value is a string, or a list of strings, and nothing else. Type conversion happens only when a configspec is present and `validate` has run, and `stringify` defaults to true, so the object you validate is the same object that gets written — validation mutates in place. `copy=True` is the only way to validate without mutating.

The loop guard is the `backtrail`, not the depth constant. `MAX_INTERPOL_DEPTH = 10` is defined at L106 and referenced nowhere else in the package, a leftover from an earlier implementation. `unrepr` is the same story: the modern path at L195 is a call to `ast.literal_eval`, while the `Builder` class at L137 and the `compiler` global at L26 are legacy scaffolding from a Python 2 world.

The parsing surface is regex, and regex has a worst case: the 5.0.9 changelog's "fix CVE-2023-26112, ReDoS attack" line is the honest warning. A config file you did not write is still untrusted input.

Finally, scope. There is no schema language beyond the configspec string, no environment-variable layer, and no merge of multiple files — you compose those yourself. What you do get is a reader small enough to read, a writer that reproduces the file it read, and a test suite that pins the behaviour: `setup.cfg` carries `python_files = src/tests/test_*.py` under `[tool:pytest]`, so everything is plain [pytest](/pytest/) functions, and a two-line `.coveragerc` sets `branch = True` for [coverage.py](/coveragepy/). If you need an INI file that reads, validates and writes back without surprises, it is still the one that does it in under five thousand lines.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "configobj Internals: How a Nested INI Reader, List Values, Interpolation and a Validation Schema Round-Trip a File",
  "description": "A source tour of configobj 5.0.9: nested Section mappings, list and quoting rules, interpolation engines, the VdtParamError schema layer, and write().",
  "image": "https://pyshine.com/assets/img/diagrams/configobj/diffsk-configobj-overview-architecture.svg",
  "datePublished": "2026-12-11",
  "dateModified": "2026-12-11",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "logo": {"@type": "ImageObject", "url": "https://pyshine.com/assets/img/logo.png"}},
  "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/configobj/"},
  "about": {"@type": "SoftwareSourceCode", "name": "configobj", "codeRepository": "https://github.com/DiffSK/configobj", "programmingLanguage": "Python"}
}
</script>
