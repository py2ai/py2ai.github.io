---
layout: post
title: "pyupgrade Internals: Token-Based Rewrites for Newer Python Syntax"
description: "A source tour of pyupgrade: how AST callbacks and token splicing rewrite Python syntax for newer interpreters, gated by version targets and 47 rule modules."
date: 2026-12-10
header-img: "img/post-bg.jpg"
permalink: /pyupgrade/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/pyupgrade/asottile-pyupgrade-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Linting]
keywords: pyupgrade, Python syntax upgrade, token rewriting, AST callbacks, code modernization, pre-commit
author: "PyShine"
---

Every long-lived Python codebase ends up carrying syntax that the language moved past: `typing.List[int]` instead of `list[int]`, `Optional[str]` instead of `str | None`, `u"legacy"` string prefixes, and `if sys.version_info < (3, 6):` branches guarding code that no interpreter will ever take again. Cleaning this up by hand is dull, and doing it with search-and-replace is dangerous, because the same text appears inside strings, comments and docstrings.

That is the gap pyupgrade fills. It is Anthony Sottile's command-line tool and pre-commit hook that upgrades syntax for newer versions of Python, and its design is unusually disciplined for a rewriter: instead of parsing a file and regenerating source from an abstract syntax tree, it keeps the original bytes and surgically replaces only the tokens it can prove are safe to touch. The result is a tool that rewrites scary-looking files without reflowing your formatting.

This tour walks the actual repository at version 3.22.0, which declares `python_requires >=3.11` and a single runtime dependency, `tokenize-rt>=6.1.0`. We will follow the two passes, the callback registry, the version gates, and the token helpers that do the cutting. Everything below is anchored to files and symbols in the tree rather than to the README's promises.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pyupgrade/asottile-pyupgrade-overview-architecture.svg" alt="pyupgrade overview architecture diagram" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>The two-stage design: command-line entry feeds a plugin pass that maps AST offsets to token callbacks, then a token-only pass, with helpers and version settings shared between them.</em></p>

Reading the overview from left to right:

- [main, L340](https://github.com/asottile/pyupgrade/blob/main/pyupgrade/_main.py#L340) defines every version flag, from `--py3-plus` through `--py315-plus`, and loops over the filenames.
- [_fix_file, L303](https://github.com/asottile/pyupgrade/blob/main/pyupgrade/_main.py#L303) decodes the file, runs both passes, and writes only when the text really changed.
- [_fix_plugins, L57](https://github.com/asottile/pyupgrade/blob/main/pyupgrade/_main.py#L57) parses once, collects callbacks keyed by token offset, and replays them in reverse.
- [visit, L73](https://github.com/asottile/pyupgrade/blob/main/pyupgrade/_data.py#L73) is the explicit-stack AST walk that produces the offset-to-callback dictionary.
- [register, L62](https://github.com/asottile/pyupgrade/blob/main/pyupgrade/_data.py#L62) is the decorator that appends a visitor to `FUNCS` for one AST node type.
- [_should_rewrite, L20](https://github.com/asottile/pyupgrade/blob/main/pyupgrade/_plugins/typing_pep585.py#L20) shows how a single rule consults `min_version` and the `annotations` import before acting.
- [replace_name, L451](https://github.com/asottile/pyupgrade/blob/main/pyupgrade/_token_helpers.py#L451) collapses a run of name tokens into one replacement while keeping the original offset.
- [_fix_union, L35](https://github.com/asottile/pyupgrade/blob/main/pyupgrade/_plugins/typing_pep604.py#L35) rewrites `Union[...]` into pipe syntax with bracket and comma bookkeeping.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pyupgrade/asottile-pyupgrade-architecture.svg" alt="pyupgrade detailed architecture diagram" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>Detail view: 47 rule modules register 54 callbacks against AST types; each callback reaches into the token layer through helpers such as parse_call_args, Block, victims and remove_brace.</em></p>

## Two Passes, One Source of Truth

`_fix_file` is the clearest statement of the architecture. It reads bytes, decodes to text, hands the text to `_fix_plugins`, then hands the result to `_fix_tokens`, and finally compares the output with the original. When a file is non-UTF-8 the tool refuses to guess and prints a message, returning 1. When the text changed, it prints `Rewriting <filename>` to standard error and writes with UTF-8 and `newline=''`, so line endings survive untouched.

`_fix_plugins` does the AST-aware work. It calls `ast_parse`; on `SyntaxError` it returns the input unchanged. It then calls `visit(FUNCS, ast_obj, settings)` and bails out early when no callbacks were produced. Only after that does it tokenize with `src_to_tokens`, run `_fixup_dedent_tokens` to repair a tokenizer quirk where `DEDENT` and `UNIMPORTANT_WS` can arrive in the wrong order, and iterate with `reversed_enumerate`. Iterating backwards matters: if a callback deletes or inserts tokens at an index, every offset earlier in the list is still valid. The inner loop is `callbacks.get(token.offset, ())` and then `callback(i, tokens)`, with a comment noting that `.get()` on the defaultdict cut this function's self time by almost half. The pass returns `tokens_to_src(tokens).lstrip()`.

The second pass, `_fix_tokens`, is deliberately dumber and works even when the module cannot be imported. It scans string tokens for invalid escape sequences and `u` prefixes, removes provably extraneous parentheses, converts `.format` and `.encode` calls, and deletes a PEP 263 coding cookie when it sits in the first two lines. Because the two passes share the same token stream abstraction, a change made by a plugin callback is visible to the token checks, and vice versa.

Each token rewrite is guarded by its own proof. `_fix_escape_sequences` only acts when a string contains at least one escape outside `ESCAPE_STARTS`; if every escape is invalid it makes the literal raw, and if valid and invalid escapes are mixed it backslash-escapes only the invalid ones. `_fix_extraneous_parens` walks bracket depth and refuses to touch anything containing a top-level comma or `yield`, which would change a tuple or coroutine. `_fix_format_literal` first checks that the format placeholders are the integers 0, 1, 2 in order, then strips the numeric keys. `_fix_encode_to_binary` accepts only ascii, utf-8 and iso8859-1 encodings, and rejects non-ASCII text, `\u`, `\U`, `\N` and `\x` escapes when they would change bytes. None of these decisions need the AST, which is exactly why they live in the second pass.

## Registering Rules as Callbacks

`pyupgrade/_data.py` holds the registry. `register(tp)` is a decorator factory: it appends the visitor function to `FUNCS[tp]`, a `collections.defaultdict(list)`. Visitors are generators that yield `(offset, token_func)` pairs, where the offset is a `tokenize_rt.Offset` of line and column. `visit` builds a `State` holding the settings, a `from_imports` mapping, and an `in_annotation` flag, then performs an iterative depth-first walk rather than relying on recursion.

Two details make the walk more than a dispatcher. First, when the walker descends into an `annotation` or `returns` field, it swaps in a state with `in_annotation=True`, so rules can tell a runtime expression from a type annotation. Second, when it sees an `ImportFrom` from one of the eighteen modules in `RECORD_FROM_IMPORTS`, it records the unaliased names in `state.from_imports`. That is why `typing_pep585` can match both `typing.List` and a bare `List` imported with `from typing import List`, without a separate name resolver.

Discovery is automatic. `_import_plugins` walks the `pyupgrade._plugins` package with `pkgutil.walk_packages` and imports every module for its registration side effects. The empty `__init__.py` exists precisely so that the walk has a package to inspect, while each rule module is a plain file with no manifest to maintain.

## Version Targets Are the Real Switchboard

Nothing in pyupgrade is unconditional. `Settings` is a four-field `NamedTuple`: `min_version`, `keep_percent_format`, `keep_mock` and `keep_runtime_typing`. The CLI exposes twelve `--pyXY-plus` switches, and the default is `(3,)`, meaning only rewrites that are safe for any Python 3 interpreter.

Individual rules interpret that target. PEP 585 rewrites are allowed at `(3, 9)` or later, or earlier when the file has `from __future__ import annotations`, is inside an annotation, and `keep_runtime_typing` is off. PEP 604 allows `X | None` at `(3, 10)`, under the same future-import escape hatch. The PEP 696 rule waits for `(3, 13)`. The `removeprefix`/`removesuffix` rule requires `(3, 9)` and then matches the full statement shape: an `if` with no `else`, a single assignment to the same name, and a slice whose bounds are literally `len(value)` or `-len(value)`. Only then does it replace the whole block with one assignment call.

Version-based dead code is handled by `_version_expr`. Its predicates recognize `six.PY2`, `six.PY3`, `sys.version_info` comparisons and `.major` or `[0]` subscripts, and `_compare_to_3` pads a zero so `(3,)` and `(3, 9)` can be compared uniformly. With `always_true` and `always_false`, the version-branch rule can keep the reachable half of an `if` block and dedent its body through `Block.dedent`.

## The Token Helpers That Splice Replacements

The helpers in `_token_helpers.py` are where the tool earns its safety. `parse_call_args` returns a list of `(start, end)` spans for top-level arguments, tracking bracket depth so commas inside nested calls do not split arguments. `replace_call` formats those argument strings into a template and replaces the whole call with a single `Token('CODE', src)`; it also removes a trailing comma and wraps a first argument containing newlines so the result cannot become a syntax error.

`replace_name` is small but representative: it records the new token with the old offset, walks forward to the matching name token, refuses to jump across a closing parenthesis, and then replaces the span in one slice assignment. `Block`, a five-field `NamedTuple` of start, colon, block, end and line, finds both single-line and indented bodies, computes the minimum indentation of the body for dedenting, and can replace a condition in place. `victims` collects bracket and comma positions for import and comprehension rewrites, including a trailing comma on a generator. `remove_brace` deletes a bracket and, when the bracket sits alone on its line, the surrounding whitespace with it.

The PEP 604 rule is the most elaborate consumer. `_fix_union` tracks parenthesis depth and comma depth, decides how many argument commas are real separators, deletes redundant parentheses, and replaces commas with ` | `. It has separate single-line and multi-line branches: on one line it deletes the closing bracket and the `Union[` prefix; across lines it turns the brackets into parentheses and deletes only the prefix, so formatting is preserved.

## From 54 Callbacks to 47 Rule Modules

The numbers behind the diagrams are worth stating plainly, because they explain why the plugin directory is the center of gravity. There are 47 rule modules plus an empty `__init__.py`, and they register 54 callbacks in total; a module can register more than one node type, as `six_simple` does with `ast.Attribute` and `ast.Name`, and as `constant_fold` does with `ast.Call` and `ast.Try`.

`imports.py` is the largest module at 625 lines and 24,424 bytes, with `visit_ImportFrom` at L473 and `visit_Import` at L597, plus helpers for removing a single name from a mixed import and for deleting whole import statements. `_token_helpers.py` is 533 lines, `_main.py` is 400, `_version_expr.py` is 196, and `typing_pep604.py` is 179. The whole repository is small: the tracked tree lists 129 files, with 62 files under `tests/` and a `testing/generate-imports` helper.

Packaging is equally minimal. `setup.cfg` declares version 3.22.0, `python_requires >=3.11`, `tokenize-rt>=6.1.0`, and one console script, `pyupgrade = pyupgrade._main:main`. There is no plugin entry-point system to learn. The package is a plain [setuptools](/setuptools/) project, so publishing is a wheel build and a [twine](/twine/) upload, and running the tool without polluting a project environment is a natural fit for [pipx](/pipx/).

## Honest Limits

The design has clear boundaries, and pretending otherwise would misrepresent it. First, the plugin pass only runs when the file parses. A module with a syntax error is returned byte-for-byte unchanged; the token pass may still fix escapes or parentheses, but every AST-dependent rewrite is skipped. Second, `_fix_plugins` catches `tokenize.TokenError` and returns the input, so pathological token streams are also left alone.

Third, pyupgrade does no cross-module analysis and no type inference. It knows about names imported in the same file, which is why `RECORD_FROM_IMPORTS` exists, but it cannot know that your `List` comes from somewhere else. Fourth, the target version is manual: the default `(3,)` is conservative, and a project on 3.12 only gets the newer rewrites if it passes `--py312-plus` or relies on future annotations. Fifth, annotations are evaluated at runtime by default in older code, so `keep_runtime_typing` exists for projects that must preserve `typing` names.

Finally, token surgery is conservative by construction. Rules bail out on multiline f-string conversions, on malformed format strings, and on encodings that would produce non-ASCII bytes. This is why the tool is safe to run in bulk and also why it will not modernize every construct you might want. It upgrades what it can prove, and leaves the rest for a human.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "pyupgrade Internals: Token-Based Rewrites for Newer Python Syntax",
  "description": "A source tour of pyupgrade: AST callbacks, token-level splicing, version gates and 47 rule modules that modernize Python syntax.",
  "datePublished": "2026-12-10",
  "author": {"@type": "Organization", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "mainEntityOfPage": "https://pyshine.com/pyupgrade/"
}
</script>
