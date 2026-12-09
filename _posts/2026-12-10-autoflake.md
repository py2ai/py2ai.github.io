---
layout: post
title: "autoflake Source Tour: How It Deletes Unused Imports and Variables Without Reprinting Your Code"
description: "Inside PyCQA's autoflake: how it asks pyflakes for messages, filters them by kind, edits the smallest source range, and writes files back in place."
date: 2026-12-10
header-img: "img/post-bg.jpg"
permalink: /autoflake/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/autoflake/pycqa-autoflake-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Linting]
keywords: autoflake source code, unused import removal, pyflakes fixer, Python linter, autoflake architecture, PyCQA, in-place rewriting
author: "PyShine"
---

Every large Python codebase accumulates the same sediment: an `import os` whose last use vanished, a `from typing import List` left behind by a refactor, a `pass` inside an `except` block that no longer does anything. Linters report these, but reporting is not fixing. autoflake has quietly deleted them for over a decade, and its source is a compact lesson in conservative program repair.

PyCQA/autoflake ships as version 2.4.0 in one 1,624-line module, `autoflake.py`, with a single runtime dependency, `pyflakes>=3.0.0`. pyflakes does all parsing and name resolution; autoflake never builds an AST. It reads the messages, decides which are safe to act on, and edits the smallest slice of text that makes each one go away.

The split explains the design. pyflakes is a checker: it knows what is unused. autoflake is a fixer: it knows what can be deleted without changing behavior. By default it removes only standard-library imports, since third-party imports may have side effects. Variable removal is opt-in. Useless `pass` removal is on, because a `pass` after real code is always dead weight.

In practice it runs before a formatter: `autoflake --in-place --remove-all-unused-imports` on a package, then the formatting pass, then the test suite. The ordering is not accidental. Formatting rewrites spacing around imports, so deleting names first means the formatter sees less to do, and a deleted import cannot be reflowed into a shape autoflake would refuse to edit.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/autoflake/pycqa-autoflake-overview-architecture.svg" alt="autoflake overview: console entry, pyflakes adapter, line-level filters, smallest-range rewrites and write-back" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>The overview: files in, pyflakes messages out, one-line rewrites, then a write-back or a printed diff.</em></p>

Reading the overview from left to right:

- [_main, L1358](https://github.com/PyCQA/autoflake/blob/main/autoflake.py#L1358) — twenty-two arguments, from `--in-place` to `--jobs`.
- [check, L236](https://github.com/PyCQA/autoflake/blob/main/autoflake.py#L236) — a single `pyflakes.api.check` call, with three exception types caught.
- [ListReporter, L253](https://github.com/PyCQA/autoflake/blob/main/autoflake.py#L253) — a Reporter subclass whose `flake()` only appends to a list.
- [SAFE_IMPORTS, L120](https://github.com/PyCQA/autoflake/blob/main/autoflake.py#L120) — stdlib names plus builtin modules, minus side-effect imports.
- [filter_code, L564](https://github.com/PyCQA/autoflake/blob/main/autoflake.py#L564) — maps messages to line-number sets and yields edited lines.
- [FilterMultilineImport, L373](https://github.com/PyCQA/autoflake/blob/main/autoflake.py#L373) — buffers a parenthesized import until it can be rebuilt.
- [filter_unused_import, L687](https://github.com/PyCQA/autoflake/blob/main/autoflake.py#L687) — picks between `pass`, comma splitting, and delegation.
- [fix_code, L916](https://github.com/PyCQA/autoflake/blob/main/autoflake.py#L916) — repeats the filter pass until the text stops changing.
- [_fix_file, L989](https://github.com/PyCQA/autoflake/blob/main/autoflake.py#L989) — the only function that writes, diffs, or checks a file.

The adapter is thin because the knowledge belongs to pyflakes. `check` builds a `ListReporter`, hands the source to `pyflakes.api.check`, and returns whatever accumulated. `ListReporter` passes two `StubFile` objects to the parent constructor, so pyflakes never writes to stderr; its `flake` method is one append. The `try` block swallows `AttributeError`, `RecursionError`, and `UnicodeDecodeError`, which correspond to pyflakes bugs and pathological files rather than anything autoflake can repair.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/autoflake/pycqa-autoflake-architecture.svg" alt="autoflake detail: CLI and config merge, message lookups, import and variable filters, pass cleanup, encoding and write-back" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>The detail view: argument merging, per-kind message lookups, one line-number set per filter, and the write-back paths.</em></p>

## Five message kinds, not a parser

`filter_code` turns the message taxonomy into action. It calls `check(source)` once and builds frozen sets: `unused_import_line_numbers` selects `UnusedImport`; `unused_variable_line_numbers` selects `UnusedVariable`; `duplicate_key_line_numbers` selects `MultiValueRepeatedKeyLiteral` and re-validates every hit against the source. Star imports use `ImportStarUsed` and `ImportStarUsage`.

Module names come from a regex, not a field: `unused_import_module_name` applies `\'(.+?)\'` to `str(message)` and trims the quotes. That is brittle in theory but stable in practice, because pyflakes quotes its arguments. `get_messages_by_line` keeps the last message per line for the key filter. The rest of the code works on line numbers alone. That is the architectural decision: nothing is mapped back to a syntax node, because there is none; autoflake needs only the physical line and the complaint.

Two flags reshape collection. `--ignore-init-module-imports` empties the import set for `__init__.py`, which `_fix_file` decides per file. `--remove-unused-variables` and `--remove-duplicate-keys` gate their sets. When a flag is absent its set is empty, so the `elif` chain falls through.

Only five `isinstance` checks exist in the whole module, one per message class. There is no visitor, no dispatch table, and no plugin hook. If pyflakes grows a new diagnostic, autoflake ignores it by default, which is the conservative behavior the tool wants: an unknown message must never trigger an edit nobody reviewed.

## From a message to the smallest edit

The loop at line 631 enumerates `_split_lines(source)`, which honors `\r\n`, `\r`, and `\n` the way the tokenizer does, so line numbers match pyflakes. `result` may be a string or a `PendingFix`; a pending fix consumes the next line and yields nothing yet. A line containing `#` passes through untouched; otherwise marked lines go to the import, variable, key, or star filters, and everything else is emitted verbatim.

`filter_unused_import` starts with guards. A stripped line beginning with `>` is a doctest and is left alone. A multi-line statement goes to `FilterMultilineImport`, unless the `import` keyword sits on a continuation line. Comma-separated plain imports are broken into one per line by `break_up_import`; comma-separated `from` imports go to `filter_from_import`, which drops unused names and returns `pass` when nothing survives.

The single-name case is the most revealing: the line becomes indentation plus `pass` plus the original line ending, not nothing. An import can be the only statement in a block, as in `if True:\n    import os`, and deletion would leave the block hanging. Replacing it with `pass` keeps the file parseable, and pass cleanup decides later whether it can go.

`FilterMultilineImport` is the only stateful piece. It stores the text after `import`, returns itself until `is_over` sees `)` or no continuation backslash, and gives up on `;`, `:`, `#`, or a preceding backslash. When it rewrites, `fix` reuses the existing layout: it splits with a segment regex, keeps surviving templates, and always keeps the last segment because that may carry the closing parenthesis. That is why the author's wrapping survives.

Matching is by full module name, not leaf name. `_filter_imports` prefixes every candidate with the `from` base module, so `a.module` is removed only when pyflakes reported exactly `a.module`; a same-named leaf under another base stays. The separator logic even handles a base that already ends in a dot. Depth is preserved for the same reason: `from ..pkg import x` is compared as `..pkg.x`, and the relative top-level maps to the sentinel described below.

## Safety rails around dangerous deletions

`SAFE_IMPORTS` gates removal. `standard_package_names` lists the `sysconfig` stdlib and platstdlib directories, skipping names starting with `_` or containing `-`, and reduces dotted filenames to their first component. `BINARY_IMPORTS` adds compiled-in modules plus `sys.builtin_module_names`, and `IMPORTS_WITH_SIDE_EFFECTS` removes `antigravity`, `rlcompleter`, and `this`.

The check is top-level. `_modules_to_remove` keeps a module only when `_top_module` is in the allowlist, and `_top_module` maps relative imports to `%LOCAL_MODULE%`, which no allowlist can contain. So `from .endpoints import user` is never removed by default. `--remove-all-unused-imports` overrides this and accepts the side effects; `--imports django,requests` widens the allowlist by a comma-separated list instead. The set is computed once at import time, so it reflects the interpreter running autoflake, not the interpreter that will run the edited code.

Star expansion has three guards. It runs only with `--expand-star-imports`, only when the source has neither `__all__` nor `del`, and only with exactly one star import. `filter_star_import` then replaces `*` with the sorted undefined names attributed to that import. `test_filter_code_expand_star_imports` at line 503 proves the `__all__` guard.

Duplicate keys are conservative. Messages are grouped by key, and a key is marked only if every occurrence line is a simple `key: value,` whose key survives `ast.literal_eval`, has no comment, and has no multi-line value. `filter_duplicate_key` removes only the first occurrence, so the last assignment still wins. The text re-check matters because pyflakes reports the repeated literal at more than one position, and only the line the tool can parse as a plain entry is safe to delete.

Unused variables are the most restricted. `filter_unused_variable` rewrites `except Error as exc:` to `except Error:` instead of deleting the header. Assignments need exactly one `=`, refuse comma targets and multi-line statements, and lose the left-hand side only for a literal, a bare name, or `dict()`, `list()`, `set()`. Literal values become `pass`; `--remove-rhs-for-unused-variables` emits nothing.

## From a diff to a fixed file

`fix_code` wraps both filters in `while True` and stops when the result equals the input. Removing an import can expose a `pass` the pass filter has not seen, so one extra iteration settles it. Empty input returns immediately, `# autoflake: skip_file` returns the file unchanged, and any `nonlocal` disables variable removal because pyflakes models that keyword poorly.

`_fix_file` owns every output mode. It reads the file, calls `fix_code`, and returns 0 when nothing changed. Otherwise the order is fixed: `--check` prints a notice and returns 1; `--check-diff` prints a diff and returns 1; `--stdout` prints the new text; `--in-place` opens the same path for writing and truncates it; the default prints a diff. `get_diff_text` labels the sides `original/<path>` and `fixed/<path>` and appends a `\ No newline at end of file` marker, working around a difflib quirk. In-place is a direct write with the same encoding and `newline=""`, preserving existing line endings. There is no temporary file and no backup flag in 2.4.0; a crash mid-write leaves a partial file.

`fix_file` adds encoding detection through `tokenize` from [CPython](/cpython/)'s standard library, falling back to `latin-1`, and always opens with `newline=""`. `_main` handles discovery and parallelism: `find_files` expands directories and applies `--exclude`, and more than one file with `--jobs` greater than one dispatches to `multiprocessing.Pool`. Windows caps workers at 60 to avoid exhausting handles. Each worker returns 0 or 1, and `_main` combines statuses with bitwise OR, so one dirty file makes the whole run exit nonzero. An `OSError` is logged and sets the same bit. `main` adds the process-level details: it restores the default SIGPIPE action so a closed pipe exits quietly, and a `KeyboardInterrupt` returns 2 instead of a traceback.

## Honest Limits

The comment guard is the biggest limit. Any line containing `#` is skipped, so an unused import with a trailing explanation stays forever. That rule is also why `# noqa` works without special code, but autoflake cannot fix commented imports even when a human would. Multi-line imports with inline comments are abandoned too.

The tool is line-oriented, not syntax-aware. It cannot remove an import with an unusual layout, reorder imports, or touch a variable whose assignment it cannot prove literal or name-like. `--remove-rhs-for-unused-variables` is marked unsafe because dropping a call drops its side effects.

Configuration adds another edge. `merge_configuration_file` reads `pyproject.toml` via `tomli` below Python 3.11 or `setup.cfg`, then overlays values onto argparse. Precedence is discoverable only by reading the merge, and invalid config exits with status 1 before any file is touched. The package is installed with [pip](/pip/), built through hatchling with the [build](/build/) frontend, and tested by 178 methods in a 3,724-line file plus a fuzz harness comparing pyflakes output before and after. The fuzz test is a useful safety net, not a proof: it catches regressions on existing files but cannot enumerate every construct a real project contains.

None of this makes autoflake less useful; it makes it predictable. Take pyflakes' opinion, apply the narrowest edit, and repeat until the file stops changing.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "autoflake Source Tour: How It Deletes Unused Imports and Variables Without Reprinting Your Code",
  "description": "Inside PyCQA's autoflake: how it asks pyflakes for messages, filters them by kind, edits the smallest source range, and writes files back in place.",
  "datePublished": "2026-12-10",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "url": "https://pyshine.com"},
  "mainEntityOfPage": "https://pyshine.com/autoflake/"
}
</script>
