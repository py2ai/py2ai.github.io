---
layout: post
title: "python-lsp-server Internals: How pylsp Turns pluggy Plugins Into LSP Features"
description: "A source tour of python-lsp-server: how 21 pluggy entry points, a 27-hook contract and jedi turn Python buffers into completions, lint diagnostics and edits."
date: 2026-12-30
header-img: "img/post-bg.jpg"
permalink: /python-lsp-server/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/python-lsp-server/python-lsp-python-lsp-server-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Programming]
keywords: pylsp, python-lsp-server, language server protocol, jedi, pluggy, python completion, python linting, editor tooling
author: "PyShine"
---

Every Python developer has met the same disappointment: the editor you like does not really know your project. Completion offers names from a virtualenv you abandoned two directories ago, go-to-definition lands on a stub inside site-packages, and rename rewrites one file while twelve callers keep the old spelling. Every editor, linter and formatter settled on a private convention, and none of them picked the same one.

The Language Server Protocol fixed that with a shared vocabulary of JSON messages. An editor sends textDocument/didOpen with a URI and a buffer, textDocument/didChange with a range and replacement text, then asks textDocument/completion for items at a line and character. python-lsp-server, installed as pylsp, implements that vocabulary completely, and is small enough to read in an afternoon.

What makes pylsp worth reading is not the plumbing. The server has almost no hard-coded feature list. Completion is not a method buried in the server class; it is a function carrying a marker, discovered through a packaging entry point, looked up at request time inside a pluggy registry. That one decision explains why a third-party wheel can add a formatter with a few lines of metadata, and why the core stays at roughly 6,500 lines of Python under `pylsp/`.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/python-lsp-server/python-lsp-python-lsp-server-overview-architecture.svg" alt="python-lsp-server overview: CLI and transports feed PythonLSPServer, which reaches documents through Workspace and capabilities through Config and hookspecs" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>Three transports converge on one PythonLSPServer, which never calls a feature directly: it asks Config for the hook caller.</em></p>

Reading the overview from left to right:

- [hookspec, L30](https://github.com/python-lsp/python-lsp-server/blob/develop/pylsp/__init__.py#L30) — the pluggy spec and impl markers for the `pylsp` project, which doubles as the entry-point group name.
- [PythonLSPServer, L174](https://github.com/python-lsp/python-lsp-server/blob/develop/pylsp/python_lsp.py#L174) — the dispatcher class; `m_text_document__hover` names map straight onto LSP methods.
- [_hook, L267](https://github.com/python-lsp/python-lsp-server/blob/develop/pylsp/python_lsp.py#L267) — one choke point resolving the workspace for a URI, then running every enabled plugin for a hook.
- [capabilities, L278](https://github.com/python-lsp/python-lsp-server/blob/develop/pylsp/python_lsp.py#L278) — the table negotiated at startup: incremental sync, dot-triggered completion, signature triggers.
- [Config, L79](https://github.com/python-lsp/python-lsp-server/blob/develop/pylsp/config/config.py#L79) — construction walks `entry_points(group="pylsp")`, pre-imports each and blocks ones with missing dependencies.
- [settings, L131](https://github.com/python-lsp/python-lsp-server/blob/develop/pylsp/config/config.py#L131) — a 32-entry `lru_cache` merging plugin defaults, client settings, user config and project config.
- [Workspace, L39](https://github.com/python-lsp/python-lsp-server/blob/develop/pylsp/workspace.py#L39) — one per `rootUri`, plus one per folder in `workspaceFolders`.
- [apply_change, L448](https://github.com/python-lsp/python-lsp-server/blob/develop/pylsp/workspace.py#L448) — the incremental-sync workhorse, splicing lines instead of replacing the buffer.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/python-lsp-server/python-lsp-python-lsp-server-architecture.svg" alt="python-lsp-server detail: entry points, server core, config sources, document model, jedi intelligence plugins, linters and formatters" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>Seven clusters, thirty-one files. Linters and formatters only see a document and a config.</em></p>

## Why a Python editor needs a protocol translator

Before LSP, every editor shipped its own Python integration: a Jedi binding here, a flake8 wrapper there, a bespoke rename that broke on the next refactor. A language server inverts ownership: one process owns the Python knowledge, and editors become thin renderers. That is why one pylsp binary serves a terminal editor such as [Neovim](/neovim/), an Emacs buffer, or a browser IDE without a line of Python in the client. The trade-off is conservatism: the server cannot assume the client understands snippets or markdown, so every optional behaviour is negotiated during initialize, and plugins read the client's answer from `config.capabilities` before deciding how much detail to send.

## From argparse flags to a live JSON-RPC session

The process starts in a file of 130 lines. `add_arguments` in `pylsp/__main__.py` defines `--tcp`, `--ws`, `--host` (default `127.0.0.1`), `--port` (default `2087`), `--check-parent-process`, a mutually exclusive `--log-config` / `--log-file` pair and a countable `-v`. `main()` then picks one of three bootstraps. The default calls `_binary_stdio()`, which returns `sys.stdin.buffer` and `sys.stdout.buffer` rather than text streams, because JSON-RPC framing counts bytes and must not hit newline translation on Windows.

Each transport is worth reading. `start_tcp_lang_server` builds a handler class at runtime with `type(name, (_StreamHandlerWrapper,), {...})`, stuffing a `functools.partial` into the class dictionary and wrapping it in `staticmethod` on Python 3.14 and later, where partials stopped being descriptors. Its shutdown callback runs on a separate thread, because calling `server.shutdown()` inline deadlocks. `start_ws_lang_server` goes the other way: a `ThreadPoolExecutor(max_workers=10)` hands each decoded request to `pylsp_handler.consume`, and responses travel back through an `asyncio.Queue` via `call_soon_threadsafe`.

Underneath all three sits one `Endpoint` built with `max_workers=64` — `MAX_WORKERS` on line 32 of `python_lsp.py`, the concurrency ceiling for the whole server. Two more constants govern feel: `LINT_DEBOUNCE_S = 0.5` on line 30 delays linting half a second after the last keystroke, and `PARENT_PROCESS_WATCH_INTERVAL = 10` on line 31 arms a self-rescheduling `threading.Timer` calling `is_process_alive` every ten seconds so an orphaned server exits. On POSIX that is `os.kill(pid, 0)`; on Windows it opens the process via `ctypes.windll.kernel32`.

Shutdown has a small trick: once `m_shutdown` has run, `__getitem__` rewrites every method except `exit` into `invalid_request_after_shutdown`, so a late poll gets a protocol error, not an exception.

## The plugin registry replaces dispatcher code

`pylsp/hookspecs.py` declares 27 hook specifications, 8 of them `firstresult=True`. Linting collects, because pycodestyle, flake8, pylint and mccabe all have something to say; formatting takes the first result, because two competing rewrites of one buffer are nonsense.

`pyproject.toml` maps 21 entry points in the `pylsp` group onto plugin modules. At runtime `Config.__init__` creates a `PluginManager`, enables tracing, calls `add_hookspecs(hookspecs)`, then imports every entry point before handing it to `load_setuptools_entrypoints`. A failed import is not fatal: the name goes to `set_blocked` and the plugin is skipped with a log line. `PluginManager._hookexec` extends that courtesy to runtime errors — an exception inside any plugin is logged and becomes an empty list.

The payoff is in lookup. `_hook` calls `self.config.plugin_manager.subset_hook_caller(hook_name, self.config.disabled_plugins)`, building a caller that sees every implementation except the ones the user turned off. Disabled plugins are recomputed on each settings update by reading `plugins.<name>.enabled`, defaulting to `True`. Silencing pylint is one JSON key.

Settings are layered: plugin defaults from each `pylsp_settings` hook, then the payload from `didChangeConfiguration`, then user files such as `~/.config/flake8`, then project files found by walking up from the document. Because the result is cached at 32 entries, every mutation path calls `cache_clear()` — on `didChangeConfiguration`, on `update()`, and when a watched config file changes. This is the seam where other projects slot in: a checker such as [mypy](/mypy/) can answer lint and hover through a plugin, and a formatter such as [ruff](/ruff/) is reachable through the `formatter` setting.

## Documents, notebooks, and incremental edits

`Workspace` is the per-root container: it stores documents in a dict, caches rope projects, keeps jedi environments and exposes the notification methods the protocol defines. Picking a workspace for a URI is not a dict lookup, because a client may open several folders. `_utils.match_uri_to_workspace` compares path components and adds 1000 to any match that is a true parent of the URI, so a nested folder beats a longer but unrelated prefix.

Inside a document, `apply_change` decides whether typing feels instant. A change with no range replaces the whole source. A ranged change walks the lines with an `io.StringIO`: copy everything before the start line, write the start line's prefix, insert the new text, append the end line's tail. An edit at the very end of the file, where `start_line` equals `len(lines)`, gets its own branch because there is no line to splice. Every mutator is wrapped in a `lock` decorator over an `RLock`, which matters when linting runs on a worker thread while the read loop delivers changes.

Small helpers keep the rest honest. `word_at_position` splits the cursor line and applies two anchored regexes, `[A-Za-z_0-9]*$` and `^[A-Za-z_0-9]*`, so a symbol is extracted even mid-character. `source_roots` walks upward for `setup.py` or `pyproject.toml` and feeds those roots into jedi's `sys_path`, so imports resolve the way the project intends rather than the way the current directory suggests.

Notebooks get a pragmatic treatment. Jedi has no notion of cells, so `Notebook.cell_data()` computes a running line offset per cell and the server concatenates every source into one temporary document with a random UUID URI before calling the same hooks. Diagnostics are then mapped back, and the comment in `_lint_notebook_document` is blunt: the mapping is O(n*m) in cells and diagnostics.

## What the plugins actually compute

Jedi does the thinking. `Document.jedi_script` assembles a `jedi.Script` from the source, the path, a `jedi.Project` rooted at the workspace, and a `sys_path` built from the environment plus configured extra paths, and strips `PYTHONPATH` from the environment copy first, because a stale value shadows the modules the user wants to complete.

`jedi_completion.py` is the clearest example of protocol shaping. It calls `complete()` with a converted position, maps jedi's type strings onto `CompletionItemKind` through a ten-entry table, and assigns `sortText` by prefixing `a` to normal names and `z` to underscore-private ones — two characters that reorder the whole list. Resolution is deferred: only the first 25 items, set by `resolve_at_most`, get labels and snippets precomputed. Those lookups pass through `LABEL_RESOLVER` and `SNIPPET_RESOLVER`, two instances of a small `Resolver` class holding a 30-minute TTL cache keyed on full name, module path, line and column, for a hard-coded set of heavy modules: pandas, numpy, tensorflow and matplotlib.

Definitions, references, hover and signature help are a dozen to eighty lines each: convert the position, call jedi, convert the answer. Signatures are the exception, since `_utils.format_signature` shells out to `python -m black` or `python -m ruff format` with `--line-length`, feeds the signature on stdin and strips the `def` prefix and trailing `pass`.

Linters are independent by construction. `pycodestyle_lint.py` does not shell out; it subclasses `pycodestyle.BaseReport`, overrides `error()` and collects diagnostics directly, which makes it the fastest of the group. It also undoes autopep8's monkey-patch of pycodestyle's `continued_indentation` check in the private `_checks` registry at import time. `flake8_lint.py` and `pylint_lint.py` take the subprocess route. Pylint ships disabled because it needs a config file, and for an unsaved buffer it returns `last_diags` rather than nothing, keeping stale squiggles instead of blinking them off on every keystroke. Its JSON output maps six severity types, and the five-entry `DEPRECATION_CODES` and `UNNECESSITY_CODES` sets tag dead imports for dimming. `mccabe_lint.py` compiles the buffer with `ast.PyCF_ONLY_AST`, feeds it to a `PathGraphingAstVisitor` and reports functions whose complexity reaches the threshold of 15.

Formatting converges on `text_edit.py`. Yapf is asked for a diff, `whatthepatch` parses it, and each hunk becomes an inserted or deleted line range. Autopep8 skips diffs entirely and returns one edit spanning the file. Before any edit is applied, `merge_sort_text_edits` runs a hand-written merge sort and the applier raises `OverLappingTextEditException` when two edits claim the same offset.

## Honest Limits

The first limit is inference depth. Everything semantic comes from jedi, which is excellent at resolving names and mediocre at types. For real type checking, pylsp is not a substitute for a dedicated checker; it is a place to surface one.

The second is cost. Every lint pass through flake8 or pylint starts a Python interpreter, imports the linter, parses its output and throws the interpreter away. The 0.5-second debounce and 64-worker ceiling hide this on small files and stop hiding it on large ones, which is why pylint ships disabled and the in-process linters matter most.

The third is state. Settings are memoised, environments cached, and diagnostics for unsaved files may be one save out of date. Behaviour after a config edit depends on `cache_clear()` firing on the right path; a third-party plugin that mutates settings outside `Config.update` leaves the cache stale.

The fourth is notebook support. Concatenating cells into one buffer fails exactly where notebooks are interesting: cell-local scoping, magics and out-of-order execution. Diagnostics come back by line arithmetic, so a linter reporting on a synthetic line shifts every squiggle below it.

Finally, the protocol surface is only as wide as the capability table. There are no semantic tokens, no inlay hints and no call hierarchy, so an editor wanting those must stack another server on top. What pylsp offers is a genuinely extensible contract — 27 hooks, 21 built-in plugins and 189 test functions pinning behaviour — which is why it stays the readable reference for editor tooling in Python.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "python-lsp-server Internals: How pylsp Turns pluggy Plugins Into LSP Features",
  "description": "A source tour of python-lsp-server: how 21 pluggy entry points, a 27-hook contract and jedi turn Python buffers into completions, lint diagnostics and edits.",
  "datePublished": "2026-12-30",
  "dateModified": "2026-12-30",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/python-lsp-server/"},
  "image": "https://pyshine.com/assets/img/diagrams/python-lsp-server/python-lsp-python-lsp-server-overview-architecture.svg",
  "articleSection": "Programming",
  "keywords": "pylsp, python-lsp-server, language server protocol, jedi, pluggy"
}
</script>
