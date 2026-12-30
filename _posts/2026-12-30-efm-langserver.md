---
layout: post
title: "efm-langserver Explained: How YAML Rules Turn CLI Linters Into LSP Diagnostics"
description: "A source-level tour of efm-langserver: an 18-method dispatch switch, 30-field YAML rules, vim errorformat parsing, debounced lint runs and Myers text edits."
date: 2026-12-30
header-img: "img/post-bg.jpg"
permalink: /efm-langserver/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/efm-langserver/mattn-efm-langserver-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Programming]
keywords: efm-langserver, language server, LSP, errorformat, linting, formatting, yaml config, mattn, editor tooling, diagnostics
author: "PyShine"
---

Your editor warns you about a shell script bug the moment you save, underlines the right line, and offers to reindent a block. The tool that found the bug is probably shellcheck, which knows nothing about LSP: it prints text to stdout and exits non-zero. Something between them has to invent the editor's half of the conversation.

That something is efm-langserver, a language server with no language of its own. No parser, no grammar, no compiler front end: it owns a mapping from filetype to command, plus a format string that turns stdout into diagnostics, formatting edits, completion items or hovers. What efm adds around that mapping is buffering, debouncing, cancellation, working directory resolution, and a parser for Vim's thirty-year-old quickfix format.

This tour reads the tree, not the README. `langserver/` holds 32 Go files and 4,649 lines: 3,201 production lines and 1,448 test lines across 8 files. If you drive it from [Neovim's built-in client](/neovim/), the process on the other end is this one, and it is written in [Go](/go/), so the concurrency is goroutines and channels.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/efm-langserver/mattn-efm-langserver-overview-architecture.svg" alt="efm-langserver overview: editor client, method dispatch, open document map, YAML configuration, lint debounce, lint worker, root directory walk, external CLI tool, errorformat parser, diagnostics publish, range formatter and line diff" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>Two paths share one shell: the lint path runs a command and parses its lines into diagnostics; the format path runs a command and diffs its output into edits.</em></p>

Reading the overview from left to right:

- [langHandler.handle, L731](https://github.com/mattn/efm-langserver/blob/master/langserver/handler.go#L731) is the public surface: one switch with 18 method names.
- [Config, L40](https://github.com/mattn/efm-langserver/blob/master/langserver/handler.go#L40) is what a `config.yaml` becomes: commands, languages and two debounce durations.
- [Language, L67](https://github.com/mattn/efm-langserver/blob/master/langserver/handler.go#L67) carries 30 fields, because one rule describes five families of command.
- [langHandler.lintRequest, L237](https://github.com/mattn/efm-langserver/blob/master/langserver/handler.go#L237) coalesces keystrokes into one pending event per URI.
- [langHandler.linter, L274](https://github.com/mattn/efm-langserver/blob/master/langserver/handler.go#L274) keeps a cancel function per file, so a newer edit kills a running linter.
- [langHandler.lint, L389](https://github.com/mattn/efm-langserver/blob/master/langserver/handler.go#L389) is the 264-line core: pick rules, build the command, parse stdout, map severities.
- [matchRootPath, L324](https://github.com/mattn/efm-langserver/blob/master/langserver/handler.go#L324) walks parent directories for markers, deciding where the command runs.
- [rangeFormatting, L64](https://github.com/mattn/efm-langserver/blob/master/langserver/handle_text_document_formatting.go#L64) applies formatters in sequence and rewrites editor options into flags.
- [ComputeEdits, L33](https://github.com/mattn/efm-langserver/blob/master/langserver/diff.go#L33) turns formatted text into minimal LSP edits with a Myers diff.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/efm-langserver/mattn-efm-langserver-architecture.svg" alt="efm-langserver detailed architecture: JSON-RPC connection, dispatch switch, document state, configuration model with duration wrapper and live reconfiguration, lint execution with debounce, cancel map, root path walk, placeholder expansion and process group kill, diagnostics parsing, and the feature handlers for symbols, hover, completion, code actions, tags definition and formatting" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>Every handler reads the same in-memory file map and reaches the outside world the same way: build a string, run it through the shell, parse what comes back.</em></p>

## From 30 YAML keys to 3,201 lines of Go

There is little to compile. `go.mod` pins Go 1.23 and four dependencies: `sourcegraph/jsonrpc2` for the protocol, `gopkg.in/yaml.v3` for configuration, `mattn/go-unicodeclass` for identifier boundaries, and `reviewdog/errorformat` for the format strings. No tree-sitter, no parser generator. `main.go` declares `version = "0.0.58"`, parses six flags, resolves the config path, loads it, and blocks on `DisconnectNotify`.

The code is concentrated: `handler.go` is 808 lines, `lsp.go` 455, `diff.go` 245, and each feature gets a file of 117 to 200 lines. `handler_test.go` is 982 lines over 22 test functions whose names read like a bug list, from `TestLintRequestDebounceKeepsAllURIs` to `TestShutdownWithPendingLintDoesNotPanic`.

Two numbers explain the design. Thirteen places build an `exec.Cmd` and only two call `errorformat.NewErrorformat`; the rest exist to decide what to pass those two. A compiler such as [TypeScript's](/typescript-source/) answers a hover from its type graph; efm can only run a program and read what it prints. Unknown requests get `CodeMethodNotFound`, while unknown notifications are swallowed, per the comment that "LSP requires servers to ignore notifications they do not handle".

## The rule model: one struct, thirty knobs, two schemas

A rule is the `Language` struct, and its size is honest. Ten fields are about linting (`lint-command`, `lint-formats`, `lint-stdin`, `lint-offset`, `lint-offset-columns`, `lint-ignore-exit-code`, `lint-category-map`, `lint-source`, `lint-severity`, `lint-workspace`), plus `lint-after-open` and `lint-on-save` deciding *when* it fires. Four are formatting, then symbols (3), completion (2), hover (4), `env`, `root-markers`, `require-marker`, `prefix` and a `commands` list for code actions.

Two loaders exist because the file format changed. `LoadConfig` decodes into `Config1`, the old shape where `languages` mapped a name to one `Language`; if that fails, or the version says 2, it reopens the file and decodes into `Config`, where each name maps to a slice of rules. The adapter wraps the single value in a one-element slice.

Durations get the same treatment. `LintDebounce` and `FormatDebounce` are `Duration`, a named `time.Duration` whose YAML unmarshaller parses `1s` with `time.ParseDuration` and whose JSON unmarshaller also accepts a bare number. That matters because the struct is the payload of `workspace/didChangeConfiguration`: a client can send `{"lintDebounce": "500ms"}` at runtime. The update is partial by design, since `didChangeConfiguration` checks each pointer field for nil, so sending only `languages` does not erase `root-markers`.

The wildcard language is the string `=`. `lsp.go` declares `const wildcard = "="` on its third line, and every feature loop appends `h.configs[wildcard]` after the language-specific rules, so one rule can format every filetype you open.

## Debounce, cancel, publish

A linter that runs on every keystroke is worse than no linter. efm's answer is a two-stage queue built from one map, one timer and one goroutine.

Stage one is `lintRequest`. Under a mutex it records `pendingLints[uri] = event`, so a change followed by a save leaves one entry and the last event type wins. If a timer is armed it resets it to `lintDebounce`; otherwise it starts a single `time.AfterFunc`. When that fires it takes the same mutex, drains the map into the `request` channel and re-arms nothing. The mutex-while-sending is deliberate: it serialises the callback with `shutdown()`, which closes `request` under the same lock.

Stage two is the `linter` goroutine. It keeps `map[DocumentURI]context.CancelFunc` and calls the previous cancel before starting a run for a URI. A linter still chewing on a 40,000-line file is killed, process group included, the moment you type. On unix builds `killableCommand` sets `Setpgid` and overrides `cmd.Cancel` to send `SIGKILL` to `-pgid`, because `exec.CommandContext` alone kills only `sh` and orphans the real tool. The non-unix build is a stub that panics; Windows uses plain `cmd /c`.

`lint` itself holds the subtlety. It snapshots the file and both rule lists under the lock, then releases it because it runs in its own goroutine. Filtering is by event type: a rule with `lint-after-open` off is skipped on open, one with `lint-on-save` on is skipped on change, and one with `require-marker` set is dropped unless `matchRootPath` finds its markers. No surviving rule means an empty diagnostic map, not an error.

Then the exit-code heuristic. Linters signal findings with a non-zero exit, so a command exiting zero is suspicious: without `lint-ignore-exit-code`, efm logs "command ... exit with zero. probably you forgot to specify `lint-ignore-exit-code: true`" and skips the output. With `formats` defaulting to `%f:%l:%c:%m` then `%f:%l:%m`, the rest is translation: `E` to severity 1, `W` to 2, `I` to 3, `N` to 4, optional remapping through `lint-category-map`, and a range whose width comes from `File.WordAt`, a UTF-16 walk over unicode class changes. Explicit end fields override that guess.

A workspace linter reports files you never opened, so the server remembers which URIs it published per language in `lastPublishedURIs` and re-publishes an empty list for any this run did not mention.

## Where the command runs

Two questions decide whether a rule works on a real project: what directory the command starts in, and what the path in it means.

`findRootPath` answers in four steps: the rule's own `root-markers`, the global `root-markers`, an LSP workspace folder whose path prefixes the file (compared with `strings.EqualFold`), then the `rootUri` from `initialize`. `matchRootPath` reads each directory upwards, matches entries against markers with `filepath.Match`, and treats a marker ending in a slash as directory-only, so `.git/` matches a directory while `go.mod` matches a file. It stops when `filepath.Dir` returns the same path.

The command is expanded by `replaceCommandInputFilename`, which substitutes `${INPUT}`, `${FILENAME}`, `${FILEEXT}` and `${ROOT}`. `${FILENAME}` goes through `escapeBrackets`, which escapes parentheses, because the string is handed to `sh -c` and a bare `(` would start a subshell. For stdin rules the text is piped in, and then the filename filter matters: `isFilename` treats `stdin`, `-`, `&lt;text&gt;` and `&lt;stdin&gt;` as placeholders, and entries naming another file are discarded, so a summary line for a header cannot land in your buffer.

`${POSITION}` exists for completion, expanding to `line:character`. Hover is different: the token under the cursor is extracted with the same unicode-class walk, spliced into the command or piped as stdin, and the reply is trimmed and marked up according to `hover-type`.

## Formatting: options, offsets and a diff

Formatting looks simpler than linting and is not. `rangeFormatting` keeps a single `formatTimer`; if it is still armed, the request returns an empty edit list, which is how efm avoids running two formatters over one buffer.

Options such as `tabWidth` and `insertSpaces` are compiled into four regular expressions and substituted in two spellings: `${--tab-width:tabWidth}` becomes `--tab-width 4`, `${--flag=tabWidth}` becomes `--flag=4`, and the `!` variants emit a flag only when the boolean is false. Range placeholders `charStart` and friends are filled from the selection, with offsets from `convertRowColToIndex`, which counts UTF-16 code units. Unfilled placeholders are deleted by a final regex, so a formatter never sees an option it does not understand.

Formatters stack: each successful command's stdout becomes the next one's input. Two details matter. Carriage returns are stripped from tool output and re-added only if the original used CRLF, and identical text returns `nil`, meaning "nothing to change" rather than "replace everything with itself".

The diff is borrowed, not invented: `diff.go` is a port of the Myers implementation from `golang.org/x/tools`. `shortestEditSequence` builds the trace, `backtrack` recovers the snakes, and `ComputeEdits` emits one edit per contiguous delete or insert. When the document has no trailing newline, line-based operations can point one line past the end, so edits are clamped to the last line's final character.

The remaining handlers follow that shape. Completion turns each stdout line into an item with identical label and insert text, no ranking. Symbols parse a command with errorformat and map a kind letter through a 26-entry table, falling back to `ctags -x --_xformat=%{input}:%n:1:%K!%N`. Definition does not spawn ctags: it walks up to the nearest `tags` file and matches the search pattern itself. Code actions encode the command and URI into a tab-separated string; a name starting with a colon runs in process, which is how `:reload-config` re-reads the YAML.

## Honest Limits

A format string is a lossy interface. If a tool prints JSON you get no help; the schema documentation says so and suggests editing the command with `sed` or `jq` first. Anything richer than line, column, message and severity has to be smuggled through the message text, and the end position is a guess based on the word under the cursor.

The debounce is time-based, not load-based. A linter slower than your typing cadence is cancelled repeatedly, and you see nothing until you pause, which is by design but feels like a broken squiggle.

Configuration is untyped at the edges. A missing quote in `lint-command` produces a shell error instead of a config error, and the exit-code heuristic silently skips a linter that exits zero, the most common reason a rule "does nothing" on first setup. Two schemas can load and behave differently, and live reconfiguration can leave the server matching neither the file on disk nor the editor's settings.

Nothing here is a general-purpose language server. There is no syntax tree, no symbol index, no incremental parsing, no cross-file knowledge beyond a tags file. That is the point: for the long tail of filetypes that will never get a real server, a YAML rule and a shell command are the honest option, and 3,201 lines is what it costs to make that option feel like a language feature.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "efm-langserver Explained: How YAML Rules Turn CLI Linters Into LSP Diagnostics",
  "description": "A source-level tour of efm-langserver: an 18-method dispatch switch, 30-field YAML rules, vim errorformat parsing, debounced lint runs and Myers text edits.",
  "datePublished": "2026-12-30",
  "dateModified": "2026-12-30",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "mainEntityOfPage": "https://pyshine.com/efm-langserver/"
}
</script>
