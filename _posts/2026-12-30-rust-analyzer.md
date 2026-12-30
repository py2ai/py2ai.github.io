---
layout: post
title: "Inside rust-analyzer: Salsa Queries, Rowan Syntax Trees, and the LSP Event Loop"
description: "A source-level tour of rust-lang/rust-analyzer: salsa inputs, a handwritten parser over rowan trees, HIR lowering, the shared trait solver, and the LSP loop."
date: 2026-12-30
header-img: "img/post-bg.jpg"
permalink: /rust-analyzer/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/rust-analyzer/rust-lang-rust-analyzer-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Programming]
keywords: rust-analyzer, rust language server, lsp internals, salsa incremental, rowan syntax tree, hir-ty, trait solver
author: "PyShine"
---

Open a large [Rust](/rust/) workspace and start typing. Within a few dozen milliseconds the editor offers method names that exist, marks imports that are unused, and greys out dead code, all for a codebase it has never fully compiled. rust-analyzer is the program behind that experience, and its source is unusually readable: crates are named after the ideas they contain, and the arrows mostly point one way.

The pain it removes is concrete. Language tooling for compiled languages usually begins by asking a compiler for facts, but compilers finish batch jobs; they are not built to answer a question about the identifier under your cursor. At the other extreme, plugins that rescan everything per keystroke collapse past a few hundred thousand lines. rust-analyzer takes a third route: every fact derived from your files is a memoized query in an incremental database, so an edit invalidates only the answers whose inputs actually changed.

The third problem is latency and cancellation. A completion request must not queue behind a ten second workspace load, and a stale request must never overwrite a fresh result. The answer: one event loop, typed tasks, worker pools, explicit cancellation points. This tour walks the tree of `rust-lang/rust-analyzer` on branch `master`, with two diagrams built from the same file list the links below point into.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/rust-analyzer/rust-lang-rust-analyzer-overview-architecture.svg" alt="rust-analyzer overview architecture: vfs and vfs-notify feed base-db inputs, the parser feeds syntax trees, hir-def and hir-ty add semantics, ide exposes features and rust-analyzer speaks LSP" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Overview: file watching feeds the virtual file system, the database stores text and the crate graph, the parser turns tokens into rowan trees, and every semantic layer above is a query over those inputs.</em></p>

Reading the overview from left to right:

- [`Vfs`, L93](https://github.com/rust-lang/rust-analyzer/blob/master/crates/vfs/src/lib.rs#L93) is a change log, not a file tree: its docs state that it "only ever stores changes, not the actual content of a file at any given moment."
- [`NotifyHandle`, L25](https://github.com/rust-lang/rust-analyzer/blob/master/crates/vfs-notify/src/lib.rs#L25) implements the loader handle with the `notify` crate and a `crossbeam_channel` select loop, turning OS events into one message stream.
- [`SourceDatabase`, L237](https://github.com/rust-lang/rust-analyzer/blob/master/crates/base-db/src/lib.rs#L237) is the root salsa trait: file text, source roots and the crate graph are inputs every later query reads.
- [`Parser`, L32](https://github.com/rust-lang/rust-analyzer/blob/master/crates/parser/src/parser.rs#L32) is a cursor over tokens that emits a flat vector of start, token and finish events; the docs stress that the result is "not a real tree."
- [`Parse`, L75](https://github.com/rust-lang/rust-analyzer/blob/master/crates/syntax/src/lib.rs#L75) pairs the green tree with its error list, and `syntax_node` at [L96](https://github.com/rust-lang/rust-analyzer/blob/master/crates/syntax/src/lib.rs#L96) materialises the red tree on demand.
- [`DefMap`, L174](https://github.com/rust-lang/rust-analyzer/blob/master/crates/hir-def/src/nameres.rs#L174) is the resolved module tree of a crate, produced by a fixpoint over glob and re-export edges.
- [`HirDatabase`, L43](https://github.com/rust-lang/rust-analyzer/blob/master/crates/hir-ty/src/db.rs#L43) extends that database with the type-level queries: `ty`, `field_types`, `impl_trait`, layouts.
- [`Semantics`, L162](https://github.com/rust-lang/rust-analyzer/blob/master/crates/hir/src/semantics.rs#L162) is the bridge the IDE uses to go from a syntax node back to a definition or a type.
- [`AnalysisHost`, L173](https://github.com/rust-lang/rust-analyzer/blob/master/crates/ide/src/lib.rs#L173) owns the mutable database; `apply_change` at [L202](https://github.com/rust-lang/rust-analyzer/blob/master/crates/ide/src/lib.rs#L202) is the single door edits enter.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/rust-analyzer/rust-lang-rust-analyzer-architecture.svg" alt="rust-analyzer detail architecture: virtual file system, base-db inputs, parser and grammar, syntax, hir-def nameres and bodies, hir-ty inference and next solver, ide features, LSP main loop, cargo loading and shared infrastructure" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Detail view: each crate exposes a query trait implemented by the one concrete database, while the server owns the loop, the pools and the caches around it.</em></p>

## One Database Under Everything

The most important type here is not a compiler type; it is the database. `crates/base-db` declares the inputs, and it stays deliberately small. Two of them are salsa singletons with different durability: [`LibraryRoots`, L204](https://github.com/rust-lang/rust-analyzer/blob/master/crates/base-db/src/lib.rs#L204) holds roots whose files "are assumed to never change", while [`LocalRoots`, L212](https://github.com/rust-lang/rust-analyzer/blob/master/crates/base-db/src/lib.rs#L212) holds the ones that change constantly. That distinction keeps a keystroke from invalidating the standard library.

Text is an input too, [`FileText`, L218](https://github.com/rust-lang/rust-analyzer/blob/master/crates/base-db/src/lib.rs#L218), holding an `Arc` of `str` keyed by file id, and the write path is explicit: `set_file_text_with_durability` at [L243](https://github.com/rust-lang/rust-analyzer/blob/master/crates/base-db/src/lib.rs#L243) takes a durability value, so bulk loading and typing do not share an invalidation policy. The crate graph is input too: [`Crate`, L499](https://github.com/rust-lang/rust-analyzer/blob/master/crates/base-db/src/input.rs#L499) is a salsa input holding root file, edition, dependencies, target kind and cfg options, while `CrateGraphBuilder` at [L129](https://github.com/rust-lang/rust-analyzer/blob/master/crates/base-db/src/input.rs#L129) is what the Cargo layer fills in.

Every other crate adds a query trait on top of [`SourceDatabase`, L237](https://github.com/rust-lang/rust-analyzer/blob/master/crates/base-db/src/lib.rs#L237). The single implementation is [`RootDatabase`, L82](https://github.com/rust-lang/rust-analyzer/blob/master/crates/ide-db/src/lib.rs#L82), marked with the `salsa::db` attribute, with the `impl salsa::Database` line at [L98](https://github.com/rust-lang/rust-analyzer/blob/master/crates/ide-db/src/lib.rs#L98). Counting the attribute across the tree gives 163 `salsa::tracked` queries over 39 files, densest in `hir-def` signatures and attributes (33 and 22). The `vfs` docs describe the contract in one sentence: a pack of changes is "pushed to `salsa` and triggers incremental recomputation."

## Names Before Types

Lowering runs in two separated stages, and the order is load-bearing. First, [`ItemTree`, L209](https://github.com/rust-lang/rust-analyzer/blob/master/crates/hir-def/src/item_tree.rs#L209) turns one file of syntax trees into a compact summary of its items, stored as a tracked query so editing a function body does not invalidate it. Second, name resolution walks those trees into the crate's [`DefMap`, L174](https://github.com/rust-lang/rust-analyzer/blob/master/crates/hir-def/src/nameres.rs#L174), resolving imports to a fixpoint because glob imports can pull in names that create further imports.

Bodies come after names, never before. [`Body`, L40](https://github.com/rust-lang/rust-analyzer/blob/master/crates/hir-def/src/expr_store/body.rs#L40) stores lowered expressions and patterns in arenas, and [`BodySourceMap`, L73](https://github.com/rust-lang/rust-analyzer/blob/master/crates/hir-def/src/expr_store/body.rs#L73) maps every arena id back to the syntax that produced it; that back-mapping is what makes a type error underline the right token. Macro expansion sits beside this stage in `hir-expand`, producing expanded files plus span maps, so generated code resolves to the macro call that wrote it.

Inference is one pass per body: [`InferenceContext`, L1343](https://github.com/rust-lang/rust-analyzer/blob/master/crates/hir-ty/src/infer.rs#L1343) unifies types, inserts coercions, records obligations, and writes an `InferenceResult`. The obligations go to a solver that is no longer home grown. `crates/hir-ty/src/traits.rs` opens with "Trait solving using next trait solver", and the solver is the shared rustc implementation, pulled in as `ra-ap-rustc_next_trait_solver` and `ra-ap-rustc_type_ir` at version 0.170.1. The glue lives in `next_solver`, [`SolverContext`, L1](https://github.com/rust-lang/rust-analyzer/blob/master/crates/hir-ty/src/next_solver/solver.rs#L1), a `SolverDelegate` implementation over interned types; that directory alone holds 50 files of adaptation code.

## From Cargo Metadata to a Crate Graph

The build facts are where this stops being academic. The workspace manifest globs `crates/*` and `lib/*`, which works out to 37 crates plus 7 library packages, in edition 2024 with a minimum Rust version of 1.98. Under `crates/` there are 1,465 `.rs` files. The engine dependencies are pinned deliberately: `salsa` 0.28.6 for the incremental database and `rowan` 0.18.0-alpha.2 for the trees, both also listed in the profile overrides with `opt-level = 3` so debug builds stay usable.

The path from project to crate graph is short. [`CargoWorkspace`, L34](https://github.com/rust-lang/rust-analyzer/blob/master/crates/project-model/src/cargo_workspace.rs#L34) deserialises the JSON that [cargo](/cargo/) prints from `metadata`, and its doc comment says it "pretty closely mirrors" that output. `load-cargo` then converts packages and targets into a graph: [`load_workspace`, L81](https://github.com/rust-lang/rust-analyzer/blob/master/crates/load-cargo/src/lib.rs#L81) is the public entry, and `load_crate_graph_into_db` at [L514](https://github.com/rust-lang/rust-analyzer/blob/master/crates/load-cargo/src/lib.rs#L514) is where the graph becomes input state.

The parser deserves its own numbers: it is the part people assume is generated, and it is not. `crates/parser/src/grammar.rs` is 471 lines of recursive descent delegating to submodules, one per area of the grammar, and the file explains its convention: each function corresponds to a production. Safety valves are real: [`PARSER_STEP_LIMIT`, L42](https://github.com/rust-lang/rust-analyzer/blob/master/crates/parser/src/parser.rs#L42) caps debug builds at 150,000 steps and release builds at 15,000,000, so pathological input degrades instead of hanging. Above the parser, feature crates grew the same way: 134 assist handler modules in `ide-assists`, 82 diagnostic handler modules in `ide-diagnostics`, and 60 request handlers in the server's request module.

## The Server Side: One Loop and Several Pools

[`main_loop`, L41](https://github.com/rust-lang/rust-analyzer/blob/master/crates/rust-analyzer/src/main_loop.rs#L41) is one function with a surprising amount of operating-system lore: before serving anything it raises its own thread priority on Windows, with a comment explaining that priority boosts otherwise let worker threads displace the loop. It then hands control to `GlobalState::new(...).run(...)`. The [`Event`, L74](https://github.com/rust-lang/rust-analyzer/blob/master/crates/rust-analyzer/src/main_loop.rs#L74) enum is the loop's whole vocabulary: LSP messages, tasks, deferred tasks, vfs messages, flycheck and test results, project discovery, workspace fetches.

[`GlobalState`, L84](https://github.com/rust-lang/rust-analyzer/blob/master/crates/rust-analyzer/src/global_state.rs#L84) owns everything stateful: an `AnalysisHost`, three pools (task, format, cancellation), the parsed [`Config`, L1116](https://github.com/rust-lang/rust-analyzer/blob/master/crates/rust-analyzer/src/config.rs#L1116), memoised documents in `MemDocs`, and caches such as semantic tokens. Requests are routed by [`RequestDispatcher`, L36](https://github.com/rust-lang/rust-analyzer/blob/master/crates/rust-analyzer/src/handlers/dispatch.rs#L36), whose API encodes latency policy: `on_sync_mut` for cheap state mutations, `on_latency_sensitive` at [L180](https://github.com/rust-lang/rust-analyzer/blob/master/crates/rust-analyzer/src/handlers/dispatch.rs#L180) for requests that must not wait for a full workspace load. Long jobs are serialised through [`OpQueue`, L27](https://github.com/rust-lang/rust-analyzer/blob/master/crates/rust-analyzer/src/op_queue.rs#L27), a one-slot queue allowing at most one slow operation. Flycheck runs `cargo check` on its own thread and converts the JSON, which is why compiler errors and native lints appear side by side. Clients from VS Code to [Neovim](/neovim/) meet exactly here, at the protocol boundary and nowhere else.

## Honest Limits

Two premises about this codebase deserve correcting. First, the incremental engine is not vendored: `salsa` is an ordinary dependency at 0.28.6 and the tree contains no copy of it, so anyone looking for memoisation internals has to follow the crates.io source. Second, that story has an exception. Procedural macros require loading compiled dynamic libraries, and `crates/proc-macro-srv` says so in its opening lines while enabling `rustc_private` and several nightly features, which is why that support is feature-gated and runs out of process.

Other boundaries are choices, not gaps. `vfs` does no IO and no watching itself, by its own docs; that work is pushed into `vfs-notify` and its platform backend. The parser gives up after a bounded number of steps instead of risking livelock. The server is single-threaded where it matters: LSP handling happens on the loop, and the pools exist for cancellable work, not to make handlers parallel.

Finally, the usual disclaimer applies. Every anchor here is pinned to `master` on the date of writing, and rust-analyzer merges daily, while its rustc copy at 0.170.1 moves whenever upstream does. The shape, syntax below definitions below types below features, has been stable for years; the line numbers will not be.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "Inside rust-analyzer: Salsa Queries, Rowan Syntax Trees, and the LSP Event Loop",
  "datePublished": "2026-12-30",
  "dateModified": "2026-12-30",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Person", "name": "PyShine"},
  "image": "https://pyshine.com/assets/img/diagrams/rust-analyzer/rust-lang-rust-analyzer-overview-architecture.svg",
  "keywords": "rust-analyzer internals, rust language server, salsa incremental database, rowan syntax tree, hir-ty trait solver, lsp main loop",
  "url": "https://pyshine.com/rust-analyzer/"
}
</script>
