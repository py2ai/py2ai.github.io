---
layout: post
title: "Turborepo Internals: How package.json Scripts Become a Task Graph, Get Hashed, and Hit the Cache"
description: "A code-level tour of vercel/turborepo: how workspace dependencies become a task graph, how git oids and Cap'n Proto build cache keys, and how prune works."
date: 2026-12-28
header-img: "img/post-bg.jpg"
permalink: /turborepo/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/turborepo/vercel-turborepo-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Build Systems]
keywords: turborepo internals, turborepo task graph, turbo.json tasks, turborepo remote cache, turbo prune, affected tasks, monorepo build caching, turborepo daemon
author: "PyShine"
---

You changed one file in one workspace and the whole monorepo rebuilt. Or worse, `turbo run build` printed FULL TURBO and the artefact that landed in `dist` was the one you already knew was broken. The instinct is to blame the cache, then to blame the hash, then to delete `.turbo` and hope. The real question is upstream of both: what exactly did Turbo think the unit of work was?

That unit is not a package and not a script. It is a pair, `package#task`, and every pair is a node in a graph whose edges come from two different sources that are easy to confuse. One source is the workspace graph parsed out of `package.json` files. The other is the task definitions in `turbo.json`, where `^task` means "wait for this same task in every dependency" and `package#task` names one node directly. Miss either half and the graph is wrong in a way no cache flag can repair.

This tour reads `vercel/turborepo` at `main`, where the CLI is no longer one crate but ninety-nine of them plus sixteen JavaScript packages, shipping as `turbo` 2.11.18-canary.9 on a pinned `nightly-2026-07-03` toolchain. Every claim below was checked against that tree.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/turborepo/vercel-turborepo-overview-architecture.svg" alt="Turborepo overview architecture: turbo.json tasks and PackageGraph feeding EngineBuilder and the TaskDefinition chain, TaskGraph, affected-task matching, HashPlan, CacheMultiplexer and HTTPCache, TaskPlan, prune and the gRPC daemon" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Overview at main: configuration and workspace manifests meet in EngineBuilder, the graph is hashed in dependency order, and one multiplexer hides whether an artefact came from disk or from the remote endpoint.</em></p>

Reading the overview from left to right:

- [`tasks` schema key, L92](https://github.com/vercel/turborepo/blob/main/packages/turbo-types/src/types/config-v2.ts#L92) is the typed contract every later stage reads; each entry declares `dependsOn`, `inputs`, `outputs`, `env`, `cache` and `persistent`.
- [`PackageGraph`, L175](https://github.com/vercel/turborepo/blob/main/crates/turborepo-repository/src/package_graph/mod.rs#L175) is the workspace model: per-package nodes with internal and external dependency sets derived from manifests and widened by lockfile closures.
- [`EngineBuilder`, L54](https://github.com/vercel/turborepo/blob/main/crates/turborepo-task-graph/src/builder.rs#L54) takes a workspace set plus task names and produces the graph; nothing about execution lives here.
- [`build_inner`, L305](https://github.com/vercel/turborepo/blob/main/crates/turborepo-task-graph/src/builder.rs#L305) is the traversal itself, a breadth-first walk over a `VecDeque` of `package#task` pairs that pushes unmet dependencies back onto the queue.
- [`TaskGraph`, L171](https://github.com/vercel/turborepo/blob/main/crates/turborepo-task-graph/src/lib.rs#L171) wraps a petgraph arena of `TaskNode` values, with cycle detection on insertion and dependency queries used everywhere downstream.
- [`HashPlan`, L66](https://github.com/vercel/turborepo/blob/main/crates/turborepo-task-hash/src/plan.rs#L66) decides the order in which tasks are hashed, grouping the topological sort into depth waves.
- [`CacheMultiplexer`, L31](https://github.com/vercel/turborepo/blob/main/crates/turborepo-cache/src/multiplexer.rs#L31) holds the local filesystem store and the remote store as ordered tiers with independent read and write permissions.
- [`HTTPCache`, L215](https://github.com/vercel/turborepo/blob/main/crates/turborepo-cache/src/http.rs#L215) is the wire implementation: bounded uploads, batched existence checks, optional HMAC tags and an outage breaker.
- [`retain_task_dependencies`, L30](https://github.com/vercel/turborepo/blob/main/crates/turborepo-prune/src/tasks.rs#L30) is the task-aware half of `turbo prune`, looping until the retained package set stops growing.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/turborepo/vercel-turborepo-architecture.svg" alt="Turborepo detail architecture: config types, loader trait, definition chain, EngineBuilder and build_inner, TaskGraph and TaskNode, scope change detection and affected matching, prune closure and CopyPlan, OidHash and git blob hashing, HashPlan waves, Cap'n Proto task hashable, FSCache, zstd archive creation, HTTPCache with signature authenticator, TaskPlan, SelectionStrategy and the daemon gRPC service" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Detail view: the same run opened up. Definitions resolve per workspace, hashing borrows git blob oids rather than inventing its own, and both cache tiers share one archive format so a single compression pass feeds both.</em></p>

## One Task Name, N Packages, One Graph

`turbo run build` does not iterate projects looking for a `build` script. `build_inner` first builds the task list: when `add_all_tasks` is set, it asks the config resolver for the task names defined at the root and in each workspace, unions them, expands selectors into concrete package names, and only then takes the cartesian product with the workspace set. The loop at L374 is where a task written as `web#build` gets bound to `web` and skipped for every other workspace in that product.

The per-cell lookup goes through the definition chain. `task_definition_chain` at `definitions.rs` L645 walks root `turbo.json`, then the package's own file, then whatever `extends` names, with `inheritable_defaults` at L39 deciding which keys survive from parent to child. The result is a `TaskDefinition` (`crates/turborepo-types/src/lib.rs` L1340): inputs, outputs, env lists, the `cache` flag, `persistent`, `interruptible` and `interactive`. The engine only needs the last four, which is why there is a narrow `TaskDefinitionInfo` trait at `lib.rs` L59 instead of a dependency on the full type.

Dependency outputs are the subtle part. `resolve_dependency_outputs_inputs` at `builder.rs` L836 rewrites a task's inputs when it consumes a dependency's outputs, and `validate_dependency_outputs_globs` at L969 rejects shapes that cannot be resolved before anything is hashed. Task names themselves are validated against a token list containing exactly one forbidden sequence, `$colon$`, at `validate.rs` L9.

## From turborepo-lib to Ninety-Nine Crates

The structural shift is the story here. The old architecture was one `turborepo-lib` crate with a nested `src` tree; that path does not exist now, and a repository-wide search for the name finds only a release workflow file. The work split into crates that each own one question.

`turborepo-repository` owns the manifest and package model, including `PackageGraph` and its prune projections. `turborepo-task-graph` owns construction and the `TaskGraph` type. `turborepo-task-hash` owns cache keys, `turborepo-hash` owns the byte-level hashing, `turborepo-scm` owns git interaction, `turborepo-scope` owns filters and change detection, `turborepo-cache` owns storage, `turborepo-run` owns one invocation, `turborepo-prune` owns the trimmed export, and `turborepo-daemon` owns the background process. The count in the tree is 99 `Cargo.toml` files under `crates/`, alongside 16 packages under `packages/`.

Two consequences are visible. First, errors got specific: `builder_errors.rs` defines `CyclicExtends`, `MissingRootTaskInTurboJsonError` and `MissingTurboJsonExtends` as separate variants, because each needs a different span. Second, the run path became composition over traits: `EngineTurboJsonLoader` at `crates/turborepo-run/src/engine_loader.rs` L9 adapts the real reader to the two-method trait at `crates/turborepo-task-graph/src/loader.rs` L15, which is what lets `prune` reuse the graph builder while counting the config files it touches.

## Hashing Starts With Git, Not With a Hash Function

The most reusable decision in the codebase is that file hashes are git blob oids. `hash_file_as_git_blob` at `crates/turborepo-scm/src/crlf.rs` L553 hashes a working-tree file the way `git hash-object` would, including `text=auto` normalisation, and the tests compare against `git hash-object --path` as ground truth. That is why the same file hashes identically whether or not it was just checked out with different line endings.

The representation is deliberately small: `OidHash` at `oid_hash.rs` L7 is a 40-byte stack-allocated hex buffer, a `Copy` type that derefs to a string. The comment above it gives the motive — ten thousand or more are created while building the index, and a heap allocation each would dominate. Missing files under load are retried in `hash_object.rs`, where `MAX_RETRIES` is 10 at L7 with an exponential delay capped at one second.

From there the task hash itself is a Cap'n Proto message. `TaskHashable` at `crates/turborepo-hash/src/proto.capnp` L5 carries the global hash, dependency hashes, package directory, file hash map, external dependency hash, output globs, pass-through environment, env mode and — the fields worth noticing — `commandOverride` at field 12, `commandOptOut` at 13 and `addedArgs` at 15. Cap'n Proto gives deterministic serialisation across platforms, and `crates/turborepo-hash/src/lib.rs` L5 states the second half: xxHash64 over those bytes. A fixed seed string, `GLOBAL_CACHE_KEY` at `global_hash.rs` L24, is mixed into every global hash so two unrelated repositories cannot collide by construction.

Ordering is not incidental. `HashPlan::compute` toposorts the graph, reverses it so dependencies come first, computes a depth per node, and hashes each depth wave in parallel with rayon. Waves smaller than four tasks run inline, because dispatching single-task waves costs more than the hash. Tasks whose inputs are just-in-time globs or dependency outputs are deferred: their key cannot exist until a dependency has produced files.

## The Remote Cache Is HTTP With Sharp Edges

`HTTPCache` is a struct of eight fields, and three of them exist because remote caches fail or are misconfigured. Availability is an atomic byte with four states — read-write, read-only by token, read-only by 403, disabled — so one forbidden response downgrades writes instead of failing the run. An `OutageBreaker` at `outage_breaker.rs` L23 stops hammering an endpoint that is not answering.

Uploads go through `put_body` at `http.rs` L483: the artefact is spooled to a temp file, and a bounded stream is created per attempt so a retry sends byte-identical content. Provenance rides in `x-artifact-*` headers rather than in the body. Reads are batched: `batch_exists` at L555 sends every pending hash in one request and lets the caller resolve misses individually. Downloads are capped at `MAX_ARTIFACT_BYTES`, two gigabytes, at L203 — the comment is blunt about why, since the bytes arrive unverified and a hostile cache responder should not be able to fill a disk.

Signing is optional and off by default. `ArtifactSignatureAuthenticator` at `signature_authentication.rs` L49 produces an HMAC-SHA256 tag over a domain separator, `artifact-signature:v2` at L16, the team id and the artefact hash, and it insists on at least 32 bytes of key material at L13. Archives are zstd streams with `MAX_ZSTD_WORKERS` fixed at 4 in `cache_archive/create.rs` L18, not "as many as the machine has", precisely so the compressed bytes do not vary by host and the same blob can be uploaded after being written locally.

## Prune, Affected Tasks, and the Daemon's Narrow Job

`turbo prune` looks like a package filter and is not one. `PruneInput` at `crates/turborepo-prune/src/lib.rs` L194 carries scopes, a production flag, a docker flag and an output directory that defaults to `out` at L48. The task-aware part in `tasks.rs` builds an engine for the retained packages, seeds a closure with every package owning a task in that engine plus every package whose config was read, asks the package graph for the closure, and repeats until the set stops changing. The comment at the loop makes the reason explicit: an acyclic task graph can project onto a cyclic package graph, so the retained set must be iterated, not walked once. `CopyPlan` at `copy.rs` L56 then copies everything in a single repository walk.

Affected detection is separated on purpose. `match_tasks_against_changed_files` at `task-graph/src/affected.rs` L77 iterates every task in the engine rather than only tasks in changed packages, because a task in an untouched package can declare a `$TURBO_ROOT$` input that resolves to a changed root file. Cheap literal paths skip the glob compiler; the thirteen metacharacters in `GLOB_META` at L23 are the test. Dependents are not included in the result and must be propagated through the graph separately.

The daemon has become the smallest component relative to its reputation. `turbod.proto` declares four RPCs at L7: `Hello`, `Shutdown`, `Status` and `DiscoverPackagesBlocking` at L26. Five older names are listed as reserved and must not be reused — output notifications, changed outputs, package changes and file hashes all left. What remains is package discovery plus lifecycle, served by `TurboGrpcService` at `server.rs` L143 with a thirty-second request timeout at L141, over a Unix socket whose directory is 0700 and whose socket is 0600 (`endpoint.rs` L29 and L32) or a Windows named pipe.

## Honest Limits

The hash is git-shaped, which is both the strength and the boundary. File identity comes from git blob oids and `.gitattributes` filters, so a tree exported without git metadata, or a CI job that normalises line endings differently, is a different cache universe. `OidHash` is sized for SHA-1 at forty hex characters, not for SHA-256 repositories.

Second, none of this inspects your tooling. A task that reads a file it did not declare in `inputs` gets a cache hit it did not deserve, and no amount of zstd or HMAC will catch it. The declarations in `turbo.json` are the whole contract.

Third, this tour was read from a sparse checkout of `crates` and `packages`. The `apps` tree, the napi build glue and the test fixtures were not part of the reading, so claims about release tooling and editor integration are out of scope. Where similar tools disagree — [Bazel's action graph and sandboxing](/bazel/), [Ninja's mtime scan](/ninja/), [Gradle's incremental task inputs](/gradle/) — the comparison is architectural rather than measured; I did not benchmark Turborepo against them, and the numbers here are counts from the tree, not timings.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "Turborepo Internals: How package.json Scripts Become a Task Graph, Get Hashed, and Hit the Cache",
  "description": "A code-level tour of vercel/turborepo: how workspace dependencies become a task graph, how git oids and Cap'n Proto build cache keys, and how prune works.",
  "datePublished": "2026-12-28",
  "dateModified": "2026-12-28",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "logo": {"@type": "ImageObject", "url": "https://pyshine.com/assets/img/logo.png"}},
  "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/turborepo/"},
  "image": "https://pyshine.com/assets/img/diagrams/turborepo/vercel-turborepo-overview-architecture.svg",
  "articleSection": "Build Systems",
  "keywords": "turborepo internals, task graph, remote cache, turbo prune, affected tasks, monorepo"
}
</script>
