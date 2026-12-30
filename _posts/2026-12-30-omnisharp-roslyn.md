---
layout: post
title: "OmniSharp Roslyn Internals: How a C# Language Server Answers the Editor"
description: "Inside OmniSharp Roslyn: MEF-discovered C# handlers, an updatebuffer pre-pass and design-time MSBuild loads that turn editor keystrokes into Roslyn answers."
date: 2026-12-30
header-img: "img/post-bg.jpg"
permalink: /omnisharp-roslyn/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/omnisharp-roslyn/omnisharp-omnisharp-roslyn-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Programming]
keywords: OmniSharp Roslyn, C# language server, MEF composition, Roslyn workspace, MSBuild design-time build, LSP, editor tooling, request handlers
author: "PyShine"
---

Every time completion pops up in a C# file, some process has already answered a chain of requests the user never sees: open the document, replace the buffer, ask the compiler, resolve the item, then push diagnostics later. In VS Code, [Neovim](/neovim/), Emacs, Sublime and a dozen other editors that process is OmniSharp Roslyn, a language server built directly on Microsoft's compiler platform.

From the outside it looks like a web server in front of Roslyn. The source says otherwise. OmniSharp is a MEF container that discovers handlers by attribute, a dispatcher that closes generic types at runtime, a shared Workspace that keeps unsaved editor buffers ahead of disk, and a project loader that runs a design-time MSBuild build in a child process just to learn what one .csproj means. Each layer exists because some editor bug forced it there.

This tour follows the real code in master. Every file, symbol and line number was checked against the cloned tree, so each link lands on the statement being described.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/omnisharp-roslyn/omnisharp-omnisharp-roslyn-overview-architecture.svg" alt="OmniSharp Roslyn overview: host composition, endpoint dispatch, shared contracts, workspace state, C# handlers and project loading" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The six layers that matter at runtime: MEF composition builds a handler map, the endpoint dispatcher picks a language, the workspace holds editor text, and the MSBuild project system fills that workspace with real projects.</em></p>

Reading the overview from left to right:

- [CompositionHostBuilder.Build, L42](https://github.com/OmniSharp/omnisharp-roslyn/blob/master/src/OmniSharp.Host/CompositionHostBuilder.cs#L42) folds the ASP.NET Core service provider into MEF, registering fourteen singletons as export descriptors before creating the container.
- [OmniSharpEndpointAttribute, L14](https://github.com/OmniSharp/omnisharp-roslyn/blob/master/src/OmniSharp.Abstractions/Mef/OmniSharpEndpointAttribute.cs#L14) is a metadata attribute that exports the non-generic IRequest contract and stores the endpoint name plus the request and response types.
- [OmniSharpHandlerAttribute, L12](https://github.com/OmniSharp/omnisharp-roslyn/blob/master/src/OmniSharp.Abstractions/Mef/OmniSharpHandlerAttribute.cs#L12) binds one handler class to one endpoint and one language, which is why a single class can legitimately serve three different URLs.
- [EndpointHandler.Factory, L42](https://github.com/OmniSharp/omnisharp-roslyn/blob/master/src/OmniSharp.Host/Endpoint/EndpointHandler.cs#L42) finds the static Create method by reflection and calls MakeGenericMethod, producing a strongly typed handler per endpoint instead of one giant switch.
- [EndpointHandler.Process, L106](https://github.com/OmniSharp/omnisharp-roslyn/blob/master/src/OmniSharp.Host/Endpoint/EndpointHandler.cs#L106) detects any request carrying a file name plus buffer or changes and silently runs the updatebuffer handler first, then dispatches the real request.
- [LanguagePredicateHandler.GetLanguageForFilePath, L18](https://github.com/OmniSharp/omnisharp-roslyn/blob/master/src/OmniSharp.Host/Endpoint/LanguagePredicateHandler.cs#L18) asks every initialised project system about its extensions and falls back to CSharp when nothing claims the file.
- [BufferManager.UpdateBufferAsync, L42](https://github.com/OmniSharp/omnisharp-roslyn/blob/master/src/OmniSharp.Roslyn/BufferManager.cs#L42) rewrites the document inside the current solution, either from a whole buffer or from line and column edits, keeping the compiler ahead of the file system.
- [WorkspaceInitializer.Initialize, L21](https://github.com/OmniSharp/omnisharp-roslyn/blob/master/src/OmniSharp.Host/WorkspaceInitializer.cs#L21) applies workspace options providers in Order sequence and then starts each project system, swallowing failures so one broken loader cannot kill the server.
- [ProjectManager.ProcessQueue, L198](https://github.com/OmniSharp/omnisharp-roslyn/blob/master/src/OmniSharp.MSBuild/ProjectManager.cs#L198) drains a BufferBlock of project updates, deduplicates by file path, loads or reloads each project and finally registers the result with the workspace.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/omnisharp-roslyn/omnisharp-omnisharp-roslyn-architecture.svg" alt="OmniSharp Roslyn detail diagram: transports, endpoint dispatch, contracts, Roslyn workspace, C# handlers, background analysis and project loading" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detailed map: one request packet becomes a typed handler call, that handler reads a document, and the document only exists because an out-of-process MSBuild build produced a ProjectInfo for it.</em></p>

## The host is a MEF container, not a router table

Most servers of this size hard-code a routing table. OmniSharp does the opposite: endpoints are data. `OmniSharpEndpoints` holds sixty-seven `const string` route names, from `/gotodefinition` to `/checkalivestatus`. Nothing maps those names to code by hand; a request model such as `CompletionRequest` is exported through `OmniSharpEndpointAttribute`, and each implementation through `OmniSharpHandlerAttribute` with its endpoint name and language.

The join happens twice. At startup, `CompositionHostBuilder.Build` merges the dependency injection container with the MEF container, then calls `WithParts` on every type in the OmniSharp assemblies, including those found through `DependencyContext.Default`. At request time, the HTTP middleware builds its dictionary from `GetExports` of lazy endpoint metadata and constructs one `EndpointHandler` per name, with request and response types taken from the attribute. You can add an endpoint without touching the dispatcher: the attribute is the registration.

The generic trick is worth reading twice. `EndpointHandler.Factory` looks up its own `Create` method with `GetTypeInfo().DeclaredMethods.First`, then calls `MakeGenericMethod(metadata.RequestType, metadata.ResponseType)`. The result is cached as a `Lazy` inside a `ReadOnlyDictionary`, so reflection is paid once per endpoint, never per request.

Three transports share that map. The HTTP host registers logging, exception handling, endpoint dispatch, status and stop-server middleware, then initialises the workspace. The stdio host parses one JSON line into a `RequestPacket` and looks the handler up by exact command string. The LSP host is the hybrid: it speaks the standard protocol, a design it shares with [TypeScript's own tooling](/typescript-source/), then re-exports every old handler under an `o#/` prefix with the endpoint name lowercased, so a client can migrate one endpoint at a time.

## From a JSON line to a Roslyn document

A request travels through four decisions. The first is deserialisation into a `JToken`, deliberately loose: if parsing fails the handler substitutes an empty object rather than throwing. The second is the buffer pre-pass. If the request derives from `Request` and carries a file name with a buffer or a set of changes, `Process` recurses into the updatebuffer handler before anything else. This is the quiet workhorse of the design: editors push edits and immediately call a feature without waiting for a save.

The third is language selection. Endpoints whose request type has a `Language` property use it directly, defaulting to CSharp. Endpoints carrying only a file name ask the predicate handler, which walks initialised project systems and compares extensions. Two pairs bypass this: `/projects` and `/project` are routed to a fixed "Projects" language so they merge models from every project system, while the package endpoints get "NuGet".

The fourth is fan-out. Exports are grouped by language and sorted by handler type name, so results are deterministic. Aggregated responses merge pairwise through `IAggregateResponse.Merge`; others take the first non-empty response via `ICanBeEmptyResponse`. If no handler claims the language, a `NotSupportedException` names the endpoint and the client sees a clean error instead of a hang.

Then the handler runs, and almost every handler starts with `GetDocument` on the workspace, which is cheap because a Roslyn `Workspace` is an immutable snapshot with structural sharing. The expensive part is keeping that snapshot honest. `BufferManager.UpdateBufferAsync` reads the current solution, finds every document identity sharing that path, and builds new text from either the full buffer or the individual changes. The `ApplyChangesTogether` flag decides whether those changes land as one atomic edit or sequentially, which matters when edits shift each other's positions. Files belonging to no project become transient documents, tracked in a dictionary keyed by path and patched out again when the workspace reports the document added or removed.

Even reading from disk is defensive: `OmniSharpTextLoader` stamps the version from the last write time, re-reads it after loading, and throws if the file changed in between rather than returning text that was never on disk.

## From a .csproj to a Roslyn ProjectInfo

This is the longest chain in the codebase, and the one that explains most of the slowness on large solutions. It starts in `ProjectSystem`, exported as "MSBuildProjectSystem" and declaring its language as C#, its extension as `.cs`, and `EnabledByDefault` as true. Its initialiser binds `MSBuildOptions`, creates a package dependency checker, a `ProjectLoader` and a `ProjectManager`, then works out which projects exist: an explicit solution path, otherwise the first solution or solution filter in the target directory, otherwise every `**/*.csproj` beneath it.

Nothing is loaded inline. Each project goes onto a `BufferBlock` queue through `QueueProjectUpdate`, and a background task wakes every hundred milliseconds, drains the queue into a dictionary keyed by file path, and skips duplicates by upgrading `AllowAutoRestore` instead of processing twice. Loading is two-phase: `ProjectFileInfo.Load` or `Reload`, then `UpdateProject` for the batch, then the event sinks, then a dependency check for unresolved packages. That batching keeps a fifty-project solution from thrashing the workspace fifty times.

Inside `ProjectFileInfo.Load` the work happens in `ProjectLoader`, which sets nine MSBuild global properties first: `DesignTimeBuild`, `BuildingInsideVisualStudio`, `BuildProjectReferences` set to false, `ProvideCommandLineArgs`, `SkipCompilerExecution`, `UseAppHost` and a few more. Those flags tell MSBuild to evaluate the project without compiling it and to return the compiler command line it would have used.

The evaluation runs out of process. `RoslynBuildHost` loads `Microsoft.CodeAnalysis.Workspaces.MSBuild`, reflects on the internal `BuildHostProcessManager` type, finds the six-parameter constructor, and calls `GetBuildHostAsync` with the NetCore kind before invoking `LoadProjectFileAsync`. Hosts are cached per unique property set, so two projects differing only by configuration reuse one. From the returned command line, `ProjectData.Create` parses arguments with `CSharpCommandLineParser.Default.Parse` and produces an immutable record of forty-five properties: output kind, language version, nullable context, preprocessor symbols, diagnostic ids, reference aliases, glob patterns and more. Where the build host exposes nothing, the code reads the project XML directly, as it does for `RunAnalyzersDuringLiveAnalysis`.

The last step is easy to miss: `CreateProjectInfo` builds a Roslyn `ProjectInfo` from those forty-five values, and `AddProject` takes the workspace gate, adds the project to the current solution, registers a document inclusion rule and applies the change. The workspace now holds a real project with real references, and every handler above starts returning different answers.

## Background analysis never blocks a keystroke

Diagnostics cannot run inline; a solution-wide analyzer pass takes minutes. `AsyncAnalyzerWorkQueue` splits the work into a foreground and a background queue, each with its own pending set, active map and waiter list. When new work arrives for a document, both lanes cancel any in-flight analysis for it first, because stale results are worse than late ones.

`TakeWorkAsync` drains foreground before touching background, which is how a request for the file you are looking at jumps ahead of a thousand queued files. Each dequeue returns a `QueueItem` record carrying the document, its cancellation token, the lane, the peak pending count and how many items remain. The worker loop turns those counters into progress events: one when a lane starts, one each time the completed count crosses a stride of `Math.Max(10, documentCount / 100)` documents, and one when the lane empties. Below a thousand documents that stride is ten; above it becomes a percentage.

Foreground work has a second path. `TryPromote` moves a document from background to foreground when an endpoint needs it now, and `WaitForegroundWorkComplete` blocks only on the foreground lane. Completion keeps its own smaller cache of the same shape, a record holding document, position and completion list, so a resolve call never re-queries the compiler. Typing never waits for analysis, and analysis never waits for typing.

## Honest Limits

This is a mature codebase with visible seams. The endpoint system is expressive but reflection-heavy, and declaring three handlers on one class is convenient until you need to know which line implements which URL. Aggregation semantics are subtle: some responses merge, some take the first non-empty value, and the difference lives in marker interfaces rather than in the endpoint name.

The build path is a workaround as much as a design. Reflecting into an internal MSBuild build host ties OmniSharp to a pinned Roslyn package, which its own error message admits when loading fails. Loading is deliberately eventual: the queue, the hundred-millisecond loop and the empty-queue polling mean a request arriving during initial load sees a partially filled workspace unless it goes through the project-model-ready handler.

Two quirks stand out. The `IProjectSystem` contract spells its entry point `Initalize`, typo included, so the misspelling is now part of the interface. And there is no incremental notification layer inside the workspace itself; snapshots are rebuilt by whoever changes them, which keeps the model simple but spreads responsibility across many call sites.

None of that erases the achievement. Where [Go](/go/) shipped one server for every editor from the start, OmniSharp grew up inside a single extension and layered a standard protocol on later. It is still the reason millions of editors get real compiler intelligence on C#, and its architecture, from attribute-discovered handlers to the out-of-process design-time build, is a compact case study in putting a compiler behind a network protocol.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "OmniSharp Roslyn Internals: How a C# Language Server Answers the Editor",
  "description": "Inside OmniSharp Roslyn: MEF-discovered C# handlers, an updatebuffer pre-pass and design-time MSBuild loads that turn editor keystrokes into Roslyn answers.",
  "datePublished": "2026-12-30",
  "dateModified": "2026-12-30",
  "author": {
    "@type": "Person",
    "name": "PyShine"
  },
  "publisher": {
    "@type": "Organization",
    "name": "PyShine",
    "url": "https://pyshine.com"
  },
  "mainEntityOfPage": {
    "@type": "WebPage",
    "@id": "https://pyshine.com/omnisharp-roslyn/"
  },
  "proficiencyLevel": "Expert",
  "about": [
    { "@type": "Thing", "name": "C# language server" },
    { "@type": "Thing", "name": "Roslyn workspace" },
    { "@type": "Thing", "name": "MSBuild design-time build" }
  ]
}
</script>
