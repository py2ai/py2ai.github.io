---
layout: post
title: "typescript-language-server Source Tour: How LSP Requests Reach tsserver"
description: "Inside typescript-language-server: how a thin Node adapter turns LSP ranges, diagnostics and edits into tsserver commands, and returns them translated."
date: 2026-12-30
header-img: "img/post-bg.jpg"
permalink: /typescript-language-server/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/typescript-language-server/typescript-language-server-typescript-language-server-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Programming]
keywords: typescript-language-server, LSP, tsserver, language server protocol, TypeScript, semantic tokens, document sync, editor tooling, neovim, helix
author: "PyShine"
---

Put the cursor on a TypeScript import and press go to definition. The answer comes from a language server that has been watching that buffer since it opened, and that server does not answer from its own understanding of TypeScript either. It relays the question to `tsserver` and translates both directions.

The usual failures are translation failures. Completion goes quiet after you add a path alias. Rename misses another package. Each symptom sits on a boundary where one protocol's data model becomes another's, and where zero-based against one-based line numbers has to survive intact.

The target is **typescript-language-server/typescript-language-server**, branch `master`, version 6.1.0 in `package.json`, eighty-five files under `src/`. Every path and line number below was grepped against a checkout of that branch. If you build editor tooling for [neovim](/neovim/), or you read our [typescript-source](/typescript-source/) tour and wondered what the compiler looks like from outside, this is the adapter where the halves meet, running on the [node](/node/) runtime it targets.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/typescript-language-server/typescript-language-server-typescript-language-server-overview-architecture.svg" alt="typescript-language-server overview: CLI entry, LSP connection, server core, document sync, tsserver bridge, process spawning and protocol translation" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Overview of the adapter: a commander entry point builds one connection, the server core owns document state, and every request leaves through the bridge as a numbered tsserver command.</em></p>

Reading the overview from left to right:

- **The binary is a three-argument CLI.** [`createLspConnection`, L17](https://github.com/typescript-language-server/typescript-language-server/blob/master/src/lsp-connection.ts#L17) builds the connection over `ProposedFeatures.all`, then binds thirty-eight handlers by hand.
- **One struct answers every request.** [`initialize`, L148](https://github.com/typescript-language-server/typescript-language-server/blob/master/src/lsp-server.ts#L148) resolves the root, picks a TypeScript installation, and returns capabilities whose `textDocumentSync` is `Incremental`.
- **Document sync owns the buffer.** [`openTextDocument`, L271](https://github.com/typescript-language-server/typescript-language-server/blob/master/src/document.ts#L271) sends `open` with a script kind derived from the language id.
- **Paths are rewritten before they leave.** [`toTsFilePath`, L221](https://github.com/typescript-language-server/typescript-language-server/blob/master/src/ts-client.ts#L221) converts any URI into a path `tsserver` accepts, inventing a caret-prefixed one for non-file schemes.
- **Spawning is a policy decision.** [`spawn`, L54](https://github.com/typescript-language-server/typescript-language-server/blob/master/src/tsServer/spawner.ts#L54) chooses one server, a syntax-only server, or a syntax and semantic pair.
- **Requests are sequenced.** [`executeImpl`, L255](https://github.com/typescript-language-server/typescript-language-server/blob/master/src/tsServer/server.ts#L255) allocates a sequence number, stores a resolver, and only then writes to the child.
- **Answers arrive as file spans.** [`toLocation`, L14](https://github.com/typescript-language-server/typescript-language-server/blob/master/src/protocol-translation.ts#L14) rebuilds LSP locations through the symbol kind table at [L25](https://github.com/typescript-language-server/typescript-language-server/blob/master/src/protocol-translation.ts#L25).
- **Tokens are repacked.** [`transformSpans`, L15](https://github.com/typescript-language-server/typescript-language-server/blob/master/src/features/semantic-tokens.ts#L15) expands the three integers per token into the five LSP wants.
- **Version discovery decides the rest.** [`bundledVersion`, L206](https://github.com/typescript-language-server/typescript-language-server/blob/master/src/tsServer/versionProvider.ts#L206) tries the `typescript` module, while the workspace search walks four module layouts declared at [L102](https://github.com/typescript-language-server/typescript-language-server/blob/master/src/tsServer/versionProvider.ts#L102).

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/typescript-language-server/typescript-language-server-typescript-language-server-architecture.svg" alt="typescript-language-server detail graph: entry, server core, document sync, tsserver bridge, process routing, protocol translation, feature modules and language configuration" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail graph maps each subsystem to a file: transport and command registry on the left, process and queue machinery in the middle, translation and features on the right.</em></p>

## One Entry Point, One Connection

`src/cli.ts` is thirty-seven lines including the licence header. It creates a commander `Command`, calls `.requiredOption('--stdio', 'use stdio')` at [L18](https://github.com/typescript-language-server/typescript-language-server/blob/master/src/cli.ts#L18), adds `--log-level` defaulting to 2, rejects values outside one to four, and ends with `createLspConnection({ showMessageLevel }).listen()`. There is no socket transport, so the fact that `--stdio` is required rather than optional is the whole argument parsing story.

`createLspConnection` calls `lsp.createConnection(lsp.ProposedFeatures.all)`, wraps it in `LspClientImpl` so the rest of the code sends notifications without importing the protocol, turns log calls into `window/logMessage` through `LspClientLogger`, and hands both to `LspServer`. Then come thirty-eight bindings: three lifecycle handlers, five document handlers, thirty request handlers from `onCompletion` to `workspace.onWillRenameFiles`.

That last binding matters. Declaring `workspace.fileOperations.willRename` with a glob of `**/*.{ts,js,jsx,tsx,mjs,mts,cjs,cts}` plus a folder filter is what lets the server see a source rename before the client touches disk.

The build is one input and one output. `rollup.config.ts` maps `src/cli.ts` to `lib/cli.mjs` in ES module format, and terser runs with `compress: false` and `mangle: false`, so the published bundle stays readable.

## Choosing and Spawning tsserver

`typescript` is a devDependency, not a dependency. The server cannot bundle a compiler and still respect your project's version, so it has to find one, and `TypeScriptVersionProvider` offers three strategies. A user-supplied path goes through `which.sync`, `realpathSync` and `packageUpSync` to reach `lib/tsserver.js`. A workspace search calls `findPathToModule` with four layouts: `node_modules/typescript/lib`, `.vscode/pnpify/typescript/lib`, `.yarn/sdks/typescript/lib` and `.pnpm/sdks/typescript/lib`. Only then does `bundledVersion` try `require.resolve('typescript')`.

Detection is crude on purpose: `getTypeScriptVersion` slices the last two path components, reads the neighbouring `package.json` and parses `version`, with a retry one level up when the parent directory is named `built`.

`getCompositeServerType` then picks a topology. Clients without semantic capability get `SyntaxOnly`. The `useSyntaxServer` setting maps `Always` to `SyntaxOnly` and `Never` to `Single`. In `Auto`, TypeScript older than 3.40 gets one server, 3.40 to 3.99 gets a fixed syntax and semantic pair, and newer versions get `DynamicSeparateSyntax`, where the syntax server answers while the semantic server is still loading.

The arguments say what `tsserver` is asked to do: `--serverMode partialSemantic` for API 4.01 and above, or `--syntaxOnly` before that; `--useInferredProjectPerProjectRoot` everywhere, so inferred projects are scoped per root; `--disableAutomaticTypingAcquisition` on syntax and diagnostics servers; `--cancellationPipeName name*` for cancelling a request already running; `--canUseWatchEvents` only when the client supports dynamic registration and relative patterns and TypeScript is at least 5.44; then `--locale en` and `--validateDefaultNpmLocation`.

The vocabulary is duplicated on purpose. `ts-protocol.ts` opens by stating that the file must not depend on `vscode-languageserver` beyond protocol types, and that `CommandTypes` is copied from `typescript/lib/tsserverlibrary.js` because a runtime dependency is unwanted. The enum holds seventy-three constants. `typescriptService.ts` splits them into three typed tables: thirty-seven standard request and response pairs, the fire-and-forget commands including `change`, `close`, `open` and `configure`, and the async `geterr` family.

## Document Sync Owns the Buffer

`LspDocuments` keeps a map from TypeScript path to `LspDocument` plus an array used as a most-recently-used list, with `get` moving a path to the front.

Opening polices the language identifier. When `languageId` is not one of the four supported modes, `openTextDocument` falls back to the extension, logs a warning and silently corrects the document; when the extension is unknown too, the open is refused and the file never reaches `tsserver`. `mode2ScriptKind` maps `typescript` to `TS`, `typescriptreact` to `TSX`, `javascript` to `JS`, `javascriptreact` to `JSX`. That string is what makes `.tsx` parse with JSX enabled, and getting it wrong produces the familiar complaint about the `--jsx` flag from a file that has the flag set.

Changes are forwarded verbatim. For an incremental event the handler adds one to both line and character of both ends, because LSP is zero-based and `tsserver` is not; for a full replacement it computes the end position from the document length. Each change becomes its own `change` command, and `applyEdit` updates the local copy only afterwards, so the server's buffer never runs ahead of the compiler's.

Diagnostics are throttled rather than pushed. `requestDiagnostic` computes `Math.min(Math.max(Math.ceil(lineCount / 20), 300), 800)` at [L452](https://github.com/typescript-language-server/typescript-language-server/blob/master/src/document.ts#L452): a small file waits three hundred milliseconds, a two-thousand-line file eight hundred. The pending set is a `ResourceMap` of URI to timestamp, and `getOrderedFileSet` sorts by timestamp so the file you just typed in is asked about first. The call itself is `geterr` with an array of files, guarded by `apiVersion.gte(API.v440)`.

Project diagnostics are disabled bluntly. `areProjectDiagnosticsEnabled` returns `false`, with the original condition left in a comment above it, and another comment says `geterrForProject` computes far too many diagnostics.

## From an LSP Range to a tsserver Offset

This is where the work is, and it is arithmetic on conventions.

`src/utils/typeConverters.ts` holds both directions. `Position.fromLocation` subtracts one from line and offset and clamps at zero with `Math.max`, with a comment explaining that TypeScript returns 0,0 for a newly created file even though its protocol claims to be one-based. `toLocation` and `toFileLocationRequestArgs` add one back. `Range.fromLocations` repeats the subtraction for both endpoints, and `toFormattingRequestArgs` flattens a range into the `line`, `offset`, `endLine`, `endOffset` shape that `format` expects.

`protocol-translation.ts` handles semantics. `symbolKindsMapping` has twenty-three entries: `enum member` to `Constant`, `JSX attribute` to `Property`, `local class` to `Class`, `type parameter` to `Variable`, `getter` and `setter` both to `Method`. Anything missing returns `Variable`, so an unknown kind degrades to a harmless icon instead of breaking the outline.

Diagnostics get the same care. `toDiagnosticSeverity` maps `error` and `warning` directly but sends `suggestion` to `DiagnosticSeverity.Hint`, which is why unused-variable advice renders differently from a type error. `source` defaults to the literal `typescript`, and `tags` is populated only when the client declared `tagSupport`, turning `reportsUnnecessary` into `Unnecessary` and `reportsDeprecated` into `Deprecated`.

Semantic tokens show the packing most clearly. `tsserver` sends three integers per token: absolute offset, length, bitset. LSP wants five: delta line, delta start, length, type index, modifier bits. `transformSpans` reads the bitset with a `modifierMask` that keeps the low eight bits, shifts the type out with `tokenTypeBitSet >> 8`, subtracts one because TypeScript counts token types from one, converts the offset through `document.positionAt`, and resets the start to the absolute character whenever the line changes. The legend it must match is fixed at twelve token types and six modifiers, copied from TypeScript's classifier with source links beside them.

## How Hover, Rename and Format Are Wired

`hover` opens the document, computes a verbosity level only when the client advertised `supportsHoverVerbosity` and TypeScript is at least 5.90, wraps the call in `interruptGetErr` so pending diagnostics are cancelled and re-queued around it, and issues `quickinfo` with that level. `displayString` becomes a fenced `typescript` block, `documentation` goes through `Previewer.addMarkdownDocumentation`, and the range comes from the returned span. With no open document the handler returns empty contents rather than an error.

Rename is two commands. `prepareRename` issues `rename` only to read `body.info`: when `canRename` is false it throws the localised message, otherwise it returns `triggerSpan` so the editor can pre-select the identifier. The real `rename` calls the same command, checks that `locs` is non-empty, and builds a `WorkspaceEdit` keyed by resource URI. Each edit is `prefixText` plus the new name plus `suffixText`, which is how renaming a shorthand property assignment produces `{ newName: oldName }` instead of breaking the literal.

Formatting goes through the file configuration manager first. `documentFormatting` refuses to continue when the document is not open, pushes the editor's options into a `configure` request, then sends `format` over the full range. Range formatting is identical except for the supplied range, and returns an empty array instead of throwing when the document is missing.

## Honest Limits

The workspace model is the first limit. `getWorkspaceFolders` returns a single-element array built from `workspaceRoot`, which comes from `rootUri` or the deprecated `rootPath`. Multi-root workspaces are not modelled; the client is expected to run one server per folder.

Two capabilities start as `false` and are upgraded later. `linkedEditingRangeProvider` becomes true only when the client declares support and TypeScript is at least 5.10, and call hierarchy is added at 3.80. Code lens providers are constructed only when the client asked for them during `initialize`.

Transport is fixed. `--stdio` is required, so there is no socket or named pipe without a wrapper.

Validation is not configurable in practice. `_validateJavaScript` and `_validateTypeScript` start true and are never reassigned, so `shouldValidate` always takes the same path.

Startup is brittle by design. When no usable installation exists and the workspace contains none, `initialize` throws and the process exits instead of degrading. When a workspace installation exists without `tsserver.js`, the message names each unusable folder and its version, then falls back with a warning. The client sees an initialization error, not a diagnostic.

The semantic token legend is fixed at twelve types. TypeScript's classifier knows more, and anything outside the twelve collapses into whichever index the packed bitset produces.

<script type="application/ld+json">
{
"@context": "https://schema.org",
"@type": "TechArticle",
"headline": "typescript-language-server Source Tour: How LSP Requests Reach tsserver",
"description": "Inside typescript-language-server: how a thin Node adapter turns LSP ranges, diagnostics and edits into tsserver commands, and returns them translated.",
"datePublished": "2026-12-30",
"dateModified": "2026-12-30",
"author": {"@type": "Person", "name": "PyShine"},
"publisher": {"@type": "Organization", "name": "PyShine"},
"keywords": "typescript-language-server, LSP, tsserver, language server protocol, TypeScript, semantic tokens, document sync, editor tooling, neovim, helix",
"image": "https://pyshine.com/assets/img/diagrams/typescript-language-server/typescript-language-server-typescript-language-server-overview-architecture.svg",
"mainEntityOfPage": "https://pyshine.com/typescript-language-server/",
"codeRepository": "https://github.com/typescript-language-server/typescript-language-server",
"programmingLanguage": "TypeScript"
}
</script>
