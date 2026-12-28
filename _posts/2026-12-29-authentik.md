---
layout: post
title: "authentik Source Code Tour: How the Login Flow, Policy Engine and Outposts Really Work"
description: "A code-level tour of authentik 2027.2: 84 Django apps, the flow planner's flat stage plans, forked policy evaluation and the Rust proxy outpost."
date: 2026-12-29
header-img: "img/post-bg.jpg"
permalink: /authentik/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/authentik/goauthentik-authentik-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Security]
keywords: authentik, authentik architecture, authentik flow planner, policy engine, expression policy, blueprints, proxy outpost, identity provider
author: "PyShine"
---

You install authentik for one afternoon of single sign-on work. Six months later the login flow is a page you are afraid to touch: a stage was reordered, an expression policy returns a dictionary where a boolean was expected, and every user sees "This link is invalid or has expired. Please request a new one." Nothing in the console says which binding produced that.

The second surprise is the proxy. Your dashboard behind a proxy provider answers 200 for one hostname and redirect-loops on another, and the deciding difference is a cookie domain written with a leading dot. That rule lives in a Rust match block, in a file that was Go two releases ago.

authentik is not small: at 2027.2.0-rc1 the tree holds 2269 Python files under authentik/, 84 installed apps, 22 stage packages, 47 blueprint files, 101 Go files under internal/ and 40 Rust files under src/. The part that decides whether a human gets in is a handful of classes you can read in one evening.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/authentik/goauthentik-authentik-overview-architecture.svg" alt="authentik overview diagram: Django app registry, flow executor, flow planner, policy engine, expression evaluator, blueprint importer and the Go and Rust outposts" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>One login, left to right: a provider or a direct link starts a flow, the executor asks the planner for a flat stage list, the planner consults the policy engine (which may exec an expression), stages validate challenges, and outposts pull their configuration from the same core.</em></p>

Reading the overview from left to right:

- [settings.py, L58](https://github.com/goauthentik/authentik/blob/main/authentik/root/settings.py#L58) opens INSTALLED_APPS: 84 entries to L141, 61 of them authentik packages.
- [FlowExecutorView, L104](https://github.com/goauthentik/authentik/blob/main/authentik/flows/views/executor.py#L104) keeps the active plan in the session under `authentik/flows/plan` (L71) and advances one stage per request.
- [FlowPlanner, L187](https://github.com/goauthentik/authentik/blob/main/authentik/flows/planner.py#L187) turns bindings into a plan; plan() at L257 checks the flow's own policies first.
- [FlowPlan, L67](https://github.com/goauthentik/authentik/blob/main/authentik/flows/planner.py#L67) is a slots dataclass of three parallel lists — bindings, context, markers — walked by next() at L95.
- [PolicyEngine, L253](https://github.com/goauthentik/authentik/blob/main/authentik/policies/engine.py#L253) evaluates one user against one object; FilterPolicyEngine (L367) and ListPolicyEngine (L607) reuse its logic.
- [BaseEvaluator, L58](https://github.com/goauthentik/authentik/blob/main/authentik/lib/expression/evaluator.py#L58) wraps admin code into a function and runs it with 20 whitelisted globals (L73 to L94).
- [Importer, L125](https://github.com/goauthentik/authentik/blob/main/authentik/blueprints/v1/importer.py#L125) applies a YAML blueprint inside one transaction, so one bad entry reverts the file.
- [APIController, L42](https://github.com/goauthentik/authentik/blob/main/internal/outpost/ak/api.go#L42) is the Go runtime shared by the LDAP, RAC and RADIUS outposts: REST client, websocket, refresh loop.
- [ProxyOutpost, L54](https://github.com/goauthentik/authentik/blob/main/src/outpost/proxy/mod.rs#L54) is the Rust proxy outpost, holding its routing table in an ArcSwap map replaced on refresh.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/authentik/goauthentik-authentik-architecture.svg" alt="authentik detail diagram: flow executor and stages, policy binding processes, expression runtime, blueprint import tasks, and the Go and Rust outpost internals" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail graph: how executor, planner and markers cooperate per request, which classes own a policy verdict, how the blueprint watcher decides a file changed, and where the Go control plane ends and the Rust proxy begins.</em></p>

## The tree in numbers

authentik is an ordinary [Django](/django/) project in unusual packaging. django==5.2.20 is pinned, requires-python is exactly 3.15, and hot modules already use the new `lazy from` import form. Models are spread over 81 models.py files with 599 migrations, and the app list is one block: 84 installed apps, 61 of them authentik packages.

The layout explains the product. authentik/core holds User, Group and the root URLConf; authentik/flows holds the planner and stage base classes; authentik/stages holds 22 packages, one per draggable step; authentik/policies holds the engine plus seven policy types; authentik/providers holds seven provider apps, authentik/sources seven more. Nothing is a plugin loaded at runtime, which is why upgrades are migration exercises.

The newest parts break that story. src/main.rs exposes eleven subcommands, from allinone to proxy (L32), and the core modes call pyo3::Python::initialize() at L112. The Rust server binds a unix socket named `authentik-gunicorn.sock` (src/server/mod.rs L378), serves HTTP and HTTPS with axum in front of it, and starts the embedded proxy outpost once gunicorn is ready (L411 to L429).

## From a login request to a flat stage plan

A Flow is a row with a slug, a designation and an authentication requirement. Stages never call each other; FlowStageBinding rows connect them with `order`, `evaluate_on_plan`, `re_evaluate_policies` and a policy engine mode. The planner reads those rows with `order_by("order", "pk")` (planner.py L340) so equal orders resolve deterministically.

plan() at L257 normalizes context (including a pending user, when a previous stage identified someone), runs a PolicyEngine against the flow itself, then looks for a cached plan under the key built at L58: the prefix `goauthentik.io/flows/planner/`, the flow primary key and, if known, the user primary key. The timeout is `cache.timeout_flows`, 300 seconds in authentik/lib/default.yml. Stage configuration flows always plan fresh (L291).

_build_plan() at L314 loads every binding, then all referenced stages with `select_subclasses()` (L346) — a base Stage row cannot render a challenge, the concrete subclass can. Policies run at plan time only when `evaluate_on_plan` is set; otherwise a marker decides later. authentik/flows/markers.py ships StageMarker and ReevaluateMarker, the second re-checking policies at execution time. An empty plan raises EmptyFlowException (L311).

Execution is one stage per request. FlowPlan.next() at L95 asks the marker to `process()` the binding; a marker that returns nothing removes the binding and recurses (L112), which is why a skipped stage needs no redirect. When a stage succeeds, stage_ok() writes the mutated plan back into the session — which is why a flow survives a refresh, a second tab and a redirect to an external source.

## Every policy binding runs in a forked process

PolicyEngine.build() (engine.py L319) splits bindings into static ones (user or group, no policy object) and dynamic ones (a real Policy subclass). Static bindings are cheap: compute_static_bindings() at L277 does one group lookup, honours `negate` and expiry, and counts matches. Dynamic bindings go through _evaluate_dynamic_bindings() at L161, and that method is the design.

For each uncached dynamic binding it creates a `Pipe(False)` pair (L188) and a PolicyProcess (authentik/policies/process.py L59), which subclasses the process class of `multiprocessing.get_context("fork")` (process.py L21). User-written Python must not hang or crash a request thread, so it runs in a child; the parent reads a PolicyResult back over the pipe and joins with the binding's own `timeout` (L201). _combine_results() at L233 then applies the mode: MODE_ALL needs every effective result to pass, MODE_ANY needs one, and dry-run results are logged as events without counting toward enforcement.

Caching is per binding, per user, per session. cache_key() (process.py L49) joins the policy binding uuid, the session key and the user primary key under `cache.timeout_policies` (300 seconds). That explains both "my policy edit did nothing yet" and the cache clear button. It also explains FilterPolicyEngine: evaluating N policies for one user is fine, evaluating one policy for 5000 users is not, so it prefetches verdicts with one `cache.get_many()`.

## Expressions are wrapped functions with twenty globals

wrap_expression() at L338 indents your snippet into a `def handler(...)` body (L344) and appends `result = handler(...)` (L346). The argument list comes from the evaluation context keys, sanitized by the regex at L44 so dots and dashes become identifiers. Compiled code objects sit behind an lru_cache of 512 entries (L52), so a policy on every login compiles once.

The globals dictionary at L73 is the whole API surface, 20 names. The important ones: `ak_call_policy` runs another policy by name and returns its PolicyResult; `ak_create_event` writes an audit event seeded from the context; `ak_create_jwt` mints an access token for an OAuth2 provider; `ak_send_email` queues mail through the email stage; `ak_user_by` and `ak_is_group_member` hit the ORM; `ip_address`, `ip_network`, `regex_match` and `resolve_dns` cover gateway-style checks. DNS helpers use a TLRUCache of 32 entries with a 180 second TTL (L97).

`exec()` at L372 runs the compiled code with those globals and the sanitized context as locals; the code says outright that this is potentially bad and why it is accepted: only admins can edit policies, and the variable surface is bounded. The reward is flexibility without shipping a Python package. The cost is a footgun: an exception inside the expression is re-raised with the traceback trimmed to one frame, so the admin sees their own failure and nothing else.

## Blueprints and the runtimes that consume them

The shipped configuration is itself a blueprint set: 47 files under blueprints/, of which 15 are flow definitions in default/ and 11 are system blueprints for OAuth2, SAML, SCIM, LDAP, RAC and proxy providers.

What matters is change detection. authentik/blueprints/v1/tasks.py starts a watchdog Observer on the blueprints directory (L61 to L65); on modification it finds BlueprintInstance rows by relative path (L103). blueprints_find() at L119 walks `**/*.yaml`, skips hidden paths and any file whose `version` is not 1 (L139), and hashes content. check_blueprint_v1_file() at L161 queues the dramatiq actor only when `last_applied_hash` differs (L183), and apply_blueprint() at L189 re-reads, validates and applies. GitOps for an identity provider, with no controller to deploy.

The importer is defensive. Importer.apply() opens `atomic()` (L378) and calls _apply_models() at L387, which walks entries in order, resolves each `app_label.model` through the serializer registry (L393), validates through a DRF serializer, maps `!KeyOf` identifiers between entries and stamps `_state` on each one. A failure rolls back the whole file, so a blueprint can never leave a stage pointing at a flow that does not exist.

Outposts consume the result from the other side. The Go runtime in internal/outpost/ak is shared by the LDAP, RAC and RADIUS outposts: APIController holds a generated client against `/api/v3` (L107), authenticates with a bearer token, and speaks TCP or a unix socket (L73). At boot it retries the outpost lookup every 3 seconds (L39) with unlimited attempts (L134), keeps a websocket open for events such as session-end, and runs a ticker (periodical.go L12) to expire flow caches. The LDAP outpost builds one ProviderInstance per provider with `ou=users`, `ou=groups` and `ou=virtual-groups` DNs (refresh.go L46 to L48), pages the API 100 at a time, and lets each provider pick cached or direct search and bind. In cached mode a MemorySearcher keeps an immutable snapshot behind an `atomic.Pointer` (memory.go L42) and keeps it when a refresh fails (L78).

The proxy outpost is the one that moved to Rust. refresh() loads the assigned providers (page size 100, proxy/mod.rs L136), builds an Application per external host and swaps the map with `ArcSwap::store` (L184) so in-flight requests keep a coherent view. Host lookup at L227 tries an exact match, then a longest cookie-domain suffix match for forward-domain providers: trim the leading dot, compare lengths, keep the longest. TLS resolves per SNI from the same map (L216). Requests carrying the `X-authentik-auth-callback` or `X-authentik-logout` query signature become callbacks or sign-outs (handlers/mod.rs L50, constants at oauth.rs L9 and L10); everything else is forwarded upstream. Sessions live in a SessionStore enum with filesystem and Postgres backends (session/mod.rs L25), and token.rs verifies HS256 with the client secret, RS256 through jsonwebtoken, and ML-DSA-44, ML-DSA-65 and ML-DSA-87 through aws-lc-rs (L82 to L89) with the same 60 second leeway as the classical path (L22). Put [Traefik](/traefik/) or [Envoy](/envoy/) in front and remember: the outpost issues the cookies, not your gateway.

## Honest Limits

- Line numbers refer to the 2027.2.0-rc1 tree and will drift; treat them as landmarks, not a stable API.
- The Rust proxy is newer than the rest of the codebase, so two idioms coexist and docs lag the code in places.
- Policy evaluation forks a process per uncached binding. That isolation is deliberate and makes a chatty expression on a busy login endpoint cost real time.
- Expressions are executed code with 20 globals. The whitelist is the boundary, not a sandbox: anything reachable from a whitelisted function is reachable from the policy.
- Blueprint application is ordered but not dependency-resolved; entries that reference each other need `!KeyOf`, and one failure takes the file down.
- The web UI, SAML and SCIM provider internals and the enterprise apps are separate subsystems, not covered here.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "authentik Source Code Tour: How the Login Flow, Policy Engine and Outposts Really Work",
  "description": "A code-level tour of authentik: 84 Django apps, the flow planner's flat stage plans, forked policy evaluation and the Rust proxy outpost.",
  "datePublished": "2026-12-29",
  "dateModified": "2026-12-29",
  "author": { "@type": "Person", "name": "PyShine" },
  "publisher": { "@type": "Organization", "name": "PyShine" },
  "keywords": "authentik, flow planner, policy engine, expression policy, blueprints, proxy outpost, identity provider",
  "mainEntityOfPage": "https://pyshine.com/authentik/"
}
</script>
