---
layout: post
title: "oauth2-proxy in the Source: How a Go Reverse Proxy Delegates Login to OIDC and Signs Its Own Session Cookie"
description: "A source tour of oauth2-proxy: the reverse proxy core, its three middleware chains, the OAuth state machine, AES cookie codecs and pluggable providers."
date: 2026-12-29
header-img: "img/post-bg.jpg"
permalink: /oauth2-proxy/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/oauth2-proxy/oauth2-proxy-oauth2-proxy-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Security]
keywords: oauth2-proxy, oidc, reverse proxy, session cookie, go, sso, csrf, identity
author: "PyShine"
---

Every internal dashboard and admin panel you expose past localhost eventually needs a login, and by the time you notice you have hand-rolled half an identity system: a session cookie here, a redirect there, a CSRF check copied from a blog post. Then a second app arrives and you copy it all again.

The better answer is one component in front of all of them. oauth2-proxy is a Go reverse proxy whose only job is to decide whether a request carries a valid session; if not, it walks the browser through an OIDC or OAuth2 dance at a provider you configure, hands back a signed cookie and gets out of the way.

This tour reads from `master`. The codebase is small — 788 tracked files, 238 of them Go — and most of the logic sits in one 1421-line file, [`oauthproxy.go`](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/oauthproxy.go). That concentration is the point: the parts that are easy to get wrong are isolated and testable.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/oauth2-proxy/oauth2-proxy-oauth2-proxy-overview-architecture.svg" alt="oauth2-proxy overview architecture" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The overview: config is validated at startup; the proxy combines a session store, a provider, an upstream handler and a trusted-IP set; the router applies the pre-auth chain to everything.</em></p>

Reading the overview from left to right:

- **Process entry.** [`main`, L45](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/main.go#L45) loads flags plus optional YAML, then validates before any listener opens.
- **One flat config struct.** [`OAuthProxy`, L87](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/oauthproxy.go#L87) is the runtime object; every field of it is tagged for both flags and YAML.
- **The outermost chain.** [`buildPreAuthChain`, L362](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/oauthproxy.go#L362) wraps every request before any auth logic.
- **The router.** [`buildServeMux`, L319](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/oauthproxy.go#L319) registers robots, the auth-only path, the proxy subrouter and a catch-all.
- **The session chain.** [`buildSessionChain`, L412](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/oauthproxy.go#L412) loads JWT bearer, htpasswd, then the stored session.
- **The callback.** [`OAuthCallback`, L900](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/oauthproxy.go#L900) decodes state, loads the CSRF cookie, redeems the code, checks the nonce, then saves.
- **The hot path.** [`Proxy`, L1078](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/oauthproxy.go#L1078) runs for everything else: serve upstream, start a login, or forbid.
- **The identity boundary.** [`Provider`, L22](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/providers/providers.go#L22) is an eight-method interface, so the core never imports a vendor SDK.
- **The storage boundary.** [`NewSessionStore`, L13](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/sessions/session_store.go#L13) is a two-case factory: cookie or Redis, indistinguishable downstream.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/oauth2-proxy/oauth2-proxy-oauth2-proxy-architecture.svg" alt="oauth2-proxy detail architecture" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: options and validation, server and router, the sign-in state machine with its CSRF codec, the session layer with ticket and lock machinery, and upstream handling.</em></p>

## The Three Chains That Guard Every Request

Request handling is composed, not branched: three `alice.Chain` values are applied at three scopes.

The coarsest, [`buildPreAuthChain`, L362](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/oauthproxy.go#L362), begins with `middleware.NewScope`, which attaches a mutable per-request scope; later middleware reads the session and the trusted-proxy verdict from it instead of threading arguments. Forced HTTPS appends a redirect that knows the secure port. Health checks are ordered conditionally: with ping logging silenced they are appended before the request logger so probes never reach it. Metrics go last.

The middle layer is the router hook in [`buildServeMux`, L319](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/oauthproxy.go#L319): `r.Use(p.preAuthChain.Then)` on a mux built with `UseEncodedPath()`, which stops `/%2F/`-style paths being normalised away before the upstream sees them. The auth-only endpoint is registered directly on the router and everything else in a subrouter that adds no-cache headers — a split that lets nginx cache a 202 without caching login pages.

The innermost chain, [`buildSessionChain`, L412](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/oauthproxy.go#L412), orders loaders deliberately: JWT bearer first so a token beats a stale htpasswd entry, htpasswd second, and the stored session always last at line 433, receiving `RefreshSession` and `ValidateSession` callbacks so a provider can veto or renew a session it never stored.

A request that should be anonymous can skip this without losing headers: `IsAllowedRequest` is checked inside `getAuthenticatedSession` after the session loads. Exemptions are compiled once by `buildRoutesAllowlist`, which supports `METHOD=regex` and a negated `!=` variant.

## From Login Click to Signed Cookie: Build Facts From the Tree

It starts in [`doOAuthStart`, L840](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/oauthproxy.go#L840). With PKCE configured, it mints a verifier via `GenerateCodeVerifierString(96)` — 96 random bytes, base64url without padding — and derives the challenge. Then [`NewCSRF`, L56](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/cookies/csrf.go#L56) creates two independent 32-byte values, an OAuth state and an OIDC nonce. For per-request CSRF cookies the name is the cookie name plus eight characters of SHA-256 of the state, a limit fixed by [`csrfStateLength`, L53](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/cookies/csrf.go#L53) — set to 9, sliced as `[0:csrfStateLength-1]` — so the value stays a legal cookie-name fragment.

The originating page must survive the IdP round trip, so [`encodeState`, L1319](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/oauthproxy.go#L1319) joins nonce and redirect with a colon and optionally base64url-encodes it; the decoder splits on the first colon only, which is why the redirect may contain colons.

Coming back, [`OAuthCallback`, L900](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/oauthproxy.go#L900) enforces order: reject any `error` with a 403, decode state, recompute the cookie name, load the CSRF cookie, then redeem with the stored verifier. The nonce is compared after the session is built but before it is persisted, and the CSRF cookie is cleared first so a failure cannot be replayed. The redirect is re-validated against the whitelist at line 983 — the same validator that sanitised it on the way out, run again because the value has been outside the process since.

The cookie body is a stack. [`EncodeSessionState`, L185](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/apis/sessions/session_state.go#L185) marshals to MessagePack, optionally compresses with LZ4, then encrypts. Cookie mode uses AES-CFB from [`NewCookieSessionStore`, L164](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/sessions/cookie/session_store.go#L164) over `encryption.SecretBytes`, which base64-decodes the secret and accepts it only when the result is exactly 16, 24 or 32 bytes; otherwise the raw string is used, so a misleading `--cookie-secret` silently changes key length rather than failing. Over the ciphertext sits an HMAC envelope from [`SignedValue`, L75](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/encryption/utils.go#L75): base64 value, unix timestamp, and HMAC-SHA256 over the cookie name and both parts. [`Validate`, L45](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/encryption/utils.go#L45) accepts at most three parts, compares with `hmac.Equal`, and rejects timestamps older than the window or more than five minutes ahead.

Past 4000 bytes — under the 4096 browser limit on purpose — [`splitCookie`, L184](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/sessions/cookie/session_store.go#L184) chops the value across numbered cookies and warns you to move to server-side storage.

Redis mode replaces both layers. [`newTicket`, L48](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/sessions/persistence/ticket.go#L48) generates 16 random bytes for the key and 16 for a per-session secret, so the cookie only carries a pointer; the encoding is `v2.` plus base64url of both halves, and the decoder still understands the older two-part form. The blob is AES-GCM encrypted under that per-session secret ([L266](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/sessions/persistence/ticket.go#L266)), which is the real argument for Redis mode: rotating `--cookie-secret` no longer invalidates every session at once.

## Providers Are An Interface, Not A Plugin Framework

No plugin loading, no registry, no reflection. [`Provider`, L22](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/providers/providers.go#L22) has eight methods — `Data`, `GetLoginURL`, `Redeem`, `EnrichSession`, `Authorize`, `ValidateSession`, `RefreshSession`, `CreateSessionFromToken` — and [`NewProvider`, L35](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/providers/providers.go#L35) is a switch over seventeen type constants, from `adfs` and `azure` through `keycloak-oidc` and `oidc` to `sourcehut`.

OIDC is layered, not special-cased. `newProviderDataFromConfig` asks `providerRequiresOIDCProviderVerifier` whether a type needs a JWT verifier; for the seven that do, discovery runs at startup and overwrites the configured login, redeem, profile and JWKS URLs with discovered endpoints, so a Keycloak deployment can specify almost nothing. PKCE stays opt-in on purpose: the code refuses to auto-enable it even when discovery advertises support.

Verification is where the edges are. [`verifyAudience`, L68](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/providers/oidc/verifier.go#L68) walks a configurable list of claim names, handles `aud` as a string or a list, and accepts if any value matches; signature, issuer and expiry are left to the upstream `oidc` library. `ValidateSession` adds what the library cannot know: the stored nonce must hash-match the session nonce.

One limit is visible in `NewOAuthProxy`: `providers.NewProvider(opts.Providers[0])` at [L141](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/oauthproxy.go#L141), plus a single `provider` field.

## Sitting In Front Of ingress-nginx, Traefik and Redis

Because `AuthOnly` answers 202 for a session and 401 otherwise, an [ingress-nginx](/ingress-nginx/) `auth_request` or a [Traefik](/traefik/) ForwardAuth middleware can ask a yes-or-no question per request without proxying bodies. Identity then reaches the app as headers, with defaults built in [`getPassUserHeaders`, L309](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/apis/options/legacy_options.go#L309): `X-Forwarded-User` from the email claim, plus groups and, with `--set-xauthrequest`, the `X-Auth-Request-*` family. Injection is real middleware — [`NewRequestHeaderInjector`, L15](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/middleware/headers.go#L15) strips any inbound header of the same name first, which is what stops a client forging `X-Forwarded-User`.

Proxying is a registry. [`sortByPathLongest`, L166](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/upstream/proxy.go#L166) sets precedence: longest path first, with rewrite targets beating non-rewriting entries at equal length. Each upstream becomes a static response, a file server, or an [`httpUpstreamProxy`, L45](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/upstream/http.go#L45) wrapping `httputil.ReverseProxy`; the latter checks for `Connection: upgrade` at [L95](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/upstream/http.go#L95) and routes to a websocket proxy.

For server-side sessions, `--session-store-type=redis` targets a [Redis](/redis/) instance; [`NewRedisClient`, L84](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/sessions/redis/redis_store.go#L84) picks between sentinel, cluster and standalone builders behind one interface. Refresh concurrency uses a distributed lock: [`Obtain`, L34](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/sessions/redis/lock.go#L34) wraps `redislock`, and the loader gives it 5 seconds to acquire, holds it for 2, and retries every 10 milliseconds — constants at [L22](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/middleware/stored_session.go#L22) that TODOs admit are not configurable. A refresh happens only when [`needsRefresh`, L244](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/middleware/stored_session.go#L244) sees the age exceed the period.

Client identity is the last piece. [`ip.NetSet`, L18](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/ip/net_set.go#L18) does not scan a CIDR list: it buckets networks by mask length and masks the address into a map probe. Forwarded headers are consulted only when the request scope says the peer is trusted.

## Honest Limits

- **The cookie is a bearer token.** Anyone who copies it is the user until expiry, default 168 hours ([`options.Cookie`, L13](https://github.com/oauth2-proxy/oauth2-proxy/blob/master/pkg/apis/options/cookie.go#L13)). No per-request proof of possession.
- **Cookie mode has a hard ceiling.** Past 4000 bytes the session is split across cookies and the log complains; Redis is the honest fix.
- **One provider per process.** Only `opts.Providers[0]` is consulted, so two identity providers needs a broker or two deployments.
- **Trusted headers are a footgun.** Forwarded headers are believed only from trusted proxies, but `--reverse-proxy` with a wrong range silently makes `X-Forwarded-User` spoofable.
- **Authorization is coarse.** Email, domain, group and allow-list checks only; per-resource decisions belong in your app.
- **The alpha YAML config is unstable by declaration.** The flag help warns it may change between minor releases.

Read against the diagrams, the design is legible for security code: one struct, three chains, two stores, one interface. The patterns worth borrowing are the colon-split state encoding, the two-random-value CSRF binding, and the per-session ticket that keeps a secret rotation from logging everyone out.

<script type="application/ld+json">
{"@context":"https://schema.org","@type":"TechArticle","name":"oauth2-proxy in the Source: How a Go Reverse Proxy Delegates Login to OIDC and Signs Its Own Session Cookie","description":"A source tour of oauth2-proxy: the reverse proxy core, its three middleware chains, the OAuth state machine, AES cookie codecs and pluggable providers.","datePublished":"2026-12-29","author":"PyShine","keywords":"oauth2-proxy, oidc, reverse proxy, session cookie, go, sso, csrf, identity","url":"https://pyshine.com/oauth2-proxy/"}
</script>
