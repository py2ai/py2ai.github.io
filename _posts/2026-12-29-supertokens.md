---
layout: post
title: "SuperTokens Core Internals: Rotating Refresh Tokens, Theft Detection and a Storage SPI"
description: "Inside supertokens-core: one Tomcat servlet, 151 routes, encrypted rotating refresh tokens, hash-chain theft detection, and a 25-interface storage SPI."
date: 2026-12-29
header-img: "img/post-bg.jpg"
permalink: /supertokens/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/supertokens/supertokens-supertokens-overview-architecture.svg
tags: [Java, Security, Open Source]
categories: [Security]
keywords: supertokens, refresh token rotation, token theft detection, session management, jwt, java auth server, multitenancy, storage plugin
author: "PyShine"
---

Every team that ships a login form inherits a second product nobody asked for: the token lifecycle. Access tokens expire, refresh tokens get replayed, someone asks why a stolen cookie still works three days later, and the answer is that rotation was on the roadmap. Owning that means owning clock skew, key rotation, reuse detection, per-tenant limits and a schema that survives all of it.

SuperTokens Core is the Java service behind the SuperTokens SDKs, and it is one of the few open-source auth servers where those mechanics are readable in a single tree. It is not a library you embed. It is a process that answers calls like `/recipe/session/refresh`, stores session rows, signs JWTs and deletes expired state on a timer.

This tour follows the `master` tree, not the documentation. Some assumptions turned out wrong, and the corrections are the useful part: one Gradle module with a zero-byte `settings.gradle`, database backends in other repositories, and no general per-API rate limiter anywhere in the code.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/supertokens/supertokens-supertokens-overview-architecture.svg" alt="SuperTokens Core overview: process entry, HTTP surface, session tokens, identity recipes, storage SPI and tenant config" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Main loads plugin jars before anything else, the webserver registers routes into one router servlet, and every session operation ends in the storage layer or in a per-tenant config object.</em></p>

Reading the overview from left to right:

- [Main, L168](https://github.com/supertokens/supertokens-core/blob/master/src/main/java/io/supertokens/Main.java#L168) calls `loadStorageUCL` on the `plugin/` folder, so the backend is chosen before config is read.
- [Webserver, L324](https://github.com/supertokens/supertokens-core/blob/master/src/main/java/io/supertokens/webserver/Webserver.java#L324) is `setupRoutes()`, a flat list of constructors that imports every endpoint into the router.
- [PathRouter, L118](https://github.com/supertokens/supertokens-core/blob/master/src/main/java/io/supertokens/webserver/PathRouter.java#L118) refuses two APIs with the same path at registration time.
- [WebserverAPI, L622](https://github.com/supertokens/supertokens-core/blob/master/src/main/java/io/supertokens/webserver/WebserverAPI.java#L622) is `serviceRequest`: tenant, IP filter, API key, in-flight cap and compatibility gate, all before any handler body.
- [ConcurrencyLimiter, L105](https://github.com/supertokens/supertokens-core/blob/master/src/main/java/io/supertokens/webserver/ConcurrencyLimiter.java#L105) is `tryAcquire`, a two-counter check that decides whether a request becomes a 429.
- [Session, L982](https://github.com/supertokens/supertokens-core/blob/master/src/main/java/io/supertokens/session/Session.java#L982) is `refreshSessionHelper`, where a presented refresh token is compared against stored hashes in one audited transaction.
- [RefreshToken, L104](https://github.com/supertokens/supertokens-core/blob/master/src/main/java/io/supertokens/session/refreshToken/RefreshToken.java#L104) mints the encrypted envelope that later becomes a database hash.
- [AccessToken, L266](https://github.com/supertokens/supertokens-core/blob/master/src/main/java/io/supertokens/session/accessToken/AccessToken.java#L266) mints the RS256 JWT that the verify endpoint trusts.
- [StorageLayer, L120](https://github.com/supertokens/supertokens-core/blob/master/src/main/java/io/supertokens/storageLayer/StorageLayer.java#L120) is the `ServiceLoader` call that turns plugin jars into storage.

## One servlet, 151 routes, and a tenant lookup before authentication

The surface looks large outside and is small inside. There are 159 Java files under `webserver/api`, and `setupRoutes()` makes 151 `addAPI` calls, but only one servlet is mounted: the router. The servlet and its mapping are added in two adjacent lines, so every endpoint shares one filter chain and one thread pool.

That pool explains the admission code. `serviceRequest` reads the `Host` header into a tenant identifier without verifying it, applies the IP filter, checks the API key, then reaches the concurrency cap. The cap is off by default: `max_concurrent_requests_per_cud` is `0`, treated as unlimited. When set, it binds only while process-wide in-flight requests exceed a threshold built from the base pool size minus a 25 percent reserve, so one tenant can neither take the pool down while the service is idle nor exceed its cap under pressure. Rejections are a 429 with `Retry-After: 1`.

The subtle part is what is not charged to a tenant. Requests that never proved they belong to an existing app, including probes and unknown hosts, increment the global counter only, because `Host` is attacker-controlled and charging unauthenticated traffic would let anyone exhaust someone else's quota.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/supertokens/supertokens-supertokens-architecture.svg" alt="SuperTokens Core detail graph: routes, session core, token material, identity recipes, storage SPI and background tasks" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Session endpoints fan into one session core that owns both token types and writes through the storage SPI; identity recipes reach it only after a user exists.</em></p>

## The refresh token is an encrypted envelope, not a JWT

Access tokens are ordinary RS256 JWTs with a `version` header claim. Refresh tokens are the opposite: opaque, encrypted, and meaningful only to this server.

The format is stated in a comment beside the parser and implemented literally. A token has three dot-separated parts: an AES-encrypted JSON payload, a nonce, and a version suffix. The nonce is the SHA-256 of a random UUID and is duplicated inside the payload, so a tampered suffix fails an equality check after decryption. The payload is a struct, not a map: session handle, user id, the parent token's hash, nonce, optional anti-CSRF token, optional tenant id.

The suffix is a three-member version enum, and that explains otherwise strange code. Old tokens keep parsing because the parser dispatches on the suffix instead of a schema, and the legacy signer keeps two precomputed base64 headers so verifying older tokens is a string comparison.

Minting an access token carries the sharper decision. Validity comes from an explicit expiry, a per-mint override in newer compatibility versions, or the tenant default of 3600 seconds. When jitter applies, validity is multiplied by a subtract-only factor built from a uniform random number and the configured jitter, 0.05 by default and capped at 0.25. Subtracting only is not cosmetic: how fast a revocation takes effect and how long key overlap must last are both upper bounds that adding jitter would silently break.

Verification has the same shape. If the token carries a key id, that key is looked up directly; otherwise every cached key is swept and the first that verifies wins. When nothing verifies, the cache refreshes once and the whole function retries, so a key rotated mid-flight does not log everyone out.

## From one Host header to one session_info row

This is a trace, not a summary: a client posts a refresh token and one row changes. Every number comes from the tree.

1. The router matches the path, and `RefreshSessionAPI` calls `Session.refreshSession`, ending in `refreshSessionHelper`.
2. The SQL branch starts an audited transaction, reloads the session row, and rejects missing or expired sessions before touching hashes.
3. The presented token is hashed twice with SHA-256. Only the double hash is compared and stored; plaintext never reaches the database.
4. The table has twelve columns, among them `refresh_token_hash_2`, `prev_refresh_token_hash_2` and `refresh_token_rotated_at`. The key is the tenant-scoped handle, the tenant pair is a cascading foreign key, and there are indexes on expiry and on user id plus app id.
5. Reads take a named lock keyed by app, tenant, handle and table, so concurrent refreshes of one session serialize. It is two queries rather than one locked join, because PostgreSQL will not accept that join with a row lock.
6. Presented equals current, or is an un-promoted child from an older client: rotate, write the new double hash, record the presented hash as previous with a timestamp.
7. Presented equals the previous hash inside the grace window: re-rotate from the same root without moving the previous hash, so retries keep working. The default window is 30 seconds, capped at 300.
8. Anything else is reuse, and the session is revoked.

The build facts are equally concrete. There is no `pom.xml` and no Gradle wrapper, and `settings.gradle` is zero bytes. The build is a single module with `version = "12.6.0"`, a Java 21 toolchain, and a compile-only dependency on a `:supertokens-plugin-interface` project outside this checkout; the release script calls the wrapper one directory up and addresses it as `:$prefix-core:build`. Under `src/main/java` there are 397 Java files across 35 packages, the built-in SQL class is 4601 lines with 326 overrides, and 26 query files issue 53 table-creation statements. Expired sessions are swept every twelve hours.

## Anti-theft is a hash chain, and a config flag only changes the label

Reuse detection is not a heuristic. When a token is minted, the hash of the token being replaced is embedded in the new payload, and the row keeps the previous hash too. Verification therefore has two ways to recognise a stale token: the payload's parent hash against the stored hash, or a legacy parent field compared after hashing. A token that is neither current, nor previous inside the grace window, nor a recognised child is proof that two copies exist.

What happens next is where implementations diverge into opinion, and SuperTokens exposes the opinion as configuration. Reuse is classified into three subtypes: a recently rotated previous token used after the window, an orphaned branch displaced by a grace re-rotation, or a stale lineage that cannot be tied to the chain. Stale lineage is always reported as theft; the other two follow `recent_token_reuse_behaviour`, defaulting to `TOKEN_THEFT` and optionally `UNAUTHORISED`. The session is revoked either way, so the flag changes the report, not the enforcement.

The response shape is deliberate too. `RefreshSessionAPI` returns HTTP 200 with status `TOKEN_THEFT_DETECTED` and the session handle, because the SDK must separate "your credentials leaked" from "your token expired" without parsing error codes. Newer versions add a subtype so an app can answer a benign double submit differently from a stale chain. Anti-CSRF follows the same philosophy: the value is only embedded when asked for, and verification fails closed if it is missing while the check is on.

## Storage is an SPI, not a driver list, and identity is layered on top

The plugin story is smaller than the marketing suggests and mechanically clearer. `StorageLayer` loads every jar in `plugin/` into a URL class loader, asks `ServiceLoader` for `Storage` implementations, and quits if it finds two. With none, it falls back to [SQLite](/sqlite/) backed by a full SQL implementation declaring 25 storage interfaces: sessions, auth recipes, multitenancy, OAuth, WebAuthN, SAML, TOTP, roles, id mapping and the activity log. The interface bundle is pinned separately at compatibility level 11.4.

That structure explains why the database plugins are elsewhere. Their code is not vendored; the root build mentions a PostgreSQL plugin only for test fixtures, guarded by a lookup so a checkout without it still builds. The [Postgres](/postgres/) and [MySQL](/mysql-server/) DDL lives in separate trees.

Identity sits above storage in `AuthRecipe`. Every login method is a recipe user, and a primary user is the group that survives when a method is unlinked; group presence is computed inside the transaction so audit events see the same truth as the writes. Pagination is capped at 500 rows, which is why listing endpoints return a token rather than an offset. Hashing is intentionally boring: Argon2id with a 16-byte salt and 32-byte hash, bounded queues sized from config so a login storm cannot spawn unbounded native threads, plus a bcrypt path for imported hashes.

## Honest Limits

The most surprising gap is rate limiting. A token bucket exists, five tokens refilled one per interval, but it guards only the hello and not-found endpoints. There is no general per-API limiter; the concurrency cap is in-flight admission control, not a request quota, and it is disabled by default. Throttling sign-in is your job.

The build is less self-contained than the listing suggests. No wrapper, no Maven and an empty settings file mean the repository cannot be built alone: it expects a plugin interface checkout and a root project beside it. That is fine for maintainers and awkward for anyone cloning one repository expecting a working build.

Compatibility branching is heavy. Session code keeps separate paths for older and newer compatibility versions, including a legacy rotation path preserved byte-identical and a promotion case that retries only after its transaction releases its connection. It is correct and not friendly; reading it means tracking which client version gates which branch.

Finally, the service is a dependency, not a library. Each SDK reimplements the client half of the contract, so a behaviour change here must be mirrored in several languages, and the theft response shape is part of that contract. The tree rewards reading because it is the source of truth, but it is not a place to learn clean architecture: it is what production auth code looks like after years of compatibility guarantees.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "SuperTokens Core Internals: Rotating Refresh Tokens, Theft Detection and a Storage SPI",
  "description": "A source tour of supertokens-core: one Tomcat servlet, 151 routes, encrypted rotating refresh tokens, hash-chain theft detection, and a 25-interface storage SPI.",
  "datePublished": "2026-12-29",
  "dateModified": "2026-12-29",
  "author": {
    "@type": "Person",
    "name": "PyShine"
  },
  "publisher": {
    "@type": "Organization",
    "name": "PyShine"
  },
  "mainEntityOfPage": {
    "@type": "WebPage",
    "@id": "https://pyshine.com/supertokens/"
  },
  "about": [
    {
      "@type": "SoftwareApplication",
      "name": "SuperTokens Core",
      "applicationCategory": "Security",
      "operatingSystem": "Cross-platform"
    }
  ]
}
</script>
