---
layout: post
title: "Crawlee for Python Internals: BasicCrawler, BeautifulSoupCrawler and the Request Queue"
description: "A source-level tour of Crawlee for Python: the BasicCrawler loop, BeautifulSoupCrawler stages, request queue batching, autoscaling and session rotation."
date: 2026-12-20
header-img: "img/post-bg.jpg"
permalink: /crawlee-python/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/crawlee-python/apify-crawlee-python-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Web Scraping]
keywords: crawlee python, web scraping python, beautifulsoup crawler, request queue, autoscaling, session pool, apify crawlee, python scraper internals
author: "PyShine"
---

Most scraping code starts as twenty lines and ends as a second job. The first version is a for loop, a requests call, and a list of dictionaries. Then the site returns 429 after two hundred pages, so you add sleeps. Then a proxy dies mid-crawl and you add a retry counter. Then you discover half the run finished and nobody knows which URLs were already visited, so you write a JSON file of finished links and hope two workers never touch it at once. By the time the scraper is reliable you have rebuilt a queue, a scheduler, a cookie jar and a statistics layer, none of them tested.

Crawlee for Python owns that boring half. Apify's Python port ships version 1.11.9 on `master`, requires Python 3.10 or newer, and keeps its core dependency list to twelve packages; BeautifulSoup, Parsel and Playwright arrive only as extras. Under `src/crawlee` there are 209 modules, and the `tests` tree adds 127 more, which is the right ratio for infrastructure you would rather borrow than write. The interesting part is not the friendly API but the machinery under it: a shallow crawler hierarchy, a request frontier that deduplicates and batches, and a concurrency governor that watches four system signals instead of guessing.

This tour reads the code on `master`. Every symbol below was checked against the checked-out tree, line numbers included, so you can open the files and follow along.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/crawlee-python/apify-crawlee-python-overview-architecture.svg" alt="Crawlee for Python overview: BasicCrawler connecting to Router, AbstractHttpCrawler, BeautifulSoupCrawler, RequestQueue, Dataset, KeyValueStore, AutoscaledPool, Snapshotter, SessionPool and Statistics" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The ten objects that matter: one crawl engine, one HTTP layer, one dispatcher, three storages, and the scaling and session machinery that keep them honest.</em></p>

Reading the overview from left to right:

- [BasicCrawler, L253](https://github.com/apify/crawlee-python/blob/master/src/crawlee/crawlers/_basic/_basic_crawler.py#L253) is the engine every other crawler inherits; its constructor at L285 takes 30 keyword arguments, defaulting to three retries and a one minute handler timeout.
- [AbstractHttpCrawler, L51](https://github.com/apify/crawlee-python/blob/master/src/crawlee/crawlers/_abstract_http/_abstract_http_crawler.py#L51) adds an HTTP client and a parser, and stays generic over the parse result and selector types.
- [BeautifulSoupCrawler, L22](https://github.com/apify/crawlee-python/blob/master/src/crawlee/crawlers/_beautifulsoup/_beautifulsoup_crawler.py#L22) is the concrete HTML crawler; its constructor at L57 defaults to lxml and appends a stage that exposes `soup`.
- [Router, L20](https://github.com/apify/crawlee-python/blob/master/src/crawlee/router.py#L20) keeps a default handler, a label dictionary and a middleware list, so one crawl can dispatch by page type.
- [RequestQueue, L34](https://github.com/apify/crawlee-python/blob/master/src/crawlee/storages/_request_queue.py#L34) is the frontier: it hands out unvisited requests, reclaims failures, and batches new URLs a thousand at a time.
- [Dataset, L33](https://github.com/apify/crawlee-python/blob/master/src/crawlee/storages/_dataset.py#L33) is the append-only result table behind `push_data`, with iteration and export helpers.
- [KeyValueStore, L40](https://github.com/apify/crawlee-python/blob/master/src/crawlee/storages/_key_value_store.py#L40) holds named records, including the crawler state that makes a restart resume instead of repeat.
- [AutoscaledPool, L39](https://github.com/apify/crawlee-python/blob/master/src/crawlee/_autoscaling/autoscaled_pool.py#L39) decides how many worker tasks run right now, adjusting by five percent every ten seconds.
- [Snapshotter, L42](https://github.com/apify/crawlee-python/blob/master/src/crawlee/_autoscaling/snapshotter.py#L42) feeds that decision by sampling CPU, memory, event loop delay and client errors.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/crawlee-python/apify-crawlee-python-architecture.svg" alt="Crawlee for Python detail map: run and worker task entry points, context stages, parser, router call path, request queue batching, storage clients, autoscaled pool and session internals" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Zoomed in: the worker task, the fetch and parse stages, the router call path, and the storage clients every queue and dataset delegates to.</em></p>

## One URL at a Time: Inside the Worker Task

The system funnels into one method. `__run_task_function` at L1494 is what the pool invokes for every concurrency slot. It asks the request manager for the next request through a three-attempt `wait_for` wrapper (L1497), checks robots rules before doing any work (L1508), then resolves a session: either the one the request remembered from an earlier attempt, or a fresh lease from the pool (L1516 to L1519). Proxy selection follows, then a `RequestHandlerRunResult` is created at L1521 to buffer side effects.

The context object built at L1525 is the API you touch inside a handler. It carries the request, session, proxy info and four bound helpers: `send_request`, `add_requests`, `push_data` and `use_state`. None writes storage immediately; they append to the result buffer, committed only after the handler returns at L1550. That ordering keeps a failing handler from leaving half-written records behind.

The success path marks the request handled (L1554), calls `session.mark_good()` when the session is still usable (L1557), and records the finish timestamp in statistics (L1559). A `SessionError` triggers a rotation: the session is retired, the rotation counter increments (L1605), and the request is reclaimed to the front of the queue (L1607), without consuming a normal retry. Plain handler errors go to `_handle_request_error` at L1277. And `_run_request_handler` at L1686 converts handler timeouts into a `RequestHandlerError`, keeping timeout logic in one place.

## The Crawler Hierarchy Stays Shallow

Three classes do the structural work. `BasicCrawler` knows nothing about HTTP: it hands you a request and expects you to fill the context. `AbstractHttpCrawler` adds an `HttpClient` and an `AbstractHttpParser`, composing them into ordered async generator stages that each enrich the same context. `BeautifulSoupCrawler` supplies a parser and one extra stage. That is the whole inheritance chain, which is why the source stays readable.

The HTTP stage is short. `_make_http_request` at L274 acquires the request's shared navigation timeout, calls `http_client.crawl()` with the request, session, proxy info and statistics handle, then flips the request state to `AFTER_NAV` (L292). The default client is `ImpitHttpClient` (L415), and because the interface is a protocol rather than a concrete class, swapping in an httpx-based client is a constructor argument, not a fork. If you want a reference for that kind of abstraction, the [httpx source tour](/httpx/) covers the transport layer this interface mirrors.

Parsing is equally contained. `_parse_http_response` at L165 awaits `parser.parse()` and yields a `ParsedHttpCrawlingContext` that adds the parsed content, an `enqueue_links` helper bound to it, and a lower-level `extract_links` callable. `BeautifulSoupParser` at L20 is a thin adapter: `parse` at L27 offloads the blocking constructor to `asyncio.to_thread` (L34), `find_links` at L45 walks a selector, and the backend literal at L61 lists `html.parser`, `lxml`, `xml` and `html5lib`.

`BeautifulSoupCrawler.__init__` at L57 is worth reading for what it does not do. It sets the parser default to `lxml`, defines a nested `final_step` generator at L70, appends it to the inherited stages at L76, and calls `super().__init__` once (L78). Extending the family, which already spans Parsel, Playwright, adaptive Playwright, file download, Stagehand and Pydantic AI variants across ten subpackages, is a matter of composing stages.

## Routing, Link Extraction and the Enqueue Machinery

`Router.__call__` at L107 runs every middleware first, then reads `request.label`. A matching label calls its handler; otherwise the default runs, and a `RuntimeError` fires when neither exists. Registration is equally strict: `default_handler` at L68 refuses a second default (L74), and `handler(label)` at L81 refuses a duplicate label (L90).

Link discovery is where crawlers leak bugs, so Crawlee splits it in two. `extract_links` (from L198) resolves the base URL, honouring a `<base href>` when it yields an absolute URL (L224), converts relative links against that base, filters out URLs robots.txt disallows (L237), then builds `Request` objects, skipping malformed ones with a debug log instead of an exception. `enqueue_links` at L1075 is the convenience wrapper: it accepts explicit requests or calls `extract_links` with a selector, defaulting to `a[href]` and the `same-hostname` strategy (L1089).

Filtering lives in `_enqueue_links_filter_iterator` at L1120. Each candidate passes `filter_url` with the configured strategy (L1145), which is how `same-domain` and `same-origin` differ, then include and exclude patterns in `_check_url_patterns` at L1166. Globs are compiled to regular expressions, excludes beat includes, and an empty include list accepts everything that survives. The robots gate is deliberately blunt: `_is_allowed_based_on_robots_txt_file` at L1802 consults an LRU cache capped at 1000 entries (L501), takes a lock so workers do not stampede one origin, and caps each fetch at 30 seconds with three attempts (L280, L281).

## Where Results Land: Queue, Dataset, Key-Value Store

`RequestQueue.add_requests` at L201 shows the batching. The first thousand requests are written synchronously (L215) so the crawl starts with work, and the rest run in a background task (L235), sleeping one second between batches. Each batch retries independently, and a single `add_request` routes through the same helper (L186). Consumption is the familiar trio: `fetch_next_request` at L251 returns the next pending request or `None`, `mark_request_as_handled` at L279 records success, and `reclaim_request` at L294 puts a failure back, optionally at the front.

Results go to `Dataset`, whose `push_data` at L137 takes one mapping or a sequence, with `iterate_items` at L201 and `export_to` at L315 for reading back. State goes to `KeyValueStore` at L40, where the `AutosavedValue` wrapper at L35 flushes on context exit, which is how statistics and crawler state survive an interrupted run.

All three are front-ends over a `StorageClient`. The factory at L19 declares `create_dataset_client`, `create_kvs_client` and `create_rq_client`, and the package ships several implementations: `MemoryStorageClient` at L15 for tests, `FileSystemStorageClient` at L20 for the default on-disk layout under `./storage`, plus Redis and SQL backends. Because the crawler only talks to the interface, moving from laptop to shared database is a constructor change.

## From Naive Loops to an Autoscaled Pool: The Numbers

The difference between a hand-rolled loop and this library is mostly a set of measured constants. `AutoscaledPool` re-evaluates concurrency every ten seconds (L47), scales up only when the system looks idle and at least 90 percent of the desired concurrency is busy (L189), then adds five percent (L56); scale-down removes five percent (L59). That gentleness is intentional: doubling concurrency on a whim produces the 429 storms it meant to avoid.

Those decisions read from `SystemStatus`, which turns `Snapshotter` samples into overload flags. The event loop is sampled every 500 milliseconds (L51), the client every 1000 milliseconds (L54), history is kept for 30 seconds (L57), and half the memory budget stays in reserve (L60). Thresholds come from `Configuration` at L20: CPU 0.95 (L124), memory 0.9 (L138), event loop delay 50 milliseconds (L150), one client error per window (L162), and a memory budget of 25 percent of what the process may use (L188).

Sessions carry their own numbers. A `Session` at L24 lives 50 minutes, tolerates an error score of 3.0, decrements it by 0.5 per good request, and retires after 50 uses; 401, 403 and 429 count as blocked (L33). The pool at L28 keeps up to 1000 of them and rotates rather than fails when a site turns hostile. Request retries, session rotations and handler timeouts are three separate budgets, so a blocked session does not burn a request's retry allowance. The [anyio source tour](/anyio/) shows the cooperative cancellation layer this machinery sits on.

## Honest Limits

Crawlee is not free. The context object is rich, but every stage in the chain is an async generator, so a million-page crawl pays for that per URL; throughput is excellent for HTTP work and noticeably lower than a hand-tuned aiohttp loop with zero abstractions. The autoscaler is conservative, and a machine with idle cores still ramps slowly. Session blocking detection is heuristic: a site returning 200 with a captcha defeats status-code checks, so the content check helps but cannot be perfect. Browser crawling needs Playwright, and its extras drag in scikit-learn and browserforge, so the twelve-dependency core is not the real footprint of the Playwright variants. The project also moves fast; 1.11.x is stable but storage client interfaces have changed across minor versions, so pin. The 127 test modules and a synthetic `fakeredis` setup show the maintainers take correctness seriously, and the [pytest source tour](/pytest/) is a natural follow-up on how async machinery gets tested at this scale.

Read the code before trusting the marketing. Here the interesting decisions fit in a few hundred lines: one worker task that commits atomically, a stage chain that adds capability without adding classes, and a scheduler that would rather crawl slower than get blocked.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "Crawlee for Python Internals: BasicCrawler, BeautifulSoupCrawler and the Request Queue",
  "description": "A source-level tour of Crawlee for Python: the BasicCrawler loop, BeautifulSoupCrawler stages, request queue batching, autoscaling and session rotation.",
  "datePublished": "2026-12-20",
  "dateModified": "2026-12-20",
  "author": { "@type": "Organization", "name": "PyShine" },
  "publisher": { "@type": "Organization", "name": "PyShine" },
  "mainEntityOfPage": "https://pyshine.com/crawlee-python/"
}
</script>
