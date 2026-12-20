---
layout: post
title: "Trafilatura Source Tour: How Python Web Scraping Turns Raw HTML Into Clean Text"
description: "A source-level tour of trafilatura, the Python web scraping library that turns messy HTML into clean article text through a cascade of verified extractors."
date: 2026-12-20
header-img: "img/post-bg.jpg"
permalink: /trafilatura/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/trafilatura/adbar-trafilatura-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Web Scraping]
keywords: trafilatura, web scraping Python, HTML text extraction, article extraction, readability, jusText, metadata extraction, simhash deduplication, lxml, content extraction
author: "PyShine"
---

Scraping a news article looks like a three-line problem until the first real page arrives. You download the HTML, strip the tags, and get a wall of navigation labels, a cookie banner, a newsletter box, and, somewhere near the bottom, the article you actually wanted. Boilerplate does not live in a predictable element, so a selector-based scraper works beautifully on the site you tested and collapses on the next one.

Trafilatura takes the opposite approach. Instead of asking you to configure selectors, it treats text extraction as a cascade of heuristics where each stage corrects the previous one. A single call to `extract()` returns clean article text as plain text, markdown, JSON, XML or TEI, and optionally the author, date, sitename and a content fingerprint.

The library is worth reading because it is a compact case study in defensive parsing: a rule engine, two independent fallback extractors, a metadata layer that prefers structured data, and a deduplication scheme borrowed from near-duplicate detection. Everything below was checked against the `master` branch. Function names, line numbers, constants and defaults come from the source tree, not from the documentation.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/trafilatura/adbar-trafilatura-overview-architecture.svg" alt="Trafilatura overview: the CLI and HTTP API feed a downloader and the core extract() call, which combines rule extraction, fallback comparison, metadata resolution and deduplication before serialization" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>Overview: two entry points converge on one extraction call, which fans out into rule extraction, fallback arbitration, metadata and deduplication, then into a format-specific writer.</em></p>

Reading the overview from left to right:

- [process_args(), L318](https://github.com/adbar/trafilatura/blob/master/trafilatura/cli.py#L318) dispatches every command-line mode: crawl, feed, sitemap, directory batch or a single URL.
- [fetch_url(), L329](https://github.com/adbar/trafilatura/blob/master/trafilatura/downloads.py#L329) performs one polite request through a urllib3 pool, with redirects, timeouts and a socket-level SSRF check.
- [tree_cleaning(), L91](https://github.com/adbar/trafilatura/blob/master/trafilatura/htmlprocessing.py#L91) removes scripts, styles, navigation, headers and consent widgets before any extraction begins.
- [trafilatura_sequence(), L183](https://github.com/adbar/trafilatura/blob/master/trafilatura/core.py#L183) runs the four-stage cascade and decides which stage's output survives.
- [extract_content(), L819](https://github.com/adbar/trafilatura/blob/master/trafilatura/main_extractor.py#L819) builds the body from XPath candidates, then recovers wild paragraphs when the result is short.
- [compare_extraction(), L83](https://github.com/adbar/trafilatura/blob/master/trafilatura/external.py#L83) arbitrates between the rule output, a readability port and a jusText port.
- [extract_metadata(), L615](https://github.com/adbar/trafilatura/blob/master/trafilatura/metadata.py#L615) resolves title, author, URL, sitename and date, preferring structured data over guesses.
- [duplicate_test(), L206](https://github.com/adbar/trafilatura/blob/master/trafilatura/deduplication.py#L206) counts repeated text in an LRU cache and rejects pages that repeat themselves too often.
- [control_xml_output(), L284](https://github.com/adbar/trafilatura/blob/master/trafilatura/xml.py#L284) serializes the internal tree into XML or TEI, or projects it to text and markdown.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/trafilatura/adbar-trafilatura-architecture.svg" alt="Trafilatura detail: download and crawl modules, tree preparation, rule extraction, readability and jusText fallbacks, baseline rescue, metadata and JSON-LD, simhash deduplication, and output writers" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>Detail: the same flow with module boundaries, including the fallback extractors and the separate metadata and deduplication layers.</em></p>

## What One extract() Call Actually Does

The public surface is deliberately narrow. `extract()` at `core.py` L528 accepts HTML as bytes or string, an optional URL, and roughly twenty keyword arguments that describe the desired output: `fast`, `favor_precision`, `favor_recall`, `include_comments`, `include_tables`, `include_links`, `deduplicate`, `with_metadata`, `only_with_metadata`, `settingsfile`, `prune_xpath` and an explicit `Extractor` object. It returns a string or `None`, and the first statement is a call to `_internal_extraction()` at L694 whose comment warns that the signature must not drift, because any mismatch would raise a `TypeError` before extraction starts.

That internal function does four things in order. It resolves deprecated parameters through `_check_deprecation()`, builds or reuses an `Extractor` with the caller's options, calls `bare_extraction()` at L301 to get a `Document`, and then computes a fingerprint over title plus raw text and renders the requested format through `determine_returnstring()` at L96. The `Document` class in `settings.py` carries 21 slots, including `title`, `author`, `url`, `hostname`, `date`, `categories`, `tags`, `fingerprint`, `body`, `commentsbody` and `raw_text`. Formats live in `SUPPORTED_FMT_CLI` in the same module: csv, json, html, markdown, txt, xml and xmltei, plus a python-only mode that `extract()` refuses because it is reserved for `bare_extraction()`.

Two details stand out. Metadata is extracted before the body, so a URL blacklist or an `only_with_metadata` requirement can discard a page early at L443 and L448 instead of paying for full extraction. And the options object is copied before any mutation, so a shared `Extractor` instance never leaks a modified focus back to the caller.

Defaults are rarely accidental. `settings.cfg` ships `MIN_EXTRACTED_SIZE = 250`, `DOWNLOAD_TIMEOUT = 30`, `MAX_FILE_SIZE = 20000000`, `SLEEP_TIME = 5.0` and `MAX_REDIRECTS = 2`, while `settings.py` caps worker count at sixteen through `PARALLEL_CORES` at L351. The `Extractor` object reads these values once in its constructor at L68, so passing a custom `settingsfile` changes one call without touching module state. The class also enforces invariants early: precision and recall cannot both be set, an unknown output format raises immediately, and `tei_validation` warns when the chosen format is not xmltei.

## The Four-Stage Cascade, and Why Each Stage Exists

Most extraction libraries pick one algorithm. Trafilatura runs four, and the docstring of `trafilatura_sequence()` at L183 spells out the order. Stage one is the main extractor, which includes wild-text recovery for short documents. Stage two compares the result with external extractors, readability and jusText, and is skipped entirely when `fast=True`. Stage three is a baseline rescue on the original, uncleaned tree, accepted only if it adds text. Stage four is a recall escalation for pages where the result covers little of the page.

The escalation thresholds are constants at the top of `core.py`, and they are calibrated as a set. `ESCALATION_MAX_LENGTH` is 3000 characters at L62, `ESCALATION_PAGE_SHARE` is 0.2 at L63, `ESCALATION_ACCEPT_RATIO` is 1.5 at L64 and `ESCALATION_JUSTEXT_RATIO` is 2.0 at L69. In practice: if a balanced extraction is non-empty, shorter than 3000 characters and covers less than a fifth of the page text, the cascade retries. jusText wins only when it produces more than twice the current text, while the rule-based retry needs only a 1.5x improvement, because jusText tends to over-include whole pricing tables and unrelated sections.

The same function handles a subtle case that selector-based tools ignore: thread forums, detected by `_forum_thread_page()` at L147. When comments are enabled and the page is a forum thread, the captured comments are treated as the posts, the body is rebuilt from the raw tree, and any posts the cascade dropped are salvaged and appended at L288. That is the difference between returning an empty article and returning the discussion.

Comment handling also changes what the fallbacks see. In precision mode the cleaned tree is pruned again at L225, after tag conversion, because the removal XPath only matches the internal `<list>` vocabulary rather than raw `ol` and `ul` elements. Disabling comments prunes the raw tree earlier at L209 so every downstream stage inherits the same view. Small ordering decisions like these explain why the cascade produces different text for the same page depending on flags that look cosmetic.

## From Messy HTML to Clean Text: The Build Facts

Preparation happens in `htmlprocessing.py`. `tree_cleaning()` at L91 strips script, style and formatting elements, while `prune_unwanted_nodes()` at L189 removes subtrees matched by XPath expressions imported from `xpaths.py`, where `BODY_XPATH` starts at L69 and `COMMENTS_XPATH` at L126. Link farms are dropped by `link_density_test()` at L229, which compares anchor text against total text. `convert_tags()` at L522 then rewrites surviving HTML into a small internal vocabulary of `p`, `head`, `list`, `quote`, `code`, `hi`, `ref`, `graphic` and `lb`, which is why every output writer can stay format-agnostic.

The rule engine itself is `_extract()` at `main_extractor.py` L734. It iterates candidate subtrees from `BODY_XPATH`, and `handle_paragraphs()` at L309 applies the length and link-density filters that decide whether a paragraph survives. Tables are rebuilt by `handle_table()` at L455, including rowspan and colspan bookkeeping through a phantom-cell map. If the body is empty or shorter than `min_extracted_size`, `recover_wild_text()` at L583 walks the deepcopy backup in document order and salvages paragraphs the candidate search missed.

The fallbacks are not wrappers around pip-installed packages. `readability_lxml.py` is a bundled port of the readability algorithm: its `Document` class at L91 scores paragraph candidates in `score_paragraphs()` at L172, and `try_readability()` in `external.py` L34 calls it with `min_text_length=25` and converts any exception into an empty element. `justext_lite.py` is a bundled paragraph classifier whose `extract_paragraphs()` at L208 classifies blocks as good, neargood, short or bad. The arbitration in `_prefer_readability()` at `external.py` L46 rejects a readability result when the own text is more than twice as long, and accepts it when readability is more than twice as long and does not start with a JSON brace, the signature of a payload grab rather than an article.

Finally, `baseline()` at `baseline.py` L169 is a brute-force reader. It extracts JSON payloads that embed article bodies, recognizes Discourse threads, and falls back to a paragraph dump whose length is compared against the current result. `html2txt()` at L281 supplies the page-length measure used by the escalation share check.

## Metadata, Fingerprints, and Repeat Detection

`extract_metadata()` at `metadata.py` L615 is a precedence ladder. Meta tags and Open Graph are examined by `examine_meta()` at L369, then JSON-LD is parsed by `extract_meta_json()` at L204 and allowed to override, then title, author and URL fall back to element-level heuristics. Dates go through htmldate with `EXTENSIVE_DATE_SEARCH` enabled by default in `settings.cfg`. `only_with_metadata` is strict: at `core.py` L448 a document missing date, title or URL is discarded, which makes the flag useful for building corpora where every record must be citable.

Deduplication combines two ideas. `Simhash` at `deduplication.py` L91 implements Charikar hashing over 64-bit vectors, with token contributions cached through `_vector_to_add()` at L85, and `similarity()` at L138 divides the Hamming distance by the hash length using `int.bit_count()`. `content_fingerprint()` at L143 turns title plus body into a hex string. At the document level, `duplicate_test()` at L206 normalizes the text, increments a counter in an `LRUCache` at L148, and returns true when the text is longer than `min_duplcheck_size` and has already appeared more than `max_repetitions` times. The defaults come from `settings.cfg`: 100 characters and 2 repetitions.

The test suite is organized around plain pytest modules rather than a custom harness, which makes it easy to extend: the fixtures in `tests/` feed real pages and expect exact output. If you are building a similar regression suite, [pytest fixture parametrization](/pytest/) is the pattern to copy. Properties that must hold for the hashing layer, such as similarity always landing between zero and one and identical text producing identical fingerprints, are a natural fit for [property-based testing with hypothesis](/hypothesis/). And when you are staring at a 3000-character extraction wondering where a paragraph went, [rich console inspection](/rich/) beats scattering print calls through the tree.

## Honest Limits

The cascade is expensive by design. In balanced mode a short page can trigger the main rules, readability, jusText, baseline and a recall retry within one call. `fast=True` cuts most of that, but it also disables the comparison stage and the jusText rescue, which is exactly where difficult layouts get rescued. `max_tree_size` is unset by default, so a pathological document can still cost real memory before any size check fires.

The heuristics are tuned for prose articles. Product pages, documentation indexes and image galleries often produce either a fragment or a table dump, and the focus setting becomes a manual trade: precision prunes more aggressively, recall keeps more noise. Metadata is best-effort; the `only_with_metadata` gate will silently drop pages that a human would consider complete. Deduplication is per-process and per-call unless you pass a shared `LRUCache`, and the module-level cache is bounded at 4096 entries, so long batches will forget early documents. None of this is hidden, and the constants are named and commented, but it does mean trafilatura rewards reading the source before trusting it on a new domain.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "Trafilatura Source Tour: How Python Web Scraping Turns Raw HTML Into Clean Text",
  "description": "A source-level tour of trafilatura, the Python web scraping library that turns messy HTML into clean article text through a cascade of verified extractors.",
  "datePublished": "2026-12-20",
  "dateModified": "2026-12-20",
  "author": { "@type": "Person", "name": "PyShine" },
  "publisher": { "@type": "Organization", "name": "PyShine", "url": "https://pyshine.com" },
  "mainEntityOfPage": "https://pyshine.com/trafilatura/",
  "image": "https://pyshine.com/assets/img/diagrams/trafilatura/adbar-trafilatura-overview-architecture.svg"
}
</script>
