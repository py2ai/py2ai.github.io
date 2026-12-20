---
layout: post
title: "MechanicalSoup Internals: How StatefulBrowser Fills Forms and Keeps Cookies"
description: "A source tour of MechanicalSoup 1.5.0-dev: _BrowserState swapping, Form.set type deduction, choose_submit and the get_request_kwargs control walk."
date: 2026-12-20
header-img: "img/post-bg.jpg"
permalink: /mechanicalsoup/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/mechanicalsoup/mechanicalsoup-mechanicalsoup-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Web Scraping]
keywords: mechanicalsoup, StatefulBrowser, python form scraping, beautifulsoup forms, requests session cookies, submit_selected, choose_submit, web scraping python
author: "PyShine"
---

You have to log into a portal that was never designed for scripts. The login page is a plain `form` element with a hidden token, the reply sets a session cookie, the next step is an anchor with a relative `href`, and the page after that has four forms of which you need the third. Doing this with `requests` plus a parser is possible, but the glue — which page am I on, which form is selected, does the cookie survive, what is the absolute URL of that anchor — is the part every scraper rewrites and almost nobody tests.

MechanicalSoup is that glue delivered as a library. There is no JavaScript engine, no renderer and no WebDriver: `StatefulBrowser` remembers four pieces of state, delegates the network to `requests.Session`, and hands the bytes to BeautifulSoup with the `lxml` parser behind it. The tree declares version `1.5.0-dev`, requires Python 3.10 or newer, and depends on `requests >= 2.22.0` and `beautifulsoup4 >= 4.7`.

Everything below is checked against the `main` branch at commit 385962b, with real paths and line numbers. The order is the order a scraping script actually runs: select a form, fill it, submit it, follow a link, keep the session.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/mechanicalsoup/mechanicalsoup-mechanicalsoup-overview-architecture.svg" alt="MechanicalSoup overview diagram: StatefulBrowser and Browser as the public surface, _BrowserState with select_form, submit_selected and follow_link, the Form model, get_request_kwargs, requests.Session, add_soup and BeautifulSoup, plus the stateful browser test suite" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Five groups, twelve nodes. The state class sits beside the navigation helpers that replace it, form filling funnels through a single kwargs builder, and every response passes add_soup before anything can be queried.</em></p>

Reading the overview from left to right:

- [StatefulBrowser, L24](https://github.com/mechanicalsoup/mechanicalsoup/blob/main/mechanicalsoup/stateful_browser.py#L24) is the class you import; it subclasses `Browser` and adds page, url and form state.
- [Browser, L23](https://github.com/mechanicalsoup/mechanicalsoup/blob/main/mechanicalsoup/browser.py#L23) is the low-level wrapper whose `get`, `post` and `put` return a response with a `soup` attribute attached.
- [_BrowserState, L17](https://github.com/mechanicalsoup/mechanicalsoup/blob/main/mechanicalsoup/stateful_browser.py#L17) is a dataclass of four fields, replaced wholesale on every navigation instead of being patched.
- [select_form, L209](https://github.com/mechanicalsoup/mechanicalsoup/blob/main/mechanicalsoup/stateful_browser.py#L209) finds a form by CSS selector and zero-based index, then wraps the tag in `Form`.
- [submit_selected, L295](https://github.com/mechanicalsoup/mechanicalsoup/blob/main/mechanicalsoup/stateful_browser.py#L295) merges a `Referer` header, submits the selected form and stores the reply as the new state.
- [get_request_kwargs, L218](https://github.com/mechanicalsoup/mechanicalsoup/blob/main/mechanicalsoup/browser.py#L218) is where control tags become an ordered list of name/value pairs, or `params` for a GET.
- [add_soup, L100](https://github.com/mechanicalsoup/mechanicalsoup/blob/main/mechanicalsoup/browser.py#L100) swaps the response class and parses the body only when the content looks like HTML.
- [Form, L23](https://github.com/mechanicalsoup/mechanicalsoup/blob/main/mechanicalsoup/form.py#L23) mutates the bs4 tag in place, which is why filling a form is instant and offline.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/mechanicalsoup/mechanicalsoup-mechanicalsoup-architecture.svg" alt="MechanicalSoup detail diagram: package exports, state and navigation helpers, the form model with set dispatch and choose_submit, HTTP plumbing with session and kwargs building, HTML decoding with add_soup and charset detection, and docs and tests" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Thirty-four nodes, six groups and forty-eight edges. Left is what a caller touches, the middle is tag mutation and request assembly, and the right is the decoding boundary.</em></p>

## Six Files, 1172 Lines, 99 Tests

The library is small enough to read in one sitting. `mechanicalsoup/browser.py` is 355 lines, `mechanicalsoup/form.py` is 357, `mechanicalsoup/stateful_browser.py` is 407, `mechanicalsoup/utils.py` is 38, and the two metadata files add 7 and 8 lines — 1172 in total, a good third of which is docstrings. The test tree is larger than the package: 99 test functions, with `tests/test_stateful_browser.py` alone at 758 lines and `tests/test_form.py` at 477. There is a `.coveragerc`, and the GitHub workflow uploads to Codecov, so the config shape is the familiar one anyone who has wired [coveragepy](/coveragepy/) will recognise.

The dependency list is short and deliberate: `requests`, `beautifulsoup4`, `lxml`, plus two pins (`certifi`, `urllib3`) added to close known advisories rather than because the code imports them. `setup.py` declares `python_requires='>=3.10'` and classifies up to Python 3.14.

## From Form.set to a Wire-Ready Request

`Form.set` on line 255 is the widest door in the library, and it does not know what kind of control it is setting. It tries five setters in a fixed order on lines 285 to 290 — `set_checkbox`, `set_radio`, `set_input`, `set_textarea`, `set_select` — and returns on the first one that does not raise. The exception doing the signalling is `InvalidFormMethod`, defined on line 12 as a subclass of `LinkNotFoundError`, which is why a typo in a field name surfaces as a single catchable error rather than a stack of alternatives. If all five fail and `force=False`, line 294 raises.

Each setter is a small, literal reading of the HTML spec. `set_checkbox` on line 109 builds the selector `input[type="checkbox" i][name="..."]` on line 129, using the `i` flag so that `TYPE="CheckBox"` still matches, and treats a missing `value` attribute as `on` on line 146, as browsers do. `set_select` on line 206 deletes every existing `selected` attribute on lines 224 to 226 before choosing, matches on the option's `value` and then falls back to its text on line 240, and refuses to select a list into a non-`multiple` select on line 233. `new_control` on line 296 removes any existing control with the same name on lines 308 to 310, then builds the new tag from a throwaway `BeautifulSoup("", "html.parser")` on line 316, because a bare tag has no factory of its own.

Choosing which submit button to send is its own step. `choose_submit` on line 326 collects `input[type=submit]` and `button` elements, filters out `type=button` and `type=reset` using an assignment expression on line 362, then matches by `name` attribute or by tag identity, raising on an ambiguous match on line 377. Passing `False` on line 353 is the documented way to simulate an AJAX call that sends no submit value at all.

The conversion to HTTP happens once. `Browser.submit` on line 356 resolves the submit element, then calls `get_request_kwargs` on line 218, which reads `method` and `action`, joins the action against the page URL on line 228, and then walks `input`, `button`, `textarea` and `select` in document order using the joined selector on lines 247 to 248. Disabled controls are skipped through `is_disabled` on line 256, which walks parent `fieldset` elements and honours the first-`legend` exception on line 44 of `utils.py`. Pairs are collected as a list of 2-tuples on line 241 so ordering survives encoding, and land in `params` or `data` on lines 322 to 325. For a form whose `enctype` is multipart but which carries no files, lines 336 to 341 pass a dict subclass whose `__bool__` always returns true, the only way to make `requests` emit multipart on an empty payload.

## State That Is Replaced, Never Patched

`_BrowserState` on line 17 holds four fields: `page`, `url`, `form` and `request`. Every navigation constructs a new instance rather than mutating the old one. `open` on line 153 fetches and then assigns a fresh state on lines 166 to 167; `submit_selected` on line 295 does the same after `Browser.submit`; `refresh` on line 188 resends the stored `PreparedRequest` through `session.send` on line 203, which is why it can replay a POST that no longer exists anywhere else.

That design has a consequence: a `Form` you kept from a previous page keeps pointing at the old tag, and the browser will not notice. It also explains the two guard rails. `StatefulBrowser.submit` on line 286 overrides the inherited method purely to raise a `UserWarning` on line 288, pointing callers at `submit_selected`. And `_merge_referer` on line 275 injects the current URL as a `Referer` header only when the caller has not set one, using a case-insensitive dict so `referer` in lowercase still counts.

Cookies are never touched by MechanicalSoup's own code. `Browser.__init__` on line 55 keeps `session or requests.Session()` on line 64, so a login stored in the session's cookiejar is sent on every later request with no bookkeeping. You only reach for `set_cookiejar` on line 132 when the default jar is not enough. Teardown uses `weakref.finalize` on line 66 to call `close` on line 402, clearing cookies and shutting the session down even when nobody calls `close`. If you already run [requests](/requests/) elsewhere, passing your session in is the intended escape hatch.

## Deciding What to Parse in 200 Bytes

`add_soup` on line 100 is the only place where a response becomes queryable. It reassigns `response.__class__` to `ResponseWithSoup` on line 102 instead of copying the object, then checks for `text/html` in `Content-Type` or falls back to `__looks_like_html` on line 84. That sniffer compiles `_HTML_MARKER_RE` on line 78 to accept an optional UTF-8 or UTF-16 byte order mark followed by `<html` or `<!doctype`, and matches it against `response.content[:200]` on line 91. The comment above the method explains why: decoding `response.text` charset-sniffs the whole body, which is ruinous for a 40 MB PDF you never wanted to parse.

When the body is HTML, the encoding decision is taken three ways. A `charset` in the HTTP header wins, because the header outranks an in-document `meta` declaration; otherwise BeautifulSoup's `EncodingDetector.find_declared_encoding` on line 115 is consulted; the result is passed to the parser as `from_encoding` on line 123. The parser itself comes from `soup_config`, defaulting to `('features', 'lxml')` on line 58. Non-HTML responses get `soup` set to `None` on line 129, which is the honest answer and the reason `select_form` raises an `AttributeError` rather than an obscure parser crash when you point the browser at a JSON endpoint.

## Traversal Helpers and the One Error They Share

`links` on line 336 collects every anchor with an `href`, then filters by `url_regex` against the attribute and `link_text` against the anchor text. `find_link` on line 362 raises `LinkNotFoundError` when the list comes back empty, and `_find_link_internal` on line 376 adds the conveniences: a `Tag` with an `href` is returned as-is, a plain string is reinterpreted as `url_regex`, and passing both a string and an explicit `url_regex` is rejected as ambiguous. `follow_link` on line 406 then resolves the href through `open_relative` on line 182 and `absolute_url` on line 140, merging the `Referer` before the request goes out. `download_link` on line 450 performs the same resolution but calls `session.get` directly on line 478 and writes the body to disk on lines 483 to 485, leaving the current page untouched, which is what you want for an export button.

The single exception type is the design statement here. `LinkNotFoundError` on line 1 of `utils.py` covers a missing link, a missing form and a missing input field, and `raise_on_404` in `get` on line 182 folds HTTP 404 into the same type. One `except` catches everything that means "your script and the page disagree". Debug mode calls `launch_browser` on failure, dumping the soup to a temporary file.

## Honest Limits

There is no JavaScript. A form built by a framework that renders client-side does not exist as far as this library is concerned, and neither does anything behind a `fetch` call. `raise_on_404` covers exactly status 404 — a 500 or a redirect loop is your problem. The parser is a parser, so a document relying on a browser's error recovery is read by `lxml`'s rules, which occasionally differ from Chrome's.

The form model is also narrower than the spec. `set_select` handles one select at a time and `set_input` sets one named field at a time; there is no notion of a field that must be filled because the page marked it required. File uploads are deliberately strict: since version 1.3.0 the value must be an open file object, and `_assert_valid_file_upload` on line 409 raises otherwise, citing CVE-2023-34457, where a malicious server could read arbitrary local files through a string path. `print_summary` on line 394 is a plain `print` of trimmed copies — useful when a form refuses your submit, but if you want structured or coloured output next to something like [rich](/rich/), you will be writing that adapter yourself. What is left is honest: a 1172-line library that makes session-based form scraping boring, and 99 tests trying to keep it that way.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "MechanicalSoup Internals: How StatefulBrowser Fills Forms and Keeps Cookies",
  "description": "A source tour of MechanicalSoup 1.5.0-dev: _BrowserState swapping, Form.set type deduction, choose_submit and the get_request_kwargs control walk.",
  "datePublished": "2026-12-20",
  "author": { "@type": "Person", "name": "PyShine" },
  "publisher": { "@type": "Organization", "name": "PyShine", "url": "https://pyshine.com" },
  "mainEntityOfPage": "https://pyshine.com/mechanicalsoup/"
}
</script>
