---
layout: post
title: "selectolax Internals: How Cython and lexbor Parse HTML Without Python Objects"
description: "selectolax internals: how Cython binds the lexbor engine, where HTML5 parsing really happens, and how a .css() query returns bare C node pointers."
date: 2026-12-20
header-img: "img/post-bg.jpg"
permalink: /selectolax/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/selectolax/rushter-selectolax-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Web Scraping]
keywords: selectolax, lexbor, HTML parsing, Cython, CSS selectors, web scraping, Python performance, lxml alternative
author: "PyShine"
---

Every scraper eventually hits the same wall. You write `soup.select("table tr")` on a page that fits in memory, it is fine, and then someone hands you a 60 MB product feed and the CPU graph goes flat for a minute, because the real work is not parsing at all: it is allocating one Python object per tag, per attribute, per text node, and then collecting them again.

That is the gap `selectolax` was written to close, and it closes it with unusual discipline. The HTML5 tokenizer and tree builder are C code from `lexbor`, the CSS matcher is C code from `lexbor`, and the Python layer is a thin Cython skin that never materialises a node unless you ask for one. Reading `text()` on a table does not build 4,000 child strings first; one bytearray is filled by a C callback as `lexbor` walks.

What makes the repository worth a slow read is how little there is. The whole binding is `selectolax/lexbor.pyx` (1,570 lines), `selectolax/lexbor/node.pxi` (1,772 lines), `selectolax/lexbor/selection.pxi` (320 lines) and a few small includes. Everything below them is 216 C files from the `lexbor` submodule, compiled straight into the extension.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/selectolax/rushter-selectolax-overview-architecture.svg" alt="selectolax architecture overview: LexborHTMLParser, input normalisation, lexbor document creation, node views, CSS selection and text extraction groups" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>The overview: Python entry objects on the left, the compiled lexbor engine underneath, and node views that stay pointers.</em></p>

Reading the overview from left to right:

- [LexborHTMLParser, L269](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor.pyx#L269) is the only class most users ever touch; `__init__` takes seven keyword arguments and immediately hands control to C.
- [preprocess_input, L263](https://github.com/rushter/selectolax/blob/master/selectolax/utils.pxi#L263) turns `str` or `bytes` into UTF-8 plus a length, and rejects anything above 2.5 GB before `lexbor` sees it.
- [_new_html_document, L436](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor.pyx#L436) allocates the document with the GIL released, then converts a `NULL` pointer into a Python exception.
- [_parse_html_document, L496](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor.pyx#L496) is a one-line wrapper around `lxb_html_document_parse`, which does the whole HTML5 tokenizing and tree building job.
- [LexborNode, L135](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/node.pxi#L135) is a `cdef class` holding a raw `lxb_dom_node_t *` and its parser; it owns nothing and copies nothing.
- [LexborCSSSelector, L49](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/selection.pxi#L49) is created lazily by the parser's `selector` property and owns three C handles plus the result list.
- [_find, L119](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/selection.pxi#L119) compiles the CSS query to a `lxb_css_selector_list_t`, runs the matcher, and frees the compiled selector list again.
- [TextContainer, L1555](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/node.pxi#L1555) accumulates text fragments into a `bytearray` so joining happens once, in C, not once per node in Python.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/selectolax/rushter-selectolax-architecture.svg" alt="selectolax detail architecture: parser init, encoding prescan, document creation, fragment parsing, node accessors, CSS selector creation and callbacks, text container and build extension" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>The detail view: 33 named units, from the encoding prescan down to the selector callback.</em></p>

## From Modest to Lexbor: how the second engine won

The most interesting engineering fact in this repository is a file that does nothing. Open `selectolax/parser.py` and you find thirteen lines whose last statement is [raise ImportError(DEPRECATION_MESSAGE), L13](https://github.com/rushter/selectolax/blob/master/selectolax/parser.py#L13). Older releases shipped two engines: `Modest`, the HTML5 parser the project started with, and `Lexbor`, the engine behind a browser. The module still exists so that `from selectolax.parser import HTMLParser` fails with an explanation instead of a bare import error, and the message is that Modest has not been updated since 2021 while lexbor is actively developed.

There is no backend switch left anywhere in the code: `LexborHTMLParser` is the parser, and the extension module is literally named `selectolax.lexbor` in [setup.py, L125](https://github.com/rushter/selectolax/blob/master/setup.py#L125). Deleting an engine beats optimising two of them.

The build side tells you the scale of what replaced it. [find_lexbor_files, L62](https://github.com/rushter/selectolax/blob/master/setup.py#L62) walks `lexbor/source` and collects every `.c` file, skipping the platform `ports/` variants that do not match the current OS; at this commit that is 216 translation units in one `Extension`, which is why prebuilt wheels matter so much here. [build_ext_parallel, L141](https://github.com/rushter/selectolax/blob/master/setup.py#L141) overrides `build_extensions` and swaps in a thread pool around the per-file `_compile` hook, because `build_ext --parallel` only parallelises the outer loop and leaves a single-extension build with one worker.

The compiler directives in [COMPILER_DIRECTIVES, L50](https://github.com/rushter/selectolax/blob/master/setup.py#L50) are the other half of the performance story. `boundscheck` and `wraparound` are both off, so every index into a C array becomes a bare pointer read, and `annotation_typing` is off so type hints stay documentation rather than runtime checks.

## What happens before the first tag is read

The constructor at [__init__, L284](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor.pyx#L284) looks modest and is doing a lot. It stores the fragment flags, creates the document, then applies two settings that change what the resulting tree looks like. `options` is written through with `lxb_html_document_dom_opt_set` and is typed as [LexborDocumentOptions, L29](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor.pyx#L29), an `IntFlag` that currently has two members: `UNDEF` and `WO_EVENTS`. Turning `WO_EVENTS` on disables lexbor's mutation callbacks, and the docstring gives the concrete consequence: `<selectedcontent>` stops mirroring the selected `<option>`, so the element keeps whatever the source contained. That is the difference between "what the browser built" and "what the bytes said".

The other setting is `scripting`, forwarded to `lxb_html_document_scripting_set`, and it changes how `<noscript>` is tokenized. With scripting disabled, a `<noscript>` in `<head>` containing an `<img>` closes the head, so every `<link>` after it lands in the body and `css_first("head link")` returns `None`; with `scripting=True` the same markup keeps the link in the head. That is the HTML Standard, not a selectolax quirk.

Encoding is the third arm. [preprocess_input, L263](https://github.com/rushter/selectolax/blob/master/selectolax/utils.pxi#L263) encodes `str` immediately, but for `bytes` with `encoding=True` it calls into [_prescan_encoding_label, L38](https://github.com/rushter/selectolax/blob/master/selectolax/utils.pxi#L38), a hand-written version of the Standard's sniffing rules: a byte-order mark wins outright, otherwise `<meta charset>` within the first 1,024 bytes decides. Then [_check_input_size, L246](https://github.com/rushter/selectolax/blob/master/selectolax/utils.pxi#L246) compares the length against `MAX_HTML_INPUT_SIZE`, which is `2_500_000_000` at [utils.pxi, L4](https://github.com/rushter/selectolax/blob/master/selectolax/utils.pxi#L4). A 2.5 GB ceiling is what a 32-bit `size_t` overflow would otherwise do silently.

## A node is a view, not an object

[LexborNode, L138](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/node.pxi#L138) refuses to be constructed. Calling it raises `TypeError` and points at the three allowed entry points, because a node without a parser is a pointer to freed memory waiting to happen. The only real constructor is [LexborNode.new, L149](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/node.pxi#L149), a static `cdef` method that does a `__new__`, assigns two fields, and returns. No copy, no reference counting on the underlying DOM.

That design forces every traversal helper to answer an awkward question: where do walks start? For a normal document, at the node itself; for a fragment, at the artificial `<html>` wrapper that holds its top-level nodes. [_get_node, L499](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/node.pxi#L499) is the answer, and its docstring is candid about the failure mode it prevents: callers do `result.node` without checking for `None`, so returning `None` "segfaults". It widens a fragment root to its wrapper, and returns `self` otherwise or once the root has been detached by `unwrap()`.

## How .css() actually dispatches

There is no selector engine on `LexborNode`. [Node.css, L531](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/node.pxi#L531) is two lines: `self.parser.selector.find(query, self._get_node())`. The parser's `selector` property creates the [`LexborCSSSelector`](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/selection.pxi#L49) on first use, and that object is shared by every query against the same parser, which is why the class docstring warns that two read-only `css()` calls race on a free-threaded build.

[_create_css_parser, L57](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/selection.pxi#L57) builds three handles and unwinds them carefully, then sets `LXB_SELECTORS_OPT_MATCH_ROOT` so the root node is itself a candidate. That flag is what makes `parser.css("html")` return the document's `html` element at all, but it also means a fragment's synthetic wrapper would be returned for `css("*")` and could then be decomposed, throwing away the whole fragment. [_wrapper_to_skip_for, L6](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/selection.pxi#L6) fixes it by returning the wrapper's address, and the comment explains why the filter lives inside the walk rather than on the finished list: dropping it afterwards would break `find_first`, because the search would stop at the wrapper and never reach a genuine `<html>` further down.

The query itself never becomes a Python object. [_find, L119](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/selection.pxi#L119) encodes the string, calls `lxb_css_selectors_parse`, then invokes `lxb_selectors_find` with either [`css_finder_callback`](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/selection.pxi#L292) or the first-match variant, and destroys the compiled selector list before returning. `css_first` on a node picks `find_first` unless `strict=True`, in which case it collects everything and raises `ValueError` if more than one node matched.

## Text extraction without Python string soup

`text()` looks like the simplest API in the library and has the most machinery behind it. The signature at [Node.text, L436](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/node.pxi#L436) takes `deep`, `separator`, `strip` and `skip_empty`. Shallow mode walks the sibling chain in a `while` loop, which is cheap and enough for `td` cells. Deep mode hands the [`TextContainer`](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/node.pxi#L1555) to `lxb_dom_node_simple_walk` with [`text_callback`](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/node.pxi#L1636), which returns `LEXBOR_ACTION_OK` for any tag whose id is not `LXB_TAG__TEXT`.

Two details make this fast. [`add_bytes`, L1586](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor/node.pxi#L1586) resizes one `bytearray` and `memcpy`s into it, so the separator lands between fragments with a second small copy instead of a Python `join` over thousands of objects, and decoding to `str` happens once at the end. `strip=True` abandons that path deliberately: it decodes each fragment, calls `str.strip()`, and appends to a list, because per-fragment stripping cannot be done on a byte buffer without breaking multi-byte characters. A callback also cannot raise, so `text_callback` parks any exception on the container with `fail()` and returns `LEXBOR_ACTION_STOP`, and `text()` re-raises it.

## Honest Limits

The binding is honest about what it does not do. Fragment parsing keeps a wrapper element that is not part of your markup, so `parent` lookups and `css("*")` behave subtly differently from a document parse, and several hundred lines of comments exist to defend those edges. Mutation is the other soft spot: `head` and `body` are cached by lexbor's insertion modes, so replacing `inner_html` on `<html>` forces [_refresh_head_body, L100](https://github.com/rushter/selectolax/blob/master/selectolax/lexbor.pyx#L100) to rescan the tree, and a stale pointer there could alias a live node.

Parsing is also single-threaded and not reentrant. If your workload is CPU-bound HTML parsing, the unit of parallelism is a process, or one parser per thread with the discipline the docstring asks for. And when a page is malformed in a way browsers tolerate but your extractor does not, the fix belongs in your extractor.

If you want to see where the Python side ends and C begins, this repository is a good place to start, and the neighbouring tours of [CPython's own parser](/cpython/), [Cython's compilation model](/cython/) and [Rich's terminal rendering](/rich/) cover the same boundary from three other angles.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "selectolax Internals: How Cython and lexbor Parse HTML Without Python Objects",
  "description": "selectolax internals: how Cython binds the lexbor engine, where HTML5 parsing really happens, and how a .css() query returns bare C node pointers.",
  "datePublished": "2026-12-20",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "mainEntityOfPage": "https://pyshine.com/selectolax/"
}
</script>
