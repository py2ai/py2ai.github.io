---
layout: post
title: "pdfminer.six Internals: How LAParams and CMaps Turn Glyph Coordinates Into Text"
description: "Inside pdfminer.six: how PDFPageInterpreter runs 72 content operators, how CMaps map codes to CID to Unicode, and how LAParams groups glyph boxes into lines."
date: 2026-12-22
header-img: "img/post-bg.jpg"
permalink: /pdfminer-six/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/pdfminer-six/pdfminer-pdfminer-six-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Document Processing]
keywords: pdfminer.six internals, LAParams, PDFPageInterpreter, CMap, CIDFont, layout analysis, extract_text, FlateDecode, PDF text extraction
author: "PyShine"
---

Every document ingestion job hits the same wall. `extract_text("invoice.pdf")` returns a string, and the string is subtly wrong: two columns interleaved, a table flattened into a vertical smear, numbers that look aligned in a viewer arriving shuffled. The fault is rarely in your code. It sits in the gap between what a PDF stores, which is positioned glyphs with a font and a matrix, and what you asked for, which is reading order.

pdfminer.six is the library most Python PDF tooling eventually lands on, and it spends its code budget closing that gap rather than hiding it. The package is 32 modules and 18,722 lines behind two dependencies, `charset-normalizer` and `cryptography`, on Python 3.10 or newer. There is no compiled extension: every byte, including the AES-256 handler, is parsed in Python.

What makes it worth a tour is that it keeps two jobs apart that most wrappers blur. One is decoding: cross-reference tables, stream filters, font programs, character maps. The other is spatial: which glyphs belong on a line, which lines belong in a paragraph, and which paragraph comes first. We cloned `master` at 0bd9253 and traced both halves.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pdfminer-six/pdfminer-pdfminer-six-overview-architecture.svg" alt="pdfminer.six overview: extract_text wiring a resource manager, device and interpreter, the cross-reference and page model, the operator interpreter, font and CMap resolution, layout analysis, and the output devices" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>pdfminer.six overview: entry points wire a resource manager to a device and an interpreter, the interpreter drives fonts and CMaps through the object model, and one analyze pass converts glyph boxes into text.</em></p>

Reading the overview from left to right:

- [extract_text, L147](https://github.com/pdfminer/pdfminer.six/blob/master/pdfminer/high_level.py#L147) opens the file, builds a resource manager and loops the pages.
- [PDFPage.get_pages, L153](https://github.com/pdfminer/pdfminer.six/blob/master/pdfminer/pdfpage.py#L153) yields one `PDFPage` per leaf of the page tree.
- [PDFDocument, L673](https://github.com/pdfminer/pdfminer.six/blob/master/pdfminer/pdfdocument.py#L673) is a lazy object store that finds the cross-reference chain and picks a security handler.
- [PDFStream, L243](https://github.com/pdfminer/pdfminer.six/blob/master/pdfminer/pdftypes.py#L243) keeps encoded bytes until somebody asks for `data`, then runs the filter chain.
- [PDFPageInterpreter, L368](https://github.com/pdfminer/pdfminer.six/blob/master/pdfminer/pdfinterp.py#L368) holds 72 `do_` methods, one per content stream operator, feeding device callbacks.
- [PDFFont, L891](https://github.com/pdfminer/pdfminer.six/blob/master/pdfminer/pdffont.py#L891) exposes `decode`, `char_width` and `to_unichr` so the interpreter never branches on type.
- [CMapDB, L220](https://github.com/pdfminer/pdfminer.six/blob/master/pdfminer/cmapdb.py#L220) loads 148 gzipped JSON character maps and caches code-to-CID and CID-to-Unicode tables.
- [LTLayoutContainer, L697](https://github.com/pdfminer/pdfminer.six/blob/master/pdfminer/layout.py#L697) owns the three grouping passes turning characters into lines, boxes and a reading-order tree.
- [TextConverter, L326](https://github.com/pdfminer/pdfminer.six/blob/master/pdfminer/converter.py#L326) walks the finished page and writes text, a newline per box, a form feed per page.

The detail view breaks that map into individual modules, from the three cross-reference variants to the heap merge.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pdfminer-six/pdfminer-pdfminer-six-architecture.svg" alt="pdfminer.six detail: PSBaseParser, PSStackParser, PDFParser, PDFObjRef and PDFStream, PDFXRef, PDFXRefStream and PDFXRefFallback, the AES-256 handler, PDFPage and create_pages, PDFPageInterpreter, PDFResourceManager, PDFTextState, PDFContentParser, PDFFont, PDFCIDFont, TrueTypeFont, CMap, IdentityCMap, CMapDB, LTChar, LTLayoutContainer, group_objects, group_textboxes, Plane, PDFLayoutAnalyzer, TextConverter and PDFPageAggregator" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>pdfminer.six detail: every node is a real file from the checkout, from the tokenizer underneath the file parser down to the heap that merges text boxes.</em></p>

## One Interpreter, Seventy-Two Operators

`pdfinterp.py` is 1,258 lines, the largest logic module in the package, and most of it is a dispatch table wearing a class. `PDFPageInterpreter` resolves methods by name, so `Tj` becomes `do_Tj`; there are 72 of them, covering text showing, line offsets, the graphics state stack, colour, paths and XObjects. Adding an operator means adding a method.

`process_page` at line 1353 builds the initial matrix directly from `mediabox` and `rotate` in four branches for 0, 90, 180 and 270 degrees, so rotation is never a post-processing step. Then `render_contents` at line 1368 calls `init_resources` to resolve `/Font`, `/ColorSpace` and `/XObject` into maps held on the interpreter, `init_state` to push a fresh `PDFTextState` and `PDFGraphicState`, and `execute` at line 1388 to run the streams. That last one carries a guard that reads like a response to a bug report, tracking stream ids in the current and parent interpreters and refusing to execute a stream already on the call stack, with CWE-835 named in the comment. Form XObjects can contain content streams and content streams can invoke form XObjects, so without it a two-node cycle is infinite recursion.

The tokenizer underneath is shared four ways. `PSBaseParser` at `psparser.py` line 161 scans bytes, `PSStackParser` at line 522 adds the operand stack, `PDFParser` at `pdfparser.py` line 23 handles three keywords, and `PDFContentParser` at `pdfinterp.py` line 257 filters out keywords in operator position. Literals are interned at `psparser.py` lines 98 to 101, so comparing one later is an identity test.

## From Bytes to Characters

`PDFStream.decode` at `pdftypes.py` line 309 applies `/Filter` in declared order: Flate through `zlib.decompress`, then LZW, ASCII85, ASCIIHex, RunLength and CCITT fax, with DCT, JPX and JBIG2 passed through because those are already image bitstreams. Each stage may carry a predictor, TIFF predictor 2 and the PNG family above 10 handled separately, and a corrupt zlib tail falls back to a lenient decompressor. Flate here is plain zlib. If stream size is the problem and you control the producer, [zopfli](/zopfli/) emits deflate that decodes with the same zlib call but takes far longer to produce, [lz4](/lz4/) optimises decode speed over ratio, and [brotli](/brotli/) is the modern entropy coder for anything shipped over the web. pdfminer.six reads only the first of those three, a fair summary of how conservative the file format is.

Fonts are where decoding gets awkward, because a PDF does not store text: it stores byte codes plus a font, and code to glyph to Unicode is three tables. `PDFCIDFont` at `pdffont.py` line 1102 handles the composite case, with `decode` at line 1233 running the code through a `CMap` and `to_unichr` at line 1240 running the CID through a bundled Unicode map. `CMap.decode` at `cmapdb.py` line 90 walks a nested `code2cid` dictionary one byte at a time, descending while the value is a dictionary and emitting when it is an integer, which is how variable-length codes work. `IdentityCMap` at line 121 skips the walk and unpacks two bytes as a CID, with a one-byte sibling at line 130 for simple fonts. `CMapDB.get_cmap` at line 288 short-circuits the four identity names before touching disk; everything else goes through `_load_data` at line 248, which tries `CMAP_PATH` then the package `cmap` directory and checks the resolved path sits inside it before opening, because the name comes from the file being parsed. `TrueTypeFont` at line 726 parses the sfnt directory by hand and supports cmap subtable formats 0, 2, 4, 6, 10 and 12 (line 759).

## From Glyph Boxes to Reading Order: The Build Facts

Layout is where pdfminer.six stops parsing and starts judging, and every judgement is two ratios.

`LTChar` at `layout.py` line 347 computes `adv` at line 369 as textwidth times fontsize times scaling, and `upright` at line 383 flags rotated text.

`LAParams` at line 48 ships seven defaults at lines 78 to 84: `line_overlap` 0.5, `char_margin` 2.0, `line_margin` 0.5, `word_margin` 0.1, `boxes_flow` 0.5, `detect_vertical` off and `all_texts` off. `_validate` at line 96 rejects a `boxes_flow` outside minus one to plus one, a range that is a blend weight between horizontal and vertical position when ordering boxes.

`group_objects` at line 703 is the first pass, and its alignment predicate at lines 722 to 728 is the whole heuristic. Two glyphs join a line when their vertical overlap exceeds the shorter glyph's height times `line_overlap` and their horizontal distance is less than the wider glyph's width times `char_margin`. One threshold normalised by height and one by width, so a page scanned at 72 dots per inch and the same page at 600 behave identically. The vertical predicate at line 744 is the transpose, gated on `detect_vertical`.

`group_textlines` at line 780 drops each line into a `Plane`, the grid-bucketed index at `utils.py` line 738.

`group_textboxes` at line 814 is quadratic on purpose: it builds every pairwise distance, calls `heapq.heapify` at line 876, then repeatedly pops the closest pair and merges it. The distance at line 839 is the union bounding box area minus the two component areas, so a stacked pair scores zero and an overlap scores negative. Before merging, `isany` at line 861 asks whether a third box already sits inside that union, and if so the candidate is pushed back with a skip flag so it can be reconsidered later.

`analyze` at line 907 ties the passes together: split `LTChar` from the rest, group characters into lines, discard empty lines, group lines into boxes, then take one of two paths. With `boxes_flow` at `None` it sorts boxes by bottom-left corner, the simple geometric order; otherwise it builds the group tree, walks it with `IndexAssigner` and sorts by assigned index, which is the mode that handles columns.

## The Closed-Rectangle Test Behind Table Detection

There is no table class in pdfminer.six: searching for the word turns up `PSSymbolTable` and TrueType directory tables, nothing else. What exists is a normalisation step and one geometric test, which is what downstream table extractors build on.

`paint_path` at `converter.py` line 108 joins the first letter of every path segment into a shape string, so a path becomes something like `mlllh`. Line 119 rejects anything not starting with a move, because lines 123 to 125 note that every `re` rectangle operator is rewritten into its `mlllh` equivalent, so a rectangle always arrives as four segments closing on the start point.

Lines 186 to 205 apply the test. The shape must be `mlllh` or `mllll`; `is_closed_loop` at line 189 requires first and last point identical, and `has_square_coordinates` at line 190 requires the axis-aligned pattern, either x0 equals x1 with y1 equals y2 and so on, or the same transposed. When both hold the output is an `LTRect` at line 194 rather than an `LTCurve` at line 207, with the bounding box taken from opposite corners.

That is the whole grid primitive. A ruled cell survives as an `LTRect` you can collect and intersect; a skewed cell degrades to an `LTCurve`, and everything above that is your code.

## Devices, Memory and What Layout Costs

`PDFLayoutAnalyzer` at `converter.py` line 61 is the base every device shares: `render_char` at line 233 resolves the character through `to_unichr`, substitutes a `(cid:N)` placeholder when `PDFUnicodeNotDefined` fires, builds one `LTChar` and returns `adv` so the interpreter can advance the matrix. `end_page` triggers the analyze pass.

`TextConverter` throws most of it away. Its `receive_layout` at line 348 recurses the tree and writes `LTText` content, a newline per `LTTextBox` at line 356 and a form feed at line 363. Its `paint_path` at line 372 is a bare `pass`, because TextConverter is a dummy device meant to save memory and processor time when all you want is text. So `extract_text` never allocates an `LTRect`: asking it about table geometry is asking a device designed not to look. For geometry, use `extract_pages` and `PDFPageAggregator` at line 274.

`fontmetrics.py` at 4,450 lines and `glyphlist.py` at 4,355 are pure data shipped as Python, while `pdfinterp.py` at 1,258 is the largest logic file.

## Honest Limits

Three caveats.

First, layout is a heuristic, not a document model. `LAParams` gives ratios that work on ordinary business documents, and the `high_level.py` docstring is explicit that an empty `LAParams()` is not the same as `None`, because the default constructor still enables the analyze pass while `None` skips it. Multi-column pages, rotated headers and tables spanning page breaks need tuning, and often your own logic on top of the `LTRect` output.

Second, text is lossy by construction. `TextConverter` discards paths entirely, so a scanned page with no text layer returns nothing, and a page drawn with an unusual matrix returns plausible output that may not match the viewer. Neither is a bug; both follow from reading glyph positions instead of intent.

Third, every line number here is pinned to `master` at 0bd9253, and this codebase moves. The diagrams show structure, not state: the failures that matter are a cyclic form XObject, a CMap name that escapes its directory, or a text box merge that never resolves, and none appear as an arrow between two modules.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "pdfminer.six Internals: How LAParams and CMaps Turn Glyph Coordinates Into Text",
  "description": "A verified source walkthrough of pdfminer.six: the 72-operator content interpreter, stream filters, CMap and CID font decoding, and the three grouping passes that produce reading order.",
  "datePublished": "2026-12-22",
  "dateModified": "2026-12-22",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "image": "https://pyshine.com/assets/img/diagrams/pdfminer-six/pdfminer-pdfminer-six-overview-architecture.svg",
  "mainEntityOfPage": "https://pyshine.com/pdfminer-six/",
  "keywords": "pdfminer.six, LAParams, PDFPageInterpreter, CMap, CIDFont, layout analysis, PDF text extraction"
}
</script>
