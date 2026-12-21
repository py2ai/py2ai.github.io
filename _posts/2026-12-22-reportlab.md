---
layout: post
title: "ReportLab Internals: How Canvas and Platypus Turn Python Calls Into PDF Pages"
description: "Inside ReportLab 5.1.0: the Canvas code list, BT to ET operator order, Platypus frame splitting, 72-point units and the twenty-byte cross-reference writer."
date: 2026-12-22
header-img: "img/post-bg.jpg"
permalink: /reportlab/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/reportlab/mrbitbucket-reportlab-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Document Processing]
keywords: ReportLab internals, Python PDF generation, Canvas API, Platypus, BaseDocTemplate, flowables, frames, PDF operators, cross-reference table, document processing
author: "PyShine"
---

Every Python service that has to hand a customer a document eventually hits the same wall: the content exists as data, and the only acceptable delivery format is a PDF that looks identical everywhere. The modern route is HTML plus a headless browser — three hundred megabytes of Chromium, a supervising subprocess, and a print job that sometimes fires before the webfont loads. ReportLab takes the older, duller route: you describe the page in Python and the library writes the PDF operators itself.

It stays in use because two incompatible mental models have to share one file. A canvas is imperative: a current fill colour, a current font, a current transform, and a list of operators that grows in call order. A document is declarative: here is a story of paragraphs and tables, put them on pages and move whatever does not fit. ReportLab ships both, in `reportlab.pdfgen` and `reportlab.platypus`, on one object layer in `reportlab.pdfbase`.

This walkthrough follows the GitHub mirror at `MrBitBucket/reportlab-mirror`, branch `master` — a mirror of the canonical ReportLab source, not upstream, so the blob links point there. The tree reports `Version = "5.1.0"` dated 2026-10-22 and refuses to import before Python 3.10. We read `pdfgen`, `platypus`, `pdfbase` and `lib`: 84 Python modules out of 375 tracked files. Every class, constant and line number below was grep-verified against that checkout.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/reportlab/mrbitbucket-reportlab-overview-architecture.svg" alt="ReportLab overview: the Canvas API in pdfgen feeding text and path objects, BaseDocTemplate and Frame in platypus laying out paragraphs and tables, and PDFDocument with its cross-reference table writing the file" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>ReportLab overview: a story of flowables is placed into frames by a document template, and every placement ends as operator text appended to a canvas page.</em></p>

Reading the overview from left to right:

- [Canvas, L226](https://github.com/MrBitBucket/reportlab-mirror/blob/master/src/reportlab/pdfgen/canvas.py#L226) is the graphics state machine: font, colours, line width, transform, and one growing `_code` list per page.
- [showPage, L642](https://github.com/MrBitBucket/reportlab-mirror/blob/master/src/reportlab/pdfgen/canvas.py#L642) seals that list into a `PDFPage`, hands it to the document, and calls `_startPage` at line 727.
- [PDFTextObject, L355](https://github.com/MrBitBucket/reportlab-mirror/blob/master/src/reportlab/pdfgen/textobject.py#L355) exists because PDF text must be bracketed: its code list starts life as `['BT']` at line 367.
- [Frame, L21](https://github.com/MrBitBucket/reportlab-mirror/blob/master/src/reportlab/platypus/frames.py#L21) is the rectangle a story is poured into, with six-point padding per side.
- [Frame.split, L220](https://github.com/MrBitBucket/reportlab-mirror/blob/master/src/reportlab/platypus/frames.py#L220) decides how much of an oversized flowable survives on this page.
- [BaseDocTemplate, L424](https://github.com/MrBitBucket/reportlab-mirror/blob/master/src/reportlab/platypus/doctemplate.py#L424) owns page templates, margins and `allowSplitting`, and drives the build loop.
- [handle_flowable, L898](https://github.com/MrBitBucket/reportlab-mirror/blob/master/src/reportlab/platypus/doctemplate.py#L898) is the per-item decision: add it, split it, or move the frame.
- [Paragraph.wrap, L1908](https://github.com/MrBitBucket/reportlab-mirror/blob/master/src/reportlab/platypus/paragraph.py#L1908) computes two available widths, first line and later lines.
- [inch, L14](https://github.com/MrBitBucket/reportlab-mirror/blob/master/src/reportlab/lib/units.py#L14) is where units begin: the constant is `72.0`, and every other length derives from it.

The detail view expands those nine boxes into 34 nodes across five groups, from the operator chain down to the trailer.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/reportlab/mrbitbucket-reportlab-architecture.svg" alt="ReportLab detail: Canvas and its page lifecycle, PDFTextObject and the text operator chain, path objects and image XObjects, BaseDocTemplate with PageTemplate and Frame.split, the flowable library, PDFDocument with streams and cross-reference table, and the units and styles helpers" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>ReportLab detail: every node is a real module or class from the mirror, from `_getFragWords` to `PDFTrailer`.</em></p>

## One Text Run, One Fixed Operator Order

Start with the smallest call: `canvas.drawString(x, y, "hello")`. At line 1613 of `canvas.py` it asks `bidiShapedText` for the visual string, calls `beginText` at line 1617, optionally sets a render mode and character spacing, calls `textLine` once, undoes those optional settings, and calls `drawText` at line 1825. `drawText` at line 1829 is one statement: append `str(aTextObject.getCode())` to the page code list, because the text object is a temporary buffer that compiles itself into a single PDF string.

The buffer's contents are the contract. `PDFTextObject.__init__` seeds the list with `BT` at line 367. `setTextOrigin` at line 390 appends a text matrix, positive-y or negative-y depending on the canvas `bottomup` flag. `setFont` at line 492 appends `Tf` and `TL` together, defaulting the leading to 1.2 times the size at line 500. `moveCursor` at line 414 appends `Td` and merges with a previous `Td` rather than emitting two. `textLine` at line 699 advances the tracked cursor by the leading and appends the text plus `T*`. Finally `getCode` at line 383 appends `ET` and joins the list with single spaces. One hello is `BT`, matrix, font and leading, text-show, `T*`, `ET`; the class exists because PDF forbids anything between the first and the last of those.

The text-show operator depends on font type: for a TrueType face `_formatText` at line 566 emits `Tj` for a single cluster at line 605, or a bracketed `TJ` array at line 607 when spacing has to be expressed as numeric adjustments. Unicode subsets, shaping offsets and rise are folded into that one string, and nothing later in the page stream knows which glyphs were involved. Drawing a chart through ReportLab's own primitives rather than a plotting library means owning that operator soup — a different trade-off from [Plotly](/plotly/), which hands you a figure object, or [Altair](/altair/), where the output is a Vega specification.

## A Story, Some Frames, and One Conversation About Height

Platypus inverts the API: you build a list of flowables and hand it to `BaseDocTemplate.build`, which pulls from the front until the list is empty. The defaults are a literal dictionary at line 480 of `doctemplate.py` — `pagesize` is the configured default, all four margins are one `inch`, and `allowSplitting` is 1. `SimpleDocTemplate` at line 1284 forbids `pageTemplates` at line 1293 because it builds one template and one frame from the margins for you.

The interesting method is `handle_flowable` at line 898, a three-way branch. A `PageBreak` is never drawn; it is applied as an action at line 914. A normal flowable is offered to the frame with `frame.add(f, canv, trySplit=self.allowSplitting)` at line 932. If that returns false the template asks `frame.split(f, canv)` at line 940 for pieces, and if the first piece does not fit you get a `LayoutError` naming page, frame and flowable at line 947 — the library will not loop forever. If nothing can be split, the flowable is marked `_postponed` and pushed back to the front of the story at line 968 after the frame ends.

`Frame.split` at line 220 is a handful of lines of arithmetic: start at the cursor `_y`, subtract the bottom edge `_y1p`, subtract the flowable's `spaceBefore` unless the cursor is at the top, and clamp the attached-space subtraction at zero when overlap is enabled. The result `h` is the space actually available; if it is zero or negative and the flowable is not zero-sized, the answer is an empty list at lines 230 and 231. Otherwise the frame calls `flowable.split(self._aW, h)` at line 235, having attached itself and the canvas first and detaching both in a `finally` block. No global pass, no constraint solver: each item is measured against the space left in one rectangle, and the leftover returns to the story.

That is why `frames.py` is 268 lines while `doctemplate.py` is 1,408 and `paragraph.py` is 3,050: the cleverness is pushed into the flowables. `Paragraph.wrap` at line 1908 turns the available width into two numbers, one for the first line after the indent and one for later lines, then dispatches to `breakLines` or `breakLinesCJK` at lines 1921 and 1923. The breaker is driven by `_getFragWords` at line 700, which flattens styled fragments into measured words; height is lines times leading, or ascent minus descent when `autoLeading` is set to `min`.

## From 72 Points to a Cross-Reference Table: The Build Facts

The unit system is four assignments. In `lib/units.py` line 14, `inch = 72.0`. Line 15, `cm = inch / 2.54`. Line 16, `mm = cm * 0.1`. Line 17, `pica = 12.0`. There is no rounding table in the hot path; `toLength` at line 19 only parses strings like `"3cm"` in user-facing configuration. A4 is then literally arithmetic: line 18 of `lib/pagesizes.py` defines `A4 = (210*mm, 297*mm)`, which is 595.27 by 841.89 points, and `LETTER` at line 51 is `(8.5*inch, 11*inch)`.

Two defaults decide what you get if you pass nothing. `rl_settings.py` sets `defaultPageSize = 'A4'` and `canvas_basefontname = 'Helvetica'`, and `Canvas.__init__` resolves a `pagesize` of `None` to the configured default at line 311. The same constructor sets an initial font size of 12 at line 315 and an initial leading of `size * 1.2` at line 316, so an untouched canvas is already positioned at 14.4 points of leading. `BaseDocTemplate` then pulls one inch off each edge at line 483, which leaves an A4 text frame of 451.27 by 697.89 points before any padding; each `Frame` takes six points off every side at line 53.

The page lifecycle is a save-and-reset, not a scroll. `showPage` at line 642 builds a `pdfdoc.PDFPage`, copies `pagewidth` and `pageheight` from the canvas page size, sets rotation, image flag, transition and compression, then assembles the stream as `self._psCommandsBeforePage + [self._preamble] + code + self._psCommandsAfterPage` at line 715 before adding the page at line 722. `_startPage` at line 727 increments the page number, restarts the accumulators, reinitialises the graphics state and empties the state stack, so the next draw starts from a clean machine.

The object layer under that is a small hierarchy that knows how to serialise itself. `PDFDocument` at line 111 owns the objects, page list and font resources, and `format` at line 56 is the dispatcher that turns any PDF object into bytes. `PDFStream` at line 773 wraps compressed content, `PDFPage` at line 1097 is the page dictionary, and `PDFCrossReferenceTable` at line 948 collects subsections and prefixes them with the literal `xref` at line 958. Entries are fixed width: the free head entry is `0000000000 65535 f ` at line 926, and every real object becomes `%0.10d %0.5d n ` at line 940 — twenty bytes, a ten-digit offset, a five-digit generation, a type letter. `PDFTrailer` at line 964 refuses to exist without `Size` and `Root`, and its `format` at line 975 emits `trailer`, the dictionary, `startxref`, the offset and `%%EOF` in that order.

Fonts and images are where real parsing happens. `pdfmetrics.Font` at line 351 answers `stringWidth` at line 376 from a width table, and the module-level `stringWidth` at line 779 is what the canvas calls for every measurement. TrueType faces go through `TTFontFile` at line 417, which splits a string into subset runs via `splitString` at line 23. Images go through `pdfgen/pdfimages.py`, which asks `readJPEGInfo` at line 223 of `pdfbase/pdfutils.py` for pixel dimensions straight out of the JPEG header, and `_chunker` at line 17 to fold base85 output into sixty-character lines. When the image was produced elsewhere, the correctness of those dimensions is somebody else's problem — the boundary that [Pillow internals](/pillow/) spends its time defending.

## Honest Limits

Three things the source will not do for you. First, there is no layout solver: `handle_flowable` tries one frame, one split, and gives up with a `LayoutError`, so an unbreakable table taller than the page is a bug you fix in your data.

Second, the canvas and the text object share mutable state. The docstring of `PDFTextObject` warns that PDF is not multi-threaded and that parallel text objects are unsupported, and nothing enforces it; two text objects at once silently interleave their operators. Related, the defaults are sticky and A4-shaped: `defaultPageSize` is a module-level setting, so a process rendering both US letters and European invoices must pass `pagesize` every time.

Third, this is a mirror, and version 5.1.0 is a snapshot: the line numbers are pinned to one commit, and ReportLab's layout code has been reorganised across major releases. What the source does establish is that PDF generation is bookkeeping all the way down: a code list that starts with `BT`, a frame that subtracts padding before it subtracts `spaceBefore`, a leading that is 1.2 times the size, an inch that is 72 points, and a cross-reference entry that is exactly twenty bytes.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "ReportLab Internals: How Canvas and Platypus Turn Python Calls Into PDF Pages",
  "description": "A grep-verified source tour of ReportLab 5.1.0: the Canvas code list, the BT to ET operator order, Platypus frame splitting, 72-point units and the fixed-width cross-reference writer.",
  "datePublished": "2026-12-22",
  "dateModified": "2026-12-22",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "image": "https://pyshine.com/assets/img/diagrams/reportlab/mrbitbucket-reportlab-overview-architecture.svg",
  "mainEntityOfPage": "https://pyshine.com/reportlab/",
  "keywords": "ReportLab, Canvas, Platypus, BaseDocTemplate, flowables, frames, PDF operators, cross-reference table"
}
</script>
