---
layout: post
title: "WeasyPrint Internals: How HTML and CSS Become a Paginated PDF"
description: "Inside WeasyPrint 70.0: 221 CSS property defaults, 31 box classes, eight repagination passes, six table width groups and the pydyf streams that write the PDF."
date: 2026-12-22
header-img: "img/post-bg.jpg"
permalink: /weasyprint/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/weasyprint/kozea-weasyprint-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Document Processing]
keywords: WeasyPrint internals, HTML to PDF, CSS cascade, box tree, page break, table layout, pydyf, font subsetting, HarfBuzz, pagination
author: "PyShine"
---

Every team that has to emit an invoice, a payslip or a monthly statement eventually prints a web page to PDF. The fast route is a headless browser: a few hundred megabytes of Chromium, a subprocess to supervise, and a race where the print fires before the webfont has loaded. WeasyPrint takes the other route. It parses the same HTML and CSS, builds the box tree a browser would build, lays that tree out on real page boxes, and writes the PDF bytes itself through pydyf. Version 70.0 is 69 Python files inside the package, BSD-3-Clause, on Python 3.11 or newer, with eight runtime dependencies: pydyf, cffi, tinyhtml5, tinycss2, cssselect2, Pyphen, Pillow and fontTools. No Chromium, no Node, no shell escape.

The problem it answers is not "render HTML". A browser knows one continuous scroll; a printed document knows pages, margin boxes, running headers, footnotes and page counters. The string "Page 3 of 7" only exists once you know there are seven pages, and adding one page can change the height of a running header, which can add another page. That circular dependency is where naive HTML-to-PDF attempts fall over, and it is why the layout stage is allowed to run more than once.

We cloned `main` at commit 99a3b87 and read the four packages that carry the design: `css`, `formatting_structure`, `layout` and `pdf`, out of 213 tree entries. Every path, symbol and line number below was grep-verified against that checkout, so nothing here is inferred from the documentation. If your interest is the request side — the view that produces the markup in the first place — [Flask internals](/flask-source/) covers that half; this post covers what happens after the response body exists.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/weasyprint/kozea-weasyprint-overview-architecture.svg" alt="WeasyPrint overview: Document.render building a style context, initial property values feeding the box tree, layout_document paginating through block and table layout, and pydyf streams plus font subsetting writing the PDF" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>WeasyPrint overview: styles resolve into a box tree, the box tree is paginated into page boxes, and the page boxes are painted into pydyf streams with subsetted fonts.</em></p>

Reading the overview from left to right:

- [INITIAL_VALUES, L12](https://github.com/Kozea/WeasyPrint/blob/main/weasyprint/css/properties.py#L12) is the whole vocabulary: 221 entries, each one either a literal, a named tuple dimension or a parsed colour object.
- [KNOWN_PROPERTIES, L297](https://github.com/Kozea/WeasyPrint/blob/main/weasyprint/css/properties.py#L297) derives the accepted property set from those 221 keys by turning underscores into hyphens, so adding a default is the same act as registering a property.
- [declaration_precedence, L603](https://github.com/Kozea/WeasyPrint/blob/main/weasyprint/css/__init__.py#L603) returns an integer from 1 to 5 for the cascade, which is the entire ordering rule for user agent, user and author declarations.
- [Box, L58](https://github.com/Kozea/WeasyPrint/blob/main/weasyprint/formatting_structure/boxes.py#L58) is the root of 31 classes and 82 methods that describe block, inline, table, flex, grid, page and footnote boxes.
- [layout_document, L51](https://github.com/Kozea/WeasyPrint/blob/main/weasyprint/layout/__init__.py#L51) is the retry loop, with `max_loops=8`, that re-runs pagination until the page count stops moving.
- [block_level_page_break, L949](https://github.com/Kozea/WeasyPrint/blob/main/weasyprint/layout/block.py#L949) resolves break-after against break-before at a margin, using a fixed priority table rather than a numeric weight.
- [distribute_excess_width, L846](https://github.com/Kozea/WeasyPrint/blob/main/weasyprint/layout/table.py#L846) hands leftover table width to six column groups, taken one group at a time exactly as the tables spec orders them.
- [Stream, L14](https://github.com/Kozea/WeasyPrint/blob/main/weasyprint/pdf/stream.py#L14) subclasses `pydyf.Stream` and keeps a stack of `Matrix` objects so the current transform is never re-derived from raw output.
- [build_fonts_dictionary, L313](https://github.com/Kozea/WeasyPrint/blob/main/weasyprint/pdf/fonts.py#L313) embeds only the glyphs a document touched, through HarfBuzz subsetting with a fontTools path behind it.

The detail view unpacks those nine boxes into 33 nodes across six groups, from shorthand expansion down to the font subsetting flags.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/weasyprint/kozea-weasyprint-architecture.svg" alt="WeasyPrint detail: StyleFor and the property tables, shorthands and units, the box class family, PageMaker and make_page, block and table and grid layout, and generate_pdf with Stream, font subsetting and PDF tags" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>WeasyPrint detail: every node is a real file or class from the checkout, from the 221-entry property table down to the HarfBuzz subset flags.</em></p>

## The Cascade Is Five Integers and a Cache

CSS looks open-ended until you read how few numbers actually decide a declaration. `declaration_precedence` at `css/__init__.py` line 603 is thirteen lines long and returns 1 for user agent, 2 for user, 3 for author, 4 for author with importance and 5 for user with importance. Higher wins, and the rest is sort keys. `StyleFor` at line 60 then caches the computed style per element and pseudo element, because selector matching is the expensive half and layout asks for the same style repeatedly.

The property data is deliberately boring. `INITIAL_VALUES` at `css/properties.py` line 12 holds 221 keys, from `bottom` and `clear` through the whole background and border group to the proprietary `anchor` and `lang`. `KNOWN_PROPERTIES` at line 297 is derived, not maintained by hand. `INHERITED` at line 308 is a separate set of 50 names, and the comment above it explains the omission that matters: shorthands are not listed because they are expanded before inheritance is considered. Two smaller tables finish the picture — `INITIAL_NOT_COMPUTED` at line 397 lists 16 properties whose initial value cannot be computed without layout, including `display` and every border width, and `TABLE_WRAPPER_BOX_PROPERTIES` at line 365 lists the 26 names that get pushed from a table to its anonymous wrapper.

Between the token stream and those tables sits `css/validation/properties.py`, 2,165 lines of 142 validator functions, one per longhand, each of which returns `None` when a declaration is rejected. `expanders.py` in the same directory splits shorthands such as `margin`, `border` and `background` into the longhands the cascade stores. Lengths land in `css/units.py` line 19, where `LENGTHS_TO_PIXELS` fixes one inch at 96 pixels and derives the rest: a point is 1/0.75 of a pixel, a centimetre is 96/2.54, a quarter millimetre is 96/25.4/4. That single table is why a `12pt` body text is exactly 16 pixels tall in the box tree. The user agent sheet itself is not Python: `html.py` line 27 parses three packaged CSS files, `html5_ua.css`, `html5_ua_form.css` and `html5_ph.css`, into CSS objects at import time.

## Where a Page Actually Breaks

Pagination lives in `layout/`. `layout_document` at `layout/__init__.py` line 51 builds one `PageMaker` from the root box, then loops up to `max_loops=8` times calling `make_pages`. After each pass it compares the page total it just measured against the value every page recorded, and re-runs if any page reported that its content changed or that its page count was wanted. That is the answer to "Page 3 of 7": the counter exists in the style, the style is recomputed, and the loop terminates only when the total is stable. `PageMaker` at `layout/page.py` line 106 carries the state that survives a pass — `resume_at`, `next_page`, `right_page`, counter values, counter scopes and page groups — and `make_page` at line 720 turns that state into one page.

Inside a page, `block_container_layout` at `layout/block.py` line 662 walks children in flow and records where a break would be legal. When a margin is crossed, `block_level_page_break` at line 949 reads `break_after` from everything before it and `break_before` from everything after it, then applies a literal priority list: `left`, `right`, `recto` and `verso` always win, `page` beats `avoid` and `auto`, and `avoid` beats `auto`. If the result is `avoid`, `find_earlier_page_break` at line 995 walks back through the children to find the previous legal break, using the `orphans` and `widows` values it reads off the first line box. Margin collapsing is three lines: `collapse_margin` at line 925 takes the maximum of the positive adjoining margins and adds the minimum of the negative ones, with a leading zero so that neither `max` nor `min` sees an empty sequence.

## Six Groups Decide How Wide a Column Is

Table layout is where CSS most resembles a committee. `auto_table_layout` at `layout/table.py` line 710 builds the cell grid, measures each column against the intrinsic minimum and maximum widths from `layout/preferred.py`, and then calls `distribute_excess_width` at line 846 to hand out whatever space is left over. That function is a sequence of six filters, each one tried only if the previous found no candidates: unconstrained columns without a percentage and with a positive max content width, then unconstrained columns without a percentage, then constrained columns without a percentage, then columns with a percentage, then any non-empty column, then every column. Within the first and third groups the excess is spread in proportion to max content width; within the fourth, in proportion to the percentage. `fixed_table_layout` at line 624 handles the other mode, and `collapse_table_borders` at line 919 resolves shared borders on the grid.

The shape is familiar: a request in [Django internals](/django/) also passes through explicit stages, each one narrowing what is still possible; here the thing being narrowed is column width.

## From 221 Property Defaults to a Font Subset: The Build Facts

The size distribution is the clearest statement of where the work is. Inside `weasyprint/`, 69 Python files. The largest are `css/__init__.py` at 1,901 lines, `layout/grid.py` at 1,490, `formatting_structure/build.py` at 1,333, `layout/inline.py` at 1,246, `css/validation/expanders.py` at 1,140, `layout/block.py` at 1,130, `layout/table.py` at 1,109, `layout/page.py` at 994 and `formatting_structure/boxes.py` at 970. By contrast `css/properties.py` is 414 lines and `pdf/stream.py` is 339: the tables are declarative, the layout code is procedural.

The box class tree is flat by design rather than deep. `Box` at `formatting_structure/boxes.py` line 58 holds the style, the element tag, the bookmark label and the page values. `ParentBox` at line 428 adds a children list. `BlockBox` at line 539 and `LineBox` at line 548 split the flow cases, `TableBox` at line 739 and `TableCellBox` at line 848 cover the table family, and `PageBox` at line 875 together with `MarginBox` at line 905 carry the page. `PSEUDO_ELEMENTS` in `css/__init__.py` line 47 is a frozenset of eleven names; `PAGE_MARGIN_BOXES` at line 50 is a frozenset of eighteen, the sixteen margin box slots plus `footnote` and `note-area`.

The PDF side is thin because `pydyf` does the serialising. `generate_pdf` at `pdf/__init__.py` line 120 creates a `pydyf.PDF`, a resources dictionary with `ExtGState`, `XObject`, `Pattern` and `Shading` sub-dictionaries, and one page dictionary per page with a `MediaBox` built from four numbers. `Stream` at `pdf/stream.py` line 14 pushes and pops a `Matrix` with every `q` and `Q`, and caches the current colour, alpha and font size so repeated text runs emit no redundant operators. Fonts are where the real arithmetic hides: `Font.subset` at `pdf/fonts.py` line 210 checks the HarfBuzz version and only uses the HarfBuzz subsetter at 4.1.0 or above, otherwise falling back to `fontTools.subset`. The HarfBuzz path sets `RETAIN_GIDS`, `PASSTHROUGH_UNRECOGNIZED` and `DESUBROUTINIZE`, plus `NOTDEF_OUTLINE` when hinting is kept, and drops the table tags in `HB_SUBSET_SETS_DROP_TABLE_TAG`. When documents load remote images or stylesheets, that work goes through a caller-supplied fetcher; the retry and timeout rules worth borrowing for it are the ones in [httpx internals](/httpx/).

## Honest Limits

Four caveats. First, there is no scripting engine: no JavaScript, no dynamic DOM, so a chart library that draws on load renders as an empty box. Second, the eight-pass repagination bound is a real bound — a document whose header height depends on its own final page count can settle on a total that is close but not provably correct, and the loop simply stops.

Third, font behaviour depends on the machine. WeasyPrint reaches Pango and HarfBuzz through cffi, so the PDF you get is a function of the fonts installed where it ran; a container with no fonts produces a very different document. Fourth, the line numbers here are pinned to `main` at version 70.0, and this is a codebase that ships majors quickly — the constants in `properties.py` and `units.py` have moved before and will move again.

The diagrams show static structure, not runtime state. What the source does prove is that a paginated renderer is mostly bookkeeping: 221 defaults, 50 inherited names, 142 validators, five precedence integers, six column groups, eight retry passes, and a stream that remembers its own transform.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "WeasyPrint Internals: How HTML and CSS Become a Paginated PDF",
  "description": "A verified source walkthrough of WeasyPrint 70.0: the CSS cascade in five precedence integers, the 31-class box tree, eight-pass repagination, six-group table width distribution and pydyf stream output.",
  "datePublished": "2026-12-22",
  "dateModified": "2026-12-22",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "image": "https://pyshine.com/assets/img/diagrams/weasyprint/kozea-weasyprint-overview-architecture.svg",
  "mainEntityOfPage": "https://pyshine.com/weasyprint/",
  "keywords": "WeasyPrint, HTML to PDF, CSS cascade, box tree, pagination, table layout, pydyf, HarfBuzz subsetting"
}
</script>
