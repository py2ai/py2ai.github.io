---
layout: post
title: "XlsxWriter Internals: How Python Writes a Real .xlsx File From Scratch"
description: "A source tour of XlsxWriter: how Worksheet, Packager and the XMLwriter escaping rules turn cell writes into OOXML parts and a real zipped .xlsx file."
date: 2026-12-22
header-img: "img/post-bg.jpg"
permalink: /xlsxwriter/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/xlsxwriter/jmcnamara-xlsxwriter-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Document Processing]
keywords: XlsxWriter, xlsx, Excel, OOXML, shared strings, Python spreadsheet, openpyxl alternative
author: "PyShine"
---

Your service has to hand back a spreadsheet. You add XlsxWriter, write eleven lines, and a real .xlsx lands on disk that opens in Excel and LibreOffice without complaint. Then the interesting failures arrive. A cell holding a long product description comes back truncated. A string containing an ampersand renders as a visible escape sequence. A two million row import quietly throws rows away. Excel announces the file is corrupt and offers to repair it. Every one of those symptoms is a decision made in one specific Python file, and the library is small enough to read.

XlsxWriter is not a wrapper. It does not drive Excel, it does not start from a template, and it does not link against a C library. Version 3.3.7 is pure Python: 44 modules inside the `xlsxwriter` package, 8,887 lines in `worksheet.py` alone, and nothing imported at runtime outside the standard library. Its entire job is to append strings to file handles and then zip the result. When people say an xlsx file is just XML inside a zip archive, this is the codebase that takes the sentence literally and builds the archive member by member.

The tour below moves in one direction only, because the library only moves in one direction: Python objects first, XML second, zip last. Nothing is ever read back. What deserves attention is how hard the hot path is flattened for speed, down to caching column letters in a module level dictionary and skipping the escaper when a string contains nothing to escape.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/xlsxwriter/jmcnamara-xlsxwriter-overview-architecture.svg" alt="XlsxWriter architecture overview: Workbook, Worksheet, Format, SharedStringTable and XMLwriter feeding Packager and the final xlsx zip archive" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The overview: user code enters through Workbook, cells and styles accumulate in Worksheet and Format, strings intern into one SharedStringTable, and Packager drives the part writers before the zip is closed.</em></p>

Reading the overview from left to right:

- [Workbook.\_store\_workbook, L896](https://github.com/jmcnamara/XlsxWriter/blob/main/xlsxwriter/workbook.py#L896) opens the real archive with `ZipFile` in deflated mode and `allowZip64`, only after every part has already been written to a temporary file.
- [Packager.\_create\_package, L142](https://github.com/jmcnamara/XlsxWriter/blob/main/xlsxwriter/packager.py#L142) calls 31 part writers in a fixed order, so the content type map exists before anything that points at it.
- [Worksheet.\_assemble\_xml\_file, L5251](https://github.com/jmcnamara/XlsxWriter/blob/main/xlsxwriter/worksheet.py#L5251) writes the XML declaration, the worksheet root, then the `dimension`, `sheetViews` and sheet data children.
- [Worksheet.\_write\_string, L926](https://github.com/jmcnamara/XlsxWriter/blob/main/xlsxwriter/worksheet.py#L926) is the hot path: bounds check, the 32,767 UTF-16 unit test, then either a shared string index or an inline string.
- [SharedStringTable.\_get\_shared\_string\_index, L120](https://github.com/jmcnamara/XlsxWriter/blob/main/xlsxwriter/sharedstrings.py#L120) keeps one dictionary for the entire workbook, so a label you write a million times costs one stored string.
- [Worksheet.\_check\_dimensions, L5351](https://github.com/jmcnamara/XlsxWriter/blob/main/xlsxwriter/worksheet.py#L5351) is where 1,048,576 rows and 16,384 columns are enforced, returning a negative code instead of raising.
- [XMLwriter.\_escape\_attributes, L185](https://github.com/jmcnamara/XlsxWriter/blob/main/xlsxwriter/xmlwriter.py#L185) does all of the escaping, behind a precompiled regex that returns the input untouched when there is nothing special in it.
- [Styles.\_write\_num\_fmts, L138](https://github.com/jmcnamara/XlsxWriter/blob/main/xlsxwriter/styles.py#L138) starts custom number formats at id 164, because Excel reserves 0 to 163 for built-in formats.
- [ContentTypes part table, L24](https://github.com/jmcnamara/XlsxWriter/blob/main/xlsxwriter/contenttypes.py#L24) is the literal part name to content type map that turns a folder of XML into an OPC package.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/xlsxwriter/jmcnamara-xlsxwriter-architecture.svg" alt="XlsxWriter detailed architecture: 30 modules grouped into public API, cell model, string and escaping layer, OOXML part writers, drawing and charts, and the zip container" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: 30 boxes in six layers, with Packager at the centre calling every part writer and Workbook owning the only object that touches the filesystem archive.</em></p>

## The stage chain from a write call to a zip member

`worksheet.write()` is deliberately thin. A decorator rewrites A1 style arguments into zero indexed row and column pairs, then dispatches on the Python type of the value to `_write_string`, `_write_number`, `_write_formula` and friends. Each of them does the same three things: check the coordinates, normalise the payload, and store a small tuple in the sheet's cell table. A string cell becomes `CellStringTuple(string_index, cell_format)`, where the first element is an integer when the string is shared and the raw string when it is inline. No XML exists at this point; the sheet is a data structure.

`Workbook.close()` is where the sequence starts. `_store_workbook` first runs the preparation passes that need a whole workbook view: shared string sorting, VML element preparation, defined names, drawings, cached chart data, tables, pivot tables and metadata links. Only then does it call `Packager._create_package`, which walks its 31 writers and returns a list of tuples of the form (temporary file, member name in the archive, is binary). If the workbook is in the default mode those temporary files came from `tempfile.mkstemp` in the packager; in `in_memory` mode the same slot holds a `StringIO`.

The last step is the zip itself. In memory the code builds a `ZipInfo` with the timestamp tuple (1980, 1, 1, 0, 0, 0). On disk it instead calls `os.utime` with 31 January 1980 and lets the zip writer copy the timestamp off the file, because a source comment notes that the ideal 1 January value has portability problems on some filesystems. That is the level of detail here, and it explains why the test suite can compare generated files against stored reference archives.

The result lands in `xl/worksheets/sheet1.xml` after one decision: `_assemble_xml_file` checks `constant_memory` and either walks the in-memory table or replays the temporary row file opened when the worksheet was constructed. The element sequence is identical either way.

## From one Workbook object to 31 OPC parts

The most useful number in the codebase is not in the documentation: `_create_package` makes exactly 31 calls before returning. The order is not alphabetical and not accidental. Content types and both relationship files go first, because they are the index that Excel reads before it knows what the archive contains. Then worksheets, chartsheets and workbook, then charts, drawings, VML drawings, comments, tables, pivot tables and pivot caches, then shared strings, styles, custom properties and the theme, then a second round of relationship files for the parts that were just created. Images, VBA projects and their signatures come next, and the document property parts plus metadata, the feature property bag and the rich value parts close the sequence.

Two of those writers can decline to write anything. `_write_shared_strings_file` returns immediately when the shared string table count is zero, which is why a number-only workbook has no `sharedStrings.xml` at all, and the content type map is built to match.

So the shape of the output is data dependent rather than fixed. A minimal workbook still ships the content type map, the root relationships, the workbook relationships, `xl/workbook.xml`, `xl/worksheets/sheet1.xml`, `xl/styles.xml`, `xl/theme/theme1.xml` and the two document property parts. Add a chart and the packager also emits a drawing part, a chart part and the relationships connecting them to the sheet. Add a comment and a legacy VML drawing appears beside the comment part.

If the rows you are writing arrived as a columnar frame, the read side of this story is covered elsewhere on this site: the [polars](/polars/) and [arrow](/arrow/) tours explain where those null bitmaps and offset buffers come from, and the [duckdb](/duckdb/) tour covers querying them before they ever reach a spreadsheet.

## Strings, two thresholds and three escapers

Text is where most of the subtlety lives, because Excel's format has three separate string representations and XlsxWriter has to pick one per cell.

The first threshold is the length limit. `Worksheet._write_string` refuses to run the slow UTF-16 measurement on every string; it only calls the length helper when the Python length exceeds half of 32,767, on the reasoning that a string shorter than 16,383 characters cannot possibly exceed the limit in UTF-16 units. When the real check does fire, truncation walks the string character by character, counting two units for anything above U+FFFF, so an emoji at the boundary is dropped whole rather than split into a lone surrogate. The call returns a negative code for a truncated string, and this is the single most commonly ignored return value in the library: Excel will never tell you that the cell was shortened, because the file is perfectly valid.

The second threshold is shared versus inline. In the default mode every string goes through the workbook-wide shared string table, a dictionary from string to integer with a running `count` and a separate `unique_count` that both end up on the `sst` element. Rich strings live in a second dictionary, and the comment above it explains why: a plain string that happens to look like rich string XML must not be merged with a genuine rich string. At close time the dictionary is inverted into a flat array indexed by the assigned integers. In `constant_memory` mode none of that is possible, because holding every string until close defeats the purpose, so the cell stores the string itself and the writer emits an inline string element with a `t="inlineStr"` attribute instead.

The third piece is escaping, and it is three routines rather than one. Attribute escaping handles ampersand, double quote, less than, greater than and newline, with newline written as a numeric character reference. Data escaping deliberately omits the double quote, with a comment noting that Excel does not escape quotes in data sections. Control character escaping rewrites the bytes Excel rejects into an underscore-x-four-hex-digits form, and before doing so it rewrites any existing sequence of that shape by doubling its leading underscore, so a literal escape looking string survives a round trip. All three share one precompiled character class, and each returns early when the search finds nothing. That early return, not any clever algorithm, is why the writer keeps up with pandas.

## Formats are integers in disguise

A `Format` object from `add_format()` is mutable and lazily indexed. You call `set_bold()` and `set_num_format()`, hand it to a cell write, and keep mutating it if you like. Nothing is serialised at that moment. At close, `_prepare_format_properties` splits the collected formats into cell formats and differential formats, sorts them back into creation order, assigns font, fill, border and number format indexes, and only then hands the list to the style sheet writer. Custom number format codes get ids starting at 164 for the same reason the built-in ones occupy 0 to 163. A workbook that uses one bold header and one currency column ends up with a short `cellXfs` table, and every cell in every sheet carries an integer pointing into it. Formatting is not stored per cell; the integer is.

## Honest Limits

XlsxWriter writes. It cannot open an existing workbook, read a cell, or modify a file in place, and if your workflow needs any of those you want a different library or a second pass through a reader. Formula cells store the formula string and whatever cached value you pass; nothing is evaluated, so a consumer that does not recalculate will show your placeholder number.

`constant_memory` mode is a real trade, not a flag to set by habit. Rows must be written in ascending order, writing to an already flushed row returns an error code rather than raising, and pivot tables cannot reference a sheet written that way. The default mode keeps the whole cell table plus the full shared string table in memory until close, which is fine for reports and bad for a hundred million cells of log text.

Then there are the format's own edges: the 32,767 unit limit, the 1,048,576 by 16,384 grid, the 1900 leap year bug that the date converter deliberately reproduces, and the escaping rules that exist only because the target application is fussy. None of them are XlsxWriter's inventions, and all of them are visible in about two hundred lines of `xmlwriter.py`, which is a good place to start reading if you only have an afternoon.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "XlsxWriter Internals: How Python Writes a Real .xlsx File From Scratch",
  "datePublished": "2026-12-22",
  "author": {"@type": "Organization", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "mainEntityOfPage": "https://pyshine.com/xlsxwriter/",
  "about": ["XlsxWriter", "OOXML", "Excel", "Python"]
}
</script>
