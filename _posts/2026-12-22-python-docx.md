---
layout: post
title: "python-docx Internals: How a .docx File Is Read, Edited and Written Back"
description: "A source tour of python-docx 1.2.0: the OPC package and its rels graph, the oxml class lookup, 120 element registrations, and EMU length conversion."
date: 2026-12-22
header-img: "img/post-bg.jpg"
permalink: /python-docx/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/python-docx/python-openxml-python-docx-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Document Processing]
keywords: python-docx internals, OOXML, docx from Python, OPC package, oxml element classes, EMU length units, style inheritance, Word document generation
author: "PyShine"
---

The bug report always has the same shape. Someone builds a contract template with python-docx, runs it for a thousand customers, and one document comes back with a heading that refuses to shrink. They set `font.size` on the run, the run reports 8.5 points, and Word still renders 14. The explanation is not in the API reference: a .docx has no single text stream to edit. It has a zip of XML parts, a relationship graph that names them, and a style chain where every property is optional.

python-docx does not hide that structure. It gives you a Python object per XML element, and those objects delegate back to the part that owns them. Once you accept that, the odd behaviours turn into arithmetic: assigning `None` to a font property deletes an element rather than writing false, so the value falls back to the style hierarchy; a picture needs a length because pixels and DPI are converted into English Metric Units before anything is written.

We cloned `master` at commit e45454602b53, version 1.2.0: 95 modules and 12,679 lines under `src/docx`, plus 59 test modules. Every symbol and line number below was grep-verified in that checkout, and both diagrams were rendered from the same tree.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/python-docx/python-openxml-python-docx-overview-architecture.svg" alt="python-docx overview: a script calls Document(), the package opens as a zip, parts are unmarshalled through a relationship graph, one lxml parser builds custom element classes, and proxy objects wrap single elements" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>python-docx overview: script to package, package to part graph, part blobs to typed elements, elements to Paragraph and Run proxies.</em></p>

Reading the overview from left to right:

- [Document, L19](https://github.com/python-openxml/python-docx/blob/master/src/docx/api.py#L19) accepts a path, a stream, or nothing at all, falling back to the packaged default.docx.
- [PhysPkgReader.new, L13](https://github.com/python-openxml/python-docx/blob/master/src/docx/opc/phys_pkg.py#L13) picks a directory reader or a zip reader before any XML is parsed.
- [PackageReader.from_file, L20](https://github.com/python-openxml/python-docx/blob/master/src/docx/opc/pkgreader.py#L20) loads the content-type map, then walks relationships from the package root.
- [PackURI.from_rel_ref, L27](https://github.com/python-openxml/python-docx/blob/master/src/docx/opc/packuri.py#L27) turns a relative Target into an absolute partname with posixpath rules.
- [PartFactory.new, L182](https://github.com/python-openxml/python-docx/blob/master/src/docx/opc/part.py#L182) picks the Part subclass; `docx/__init__.py` seeds its table with eight content types.
- [register_element_cls, L32](https://github.com/python-openxml/python-docx/blob/master/src/docx/oxml/parser.py#L32) binds one namespace-qualified tag to one Python class in a shared lookup.
- [MetaOxmlElement, L93](https://github.com/python-openxml/python-docx/blob/master/src/docx/oxml/xmlchemy.py#L93) turns declarations like `ZeroOrOne("w:pPr")` into generated properties.
- [Length, L25](https://github.com/python-openxml/python-docx/blob/master/src/docx/shared.py#L25) is an int subclass in EMU, so page and font sizes are integers with conversions.

The detail view splits those blocks into the files that implement them.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/python-docx/python-openxml-python-docx-architecture.svg" alt="python-docx detail: the entry API with Document and the body container, the OPC layer with OpcPackage, PackageReader, PackageWriter, PhysPkgReader, Part, PartFactory, Relationships and PackURI, the oxml layer with the parser, registry, xmlchemy, namespaces and CT_Style, the WordprocessingML parts, and the content objects Paragraph, Run, Font, Table, Section, InlineShapes, Length and the image header readers" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>python-docx detail: thirty-two nodes, each one a real file in the checkout, from the zip reader up to the style factory.</em></p>

## The Package Is a Zip of Parts

`OpcPackage.open` at line 124 builds a `PackageReader`, constructs an empty package, and hands both to `Unmarshaller.unmarshal` with `PartFactory`. Everything else here exists to make those three steps possible.

The physical layer is small. `PhysPkgReader.__new__` inspects its argument: a directory becomes `_DirPkgReader`, a path that `zipfile.is_zipfile` accepts becomes `_ZipPkgReader`, anything else raises `PackageNotFoundError`, and a file-like object goes straight to the zip reader. Both readers expose `blob_for`, `content_types_xml` and `rels_xml_for`, so the layer above never learns which one it has. The directory mode is not a testing afterthought; it is how you debug a single styles part in isolation.

Addressing is a value type. `PackURI` subclasses `str`, refuses to build without a leading slash, and adds what the rest of the code needs: `baseURI` splits the directory with `posixpath.split`, `ext` strips the dot, `membername` yields the exact zip entry name, and `rels_uri` inserts `_rels/` plus `.rels`. A Target of `styles.xml` under base URI `/word` resolves through `from_rel_ref`, which is `posixpath.join` followed by `posixpath.abspath`. That is why partnames look like URLs and never contain a backslash.

Content types resolve through two levels. `_ContentTypeMap.from_xml` fills an overrides dictionary keyed by partname and a defaults dictionary keyed by extension, both case-insensitive; `__getitem__` at line 95 checks the override, then the extension, then raises a `KeyError` naming the part.

Saving reverses the graph. `OpcPackage.save` at line 159 calls `before_marshal` on every part, then `PackageWriter.write` at line 31 emits `[Content_Types].xml`, the package rels, and each part with its rels item when it has one. `_add_content_type` at line 92 consults `default_content_types`, an 18-pair table taken from ISO/IEC 29500; a matching pair becomes a `Default` element, anything else an `Override`. Defaults are sorted by extension and overrides by partname, so the same set of parts always produces the same content-types order.

## Unmarshalling Parts and Relationships

`Unmarshaller.unmarshal` at line 186 runs in a fixed order, and the order is the design. Parts first: `_unmarshal_parts` asks the reader for each partname, content type, reltype and blob. Relationships second: because the parts dictionary is already complete, `_unmarshal_relationships` resolves a target partname to a live `Part` immediately. Hooks third: every part gets `after_unmarshal`, then the package does.

The factory is where WordprocessingML enters. `docx/__init__.py` sets `part_class_selector` at line 37 to return `ImagePart` for the image relationship type, then fills `part_type_for` with eight content types at lines 44 to 51. `PartFactory.__new__` consults the selector, then the table, then `default_part_type`, which is plain `Part`. The fallback matters: an unknown part survives the round trip as an untouched blob.

`XmlPart.load` at line 230 is one line of parsing and one of construction, and its `blob` property goes back out through `serialize_part_xml`, which calls `etree.tostring` with UTF-8 and `standalone=True` — no indentation, because Word will not thank you for reformatted XML.

Identifiers are recycled rather than appended. `_next_rId` at line 105 returns the first unused `rIdN`, so dropping a header and adding a footer leaves a tidy set. Removal is guarded: `Part.drop_rel` at line 75 refuses to delete a relationship whose reference count is two or more, and `XmlPart._rel_ref_count` at line 243 counts matches of an `//@r:id` XPath. Removing an image that two runs still point at produces a file Word calls corrupt.

## oxml: One Parser, One Lookup Table

The `oxml` package never parses with a default parser. `docx/oxml/parser.py` builds one at line 19 with `remove_blank_text=True` and `resolve_entities=False`, and attaches an `ElementNamespaceClassLookup`. That object is the trick everything rests on: lxml maps a namespace URI plus a local name to a Python class and returns instances of that class whenever the parser meets the element. The same mechanism, applied to HTML by [lxml](/lxml/) and by [html5lib](/html5lib/), is what saves python-docx from wrapping elements by hand.

`register_element_cls` at line 32 splits the prefixed name, resolves the prefix through `nsmap`, fetches that namespace's slot dictionary and assigns the class. `docx/oxml/__init__.py` calls it 120 times across 251 lines: DrawingML, text, comments, core properties, numbering, sections, settings, styles, tables, run properties, paragraph properties. The module is the WordprocessingML schema written as imports.

`nsmap` holds 16 prefixes, from `w` to `w14`, `wp`, `pic`, `a` and `cp`. `qn` at line 100 turns any of them into Clark notation, the only tag form lxml accepts inside an XPath expression.

Accessors are generated by `MetaOxmlElement` at line 93, a metaclass that scans the class namespace and dispatches six declaration kinds: `OneAndOnlyOne`, `OneOrMore`, `ZeroOrMore`, `ZeroOrOne`, `OptionalAttribute` and `RequiredAttribute`. So `pPr = ZeroOrOne("w:pPr")` yields `pPr`, `get_or_add_pPr` and `_remove_pPr`, with no hand-written code. Child declarations also carry a `successors` tuple, and that is how schema order survives: `CT_Style._tag_seq` at line 95 lists 22 permitted children, and each descriptor gets the tail of that list so an inserted element lands in place rather than at the end.

## From Zip Member to Paragraph Object

Follow one paragraph through the stack.

The zip entry is `word/document.xml`, its content type is `WML_DOCUMENT_MAIN` at `opc/constants.py` line 135, and that string is the key into `part_type_for` that yields a `DocumentPart`. `XmlPart.load` parses the blob, the class lookup meets the root, and because `w:document` was registered at line 101 of `oxml/__init__.py`, the result is a `CT_Document` rather than a bare element. `DocumentPart.document` wraps it in a `Document` proxy, `Document._body` wraps the `w:body` child in a `_Body`, and `_Body` inherits `add_paragraph` from `BlockItemContainer`.

Creation runs downward: `add_paragraph` calls `add_p`, one of the generated methods from a `ZeroOrMore("w:p")` declaration, then wraps the element in a `Paragraph`. Reading runs upward through the same chain. `Paragraph.text` at line 150 delegates to `CT_P.text` at line 96, which joins an `xpath("w:r | w:hyperlink")` selection. `Run.text` delegates to `CT_R.text` at line 130, which joins six child kinds — `w:br`, `w:cr`, `w:noBreakHyphen`, `w:ptab`, `w:t` and `w:tab` — after converting each to its string form. That is why a tab written as `\t` returns as `\t`: the mapping is bidirectional and lives in one property.

The counts behind the path are concrete: 120 registrations, 16 prefixes, 8 factory entries, 18 extension pairs, 22 ordered children in a style element, and a 38,116-byte default template inside the wheel. Each is a place where a new OOXML feature would have to be declared.

## Styles, EMU and the Tri-State Problem

Styles are objects over elements, and the class comes from `w:type`. `StyleFactory` at line 15 maps the four `WD_STYLE_TYPE` members to `ParagraphStyle`, `CharacterStyle`, `_TableStyle` and `_NumberingStyle`; paragraph style inherits from character style because it also carries run properties. Inheritance is one hop in the API: `CT_Style.base_style` at line 156 reads `w:basedOn` and looks the id up among sibling style elements, returning `None` when the parent is missing. `CharacterStyle.base_style` at line 172 re-wraps that element through `StyleFactory`, so a base style arrives fully usable.

Names are harder than ids. `BabelFish` keeps 12 alias pairs so the UI name `Heading 1` maps to internal `heading 1`, and `styleId_from_name` at line 16 strips the space to get `Heading1`. Without that table, `add_heading` would look up an id a default document does not have.

Lengths are integers, which answers most rounding complaints. `Length` at line 25 subclasses `int` and stores EMU; the constants at lines 33 to 37 give 914,400 per inch, 360,000 per centimetre, 36,000 per millimetre, 12,700 per point and 635 per twip. Schema attributes do not store EMU. `ST_TwipsMeasure` at line 397 checks for a unit suffix and otherwise wraps `Twips(int(value))`, while `ST_UniversalMeasure` at line 411 holds the multipliers — `mm` 36000, `cm` 360000, `in` 914400, `pt` 12700, and 152400 for `pc` and `pi`. A margin written as `1in` and one written as `1440` land on the same integer.

The tri-state closes the loop. `Font._get_bool_prop` at line 418 returns `None` when the run has no `w:rPr`, which means inherited; setting `None` removes the child, setting `False` writes an explicit off. The difference is invisible in rendered output and decisive in generated files, because only the second one overrides a style that switched the property on.

## Honest Limits

Three caveats, all visible in the code. First, python-docx does not lay out pages: no font metrics, no line breaking, no table auto-fit, so `rendered_page_breaks` returns what Word last wrote and a document assembled from scratch usually has none. Measuring how a paragraph will look means opening the result, the way [trafilatura](/trafilatura/) trusts an extraction heuristic instead of a layout engine.

Second, inheritance is exposed, not resolved. `base_style` is a one-hop lookup and no API walks the chain to answer what a run's effective size is; applications climb it themselves, and the defaults above the chain are not part of it.

Third, the factory table is deliberately incomplete. Only eight content types get a class; a chart, a workbook or a theme arrives as a generic `Part` holding bytes, which survives precisely because nothing parses it. Everything here is pinned to e45454602b53, and the diagrams show structure, not state — a relationship dropped while a run still references it, a `lazyproperty` holding a part a later step replaced. None of that fits in a box.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "python-docx Internals: How a .docx File Is Read, Edited and Written Back",
  "description": "A verified source walkthrough of python-docx 1.2.0: the OPC package and its relationship graph, the oxml parser and class lookup, 120 element registrations, and EMU length conversion.",
  "datePublished": "2026-12-22",
  "dateModified": "2026-12-22",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "image": "https://pyshine.com/assets/img/diagrams/python-docx/python-openxml-python-docx-overview-architecture.svg",
  "mainEntityOfPage": "https://pyshine.com/python-docx/",
  "keywords": "python-docx, OOXML, docx, OPC package, oxml, EMU, Word document generation in Python"
}
</script>
