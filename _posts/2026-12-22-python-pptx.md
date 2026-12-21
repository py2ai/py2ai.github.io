---
layout: post
title: "python-pptx Internals: How a .pptx File Becomes Slides, Shapes and Text"
description: "A source tour of python-pptx 1.0.2: the OPC package and its relationship graph, 191 oxml registrations, the p:spTree shape tree, and how placeholders inherit."
date: 2026-12-22
header-img: "img/post-bg.jpg"
permalink: /python-pptx/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/python-pptx/scanny-python-pptx-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Document Processing]
keywords: python-pptx internals, PresentationML, pptx from Python, OPC package, oxml element classes, EMU length units, placeholder inheritance, PowerPoint generation
author: "PyShine"
---

Every python-pptx support thread reduces to the same shape. A developer opens a corporate template, walks `prs.slides[0].shapes`, sets `font.size = Pt(40)` on the first run, saves, and PowerPoint renders something else. The instinct is to call it a bug. It is not. A .pptx file is a zip of PresentationML parts, a slide is one `p:spTree` element holding a flat child list, and every visual property is optional at each link of the chain that runs from slide to layout to master to theme.

python-pptx does not hide that structure behind a convenience layer. It exposes it as objects: one Python class per XML element, one proxy class per shape kind, and a small family of integer length types so a coordinate is never a float. Once you accept the object graph, the surprises turn into arithmetic. A placeholder with no explicit `a:off` reports the offset of its layout twin instead of `None`. A font size setter never writes EMU into `a:rPr`, it writes hundredths of a point.

We cloned `master` at commit 278b47b1dedd, version 1.0.2: 101 modules and 22,533 lines under `src/pptx`, plus 83 test modules and 54 behave feature files. Every symbol and line number below was grep-verified in that checkout, and both diagrams were rendered from the same tree.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/python-pptx/scanny-python-pptx-overview-architecture.svg" alt="python-pptx overview: a script calls Presentation(), the OPC package layer loads content types and relationships, a presentation part becomes a Presentation proxy, slides expose a shape tree, and oxml element classes plus shape proxies turn each p:sp element into a Python object that can be saved back" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>python-pptx overview: script to package, package to part graph, part blobs to typed oxml elements, elements to shape proxies, and back out through the zip writer.</em></p>

Reading the overview from left to right:

- [Presentation, L21](https://github.com/scanny/python-pptx/blob/master/src/pptx/api.py#L21) accepts a path, a stream, or nothing, falling back to the packaged `templates/default.pptx`.
- [OpcPackage.open, L80](https://github.com/scanny/python-pptx/blob/master/src/pptx/opc/package.py#L80) builds the loader that reads `[Content_Types].xml` and every rels part before a single slide is parsed.
- [main_document_part, L126](https://github.com/scanny/python-pptx/blob/master/src/pptx/opc/package.py#L126) resolves the presentation with `part_related_by(RT.OFFICE_DOCUMENT)` rather than by filename.
- [PresentationPart, L19](https://github.com/scanny/python-pptx/blob/master/src/pptx/parts/presentation.py#L19) is that part, and its `presentation` property wraps the root element in the public `Presentation` proxy.
- [register_element_cls, L39](https://github.com/scanny/python-pptx/blob/master/src/pptx/oxml/__init__.py#L39) binds one namespace-qualified tag to one Python class inside a shared lxml lookup.
- [CT_GroupShape, L24](https://github.com/scanny/python-pptx/blob/master/src/pptx/oxml/shapes/groupshape.py#L24) is bound to both `p:spTree` and `p:grpSp`, and it decides which children count as shapes.
- [SlideShapes, L538](https://github.com/scanny/python-pptx/blob/master/src/pptx/shapes/shapetree.py#L538) is the collection carrying `add_shape`, `add_textbox`, `add_picture`, `add_table` and `add_chart`.
- [BaseShapeFactory, L803](https://github.com/scanny/python-pptx/blob/master/src/pptx/shapes/shapetree.py#L803) turns an element into a `Shape`, `Picture`, `GroupShape`, `Connector` or `GraphicFrame`.

The detail view splits those blocks into the files that implement them.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/python-pptx/scanny-python-pptx-architecture.svg" alt="python-pptx detail: entry points with Presentation and the default template path, the OPC layer with OpcPackage, the package loader, PartFactory, XmlPart and PackageWriter, the presentation model with PresentationPart, Presentation, Slides and Slide, the oxml layer with the registration table, CT_GroupShape, CT_Shape, max_shape_id, recalculate_extents and the xmlchemy descriptors, the shape tree with _BaseShapes, add_shape, _next_shape_id and BaseShapeFactory, the placeholder proxies, text and length units, and serialize_part_xml" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>python-pptx detail: thirty nodes, each one a real file in the checkout, from the content-type map up to the placeholder inheritance mixin.</em></p>

## The Package Opens Before Any Slide Exists

`OpcPackage.open` at line 80 hands the file to `_PackageLoader.load` at line 178, and that loader runs in two deliberate passes. The first builds every `Part` from its partname plus the content type the map assigns it. The second wires relationships, which only works because every target part already exists in the dictionary. Skipping that order is how you get a relationship pointing at an object you have not constructed yet.

The class choice is a dictionary lookup with a documented fallback. `PartFactory` at line 433 checks `cls.part_type_for` and instantiates the registered subclass when the content type is known; otherwise the plain `Part` base is used and the payload is never parsed. That is why an embedded workbook or a theme part survives a round trip untouched: nothing in the library ever claims to understand it.

`XmlPart.load` at line 396 is a single construction around `parse_xml(blob)`, and the `blob` property at line 402 reverses it through `serialize_part_xml`. That function lives in `src/pptx/opc/oxml.py` at line 56 and is one call to `etree.tostring` with UTF-8 encoding and `standalone=True`, because the XML declaration header is part of what PowerPoint expects and lxml will not add it for you.

Saving is symmetrical but not identical. `OpcPackage.save` at line 151 passes the live relationship collection and `tuple(self.iter_parts())` to `PackageWriter.write`, and `PackageWriter` at `src/pptx/opc/serialized.py` line 55 regenerates `[Content_Types].xml` from the parts that actually exist. Nothing is copied from the source file, so a part you drop stops being referenced and a part you add appears without you maintaining a manifest.

## One Tag, One Python Class

`src/pptx/oxml/__init__.py` is 486 lines, and 191 of them are `register_element_cls` calls. Ten of those lines carry the PresentationML skeleton: `p:sp` at line 320, `p:cxnSp` at line 333, `p:graphicFrame` at line 347, `p:grpSp` at line 358, `p:grpSpPr` at line 359, `p:spTree` at line 361, `p:pic` at line 368 and `p:spPr` at line 392. Each call assigns a class into `element_class_lookup`, an `etree.ElementNamespaceClassLookup` created at line 20, and lxml then returns instances of that class whenever it meets the tag. There is no hand-written wrapper step, no per-element dispatch inside the proxies.

The classes themselves are declarative. `CT_Shape` at `src/pptx/oxml/shapes/autoshape.py` line 193 states that `nvSpPr` and `spPr` are `OneAndOnlyOne` children and that `txBody` is `ZeroOrOne` with `p:extLst` as a successor. Those descriptors are generated by `MetaOxmlElement` in `src/pptx/oxml/xmlchemy.py`, where `OneAndOnlyOne` sits at line 474 and `ZeroOrOne` at line 558; each declaration produces a getter, a `get_or_add` method and a remover. The `successors` tuple is what preserves schema order, because an inserted child is placed before the first element that is allowed to follow it.

## From Zip Member to a Shape Object

Follow one rectangle from bytes to a Python object, because that path is where the design shows.

`Slide.shapes` at `src/pptx/slide.py` line 221 is a lazyproperty returning `SlideShapes(self._element.spTree, self)`. Both `shapes` and `placeholders` are built from that same `spTree` element, which is the reason a placeholder shows up in both collections. `_BaseShapes.__init__` at `src/pptx/shapes/shapetree.py` line 83 stores the element and sets `_cached_max_shape_id = None`, the marker that turbo-add mode is off.

Iteration is a filtered walk. `_iter_member_elms` at line 173 asks `iter_shape_elms` at `src/pptx/oxml/shapes/groupshape.py` line 141, which yields any child whose tag appears in the six-entry `_shape_tags` tuple declared at line 34: `p:sp`, `p:grpSp`, `p:graphicFrame`, `p:cxnSp`, `p:pic` and `p:contentPart`. Document order is the only ordering rule, so shape z-order is literally XML child order.

Identity comes from a scan. `max_shape_id` at line 151 runs `xpath("//@id")`, keeps the values that are digit strings, and returns the maximum; the `spTree` itself always holds id 1, so the first user shape on a fresh slide is 2. `_next_shape_id` at line 208 returns that maximum plus one, unless a cached value exists, in which case it increments the cache and skips the scan. The docstring is candid about the trade: the search cost rises with the square of the shape count, so a slide with hundreds of shapes is where caching earns its keep.

Creation then splits into an id, a name and an element. `_add_sp` at line 489 grabs the id, builds the name as `autoshape_type.basename` plus `id_ - 1`, and delegates to `add_autoshape` at line 43 of `groupshape.py`, which calls `CT_Shape.new_autoshape_sp` at line 249 and inserts the result with `insert_element_before(sp, "p:extLst")`. That insertion point is why a shape never lands after an extension list. The generated element is a complete `p:sp`: a `p:nvSpPr` carrying the id and name, an `a:xfrm` with offset and extent in raw EMU, an `a:prstGeom` naming the preset, a `p:style` block holding four scheme references, and a `p:txBody` with a centred paragraph. `new_textbox_sp` at line 388 reuses the same skeleton with `txBox=1` on the non-visual properties, which is how `CT_Shape.is_textbox` at line 235 tells a text box from an auto shape.

Finally the element is wrapped. `BaseShapeFactory` at line 803 checks `CT_Picture` first, because a picture carrying an `a:videoFile` child becomes a `Movie` rather than a `Picture`, then falls through to a dictionary keyed by four `qn` strings. Anything unlisted becomes a `BaseShape`, which is the honest answer for `p:contentPart`. The counts that bound this path are small and specific: six shape tags, 191 registrations, 246 `MSO_SHAPE` members behind one `MSO_AUTO_SHAPE_TYPE` class, and 127 EMU per centipoint.

## Placeholders Inherit, They Do Not Copy

`_InheritsDimensions` at `src/pptx/shapes/placeholder.py` line 24 is fifteen lines of real logic wrapped in a lot of documentation. `_effective_value` at line 104 reads the directly applied value through `super()`, and only when that is `None` does it call `_inherited_value`, which asks `_base_placeholder` for an answer. Each subclass supplies its own lookup: `LayoutPlaceholder._base_placeholder` at line 225 maps `ph_type` through a fourteen-entry dictionary before asking the slide master, and that table is where the semantics live, since `CHART`, `TABLE`, `PICTURE`, `OBJECT`, `MEDIA_CLIP`, `SUBTITLE`, `ORG_CHART` and `BITMAP` placeholders all resolve to `BODY`, while `CENTER_TITLE` resolves to `TITLE`.

Names follow the same inherited plus derived pattern. `ph_basename` at line 119 is a fifteen-entry dictionary from placeholder type to a readable root, so `BODY` becomes "Text Placeholder" and `SLIDE_NUMBER` becomes "Slide Number Placeholder". `_next_ph_name` at line 182 then appends `id - 1` and increments until the candidate is absent from `xpath("//p:cNvPr/@name")`, prefixing "Vertical " when the orientation is vertical. Cloning is guarded rather than blind: `clone_layout_placeholders` at line 602 delegates to `iter_cloneable_placeholders`, and the docstring is explicit that date, slide number and footer placeholders are not cloned.

Lengths close the loop. `Length` at `src/pptx/util.py` line 9 subclasses `int` and stores EMU with fixed divisors: 914400 per inch, 360000 per centimetre, 36000 per millimetre, 12700 per point and 127 per centipoint. `Font.size` at `src/pptx/text/text.py` line 391 reads `a:rPr` `sz` back as `Centipoints` and writes it at line 396 as `Emu(emu).centipoints`, so a 24-point run is stored as 2400, not 304800. That single conversion explains a whole class of "my font is wrong" reports.

## Honest Limits

python-pptx has no layout engine. It never measures text, never breaks lines, and never auto-fits a shape, so a text frame you populate programmatically will overflow in PowerPoint even though every attribute you set is correct. Dimensions come from the file, not from typography; where an image needs real pixels and DPI, the library leans on [Pillow](/pillow/) through `Image.from_file` in `src/pptx/package.py` line 153, and the SHA1 digest there is what makes two identical images share one part.

Inheritance is exposed, not resolved. `_effective_value` climbs exactly one hop, from a slide placeholder to its layout twin or from a layout placeholder to the master, and returns `None` when no base placeholder of the mapped type exists. Nothing walks the whole chain to report an effective font, an effective fill or an effective theme colour, and the fallback is the same restraint [requests](/requests/) shows with a lazily read body: the object tells you what it knows and leaves the rest to the caller.

Two smaller caveats. Turbo-add mode is documented as unsafe when more than one `Slide` object touches the same slide, because each of those objects builds a new proxy on every indexed access from `Slides`, and two proxies will happily hand out the same id. And the type map is intentionally partial: content types without a registered class arrive as opaque blobs, unreadable without extra work, which is the price of a loader that never guesses, much like [urllib3](/urllib3/) treating a stream as bytes until something asks it to decode. Everything here is pinned to 278b47b1dedd; the diagrams show structure, not state, and a `lazyproperty` that cached an element a later step replaced will not appear in any box.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "python-pptx Internals: How a .pptx File Becomes Slides, Shapes and Text",
  "description": "A verified source walkthrough of python-pptx 1.0.2: the OPC package and its relationship graph, 191 oxml registrations, the p:spTree shape tree, shape id and name assignment, and placeholder inheritance.",
  "datePublished": "2026-12-22",
  "dateModified": "2026-12-22",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "image": "https://pyshine.com/assets/img/diagrams/python-pptx/scanny-python-pptx-overview-architecture.svg",
  "mainEntityOfPage": "https://pyshine.com/python-pptx/",
  "keywords": "python-pptx, PresentationML, pptx, OPC package, oxml, EMU, placeholder inheritance, PowerPoint generation in Python"
}
</script>
