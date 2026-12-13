---
layout: post
title: "GeoPandas Internals: GeometryArray, CRS Rules and STRtree Spatial Joins"
description: "Inside GeoPandas source: GeometryArray as a pandas extension array, CRS checks, the STRtree spatial index, pyogrio and fiona file engines, and vector overlays."
date: 2026-12-14
header-img: "img/post-bg.jpg"
permalink: /geopandas/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/geopandas/geopandas-geopandas-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Geospatial]
keywords: geopandas internals, GeometryArray, pandas ExtensionArray, spatial join STRtree, CRS reprojection, pyogrio fiona, GeoParquet, python gis
author: "PyShine"
---

You load four million parcels into a GeoDataFrame, ask for a spatial join against a flood-zone layer, and wait. Nothing in your code is wrong. GeoPandas is doing work that plain pandas has no vocabulary for: it keeps a numpy object array of shapely geometries inside the pandas block manager, carries a coordinate reference system as metadata that pandas cannot type, and must prove both layers share that CRS before it silently returns garbage.

The bugs that follow are rarely loud. A missing `crs=` turns `to_crs()` into a `ValueError`, a `set_crs()` call quietly relabels degrees as metres, and a join on thirty thousand polygons against two hundred thousand points either takes ninety seconds or nine, depending on which side the STRtree was built from. Each of those is a design decision in the source tree, not an accident of your notebook.

This tour reads the code that makes the decisions. We start at the extension dtype that lets pandas hold geometry at all, follow the CRS object as it travels from frame to array, open up the lazily built R-tree behind `sindex`, then split the file I/O into the two engines GeoPandas actually ships and finish with the four vector operations everybody runs but few read.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/geopandas/geopandas-geopandas-overview-architecture.svg" alt="GeoPandas architecture overview: public API, extension array core, spatial index, I/O engines and vector tools" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The five layers of GeoPandas: the public API re-exports everything, GeoSeries and GeoDataFrame share one delegation mixin, and every heavy operation ends in either shapely kernels or a spatial index query.</em></p>

Reading the overview from left to right:

- [GeometryDtype, L73](https://github.com/geopandas/geopandas/blob/main/geopandas/array.py#L73) declares `name = "geometry"` and `na_value = None`, then registers itself with pandas so `df.dtypes` prints `geometry` instead of `object`, which is the whole trick that makes a DataFrame a GeoDataFrame.
- [GeometryArray.__init__, L357](https://github.com/geopandas/geopandas/blob/main/geopandas/array.py#L357) wraps the shapely objects in a one dimensional numpy array, stores `_crs`, and clears `_sindex` so no cached index can survive a mutation.
- [GeometryArray.sindex, L378](https://github.com/geopandas/geopandas/blob/main/geopandas/array.py#L378) builds the index on first attribute access and memoises it on the array, which is why `has_sindex` exists as the cheap question you should ask instead.
- [SpatialIndex, L32](https://github.com/geopandas/geopandas/blob/main/geopandas/sindex.py#L32) copies the geometry array, replaces empty geometries with `None` to dodge a GEOS segfault, then hands the result to `shapely.STRtree`.
- [GeometryArray.to_crs, L1236](https://github.com/geopandas/geopandas/blob/main/geopandas/array.py#L1236) skips work when `is_exact_same` holds, otherwise pulls a pyproj `Transformer` from the cached `TransformerFromCRS` factory and returns a brand new array.
- [_check_engine, L123](https://github.com/geopandas/geopandas/blob/main/geopandas/io/file.py#L123) resolves the file reader at call time: honour `geopandas.options.io_engine`, else prefer pyogrio, else fall back to fiona, else raise an ImportError naming both.
- [_geom_predicate_query, L233](https://github.com/geopandas/geopandas/blob/main/geopandas/tools/sjoin.py#L233) rewrites `predicate="within"` into the inverse of `contains` because contains is the faster side, then chooses which frame gets the index.
- [_overlay_intersection, L39](https://github.com/geopandas/geopandas/blob/main/geopandas/tools/overlay.py#L39) queries candidate pairs with `predicate="intersects"`, intersects them pairwise, and runs `make_valid()` on every polygon result.
- [_clip_gdf_with_mask, L42](https://github.com/geopandas/geopandas/blob/main/geopandas/tools/clip.py#L42) subsets by index first, returns points untouched because they cannot be trimmed, and only then calls `clip_by_rect` or `intersection` on the rest.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/geopandas/geopandas-geopandas-architecture.svg" alt="GeoPandas detail diagram: GeoDataFrame dissolve, GeometryArray to_crs, SpatialIndex query and nearest, pyogrio and fiona readers, sjoin, overlay and clip internals" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view with 31 nodes: arrows are import and call edges, so a change in <code>GeometryArray.to_crs</code> reaches both containers, and every spatial tool resolves through the same index object.</em></p>

## Why Geometry Needed Its Own pandas dtype

pandas stores columns as blocks of a single dtype. Shapely geometries are Python objects, so the naive approach is an object column, and that is exactly what GeoPandas refuses. `GeometryDtype` is an `ExtensionDtype` with `type = BaseGeometry`, `name = "geometry"` and `na_value = None`; `construct_array_type()` returns `GeometryArray`, and a module level `register_extension_dtype(GeometryDtype)` call wires the dtype into pandas at import time. Missing values therefore become `None` rather than `NaN`, which is the correct sentinel for a geometry and the reason `.isna()` works at all.

`GeometryArray` subclasses `ExtensionArray` and is the only place that owns state. `__init__` accepts either another `GeometryArray` (inheriting its CRS when none is given) or a one dimensional numpy array, and it raises a `TypeError` that points you at `from_shapely`, `from_wkb` or `from_wkt` if you pass something else. The geometry objects stay in `_data`; the CRS lives in `_crs`; the index lives in `_sindex`. Nothing else is duplicated per row, which is what keeps a limit of four million parcels from tripling memory when you slice it.

Construction helpers stay outside the class: `from_shapely`, `from_wkb`, `from_wkt` and `points_from_xy` return `GeometryArray` instances with a CRS attached, so the I/O layer can convert once per chunk rather than once per analysis.

If you come from a columnar engine with no extension dtype system, the contrast is sharp: polars users reach for a separate library and convert at the boundary, as the [polars source tour](/polars/) shows, while GeoPandas chose to become a dtype inside pandas and inherit every `.groupby`, `.merge` and `.loc` for free.

## CRS Is Metadata, Not Geometry

Nothing in a `GeometryArray` knows what its numbers mean. The CRS is an attribute, and GeoPandas treats it as a promise rather than a transformation. `GeoSeries.set_crs` parses the input with `CRS.from_user_input`, refuses to overwrite an existing CRS unless you pass `allow_override=True`, and then assigns `result.array.crs = crs`. No coordinate is touched. If you meant to reproject, the error message tells you to use `to_crs` instead, and it is worth reading literally.

Reprojection happens in `GeometryArray.to_crs`. It refuses CRS-less geometry with "Cannot transform naive geometries", short-circuits when `self.crs.is_exact_same(crs)` is true, then builds `TransformerFromCRS(self.crs, crs, always_xy=True)` and maps `transform` over the numpy array. The factory is an `lru_cache` around `Transformer.from_crs`, so a loop that reprojects many small frames pays the PROJ database lookup once. `always_xy=True` is not a detail you want changed: it forces lon/lat ordering regardless of what the CRS axis definition says, which is why EPSG:4326 selected from a WKT string still yields the x/y order you expect.

The checking side lives in `array.py` too. `_check_crs` compares two objects and returns a boolean, `_crs_mismatch_warn` emits the mismatch warning with a stacklevel tuned to point at your frame, and binary operations consult it before running. `check_geographic_crs` is the guard that stops you from computing `.area` or `.length` in degrees and silently getting nonsense.

## The Spatial Index Is a Lazy STRtree

`sindex` is the single most consequential attribute in the library. `GeometryArray.sindex` returns the memoised `SpatialIndex`, constructing it on first access, and `SpatialIndex.__init__` copies the array, nulls out empty geometries, and stores `shapely.STRtree(non_empty)` alongside the original geometries for user access. Empty geometries are dropped because the underlying GEOS tree historically segfaulted on them; keeping a second copy means `sindex.geometries` can still answer questions about the nulled entries.

`SpatialIndex.query` is a two stage filter. It always runs the cheap bounding box traversal, and only when you pass a `predicate` does it apply the exact topological test to the surviving candidates. That is why `predicate="intersects"` on nearly-disjoint layers is fast and why a predicate on two heavily overlapping layers is dominated by kernel calls rather than tree traversal. `valid_query_predicates` is built from `shapely.strtree.BinaryPredicate` plus `None`, and `dwithin` is added only when the linked GEOS is 3.10 or newer, a version gate that reads `GEOS_GE_310` from `_compat.py`.

`nearest` is the other half, and it is what `sjoin_nearest` calls. It returns pairs with distances, optionally capped by `max_distance`, and guards on an empty index the same way `query` does.

## Two File Engines Behind One Keyword

`read_file` is a dispatcher, not a reader. `_check_engine` resolves the backend at call time in a fixed order: an explicit `engine=` keyword, then `geopandas.options.io_engine` from the `_config` registry, then pyogrio if it imports, then fiona, then an `ImportError` that prints both import errors so you can see which install broke. The two paths are separate functions with separate trade-offs. `_read_file_pyogrio` hands the path, `bbox`, `mask` and `rows` straight to pyogrio, which pushes them into GDAL. `_read_file_fiona` walks features and assembles `GeometryArray` chunks in Python, which is slower but reaches drivers that pyogrio does not expose.

Around that core sits a table rather than a guess: `_EXTENSION_TO_DRIVER` maps `.shp` to `ESRI Shapefile`, `.geojson` to `GeoJSON`, `.gpkg` to `GPKG` and so on, so `to_file` can infer a driver when you omit one. `_check_metadata_supported` then refuses the `metadata` keyword unless the driver is GPKG or the engine is Fiona 1.9 or newer, because only GPKG carries arbitrary layer metadata in a standard way.

The Arrow path is greener: `io/arrow.py` writes GeoParquet with a real `geo` metadata block and validates incoming metadata before trusting it, while `io/_geoarrow.py` implements the native geoarrow struct encodings so coordinates never pass through WKB. PostGIS is a narrower path: `io/sql.py` converts geometries to EWKB with an SRID and needs GeoAlchemy2 only on the write side.

## From Geometry Pairs to Joined Tables

Every spatial join eventually asks the same question: given two layers, which rows touch? `_geom_predicate_query` answers it by choosing an index and a predicate. For `within` it flips to `contains` and builds the index on the left frame, because contains on the larger side is cheaper; for every other predicate it indexes the right frame and queries with the left geometries. The result is two integer arrays of positions which `_frame_join` then assembles into a DataFrame, with `_reset_index_with_suffix` and `_process_column_names_with_suffix` keeping colliding attribute names apart.

`overlay` composes that primitive. `_overlay_intersection` builds candidate pairs from the right frame's index, intersects them, runs `make_valid()` on polygon output, and merges attributes out of both frames on the position arrays. `_overlay_difference` is the mirror image: it groups the right-hand neighbours per left geometry and folds them with `reduce(lambda x, y: x.difference(y), ...)`, then drops empty results. `how="identity"` and `how="union"` are just compositions of those two, and `keep_geom_type` filters the output through `_collection_extract` so a polygon-on-polygon overlay does not start returning stray lines.

`clip` optimises harder because the common case is a rectangle. `_clip_gdf_with_mask` turns a list of bounds into a `box`, queries the index for intersections, then returns early when every hit is a Point, since a point inside the mask needs no boolean operation. Only mixed or areal layers reach `clip_by_rect` or `intersection`, and empty geometry collections produced by the rectangle fast path are filtered out afterwards.

`dissolve` belongs to the frame, not the tools package, and it shows how far the design leans on pandas. It drops the geometry column, aggregates the attributes with your `aggfunc` through a plain `groupby`, and separately aggregates geometry with a `merge_geometries` closure that calls `block.union_all(method=method, grid_size=grid_size)`. The `method` argument picks between unary, coverage and disjoint-subset union, which is a real performance dial for adjacent polygon sets and a correctness trap if you feed overlapping polygons to coverage.

If you would rather do this in SQL, the same predicates exist one layer down, and the [DuckDB source tour](/duckdb/) covers a spatial extension that pushes them into a columnar engine. The database-native answer is PostGIS, where the index is built and maintained by the server instead of once per DataFrame, as the [PostgreSQL source tour](/postgres/) describes.

## Honest Limits

The CRS is only as good as what you passed in. `set_crs` will happily relabel a frame, and every downstream operation will believe it. There is no geometry validation on ingest unless you ask for it, so invalid polygons survive until a `make_valid()` inside overlay quietly changes their shape.

The spatial index is per array and dies with it. Filter a GeoDataFrame and the subset builds a fresh STRtree; there is no incremental index and no way to reuse one across frames. Memory is real: the tree holds its own copy of the geometries, so peak usage during a large `sjoin` is meaningfully above the frame size.

Engine behaviour is not uniform. `bbox` means one thing under pyogrio and another under fiona with respect to CRS, the `metadata` keyword is GPKG-only, and a driver that pyogrio excludes sends you back to fiona. Finally, the kernels are still shapely's: GeoPandas decides which calls to make and in what order, but a slow predicate is a GEOS problem you cannot tune from Python.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "GeoPandas Internals: GeometryArray, CRS Rules and STRtree Spatial Joins",
  "description": "Inside GeoPandas source: GeometryArray as a pandas extension array, CRS checks, the STRtree spatial index, pyogrio and fiona file engines, and vector overlays.",
  "datePublished": "2026-12-14",
  "dateModified": "2026-12-14",
  "author": {"@type": "Organization", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "url": "https://pyshine.com"},
  "mainEntityOfPage": "https://pyshine.com/geopandas/",
  "about": {"@type": "SoftwareSourceCode", "name": "GeoPandas", "codeRepository": "https://github.com/geopandas/geopandas"}
}
</script>
