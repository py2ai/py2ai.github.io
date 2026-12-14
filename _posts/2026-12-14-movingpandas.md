---
layout: post
title: "MovingPandas Internals: Trajectory Objects, Speed Columns and Polygon Clipping"
description: "Inside MovingPandas source: how Trajectory and TrajectoryCollection wrap GeoPandas, derive speed and direction columns, clip tracks by polygon and generalize."
date: 2026-12-14
header-img: "img/post-bg.jpg"
permalink: /movingpandas/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/movingpandas/movingpandas-movingpandas-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Geospatial]
keywords: movingpandas internals, trajectory data analysis, TrajectoryCollection, add_speed, trajectory clipping, Douglas-Peucker generalizer, GeoPandas trajectories, python movement data
author: "PyShine"
---

Your GPS track arrives as a CSV with a timestamp column, you load it into a GeoDataFrame, and everything is fine until you ask a movement question. How fast was the vehicle between two fixes? How much of the trip stayed inside the restricted zone? Where did it stop for longer than four minutes? pandas has no column type for a trajectory, shapely has geometry but no notion of time, and the joins you would write by hand re-derive the same per-row deltas in every notebook.

MovingPandas answers those questions without inventing a storage format. A `Trajectory` is a `GeoDataFrame` whose index is a `DatetimeIndex`; a `TrajectoryCollection` is a list of them. Everything else in the seventeen modules under `movingpandas/` is a derived column, a temporal slice, or an export format bolted onto that one idea.

This tour reads the tree at `main`, which ships as version 0.23.0 under BSD-3-Clause, requires Python 3.9 or newer, and depends on `geopandas`, `geopy` and `shapely>=2.0`, with Stone Soup optional.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/movingpandas/movingpandas-movingpandas-overview-architecture.svg" alt="MovingPandas architecture overview: Trajectory construction, measurement and unit helpers, derived kinematic columns, clipping and splitting, generalization, and tabular export" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The overview: one data model at the left, two shared measurement helpers underneath it, and every feature module either writes a column onto a Trajectory or returns a new TrajectoryCollection.</em></p>

Reading the overview from left to right:

- [Trajectory.__init__, L59](https://github.com/movingpandas/movingpandas/blob/main/movingpandas/trajectory.py#L59) takes the frame, an id, optional `x`/`y`/`t` column names and a CRS, rejecting anything with fewer than two rows before it sorts and de-duplicates the index.
- [get_conversion, L208](https://github.com/movingpandas/movingpandas/blob/main/movingpandas/unit_utils.py#L208) resolves the requested units and the CRS axis units into a `UNITS` namedtuple, warning when the CRS declares no usable unit.
- [add_speed, L1322](https://github.com/movingpandas/movingpandas/blob/main/movingpandas/trajectory.py#L1322) writes the speed column, and refuses to overwrite an existing column unless `overwrite=True` is passed explicitly.
- [clip, L219](https://github.com/movingpandas/movingpandas/blob/main/movingpandas/overlay.py#L219) returns the list of trajectory segments that survive a polygon, choosing between a point-based and a line-based time-range extraction.
- [TemporalSplitter._split_traj, L119](https://github.com/movingpandas/movingpandas/blob/main/movingpandas/trajectory_splitter.py#L119) groups rows by calendar hour, day, month or year and rebuilds one trajectory per group.
- [MinTimeDeltaGeneralizer._generalize_traj, L148](https://github.com/movingpandas/movingpandas/blob/main/movingpandas/trajectory_generalizer.py#L148) keeps a row only when the gap since the last kept row exceeds the tolerance, always preserving the first and last fix.
- [to_traj_gdf, L674](https://github.com/movingpandas/movingpandas/blob/main/movingpandas/trajectory.py#L674) collapses a whole trajectory into a single row with `start_t`, `end_t`, `length`, `direction` and optional aggregates.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/movingpandas/movingpandas-movingpandas-architecture.svg" alt="MovingPandas detail diagram: trajectory construction and timezone handling, measurement and unit tables, kinematic columns with multiprocessing, overlay clipping, splitters and stop detector, generalizers and grid clustering, cleaning and smoothing, export and plotting" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view with 34 nodes: construction sits at the top left, every column writer reaches into the same measurement helpers, and the generalization and clustering modules rebuild trajectories rather than mutating them.</em></p>

## A Trajectory Is a Sorted Frame With a Promise

The constructor is where most user errors are caught. `_prepare_dataframe` accepts either a `GeoDataFrame` or a plain `DataFrame` plus `x`/`y` names, calls `to_datetime` on the timestamp column if the index is not a `DatetimeIndex`, and raises a `TypeError` pointing at `set_index()` when neither is supplied. `_handle_timezone` stores the original `tzinfo` on `df_orig_tz`, warns with a dedicated `TimeZoneWarning`, then calls `tz_localize(None)`. Every comparison inside the library is therefore between naive local timestamps, and `return_orig_tz=True` on the export methods is the only way back.

The last two lines of `__init__` are the interesting ones. The frame is sorted by index, rows with duplicate timestamps are dropped with `keep="first"`, and `_initialize_crs_attributes` caches `is_latlon` and `crs_units` by asking pyproj whether the CRS is geographic. Those two attributes decide, for the rest of the object's life, whether distances are computed geodesically or through `LineString.length`.

The `requires_geometry` decorator wraps every geometric method and materialises geometry lazily, so a frame built from x/y columns can stay columnar until the first call that needs a point. Column names are module-level constants, so `get_speed_col()` and friends are cheap lookups; if your frame already has a column called `speed`, the library raises rather than overwriting it.

Collections add the first filtering layer. `TrajectoryCollection.__init__` splits a point frame per trajectory id through `_df_to_trajectories`, then applies `min_length` and `min_duration`. Both are constructor arguments rather than post-hoc filters, so a tight `min_duration` never pays to build trajectories it would discard.

## Why Every Distance Goes Through a Unit Table

Length and speed are unit questions disguised as geometry questions. `DISTANCE_UNIT_LIST` is a literal table of about fifty entries, from kilometres and nautical miles down to the 1922 British chain and the US survey mile, each with a conversion factor to metres and, where one exists, an EPSG code. `TIME_UNIT_LIST` is the shorter table of seconds, minutes, hours, days and years. `get_conversion` turns the caller's `units` tuple into a `UNITS(distance, time, time2, crs)` namedtuple by looking both the requested unit and the CRS's own unit name up in those tables.

The subtle part is the `crs` factor. Distance is computed in CRS units first, then multiplied by `conversion.crs / conversion.distance`, so a CRS declared in feet becomes metres before any user unit is applied. When the CRS unit cannot be found, the library warns with `MissingCRSWarning` and assumes metres, which is also why a wrong CRS produces plausible numbers instead of an exception.

Every public measurement routes through `measure_distance` or `measure_length`. `measure_distance` dispatches to `measure_distance_euclidean` (a shapely `Point.distance` call) or `measure_distance_geodesic` (geopy, walking the WGS84 ellipsoid), while `measure_length` either calls `geodesic(*pt_tuples).m` or takes `LineString(pt_tuples).length`. Note the ordering: the tuples are `(y, x)` in both branches, which is what geopy expects.

`calculate_initial_compass_bearing` lives in the same module because heading is the other half of a unit problem: the `atan2` forward azimuth is degrees from north, clockwise, and the wraparound into `[0, 360)` happens where the column is written.

## From Point Rows to Kinematic Columns

Each kinematic column is an `add_*` method on `Trajectory` that mutates `self.df` and returns `self`, so calls chain. `add_timedelta` builds a `Series` from the index, diffs it, and stores the result; the first row is `NaT`, which later steps tolerate. `add_distance` computes per-row segment lengths through the conversion tuple. `add_speed` divides distance by elapsed seconds and takes a `units=("km", "h")` pair, because speed is the only quantity with two dimensions.

`add_direction` shows the care level. It calls `_add_prev_pt` to attach the previous point to every row, applies `_compute_heading` row-wise, then copies the second row's bearing into row zero, because a trajectory's first fix has no previous point but a NaN heading would poison every plot. The temporary `prev_pt` column is dropped at the end.

The collection-level versions are wrappers, not reimplementations. `TrajectoryCollection.add_speed` accepts `n_processes`, maps `None` to `os.cpu_count()`, and when the count exceeds one calls `_multiprocess`, which splits the trajectory list with `split_list`, runs a `multiprocessing.Pool` over the chunks, and reassembles the results into fresh `self.trajectories`. The older `n_threads` keyword still works but goes through a deprecation helper first, and passing both raises a `ValueError`. The same pattern covers speed, direction, distance, acceleration, angular difference and timedelta.

Acceleration needs two nested deltas, and `add_acceleration` follows the same shape: speed is computed first, then differenced again over the same timestamps. On a columnar engine the equivalent is a window function, and the [Polars source tour](/polars/) shows how far that expression API goes; MovingPandas stays row-wise because its unit contract is per point.

## Clipping and Splitting Produce Collections, Not Rows

The question "which parts of this trip were inside the polygon" has two defensible answers, and `overlay.py` implements both. `clip(traj, polygon, pointbased=False)` bails out with an empty list when `intersects` is false. In line mode it calls `_determine_time_ranges_linebased`, which builds the per-segment line frame, consults the GeoPandas spatial index against the polygon bounds for candidates, intersects only those, and converts each surviving piece back into a time range through `_get_spatiotemporal_ref`. In point mode it takes the cheaper route: a boolean intersects column, a cumulative sum to form runs, and a `groupby` yielding min and max timestamps per run. Point-based segments are always shorter, which is the visible difference.

`Trajectory.clip` wraps that function and returns a `TrajectoryCollection`. This is the library's most consistent habit: operations that can produce zero, one or many trajectories return a collection, never a mutated original. Splitting follows the same rule. `TemporalSplitter` with `mode="day"` is the usual entry point, but the module also ships `ObservationGapSplitter` for recording gaps, `SpeedSplitter` with a `max_speed` guard, `AngleChangeSplitter`, `ValueChangeSplitter` and `StopSplitter`.

Stops get their own file. `TrajectoryStopDetector._process_traj` walks the points once, maintaining a trailing window trimmed until it spans at least `min_duration`. Inside the window it runs a cheap bounding-box diagonal test first and only then the exact `mrr_diagonal` test of the minimum rotated rectangle, accepting a stop when that diagonal stays under `max_diameter`. One pass, no quadratic rescan, and the pre-check is what makes it usable on long tracks.

If you want this in SQL instead, the same primitives exist in a columnar engine, and the [DuckDB source tour](/duckdb/) covers a query engine that can hold moving-object tables; the database-native answer is PostGIS, as the [PostgreSQL source tour](/postgres/) describes.

## Generalizers, Grid Clusters and Flow Lines

`trajectory_generalizer.py` is the cleanest inheritance in the tree. A base class resolves whether the input is a `Trajectory` or a `TrajectoryCollection`, optionally fans a collection out to a pool, and delegates thinning to `_generalize_traj`. `MinDistanceGeneralizer` keeps a point when it is at least `tolerance` from the last kept one; `MinTimeDeltaGeneralizer` does the same with timestamps. `DouglasPeuckerGeneralizer` simplifies the trajectory's whole `LineString` with `preserve_topology=False`, then keeps only the original rows whose coordinates appear in the simplified geometry, so the output is a subset of real fixes rather than synthetic vertices.

Aggregation goes the other way. `TrajectoryCollectionAggregator` extracts significant points with `PtsExtractor`, which flags turns and stops rather than every fix, then clusters them and builds flow lines between cluster centroids. The clustering is `PointClusterer`: a regular grid with `cell_size` equal to `max_distance`, or `max_distance / C_EARTH * 360` when the coordinates are degrees, where each point joins the nearest centroid within a 3x3 cell neighbourhood and centroids are recomputed with `statistics.fmean`.

Cleaning and smoothing round out the module list. `IqrCleaner` drops rows outside an interquartile fence, `OutlierCleaner` filters on a maximum speed. `KalmanSmootherCV` is the only optional-dependency code in the package: importing `trajectory_smoother` pulls Stone Soup, and `movingpandas/__init__.py` wraps that import in a `try/except ImportError`. The smoother builds a constant-velocity model and converts geographic input to EPSG:3395.

Export is deliberately thin. `to_traj_gdf` produces the one-row-per-trajectory summary, with `agg` supporting `"mode"` and quantile strings such as `"q95"`. `gdf_to_mf_json` groups a point frame by trajectory id and emits OGC Moving Features JSON.

## Honest Limits

The data model is the limit. A trajectory is one object moving through time, so anything with branching, gaps or uncertain identity stays outside: `TrajectoryCollection` groups by a column you supply, and an object that changes its id mid-day becomes two trajectories.

Performance follows pandas. Every kinematic column is a row-wise `apply` in the worst case, `add_speed` on a collection with `n_processes=1` is a Python loop over trajectories, and the multiprocessing path pickles whole `Trajectory` objects to workers.

Units are checked only as far as the CRS declares them. A CRS with an exotic axis unit still computes, thanks to the fallback that assumes metres and warns, so a bad `crs=` produces plausible speeds. Direction has the same trust problem: it is a bearing between consecutive fixes, so a stationary period produces near-random headings that only a stop filter removes.

Finally, the optional pieces are genuinely optional. Stone Soup is not installed by default, so `mpd.KalmanSmootherCV` can disappear with a warning at import time, and the hvplot and folium rendering paths pull a heavy visualisation stack. The core trajectory mathematics needs `geopandas`, `shapely>=2.0` and `geopy`.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "MovingPandas Internals: Trajectory Objects, Speed Columns and Polygon Clipping",
  "description": "Inside MovingPandas source: how Trajectory and TrajectoryCollection wrap GeoPandas, derive speed and direction columns, clip tracks by polygon and generalize.",
  "datePublished": "2026-12-14",
  "dateModified": "2026-12-14",
  "author": {"@type": "Organization", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "url": "https://pyshine.com"},
  "mainEntityOfPage": "https://pyshine.com/movingpandas/",
  "about": {"@type": "SoftwareSourceCode", "name": "MovingPandas", "codeRepository": "https://github.com/movingpandas/movingpandas"}
}
</script>
