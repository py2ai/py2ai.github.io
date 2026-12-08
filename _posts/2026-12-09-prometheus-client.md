---
layout: post
title: "prometheus-client Internals: From labels() to the /metrics Text Scrape"
description: "Trace prometheus-client from labels() child caching through mutex and mmap values to the text scrape, with verified line numbers from the real tree."
date: 2026-12-09
header-img: "img/post-bg.jpg"
permalink: /prometheus-client/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/prometheus-client/prometheus-prometheus-client-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Observability]
keywords: prometheus-client, python metrics, prometheus instrumentation, histogram buckets, multiprocess mode, exposition format
author: "PyShine"
---

You add a `Counter`, call `labels()` on every request, and point Prometheus at `/metrics`. The numbers look right until a label value silently grows the child cache, or a histogram's buckets do not line up with the query you wrote, or a multi-worker Gunicorn deployment exports the same series several times. Those failures come from small design choices inside `prometheus-client`, and once you can name them the symptoms stop being mysterious.

The package is the official Python client for Prometheus: pure Python, one directory, roughly two dozen modules. The modern tree is not organized the way older tutorials describe: wrappers live in `metrics.py`, the `Metric` model moved to `metrics_core.py`, samples to `samples.py`, and `openmetrics` is now a package. This tour follows the real `master` tree; every path, symbol and line number was checked against the clone.

The thread that explains the library is a single scrape: a label tuple goes into `labels()`, becomes a cached child object, writes a float through either a mutex or a memory map, is collected into a `Metric`, and is finally flattened into text by `generate_latest()`. Follow that thread and the rest is detail.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/prometheus-client/prometheus-prometheus-client-overview-architecture.svg" alt="prometheus-client overview: metric wrappers feed a CollectorRegistry; values feed mutex or mmap storage; the registry feeds generate_latest" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The overview: wrappers on the left, value storage and the registry in the middle, the text encoder on the right, and built-in collectors registering at import.</em></p>

Reading the overview from left to right:

- [`MetricWrapperBase.labels`, L139](https://github.com/prometheus/client_python/blob/master/prometheus_client/metrics.py#L139) turns a label tuple into a cached child.
- [`MetricWrapperBase.__init__`, L103](https://github.com/prometheus/client_python/blob/master/prometheus_client/metrics.py#L103) allocates the child cache and decides registration.
- [`Histogram.observe`, L677](https://github.com/prometheus/client_python/blob/master/prometheus_client/metrics.py#L677) increments the first bucket the value fits.
- [`Histogram._child_samples`, L708](https://github.com/prometheus/client_python/blob/master/prometheus_client/metrics.py#L708) turns buckets into cumulative counts.
- [`MutexValue`, L17](https://github.com/prometheus/client_python/blob/master/prometheus_client/values.py#L17) guards one float with a lock.
- [`MmapedDict`, L50](https://github.com/prometheus/client_python/blob/master/prometheus_client/mmap_dict.py#L50) defines the mmap file layout for multiprocess mode.
- [`mmap_key`, L150](https://github.com/prometheus/client_python/blob/master/prometheus_client/mmap_dict.py#L150) builds the series identity used as the file key.
- [`CollectorRegistry`, L26](https://github.com/prometheus/client_python/blob/master/prometheus_client/registry.py#L26) registers collectors and yields their metrics.
- [`generate_latest`, L283](https://github.com/prometheus/client_python/blob/master/prometheus_client/exposition.py#L283) renders the registry into the Prometheus text format.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/prometheus-client/prometheus-prometheus-client-architecture.svg" alt="prometheus-client detail: metric classes build Sample tuples; mutex and mmap values store numbers; the registry feeds generate_latest, the WSGI and ASGI apps, the textfile writer and the Pushgateway client" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: seven clusters covering wrappers, the Metric model, both value implementations, the registry, exposition paths, built-in collectors and the float formatter.</em></p>

## Metric wrappers and the label child cache

`MetricWrapperBase` at line 64 is the shared parent of `Counter` (line 300), `Gauge` (line 380), `Summary` (line 515), `Histogram` (line 585), `Info` (line 721) and `Enum` (line 759). Its constructor at line 103 builds the full name, validates the label names, and — when the metric has label names but no values — allocates a `_metrics` dict at line 129 to hold children. A metric with no labels initializes its storage immediately and registers itself; a parent with labels defers that work until a child exists.

`labels()` at line 139 is the hot path. It stringifies every value, then does a plain dict lookup on the resulting tuple at lines 183–187 without taking the lock. Only a miss enters the lock at line 189, constructs `self.__class__(...)` at line 201, and stores the child under that tuple. The child cache is therefore keyed by Python's tuple hash over the stringified values, not by a bespoke hash function. That has a practical consequence: `metric.labels(1)` and `metric.labels('1')` address the same child, because both become the string `'1'`.

The wrapper is also where naming is enforced. `_build_full_name` at line 26 prepends the namespace and subsystem, and strips a trailing `_total` from counters at lines 35–36 so the sample layer can add it back in OpenMetrics style. `validation.py` pins the grammar: `METRIC_NAME_RE` at line 5 allows colons, `METRIC_LABEL_NAME_RE` at line 6 does not, and names beginning with `__` are reserved at line 7. The `le` and `quantile` label names are claimed by the histogram and summary classes through `_reserved_labelnames` at lines 621 and 546.

`Info` and `Enum` are often misused. `Info` publishes labels with a constant value of 1, the idiomatic way to expose build metadata. `Enum` maps one active state to 1 and the rest to 0, so the series set stays stable. Both ride on the same wrapper and child cache as the numeric types.

## Histograms store buckets, not quantiles

`Summary` is almost trivially small. `_metric_init` at line 548 creates only a count and a sum, and `observe` at line 554 increments both. The `quantile` label is merely reserved at line 546; no quantile is computed in the process. This is deliberate: per-process quantiles cannot be aggregated, so Prometheus computes them at query time from the count and sum pair, or from a histogram.

Histograms keep one value per bound. `DEFAULT_BUCKETS` at line 622 lists fifteen bounds from 0.005 up to +Inf. `_prepare_buckets` at line 648 converts them to floats, rejects NaN, requires strictly increasing order, appends +Inf when it is missing, and refuses fewer than two buckets. `_metric_init` at line 662 then creates a separate value object for each bound, carrying an `le` label rendered by `floatToGoString`.

`observe` at line 677 is subtly non-cumulative. It increments the sum, then walks the bounds and increments only the first bucket where `amount <= bound`, breaking out of the loop. Values above every bound reach the +Inf bucket through the `else` at line 698. Cumulative counts appear only at read time: `_child_samples` at line 708 keeps a running `acc`, emits each `_bucket` sample with that running total, and reuses the final `acc` as `_count`. Storing per-bucket deltas means a single observation writes exactly one slot.

## Two value implementations

Every number ultimately passes through a value class chosen once at import. `get_value_class` at line 152 returns `MultiProcessValue()` when `PROMETHEUS_MULTIPROC_DIR` or the legacy lower-case variable is set, and the plain `MutexValue` otherwise; the result is bound to `ValueClass` at line 163. The decision is made at import because metric objects may be created by third-party libraries, so an environment variable is the only switch a deployer controls.

`MutexValue` at line 17 is exactly what it sounds like: one float, one `threading.Lock`, and `inc`, `set` and `get` methods that take the lock. It is fast enough for ordinary instrumentation and has no cross-process story.

`MultiProcessValue` at line 48 returns a `MmapedValue` class sharing a single global lock at line 62. Each value maps a file named `<type>_<pid>.db` under the multiprocess directory at lines 94–96, so two processes never share mutable memory. A key built by `mmap_key` at line 150 selects the slot inside that file. After a fork the class notices the PID change at line 103, closes the inherited files and resets every value, which stops a child from appending to the parent's counters.

`MmapedDict` at line 50 defines the format: a four-byte used counter, four bytes of padding, then entries consisting of a length-prefixed UTF-8 key padded to eight-byte alignment followed by two doubles, the value and a timestamp. The initial file is `1 << 16` bytes at line 7, and `_init_value` at line 110 doubles the mapping when the next key does not fit. Values are written with direct slice assignment rather than `struct.pack_into`, because the latter temporarily writes zero and readers can observe it.

`mmap_key` serializes `[metric_name, name, labels, help_text]` as JSON with `sort_keys=True`, so the identity includes the help text as well as the label set. Editing a metric's documentation therefore creates a new slot rather than reusing the old one — which explains many "series restarted" graphs after a deploy.

## From labels to a scrape body

`CollectorRegistry` at line 26 keeps two dictionaries: collector to names, and name to collector. `register` at line 45 computes the names a collector will expose and raises `DuplicateTimeseries` if any of them are already taken. `_get_names` at line 67 derives those names from `describe()`, or from `collect()` when auto-describe is enabled, and adds type-specific suffixes from the table at lines 83–89. `collect` at line 96 copies the collector map under the lock, then yields metrics outside it, which keeps a slow collector from blocking registration. `REGISTRY` at line 178 is simply `CollectorRegistry(auto_describe=True)`.

`generate_latest` at line 283 is the text encoder. For each metric it emits `# HELP` and `# TYPE` at lines 336–338, munges counter names to `_total` at line 323 and info names to `_info` at lines 324–326, and writes one line per sample through the nested `sample_line` helper at line 294. Labels are sorted at line 300 for stable output, timestamps become integer milliseconds at line 306, and the assembled buffer is encoded as UTF-8 at line 358. `floatToGoString` at line 9 of `utils.py` is what makes `+Inf`, `-Inf`, `NaN` and the Go-style exponent form at lines 20–24 match what the server expects.

Serving is separate from encoding. `make_wsgi_app` at line 131, `start_wsgi_server` and its `start_http_server` alias at lines 240 and 280, `write_to_textfile` at line 496 and `push_to_gateway` at line 641 all produce or ship the same bytes. `choose_encoder` at line 361 selects the OpenMetrics encoder when the `Accept` header asks for it — the implementation in `openmetrics/exposition.py` at line 66 — and otherwise falls back to the plain format whose content type is declared at line 51. `make_asgi_app` at line 26 of `asgi.py` reuses the same `_bake_output` path, which is why ASGI frameworks avoid the trailing-slash redirect that a plain `mount` introduces. Run this exposition server beside [Prometheus](/prometheus/), graph it in [Grafana](/grafana/), or store it in [VictoriaMetrics](/victoriametrics/); the bytes on the wire are what those sections describe.

## Built-in collectors and the multiprocess merge

Three collectors register at import. `GCCollector` at line 9 is CPython-only, checking `gc.get_stats` and the implementation at line 13, and exports collected, uncollectable and collection counts per generation. `PlatformCollector` at line 8 publishes `python_info` with version, implementation and major/minor/patchlevel labels. `ProcessCollector` at line 16 parses `/proc/<pid>/stat`, converting jiffies with `SC_CLK_TCK` at lines 31–33 and page counts with the page size from line 10 or the 4096 fallback at line 13; virtual memory, RSS, start time, CPU seconds, open file descriptors and the descriptor limit all come from that text.

Multiprocess mode needs a different collector because values live in files rather than in this process. `MultiProcessCollector` at line 19, once registered, globs `*.db` at line 170 and calls `merge` at line 36. `_read_metrics` at line 47 parses each filename into a type and PID, then rebuilds the series key from the JSON blob at line 54. Gauges follow their declared mode at lines 108–126, choosing min, max, sum or mostrecent; histograms add per-PID bucket deltas at lines 128–140 and re-accumulate them at lines 146–160; counters and summaries are summed at line 143. The result is a fresh `Metric` list the encoder cannot distinguish from single-process output.

That design explains the operational rules. The directory must be wiped between process restarts, because files are never garbage-collected. `mark_process_dead` at line 177 removes only live-gauge files for a PID, so counters accumulate until you clean the directory. Scraping the same directory from several replicas double-counts, which is why the documented deployment is one scraper per directory.

## Honest Limits

The client cannot fix what the wire format cannot express. Summary quantiles are not computed locally, so a `Summary` gives you a count and a sum, not the p99 you may expect. Histogram bucket boundaries are fixed at construction; changing them later means a new metric name or a fresh process. Exemplars are not implemented in multiprocess mode — `set_exemplar` is a no-op in `values.py` — and `remove()` and `clear()` warn instead of working. Histogram aggregation in that mode also costs a full scan of every file on each scrape. A label value that is unbounded turns the child cache into a leak, because `labels()` never evicts; `remove()` is the only escape, and it is unavailable in multiprocess mode. Finally, `MmapedDict` grows by doubling a mapping, which is bounded by address space rather than by the number of live series. None of this is hidden; it is simply easier to see once you know which object is doing the work.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "prometheus-client Internals: From labels() to the /metrics Text Scrape",
  "description": "Trace prometheus-client from labels() child caching through mutex and mmap values to the text scrape, with verified line numbers from the real tree.",
  "datePublished": "2026-12-09",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "url": "https://pyshine.com"},
  "mainEntityOfPage": "https://pyshine.com/prometheus-client/"
}
</script>
