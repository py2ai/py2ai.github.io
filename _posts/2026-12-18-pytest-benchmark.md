---
layout: post
title: "pytest-benchmark Internals: How It Calibrates Rounds, Computes Stats, and Fails CI on Slowdowns"
description: "A tour of pytest-benchmark 5.3.1 internals: timer calibration, Welford precision rounds, quartile stats, saved-run storage, and compare-fail gates."
date: 2026-12-18
header-img: "img/post-bg.jpg"
permalink: /pytest-benchmark/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/pytest-benchmark/ionelmc-pytest-benchmark-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Profiling]
keywords: pytest-benchmark internals, python microbenchmark, benchmark rounds calibration, performance regression testing, pytest fixture benchmark
author: "PyShine"
---

You time a function once, get 412 microseconds, time it again after a coffee refill and get 468. Neither number is wrong; the measurement was never specified well enough to be a claim. Microbenchmarks on a laptop with a browser open are dominated by everything except the code you meant to measure, and what breaks first is the arithmetic you did on two noisy samples.

That is the gap `pytest-benchmark` fills, and it fills it with more opinion than its one-line usage suggests. It measures the timer itself, grows the loop count until one round is long enough to mean something, decides how many rounds the wall-clock budget allows, aggregates those rounds into a fixed sixteen-field record, persists it as numbered JSON per machine, and turns a later slowdown into a failing exit code.

This tour reads the 5.3.1 source, from the plugin entry point through the fixture, calibration, statistics, both storage backends, the comparison table, and the regression gate. Every line reference was checked against the checked-out tree.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pytest-benchmark/ionelmc-pytest-benchmark-overview-architecture.svg" alt="pytest-benchmark overview architecture: pytest integration, benchmark harness, timing and calibration, stats aggregation, terminal reporting, storage backends, extension hooks" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The overview: pytest wiring on the left, the harness and calibration core in the middle, statistics and reporting on the right, storage and hooks underneath.</em></p>

Reading the overview from left to right:

- [`pytest_configure`](https://github.com/ionelmc/pytest-benchmark/blob/master/src/pytest_benchmark/plugin.py#L550) runs with `trylast=True` so other plugins finish initialising, builds `BenchmarkSession`, loads comparisons, and registers it as a named plugin.
- [`benchmark`](https://github.com/ionelmc/pytest-benchmark/blob/master/src/pytest_benchmark/plugin.py#L483) is the fixture users touch: it merges `@pytest.mark.benchmark` kwargs over session options, yields a `BenchmarkFixture`, and calls `_cleanup()` after teardown.
- [`BenchmarkFixture.__call__`](https://github.com/ionelmc/pytest-benchmark/blob/master/src/pytest_benchmark/fixture.py#L189) is a one-shot gate: a second call in the same test raises `FixtureAlreadyUsed` instead of producing an unrelated measurement.
- [`_calibrate_timer`](https://github.com/ionelmc/pytest-benchmark/blob/master/src/pytest_benchmark/fixture.py#L397) grows the inner loop until one round clears the target duration, so timer resolution stops dominating the result.
- [`_run_until_precise`](https://github.com/ionelmc/pytest-benchmark/blob/master/src/pytest_benchmark/fixture.py#L265) is the optional stopping rule: Welford variance, a normal quantile from the confidence level, and a per-round relative-margin test.
- [`Stats`](https://github.com/ionelmc/pytest-benchmark/blob/master/src/pytest_benchmark/stats.py#L17) holds raw durations and derives min, max, mean, stdev, median, quartiles, outlier counts, and ops per second as cached properties.
- [`Metadata.as_dict`](https://github.com/ionelmc/pytest-benchmark/blob/master/src/pytest_benchmark/stats.py#L232) shapes the JSON record that both storage backends and the compare table consume.
- [`TableResults.display`](https://github.com/ionelmc/pytest-benchmark/blob/master/src/pytest_benchmark/table.py#L58) computes column widths and best/worst values, then colours winners green and losers red.
- [`FileStorage`](https://github.com/ionelmc/pytest-benchmark/blob/master/src/pytest_benchmark/storage/file.py#L10) numbers every saved run in a per-machine directory and loads them back for comparison.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pytest-benchmark/ionelmc-pytest-benchmark-architecture.svg" alt="pytest-benchmark detail architecture: pytest hooks, fixture harness, timers and calibration, stats aggregation, reporting, storage backends, hookspecs, standalone CLI" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: 34 nodes across eight groups, including the standalone CLI that replays saved JSON without running pytest.</em></p>

## The fixture is a small state machine, not a stopwatch

A fixture that could be called twice would have to decide what to do with the first call's statistics, so this one refuses. `_mode` starts as `None`, becomes `'benchmark(...)'` on the first call, and any later call raises `FixtureAlreadyUsed` naming the previous mode. `benchmark.pedantic(...)` and `benchmark.weave(...)` follow the same pattern, so mixed modes fail loudly.

The fixture also knows what it may not do. `pytest_runtest_setup` validates marker keywords against an allow-list: `max_time`, `min_rounds`, `min_time`, `precision`, `confidence`, `timer`, `group`, `disable_gc`, `warmup`, `warmup_iterations`, `calibration_precision`, `cprofile`. A typo becomes an error, not a silently ignored setting.

Measurement hygiene lives in `PauseInstrumentation`, which stashes `sys.gettrace()` and `sys.getprofile()`, clears both while timing, and restores them after. That stops coverage tools and debuggers from inflating numbers. The runner closure from `_make_runner` does the same for the collector: it remembers whether GC was enabled, disables it under `--benchmark-disable-gc`, and restores it in a `finally` block. On teardown `_cleanup` warns if the fixture was never used, catching the mistake of taking the fixture and never calling it.

Parallelism is refused outright. `BenchmarkSession` inspects `PYTEST_XDIST_WORKER` and the `dist` option, and if either says xdist, benchmarks are disabled and a warning is emitted at unconfigure time.

## From one function call to a calibrated round

Defaults are deliberately small: `--benchmark-min-time` is `0.000005` seconds, `--benchmark-max-time` is `1.0`, `--benchmark-min-rounds` is `5`, and `--benchmark-calibration-precision` is `10`. Calibration first measures the timer. `compute_timer_precision` samples back-to-back call pairs for at most one second, keeps the smallest positive delta over at most 100 points, and that becomes the floor. Then `min_time = max(min_time, precision * 10)` and an estimate threshold of half the target.

Growth is blunt: start at one iteration, multiply by ten until the duration reaches that threshold, then replace blind growth with one calculation, `loops = ceil(min_time * loops / duration)`. Two details matter. If that lands on a single loop while already past the threshold, calibration bails immediately, since a function a hundred times slower than the timer needs no scaling. And once the estimate step is taken, the target is not re-derived from the previous count, so one slow call cannot spiral the loop count.

Given `(duration, loops, loops_range)`, `_raw` derives the round count from the budget: `rounds = ceil(max_time / duration)`, then `max(rounds, min_rounds)`, then `min(rounds, sys.maxsize)`. A 40-microsecond round gets 25,000 candidates inside the one-second budget; a 300-millisecond round still gets five, because `min_rounds` outranks time. Warmup is off on CPython and on for PyPy, capped by both `--benchmark-max-time` and `--benchmark-warmup-iterations` (default 100,000). Every round is divided by its iteration count before entering the statistics, so the recorded unit is always one call.

## When "enough rounds" becomes a statistical claim

Fixed round counts are a heuristic; `--benchmark-precision` replaces it with a sequentially updated interval. `_run_until_precise` computes `z = statistics.NormalDist().inv_cdf(0.5 + confidence / 2)`, which is about 2.576 at the default confidence of `0.99`, then maintains Welford's online mean and second moment `m2` instead of re-scanning a growing list.

The test runs only when `n >= min_rounds` and `n >= 2` and the mean is positive: `rel_margin = z * stddev / sqrt(n) / mean`, returning as soon as that margin is at or below the target. Because `max_rounds` is still the budget-derived count, precision mode can stop early but never runs forever. That matters when your inputs are randomized by [Hypothesis](/hypothesis/), where a fixed count samples unevenly.

Aggregation is split across two objects. `Stats` holds `data` and serializes sixteen fields: `min`, `max`, `mean`, `stddev`, `rounds`, `median`, `iqr`, `q1`, `q3`, `iqr_outliers`, `stddev_outliers`, `outliers`, `ld15iqr`, `hd15iqr`, `ops`, `total`. Most are cached properties computed once from a sorted copy. Quartiles switch methods on parity: odd round counts use the weighted Method 3 formulas with 0.25 and 0.75 coefficients, even counts use Method 2, the median of each half. `hd15iqr` is a Tukey upper fence found with `bisect_right` against `q3 + 1.5 * iqr` and indexing at `pos - 1`, with a source comment explaining why `sorted_data[pos]` would be an outlier. `outliers` is a two-part string, standard-deviation then Tukey, which is why tables print values like `1;3`.

`Metadata` adds identity: name, fullname, group, param, params, extra_info, iterations, and an option snapshot. `Metadata.update` divides duration by iterations before delegating, and `as_dict` decides how much to include: nested stats, raw `data`, a flat form for tables, and optional cProfile rows cut to a default top 25 per column. `normalize_stats` exists only for compatibility: files written before 3.1.0 lack `ops`, which is backfilled on load as `1 / mean`.

## From a stats dict to a readable table

The table layer never trusts input ordering. `compute_best_worst` scans each visible column and picks max or min by metric: `ops` is the one where higher wins, everything else is a duration where lower wins. `TableResults.compute_scale` asks the `pytest_benchmark_scale_unit` hook for a prefix and multiplier, so a run whose fastest row is 40 microseconds prints in microseconds while one at 0.2 seconds prints in seconds. Widths come from the widest formatted value per column, plus ten characters of right padding once a group holds more than one benchmark for the relative baseline. Winners are green, losers red, both bold. Richer layout than ASCII columns is [Rich](/rich/) territory.

Comparison rendering is a subclass, `CompareBetweenResults`, printing percentage deltas against each saved run instead of absolute numbers. Names come from a formatter table picked by `--benchmark-name`: `short` strips a leading `test_` and appends the last path segment of the source, `normal` truncates that segment to twelve characters, `long` keeps everything, `trial` uses the trial number. The histogram is a pygal `CustomBox` in Tukey mode fed seven values per benchmark: `min`, `ld15iqr`, `q1`, `median`, `q3`, `hd15iqr`, `max`, with the chart maximum clamped to `min(row['max'], row['hd15iqr'])` so one pathological round cannot flatten every other box into a line.

## Saved runs, comparison modes, and the regression gate

Storage defaults to `file://./.benchmarks`. `FileStorage` puts runs under a per-machine directory when a machine id is known and names them with a four-digit counter plus the save label: it globs `[0-9][0-9][0-9][0-9]_*`, sorts descending, parses the newest name's first field, adds one, and zero-pads. Saving asserts the target file does not exist: a guard against double counting, not a lock. Loading parses JSON, normalizes stats, caches by path, and yields relative paths; `load_benchmarks` strips the common path prefix across all loaded files so the compare table does not repeat three identical absolute directories.

`handle_loading` implements the modes. With `--benchmark-compare` and no argument it takes the last stored run, `list(self.storage.load())[-1:]`; with an argument it passes the pattern to the backend, which for Elasticsearch can be an id prefix. Whenever comparison data exists the `pytest_benchmark_compare_machine_info` hook fires, and the default warns when serialized machine info differs from the saved run, because a different CPU or Python build makes the delta less meaningful.

Regression gating sits on top of comparison. `parse_compare_fail` accepts `field:value`, where the field is one of `min`, `max`, `mean`, `median`, `stddev`, `iqr` and the value is a percentage like `5%` or an absolute difference like `0.001`. Percentages go to `PercentageRegressionCheck`, which computes `current / compared * 100 - 100` and treats a zero baseline as infinite regression; absolute values go to `DifferenceRegressionCheck`. `check_regressions` raises `PerformanceRegression` when any check fires, and `pytest_terminal_summary` re-raises it rather than swallowing it, so the process exits non-zero and CI actually fails.

## The hooks are the real extension surface

Anything that could differ between teams is a hookspec, not a config key. Firstresult hooks are `pytest_benchmark_scale_unit`, `pytest_benchmark_generate_machine_info`, `pytest_benchmark_generate_commit_info`, `pytest_benchmark_group_stats`, and `pytest_benchmark_generate_json`; additive ones are `pytest_benchmark_update_machine_info`, `pytest_benchmark_update_commit_info`, `pytest_benchmark_update_json`, and `pytest_benchmark_compare_machine_info`. Default grouping lives in the plugin and understands `group`, `name`, `func`, `fullname`, `fullfunc`, `param`, and `param:NAME`, joined into a composite key.

The console scripts `pytest-benchmark` and `py.test-benchmark` both point at `cli.main`, which rebuilds a session, table, and optional `CSVResults` renderer from saved JSON without invoking pytest. It is argparse-based rather than [Click](/click/)-based, matching pytest's own option style.

## Honest Limits

The numbers are only as good as the box. Nothing pins CPU affinity, disables frequency scaling, or isolates network and disk noise; `disable_gc` and the instrumentation pause remove two distortions, not all of them. Benchmarking under xdist is not discouraged but disabled, so parallelising a suite and measuring it accurately are mutually exclusive in one run. Warmup is off by default on CPython, so a cold page cache is not modelled. Outliers are counted, never removed: `min` and `max` are real extremes, and the Tukey fences are advisory values rather than filters. File storage has no locking beyond the existence assertion, so two CI jobs writing one directory can collide, and the Elasticsearch backend is only as consistent as its cluster. Precision mode shares the same round budget as fixed mode, so a very noisy machine hits the cap with a margin wider than requested, and cross-machine comparison is a warning about mismatched machine info, not a normalisation.

<script type="application/ld+json">
{"@context": "https://schema.org", "@type": "TechArticle", "headline": "pytest-benchmark Internals: How It Calibrates Rounds, Computes Stats, and Fails CI on Slowdowns", "description": "A tour of pytest-benchmark 5.3.1 internals: timer calibration, Welford precision rounds, quartile stats, saved-run storage, and compare-fail gates.", "datePublished": "2026-12-18", "dateModified": "2026-12-18", "author": {"@type": "Person", "name": "PyShine"}, "publisher": {"@type": "Organization", "name": "PyShine", "logo": {"@type": "ImageObject", "url": "https://pyshine.com/assets/img/diagrams/pytest-benchmark/ionelmc-pytest-benchmark-overview-architecture.svg"}}, "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/pytest-benchmark/"}}
</script>
