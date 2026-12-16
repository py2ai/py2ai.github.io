---
layout: post
title: "Workalendar Internals: How Python Computes Working Days and Holidays Worldwide"
description: "A source tour of Workalendar: the Calendar class, its per-year holiday cache, Easter and lunar mixins, the ISO registry and the precomputed solar terms."
date: 2026-12-17
header-img: "img/post-bg.jpg"
permalink: /workalendar/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/workalendar/peopledoc-workalendar-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Date and Time]
keywords: workalendar, python working days, business days python, holiday calendar python, iso 3166 calendar, easter calculation, solar terms, add_working_days
author: "PyShine"
---

Every product eventually promises "we will get back to you within five working days", and every team then discovers that the sentence is not about arithmetic. It is about a country, a year, and a table of dates someone else controls. The naive fix is a hardcoded list that rots the first time a government declares a one-off bank holiday, and the deadline logic starts promising dates nobody is in the office to honour.

Workalendar exists because that problem kept repeating. It began in 2013 inside PeopleDoc's ticketing application as a way to compute SLA deadlines, with France and the United States as the only calendars. Thirteen years of contributions later, the tree at `master` holds 177 Python files across six regional packages, with 237 classes decorated to carry an ISO code.

What makes the repository worth reading is not the number of countries but the shape of the answer. One `Calendar` class owns the cache, the weekend rule and the day-walking loops; a dozen mixins describe religious and lunar holiday families; each country module is a short declaration of flags and fixed dates. Around that sit an ISO registry and a small astronomy layer that turns equinoxes and solar terms into dates without forcing every user to install an ephemeris package.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/workalendar/peopledoc-workalendar-overview-architecture.svg" alt="Workalendar architecture overview: core Calendar classes, holiday mixins, region packages, ISO registry and astronomy layer" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Overview of the Workalendar packages: one core module, mixins that describe holiday families, country packages that only declare flags, and the registry and astronomy layers around them.</em></p>

Reading the overview from left to right:

- [CoreCalendar, L506](https://github.com/peopledoc/workalendar/blob/master/workalendar/core.py#L506) — the real root: it declares `FIXED_HOLIDAYS` and `WEEKEND_DAYS` as empty tuples and creates the per-instance `_holidays` dict.
- [holidays(), L540](https://github.com/peopledoc/workalendar/blob/master/workalendar/core.py#L540) — the only entry point most users touch; it returns the cached year, or computes it once, sorts the tuples and stores them.
- [get_calendar_holidays(), L534](https://github.com/peopledoc/workalendar/blob/master/workalendar/core.py#L534) — the seam between the two halves of a calendar: `get_fixed_holidays(year) + get_variable_days(year)`.
- [ChristianMixin, L68](https://github.com/peopledoc/workalendar/blob/master/workalendar/core.py#L68) — the largest mixin, a wall of `include_*` booleans backed by Easter offsets such as Good Friday at Easter minus two days.
- [is_working_day(), L578](https://github.com/peopledoc/workalendar/blob/master/workalendar/core.py#L578) — three rules in priority order: explicit `extra_working_days` win, weekends lose, then `is_holiday()` decides.
- [add_working_days(), L627](https://github.com/peopledoc/workalendar/blob/master/workalendar/core.py#L627) — no clever maths, just a loop stepping one calendar day at a time until enough working days are counted.
- [IsoRegistry, L7](https://github.com/peopledoc/workalendar/blob/master/workalendar/registry.py#L7) — the lookup table built by importing the `__all__` of six regional packages, keyed by ISO 3166-1 and 3166-2 codes.
- [iso_register(), L6](https://github.com/peopledoc/workalendar/blob/master/workalendar/registry_tools.py#L6) — a three-line decorator stamping `__iso_code` on a class; 237 classes in the tree use it.
- [astronomy.py, L1](https://github.com/peopledoc/workalendar/blob/master/workalendar/astronomy.py#L1) — the whole plugin switch is a `try: import skyfield` block that falls back to gzipped precomputed tables.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/workalendar/peopledoc-workalendar-architecture.svg" alt="Workalendar detailed architecture: calendar core, religious and lunar mixins, working day arithmetic, ISO registry, astronomy layer and concrete calendars" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Detail view: how the mixin chain, the day-arithmetic helpers, the registry decorator and the two astronomy backends connect inside one installed package.</em></p>

## The class ladder behind one call to holidays()

The inheritance chain is deliberately shallow. `CoreCalendar` owns storage and the day rules, `Calendar` adds the near-universal New Year and an optional Labour Day, and the mixins sit to the left in the MRO. A concrete calendar is literally a tuple of bases: `class WesternCalendar(WesternMixin, Calendar)` at [L1039](https://github.com/peopledoc/workalendar/blob/master/workalendar/core.py#L1039). France is then a dozen lines — `@iso_register('FR')` at [L5](https://github.com/peopledoc/workalendar/blob/master/workalendar/europe/france.py#L5), six `include_*` flags, and three fixed dates appended to the inherited tuple.

Because the year is computed lazily, the cache is what makes this cheap. `holidays()` returns a sorted tuple of `(date, label)` pairs, so callers can index it or build a set from it; `holidays_set()` does the latter for the hot paths. The `name` property is the quietest clever bit — a custom `classproperty` descriptor at [L514](https://github.com/peopledoc/workalendar/blob/master/workalendar/core.py#L514) that reads the first non-empty docstring line, so every calendar has a human label for a dropdown without anyone writing one.

Lookup by ISO code is nine-tenths import discipline. `IsoRegistry.__init__` at [L31](https://github.com/peopledoc/workalendar/blob/master/workalendar/registry.py#L31) walks `STANDARD_MODULES`, imports each regional package, reads its `__all__` and collects `__iso_code` from each class; `register()` refuses anything that is not a `Calendar` subclass, raising `ISORegistryError`. The subtlety is subregions: `get()` is a plain dict lookup that returns `None`, while `get_subregions('DE')` at [L74](https://github.com/peopledoc/workalendar/blob/master/workalendar/registry.py#L74) filters the registry by the `"DE-"` prefix. That is how a UI offers "Germany" as one option while the engine still resolves `DE-BE` to Berlin. The module ends with `registry = IsoRegistry()` at [L125](https://github.com/peopledoc/workalendar/blob/master/workalendar/registry.py#L125), so importing the registry imports every regional package at once.

## Working days are a loop, not a formula

There is no arithmetic shortcut anywhere in the working-day code, and that is a feature. `add_working_days()` normalises the sign with `abs()`, then walks one day at a time asking `is_working_day()` about each candidate. Subtraction is the same function with a negative delta: `sub_working_days()` at [L669](https://github.com/peopledoc/workalendar/blob/master/workalendar/core.py#L669) just forces the sign.

`get_working_days_delta()` at [L814](https://github.com/peopledoc/workalendar/blob/master/workalendar/core.py#L814) takes the same approach over a range: it silently swaps reversed endpoints, returns zero for identical dates, and counts the start day only when `include_start=True`.

The exception lists are what make this usable in production. Every method accepts `extra_working_days` and `extra_holidays`, converts them to tuples of clean dates per call, and lets the working list win, so a one-off "everyone works Saturday before the launch" is an argument rather than a subclass. Type hygiene lives in the module-level `cleaned_date()` at [L35](https://github.com/peopledoc/workalendar/blob/master/workalendar/core.py#L35), which accepts a `date` or any object with a `date()` method and raises `UnsupportedDateType` otherwise. Two helpers absorb the calendar-arithmetic that country modules would otherwise repeat: `get_nth_weekday_in_month()` at [L713](https://github.com/peopledoc/workalendar/blob/master/workalendar/core.py#L713), which returns `None` instead of overrunning a month, and `get_last_weekday_in_month()` at [L743](https://github.com/peopledoc/workalendar/blob/master/workalendar/core.py#L743). "The last Monday in May" collapses to one call, which is why the US federal base class in [usa/core.py](https://github.com/peopledoc/workalendar/blob/master/workalendar/usa/core.py#L8) supports 55 state and agency files with little duplication.

## From a 2013 SLA helper to a 177-file calendar tree

The build facts explain why the design looks the way it does. The package is 177 `.py` files, distributed lopsidedly the way real usage produces: `usa` 55, `europe` 42, `africa` 12, `asia` 12, `america` 11, `oceania` 4, with 27 of them being tests. `setup.cfg` declares version `17.1.0.dev0`, `python_requires = >=3.7`, and six runtime dependencies — `python-dateutil`, `lunardate`, `convertdate`, `pyluach`, `backports.zoneinfo` below Python 3.9 and `tzdata` on Windows.

That list is the architecture in miniature. `dateutil` supplies the Western and Orthodox Easter algorithms, `lunardate` converts Chinese lunar dates to solar ones inside `LunarMixin`, `convertdate` powers the Islamic conversion in `CalverterMixin`, and `pyluach` covers Hebrew dates. Nothing astronomical is required, because anything expensive was precomputed.

The mixins are small machines. `ChineseNewYearMixin` places eve, day one and optionally days two and three, then applies Sunday-shift rules — and it overrides `get_calendar_holidays()` rather than `get_variable_days()`, because shifted holidays must be computed after the base list exists. `CalverterMixin.converted(year)` walks all 365 days of a Gregorian year mapping each into the other calendar, purely to learn which of its years overlap: brute force that is fine once per cached year and catastrophic per call. `IslamicMixin` sets `WEEKEND_DAYS = (FRI, SAT)` and warns on every computation that a religious authority may have picked a different day.

If you run scheduled jobs, this is the arithmetic underneath them: the same "count business days between two dates" question that [/luigi/](/luigi/) task graphs, [/dagster/](/dagster/) asset materialisations and [/kedro/](/kedro/) node runs must answer when deciding whether a dependency is late. Workalendar's contribution is a lookup key and a cache, not a scheduler.

## Astronomy without an ephemeris dependency

Some holidays are neither fixed dates nor Easter offsets; they are astronomical events. Qingming in Taiwan moves with the sun, and Japan's equinox days move with the season. Workalendar splits the problem in two and lets the user choose.

The default path reads precomputed tables. `precomputed_astronomy.py` loads `equinoxes.json.gz` and `solar_terms.json.gz` from the package directory and exposes two functions. `calculate_equinoxes()` at [L82](https://github.com/peopledoc/workalendar/blob/master/workalendar/precomputed_astronomy.py#L82) returns a two-tuple for a timezone, and `solar_term()` at [L102](https://github.com/peopledoc/workalendar/blob/master/workalendar/precomputed_astronomy.py#L102) validates that degrees arrive in 15-degree steps between 15 and 345 before reading the date. Coverage is bounded on purpose: `YEAR_INTERVAL = 30` at [L15](https://github.com/peopledoc/workalendar/blob/master/workalendar/precomputed_astronomy.py#L15) means thirty years either side of release, documented as 1991–2051, for four timezones only — Santiago, Hong Kong, Taipei and Tokyo. Ask outside that window and you get `NotImplementedError`, not a wrong date.

The optional path computes the value. With `skyfield` and `skyfield-data` installed, `astronomy.py` imports `skyfield_astronomy.py`, which loads the `de421.bsp` ephemeris, finds the seasons with `almanac.find_discrete`, and converges on solar terms with a Newton iteration on ecliptic longitude. The target is `newton_precision = second / 10`, one tenth of a second, seeded by a 365.25-day estimate scaled by the angular difference. A comment above `YEAR_INTERVAL` records why the tables exist at all: in 2021 Skyfield could not compute ephemerides beyond 2053-10-08.

Callers never see any of it. [Taiwan](https://github.com/peopledoc/workalendar/blob/master/workalendar/asia/taiwan.py#L29) writes `solar_term(year, 15, 'Asia/Taipei')` to place Qingming, and [Japan](https://github.com/peopledoc/workalendar/blob/master/workalendar/asia/japan.py#L68) calls `calculate_equinoxes(year, 'Asia/Tokyo')` for its two equinox holidays. The `create-astronomical-data` script rebuilds both gzipped files by pushing four timezones, 61 years and 23 solar-longitude values through the Skyfield implementation — a build step, not a runtime one.

## Honest limits

The maintenance status deserves a straight answer. `Changelog.md` stops at `v17.0.0`, dated 2023-01-01, with one unreleased entry on `master` for the coronation of King Charles III. The README's own badges point at `github.com/workalendar/workalendar` and state that the project moved to its own organisation in June 2021; `peopledoc` is the organisation where it was born, and it is the tree this tour reads. `setup.cfg` still lists Python 3.7 through 3.11, so this is a library that has not chased recent interpreters.

The README is also candid about accuracy: "some calendars may not be up-to-date", and the Islamic computation carries an explicit warning because religious authorities may announce a different day. A holiday table shipped inside a package is a snapshot, and snapshots of government decisions age quickly. The 1991–2051 astronomy window is the same trade-off in a different costume.

Then there is the cost model. Every `holidays(year)` call recomputes on a fresh instance, because the cache lives on the object rather than the class; `holidays_set()` rebuilds a set each time; and `get_working_days_delta()` calls `is_working_day()` day by day, re-deriving the holiday set at every step. That is invisible for a few thousand deadlines and expensive when looping years of SLA data — memoise the instance, not the call.

Finally, the design assumes one calendar per jurisdiction. Cross-border teams with two holiday sets, or a "follow the sun" rota, need two instances and their own intersection logic; the library will not compose that for you. What it will do is answer the original 2013 question correctly, for 237 ISO codes, without a network call.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "Workalendar Internals: How Python Computes Working Days and Holidays Worldwide",
  "description": "A source tour of Workalendar: the Calendar class, its per-year holiday cache, Easter and lunar mixins, the ISO registry and the precomputed solar terms.",
  "datePublished": "2026-12-17",
  "dateModified": "2026-12-17",
  "author": { "@type": "Person", "name": "PyShine" },
  "publisher": { "@type": "Organization", "name": "PyShine" },
  "mainEntityOfPage": { "@type": "WebPage", "@id": "https://pyshine.com/workalendar/" },
  "about": { "@type": "SoftwareSourceCode", "name": "Workalendar", "codeRepository": "https://github.com/peopledoc/workalendar" }
}
</script>
