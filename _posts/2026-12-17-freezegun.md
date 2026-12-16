---
layout: post
title: "How freezegun Freezes datetime.now() and time.time() in Python Tests"
description: "Read freezegun 1.5.5 line by line: the two datetime attributes it swaps, the five-frame ignore walk, and the four stacks behind nested freeze_time calls."
date: 2026-12-17
header-img: "img/post-bg.jpg"
permalink: /freezegun/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/freezegun/spulec-freezegun-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Date and Time]
keywords: freezegun, freeze_time, datetime.now mock, python time testing, pytest freeze time, FakeDatetime, monkeypatch time, freezegun source
author: "PyShine"
---

A test that passes at 11:59 and fails at 00:01 is not flaky; it is a test that never controlled its input. In Python that input is ambient state. `datetime.datetime.now()`, `datetime.date.today()`, `time.time()`, `time.monotonic()` and `time.strftime()` are module attributes, reachable from any function, any library, any transitive dependency, and nothing in a signature tells you which of them a code path touches. You cannot inject the clock through a constructor if the clock is read three dependencies deep.

freezegun answers with attribute replacement rather than dependency injection. The published wheel is version 1.5.5, declared in `__init__.py`. The whole library is four files: `freezegun/api.py` at 1047 lines, `freezegun/config.py` at 43, `freezegun/_async.py` at 18, and an 18-line package init that re-exports exactly two names. The suite beside it is fourteen test modules, with `test_datetimes.py` alone at 828 lines, and it encodes the behaviour that makes the design work: nesting, ticking, pickling, sqlite round-trips, asyncio loops.

This tour reads that code in the order the interpreter runs it. Every path, symbol and line number below was checked against the `master` branch, and every claim describes something you can open in the repository rather than something the README promises.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/freezegun/spulec-freezegun-overview-architecture.svg" alt="freezegun overview: freeze_time and configure feed a _freeze_time controller that installs time factories and swaps FakeDatetime and FakeDate into the datetime module" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The public surface is two functions. Everything else is the machinery that makes the second one undoable.</em></p>

Reading the overview from left to right:

- [freeze_time, L956](https://github.com/spulec/freezegun/blob/master/freezegun/api.py#L956) is a thin validation shell: it accepts a string, date, datetime, timedelta, function, generator or MayaDT, then constructs the controller object.
- [configure, L32](https://github.com/spulec/freezegun/blob/master/freezegun/config.py#L32) mutates process-wide state, and it refuses to accept both `default_ignore_list` and `extend_ignore_list` in the same call.
- [settings, L25](https://github.com/spulec/freezegun/blob/master/freezegun/config.py#L25) is the single `Settings` instance every `freeze_time` call reads at build time, so configuration is read once per context, not per clock read.
- [start, L743](https://github.com/spulec/freezegun/blob/master/freezegun/api.py#L743) is where the world changes: it picks a time factory, appends to four stacks, and patches module attributes.
- [FrozenDateTimeFactory, L527](https://github.com/spulec/freezegun/blob/master/freezegun/api.py#L527) is the default clock and the simplest one: calling it returns the same instant forever.
- [FakeDatetime, L365](https://github.com/spulec/freezegun/blob/master/freezegun/api.py#L365) subclasses the real `datetime` so that arithmetic, comparison and formatting keep working while `now()` becomes a lookup.
- [FakeDate, L322](https://github.com/spulec/freezegun/blob/master/freezegun/api.py#L322) does the same for `date`, and rewrites its own arithmetic results so types do not leak back to the real classes.
- [stop, L852](https://github.com/spulec/freezegun/blob/master/freezegun/api.py#L852) pops the stacks, replays an undo log, and rescans modules that were imported while time was frozen.
- [_should_use_real_time, L159](https://github.com/spulec/freezegun/blob/master/freezegun/api.py#L159) is the guard every fake calls first, and it is the reason you can exempt `threading` or `queue` from freezing.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/freezegun/spulec-freezegun-architecture.svg" alt="freezegun detail: config, controller, decorator layer, factories, FakeDatetime and FakeDate, and the seven fake time module functions" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view adds the decorator layer, the attribute cache, and the seven functions that stand in for the time module.</em></p>

## Four Stacks and One Nesting Counter

The controller keeps all of its state in module-level lists at lines 72 to 75: `freeze_factories`, `tz_offsets`, `ignore_lists` and `tick_flags`. They are stacks in usage only; there is no class owning them, which is precisely what lets two unrelated `freeze_time` blocks, one inside the other, agree on what the current instant is.

`start()` builds a factory, then appends to all four lists. The interesting decision is on the next line: `is_already_started = len(freeze_factories) > 0`. If the stack was already non-empty, `start()` returns the factory immediately and patches nothing. The outermost call owns the patching, every inner call only pushes state. That is why freezing time inside an already-frozen block is cheap and why the inner block sees the outer block's ignore list restored correctly on exit.

`stop()` mirrors the shape. It pops all four stacks, and then checks `if not freeze_factories`. Restoration, undo log replay, module rescan and `time` attribute restore all live behind that check. A nested `stop()` that leaves an outer frame alive does literally nothing, so an exception raised inside the inner block cannot un-freeze the outer test.

## The Attributes That Actually Change

Patching opens with two class-level assignments: `datetime.datetime = FakeDatetime` and `datetime.date = FakeDate`. Because most Python code holds a reference to the module rather than to the class, those two lines reach `datetime.datetime.now()` call sites that were written years before the test existed.

Then comes `time`: `time.time`, `time.monotonic`, `time.perf_counter`, `time.localtime`, `time.gmtime` and `time.strftime` are each bound to a module-level function in `api.py`. The nanosecond variants and the legacy `time.clock` are appended conditionally, guarded by the `hasattr` probes at the top of the file. `uuid` is handled differently again: `_UuidCreate` is set to `None` so `uuid1()` cannot reach the platform's native time source.

Bytes-level compatibility is not forgotten. `copyreg.dispatch_table[real_datetime] = pickle_fake_datetime` registers picklers before anything is frozen, so a `FakeDatetime` written to a queue or a cache still unpickles as a `FakeDatetime` on the other side.

Timezone handling sits in one helper rather than in the patching code. `convert_to_timezone_naive` strips any `tzinfo` after subtracting `utcoffset()`, so the frozen instant is always stored as naive UTC and every consumer re-applies an offset read from `tz_offsets[-1]`. That single decision is why `freeze_time("2020-01-01 03:00", tz_offset=-4)` can produce a `FakeDatetime.now()` that is offset-aware in the caller's eyes while the factory itself knows nothing about zones.

The last step is the one that costs the most and surprises the most: a full `sys.modules` scan. For every loaded module not ending in `.six.moves`, not on the ignore list, and not `datetime` or `time` itself, freezegun reads the cached attribute table and rebinds every attribute whose `id()` matches one of the captured real functions. `from time import time` bindings in third-party packages are repaired here. The cache key is a hash of the module's `dir()` plus its `id()`, so repeated freezes in a long test session do not re-walk the same modules. The nanosecond and `clock` variants are guarded by `hasattr` probes at import time, which means some of these code paths exist only on some interpreters, and which of them a suite actually reaches is a question for branch coverage rather than intuition — [coveragepy](/coveragepy/) answers it far more cheaply than reading the file and guessing.

## From Monkeypatching to a Class Hierarchy

The obvious way to fake `datetime` is to hand back a stub object. freezegun refuses, because `isinstance(value, datetime.datetime)` is everywhere in real code, including in libraries the test never intended to touch. `FakeDatetime` therefore inherits from `real_datetime` and from `FakeDate`, and `FakeDateMeta.__instancecheck__` answers `isinstance(obj, real_date)` for any `FakeDate`.

Inheritance alone would leak real types through arithmetic, so `__add__` and `__sub__` rewrap their results with `datetime_to_fakedatetime` and `date_to_fakedate`. `min` and `max` are re-assigned at import time so comparisons against `FakeDatetime.max` do not raise. `now()`, `utcnow()`, `today()`, `fromtimestamp()` and `timestamp()` are overridden; most other behaviour, including formatting and comparison, comes from CPython's C implementation.

Serialisation gets three separate bridges. Pickle goes through the `copyreg` hooks. sqlite3 gets `register_adapter` entries for both fake classes, so a frozen datetime stored in a `TIMESTAMP` column serialises as ISO text. pymysql, when importable, has its encoder and conversion dicts patched with the same idea.

Typing is not an afterthought either. `pyproject.toml` turns on `strict` for both `freezegun` and `tests`, ships a `py.typed` marker, and the source is dotted with `# type: ignore` exactly where CPython's C-level attributes cannot be described — the same trade-off we examined in the [mypy](/mypy/) source tour, where strictness is negotiated one pragma at a time. The fixed cases in `test_datetimes.py` cannot cover the space of offsets, microsecond boundaries and leap-ish edges; generated datetimes, the kind [hypothesis](/hypothesis/) produces, are the natural complement when you extend that suite.

## Three Clocks, One Interface

`freeze_time` is not a single behaviour. `FrozenDateTimeFactory` returns a constant. `TickingDateTimeFactory` returns the frozen instant plus the real elapsed time since it was anchored, which means it depends on `real_datetime.now()` being the genuine class — captured before any patch. `StepTickTimeFactory` returns the current value and immediately advances by its step width, which is how `auto_tick_seconds` implements a clock that never repeats.

All three expose `tick()` and `move_to()`. `move_to()` re-parses its argument through the same `_parse_time_to_freeze` path as the decorator, so `"2014-02-12"`, a `date`, a `datetime` and a `timedelta` all work. For the ticking factory, `move_to()` also resets the anchor to the real present, otherwise moving the frozen time would silently add the real drift to the new target.

There is one escape hatch that has nothing to do with wall clock semantics. With `real_asyncio=True`, `start()` creates an event loop, closes it, grabs its class, and rebinds that class's `time` method to return `real_monotonic()`. Because asyncio schedules `sleep()` off monotonic time, freezing monotonic without this step would make every `await asyncio.sleep(...)` inside the block hang forever. The loop is created and destroyed purely to discover a class that is not documented and can be swapped at runtime through a policy.

The decorator itself dispatches on shape: classes go to `decorate_class`, coroutine functions to `_async.wrap_coroutine`, generator functions to a `yield from` wrapper, everything else to `decorate_callable`. `decorate_class` is the messiest corner of the file. For `unittest.TestCase` subclasses it patches `setUpClass`, `tearDownClass`, `setUp` and `tearDown`, freezing from `setUp` to `tearDown` so that the timer pytest reads outside that window is not distorted. For ordinary classes it walks the MRO and wraps callables, with special handling for pytest fixtures under two different attribute names used by pytest 8.2 and 8.4.

## The Ignore Walk and the Config Singleton

Every fake function starts with the same question: should this call see real time? `_should_use_real_time` returns `True` when the stack is empty, which happens after `stop()`. Otherwise it takes the newest ignore tuple and walks up to `call_stack_inspection_limit` frames, five by default, comparing each frame's `__name__` against the tuple with `startswith`.

That single loop is what keeps `threading` and `queue` from freezing, and it is why exempting a package works even when the frame that calls `time.time()` is three levels below the module you named. The default tuple is twelve prefixes in `config.py`, including `nose.plugins`, `google.gax`, `selenium`, `gi` and the two `_pytest` entries. `configure()` can replace the list or extend it, and extension deduplicates through `dict.fromkeys` while preserving order, a detail `test_configure.py` asserts explicitly.

## Honest Limits

`tick=True` is refused with a `SystemError` on anything that is not CPython, because the drift maths reads real interpreter clock behaviour. `time.clock` only exists up to Python 3.7, so part of the file is dead code on modern interpreters. The `monotonic` family returns the frozen epoch in seconds, which keeps deltas sane but gives an absolute value with no relation to your machine's uptime — the README says so, and the tests only assert that values increase.

Module scanning is genuinely expensive on import-heavy test sessions; the attribute cache softens repeat costs but the first outer `start()` in a process still walks every module. Ignore matching is a plain prefix test, so a module whose name merely starts with `threading` is exempt too. Class decoration of ordinary classes is documented as "may not work in every case" because wrapping arbitrary callables cannot be done safely. And the `.six.moves` suffix checks at two points in `api.py` are unmistakably legacy: six is not imported anywhere in the package, but the strings remain to avoid breaking old dependency trees.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "How freezegun Freezes datetime.now() and time.time() in Python Tests",
  "description": "Read freezegun 1.5.5 line by line: the two datetime attributes it swaps, the five-frame ignore walk, and the four stacks behind nested freeze_time calls.",
  "datePublished": "2026-12-17",
  "dateModified": "2026-12-17",
  "author": {"@type": "Organization", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "mainEntityOfPage": "https://pyshine.com/freezegun/",
  "about": ["freezegun", "Python testing", "datetime", "monkeypatching"]
}
</script>
