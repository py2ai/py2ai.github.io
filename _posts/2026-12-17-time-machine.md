---
layout: post
title: "time-machine: How It Mocks datetime.now() and time.time() at the C Level"
description: "Read time-machine 3.6.0 line by line: the ten ml_meth pointers it swaps, the traveller stack behind nested travel, and per-interpreter C state."
date: 2026-12-17
header-img: "img/post-bg.jpg"
permalink: /time-machine/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/time-machine/adamchainz-time-machine-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Date and Time]
keywords: time-machine, time_machine travel, datetime.now mock, python freeze time, freezegun alternative, pytest time fixture, CPython C API, ml_meth, monkeypatch time
author: "PyShine"
---

A test that asserts on a timestamp is a test with a hidden dependency. The clock is not a parameter, it is not injected, and it is read wherever `datetime.datetime.now()` happens to be called — in your service, in the ORM's default value, in the retry library three imports down.

time-machine was written to make that search unnecessary. The published version is 3.6.0, declared in `pyproject.toml`, and it supports Python 3.11 and later. The implementation is three source files: `src/time_machine/__init__.py` at 580 lines, `src/_time_machine.c` at 1309 lines, and `src/time_machine/cli.py` at 1682 lines, which is a migration tool rather than runtime code. The suite beside it is `tests/test_time_machine.py` at 2270 lines, `tests/test_cli.py` at 4540 lines, `tests/test_fuzz.py` at 762, and a 497-line fuzzer for the CLI rewriter.

This tour reads the code in the order CPython runs it, and every path, symbol and line number was checked against the `main` branch. The interesting part is the mechanism underneath the API: ten function pointers in the standard library's method tables, and a Python-level stack that those pointers consult on every read.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/time-machine/adamchainz-time-machine-overview-architecture.svg" alt="time-machine overview: travel parses a destination, pushes a Traveller onto traveller_stack, and the C module patch function swaps datetime.now, date.today, time.time and seven more builtins" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The public surface is one class. Everything below it is state that the patched C functions read on every call.</em></p>

Reading the overview from left to right:

- [travel, L289](https://github.com/adamchainz/time-machine/blob/main/src/time_machine/__init__.py#L289) is a class rather than a function, because the same object has to behave as a decorator, a synchronous `with`, and an `async with`.
- [extract_timestamp_tzname, L117](https://github.com/adamchainz/time-machine/blob/main/src/time_machine/__init__.py#L117) folds nine accepted destination types — int, float, datetime, date, timedelta, string, callable, generator, `None` — into one nanosecond integer and an optional timezone name.
- [Traveller, L204](https://github.com/adamchainz/time-machine/blob/main/src/time_machine/__init__.py#L204) is one trip: the destination instant, the timezone name, and the `tick` flag that decides whether reads advance.
- [traveller_stack, L284](https://github.com/adamchainz/time-machine/blob/main/src/time_machine/__init__.py#L284) is a plain module-level list, and the only thing the C layer needs to find: it reads the last element.
- [_time_machine_patch, L798](https://github.com/adamchainz/time-machine/blob/main/src/_time_machine.c#L798) is where the interpreter changes, rewriting `ml_meth` on ten `PyMethodDef` structures in place.
- [_time_machine_current_traveller, L127](https://github.com/adamchainz/time-machine/blob/main/src/_time_machine.c#L127) is the lookup every replacement function starts with, and it returns NULL quietly when the calling interpreter is not travelling.
- [_time_machine_now, L260](https://github.com/adamchainz/time-machine/blob/main/src/_time_machine.c#L260) stands in for `datetime.datetime.now()`, validates the `tz` argument itself, and builds the result from the traveller's clock.
- [_time_machine_traveller_datetime, L215](https://github.com/adamchainz/time-machine/blob/main/src/_time_machine.c#L215) turns nanoseconds into seconds plus microseconds without ever passing a float to the constructor.
- [time_machine_fixture, L494](https://github.com/adamchainz/time-machine/blob/main/src/time_machine/__init__.py#L494) is the pytest fixture, seeded from the marker and stopped in its teardown.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/time-machine/adamchainz-time-machine-architecture.svg" alt="time-machine detail: destination parsing and NaiveMode, the Traveller object and uuid cache reset, C module state, patch and unpatch dispatch, six replacement functions, the pytest fixture and the migration CLI" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view adds the C module state, the mutex around patching, and the token rewriter in the CLI.</em></p>

## Ten Pointers, Not Three Hundred Modules

`datetime.datetime.now` is not a Python function. It is a `PyCFunctionObject` whose `m_ml` points at a `PyMethodDef` containing a C function pointer, and swapping that pointer changes the behaviour of every caller, because every caller reaches the same struct. That is the whole idea, and it takes ten assignments in `_time_machine_patch`.

The patched set is `date.today`, `datetime.now`, `datetime.utcnow`, `time.clock_gettime`, `time.clock_gettime_ns`, `time.gmtime`, `time.localtime`, `time.strftime`, `time.time` and `time.time_ns`. Two of them are conditional — the `clock_gettime` pair only exist on Unix, so the state struct stores `NULL` there and `patch` skips them.

Capturing the originals is subtle. They are written into process-wide `static` variables rather than into the per-module state, and the comment at line 43 explains why: those pointers come from static C functions shared by every interpreter's copy of the `datetime` module, so unlike Python objects they carry no interpreter identity. Before overwriting, `patch` compares the existing pointer against its own wrapper and only captures when they differ. That makes the operation idempotent, so a second interpreter entering `patch()` cannot record a patched function as an original. `unpatch` writes the statics back and clears the flag.

Because nothing is rebound in Python space, the cost does not scale with the number of loaded modules. freezegun's documented weakness is the opposite: its mocking work is proportional to the size of `sys.modules`, which the project's own comparison page calls an impractical overhead for a single test. time-machine pays ten pointer writes and is done.

## From Attribute Rebinding to ml_meth Swapping

The comparison page in `docs/comparison.rst` positions this as the middle path between freezegun and libfaketime. Rebinding a module attribute reaches only code that looked the attribute up through that module. Swapping `ml_meth` reaches the method def itself, so a `from time import time` binding captured years ago in a third-party package still resolves to the replacement, because it holds a reference to the same function object.

The trade-off is visible in the documentation. Any C code that reads the operating system clock without calling into the standard library is untouched: NumPy's `datetime64("now")`, SQLite's `CURRENT_TIMESTAMP` and DuckDB's `now()` are listed as known gaps, because those values never pass through `time.time()`. The same boundary is what makes freezegun miss compiled callers — a topic we walked through in the [Cython](/cython/) source tour, where the generated C calls the CPython API directly and never touches a rebound module attribute.

`_time_machine_now` handles its own arguments: at most one positional and one keyword, with a `TypeError` naming any unknown keyword.

`_time_machine_today` handles a corner the API conceals. `datetime.datetime` does not define its own `today()`; it inherits from `date`. So one wrapper serves both, branching on `PyType_IsSubtype` against the cached `datetime` class: a datetime subclass gets a full datetime from the traveller clock, a plain date subclass gets whole seconds passed to `fromtimestamp`.

`_time_machine_utcnow` exists only for compatibility. On Python 3.12 and later it reproduces CPython's `DeprecationWarning` with the original stack level, builds an aware datetime in UTC and then drops the `tzinfo` to return what the real, deprecated method returned.

## A Trip Is a Nanosecond Integer

Every destination becomes an `int` of nanoseconds before anything is mocked. `extract_timestamp_tzname` normalises, then `_datetime_to_ns` and `_timedelta_to_ns` do integer arithmetic only, with a comment explaining that whole-second datetimes convert through `timestamp()` as exact integers because UTC offsets are whole seconds.

One module-level value is stranger than the rest: `SYSTEM_EPOCH_TIMESTAMP_NS`, computed at import from `time.gmtime(0)`. On Windows the system epoch is 1601 rather than 1970, so the ticking clock adds this offset before asking the real clock and subtracts it again.

`Traveller.time_ns` is where `tick` lives. With `tick=False` it returns the stored destination forever. With the default `tick=True` it computes `base + (now_ns - anchor)`, where the anchor is captured on the first read from `_time_machine.original_time_ns()`. The first call returns `base` exactly, which is why travelling to `0.0` yields the epoch and not the epoch plus however long the test took to set up.

`move_to` stops the timezone mock, re-parses the destination, and restarts; on any exception it restarts the previous destination rather than leaving the timezone unmocked. `shift` accepts a `timedelta` or a number of seconds and does one extra thing when the delta is negative: it clears the uuid timestamp caches. `uuid1`, and on 3.14 `uuid6` and `uuid7`, cache the last generated timestamp in module globals and never go backwards, so a trip into the past would otherwise keep producing identifiers stamped later than the mocked present.

Timezone mocking is not in the C layer at all. `_start` and `_stop` set and restore `TZ` in `os.environ` and call `time.tzset()`, guarded by a `HAVE_TZSET` flag that is false on Windows. That single choice explains a documented limitation: only `time.localtime` and the constants derived from it move, not a framework's idea of the current zone.

## Per-Interpreter State and the Mutex

The C module keeps its state through `PyModule_GetState` rather than in C globals, which matters because the same extension can be imported into several interpreters. `_time_machine_exec` resolves the ten function objects and interns the attribute names it will need — `traveller_stack`, `time_ns`, `replace`, `fromtimestamp` — and stores them in `_time_machine_state`.

The lookup function then has to find the right copy without being passed a module. It calls `PyImport_GetModule("time_machine")`, which searches `sys.modules` without triggering an import, takes the `_time_machine` attribute off it, and reads the module state. If the interpreter never imported time-machine, the function returns NULL with no exception set and the caller falls back to the original function.

Patching is serialised by a mutex that is an `SRWLOCK` on Windows and a `pthread_mutex_t` elsewhere — chosen because `PyMutex` only exists from 3.13, and the critical sections only read and write pointers, so holding the GIL while waiting cannot deadlock. The module also declares `Py_mod_multiple_interpreters` with per-interpreter GIL support on 3.12 and later, and `Py_mod_gil` with `Py_MOD_GIL_NOT_USED` when built free-threaded.

"Per-interpreter" is not "per-thread", and the documentation is blunt about it: time is global state, so every thread and every task in that interpreter sees the same mocked clock. Greenlet-based concurrency is no different — code that switches stacks in-process shares the same `traveller_stack`, so a cooperative scheduler such as the one in [greenlet](/greenlet/) offers no isolation here.

## The Fixture and the Migration Command

The pytest integration is small. A hook inserts the `time_machine` fixture into any test carrying the `time_machine(...)` marker, another registers the marker, and the fixture itself wraps `TimeMachineFixture`, which lazily creates the first trip on the first `move_to` and reuses the running `Traveller` for every later one. Async tests need no special path, because `travel` implements `__aenter__` and `__aexit__` alongside the synchronous pair.

The CLI is the largest Python file in the repository. `time-machine migrate` parses a file with `ast`, collects a callback per source offset, and applies the callbacks to a `tokenize-rt` token list in reverse order so that earlier offsets stay valid. It rewrites the callee to `time_machine.travel`, makes `time_to_freeze` positional or renames it to `destination`, inserts a `None` destination when there is none, and adds `tick=False` where freezegun's default of no ticking was implicit.

Three freezegun keywords are dropped rather than translated, because they are no-ops here: a zero `tz_offset`, `real_asyncio` (monotonic time is never mocked, so event loops always see real time), and `ignore`. Calls to `.tick()` become `.shift()` with an explicit `1`, since freezegun's default step is one second and `shift` does not exist on the same literals.

If you mock a clock in tests that also drive a real network client — an integration test whose [websockets](/websockets/) connection waits on its own timeout, for example — remember the timeout machinery in the event loop reads monotonic time, which time-machine leaves alone, while any timestamp your code writes comes from the mocked clock.

## Honest Limits

Only CPython is supported: the mechanism depends on the layout of `PyCFunctionObject` and `PyMethodDef`, which PyPy does not share.

Third-party C code that reads the clock itself is not mocked. The documentation keeps a running list — NumPy's `now`, SQLite's `CURRENT_TIMESTAMP`, DuckDB's `current_date` — and the workaround is always to construct the value from a standard library call instead.

`time.monotonic` and `time.perf_counter` are deliberately absent from the patched set. That keeps sleep loops and timeout budgets honest, and it also means you cannot use this library to fast-forward an `asyncio.sleep`. The escape hatch exists for the opposite need — reaching real time while travelling — and its `original_*` functions raise `ValueError` whenever nothing is patched.

Version guards for 3.13's `METH_O` clock functions and for the 3.14 uuid caches already sit in the source — a fair measure of how much of this design is tied to details CPython does not promise to keep.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "time-machine: How It Mocks datetime.now() and time.time() at the C Level",
  "description": "Read time-machine 3.6.0 line by line: the ten ml_meth pointers it swaps, the traveller stack behind nested travel, and per-interpreter C state.",
  "datePublished": "2026-12-17",
  "dateModified": "2026-12-17",
  "author": {"@type": "Organization", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "mainEntityOfPage": "https://pyshine.com/time-machine/",
  "about": ["time-machine", "Python testing", "CPython C API", "datetime", "time mocking"]
}
</script>
