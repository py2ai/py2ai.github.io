---
layout: post
title: "pytest-mock Internals: How the mocker Fixture Undoes Every Patch"
description: "A source tour of pytest-mock: how the mocker fixture, MockCache bookkeeping, spy and stub helpers, and assertion wrappers undo every patch after each test."
date: 2026-12-19
header-img: "img/post-bg.jpg"
permalink: /pytest-mock/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/pytest-mock/pytest-dev-pytest-mock-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Testing]
keywords: pytest-mock, mocker fixture, unittest.mock, spy, stub, MockCache, pytest plugin, monkeypatch, assertion introspection, Python testing
author: "PyShine"
---

Every Python team has a test module where `@mock.patch` decorators stack three deep, the mock arguments appear in the signature in reverse order, and a forgotten `stop()` leaks a patched `requests.get` into a later test. The failure is rarely loud. It surfaces as a green suite that passes alone and fails in a full run, or a test that "works" because a previous test left a fake in place. Mocking is essential, but the standard library hands you a sharp tool with no cleanup crew.

pytest-mock exists to remove that edge. Its pitch is small: a `mocker` fixture offering the same interface as `unittest.mock` and guaranteeing that every patch is undone when the test ends, even when the test fails. You call `mocker.patch("os.remove")` and keep the returned mock; pytest-mock remembers the patcher and stops it at teardown. No decorator stacking, no argument ordering, no manual cleanup.

This tiny package does more than wrap a context manager. It keeps an identity-based cache of mocks and patchers, reimplements `spy` on top of `patch.object`, and at startup monkeypatches the assertion methods of `unittest.mock` itself so failures show pytest-style argument diffs. This tour reads the real source at the pinned commit and explains how those pieces cooperate.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pytest-mock/pytest-dev-pytest-mock-overview-architecture.svg" alt="pytest-mock overview: pytest hooks feed the mocker fixture, which owns a MockCache and a patcher facade, while spy, stub and assertion wrappers hang off the same core" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>The whole plugin: two pytest hooks, one fixture factory, one cache of patchers, and wrappers bolted onto unittest.mock.</em></p>

Reading the overview from left to right:

- [pytest_addoption, L762](https://github.com/pytest-dev/pytest-mock/blob/main/src/pytest_mock/plugin.py#L762) registers two ini options, `mock_traceback_monkeypatch` and `mock_use_standalone_module`, instead of command-line flags.
- [pytest_configure, L777](https://github.com/pytest-dev/pytest-mock/blob/main/src/pytest_mock/plugin.py#L777) inspects `--tb` and decides whether the assertion wrappers are installed for this session.
- [MockerFixture, L110](https://github.com/pytest-dev/pytest-mock/blob/main/src/pytest_mock/plugin.py#L110) is the object a test receives; it holds the cache, a patcher facade, and aliases such as `Mock`, `MagicMock`, `AsyncMock` and `sentinel`.
- [_mocker, L515](https://github.com/pytest-dev/pytest-mock/blob/main/src/pytest_mock/plugin.py#L515) is the generator fixture body: construct, yield, then call `stopall()` on the way out.
- [mocker, L525](https://github.com/pytest-dev/pytest-mock/blob/main/src/pytest_mock/plugin.py#L525) pins the default function scope, while the class, module, package and session variants are separate declarations.
- [MockCache, L65](https://github.com/pytest-dev/pytest-mock/blob/main/src/pytest_mock/plugin.py#L65) is the undo log: a plain list of records with add, find, remove and clear operations.
- [MockCacheItem, L52](https://github.com/pytest-dev/pytest-mock/blob/main/src/pytest_mock/plugin.py#L52) pairs each mock with its patcher and carries the extra flags that spies and `patch.multiple` need.
- [_start_patch, L301](https://github.com/pytest-dev/pytest-mock/blob/main/src/pytest_mock/plugin.py#L301) is the single funnel every patch call goes through before it is registered.
- [spy, L199](https://github.com/pytest-dev/pytest-mock/blob/main/src/pytest_mock/plugin.py#L199) builds a wrapper that calls the real method and records what it returned.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pytest-mock/pytest-dev-pytest-mock-architecture.svg" alt="pytest-mock detail: MockerFixture init wires MockCache and _Patcher, the five fixture scopes share one generator, spy uses patch.object, and wrap_assert_methods installs fourteen assertion wrappers with cleanup" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>Detail view: one cache, one patcher facade, and a startup rewrite of fourteen assertion methods on unittest.mock.</em></p>

## Why a fixture beats a stack of patch decorators

The decorator form of `unittest.mock` is order-sensitive. Each `@patch` injects an argument, and the decorators apply bottom-up, so the argument order is the reverse of the visual order. When a test needs four patches, the signature becomes a puzzle. The `mocker` fixture is a normal [pytest fixture](/pytest/), but it replaces the decorator form with ordinary statements: call `mocker.patch` where you need it, keep the return value, assert on it. Cleanup is not part of the test's contract anymore, which is exactly the point.

The cleanup lives in `_mocker` at L515. It creates one `MockerFixture`, yields it, then calls `stopall()` in the teardown half at L522. Because pytest fixtures yield inside a `try` controlled by the framework, the teardown runs after a failing assertion too. That single design choice eliminates the most common leak in mock-based suites: a test that dies before reaching its own `stop()` call.

Scoping is handled by redeclaring the same generator with different fixture scopes. `mocker` is function-scoped at L525, `class_mocker` at L526, `module_mocker` at L527, `package_mocker` at L528 and `session_mocker` at L529. The code is identical; only the lifetime of the cache changes. A `session_mocker.patch` therefore stays active across every test in the session, useful occasionally and risky often.

## One cache to undo everything

`MockCache` at L65 is deliberately boring: a dataclass with `cache: list[MockCacheItem]`. `add` appends and returns the record, so callers can mutate it. `find` uses `_find_index` at L72, which scans the list backwards and compares with `is`, not `==`. Identity matters here. A mock's `__eq__` is itself mocked and can return anything, including an object that raises when converted to a boolean. Reverse scanning also means the most recent registration wins when the same mock object is patched twice.

`remove` at L85 looks up the record, calls `patch.stop()` if a patcher is attached, then deletes the list entry. `clear` at L92 walks `reversed(self.cache)` and stops every patcher. Unwinding in reverse creation order mirrors nested `with` blocks: the last patch applied is removed first, so overlapping patches restore the correct previous value. No stack object, no recursion, just a list walked backwards.

The record type at L52 is annotated `@dataclass(eq=False)`, and the comment above it explains why: a generated `__eq__` would compare mocks, whose equality is arbitrary. Three fields go beyond the basic `mock` and `patch` pair. `is_spy` marks records created by `mocker.spy`; `spy_side_effect` stores the wrapper that calls the real method; `reset_mocks` overrides which objects `resetall` should reset, because `patch.multiple` returns a dict of mocks rather than a single one.

`stopall` at L185 is a thin call to `clear`, and its docstring notes it is safe to call repeatedly. `stop` at L192 takes one mock and removes exactly that record. `resetall` at L145 is the more delicate operation: it walks the cache, resets either the single mock or the `reset_mocks` tuple, resets spy bookkeeping, and, when `side_effect=True` was requested, restores a spy's original wrapper so the spy resumes calling the real code.

## How spy keeps the real method in the loop

`spy` at L199 is the best illustration of how much behavior fits in a small amount of code. It grabs the attribute with `getattr`, then defines two closures. `wrapper` is synchronous: it clears the previous call's recorded state, calls the method inside a `try`, stores any `BaseException` in `spy_exception` and re-raises it, then hands the result to `record_return`. `async_wrapper` does the same with `await`. Choosing between them is a single `inspect.iscoroutinefunction` check, and `functools.update_wrapper` copies the original name and docstring onto whichever wrapper is selected.

`record_return` at L216 does two jobs. It appends every return value to `spy_return_list`, so a test can inspect the whole history, and it stores the latest one in `spy_return`. When `duplicate_iterators` is enabled and the result is an iterator, it calls `itertools.tee(r, 2)`, keeps one branch for the test and returns the other to the caller. Without it, consuming the iterator in the test would also consume it for the code under test.

The spy is installed through `self.patch.object(obj, name, side_effect=wrapped, autospec=autospec)` at L251, where `autospec` is true only for functions and bound methods. The returned object is a mock, not the original, but its `side_effect` calls the original. Afterwards the code finds the cache record at L253, marks it as a spy, stores the wrapper for later restoration, and calls `_reset_spy` at L256 to initialize `spy_return`, `spy_return_iter`, `spy_return_list` and `spy_exception`.

The `stub` helpers take the opposite approach. `stub` at L259 returns a `MagicMock` whose `spec` is a permissive `lambda *args, **kwargs: None`, so callback registration accepts any signature without inventing attributes. `async_stub` at L272 does the same with `AsyncMock`, which tracks calls and awaits separately. Neither is registered in the cache, because neither patches anything.

## From patch calls to readable failures

The patcher facade at L289 exists only to preserve `mock.patch`'s call shapes. `_Patcher.object` at L325, `context_manager` at L354, `multiple` at L384, `dict` at L417 and `__call__` at L487 all convert their arguments and delegate to `_start_patch` at L301. That helper builds the patcher by calling the underlying mock function, calls `start()`, and registers both objects in the cache at L310. If the result looks like a mock and has an `__enter__`, it also replaces `__enter__.side_effect` with a `PytestMockWarning` that tells the user the fixture already handles teardown.

`patch.multiple` is the one case that needs repair work. Its return value only contains mocks for values that defaulted, so the explicit replacements are collected from `mock_item.patch.additional_patchers` and merged into `reset_mocks` at L411. Without that, `resetall` would silently skip the values the test passed in.

The startup rewrite is the second half of the design. `wrap_assert_methods` at L702 patches seven synchronous assertion methods on `NonCallableMock` and seven asynchronous ones on `AsyncMock`, storing the originals in `_mock_module_originals` and the patchers in `_mock_module_patches`. `assert_wrapper` at L562 sets `__tracebackhide__`, runs the original assertion, and on failure builds a message that includes pytest's own `Args` and `Kwargs` diff. The comparison goes through `_bind_to_spec` at L539, which binds both call tuples to the mock's `_spec_signature`, so `f(1, b=2)` and `f(1, 2)` are not reported as different. The final error is raised `from None`, and a `_mock_introspection_applied` flag prevents double processing when wrappers nest.

The scale is small: `plugin.py` is 783 lines, `_util.py` is 34, and the single test module is 1,954 lines containing 78 test functions, tracked with [coverage](/coveragepy/). The package requires Python 3.10 or newer and pytest 6.2.5 or newer, and registers itself through the `pytest11` entry point `pytest_mock = "pytest_mock"`.

## What the hooks change before any test runs

`pytest_addoption` at L762 only declares ini settings. The module choice is resolved lazily by `get_mock_module` in `_util.py` at L4: if `mock_use_standalone_module` is true it imports the PyPI `mock` package, otherwise `unittest.mock`, and caches the decision in a module global. `parse_ini_boolean` at L27 accepts real booleans plus the strings `true` and `false`, and raises `ValueError` for anything else rather than guessing.

`pytest_configure` at L777 reads `--tb` with a default of `auto`. If the tracing mode is `native`, the assertion rewrite is skipped, because pytest's native traceback would hide the added introspection anyway. `wrap_assert_methods` guards itself with an `if _mock_module_originals: return`, so repeated configuration cannot stack wrappers, and `config.add_cleanup(unwrap_assert_methods)` at L752 restores the originals at the end of the session.

One subtlety is that the rewrite is global to the process. Every mock created anywhere, including mocks from other plugins, gets the wrapped assertion methods, so importing pytest-mock visibly changes `unittest.mock` for the whole process.

## Honest Limits

The fixture cannot make `unittest.mock` simpler than it is. Assertions still compare `call` objects with the library's semantics, and the introspection only improves the failure text. Autospec still has to be requested explicitly. For generated edge cases, pair the fixture with [Hypothesis](/hypothesis/) rather than writing every input by hand.

Spying remains attribute-level. `mocker.spy` patches the named attribute on the object you pass, so spying on a bare function reference or a C-level callable can behave differently from spying on a Python method. The `duplicate_iterators` option helps only with iterators, not with generators that are consumed twice in other ways.

Cache lookup is identity-based, which is correct for mocks but means `stop` must receive the exact object that was returned. Two separately created mocks are never interchangeable. Session-scoped fixtures deliberately keep patches alive far longer than a single test, so the convenience of `session_mocker` comes with a real risk of cross-test coupling.

Finally, the package is a compatibility layer, not a mock implementation. Its behavior is tied to the `unittest.mock` API of the running interpreter, and the assertion wrappers depend on private attributes such as `_spec_signature` and `call_args`. Those are stable in practice, but they are still private contracts that can shift between Python releases.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "pytest-mock Internals: How the mocker Fixture Undoes Every Patch",
  "description": "A source tour of pytest-mock: how the mocker fixture, MockCache bookkeeping, spy and stub helpers, and assertion wrappers undo every patch after each test.",
  "datePublished": "2026-12-19",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "url": "https://pyshine.com"},
  "mainEntityOfPage": "https://pyshine.com/pytest-mock/"
}
</script>
