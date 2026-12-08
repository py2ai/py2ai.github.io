---
layout: post
title: "python-json-logger Source Tour: How One File Turns a LogRecord Into a JSON Line"
description: "Inside python-json-logger 2.0.7: RESERVED_ATTRS filtering, merge_record_extra, format(), add_fields, renames and JsonEncoder, verified line by line."
date: 2026-12-09
header-img: "img/post-bg.jpg"
permalink: /python-json-logger/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/python-json-logger/madzak-python-json-logger-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Observability]
keywords: python json logger, pythonjsonlogger, JsonFormatter, structured logging, logging extra fields, RESERVED_ATTRS, merge_record_extra, python observability
author: "PyShine"
---

You wire a JSON formatter into Python's logging module, ship it, and within a day the log store is full of keys nobody asked for: `pathname`, `msecs`, `relativeCreated`, `thread`. The message itself is fine, but every line drags twenty internal `LogRecord` attributes along, and the one field your incident tooling needs is buried somewhere in the middle. Structured logging in Python starts as a filtering problem, not a formatting problem.

`python-json-logger` is the small package most teams reach for at that point. It is also a reminder that "small" and "simple" are different things: the whole 2.0.7 release lives in one 285-line module, and every behavior you care about — which fields are dropped, how `extra` is merged, what happens when a datetime appears — is decided in a few methods you can read in an afternoon. There is no registry, no plugin system and no background thread.

This tour follows the retired `madzak/python-json-logger` repository at `master` (commit `be42d82`, version 2.0.7 declared in `setup.py`). The README opens with a retirement notice that recommends `nhairs/python-json-logger` for new work, but 2.x is still what a large amount of production software depends on, and it is the version a lockfile written before 2023 installs. Paths below are relative to the repository root, and every line number was checked in the clone.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/python-json-logger/madzak-python-json-logger-overview-architecture.svg" alt="python-json-logger overview: RESERVED_ATTRS deny list, merge_record_extra, JsonFormatter construction, parse, add_fields, JsonEncoder and format" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The single-module design: a reserved-name table feeds an extras merger, the formatter parses its format string into required fields, assembles a dictionary and serializes it with a custom encoder.</em></p>

Reading the overview from left to right: `RESERVED_ATTRS` defines the default deny list, `merge_record_extra` applies it to every key in `record.__dict__`, `JsonFormatter.__init__` converts the tuple into a lookup dictionary, `parse` decides which fields the format string actually requests, `add_fields` assembles the output record and `format` hands it to the encoder.

* [RESERVED_ATTRS, L19](https://github.com/madzak/python-json-logger/blob/master/src/pythonjsonlogger/jsonlogger.py#L19) — 22 standard `LogRecord` names, typed `Tuple[str, ...]`, skipped unless the format string asks for them.
* [merge_record_extra, L47](https://github.com/madzak/python-json-logger/blob/master/src/pythonjsonlogger/jsonlogger.py#L47) — copies non-reserved record attributes into the target dictionary, allowing numeric keys and applying optional renames.
* [JsonFormatter, L102](https://github.com/madzak/python-json-logger/blob/master/src/pythonjsonlogger/jsonlogger.py#L102) — the `logging.Formatter` subclass whose `format()` returns JSON instead of a formatted line.
* [JsonFormatter.__init__, L109](https://github.com/madzak/python-json-logger/blob/master/src/pythonjsonlogger/jsonlogger.py#L109) — twelve keyword options, dotted-string resolution and the default-encoder decision.
* [JsonFormatter.parse, L180](https://github.com/madzak/python-json-logger/blob/master/src/pythonjsonlogger/jsonlogger.py#L180) — regex parsing for percent, brace and dollar format styles.
* [JsonFormatter.add_fields, L203](https://github.com/madzak/python-json-logger/blob/master/src/pythonjsonlogger/jsonlogger.py#L203) — merges required fields, static values, message dictionaries and extras, then adds a timestamp.
* [_perform_rename_log_fields, L230](https://github.com/madzak/python-json-logger/blob/master/src/pythonjsonlogger/jsonlogger.py#L230) — moves renamed keys in place and deletes the originals.
* [JsonEncoder, L73](https://github.com/madzak/python-json-logger/blob/master/src/pythonjsonlogger/jsonlogger.py#L73) — datetime, traceback and exception handling with a string fallback.
* [JsonFormatter.format, L256](https://github.com/madzak/python-json-logger/blob/master/src/pythonjsonlogger/jsonlogger.py#L256) — the override that normalizes the record and drives the whole sequence.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/python-json-logger/madzak-python-json-logger-architecture.svg" alt="Detailed python-json-logger architecture: reserved attributes, extras guard, formatter construction, parse, add_fields, rename and timestamp branches, JsonEncoder, tests and packaging" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Detail view: the attribute deny list, formatter construction, field assembly branches for dict messages and exceptions, encoder behavior, test coverage and package metadata.</em></p>

## What a LogRecord Really Carries

Every call to `logger.info(...)` constructs a `logging.LogRecord`, and its `__dict__` holds far more than the message. The module lists the standard set explicitly: `args`, `asctime`, `created`, `exc_info`, `exc_text`, `filename`, `funcName`, `levelname`, `levelno`, `lineno`, `module`, `msecs`, `message`, `msg`, `name`, `pathname`, `process`, `processName`, `relativeCreated`, `stack_info`, `thread` and `threadName` — 22 names in `RESERVED_ATTRS` at `src/pythonjsonlogger/jsonlogger.py#L19`. Two of them, `asctime` and `message`, are not even present on a raw record; they appear only after a formatter runs. Including them is harmless because a missing key is simply skipped.

`merge_record_extra` is the filter. Its loop at `#L64` walks `record.__dict__.items()` and writes `target[rename_fields.get(key, key)] = value` for anything that is not reserved (`#L66`). The condition has two halves: membership in the reserved mapping, and a defensive `hasattr(key, "startswith") and key.startswith("_")` check (`#L67`) that keeps private attributes out even when a caller passes numeric keys. That `hasattr` guard exists because dictionary keys are not guaranteed to be strings. The function also defaults `rename_fields` to an empty dict when omitted (`#L62`), a change recorded as 2.0.6 in `CHANGELOG.md#L13`.

Because the filter only reads, extras are copied rather than moved: the original `LogRecord` keeps its attributes, which matters for handlers that run after the JSON formatter. The unit test at `tests/test_jsonlogger.py#L301` calls the function directly with `reserved=[]` and asserts that both the pre-existing `foo` key and the record's own `msg` survive. That is the cleanest demonstration of the contract: a reserved list of zero means nothing is filtered.

## From a Format String to a Field List

The constructor at `#L109` accepts ten keyword arguments: `json_default`, `json_encoder`, `json_serialiser`, `json_indent`, `json_ensure_ascii`, `prefix`, `rename_fields`, `static_fields`, `reserved_attrs` and `timestamp`, on top of whatever the base formatter takes. Three of them go through `_str_to_fn` at `#L165`, which uses `rpartition(".")` and `importlib.import_module` so a configuration file can name a callable as `package.module.function` instead of importing it first.

The reserved tuple becomes a dictionary at `#L153` (`dict(zip(reserved_attrs, reserved_attrs))`), which makes membership checks O(1) instead of a linear scan. Then `self._required_fields = self.parse()` at `#L161` produces the fields the format string asks for, and `_skip_fields` at `#L162` unions those names with the reserved mapping. The union is the subtle part: a field that the format string requests is explicitly removed from the skip list, so `%(levelname)s` still emits `levelname` even though the name is reserved by default.

`parse` picks a regex by inspecting `self._style`. `StringTemplateStyle` uses `\$\{(.+?)\}` (`#L188`), `StrFormatStyle` uses `\{(.+?)\}` (`#L190`), and `PercentStyle` uses `%\((.+?)\)` (`#L194`). The comment at `#L191` explains why percent is checked last: it is the parent class of the other two, so ordering matters. With no format string the method returns an empty list (`#L200`), and with the logging default of `%(message)s` the result is exactly one field. `tests/test_jsonlogger.py#L41` exercises the percent branch with a padded specifier and mixed fields, then asserts the output contains exactly five keys at `#L53`.

## From Dict and Extras to One Ordered Record

`format` at `#L256` is where the pieces meet. A dict passed as the message becomes `message_dict` and `record.message` is set to the empty string (`#L261` through `#L263`); otherwise `record.getMessage()` fills the message (`#L265`). `asctime` is computed only when the format string asked for it (`#L267`), which keeps `formatTime` out of the hot path for the common case. Exception text is added to `message_dict["exc_info"]` unless the caller's dict already supplies one (`#L272`), and `record.exc_text` serves as a fallback (`#L274`). Stack information follows the same rule (`#L278`).

`add_fields` at `#L203` is the assembly line. It copies each required field from `record.__dict__` (`#L212`), then applies `static_fields` (`#L215`) and `message_dict` (`#L216`). Order matters: a key present in the message dictionary overwrites a static field of the same name, which is why the README warns that dictionary contents may override basic fields. Extras come next through `merge_record_extra` (`#L217`), followed by the timestamp branch at `#L224`, which writes `datetime.fromtimestamp(record.created, tz=timezone.utc)` under `"timestamp"` or under a caller-chosen string. The rename pass at `#L228` runs last.

That pass, `_perform_rename_log_fields` at `#L230`, loops over `rename_fields.items()`, assigns `log_record[new_field_name] = log_record[old_field_name]` and then deletes the old key (`#L231`). It is unconditional, so renaming a field that never made it into the record raises `KeyError`; the test at `tests/test_jsonlogger.py#L65` asserts exactly that message appears on stderr. The dict itself is an `OrderedDict` created at `#L281`, so output order follows insertion order rather than hash order, and the hook `process_log_record` at `#L235` lets a subclass mutate that ordered record before serialization.

## From json.dumps to a Custom Encoder

Serialization is two calls deep. `jsonify_log_record` at `#L242` invokes `self.json_serializer(log_record, default=self.json_default, cls=self.json_encoder, indent=self.json_indent, ensure_ascii=self.json_ensure_ascii)`, and `serialize_log_record` at `#L252` prefixes the resulting text with `self.prefix`. In the constructor, `self.json_serializer` is `_str_to_fn(json_serialiser)`, which defaults to `json.dumps`; when neither an encoder nor a default function is supplied, `JsonEncoder` becomes the default class (`#L158`).

`JsonEncoder` at `#L73` covers the three cases that break plain `json.dumps`. Dates, datetimes and times go through `format_datetime_obj`, which is a one-line `obj.isoformat()` (`#L98`). Tracebacks are detected with `inspect.istraceback` and joined from `traceback.format_tb`, stripped (`#L82`). Exceptions and classes are stringified (`#L85`). Anything else is handed to the parent encoder, and if that raises `TypeError` the code tries `str(obj)` and finally returns `None` (`#L88` through `#L96`). That last fallback never raises, which is convenient and also the reason a broken object can disappear into a log line as `"None"` with no warning.

The `json_serialiser` parameter is the seam for a faster backend. Because `jsonify_log_record` always passes `cls`, `indent` and `ensure_ascii`, a replacement must accept those keywords; `orjson` and `msgpack` have different signatures, so they need a small adapter rather than a direct assignment. The test at `#L259` shows the supported extension route instead: a `json_default` function converts `complex(3, 8)` into a list, and the assertion at `#L277` checks the exact serialized string.

## From One Module to a Retired Package

The numbers are modest and easy to verify. `src/pythonjsonlogger/jsonlogger.py` is 285 lines, holds 22 reserved attribute names, 10 constructor keywords and eight methods on `JsonFormatter` (`_str_to_fn`, `parse`, `add_fields`, `_perform_rename_log_fields`, `process_log_record`, `jsonify_log_record`, `serialize_log_record`, `format`). `setup.py#L11` declares `version="2.0.7"`, `#L20` sets `package_dir={'': 'src'}`, and `#L21` ships `py.typed`, so type checkers see the annotations. There is no runtime dependency beyond the standard library.

`src/pythonjsonlogger/__init__.py` is empty, which is why the import in every tutorial is `from pythonjsonlogger import jsonlogger` rather than the shorter `from pythonjsonlogger import JsonFormatter` used by later releases. The test suite in `tests/test_jsonlogger.py` contains 20 methods covering format styles, renames, static fields, dict messages, extras, timestamps, ASCII handling, exception text and the direct merger call. `tox.ini#L3` fans the same suite across ten environments: lint, type, two PyPy builds and Python 3.6 through 3.11. `CHANGELOG.md#L7` pins the last release to 2023-02-21, and the README retirement notice at `#L1` marks the end of the line for this repository.

One detail worth internalizing: dictionary keys are always strings in JSON. The test at `tests/test_jsonlogger.py#L133` logs an int key `5` and asserts the parsed output contains the string key `"5"` (`#L144`), while a plain message is forced to the empty string (`#L146`). The same behavior applies to extras at `#L148`. If downstream queries assume numeric keys, they will not find them.

## Honest Limits

The rename path is the sharp edge. `_perform_rename_log_fields` deletes the old key unconditionally, so a rename map that does not match the emitted fields raises `KeyError` from inside `logging`'s error handling, which prints a traceback to stderr and drops that log line (`tests/test_jsonlogger.py#L65`). Renaming a reserved attribute also requires removing it from `reserved_attrs` first, or the field will only exist when the format string requests it (`#L279`). The safe pattern is to test every rename against the actual field set.

The encoder is forgiving to a fault. Unknown objects become `str(obj)`, and objects that fail even that become `None` (`src/pythonjsonlogger/jsonlogger.py#L91`). Nothing is logged about the substitution, so a schema change can silently flatten a nested payload. If strictness matters, pass a `json_default` that raises instead of returning `None`.

Serialization performance is whatever `json.dumps` gives you. Swapping in [orjson](/orjson/) or [msgpack](/msgpack/) requires a wrapper that accepts `cls`, `indent` and `ensure_ascii`, and the binary format from `msgpack` is not text, so it needs a handler that writes bytes. The formatter itself does no batching, no rotation and no asynchronous handoff; those belong to the handler, and this module will not help with them.

Finally, the repository is retired. The 3.x line splits the code into `core`, `json`, `orjson`, `msgpack` and `exception` modules under `nhairs/python-json-logger`, and fixes stop at 2.0.7 here. Teams pinned to the old package are not broken, but they are frozen. The tests are plain `unittest`, so running them through [pytest](/pytest/) works without changes and is the quickest way to confirm behavior on a new interpreter before upgrading.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "python-json-logger Source Tour: How One File Turns a LogRecord Into a JSON Line",
  "description": "A source-level tour of python-json-logger 2.0.7: RESERVED_ATTRS filtering, merge_record_extra, format(), add_fields, rename handling and the JsonEncoder.",
  "datePublished": "2026-12-09",
  "dateModified": "2026-12-09",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "logo": {"@type": "ImageObject", "url": "https://pyshine.com/assets/img/logo.png"}},
  "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/python-json-logger/"},
  "image": "https://pyshine.com/assets/img/diagrams/python-json-logger/madzak-python-json-logger-overview-architecture.svg"
}
</script>
