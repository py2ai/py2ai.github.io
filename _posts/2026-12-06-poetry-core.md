---
layout: post
title: "poetry-core Source Tour: How Poetry's PEP 517 Backend Orders Versions and Writes Wheels"
description: "A source-level tour of poetry-core 2.5.0: PEP 440 parsing, constraint intersection, dist-info writing, and how Poetry builds itself without setuptools."
date: 2026-12-06
header-img: "img/post-bg.jpg"
permalink: /poetry-core/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/poetry-core/python-poetry-poetry-core-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Packaging]
keywords: poetry-core, pep 517, build backend, pep 440, version parsing, constraint solving, wheel, sdist, dist-info, python packaging
author: "PyShine"
---

Most Python developers install poetry-core without noticing. It arrives as a dependency of [Poetry](/poetry/), sits in `site-packages`, and only runs when something asks for a wheel or an sdist. That invisibility is the problem. When a build fails with "Poetry could not find a file to include", or a version range that looked fine in `pyproject.toml` is rejected during resolution, the code that made the decision lives here, not in the Poetry CLI.

The repository is also a good teaching artifact: a dependency-free PEP 517 backend — 616 tracked paths, `requires-python = ">=3.11"`, version `2.5.0` — that has to solve three hard problems alone: turn an arbitrary PEP 440 string into something orderable, decide whether two version constraints overlap, and write a [wheel](/wheel/) whose `dist-info` directory passes every installer's checks. Nothing is delegated to setuptools.

This tour is based on a depth-one clone of `python-poetry/poetry-core` on `main`. Three common assumptions are wrong and worth correcting up front. There is no `masons/` directory; the builders live in `masonry/builders/`. There is no `pyproject/factory.py`; `Factory` is `src/poetry/core/factory.py`. And the JSON schema is `src/poetry/core/json/schemas/poetry-schema.json`, not a top-level `poetry_schema.json`. The vendored third-party code sits in `src/poetry/core/_vendor/` and holds `packaging`, `lark` and `fastjsonschema`.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/poetry-core/python-poetry-poetry-core-overview-architecture.svg" alt="poetry-core architecture overview: PEP 517 hooks, builders and metadata, pyproject loading, package model, constraint algebra, PEP 440 parsing" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>Overview of poetry-core: the PEP 517 hooks load a project through Factory, the builders consume the package model, and every version comparison bottoms out in the PEP 440 segment classes.</em></p>

Reading the overview from left to right:

- [get_requires_for_build_wheel, L20](https://github.com/python-poetry/poetry-core/blob/main/src/poetry/core/masonry/api.py#L20) — the hook a frontend calls first; its body is a single `return []`.
- [Factory.create_poetry, L42](https://github.com/python-poetry/poetry-core/blob/main/src/poetry/core/factory.py#L42) — locates `pyproject.toml`, validates it, and assembles a `Poetry` object from the `[project]` and `[tool.poetry]` tables.
- [WheelBuilder, L55](https://github.com/python-poetry/poetry-core/blob/main/src/poetry/core/masonry/builders/wheel.py#L55) — the class that owns zip creation, `dist-info` assembly and RECORD.
- [Builder.find_files_to_add, L149](https://github.com/python-poetry/poetry-core/blob/main/src/poetry/core/masonry/builders/builder.py#L149) — expands package and include rules into the concrete file set both builders share.
- [parse_constraint, L38](https://github.com/python-poetry/poetry-core/blob/main/src/poetry/core/constraints/version/parser.py#L38) — converts `>=1.2,<2`, `^1.2` or `~1.2` into constraint objects.
- [PEP440Parser.parse, L67](https://github.com/python-poetry/poetry-core/blob/main/src/poetry/core/version/pep440/parser.py#L67) — the cached function that maps a string onto the parsed fields.
- [VersionRange.intersect, L212](https://github.com/python-poetry/poetry-core/blob/main/src/poetry/core/constraints/version/version_range.py#L212) — the algebra that decides whether two ranges can coexist.
- [Dependency.to_pep_508, L268](https://github.com/python-poetry/poetry-core/blob/main/src/poetry/core/packages/dependency.py#L268) — renders a dependency back into a PEP 508 string for metadata.

The detail diagram opens those boxes and shows the inheritance edges that let one object serve as version, range and union.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/poetry-core/python-poetry-poetry-core-architecture.svg" alt="poetry-core detail architecture: PEP 517 hooks, builder hierarchy, package model, constraint hierarchy and PEP 440 segments" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>
<p><em>Detail view: the same six areas, with the inheritance edges that let one object serve as version, range and union.</em></p>

## What the 616 paths actually contain

The layout is a plain `src` layout, and the parts that do real work are small. `version/pep440/` holds three files: `parser.py`, `segments.py` and `version.py`. `constraints/version/` holds the algebra: `version_range.py`, `version_union.py`, `version_constraint.py`, `version_range_constraint.py`, `empty_constraint.py` and `parser.py`. `packages/` holds the model, with `package.py`, `dependency.py`, `directory_dependency.py` and `project_package.py` as the load-bearing files. `masonry/` holds `builders/wheel.py`, `builders/sdist.py`, `builders/builder.py`, `metadata.py` and `utils/module.py`.

That list settles a design question. A version and a constraint are different concepts that must interoperate, and poetry-core resolves this with multiple inheritance. `Version` at line 23 of `constraints/version/version.py` subclasses both `PEP440Version` and `VersionRangeConstraint`, so a pin is also a legal constraint — which is why `VersionRange.intersect` accepts either at line 221.

Two smaller files matter. `src/poetry/core/__init__.py` inserts the vendored directory into `sys.path` at lines 12 to 15, and `pyproject/toml.py` reads TOML with the standard library `tomllib` imported at line 3, so no external parser is needed on Python 3.11 and newer.

## From a version string to a comparison key

Parsing starts with a borrowed regular expression. `PEP440Parser._regex` at line 24 of `version/pep440/parser.py` compiles `packaging`'s own `VERSION_PATTERN`, anchored with `^\s*` and `\s*$` and flagged `re.VERBOSE | re.IGNORECASE`. The named groups are `epoch`, `release`, `pre_*`, `post_*`, `dev_*` and `local`.

Each group is converted by a dedicated classmethod. `_get_release` at line 28 splits on dots and calls `Release.from_parts` at line 31, which at line 62 of `segments.py` returns `cls(major=parts[0], minor=parts[1] ...)` and stores anything beyond the third component in `extra` — that is how non-semver schemes such as `1.2.3.4` survive. `_get_prerelease` at line 34 builds a `ReleaseTag(phase, number)`, and `_get_local` at line 56 lowercases each part after splitting on `[._-]`. The whole `parse` classmethod is wrapped in `functools.cache` at line 66, so repeated parsing of the same string is free.

What makes the result orderable is a second, derived structure. `Release` is a frozen dataclass declared with `order=True` at line 31, yet every field is marked `compare=False`. Ordering is delegated to one `_compare_key` field at line 40, computed at line 42: `[major, minor or 0, patch or 0, *extra]`, with lines 57 to 59 deleting trailing zeros. That single trick is why `== 1.2` matches `1.2.0` without a special case anywhere else.

`PEP440Version._make_compare_key` at line 64 of `version/pep440/version.py` then assembles a six-part tuple and returns it at line 107: `(epoch, release key, pre, post, dev, local)`. Two sentinel tuples encode the unbounded cases — `_INF_TAG = ("z", float("inf"))` at line 31 and `_NEG_INF_TAG = ("", float("-inf"))` at line 33 — chosen as a phase name that sorts after, and before, every real phase. The dev-only special case at line 72 substitutes the negative sentinel into the `pre` slot, which is the mechanical reason `1.0.dev0` sorts before `1.0a0` while `1.0a0.dev0` does not. Local segments are converted at lines 103 to 106 into `(int(part), "")` when numeric and `(float("-inf"), part)` when alphabetic, reproducing PEP 440's "numeric segments sort after alphanumeric" rule with plain tuple comparison.

`ReleaseTag` at line 130 adds the last normalisation: `RELEASE_PHASE_SPELLINGS` at line 19 maps `c`, `pre` and `preview` onto `rc`, and `ReleaseTag.__post_init__` at line 134 rewrites the phase field, so `1.0pre1` and `1.0rc1` become the same object.

## From two constraints to their intersection

The parser is only half the story; the decision is whether two ranges overlap. `VersionRange.intersect` at line 212 opens with three fast exits: an empty operand returns `EmptyConstraint` at line 215, a union delegates to itself at line 218, and a bare `Version` returns itself if `allows` accepts it at line 223.

For two ranges, the algorithm is the textbook one. Lines 253 to 264 compare the lower bounds and keep whichever minimum is higher, using `allows_lower` and `is_strictly_lower`; lines 266 to 271 do the mirror operation on the upper bounds. If both resulting bounds are `None` the answer is an unbounded `VersionRange()` at line 274. If the bounds coincide, lines 277 to 283 assert both were inclusive and return the single version. Otherwise `_range_or_empty` at line 41 constructs the candidate and converts it to `EmptyConstraint` when `is_empty` agrees — which is why `is_empty` at line 87 is careful to distinguish `[V, V]` from `(V, V)` and from an inverted range with `min > max`.

The subtle rules live at the edges. `allows` at line 105 implements the PEP 440 note that an exclusive comparison must not admit a post-release of the bound unless the bound is itself a post-release, stripping it through `without_postrelease` at lines 111 to 120. `_is_wildcard_candidate` at line 72 of `version_constraint.py` decides when a two-element range may be printed back as `==1.2.*`: it rejects local versions, prereleases, mismatched post-release flags and most dev releases, then checks that the upper bound is exactly one step above the lower after trimming trailing zeros. Without that check, round-tripping a constraint through `str` would quietly change its meaning.

## From a Package object to a dist-info directory

`WheelBuilder.build` at line 104 is short. It calls `tempfile.mkstemp` at line 114, normalises permissions at line 118, and opens `zipfile.ZipFile` with `ZIP_DEFLATED` at lines 123 to 125. The branch at lines 127 to 135 decides the order: editable builds add a `.pth` file at line 129, and projects that still generate a `setup.py` copy modules before building, since the build script may create files that must then be collected.

`prepare_metadata` at line 313 is where the `dist-info` directory is assembled. It creates the directory at line 315, writes `entry_points.txt` only when the package declares entry points at line 318, then writes `WHEEL` at line 323 and `METADATA` at line 326, both with an explicit `newline="\n"` so the output is identical across operating systems. Legal files are copied into a `licenses/` subdirectory at line 334. The `dist-info` name itself comes from `dist_info_name` at line 390: the normalised distribution name, a hyphen, the version, and the suffix `.dist-info`.

`RECORD` is written last, by `_write_record` at line 340. It streams every accumulated `(path, hash, size)` triple into a CSV at lines 351 to 352, prefixing the digest with `sha256=`, and then appends one final row for `RECORD` itself with empty hash and size fields at line 355 — exactly the exception the wheel specification allows. The triples are appended by `_add_file` at line 451, which reads the source in 8192-byte chunks at line 472, feeds a `hashlib.sha256` at line 469, and encodes the digest with `urlsafe_b64encode(...).rstrip("=")` at line 481. The same method sets `external_attr` at line 464 from a normalised mode, which is why archived files come out as 755 or 644 instead of whatever the developer's disk happened to contain.

The wheel tag is equally deliberate. `tag` at line 437 returns `py2.py3`/`py3`, `none` and `any` at lines 447 to 448 when no build script exists, and otherwise asks the interpreter through a subprocess at line 399.

## Why Poetry can build itself without setuptools

This is the payoff of the entire design, and it is visible in one block. `pyproject.toml` ends with `[build-system]` where `requires = []` at line 163, `build-backend = "poetry.core.masonry.api"` at line 164 and `backend-path = ["src"]` at line 165. An empty `requires` list means the frontend creates an isolated environment containing no build dependencies at all — no [setuptools](/setuptools/), no wheel — and `backend-path` tells it to import the backend from the source tree it is about to build.

For that to work, three conditions must hold. First, the hooks must not need anything. `get_requires_for_build_wheel` at line 20 of `masonry/api.py` returns `[]` at line 32, and `get_requires_for_build_sdist` is aliased to it at line 36. Second, importing `poetry.core` must not require an installed distribution, because none exists yet. That is why `src/poetry/core/__init__.py` hard-codes `__version__ = "2.5.0"` at line 10, with a comment at lines 8 and 9 explaining that `importlib.metadata.version` cannot be used when building itself. Third, every third-party import must resolve to the vendored copy, which the `sys.path` insertion at lines 12 to 15 guarantees — `packaging.version` for the regex and tags, `lark` for the marker and PEP 508 grammars, `fastjsonschema` for `validate` at line 714 of `factory.py`.

`backend-path` also explains the `with_groups=False` argument on every `Factory().create_poetry` call in `api.py`, at lines 42, 55, 70 and 84. A backend must never fail because a dependency group in the target project is unresolvable; only the dependency information needed for metadata is read.

## Honest Limits

The code is careful, but the trade-offs are real. Vendoring `packaging`, `lark` and `fastjsonschema` makes self-hosting possible at the cost of a `_vendor` tree refreshed by hand through the `vendoring` tool configured at line 145 of `pyproject.toml`. The comparison key borrows `float("inf")` sentinels, coupling correctness to tuple semantics rather than an explicit comparator. The constraint algebra is large because PEP 440 is ambiguous about post-releases and local versions; a comment in `version_range.py` at lines 91 to 92 still reads "Previously this unconditionally returned False". poetry-core is a build backend, not an installer: it produces artifacts and metadata and leaves index resolution to Poetry and its frontend. Read `masonry/api.py` first, then `wheel.py`, then `version_range.py`; the rest of the tree exists to feed those three.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "poetry-core Source Tour: How Poetry's PEP 517 Backend Orders Versions and Writes Wheels",
  "description": "A source-level tour of poetry-core 2.5.0: PEP 440 parsing, constraint intersection, dist-info writing, and how Poetry builds itself without setuptools.",
  "datePublished": "2026-12-06",
  "dateModified": "2026-12-06",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "image": "https://pyshine.com/assets/img/diagrams/poetry-core/python-poetry-poetry-core-overview-architecture.svg",
  "url": "https://pyshine.com/poetry-core/"
}
</script>
