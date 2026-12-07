---
layout: post
title: "cibuildwheel Internals: How One Command Builds Wheels for Every Python and Platform"
description: "A source-level tour of cibuildwheel: how its identifier table, glob selectors, OCI containers and repair commands turn a source tree into portable wheels."
date: 2026-12-06
header-img: "img/post-bg.jpg"
permalink: /cibuildwheel/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/cibuildwheel/pypa-cibuildwheel-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Packaging]
keywords: cibuildwheel, python wheels, manylinux, auditwheel, delocate, delvewheel, cross-platform builds, python packaging, build identifiers
author: "PyShine"
---

A pure-Python library can ship one sdist and be done. The moment a project contains a C extension, "publish a release" becomes a multiplication problem: every supported interpreter, every ABI, every operating system, every CPU architecture, and two libc families on Linux. CPython 3.9 through 3.15, the free-threaded variants, PyPy, GraalPy, glibc and musl, x86_64 through s390x, plus Android, iOS and Pyodide. Nobody hand-writes that matrix in a YAML file and keeps it correct for years.

cibuildwheel is the tool the packaging ecosystem settled on instead. You install it, point it at a package directory, and it walks a table of build identifiers, starts the right environment for each one, runs the build backend, repairs the resulting wheel against the target platform's ABI rules, and optionally installs and tests it. One command, one output folder, a directory of wheels named for the platforms you asked for.

The reason it is worth reading the source is that the tool is small and unusually honest about its own mechanics. Version 4.3.5 of the package declares `requires-python = ">=3.11"` and exactly nine runtime dependencies: `bashlex`, `bracex`, `build`, `certifi`, `dependency-groups`, `filelock`, `humanize`, `packaging` and `platformdirs`. There is no plugin system and no daemon. Everything is a table lookup, a glob match, a subprocess, or a container call, and each of those pieces lives in a file you can read in one sitting.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/cibuildwheel/pypa-cibuildwheel-overview-architecture.svg" alt="cibuildwheel overview: CLI entry, configuration, build selection, platform drivers, OCI container runtime and wheel repair" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The overview: one CLI entry point fans out through a selector and an identifier table into per-platform drivers, with a container runtime underneath Linux and an audit step after repair.</em></p>

Reading the overview from left to right:

- [`main`, L75](https://github.com/pypa/cibuildwheel/blob/main/cibuildwheel/__main__.py#L75) is the exception funnel: it builds `GlobalOptions`, calls `main_inner`, and converts `FatalError` into an exit code.
- [`build_in_directory`, L344](https://github.com/pypa/cibuildwheel/blob/main/cibuildwheel/__main__.py#L344) is the real conductor. It resolves options, checks that the package root contains `setup.py`, `setup.cfg` or `pyproject.toml`, then expands identifiers and calls the platform module.
- [`BuildSelector.__call__`, L83](https://github.com/pypa/cibuildwheel/blob/main/cibuildwheel/selector.py#L83) decides inclusion: `requires-python` filtering first, then the enable-group gates, then `build` minus `skip`.
- [`Architecture`, L60](https://github.com/pypa/cibuildwheel/blob/main/cibuildwheel/architecture.py#L60) is a `StrEnum` of canonical names such as `x86_64`, `aarch64`, `universal2`, `AMD64` and `wasm32`, with a synonym table above it.
- [`get_python_configurations`, L87](https://github.com/pypa/cibuildwheel/blob/main/cibuildwheel/platforms/linux.py#L87) narrows the static table to the requested architectures and the selector's verdict.
- [`OCIContainer`, L198](https://github.com/pypa/cibuildwheel/blob/main/cibuildwheel/oci_container.py#L198) is the docker/podman wrapper: create, start, copy in, exec, copy out, remove.
- [`build_in_container`, L192](https://github.com/pypa/cibuildwheel/blob/main/cibuildwheel/platforms/linux.py#L192) is the per-image loop that copies the project to `/project`, builds each wheel and repairs it.
- [`run_audit`, L30](https://github.com/pypa/cibuildwheel/blob/main/cibuildwheel/audit.py#L30) runs a separate audit virtualenv against the repaired artifact, defaulting to `abi3audit`.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/cibuildwheel/pypa-cibuildwheel-architecture.svg" alt="cibuildwheel detail graph: CLI parsing, options cascade, selectors, six platform drivers, container runtime, build frontend, repair and shared runtime" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: the same flow with the configuration cascade, the six platform drivers and the shared logging and command helpers exposed.</em></p>

## The identifier table is the entire build matrix in one file

The most surprising design decision is that the build matrix is not computed. It is written down. `cibuildwheel/resources/build-platforms.toml` is 255 lines and contains 232 identifier rows across six sections: `[linux]` at L1, `[macos]` at L147, `[windows]` at L189, `[pyodide]` at L226, `[android]` at L234 and `[ios]` at L244.

Each row is a small record: an identifier, a Python version, and the thing needed to obtain that interpreter. On Linux it is a container path such as `cp312-manylinux_x86_64` with `/opt/python/cp312-cp312` at L6. On macOS it is a python.org installer URL plus a SHA-256, for example `cp312-macosx_arm64` at L159. On Windows it is just the version string, as in `cp312-win_amd64` at L198.

This is why the free-threaded builds appear as their own rows (`cp314t-manylinux_x86_64` at L9) and why GraalPy rows carry build numbers inside the name (`gp312_250-manylinux_x86_64` at L25). A new Python release is a pull request that edits this file, not a code path that guesses. The enumeration of architectures lives next door in `architecture.py`: `ARCH_SYNONYMS` at L31 maps the same silicon across platforms, so `x86_64` on Linux becomes `AMD64` on Windows, and `aarch64` on Linux becomes `arm64` on macOS. `all_archs` at L201 is the per-platform allow-list that `allowed_architectures_check` uses to reject nonsense like `--archs ppc64le` on Windows.

Two small details explain a lot of user-visible behaviour. First, `BuildSelector.__call__` short-circuits on `requires-python` by slicing the identifier itself: it splits at the first dash, strips a trailing `t`, then reads the major and minor digits (L86 to L91). Second, the glob matcher is not `fnmatch` alone. `selector_matches` at L20 splits the pattern string on whitespace, expands each pattern with `bracex.expand`, and then tests with `fnmatch`. That is why `CIBW_BUILD="cp{39,310}-*"` works, and why a bare space in the environment variable means "or".

## From CIBW_BUILD to a repaired cp312-manylinux_x86_64 wheel

Pick one identifier and follow it. The path is short enough to trace line by line.

1. Selection. `Options` reads `CIBW_BUILD` and `CIBW_SKIP` into a `BuildSelector`, whose `__call__` at `selector.py` L83 applies the `requires-python` check, then the group gates, then `should_build and not should_skip` at L108 to L111. The default pattern is `"*"` (`defaults.toml` L5), so with no configuration everything in the table is eligible.
2. Narrowing. `get_python_configurations` at `platforms/linux.py` L87 keeps rows where `c.identifier.endswith(arch.value)` (L98) and the selector returns true. Note the deliberate subtlety: the suffix test is on the architecture token only, so `manylinux_x86_64` and `musllinux_x86_64` both match `x86_64`.
3. Grouping. `get_build_steps` at L123 buckets configurations by the tuple `(platform_tag, container_image, before_all, container_engine)` at L141. Every CPython 3.9 through 3.15 manylinux x86_64 build therefore shares one container, which is why the log says a single container "will host the build for" a list of identifiers.
4. Image choice. `container_image_for_python_configuration` at L103 splits the identifier twice, once on `-` and once on `_` (L110 to L111), then indexes either `manylinux_images` or `musllinux_images` by the bare architecture. The image tags themselves come from `resources/pinned_docker_images.cfg`, where each entry is a `quay.io/pypa/...` reference pinned by `@sha256:` digest.
5. Container start. `build` at L520 constructs `OCIContainer` at L561 with `oci_platform=ARCHITECTURE_OCI_PLATFORM_MAP[architecture]`. Inside `__enter__` at `oci_container.py` L286 the container is named `cibuildwheel-<uuid4>` (L288), created with `docker create` (L337) passing `--env=CIBUILDWHEEL`, `--env=SOURCE_DATE_EPOCH`, `--volume=/:/host`, the `--platform=` argument and `/bin/bash` as the entry, then started with `start --attach --interactive` (L356 to L366). Commands are written to bash's stdin for the rest of the run.
6. Project mount. There is no bind mount for the source. `build_in_container` calls `container.copy_into(Path.cwd(), "/project")` at L206, and `copy_into` at L445 streams a tar archive through `docker exec` with `tar --no-same-owner -xC` (L449). The package directory is recomputed as a container path relative to `/project`.
7. Wheel build. After `before_build`, the frontend switch at L331 runs one of three commands. For the default backend it is `python -m build <package> --wheel --outdir=/tmp/cibuildwheel/built_wheel` at L349 to L360; for `pip` it is `python -m pip wheel ... --no-deps`; for `uv` it is `uv build`. Extras such as `-C key=value` and verbosity flags come from `get_build_frontend_extra_flags` in `frontend.py` L111.
8. Repair. If the artifact ends in `none-any.whl` the run aborts at L389, because a pure-Python wheel does not belong in a platform matrix. Otherwise `CIBW_REPAIR_WHEEL_COMMAND` is interpolated by `prepare_command` and executed inside the container at L392 to L401. The Linux default is `auditwheel repair -w {dest_dir} {wheel}` (`defaults.toml` L67); macOS defaults to `delocate-wheel` (L70) and Windows to `delvewheel` (L73).
9. Audit and export. `needs_audit` at L418 decides whether the repaired wheel gets an `abi3audit` pass in a host virtualenv, whose default command is `abi3audit --strict --report {abi3_wheel}` (`defaults.toml` L12). Finally `copy_out` at L516 and `oci_container.py` L484 move the wheelhouse back to your disk.

## Where the platform drivers diverge

All six drivers implement the same three-method protocol declared in `platforms/__init__.py`: `all_python_configurations`, `get_python_configurations` and `build`. The registry at L35 maps the platform name to the module, and `get_build_identifiers` at L61 simply asks the module for configurations and reads `.identifier` off each one. That is the whole abstraction. Everything platform-specific is behind it.

Linux is the only driver that never creates a virtualenv for the build itself; it relies on the interpreter baked into the manylinux image, and `check_all_python_exist` at L156 first tries `manylinux-interpreters ensure` before falling back to a `test -x` on the interpreter path. macOS at L295 creates a virtualenv around a python.org framework installation, and for `universal2` configurations it sets `_PYTHON_HOST_PLATFORM` to `macosx-10.9-universal2` (L375). Windows at L341 uses `where python` and a bitness check (`struct.calcsize('P') * 8`) to confirm the interpreter it found is the one the identifier promised.

Repair is similarly plural. `audit.py` is not the repair engine; it is the post-repair auditor, and its `needs_audit` at L126 rejects audit templates that contain neither `{wheel}` nor `{abi3_wheel}`. The actual repair is a command template, which is why the tool can support three different tools without three code paths.

## Configuration is a cascade, not a config dictionary

`options.py` is the largest file in the package at 1305 lines, and most of it is precedence logic. `CommandLineArguments` at L99 is a flat dataclass mirroring the argparse result; `BuildOptions` at L154 is the fully resolved per-identifier view containing `environment`, `repair_command`, `build_frontend`, `dependency_constraints` and `container_engine`. Between the two sits `OptionsReader`, which merges defaults from `resources/defaults.toml`, the project's `pyproject.toml` table, `CIBW_*` environment variables and per-identifier overrides, honouring `inherit.append` and `inherit.prepend` rules.

Environment variables get their own grammar. `EnvironmentFormat` at L371 serialises a table of variables back into `KEY="value"` pairs, and `parse_environment` in `environment.py` L146 splits an assignment string with `bashlex` (L23) so quoting survives, then wraps each item in `EnvironmentAssignmentBash`, whose value is evaluated lazily by `bashlex_eval` against the container's current environment and through an executor callback. That is how `CIBW_ENVIRONMENT='PATH="$PATH:/opt/tools"'` can reference the target's `PATH` instead of the host's.

The frontend is configuration too. `BuildFrontendName` at `frontend.py` L19 admits exactly five values: `pip`, [build](/build/), `build[uv]`, [uv](/uv/) and `pyodide-build`. Picking one changes the command line and, in the `pip` case, the wheel output directory flag, but it does not change the surrounding selection, copy, repair or audit logic. That is the trade the project made: fewer moving parts, more tables.

## Honest Limits

cibuildwheel does not remove the hard parts of binary distribution; it centralises them. You still need Docker or Podman for Linux, and the container needs network access the first time an interpreter is fetched. macOS and Windows cannot be cross-built from Linux, so a real matrix still requires three kinds of runners. Emulated 32-bit builds rely on `linux32` and on `binfmt_misc` being configured, and the code has an explicit `simulate_32_bit` probe at `oci_container.py` L302 because that assumption fails often enough to be checked at runtime.

The static table is a strength and a liability. When CPython ships a new minor version, nothing works until a maintainer adds rows, and the free-threaded variants (`cp314t`, `cp315t`) are separate rows that must be maintained separately. Repair is delegated to external tools, so a [wheel](/wheel/) can be tagged correctly and still fail at import time on an older glibc; `abi3audit` checks the abi3 claim, not runtime behaviour. Finally, tested wheels are only as good as the test command you provide: if `CIBW_TEST_COMMAND` is empty, the driver skips the install-and-test step entirely and ships whatever the backend produced.

None of this makes the tool weak. It makes it legible. A build system that fits in a table, a glob matcher, a container wrapper and three repair templates is a build system you can debug at 2 a.m. when one platform's wheel is the only one failing.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "cibuildwheel Internals: How One Command Builds Wheels for Every Python and Platform",
  "description": "A source-level tour of cibuildwheel: how its identifier table, glob selectors, OCI containers and repair commands turn a source tree into portable wheels.",
  "datePublished": "2026-12-06",
  "dateModified": "2026-12-06",
  "author": {
    "@type": "Organization",
    "name": "PyShine"
  },
  "publisher": {
    "@type": "Organization",
    "name": "PyShine",
    "logo": {
      "@type": "ImageObject",
      "url": "https://pyshine.com/assets/img/logo.png"
    }
  },
  "mainEntityOfPage": "https://pyshine.com/cibuildwheel/",
  "image": "https://pyshine.com/assets/img/diagrams/cibuildwheel/pypa-cibuildwheel-overview-architecture.svg"
}
</script>
