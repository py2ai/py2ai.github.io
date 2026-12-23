---
layout: post
title: "setuptools-rust Internals: How setuptools Compiles Rust Extensions Without maturin"
description: "A source tour of setuptools-rust 1.14.0: the setup keyword, seven patched cmdclass hooks, the real cargo rustc argv, and the abi3 artifact rename."
date: 2026-12-23
header-img: "img/post-bg.jpg"
permalink: /setuptools-rust/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/setuptools-rust/pyo3-setuptools-rust-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Native Extensions]
keywords: setuptools-rust, PyO3, Rust extension module, build_ext, cargo rustc, abi3, wheel build backend, setuptools plugin
author: "PyShine"
---

Most Python packages that ship Rust code today point `pyproject.toml` at a compiled build backend and never look at it again. That option did not exist for the first wave of Rust extension crates. They had to bolt compilation onto setuptools, so the compiler call had to happen inside `build_ext`, at the moment setuptools expected a C compiler, writing to a destination setuptools had already computed. setuptools-rust is the plugin that made that arrangement work, and version 1.14.0 still sits behind a long list of published wheels.

The pain is concrete. setuptools decides the output filename before anything compiles, gluing the module name to `sysconfig`'s `EXT_SUFFIX`. Rust produces `libfoo.so` on Linux and `foo.dll` on Windows, from a crate whose package name may contain a dash. Cargo parks the result under `target/debug` or `target/release`, beside build scripts and dependency objects, and a workspace can hold several crates with similar target names. Someone must translate between the schemes, and the translation must survive `pip install .`, editable installs, `build_ext --inplace`, `sdist` and wheels on five platform families.

That translation is the job of the nine Python modules in `setuptools_rust/`. There is no compiler logic and no wheel assembly: it is an adapter that chooses the cargo invocation, then finds, renames, strips and installs what cargo emitted. This tour follows execution order, with line numbers checked against `main`.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/setuptools-rust/pyo3-setuptools-rust-overview-architecture.svg" alt="setuptools-rust overview: setup keyword hooks feeding the build_rust command, which parses cargo output and installs renamed artifacts" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The overview: one setup keyword fans out into a command layer, which borrows toolchain probing, cargo invocation and artifact install helpers.</em></p>

Reading the overview from left to right:

- [__init__, L1](https://github.com/PyO3/setuptools-rust/blob/main/setuptools_rust/__init__.py#L1) re-exports six public names only.
- [rust_extensions, L303](https://github.com/PyO3/setuptools-rust/blob/main/setuptools_rust/setuptools_ext.py#L303) is the setup keyword: it flips `has_ext_modules`, then installs the command patches.
- [pyprojecttoml_config, L317](https://github.com/PyO3/setuptools-rust/blob/main/setuptools_rust/setuptools_ext.py#L317) reaches the same hook from `[tool.setuptools-rust]` with dashed keys converted.
- [RustExtension, L67](https://github.com/PyO3/setuptools-rust/blob/main/setuptools_rust/extension.py#L67) is a configuration object with seventeen parameters and no behaviour beyond metadata caching.
- [Binding, L27](https://github.com/PyO3/setuptools-rust/blob/main/setuptools_rust/extension.py#L27) selects PyO3, RustCPython, NoBinding or Exec, which decides the cargo subcommand.
- [RustCommand, L13](https://github.com/PyO3/setuptools-rust/blob/main/setuptools_rust/command.py#L13) validates the extension list, probes rustc once and tolerates failures for optional extensions.
- [build_rust, L66](https://github.com/PyO3/setuptools-rust/blob/main/setuptools_rust/build.py#L66) splits into `build_extension` for compilation and `install_extension` for placement.
- [_find_cargo_artifacts, L873](https://github.com/PyO3/setuptools-rust/blob/main/setuptools_rust/build.py#L873) recovers compiled paths by decoding cargo's JSON, not by guessing a directory.
- [get_dylib_ext_path, L494](https://github.com/PyO3/setuptools-rust/blob/main/setuptools_rust/build.py#L494) produces the final filename, abi3 suffix and cross-compile tag included.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/setuptools-rust/pyo3-setuptools-rust-architecture.svg" alt="setuptools-rust detail: declarations, setuptools wiring, command layer, cargo invocation and artifact install with function names" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view: thirty-four nodes, from the hashable Env wrapper through the argument builders to the atomic copy that lands the shared object.</em></p>

## One setup keyword, seven patched commands

The build configuration in `pyproject.toml` is deliberately thin: `requires = ["setuptools>=83.0", "setuptools_scm"]` with `build-backend = "setuptools.build_meta"` (L50 to L52). Nothing here implements a PEP 517 hook. Three entry-point tables register instead: `distutils.commands` for `build_rust` and `clean_rust`, `distutils.setup_keywords` for `rust_extensions`, and `setuptools.finalize_distribution_options` for `pyprojecttoml_config` (L34 to L42).

`rust_extensions` (L303) keeps the original `has_ext_modules` method and swaps in a lambda returning that result or-ed with "the list is not empty" (L309 to L311). That flag stops setuptools from treating the project as pure Python, which makes `bdist_wheel` emit a platform tag. Then `add_rust_extension` (L41) subclasses whatever class was registered and overwrites seven `cmdclass` entries: `sdist` (L161), `build_ext` (L191), `clean` (L203), `install` (L220), `install_lib` (L244), `install_scripts` (L265) and `bdist_wheel` (L300).

Each patch does one thing. The sdist wrapper adds `--vendor-crates` / `--no-vendor-crates` and assembles `cargo vendor` with one `--sync` flag per extra manifest plus `--manifest-path` right before the destination, since clap would otherwise swallow the destination as another `--sync` value (L121 to L134); it then writes a nine-line config pointing at `.cargo/vendor` (L344 to L350). The `build_ext` wrapper gains a `target` option defaulting to `CARGO_BUILD_TARGET`, then copies inplace, target, verbose and plat_name into a finalized `build_rust` and runs it (L169 to L189). The `bdist_wheel` wrapper recomputes the macOS universal2 tag from `ARCHFLAGS` (L282 to L298), and the `install_lib` wrapper excludes each `RustBin` name from the data directory (L227 to L242).

## Declaring an extension: seventeen parameters, no surprises

`RustExtension.__init__` (L126 to L145) takes seventeen keyword parameters, from target and path through binding, strip and env to generated_files. Three behaviours matter. A dictionary target is flattened into a `key=value` display name and kept as a mapping from binary name to dotted module (L146 to L153), which is how `Binding.Exec` installs several executables from one crate. `path` goes through `os.path.relpath`, so the stored manifest is relative to the declaring directory (L154). And `generated_files` with more than one target raises immediately, because the copy step assumes a single `OUT_DIR` (L170 to L173).

Older knobs now only warn: `native` appends `-Ctarget-cpu=native` to the rustc flags and points at `RUSTFLAGS` (L175 to L182), and an explicit `py_limited_api` points at `bdist_wheel` configuration (L190 to L195). `RustBin` (L314) forces `binding=Binding.Exec`, sets `py_limited_api=False` and returns an empty entry-point list (L372 to L373).

The base class in `command.py` holds the diagnostics. `finalize_options` rejects any non-`RustExtension` item and names the index (L28 to L40). `run` takes the environment from the first non-optional extension, probes rustc once, and on failure raises a long `PlatformError` about prebuilt wheels and `pip install --upgrade pip` (L68 to L87). Per-extension requirements are `semantic_version` tests run before compilation (L95 to L101), and an `optional` extension that fails is printed and skipped (L104 to L110).

## From `rust_extensions=[...]` to a `cargo rustc --lib` command line

The build facts live in `build.py`. First the profile: `_is_debug_build` (L545) checks `--release`, then `--debug`, then the extension's `debug` field, then falls back to `bool(self.inplace)`. That last clause is why an editable install is a debug build and a wheel is not.

`_cargo_args` (L555) assembles the argv. `--release` is appended only when the build is a release build and no profile was already chosen (L562 to L565). `SETUPTOOLS_RUST_CARGO_PROFILE` outranks a per-extension `--profile`: when both exist, every `--profile` token and `--profile=value` token is deleted before the environment value is appended (L586 to L596). Quiet adds `-q`; verbose adds `-v` or `-vv` (L567 to L573). Features are the union of declared and binding features joined by spaces (L575 to L581), then raw `args` and `cargo_manifest_args` are appended verbatim.

Which cargo subcommand runs depends on the binding. For `Binding.Exec` it is `cargo build --manifest-path MANIFEST --message-format=json-render-diagnostics` (L174 to L181). For library bindings it is `cargo rustc --lib --message-format=json-render-diagnostics --manifest-path MANIFEST` (L199 to L207), with one version check in front: from rustc 1.64 on, `--crate-type cdylib` is passed to cargo rather than rustc, because cargo gained that option (L44 to L50, L185 to L197).

Target flags come from `_config_specific_rust_args` (L603), which asks rustc for its configuration instead of trusting the host. On Apple targets it appends `-Clink-arg=-undefined`, `-Clink-arg=dynamic_lookup` and an install name of `@rpath/` plus the module basename (L610 to L617). On musl it adds `-Ctarget-feature=-crt-static` to `RUSTFLAGS` rather than the argument list, since rustc refuses to build a cdylib otherwise (L633 to L638). For wasm32-emscripten it adds `-C link-args=-sSIDE_MODULE=2`, unless the toolchain already does that itself from 1.95 on (L53 to L60, L639 to L643).

The environment is rebuilt in `_prepare_build_environment` (L733). It prefers `sys._base_executable` when `SETUPTOOLS_RUST_PEP517_USE_BASE_PYTHON` is set, otherwise `sys.executable`, prepends that interpreter's directory to `PATH`, and defaults `PYTHON_SYS_EXECUTABLE` and `PYO3_PYTHON` to the same path, so an isolated build does not link another libpython. PyO3 builds also get `PYO3_BUILD_EXTENSION_MODULE=1` (L761 to L762). Custom flags are merged with the exported `RUSTFLAGS` and echoed on stderr (L209 to L218).

Platform selection is a correction layer: `_override_cargo_default_target` (L819) maps `win32` to `i686-pc-windows-gnu` or `-msvc` and `win-amd64` to the matching `x86_64` triple, so a 32-bit interpreter gets a 32-bit crate on a 64-bit host, and reads `ARCHFLAGS` on macOS to pick `x86_64-apple-darwin`, `aarch64-apple-darwin` or universal2. When the result equals the rustc host it collapses back to the default marker rather than passing `--target`, to avoid redundant target directories (L835 to L839). Universal2 compiles both triples and merges them with `lipo`, falling back to the `fat_macho` writer when `lipo` is missing (L674 to L695).

## Reading cargo's JSON instead of guessing target/debug

Nothing here builds a path like `target/release/libfoo.so`. Debug and release differ by one segment, cross builds add a triple, `CARGO_TARGET_DIR` can move the tree, and a workspace may emit several candidates. Rather than model that, `build_extension` captures the JSON stream from `--message-format=json-render-diagnostics` (L252 to L257) and hands it to `_find_cargo_artifacts` (L873), which keeps objects whose `reason` is `compiler-artifact` and whose `package_id` matches the manifest resolved through `cargo metadata`, then zips `target.kind` against `filenames` (L914 to L932). Two details are worth stealing: `filenames` can be empty for a binary, so it falls back to the `executable` field (L925 to L928); and the match count is asserted, raising `ExecError` for zero or two artifacts (L313 to L320).

The same stream carries build script output. `_find_cargo_out_dir` (L935) walks lines backwards for `build-script-executed` and returns its `out_dir`, which is what makes `generated_files` work. Under `cross`, paths point inside the container, so `_replace_cross_target_dir` (L949) resolves `target_directory` twice and rewrites the prefix.

## The rename, the strip, and the atomic copy

`get_dylib_ext_path` (L494) is where Rust naming meets Python naming. It asks `build_ext.get_ext_fullpath` for the destination setuptools would have used, then overrides the tail when the limited API is on: `get_abi3_suffix()` replaces the `EXT_SUFFIX` or `SETUPTOOLS_EXT_SUFFIX` ending, so an abi3 build becomes `module.abi3.so` (L500 to L507). Then comes a repair for cross builds: if the platform name starts with `linux` or `manylinux`, the tag is split on underscores, the linux token and version digits are dropped, and the remaining architecture is compared with the host's. When they differ the whole tag is removed and the file becomes plain `rust.so` (L512 to L534).

`install_extension` (L355) finishes. It copies to a sibling name with a `~` suffix then calls `os.replace`, because replacing in place would rewrite a file another process may have mapped, and because `os.replace` cannot cross filesystems (L416 to L433); a `PermissionError` on Windows gains a hint about a loaded DLL. Stripping runs only on non-Windows release builds: `Strip.All` maps to `strip -x`, `Strip.Debug` to `strip -S`, and a failing strip is swallowed (L435 to L448). Finally read bits are copied into execute bits, making the result usable as a shared object and, for `Binding.Exec`, as an executable (L452 to L454).

## Honest Limits

This is a setuptools plugin and inherits that model. There is no backend of its own: a `pyproject.toml` build works because setuptools is the backend. The patched classes layer onto whatever the distribution registered, so another plugin patching `build_ext` competes for the same hook.

It also skips packaging work newer backends treat as table stakes. No auditwheel or delocate pass runs, no manylinux policy is enforced, no container is provisioned for cross compilation; on a cross build the platform tag is dropped rather than corrected, leaving the wheel tag to `bdist_wheel`. Vendoring is blunt too: all extensions must share one environment mapping or it raises (L100 to L107).

Errors are clear but late. A missing rustc produces a long message about prebuilt wheels and PATH, and an artifact mismatch produces an `ExecError` listing what was found, but both happen after the metadata call. Release 1.14.0 needs Python 3.10 and setuptools 83 or newer, and assumes the modern `bdist_wheel` location before falling back to the wheel package. If you want a build stage chain with bundling and repair included, this is not it. If you want a setuptools build that behaves like a C extension build, down to `--inplace`, it is the smallest thing that works, and good reading for anyone wiring [Rust](/rust/) into an existing packaging flow, whether the driver is raw [cargo](/cargo/) or a newer backend such as [Hatch](/hatch/).

<script type="application/ld+json">
{"@context":"https://schema.org","@type":"TechArticle","headline":"setuptools-rust Internals: How setuptools Compiles Rust Extensions Without maturin","description":"A source tour of setuptools-rust 1.14.0: the setup keyword, seven patched cmdclass hooks, the real cargo rustc argv, and the abi3 artifact rename.","datePublished":"2026-12-23","dateModified":"2026-12-23","author":{"@type":"Person","name":"PyShine"},"publisher":{"@type":"Organization","name":"PyShine","logo":{"@type":"ImageObject","url":"https://pyshine.com/assets/img/diagrams/setuptools-rust/pyo3-setuptools-rust-overview-architecture.svg"}},"mainEntityOfPage":{"@type":"WebPage","@id":"https://pyshine.com/setuptools-rust/"}}
</script>
