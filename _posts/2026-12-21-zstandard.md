---
layout: post
title: "python-zstandard Internals: How the zstd Python Bindings Actually Work"
description: "Inside python-zstandard 0.26: the C extension, the PyO3 Rust backend and the CFFI fallback, plus verified structs, worker threads, dictionaries and zstd 1.6.0."
date: 2026-12-21
header-img: "img/post-bg.jpg"
permalink: /zstandard/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/zstandard/indygreg-zstandard-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Compression]
keywords: python-zstandard internals, zstandard Python bindings, ZstdCompressor, ZstdCompressionDict, zstd 1.6.0, PyO3 Rust extension, CFFI backend, compression parameters
author: "PyShine"
---

Every Python service eventually ships a cache file, a tarball or a log archive, and someone reaches for `zstandard`. The install is one line, the API is four functions, and it works — until it does not. A wheel refuses to build without a C toolchain. A `threads=` keyword seems to change nothing. A `max_window_size` guard trips on a frame produced by another tool. Or `import zstandard` fails with "zstd C API versions mismatch", which reads like a linker problem rather than a design decision.

python-zstandard answers those questions in three languages at once. Version 0.26.0 ships three interchangeable backends: a hand-written CPython C extension under `c-ext/`, a PyO3 crate under `rust-ext/`, and a CFFI module generated from the same C headers into `zstandard/backend_cffi.py` — a 152,630-byte Python file that keeps PyPy and toolchain-less interpreters working. The compression library is vendored: zstd 1.6.0 lives in the tree as `zstd/zstd.c`, a single 2,310,747-byte amalgamation. All three backends have to agree on one API surface, and the source enforces it.

We cloned `main`, read the extension modules end to end, and mapped how a `compress()` call becomes bytes. Both diagrams below were generated from the real repository tree, and every line number here was grep-verified against that checkout.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/zstandard/indygreg-zstandard-overview-architecture.svg" alt="python-zstandard overview: Python package import policy, C extension core types, C stream layer, PyO3 Rust backend and the bundled zstd 1.6.0 amalgamation" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>python-zstandard overview: the package selects a backend, the C extension registers every type from one translation unit, and both the C and CFFI paths compile the vendored zstd.</em></p>

Reading the overview from left to right:

- [_module_policy, L40](https://github.com/indygreg/python-zstandard/blob/main/zstandard/__init__.py#L40) reads `PYTHON_ZSTANDARD_IMPORT_POLICY` and picks one of the three backends before anything else runs.
- [zstd_module_init, L136](https://github.com/indygreg/python-zstandard/blob/main/c-ext/backend_c.c#L136) is the real entry point: it registers sixteen type objects and aborts on a libzstd older than the bindings expect.
- [ZstdCompressor, L95](https://github.com/indygreg/python-zstandard/blob/main/c-ext/python-zstandard.h#L95) is a four-field struct — thread count, optional dictionary, `ZSTD_CCtx`, `ZSTD_CCtx_params` — behind every compression call.
- [ZSTD_c_nbWorkers, L230](https://github.com/indygreg/python-zstandard/blob/main/c-ext/compressor.c#L230) is where `threads=` lands: a context parameter that turns the CCtx into a multi-threaded encoder.
- [CompressionParameters_from_level, L234](https://github.com/indygreg/python-zstandard/blob/main/c-ext/compressionparams.c#L234) turns one integer level into a full parameter struct by asking zstd itself, so Python defaults cannot drift from C.
- [ZstdCompressionDict, L71](https://github.com/indygreg/python-zstandard/blob/main/c-ext/python-zstandard.h#L71) keeps raw dictionary bytes, the cover `k`/`d` values, and cached `ZSTD_CDict`/`ZSTD_DDict` handles so a dictionary is digested once.
- [ZstdCompressionWriter_flush, L131](https://github.com/indygreg/python-zstandard/blob/main/c-ext/compressionwriter.c#L131) maps the `flush_mode` constants onto zstd's own `ZSTD_e_flush` and `ZSTD_e_end` directives.
- [backend_rust, L37](https://github.com/indygreg/python-zstandard/blob/main/rust-ext/src/lib.rs#L37) is the same extension in Rust, declared as a module that does not need the GIL.

The detail view expands that map into individual modules: the C core types, the stream layer, the segmented buffer protocol, and the Rust crate with its owned zstd wrappers.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/zstandard/indygreg-zstandard-architecture.svg" alt="python-zstandard detail: backend_c unity build, ZstdCompressor, ZstdDecompressor, compression parameters, dictionaries, frame parameters, readers, writers, chunker, buffer segments, and the Rust modules over zstd_safe" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>python-zstandard detail: each node is a real file, from the C unity-build module down to the Rust buffers and owned dictionary wrappers.</em></p>

## Three Backends Behind One Import

`zstandard/__init__.py` is the only file most users read, and it is mostly a dispatcher. The comment block explains why: some interpreters cannot load C extensions, so a CFFI build exists, but on CPython the C extension is required by default because the fallback is slower and generated. `_module_policy` accepts five values — `default`, `cffi_fallback`, `rust`, `cext`, `cffi` — and the default branch checks `platform.python_implementation()`: CPython gets `backend_c`, PyPy gets `backend_cffi`, anything else tries C and falls back on `ImportError`.

The same file defines `__version__ = "0.26.0"` with a comment telling you to keep it in sync with `python-zstandard.h`, `rust-ext/src/lib.rs` and `debian/changelog` — three build systems, one version string, no automation. The rest is convenience: `open()` at line 97 mirrors `gzip.open()`, calling `stream_reader()`/`stream_writer()` on a default context and wrapping the result in `io.TextIOWrapper` when the mode has no `b`. `compress()` and `decompress()` build a throwaway context per call — their docstrings say what that costs in a hot loop — and the package ships `py.typed` plus a 14,143-byte `__init__.pyi` stub, so a strict [mypy](/mypy/) run sees real signatures.

## Sixteen Files, One Translation Unit

The build has one surprising shortcut. `setup_zstd.py` declares exactly one source file for the C extension — `c-ext/backend_c.c` — and that file `#include`s sixteen sibling `.c` files, from `bufferutil.c` through `frameparams.c`. This is a unity build: the compiler sees one enormous translation unit, so helpers stay `static`, inlining across module boundaries is free, and there are no header/implementation mismatches to maintain. The cost is a rebuild that always touches everything, plus one `ZstdError` object defined once at line 41 and shared by every module.

`zstd_module_init` then does three things that shape user experience. It installs module constants and the exception, it calls the sixteen `*_module_init` functions, and it gates loading on versions. The guard is explicit: `zstd_version_min` is 10600, and initialisation aborts if either the compile-time `ZSTD_VERSION_NUMBER` or the runtime `ZSTD_versionNumber()` is lower. The comment above it is honest — the bindings once demanded an exact match and relaxed to a minimum because they only rely on unstable-API features that have been stable for years. On free-threaded builds the module also declares `Py_MOD_GIL_NOT_USED`.

Small utilities in the same file show what binding code fights with. `cpu_count()` has branches for Windows, macOS, Linux, the BSDs and HP-UX, because `threads=-1` means "use every core". `roundpow2()` is a branchless bit-twiddle, and `safe_pybytes_resize()` exists because `_PyBytes_Resize()` only works at refcount 1 — and CPython preallocates one-byte `bytes` objects for every possible byte value, so a fresh buffer can already be shared. That is the kind of detail you learn by reading the [CPython](/cpython/) C API closely.

## Parameters, Workers and Batched Compression

`ZstdCompressor` stores four things: `threads`, an optional `dict`, the `ZSTD_CCtx`, and a `ZSTD_CCtx_params`. Construction parses keywords, and `threads` has three meanings — zero is single-threaded, a negative value means `cpu_count()`, a positive value is taken literally. `ZSTD_c_nbWorkers` is then set on the params object, so workers are zstd's own encoder threads, not a Python pool standing in front of it. Mixing `compression_params=` with `threads=` raises immediately, because parameters are applied wholesale from the struct and one setting would silently overwrite the other.

Levels are not hardcoded. `from_level` calls `ZSTD_getCParams(level, source_size, dict_size)` and materialises a `ZstdCompressionParameters` from the result, patching `window_log` when supplied. That is why `ZstdCompressionParameters.from_level(19)` matches whatever the bundled zstd thinks level 19 means, and why upgrading the vendored library changes tuning without a Python edit. `constants.c` republishes the same limits — `MAX_COMPRESSION_LEVEL` from `ZSTD_maxCLevel()`, `MAGIC_NUMBER`, `BLOCKSIZE_MAX`, `WINDOWLOG_MAX` — so you can validate a level without guessing.

`multi_compress_to_buffer()` takes a list of sources and a thread count and returns a segmented buffer. Worker count is clamped (`threads < 2` becomes 1) with a comment noting that more threads than inputs makes no sense; each worker gets its own CCtx seeded from the shared params; and the loop runs between `Py_BEGIN_ALLOW_THREADS` at line 1170 and its closing macro at line 1223, so the GIL is genuinely released. Workers never call into Python — they record a `CompressorWorkerError` value (`none`, `zstd`, `no_memory`, `nospace`) and let the main thread raise. Output allocation is heuristic: one sixteenth of the total source size rounded up to a power of two, raised to `ZSTD_compressBound()` if larger.

## Dictionaries, Frame Headers and the File-Like Layer

`ZstdCompressionDict` keeps dictionary bytes, a `ZSTD_dictContentType_e`, the `k` and `d` values used by the cover algorithm, and lazily created `cdict`/`ddict` handles. Training is one module-level function, `train_dictionary()`, whose keyword list is effectively the zstd training API: `dict_size`, `samples`, `k`, `d`, `f`, `split_point`, `accel`, `notifications`, `dict_id`, `level`, `steps`, `threads`. When neither `steps` nor `threads` is given, the code applies the `ZDICT_trainFromBuffer()` defaults — `d` 8, four steps, level 3 — copies every sample's bytes into one flat buffer, and calls `ZDICT_optimizeTrainFromBuffer_fastCover()` with the GIL released; that optimiser searches k/d/split-point combinations instead of trusting your guesses.

Reading metadata does not require decompressing. `get_frame_parameters()` parses the header with `ZSTD_getFrameHeader_advanced()` into a `FrameParametersObject` exposing `frameContentSize`, `windowSize`, `dictID` and `checksumFlag`, and it distinguishes "not enough data yet" from a real error by reporting how many bytes it still needs. On the decompression side the constructor accepts `dict_data`, `max_window_size` and `format`; `max_window_size` reaches `ZSTD_DCtx_setMaxWindowSize()` only when non-zero, which is the knob you want when rejecting hostile frames that declare gigabyte windows.

The file-like layer is where most users meet the code. `ZstdCompressionWriter.write()` accumulates `bytesCompressed`, `flush()` converts `FLUSH_BLOCK`/`FLUSH_FRAME` into `ZSTD_e_flush`/`ZSTD_e_end`, and `close()` calls `flush(1)`. The readers are stricter than they look: `read1()` is documented as using at most one `read()` on the underlying stream, `readinto()` and `readinto1()` fill caller buffers without an intermediate `bytes`, and `seekable()` is false while `tell()` is a TODO. `ZstdCompressionChunker` sits in between: a fixed `chunkSize`, an iterator mode enum of `normal`/`flush`/`finish`, and a `flush()` that must not run before input is consumed. The same file-object fidelity shows up in [Cython](/cython/) bindings.

## From a 2.31 MB Amalgamation to a PyO3 Crate: The Build Facts

The vendored library is the foundation of every number here. `zstd/zstd.c` is 2,310,747 bytes in git, `zstd/zstd.h` is 188,212 bytes, and the version macros declare 1.6.0 across three lines of that header. Hard limits come from it too: block size log 17, so 128 KB blocks, and a window log maximum of 31 on 64-bit platforms. Those are the values `constants.c` republishes, which is why a wrong `window_log` fails fast with a bounds error instead of corrupting a frame.

`setup.py` builds up to three extension modules. The C extension comes from `setup_zstd.get_c_extension()`, the Rust one from `get_rust_extension()`, the CFFI one from `make_cffi.ffi.distutils_extension()`; a `RustBuildExt` command class intercepts the Rust target and shells out to `cargo`, so one `pip install` can produce native code from two toolchains plus generated C. `Cargo.toml` pins `pyo3` 0.30.1 with `extension-module`, `zstd-safe` 8.4.0, `zstd-sys` 2.2.0, `rayon` 1.12.0 and `num_cpus` 1.17.0, with `experimental`, `legacy` and `zstdmt` enabled.

`rust-ext/src/lib.rs` declares twenty-one submodules and registers eight of them from `backend_rust`, which is declared `#[pymodule(gil_used = false)]` and advertises the same three `backend_features` strings the C module builds with `PySet_Add`. `zstd_safe.rs` defines its own `CDict` and `DDict` wrappers over `ZSTD_createCDict_advanced`, with `Drop` implementations, manual `unsafe impl Send/Sync` and `PhantomData` lifetimes. Batched work uses `rayon::ThreadPoolBuilder` with `num_cpus::get()` threads and `par_iter()` — a different concurrency model from the C worker states, same API. The CFFI backend is generated, not written: `make_cffi.py` preprocesses the headers, strips what CFFI cannot parse, and calls `ffi.cdef()`, so its line numbers mean nothing.

## Honest Limits

Four caveats. First, the backends are not perfectly interchangeable: `read_across_frames=True` raises "not yet implemented" in the C decompressor, and the Rust module registers eight type modules against the C module's sixteen, so keyword parity is best-effort — check `backend_features` and your backend name before shipping against a specific argument. Second, the readers are not seekable; `tell()` is a placeholder, so any library that seeks inside a compressed file needs its own index.

Third, line numbers are pinned to `main` at 0.26.0 on the day of writing, and the duplicated version string across three build systems is a reliable signal that the tree is still moving. Fourth, the diagrams show static structure, not the per-call state machine — the interesting failures (a flush that never ends the frame, a dictionary that silently degrades ratio) live in runtime state no arrow can display. What the source does prove is that a four-function compression module is really a parameter marshaller, a version gate, three concurrency models and a file-object emulator — each readable in an afternoon.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "python-zstandard Internals: How the zstd Python Bindings Actually Work",
  "description": "A verified source walkthrough of python-zstandard 0.26: the unity-build C extension, PyO3 Rust backend, generated CFFI fallback, worker threads, dictionaries and zstd 1.6.0.",
  "datePublished": "2026-12-21",
  "dateModified": "2026-12-21",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "image": "https://pyshine.com/assets/img/diagrams/zstandard/indygreg-zstandard-overview-architecture.svg",
  "mainEntityOfPage": "https://pyshine.com/zstandard/",
  "keywords": "python-zstandard, zstandard Python bindings, ZstdCompressor, ZstdCompressionDict, zstd 1.6.0, PyO3, CFFI"
}
</script>
