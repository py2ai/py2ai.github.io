---
layout: post
title: "DOSBox Staging internals: CPU cores, the mixer and VGA renderers"
description: "A DOSBox Staging source tour: five x86 interpreters behind one function pointer, a float mixer with Speex resampling, and per-mode VGA line renderers."
date: 2027-01-01
header-img: "img/post-bg.jpg"
permalink: /dosbox-staging/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/dosbox-staging/dosbox-staging-dosbox-staging-overview-architecture.svg
tags: [dosbox-staging, emulation, retro-computing, x86, cpp]
categories: [Programming]
keywords: "DOSBox Staging source code, cpudecoder, core_prefetch, dynrec, MixerChannel, Speex resampling, VGA_DrawLine, RENDER_DrawLine, DOS shell, config sections"
author: "PyShine"
---

You set `cputype = 486_prefetch` because a forum thread swore it made late-era DOS games feel right, and now one title hangs at a black screen while everything else in your library boots. The failure is structural rather than random. The prefetch interpreter does not read opcodes from memory on every fetch; it reads them out of `prefetch_buffer`, a small queue that was filled earlier, so a loader that decompresses code on top of itself and jumps straight into the decompressed bytes can execute a stream that memory no longer contains. The emulator knows this can happen and logs the divergence with `prefetch queue content!=memory at %x:%x` when it spots it.

The second puzzle is quieter. A Sound Blaster title theme crackles, you trim `blocksize` in `dosbox-staging.conf`, and the crackle becomes dropouts. Between the emulated sound card and your speakers sit a float32 stereo mixer, a Speex resampler whose behaviour depends on the ratio between the channel rate and the device rate, a dynamics stage and whatever audio device SDL agreed to open.

The third puzzle is a static title screen. Nothing on it moves, the fan still spins, and it feels reasonable that an emulator should cost a few percent of a core for a picture that has not changed in ten seconds. It does not have to. The scanline path compares every line against the previous frame and skips the texture upload when nothing moved.

Source snapshot: `dosbox-staging/dosbox-staging@01fac06b1c027e5d2cdc15e8e5d0430f573065fa` on branch `main`, read on 2027-01-01.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/dosbox-staging/dosbox-staging-dosbox-staging-overview-architecture.svg" alt="DOSBox Staging architecture overview: startup and settings, CPU cores behind cpudecoder, the VGA scanline path, the audio mixer and the DOS shell" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The top-level shape: argv becomes a settings tree, the settings configure the machine, and one loop alternates between pending interrupts, the CPU decoder and the subsystems they touch.</em></p>

Reading the overview from left to right:

- [main(), L597](https://github.com/dosbox-staging/dosbox-staging/blob/main/src/main.cpp#L597) builds the `Config` object from `argc`/`argv` before anything emulator-shaped exists.
- [extern CPU_Decoder* cpudecoder, L96](https://github.com/dosbox-staging/dosbox-staging/blob/main/src/cpu/cpu.h#L96) is the single function pointer the machine loop dereferences every tick.
- [static uint8_t prefetch_buffer[MAX_PQ_SIZE], L109](https://github.com/dosbox-staging/dosbox-staging/blob/main/src/cpu/core_prefetch.cpp#L109) is the queue behind the `386-prefetch` and `486_prefetch` CPU types.
- [#define CACHE_TOTAL (1024*1024*8), L46](https://github.com/dosbox-staging/dosbox-staging/blob/main/src/cpu/core_dynrec.cpp#L46) sizes the translation cache used when `core = dynamic`.
- [typedef uint8_t* (*VGA_Line_Handler)(Bitu, Bitu), L99](https://github.com/dosbox-staging/dosbox-staging/blob/main/src/hardware/video/vga_draw.cpp#L99) is the pointer that changes shape for every pixel layout the card can produce.
- [struct Scaler, L32](https://github.com/dosbox-staging/dosbox-staging/blob/main/src/gui/render/scaler/scalers.h#L32) carries an x scale, a y scale and six line handlers.
- [constexpr auto ResampleQuality = 5, L1019](https://github.com/dosbox-staging/dosbox-staging/blob/main/src/audio/mixer.cpp#L1019) is the Speex quality the team settled on after listening tests.
- [static const std::map shell_cmds, L43](https://github.com/dosbox-staging/dosbox-staging/blob/main/src/shell/shell_cmds.cpp#L43) maps 33 built-in commands onto `DosShell` member functions.
- [Files[DOS_FILES], L34](https://github.com/dosbox-staging/dosbox-staging/blob/main/src/dos/dos_files.cpp#L34) is the array of owning file pointers that every guest `INT 21h` call ends up indexing.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/dosbox-staging/dosbox-staging-dosbox-staging-architecture.svg" alt="DOSBox Staging detail diagram: settings properties, the five CPU decoders and their caches, memory and interrupt handling, VGA line handlers and scalers, mixer channels with Speex resampling, and the DOS shell with its drive layer" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view opens the boxes: each core has its own fetch strategy and its own cache sizes, each video mode has its own line routine, and the mixer's per-channel work is a chain of independent stages.</em></p>

## From a 32-byte prefetch queue to a 257-slot page hash

Two interpreters sit at opposite ends of the CPU design. `core_prefetch.cpp` declares `#define MAX_PQ_SIZE 32` and a static `uint8_t prefetch_buffer[32]`. `CPU_PrefetchQueueSize` is a runtime variable, set to 16 for `cputype = 386-prefetch` and 32 for `cputype = 486_prefetch`. The queue is refilled lazily: when a 4-byte fetch would land within four bytes of the end of the window, the remaining bytes are shifted to the front of the array and only the tail is read from memory, which keeps the hot path to one pass over the buffer.

Selecting a prefetch type is also a small piece of config surgery. In `ConfigureCpuType()`, choosing either prefetch type overwrites an explicit core setting: if you asked for anything other than `normal`, the code logs a warning and calls `set_section_property_value("cpu", "core", "normal")`. The prefetch decoder cannot be paired with the dynamic translator, because it *is* an interpreter variant of the normal core.

At the other end, `core_dynrec.cpp` sets `CACHE_MAXSIZE (4096*2)`, `CACHE_TOTAL (1024*1024*8)` and `CACHE_BLOCKS (128*1024)`. That is an 8 MiB code arena carved into 131,072 blocks, with a block capped at 8 KiB of host code. Lookups are per host page: `dyn_cache.h` holds `CacheBlock* hash_map[1 + DYN_PAGE_HASH]` where `DYN_PAGE_HASH` is `4096 >> 4`, so 257 buckets, each a linked list keyed by guest offset shifted right by `DYN_HASH_SHIFT`. The arena is allocated as `CACHE_TOTAL + CACHE_MAXSIZE + HostPageSize - 1 + HostPageSize`, because a block may need to overhang the end and the code buffer must be page aligned.

Between the two, `lazyflags.h` declares `struct LazyFlags`. EFLAGS is not recomputed on every arithmetic instruction; the operands and the operation kind are recorded and the bits are materialised only when a `Jcc`, `PUSHF` or `LAHF` reads them.

## The loop that calls everything: PIC_RunQueue() and the decoder

`normal_loop()` in `dosbox.cpp` is 40 lines and is the whole emulator heartbeat. It first checks `DOSBOX_IsPaused()` and returns `paused_tick()` if the machine is parked. Then it calls `PIC_RunQueue()`; if that returns true because a hardware interrupt fired, it invokes `ret = (*cpudecoder)()`. A negative return unwinds the loop, and a positive return is treated as a callback index into `Callback_Handlers`, so guest `INT 21h` and the like are ordinary C++ calls dispatched from the same place.

`cpudecoder` is declared as `typedef Bits(CPU_Decoder)()` and `extern CPU_Decoder* cpudecoder`. `ConfigureCpuCore()` picks between `CPU_Core_Normal_Run`, `CPU_Core_Simple_Run`, `CPU_Core_Full_Run`, and — depending on which translation backend was compiled in — `CPU_Core_Dyn_X86_Run` or `CPU_Core_Dynrec_Run`. `DOSBOX_RunMachine()` is then just `while ((*loop)() == 0 && !is_shutdown_requested)`. Everything from the DOS prompt to a Voodoo frame happens inside that call.

The indirection is worth noting because it explains a class of bug reports. Swapping `core` at runtime rewrites one pointer; the translation caches are initialised separately by `CPU_Core_Dynrec_Cache_Init(cpu_core == "dynamic")`, so the cache is only armed for the mode that uses it.

## The mixer: two floats per frame, one Speex call per channel

`struct AudioFrame` is two `float`s named `left` and `right`, with `constexpr` operators for addition, gain and indexing. That is the entire sample format of the emulator.

A `MixerChannel` owns its input rate, its gain, its optional high-pass and low-pass filters (up to order 16), and its resampling method. When the channel rate differs from the device rate, `MIXER_AddChannel()` logs which direction the conversion goes, and the channel calls `speex_resampler_init()` with two channels and `ResampleQuality = 5`. The comment above that constant is candid: quality 4 was indistinguishable on OPL music with fast treble transients, and 5 was chosen for margin. If the rates already match, no resampler object is created at all and the samples pass straight through.

The device side is fixed by `MIXER_Init()`: `DefaultSampleRateHz` is 48000, `DefaultBlocksize` is 1024 with a legal range of 16 to 8192, and the prebuffer defaults to 20 ms, capped at 100. A smaller block means the mixer thread wakes more often; a larger prebuffer absorbs a host hiccup but you hear the delay.

Above that sit the optional stages. `Compressor::Configure()` turns threshold, ratio, attack and release into exponential coefficients computed once per rate change, and the noise gate is what makes emulated silence actually silent instead of a floor of dither. The OPL side runs at `OplSampleRateHz = 49716` with six selectable modes — OPL2, DualOPL2, OPL3, OPL3Gold, ESFM and CQM — so a channel's input rate is often deliberately odd relative to 48 kHz, which is why the resampler is not an afterthought.

## Twenty-one VGA modes, one line pointer, a memcmp that saves the GPU

`vga.h` defines its mode identifiers as individual bits, from `M_CGA2` at bit 0 to `M_CGA_TEXT_COMPOSITE` at bit 20 — twenty-one distinct framebuffer layouts, plus an error sentinel. `VGA_SetupDrawing()` is the switch that turns a mode into `render_width`, `render_height`, a pixel aspect ratio and a `VGA_DrawLine` function pointer: `VGA_Draw_1BPP_Line`, `VGA_Draw_2BPP_Line`, `VGA_Draw_4BPP_Line`, `VGA_Draw_Linear_Line` and their hardware-cursor variants.

The converted line then reaches `RENDER_DrawLine`, which is also a function pointer. `render_reset()` points it at a scaler's line handler, selected from four surviving scalers: `Scale1x`, `ScaleHoriz2x`, `ScaleVert2x` and `Scale2x`. `struct Scaler` carries `x_scale`, `y_scale` and `line_handlers[6]` for the six pixel depths, and the buffer is sized for `ScalerMaxWidth = 1920 + 40` and `ScalerMaxHeight = 1440`, the extra forty pixels being deliberate overrun padding for tweaked text modes.

The cache is where the still-screen saving comes from. `start_line_handler()` does a `memcmp` of the incoming line against `render.scale.cache_read`; on a match it advances the cache pointer and returns without touching `render.scale.line_handler`, so no pixel conversion and no texture upload happens. Only on a mismatch does it call `maybe_gfx_start_update()` and then the real handler. The source comment puts the win at ten to thirty times for slow-moving RPG and adventure screens: roughly three percent of a core versus a tenth of a percent.

## DosShell, 255 handles and 26 drive letters

The DOS prompt is a `Program` subclass. `shell_cmds.cpp` opens with a static `std::map` called `shell_cmds` that keys command names to `SHELL_Cmd` values, and `SHELL_Cmd` is a struct of a `DosShell` member-function pointer taking a `char*`, a help string, a `HELP_Filter` and a `HELP_Category`. Thirty-three keys cover the language, from `CALL` and `CD` through `SET`, `SHIFT` and `TYPE` to `VER` and `VOL`, with aliases such as `DEL` and `ERASE` as separate keys pointing at the same function. `DosShell` also keeps a stack of `BatchFile` objects, a `ShellHistory` capped at 500 lines of 256 characters, and an `AutoexecEditor`.

Below the shell, file access is deliberately old-fashioned. `dos_files.cpp` declares a `Files` array of 255 owning pointers to `DOS_File`, sized by `DOS_FILES` from `dos.h`, with `DOS_FILESTART` at 4 so handles 0 through 3 stay reserved for the standard streams. Every open file is a live object in that array, which makes the sharing and region-locking checks a linear scan of the table.

Drives are objects too. `drives.h` declares six `DOS_Drive` subclasses — `localDrive`, `fatDrive`, `cdromDrive`, `isoDrive`, `Virtual_Drive` and `Overlay_Drive` — and `DriveManager` holds a fixed array of 26 `DriveInfo` records, sized by `DOS_DRIVES`, each carrying a vector of mounted images and a current index.

To compare how other projects spend their per-frame budget: the resampling problem here has a close relative in [GStreamer](/gstreamer/), the still-frame cache is the same idea a player like [mpv](/mpv/) applies to video, and the immediate-mode line drawing has an obvious cousin in [raylib](/raylib/).

## Honest Limits

The prefetch core is a timing approximation, not a model of an 80486 fetch unit. Cycle counts still come from the emulator's cycle budget; the queue exists to reproduce the observable side effect where code reads stale bytes after modifying itself.

`core = dynamic` caches translated blocks aggressively but never invalidates at byte granularity. It relies on page-level bookkeeping, so pathologically self-modifying code keeps hitting the slow path.

The mixer is float32 end to end and does not switch algorithms for cheap channels. Any channel whose rate does not match 48 kHz pays for a Speex resampler at quality 5, and Speex adds input latency on top of the prebuffer, so input-lag chasing has to account for it.

Only four scalers survive. The old 2xSaI and SuperEagle families are gone by design, so a scaler argument from a decade-old forum post will not reproduce here, and the line cache only helps frames that repeat — a game at a genuine sixty frames per second pays the per-line compare anyway.

The Voodoo implementation is a software 3dfx accelerator good enough for the games that used Glide, not a cycle-accurate card. The same is true of the VGA timing model: close enough to make `VGA_ActivateHardwareCursor()` and panning behave sanely, but not a signal-level reproduction.

Finally, the settings tree has policies, and some of them only apply at startup. A value accepted by `CONFIG` at the DOS prompt can still be marked start-only, so it is stored, reported as valid, and simply not applied until the next reboot — the most common reason a change looks ignored.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "DOSBox Staging internals: CPU cores, the mixer and VGA renderers",
  "description": "A DOSBox Staging source tour: five x86 interpreters behind one function pointer, a float mixer with Speex resampling, and per-mode VGA line renderers.",
  "datePublished": "2027-01-01",
  "dateModified": "2027-01-01",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "url": "https://pyshine.com/"},
  "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/dosbox-staging/"},
  "about": {"@type": "SoftwareApplication", "name": "DOSBox Staging", "applicationCategory": "Emulator", "operatingSystem": "Windows, Linux, macOS"},
  "keywords": "DOSBox Staging source code, cpudecoder, core_prefetch, dynrec, MixerChannel, Speex resampling, VGA_DrawLine, RENDER_DrawLine, DOS shell"
}
</script>
