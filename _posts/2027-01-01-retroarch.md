---
layout: post
title: "RetroArch Source Tour: Core Loading, Video Drivers and the Shader Stack"
description: "A RetroArch source tour: how the libretro frontend maps a core twice with dlmopen, dispatches 43 video backends, compiles shader passes and runs netplay."
date: 2027-01-01
header-img: "img/post-bg.jpg"
permalink: /retroarch/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/retroarch/libretro-retroarch-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Programming]
keywords: "RetroArch source code, libretro frontend, retro_core_t, dlmopen, run-ahead, video driver abstraction, slang shaders, netplay"
author: "PyShine"
---

Turn on run-ahead in RetroArch and a hand-written libretro core can start behaving as if two owners were editing its global state. Run-ahead keeps a second copy of the core running ahead of your input so it can rewind into that copy and replay frames you never saw; if that second copy is really the same loaded binary, every file-scope `static` is shared and the frame becomes a blend of two timelines. RetroArch does not trust the loader here. In [runahead_instance_load, L1015](https://github.com/libretro/RetroArch/blob/master/runahead.c#L1015) it takes the handle back, pulls `retro_run` out of it with `dylib_proc`, and if that pointer equals the primary instance's it discards the handle and copies the core file instead. One pointer comparison explains what makes a libretro frontend hard: it does not own the code it runs, only the loading of it.

The second surprise is the driver surface. One function signature has to put a framebuffer on screen on a handheld LCD, on a desktop through Vulkan and in a terminal drawing sixel graphics; RetroArch answers with a six-argument typedef and 43 translation units under `gfx/drivers/`. When a preset freezes the menu for four seconds, the fault is usually how compilation is scheduled across frames, not the shader.

The third surprise is netplay, which sounds bolted on and is a contract inside the libretro API: if a core exposes a link cable through the netpacket interface, the frontend carries its bytes over the network. Two Game Boy cores on two machines end up playing each other without either knowing a socket exists.

Source snapshot: `libretro/RetroArch@8c1d91491e68ca3fd60f3cf87bffc739720bc53f` on branch `master`, read on 2027-01-01.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/retroarch/libretro-retroarch-overview-architecture.svg" alt="RetroArch overview: rarch_main, runloop_iterate, retro_core_t, core_load_file, video and audio drivers, netplay and menu drivers" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>RetroArch's architecture: the runloop drives core_run once per frame, core_run calls a resolved retro_core_t, and every output path is a vtable behind a fixed signature.</em></p>

Reading the overview from left to right:

- The process starts at [rarch_main, L7725](https://github.com/libretro/RetroArch/blob/master/retroarch.c#L7725), which initialises settings and drivers and then loops on `runloop_iterate`.
- Nearly all mutable session state lives in one file-scope record, [runloop_state, L476](https://github.com/libretro/RetroArch/blob/master/runloop.c#L476), rather than in a context pointer threaded through each call.
- The core is [struct retro_core_t, L40](https://github.com/libretro/RetroArch/blob/master/dynamic.h#L40): 25 libretro function pointers from `retro_init` to `retro_get_memory_size`, a quirk mask, an `enum poll_type` and a flags byte.
- That struct is filled by [core_load_file, L57](https://github.com/libretro/RetroArch/blob/master/core_load_file.c#L57), which on Android first tries `android_dlopen_ext` on the core's own descriptor.
- A genuinely independent mapping comes from [core_load_file_instance, L92](https://github.com/libretro/RetroArch/blob/master/core_load_file.c#L92), the function run-ahead reaches for.
- Frame output is one shape, [video_driver_frame_t, L1709](https://github.com/libretro/RetroArch/blob/master/gfx/video_driver.h#L1709): pixels, packed dimensions, a frame counter, a pitch, a message and a `video_frame_info_t`.
- Shader state is a fixed-size record, [struct video_shader, L232](https://github.com/libretro/RetroArch/blob/master/gfx/video_shader_parse.h#L232), whose inline arrays keep it off the stack.
- Menu backends are chosen at build time and listed in [menu_ctx_drivers, L423](https://github.com/libretro/RetroArch/blob/master/menu/menu_driver.c#L423), an array ending in a null driver so there is always something to call.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/retroarch/libretro-retroarch-architecture.svg" alt="RetroArch detail diagram: entry and runloop, core handle, second instances, video driver and shaders, audio driver, netplay link cable, menu drivers" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The detail view splits the same picture into seven areas: runloop, core handle and slots, the second-instance path run-ahead needs, video and shaders, audio stages, the netplay cable and the menu backends.</em></p>

## One struct per core, one struct per instance

`struct retro_core_t` is small enough to memorise, and that is the point: the entry points a core must export, the ones it may export, and three pieces of bookkeeping. The callbacks travelling the other way are `retro_callbacks_t`, five pointers — frame refresh, single sample, sample batch, input state and input poll — and those five are what a core actually calls while it runs.

The interesting decision is that instances are addressed by slot. `CORE_INSTANCE_SLOTS` is one plus `RUNLOOP_CONSOLES`, and `RUNLOOP_CONSOLES` is 4 at [runloop.h, L233](https://github.com/libretro/RetroArch/blob/master/runloop.h#L233), so there are five: slot zero is the real core, slot one is run-ahead's shadow, slots two through four belong to session consoles. A callback given to a core is a separate function per slot with the slot baked in, so a call resolves to the right instance whatever thread makes it and costs no lookup. [core_instance_lib_handle, L78](https://github.com/libretro/RetroArch/blob/master/core_instance.c#L78) returns the `dylib_t` owning a record, and the header's `typedef char core_instance_consoles_checked[RUNLOOP_CONSOLES == 4 ? 1 : -1]` turns a mismatch into a build error.

## From dlopen to dlmopen: mapping the same core twice

This is the part that changed most, and the clearest case of a frontend solving a problem the core API never anticipated.

The basic path is boring. `dylib_t` is just `void *` ([dylib.h, L46](https://github.com/libretro/RetroArch/blob/master/libretro-common/include/dynamic/dylib.h#L46)); `dylib_load`, `dylib_close` and `dylib_proc` wrap `dlopen`, `dlclose` and `dlsym` on POSIX and `LoadLibraryW` plus `GetProcAddress` on Windows. Android adds one refinement: `core_load_file` looks up `android_dlopen_ext` at runtime, resets the descriptor with `lseek` because Android 5's linker reads the ELF header at the descriptor's current offset, and passes `ANDROID_DLEXT_USE_LIBRARY_FD`, so a core loads straight out of an archive without being unpacked.

The second instance is where it gets serious. `CORE_LOAD_FILE_INSTANCE` is defined for Android and glibc only ([core_load_file.h, L27](https://github.com/libretro/RetroArch/blob/master/core_load_file.h#L27)), with an explicit note that uClibc and musl have no `dlmopen`. Android repeats the same call with `CORE_DLEXT_FORCE_LOAD`, a hand-written `0x40` for the flag, because the build targets API 16 and the constant is public only from API 21. On glibc the code formats `/proc/self/fd/%d` and calls `dlmopen(LM_ID_NEWLM, fd_path, RTLD_LAZY | RTLD_LOCAL)` ([L104](https://github.com/libretro/RetroArch/blob/master/core_load_file.c#L104)): a fresh linker namespace, so the file is mapped again with its own copies of its dependencies. Going through the descriptor rather than the path matters — it is the file already opened and checked, not whatever the path names later.

Two consequences follow. A namespace brings its own C library, initialised for the thread that loaded it alone, so on any other thread `isalpha` and `tolower` read through a null table; `core_load_file_instance_adopt` calls that instance's `__ctype_init`, exactly what glibc does per thread. And because a linker may ignore the request and hand back the object already loaded, [runahead.c, L1027](https://github.com/libretro/RetroArch/blob/master/runahead.c#L1027) compares `dylib_proc(lib, "retro_run")` against the primary's `retro_run` and treats equality as failure. When either check fails the fallback is copying the core to a temporary file.

## The frame signature 43 video backends implement

Everything visual passes through one typedef. `video_driver_frame_t` takes the driver's data, the frame bytes, packed dimensions, a frame count, a pitch, a message to draw over the picture and a `video_frame_info_t`. `gfx/drivers/` holds 43 translation units: `gl1.c`, `gl2.c`, `gl3.c`, Vulkan, `d3d10.c` through `d3d12.c`, and a long tail of embedded targets — `gx_gfx_libogc.c` for GameCube and Wii, `ps2_gfx.c`, `rsx_gfx.c` for PlayStation 3, `sixel_gfx.c` for terminals.

The state behind the call is enormous: `video_driver_state_t` runs from [video_driver.h, L2337](https://github.com/libretro/RetroArch/blob/master/gfx/video_driver.h#L2337) to line 2926, roughly 590 lines of fields. Two narrower contracts sit on top: `video_poke_interface_t` for operations a menu needs mid-frame, and `gfx_ctx_driver_t` for window and context lifecycle, which lets one GL3 backend run on X11, Wayland, KMS/DRM or a console surface. Audio mirrors the shape: `audio_driver_t` spans 345 lines of header ([audio_driver.h, L220](https://github.com/libretro/RetroArch/blob/master/audio/audio_driver.h#L220)) because nearly every entry documents what latency or a frame means for that backend, with 38 backends under `audio/drivers/`. Samples reach the device through `audio_stage_t`, a chain that resamples, corrects speed and converts format before the final write.

## Sixty-four shader passes, one compiled per frame

Shader presets are where RetroArch stops being a thin loader. `struct video_shader_pass` is one pass — an FBO scale rule, a filter, a wrap mode, vertex and fragment source, a 64-character alias, and flags for mipmap, feedback and simulated resolution. `struct video_shader` inlines everything: `GFX_MAX_SHADERS` 64, `GFX_MAX_TEXTURES` 64, `GFX_MAX_PARAMETERS` 1024, `GFX_MAX_FRAME_HISTORY` 128, all defined at the top of the header ([video_shader_parse.h, L34](https://github.com/libretro/RetroArch/blob/master/gfx/video_shader_parse.h#L34)).

Parameters come from the GLSL source itself. [video_shader_parse.c, L1383](https://github.com/libretro/RetroArch/blob/master/gfx/video_shader_parse.c#L1383) scans each pass file for `#pragma parameter` and parses the documented form — identifier, quoted description, initial value, minimum, maximum, optional step — so a user gets a slider for exactly the values the author declared. Slang presets go further: passes compile to SPIR-V and `slang_process_reflection` recovers the uniform layout from the module itself.

The reason a big preset does not stall the interface is a small state machine. `enum shader_load_state` has four values — idle, compiling, done, failed — and `shader_load_deferred` ([video_driver.h, L1750](https://github.com/libretro/RetroArch/blob/master/gfx/video_driver.h#L1750)) tracks `current_pass` against `total_passes` so one pass compiles per frame while the old chain keeps drawing. The comment above it notes that clearing the busy flag is what publishes the step's writes.

## Menu drivers, link cables and the runloop

The menu is the largest optional subsystem and it is deliberately not special. `menu_ctx_driver_t` ([menu_driver.h, L494](https://github.com/libretro/RetroArch/blob/master/menu/menu_driver.h#L494)) is 85 lines of function pointers, and the concrete instances are ordinary globals: `menu_ctx_ozone` at [ozone.c, L20014](https://github.com/libretro/RetroArch/blob/master/menu/drivers/ozone.c#L20014), `menu_ctx_xmb`, `menu_ctx_rgui`, `menu_ctx_mui` and the newest, `menu_ctx_pix16`. Each array entry is guarded by its own `HAVE_` macro, so a handheld build simply omits what it cannot afford.

Netplay's least obvious job is carrying a core's serial cable. `netplay_link_environment` fills a `retro_netpacket_callback` with five local functions, sets `protocol_version` to the literal `"link cable 1"` ([L180](https://github.com/libretro/RetroArch/blob/master/network/netplay/netplay_link.c#L180)), then asks netplay to install and use that interface — in that order, with a warning that the cable must be requested before netplay starts. From then on the core's `start`, `receive` and `poll` push bytes into a socket buffer. [netplay_handshake_init, L1199](https://github.com/libretro/RetroArch/blob/master/network/netplay/netplay_frontend.c#L1199) checks content and core before anyone plays; `netplay_send_cur_input` ships one frame of local input per client.

All of it ticks in `runloop_iterate`, which polls input, calls `core_run` for one emulated frame, presents it, and services the menu if it is alive. The [Kodi](/kodi/) tour shows the same shape at a larger scope, and the [SFML](/sfml/) tour the same abstraction habit at a smaller one, where window, audio and graphics are three swappable layers instead of forty.

## Honest Limits

- Everything here reflects commit `8c1d91491e68` on master, read in January 2027. RetroArch is one of the most actively churned C codebases in the field — `runloop.c` alone is over 14,000 lines and `menu_driver.c` over 23,000 — so re-grep before citing these line numbers in a patch.
- The second-instance path is platform-conditional: Android and glibc only, and the ThreadSanitizer build compiles it out deliberately ([core_load_file.c, L80](https://github.com/libretro/RetroArch/blob/master/core_load_file.c#L80)) because the sanitizer cannot see threads started by a second libc. On musl or uClibc, run-ahead falls back to copying the core binary.
- The five-slot scheme assumes `RUNLOOP_CONSOLES` stays at 4. The negative-size-array check enforces that at build time but says nothing about whether a given console backend works.
- This tour stays on the frontend skeleton. The `libretro-common` support library, the settings system, the database and playlist scanners and the per-platform ports each deserve their own article.
- Nothing here was tested by building RetroArch. Every claim is a reading of the source, and behaviour under a specific driver, GPU or linker version may differ from what the code intends — which is rather the point of the guard described above.

For a different take on a media frontend with a similarly heavy driver layer, the [obs-studio](/obs-studio/) tour is a useful contrast: the same problem of presenting frames from foreign code, answered very differently.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "RetroArch Source Tour: Core Loading, Video Drivers and the Shader Stack",
  "datePublished": "2027-01-01",
  "dateModified": "2027-01-01",
  "author": { "@type": "Person", "name": "PyShine" },
  "publisher": { "@type": "Organization", "name": "PyShine" },
  "keywords": "RetroArch, libretro frontend, retro_core_t, dlmopen, run-ahead, video driver, slang shaders, netplay",
  "image": "https://pyshine.com/assets/img/diagrams/retroarch/libretro-retroarch-overview-architecture.svg",
  "mainEntityOfPage": "https://pyshine.com/retroarch/"
}
</script>
