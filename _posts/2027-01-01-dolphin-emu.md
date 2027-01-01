---
layout: post
title: "Dolphin Emulator internals: JIT recompilers, DSP engines and the GX stream"
description: "A Dolphin source tour: how the GameCube and Wii JIT builds PowerPC blocks, why DSP HLE keys on microcode CRCs, and what each GX opcode costs."
date: 2027-01-01
header-img: "img/post-bg.jpg"
permalink: /dolphin-emu/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/dolphin-emu/dolphin-emu-dolphin-emu-overview-architecture.svg
tags: [dolphin, emulation, retro-computing, gamecube, wii, cpp]
categories: [Programming]
keywords: "Dolphin emulator source code, GameCube emulator internals, Wii emulator, Jit64, JitArm64, JitBlock, DSP HLE, DSP LLE, AX ucode, Starlet IOS, GX command stream, save states"
author: "PyShine"
---

You copy a working save state onto a second machine, press the hotkey, and Dolphin answers with `State is incompatible with current DSP engine. Aborting load state.` The file is fine. The audio engine changed between machines, from the reimplementation to the real microcode interpreter, and a state records which one wrote it: `DSPHLE::DoState` stores a single `bool` first and checks it on the way back in.

The sibling error is `Memory size mismatch!`, printed with two tables of MEM1 and MEM2 addresses and megabyte counts. A save state serialises a whole console, so it must match the console you are pretending to be: same hardware family, same RAM sizes, same audio engine.

That is the useful frame. The interesting decisions are not in the graphics dialog but in the code deciding what the machine is before a single PowerPC instruction retires. This tour follows that outward: how the boot path fakes a boot ROM, how two recompilers turn guest instructions into host streams, how the audio unit is emulated or reimplemented, and how one GPU byte stream is metered in cycles.

Source snapshot: `dolphin-emu/dolphin@c0e9ed325a686c258f027355a357ca069d0a6229` on branch `master`, read on 2027-01-01.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/dolphin-emu/dolphin-emu-dolphin-emu-overview-architecture.svg" alt="Dolphin architecture overview: the boot path from disc to first instruction, the Gekko and Broadway recompilers, Starlet IOS devices, the DSP in both engines, the GX command stream, and save states" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>One boot dispatcher feeds three providers of hardware behaviour; every arrow into the recompilers is also an arrow into reserved host address space.</em></p>

Reading the overview from left to right:

- [CBoot::BootUp, L504](https://github.com/dolphin-emu/dolphin/blob/master/Source/Core/Core/Boot/Boot.cpp#L504) is the only entry point and visits a boot-parameter variant.
- [CBoot::EmulatedBS2_GC, L288](https://github.com/dolphin-emu/dolphin/blob/master/Source/Core/Core/Boot/Boot_BS2Emu.cpp#L288) fakes a boot ROM's leftovers.
- [EmulationKernel::BootIOS, L497](https://github.com/dolphin-emu/dolphin/blob/master/Source/Core/Core/IOS/IOS.cpp#L497) loads MEM1 sections only.
- [MemoryManager::InitFastmemArena, L188](https://github.com/dolphin-emu/dolphin/blob/master/Source/Core/Core/HW/Memmap.cpp#L188) reserves two 4 GiB guest views with 2 GiB guards.
- [Jit64::Init, L262](https://github.com/dolphin-emu/dolphin/blob/master/Source/Core/Core/PowerPC/Jit64/Jit.cpp#L262) sub-allocates near code, trampolines, farcode and a constant pool.
- [class JitBaseBlockCache, L116](https://github.com/dolphin-emu/dolphin/blob/master/Source/Core/Core/PowerPC/JitCommon/JitCache.h#L116) is the dispatch table and its invalidation bookkeeping.
- [UCodeFactory, L134](https://github.com/dolphin-emu/dolphin/blob/master/Source/Core/Core/HW/DSPHLE/UCodes/UCodes.cpp#L134) switches on microcode CRCs, annotated with games.
- [OpcodeDecoder::Run, L267](https://github.com/dolphin-emu/dolphin/blob/master/Source/Core/VideoCommon/OpcodeDecoding.h#L267) walks the GPU byte stream and charges cycles per command.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/dolphin-emu/dolphin-emu-dolphin-emu-architecture.svg" alt="Dolphin detail diagram: BS2 emulation and the apploader, Jit64 and JitArm64 code space with the block cache, the fastmem arena, Starlet IOS devices, DSP HLE microcodes beside the LLE core, GX decoding into shader UIDs, and the save state layout" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>The boot fakes a console, the recompilers need its memory map to already exist, and both audio engines share one mailbox register.</em></p>

## Faking the BS2: the registers Dolphin writes before your disc runs

On hardware a GameCube starts with a boot ROM at `0xFFF00000` that loads a second-stage loader, the BS2, off the disc. Dolphin has neither. `CBoot::EmulatedBS2_GC` announces itself with `INFO_LOG_FMT(BOOT, "Faking GC BS2...")` and writes exactly the state that loader would have produced.

The first writes look arbitrary. Datel discs enable dual-texture coordinate transformation but never initialise the post matrices, and because all of XF memory starts zeroed, everything samples coordinate (0, 0) and textures vanish. So three entries are set to identity by hand — `xfmem.postMatrices[0x3d * 4 + 0]`, `[0x3e * 4 + 1]`, `[0x3f * 4 + 2]` — then the range is flushed and invalidated.

The register file is primed from a real console, split by region. The stack pointer becomes `0x81566550` on NTSC and `0x815edca8` on PAL; the small data area 2 base becomes `0x81465cc0` or `0x814b5b20`; the small data area base becomes `0x81465320` or `0x814b4fc0`, a comment crediting Luigi's Mansion's apploader.

`CBoot::EmulatedBS2_Wii` at line 541 is a different job: it reads the TMD, writes `0xc1`, `0xff` and `0x01` into the state flags, copies the data partition type and offset to `0x3194` and `0x3198`, and boots whatever IOS title the TMD names. Then it plants `0x4c000064` — `rfi` — at the DSI, FPU and syscall vectors so an unexpected exception returns instead of triple-faulting, sets the stack pointer to `0x816ffff0`, and gives direct-boot homebrew `0x8004d4bc` plus a hardcoded default to IOS58 because there is no TMD to ask.

Both paths end in `RunApploader`, which matters: booting a disc depends on the JIT working before any game-specific behaviour exists.

## Jit64 and JitArm64: two code spaces and one huge dispatch table

`Jit64Constants.h` is twenty-three lines and settles the backend's register discipline. `RMEM` is pinned to RBX and points at the base of emulated memory, so a guest load is one base-plus-offset access. `RPPCSTATE` is RBP but biased by `0x80`, so the common fields sit inside a signed one-byte displacement and the encoder emits shorter instructions.

`Jit64::Init` allocates `CODE_SIZE`, `1024 * 1024 * 128`, then carves four child regions from it: assembler routines, trampolines, farcode and the constant pool. Trampolines are 8 MiB normally and 32 MiB under memory checking; farcode is 64 MiB normally and 128 MiB under memory checking. `JitArm64` inverts the ratios — `NEAR_CODE_SIZE` and `FAR_CODE_SIZE` both at 64 MiB, `TOTAL_CODE_SIZE` at 256 MiB — because Jit64 postpones emitting farcode until it is needed, while JitArm64 always emits a slow-path copy for every load and store.

The dispatch table's fast path is an array of block pointers indexed by address and translation bits, created only on 64-bit hosts with the large entry points map enabled, and sized by `FAST_BLOCK_MAP_SIZE`: `0x10'0000'0000`, one tebibyte, because covering every four-byte-aligned guest word under every translation mode needs two to the power of thirty-six pointers. The companion is `valid_block`, a lazily allocated bit set of two to the power of twenty-seven bits at 32-byte granularity, answering in one read whether an instruction cache invalidation could matter.

A `JitBlock` records how the work was done rather than what it produced: near and far range pointers, a `normalEntry`, feature flags, effective and physical addresses, a `RangeSet` of occupied addresses, and `LinkData` records holding each exit jump's address for block linking.

## From a PowerPC page to a host pointer: 14 GiB of reserved address space

The most consequential structure in Dolphin is a comment in `Memmap.cpp` at line 211:

```
// 2 GiB guard
// 4 GiB view for disabled address translation
// 2 GiB guard
// 4 GiB view for enabled address translation
// 2 GiB guard
```

`ppc_view_size` is `0x1'0000'0000`, `guard_size` is `0x8000'0000`, and `memory_size` is two views plus three guards: fourteen gibibytes reserved by `MemoryManager::InitFastmemArena`. If the reservation fails, Dolphin prints `Memory::InitFastmemArena(): Failed finding a memory base.` and gives up on fast access.

The payoff is two lines. `m_physical_base` is the arena plus one guard; `m_logical_base` is the arena plus one view and two guards. Both views are four gibibytes wide and a PowerPC address is 32 bits, so a guest address plus a view base cannot wrap into the neighbouring region — it lands in a guard page, and the host's page fault becomes the emulator's memory error. That is what lets the recompiler emit a plain load instead of a call into a translation routine.

Inside the views sit the real memories, sized in `Memmap.h`: `MEM1_BASE_ADDR` at `0x80000000` with `MEM1_SIZE_RETAIL` of `0x01800000`, the GameCube's entire twenty-four mebibytes, and `MEM2_BASE_ADDR` at `0x90000000` with `MEM2_SIZE_RETAIL` of `0x04000000`, the Wii's extra sixty-four.

`MemoryManager::UpdateDBATMappings` walks the BAT table after every change and rebuilds host mappings, and `MemoryManager::GetPointerForRange` validates a guest range and returns a host pointer. The GPU decoder calls that before reading a display list, which is why a corrupt command stream produces a logged error instead of a host crash.

## Why DSP HLE is a switch over microcode CRCs

The audio unit is the clearest case of emulating a device by reimplementing its software. The DSP runs microcodes the CPU cannot read; it loads one into instruction RAM and talks to it through a single 32-bit mailbox, which `DSPHLE::SendMailToDSP` receives and forwards to whichever microcode object is instantiated.

The choice compares the CRC of the loaded program against a table. `DSPHLE::SetUCode` clears pending mail and calls `UCodeFactory`, a `switch` on that CRC with the retail evidence written into the comments. `0x3ad3b7ac` is Naruto 3 and Paper Mario: The Thousand Year Door. `0x86840740` is Zelda: The Wind Waker US; `0xfa450138` is Wii Sports PAL. `0x00000000`, spelled `UCODE_ROM`, selects the boot loader itself.

`DSP_UpdateRate` returns the system timer's ticks per second divided by a thousand; its comment admits AX really uses a three millisecond frame on Wii and five on GameCube, but the scheduler calls the reimplementation every millisecond to be safe.

`ProcessPBList` declares `constexpr u32 spms = 32`, samples per millisecond, noting that AX always processes at 32 kHz whatever rate is configured, then runs five iterations of `ProcessVoice` per parameter block. That five is not arbitrary: the block header in `AXStructs.h` carries `u16 num_updates[5]` for GameCube and `u16 num_updates[3]` for Wii, where the comment explains that frames are only three milliseconds long.

`DSPCore::RunCycles` dispatches to a recompiler when one exists and otherwise loops over an interpreter; the handoff casts the cycle count to `u16`, so a budget above 65535 is truncated. That recompiler keeps a small world: two mebibytes of compiled code, a compile window of 250, and an idle skip of `0x1000` cycles.

## The GX byte stream: what each opcode costs in cycles

Nothing in Dolphin is more order-dependent than the graphics command stream. `OpcodeDecoder::Run` is a template on a boolean separating two passes over the same bytes: a preview pass that only tracks register state, and the real pass that also submits work.

A transform-unit load costs `18 + 6 * count`, a fixed eighteen ticks plus six per register. A command-processor or rasteriser register write costs twelve. A no-op costs six per command. A primitive costs `num_vertices * 4 * 3 + 6`, because the hardware spends four GPU ticks per vertex and the CPU clock runs three times the GPU clock, plus six to issue. An unrecognised byte costs one tick and goes to `CommandProcessorManager::HandleUnknownOpcode`, which logs and continues, so a stray byte degrades the frame instead of aborting the boot.

Second-order effects are tracked with dirty flags: a vertex-described change sets `g_main_vat_dirty` to all-true, a base-pointer change sets `g_bases_dirty`, and either sets `g_needs_cp_xf_consistency_check`, which the shader cache reads to detect a stale vertex layout.

From there the stream becomes shader text. `GetVertexShaderUid` packs only the transform-unit bits that change generated code into a comparable structure, and `GenerateVertexShaderCode` emits GLSL, HLSL or Metal shading language for one UID, taking the API as a parameter. The rasteriser side has sixteen TEV stages — `BPMemory.h` annotates `BPMEM_TEV_COLOR_ENV` as `0xC0 + (2 * 16)` — and `GeneratePixelShaderCode` turns that state into combiner arithmetic. Compilation is wrapped by the backend, for example `ProgramShaderCache::CompileSingleShader`.

That split between what the guest asked for and what the host can execute repeats elsewhere: [Godot](/godot/) defers drawing into a buffered command list, [VLC](/vlc/) separates container parsing from decode, and [LÖVE](/love2d/) hides an identical backend choice behind `love.graphics`.

## Honest Limits

High-level DSP emulation is a reimplementation, not a simulation. A microcode whose CRC is not in the table falls through to a generic path or produces no sound, and AX reproduces the audible result of the chain, not the instruction-level behaviour behind it.

The two audio engines are not interchangeable at runtime. A state saved under one refuses to load under the other, and the same holds across Wii and GameCube mode and any change of MEM1 or MEM2 size.

Fast memory access is a host facility, not a guarantee. It needs a fourteen-gibibyte reservation and is unavailable on some platforms; without it every guest access goes through a checked helper — correct, and slower.

Save states are versioned forward only. `STATE_VERSION` is 195 at this commit and the compatibility table in `State.cpp` stops at version 42, since later versions store the exact version string. Below 17 the header size changed and the file cannot be decompressed.

The block map has a ceiling: the fast dispatch table is a fixed reservation and the fallback a masked array of `0x10000` entries, so a workload that keeps generating blocks will thrash, which block linking mitigates but does not remove.

And the boot path is a curated imitation: it writes the registers, stub vectors and matrices that known titles needed, which is why the comments name games. A title depending on boot ROM behaviour nobody has hit yet will still find a gap.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "Dolphin Emulator internals: JIT recompilers, DSP engines and the GX stream",
  "description": "A Dolphin source tour: how the GameCube and Wii JIT builds PowerPC blocks, why DSP HLE keys on microcode CRCs, and what each GX opcode costs.",
  "datePublished": "2027-01-01",
  "dateModified": "2027-01-01",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "url": "https://pyshine.com/"},
  "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/dolphin-emu/"},
  "about": {"@type": "SoftwareApplication", "name": "Dolphin", "applicationCategory": "Emulator", "operatingSystem": "Windows, Linux, macOS, Android"},
  "keywords": "Dolphin emulator source code, Jit64, JitArm64, JitBlock, DSP HLE, DSP LLE, AX ucode, Starlet IOS, GX command stream, save states"
}
</script>
