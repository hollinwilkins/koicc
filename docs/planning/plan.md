# Koi Plan

**Last updated:** 2026-12-22
**Status:** M1–M26 are planned and built, and the final Mac cleanup is done (the full suites, ANGLE, I22.2 and the list of unsupported features are in the execution report). M27 (optional WebGPU) is built; M28 (builds without koicc) is built; M29 (runtime shader hooks) is built; M30 (an OpenGL ES 3.0 and WebGL 2 backend) is built (with its Metal and ANGLE runs on the Mac); M31 (a Direct3D 12 backend, developed on Linux) is built; M32 (a Direct3D 11 backend, developed on Linux) is planned; M33 (the release) is not planned yet. Execution decisions are in the [execution report](execution-report.md).

This plan describes how Koi (formerly C/WebGPU Unified Architecture, CWUA) will be built, milestone by milestone, and the design decisions behind it. It draws on the research documents in [`docs/research/`](../research/), listed in [Appendix A](#appendix-a-research-documents).

## Contents

- [Introduction](#introduction)
  - [What Koi is](#what-koi-is)
  - [Goals and non-goals](#goals-and-non-goals)
  - [Terms](#terms)
  - [How to read this plan](#how-to-read-this-plan)
- [Phases](#phases)
  - [M1: Toolchain foundation](#m1-toolchain-foundation)
  - [M2: Runtime core](#m2-runtime-core)
  - [M3: wasm parity](#m3-wasm-parity)
  - [M4: Device language](#m4-device-language)
  - [M5: Pointers, bytes and atomics](#m5-pointers-bytes-and-atomics)
  - [M6: Device math library](#m6-device-math-library)
  - [M7: Graphics](#m7-graphics)
  - [M8: Browser validation](#m8-browser-validation)
  - [M9: Fixes](#m9-fixes)
  - [M10: `void *` arena buffers](#m10-void--arena-buffers)
  - [M11: CPU runtime](#m11-cpu-runtime)
  - [M12: Device `printf` and `assert`](#m12-device-printf-and-assert)
  - [M13: Link-time checks across files](#m13-link-time-checks-across-files)
  - [M14: Inline WGSL](#m14-inline-wgsl)
  - [M15: SIMD vector math on the host](#m15-simd-vector-math-on-the-host)
  - [M16: Single-header koi.h](#m16-single-header-koih)
  - [M17: Raw WebGPU textures and samplers](#m17-raw-webgpu-textures-and-samplers)
  - [M18: Command encoders and render passes on the thread](#m18-command-encoders-and-render-passes-on-the-thread)
  - [M19: Rename to Koi](#m19-rename-to-koi)
  - [M20: Device pointer type](#m20-device-pointer-type)
  - [M21: macOS](#m21-macos)
  - [M22: Native WebGPU features](#m22-native-webgpu-features)
  - [M23: Vulkan backend](#m23-vulkan-backend)
  - [M24: Metal backend](#m24-metal-backend)
  - [M25: OpenGL ES 2.0 backend](#m25-opengl-es-20-backend)
  - [M26: Unified API](#m26-unified-api)
  - [M27: Optional WebGPU](#m27-optional-webgpu)
  - [M28: Builds without koicc](#m28-builds-without-koicc)
  - [M29: Runtime shader hooks](#m29-runtime-shader-hooks)
  - [M30: OpenGL ES 3.0 and WebGL 2 backend](#m30-opengl-es-30-and-webgl-2-backend)
  - [M31: Direct3D 12 backend](#m31-direct3d-12-backend)
  - [M32: Direct3D 11 backend](#m32-direct3d-11-backend)
  - [M33: Release packaging and public documentation](#m33-release-packaging-and-public-documentation)
- [Design](#design)
  - [Toolchain](#toolchain)
    - [Components](#components)
    - [Compile pipeline](#compile-pipeline)
    - [Attributes and the plugin-free host pass](#attributes-and-the-plugin-free-host-pass)
    - [Launch macro](#launch-macro)
    - [Device linking](#device-linking)
    - [WGSL naming](#wgsl-naming)
    - [LLVM pin and distribution](#llvm-pin-and-distribution)
    - [Repository layout](#repository-layout)
    - [Build, tests and CI](#build-tests-and-ci)
  - [Runtime](#runtime)
    - [API sketch](#api-sketch)
    - [Contexts and threads](#contexts-and-threads)
    - [Device pointers](#device-pointers)
    - [Launch path](#launch-path)
    - [Binding model and aliasing](#binding-model-and-aliasing)
    - [Argument block](#argument-block)
    - [Synchronization, async and errors](#synchronization-async-and-errors)
  - [wasm](#wasm)
    - [Host compiler integration](#host-compiler-integration)
    - [Blocking on wasm](#blocking-on-wasm)
    - [Frame loops](#frame-loops)
  - [Device language](#device-language)
    - [Types](#types)
    - [Vector and matrix types](#vector-and-matrix-types)
    - [Half precision](#half-precision)
    - [Expressions and control flow](#expressions-and-control-flow)
    - [Globals, workgroup memory and built-ins](#globals-workgroup-memory-and-built-ins)
    - [Struct layout](#struct-layout)
    - [Validation and diagnostics](#validation-and-diagnostics)
  - [Pointers, bytes and atomics](#pointers-bytes-and-atomics)
    - [Pointer model](#pointer-model)
    - [Byte and 16-bit data](#byte-and-16-bit-data)
    - [Atomics](#atomics)
  - [Math library](#math-library)
  - [Graphics](#graphics)
    - [Shaders and varyings](#shaders-and-varyings)
    - [Vertex input](#vertex-input)
    - [Draw calls](#draw-calls)
    - [Pipelines and render state](#pipelines-and-render-state)
    - [Render passes](#render-passes)
    - [Textures and samplers](#textures-and-samplers)
    - [Graphics bindings](#graphics-bindings)
  - [Browser validation](#browser-validation)
- [Appendix A: Research documents](#appendix-a-research-documents)
- [Appendix B: Measured limits and costs](#appendix-b-measured-limits-and-costs)
- [Appendix C: Spike artifacts](#appendix-c-spike-artifacts)

---

## Introduction

### What Koi is

Koi is a programming model and toolchain for C programs that run partly on the CPU and partly on the GPU, modeled on NVIDIA's CUDA. A single C11 source file holds both kinds of code:

- **Host code** is ordinary C that runs on the CPU.
- **Device code** runs on the GPU. Functions are marked `__device__` (callable from GPU code), `__host__ __device__` (compiled for both), or `__compute__` (a kernel launched from the host). `__vertex__` and `__fragment__` mark shaders, drawn from the host ([Graphics](#graphics)).

The GPU side targets **WebGPU**, a portable GPU API available natively through Google's **Dawn** library and in web browsers. Device code is translated to **WGSL**, WebGPU's shading language. One program builds for native Linux and macOS and, through Emscripten, for WebAssembly in the browser. From [M23](#m23-vulkan-backend), Vulkan, Metal and OpenGL ES 2.0 backends join WebGPU, chosen when the program is compiled.

A minimal program:

```c
#include <koi.h>

__compute__ koi_workgroup_size(64, 1, 1)
void saxpy(float *y, const float *x, float a, int n) {
  int i = koi_global_id.x;
  if (i < n) y[i] = a * x[i] + y[i];
}

int main(void) {
  koi_init_default();
  float *d_x = koi_malloc(n * sizeof(float)), *d_y = koi_malloc(n * sizeof(float));
  /* … copy inputs to the device … */
  koi_launch(saxpy, koi_dim3_make(n / 64, 1, 1), d_y, d_x, 2.0f, n);
  /* … copy d_y back to the host … */
}
```

### Goals and non-goals

**Goals**

- **A drop-in for `cc`.** `CC=koicc make` builds real projects, including multi-file projects and static libraries. (User)
- **Native and web from one source.** Native builds use Dawn; web builds use Emscripten and wasm. (User)
- **CUDA-like semantics.** Memory is allocated separately on the GPU and copied explicitly. Launches are asynchronous and device → host copies block, as in CUDA. An async API is available for power users. (User)
- **No surprises.** Anything in device code that WebGPU can't do the same way C does is a compile error with a C source location, not a silent change in behavior. (User, a theme across several decisions)
- **An eventual public release** with documentation, under the MIT license (zlib until 2026-12-27). (User)

**Non-goals for now**

- Full C in device code. Recursion, function pointers, `double`, 64-bit integers, `goto`, mutable globals, and pointers whose target buffer depends on runtime conditions are rejected. (User) Vulkan and Metal lift several of these ([M23](#m23-vulkan-backend), [M24](#m24-metal-backend)); recursion, function pointers, `goto` and mutable globals stay rejected everywhere.
- Bit-identical results between CPU and GPU. "Consistent" means the same documented semantics and error bounds. (User)
- A `void *` arena memory model. That is [M10](#m10-void--arena-buffers).

### Terms

| Term | Meaning |
|---|---|
| Host / device | The CPU side and the GPU side of a Koi program |
| Kernel | A `__compute__` function, launched from host code over a grid of workgroups |
| Workgroup | A group of GPU invocations that run together and can share `__workgroup__` memory. Its size is fixed per kernel by `koi_workgroup_size(x, y, z)`. |
| WGSL | WebGPU Shading Language, the output of Koi's device compiler |
| Dawn | Google's WebGPU implementation. Native Koi links it. **emdawnwebgpu** is Dawn's binding of the same C API for Emscripten. |
| Tint | Dawn's WGSL compiler and validator |
| Device pass | Koi's extra compile of each source file with Clang plus the Koi plugin. It reports Koi errors and emits WGSL. |
| Host pass | The normal compile of the same source file with the user's own C compiler |
| Device linking | Assembling a kernel's WGSL module from fragments contributed by different object files |
| JSPI, Asyncify | Two ways to let synchronous wasm code wait on asynchronous browser APIs: JSPI is built into the engine; Asyncify is a compile-time transform |
| ULP | "Unit in the last place", the spacing between adjacent floats; used for accuracy bounds |

### How to read this plan

Each decision is marked with **where it came from**:

| Mark | Meaning |
|---|---|
| (User) | Decided by the user |
| (Claude → User) | Proposed by Claude, agreed by the user |
| (Claude) | Proposed by Claude, not yet confirmed |
| (Spike) | Seen working in a research prototype. **Not decided**; it records what was tried. |

Items that aren't decided carry a **status**:

| Status | Meaning |
|---|---|
| Assumed | A working assumption we may revisit |
| Tentative | A proposal waiting for confirmation |
| Open | Undecided; listed as an open question |

Open questions are numbered by phase (`Q1.1` is M1's first question). Investigations (things to test or measure during a milestone) are numbered the same way (`I1.1`).

---

## Phases

![Milestones M1 to M33 in order](diagrams/phases.svg)

The milestones run in order (Claude → User). M9 fixes the small problems found so far (User: first). M10–M13 and M33 (the release) are the former backlog, in the order agreed (User); M14–M26 were added after (User: before the release). M22–M26 add backends beside WebGPU: native Dawn features, then Vulkan, Metal and OpenGL ES 2.0, each with its own API, and last a unified API over them (User). M27 makes WebGPU optional like the others (User). M28 lets a Koi library or program be built with any C compiler from generated sources (User). M29 lets a program's users plug their own shader code into its kernels and shaders at run time (User: before the release). M30 adds OpenGL ES 3.0 and WebGL 2 beside OpenGL ES 2.0 (Claude → User: before the release, from koivg's request). M31 adds Direct3D 12, built and tested on Linux through vkd3d-proton until a Windows milestone ports Koi to Windows (User: before the release). M32 adds Direct3D 11 the same way, through DXVK on Linux, for programs that draw on the program's D3D11 device, as Unity on Windows does by default (User, from koivg's request). wasm comes third so every later milestone is built and tested on both native and wasm from the start. Each milestone ends with something that runs. Execution happens one milestone at a time (User).

### M1: Toolchain foundation

**Goal:** a real `koicc` that builds multi-file Koi programs on native Linux, with CI.

**Scope**

- Repository layout and CMake build ([Repository layout](#repository-layout)). Pinned toolchain dependencies: LLVM 21.1.8 and a Dawn release ([LLVM pin and distribution](#llvm-pin-and-distribution)).
- `koi-device` in C++ (User), built two ways: as a Clang plugin for development and as a standalone binary for releases (Claude → User).
- `koicc` in C++ (User), with full `cc` flag handling ([Compile pipeline](#compile-pipeline)).
- The host pass, stub generation, object merge and link step.
- A minimal WGSL emitter, about the level of the R1 spike: scalars, structs, loops, kernel pointer parameters, calls between device functions.
- A minimal runtime, just enough to run a kernel and read results (registry, device link, launch, blocking readback). M2 builds the real runtime.
- Test harness and Gitea Actions CI ([Build, tests and CI](#build-tests-and-ci)).
- MIT `LICENSE` file (zlib until 2026-12-27), plus third-party notices for Dawn and LLVM (User).

**Done when**

- `CC=koicc make` builds a sample project with several source files and a static library holding device functions;
- the kernel runs correctly on native Dawn;
- CI runs the test suite on every push.

**Depends on:** nothing.

**CI runner** (User: `claude` was made a repo admin to set this up): a host-mode Gitea `act_runner` on this machine, so CI can use both lavapipe and the RTX 2080 ([Build, tests and CI](#build-tests-and-ci)).

**Investigations**

| ID | Investigation |
|---|---|
| I1.1 | Does a plugin built from the LLVM 21.1.8 release headers load into a distro `clang-21` package (R1-F8)? This decides what the development setup looks like. |
| I1.2 | ~~Build the standalone `koi-device` with Clang statically linked; measure its size and confirm it needs no system LLVM.~~ **Done:** 45 MB (39 MB stripped), no LLVM shared libraries. The release libraries are LTO bitcode, so the build uses the pinned Clang and lld ([execution report](execution-report.md#m1-toolchain-foundation)). |
| I1.3 | ~~Run Dawn on lavapipe in headless CI.~~ **Done 2026-12-09:** a smoke-test job on the runner saw both the RTX 2080 and lavapipe (`VK_ICD_FILENAMES=…/lvp_icd.json`) through Dawn. Test-suite speed on lavapipe: about 0.7 s per runtime test, 2 s for the suite with `ctest -j8`. |

### M2: Runtime core

**Goal:** the complete native runtime, `libkoi`, in C11 (User).

**Scope**

- Contexts: `koi_init_default`, and contexts created from a user's own `WGPUDevice`. One thread-local current context. ([Contexts and threads](#contexts-and-threads))
- Device pointers that crash on host dereference ([Device pointers](#device-pointers)).
- `koi_malloc`, `koi_free`, `koi_memcpy`, `koi_memset`.
- The launch path: binding model, alias variants, argument block, pipeline cache ([Launch path](#launch-path)).
- Device linking with templates for pointer-parameter specialization (needed by M5; built here) ([Device linking](#device-linking)).
- Async launches, blocking device → host copies, `koi_device_synchronize`, events, sticky errors ([Synchronization, async and errors](#synchronization-async-and-errors)).
- Limit checks with clear runtime errors: too many distinct buffers, a buffer too large to bind (User).
- Multi-threaded native use: test it, and support it if it works (User).

**Done when**

- a set of CUDA-style sample programs (vector add, reduction, matrix multiply, in-place updates with aliased arguments) runs correctly;
- every error path has a test.

**Depends on:** M1.

**Investigations**

| ID | Investigation |
|---|---|
| I2.1 | ~~Several host threads, each with its own context, and several threads sharing one context, on native Dawn.~~ **Done:** both work with one mutex per context (`tests/run/threads.c`, GPU and lavapipe). |
| I2.2 | ~~Pooling of staging buffers for readback, and reuse of bind groups: measure the gain over the R3 numbers.~~ **Done:** reusing staging buffers cut a 4 KiB copy-in, launch, copy-out round trip from 367 µs to 55 µs (RTX 2080). A queued launch costs 13 µs; bind group reuse was not pursued ([execution report](execution-report.md#m2-runtime-core)). |

### M3: wasm parity

**Goal:** everything from M1 and M2 works with Emscripten.

**Scope**

- emcc as host compiler, with the device pass taking its target and sysroot from `emcc --cflags` ([Host compiler integration](#host-compiler-integration)).
- emdawnwebgpu, from the same Dawn release as native.
- JSPI by default, Asyncify as an option (Claude → User) ([Blocking on wasm](#blocking-on-wasm)).
- Device pointers on wasm32.
- The C++ link requirement.
- A clear error when blocking under JSPI without a promising frame ([Frame loops](#frame-loops)).
- A test runner using node with Dawn's `webgpu` npm package in place of a browser (User: node is fine until [M8](#m8-browser-validation)).

**Done when:** the M1 and M2 test suites pass on native and on wasm, under both JSPI and Asyncify, in CI.

**Depends on:** M2.

**Investigations**

| ID | Investigation |
|---|---|
| I3.1 | ~~Node + `webgpu` npm on lavapipe in CI.~~ **Done:** works with `VK_DRIVER_FILES` pointing at lavapipe (tests `*.wasm-cpu`, `*.wasm-asyncify`). |
| I3.2 | ~~Is the Asyncify build fast enough for the test suite? Is `-sASYNCIFY_ONLY` tuning worth it?~~ **Done:** yes; about 10% slower and 50% larger than JSPI, so no tuning ([execution report](execution-report.md#m3-wasm-parity)). |

### M4: Device language

**Goal:** the full device-code translation from [R2](../research/r2-ast-to-wgsl.md), except pointers (M5), with complete diagnostics.

**Scope**

- Expression linearization, `switch`, constant folding, control-flow lowering, return-path handling ([Expressions and control flow](#expressions-and-control-flow)).
- Structs, with layout verified against the host and WGSL layout attributes emitted ([Struct layout](#struct-layout)).
- Koi vector and matrix types (User) ([Vector and matrix types](#vector-and-matrix-types)).
- f16 / `koi_f16` (User) ([Half precision](#half-precision)).
- Workgroup memory, barriers, all built-ins ([Globals, workgroup memory and built-ins](#globals-workgroup-memory-and-built-ins)).
- Build-time WGSL validation with Tint linked into `koi-device` (User), with errors mapped to C source lines ([Validation and diagnostics](#validation-and-diagnostics)).

**Done when:** a conformance suite of device programs (one per construct, plus a negative test for each rejected construct) passes on native and wasm.

**Depends on:** M3.

### M5: Pointers, bytes and atomics

**Goal:** the pointer model, sub-word data access and atomics.

**Scope**

- C pointers as (buffer, offset) pairs, with device functions specialized per buffer at device link ([Pointer model](#pointer-model)).
- Pointer locals and pointer arithmetic.
- Byte and 16-bit loads, packed stores, and errors for plain sub-word stores (User) ([Byte and 16-bit data](#byte-and-16-bit-data)).
- `<stdatomic.h>` mapping, including atomic sub-word stores (User) ([Atomics](#atomics)).

**Done when:**
- pointer-heavy kernels (stencils, scans, in-place algorithms through helper functions) and atomic kernels (histograms, counters) pass on both platforms;
- every rejected pointer form gives a clear error.

**Depends on:** M4.

### M6: Device math library

**Goal:** `<koi/math.h>`, with the same documented semantics and bounds on CPU and GPU.

**Scope:** the accurate functions, the `koi_fast_*` variants, errors for disallowed `<math.h>` calls in device code, and a suite that measures ULP error on the CPU and the GPU ([Math library](#math-library)).

M21 removed the accurate functions (User); see [Math library](#math-library).

**Done when:** measured bounds meet the targets (User) on the CPU and on the available GPUs (RTX 2080 and lavapipe), on native and wasm.

**Depends on:** M4. It can run in parallel with M5 if useful.

**Investigations**

| ID | Investigation |
|---|---|
| I6.1 | Do GPU driver compilers reassociate Koi's polynomial and range-reduction code enough to break the bounds? Measure on NVIDIA and lavapipe now, and on more vendors in M8. Result: they do (fixed by the opaque zero); in M8 the bounds held in Chrome and Firefox on the RTX 2080, a second compiler stack (Naga). No other vendors are available. |

### M7: Graphics

**Goal:** vertex and fragment shaders written in Koi C, drawn into textures from host C, with textures and samplers usable from kernels too.

**Scope:** `__vertex__` and `__fragment__` functions; varyings; hardware vertex attributes and vertex pulling; `koiw_draw` with implicit, cached pipelines and the full WebGPU render state; render passes that Koi begins or that wrap the program's own encoder; every WebGPU texture format; textures, storage textures and samplers as parameters of kernels and shaders; `koi_wait_frame()` ([Graphics](#graphics)). Windowing and presentation stay with the program (Claude → User).

**Done when:** offscreen renders read back correctly on the RTX 2080, lavapipe and the three wasm configurations, covering attributes, instancing, indices, depth, stencil, multisampling, blending, several targets and textures in kernels (Claude → User: offscreen render and readback, no windowed tests).

**Depends on:** M5.

### M8: Browser validation

**Goal:** confirm the wasm build in real browsers (User: a separate milestone after graphics).

**Scope:**
- Run the test suite and samples in Chrome and Firefox, current stable only, automatically and on real GPUs (User).
- Safari is not tested: there is no macOS CI runner (User).
- Measure math bounds on each browser's GPU stack (I6.1).
- Document what doesn't work.

**When the tests run:** on pull requests labeled `gfx` (User), on the Linux CI machine with the RTX 2080.

**Done when:** both browsers pass, or remaining gaps are documented with workarounds.

**Depends on:** M7.

### M9: Fixes

**Goal:** fix the small problems found during M1–M8 before new features (User: the first order of business).

**Scope** (Claude, tentative)

- **`koi-device` crash after "type '<dependent type>' is not supported".** Invalid input such as calling `koi_global_id()` like a function reports that error, then crashes. It must report a clear error about the misuse and exit cleanly. Add the case to `tests/errors/`.
- **The Asyncify stack size.** Emscripten's default of 4 KiB of unwound stack overflowed in the Unity tests and traps with `unreachable`. User programs with deep call stacks under a blocking call can hit the same trap. `koicc` links Asyncify programs with a larger default that a program's own `-sASYNCIFY_STACK_SIZE` overrides, and the size is documented.
- **Split the test files into Unity cases.** Each `tests/run/*.c` file is one large test. Splitting them at their commented sections gives failures that name what broke, and finer shards.
- **The thread-teardown driver race.** The process-wide teardown lock added in M6 (a fix for a hang inside the NVIDIA 620.x driver) doesn't stop a program's own threads from exiting during teardown, so a narrower form of the race may remain. Try to reproduce it on the current NVIDIA driver; fix it if it reproduces, or record that it doesn't.

**Done when:** each item is fixed with a test that covers it, or, for the driver race, the result of the attempt is recorded.

**Depends on:** M8.

### M10: `void *` arena buffers

**Goal:** untyped device buffers ("arenas") that hold data of any type and pointers between it (User: a research project, and its own milestone).

**Scope**

- **An arena is an ordinary buffer** (User): it comes from `koi_malloc` like any other, with the same size limits, and a program can have as many as it likes. Buffers have no type when allocated; a kernel decides how it binds one. A kernel parameter that is an arena binds its buffer as `array<u32>`, and the generated code reads and writes typed values through it (unpacking and `bitcast`) instead of indexing a typed array.
- **Pointers inside an arena are byte offsets** (Claude, tentative). Within an arena: `void *`, casts between pointer types, `NULL` and null checks, pointer comparison and subtraction, pointers stored in structs and arrays (as offsets in the same arena), and `p = cond ? a : b`.
- **Each arena is its own binding** (Claude, tentative). WebGPU has no bindless buffers and no buffer addresses, so a pointer still can't move from one arena to another at run time: which arena a pointer is in is known at compile time, as for typed buffers ([Pointer model](#pointer-model)). The rule is lifted inside each arena.
- **Arena parameters** (Claude → User): a `void *` parameter is always an arena, and the `__arena__` qualifier makes a typed pointer one (`__arena__ Node *head`).
- **No atomics in arena data for now** (User).
- **Arena allocators** (User): `koi_arena_allocator` is a struct, with functions that allocate inside an arena from device code. It needs atomics and a binding of its own for its state (such as an atomic offset), apart from the arena's data, so it is a separate thing from the arena: a kernel that is only given an arena buffer doesn't need one. How an allocator is passed to a kernel is part of the research.
- **Research first**, written up as R7 before any code: the cost of untyped access against typed bindings, layouts for each type (packing, alignment, sub-word values), and how a kernel receives an arena allocator (its arena and its state binding).
- Typed buffers stay the default. Programs that don't use arenas pay nothing.

**Done when:** pointer-chasing kernels (linked lists and trees built and walked on the device, with nodes from an arena allocator) pass on native, wasm and both browsers, and the cost of arena access against typed buffers is measured and documented.

**Depends on:** M9.

**Investigations**

| ID | Investigation |
|---|---|
| I10.1 | The cost of untyped `u32` access (unpacking, `bitcast`, extra bounds) against typed bindings on the RTX 2080, lavapipe and in browsers. |

### M11: CPU runtime

**Goal:** run compiled compute kernels on the CPU, through the same API, chosen at run time (User). It is a runtime for the compiled C functions, not an emulator (User).

**Scope**

- **A CPU context** (User: chosen at run time). The program picks it when it creates a context, through a `koi_init` option or `KOI_ADAPTER=host` (Claude → User; `cpu` already means lavapipe), and can hold a CPU context and a GPU context at once: compute kernels run on the CPU while graphics run on a real GPU context (User). Its device memory is host memory, so data moves to a GPU context with ordinary copies.
- **Compute only** (User): kernels, not vertex or fragment shaders. `koiw_draw` on a CPU context returns `KOI_ERROR_UNSUPPORTED`.
- **Kernels run as compiled C** (Claude, tentative): device bodies are already compiled into the host binary, and built-ins such as `koi_global_id` already exist on the host as `_Thread_local` variables ([Attributes and the plugin-free host pass](#attributes-and-the-plugin-free-host-pass)). A launch sets the built-ins and calls the kernel's host body once per invocation. Kernels can be stepped in an ordinary debugger.
- **Workgroups run in parallel on a thread pool natively** (User), and one at a time on wasm.
- **Barriers run on `ucontext` fibers** (User): each invocation of a workgroup that calls `koi_barrier()` runs on its own fiber, switching at each barrier. Workgroup memory is per workgroup.
- **Native and wasm** (User). wasm has no `ucontext`, so fibers there use Emscripten's fibers under Asyncify, and under JSPI one suspended call per invocation (I11.1).
- The device pass still runs and still rejects everything it rejects today, so kernels for the CPU are also valid GPU code. The math library computes the same documented functions on the CPU, within the same bounds ([Math library](#math-library)).

**Done when:** the compute tests in the runtime suite pass on a CPU context natively and on wasm (node and both browsers), a program uses a CPU context and a GPU context together, and a kernel can be stepped in gdb.

**Depends on:** M9. If M10 is done first, arenas work on CPU contexts too.

**Investigations**

| ID | Investigation |
|---|---|
| I11.1 | Fibers on wasm: Emscripten fibers under Asyncify, and one JSPI-suspended call per invocation under JSPI. What does a barrier cost in each? |

### M12: Device `printf` and `assert`

**Goal:** `printf` and `assert` in kernels and shaders, printed by the host (Claude).

**Scope** (Claude, tentative)

- A ring buffer, bound to every module that uses it. Device `printf` appends its format string's id and its arguments atomically. The host drains the buffer at sync points (`koi_device_synchronize`, blocking copies, event waits) and formats each record with the host's `printf`.
- Format strings are checked at compile time and moved to the host, so only ids and values reach the GPU. Allowed conversions follow the device types: `%d %i %u %x %X %o %c %f %e %g %a %p`, with widths and precisions; `%s` only with string literals.
- `assert(cond)` records the file, line, condition and invocation ids, and the next sync returns a new `KOI_ERROR_DEVICE_ASSERT` naming them. The kernel keeps running, since WGSL can't abort a dispatch. `NDEBUG` removes asserts, as on the host.
- When the buffer is full, later records are dropped, and the runtime reports how many.
- The buffer is 1 MiB by default, changeable with `koi_set_printf_buffer_size` (Claude → User).
- A failed assert blocks later launches until the error is read, like CUDA's sticky errors (User).
- Output appears in the order it was written, which can vary between runs, as in CUDA (User).

**Done when:** `printf` with every allowed conversion and `assert` work in kernels, vertex and fragment shaders, on native, wasm and both browsers, and a full buffer reports its dropped records.

**Depends on:** M9. If M11 is done first, `printf` and `assert` on a CPU context print directly.

### M13: Link-time checks across files

**Goal:** report problems that span files when the program links, instead of at first launch (R1-F5).

**Scope** (Claude, tentative)

- Each object records its device functions and their calls in a note section next to its WGSL fragments.
- At link, `koicc` reads the notes from every object and static-library member the linker uses, learning which members those are from a linker map file (User), and reports:
  - recursion across files;
  - conflicting definitions of the same device function, struct or constant;
  - calls to device functions that no object defines;
  - vertex and fragment shaders used together whose varyings don't match.
- Each error names both source locations. The runtime keeps its checks for programs linked without `koicc`.

**Done when:** each case above gives a link error with both locations on native and wasm, and programs that link today still link.

**Depends on:** M9.

### M14: Inline WGSL

**Goal:** write device code directly in WGSL where C can't express it, inline in a function body or from a `.wgsl` file, with the function's arguments bound to chosen groups and bindings (User).

**Scope**

- **Inline WGSL is a statement** (User), like inline assembly in C: `koiw_wgsl("...");` can sit among the C statements of any device function, kernel or shader body, and its text is copied into the generated WGSL at that point.
- **C names are written with a `$` prefix** (User): `$x` in the WGSL text means the C parameter or local `x`, and Koi replaces it with the generated name (`v_x`). Inline WGSL sees values (scalars, vectors, structs); pointer and texture arguments are reachable only through explicit bindings (Claude → User).
- **A `.wgsl` file as a function's body** (User): a declaration names a `.wgsl` file instead of giving a C body. The file holds the body, plus optional module-scope helpers (functions, structs, constants) under unique names, so they can't collide with generated code (Claude → User). `koicc` finds the file like an `#include` and lists it in dependency files, so `make` rebuilds when it changes.
- **Every argument of a function with a `.wgsl` body is bound by hand** (User), with a macro on each parameter, for example `koiw_binding(1, 0) const float *in`. That includes scalar and struct arguments, which are bound as `var<uniform>` at their binding; the runtime assigns no bindings for such a function.
- **C kernels can use explicit bindings too** (Claude → User), with the same macro, for example to share bind groups with the program's own pipelines. Parameters without one are bound by the runtime as today ([Binding model and aliasing](#binding-model-and-aliasing)).
- **Host side and the CPU runtime** (Claude → User): a function whose body is WGSL can have an optional C body, used by the CPU runtime (M11). Without one, launching it on a CPU context returns `KOI_ERROR_UNSUPPORTED`.
- The device pass checks what it can (the WGSL text parses, every `$name` exists), and Tint validates the module. Errors point into the C source or the `.wgsl` file, with its line numbers.
- Works for kernels and for vertex and fragment shaders, on native, wasm and both browsers.

**Done when:** kernels and shaders with inline WGSL statements, with `.wgsl` file bodies and with explicitly bound arguments pass on native, wasm and both browsers; and editing an imported `.wgsl` file rebuilds the object under `make`.

**Depends on:** M9.

### M15: SIMD vector math on the host

**Goal:** the vector and matrix types and functions of `<koi/vec.h>` (`koi_f32_4`, `koi_f32_4x4`, ...) use SIMD instructions in host code where the target has them, on x86, ARM and WebAssembly, with a scalar fallback everywhere else (User).

**Scope**

- **Same types, faster bodies** (Claude). The types keep their layouts, which match WGSL's, so structs still copy between host and device unchanged. Only the host-pass function bodies change. Device code is unaffected: there the functions are WGSL operators.
- **Instruction sets** (User: ARM, x86, WASM; Claude: which): SSE2 on x86-64, which every x86-64 CPU has, using SSE4.1 and SSSE3 instructions when the build enables them (`-msse4.1`, `-march=native`); NEON on AArch64; SIMD128 on WebAssembly (`-msimd128`). Each is used when the compiler targets it, with no runtime dispatch, since the functions are inline.
- **Scalar fallback** (User): plain C on other targets (32-bit ARM, RISC-V, ...), or everywhere when `KOI_NO_SIMD` is defined before including `koi.h`. `KOI_SIMD` names the instruction set in use, so programs and tests can tell.
- **Same results** (Claude). The SIMD and scalar versions give bit-identical results. Component-wise operations are single IEEE operations either way, `min`, `max` and `clamp` select exactly as the C conditionals do, and sums (dot products, lengths, matrix products) add in the same order. FMA is not used, since it rounds differently. The one remaining difference is the compiler's own contraction of the scalar code (`-ffp-contract`).
- **Covered:** float, int and uint vectors of 2, 3 and 4 components (arithmetic, `scale`, `neg`, `abs`, `dot`, `min`, `max`, `clamp`, `length`, `normalize`, `lerp`, `cross`) and the float matrices (`mul` with vectors and matrices, `transpose`). Constructors stay plain initializers, which compilers already turn into vector moves. Integer division stays scalar (no SIMD instruction). Half vectors use native f16 lanes with the Armv8.2 FP16 extension, and f32 lanes rounded to f16 after every operation with x86 F16C or plain AArch64 (exact, since f32 has enough bits). They stay scalar on WebAssembly and on x86 without F16C. The plain C rounds each intermediate half result too, so all paths agree with each other and with WGSL's per-operation f16 rounding.
- **Tests:** each operation over many inputs, compiled with and without SIMD into one program that compares the results bit for bit: natively for SSE2, SSE4.1 and AVX2 builds, for AArch64 under qemu-user, and for wasm with SIMD128 under node. The runtime tests run with SIMD on (natively by default, and with `-msimd128` for wasm and the browsers).

**Done when:** the comparison passes on x86 (SSE2 and SSE4.1), AArch64 and wasm SIMD128, and the existing tests pass with SIMD on.

**Depends on:** M9.

### M16: Single-header koi.h

**Goal:** all of Koi's C side in one STB-style file, `koi.h`, at the root of the repository (User).

**Scope**

- **Layout** (User): the definitions inside an `#ifndef KOI_H` include guard, then the implementation (the runtime) inside `#ifdef KOI_IMPLEMENTATION` and `#ifndef KOI_IMPLEMENTED`, outside the include guard.
- **What it holds** (Claude): the former `koi.h`, `koi/vec.h`, `koi/graphics.h`, `koi/math.h`, `koi/math_tables.h` and `koi/internal.h` as sections, followed by `runtime/*.c` and `rt.h`. The sub-headers are gone, with no compatibility stubs (User: nothing has been released).
- **`koicc` builds the implementation** (User). Programs never define `KOI_IMPLEMENTATION`, which differs from usual STB libraries, since `koicc` already drives every compile and link. At link time `koicc` compiles `koi.h` with `KOI_IMPLEMENTATION` and `_GNU_SOURCE` for the target, with the code-generation flags of the link command (`-O`, `-g`, `-fsanitize`, `-m`, target and sysroot), and links the object. `libkoi` is gone.
- **Cache** (Claude): the compiled runtime is cached in `$KOI_CACHE_DIR` (default `$XDG_CACHE_HOME/koi` or `~/.cache/koi`), keyed by a hash of `koi.h`, the compiler and the flags. A file lock makes parallel links compile it once.
- **Requirements** (User): C11 and the platform's system headers. The definitions compile cleanly for user code under `-std=c11 -Wall -Wextra` (they use GNU extensions such as `__typeof__` and `__VA_OPT__`, as before).
- **Generated sections** (Claude): `tools/gen-vec.py`, `tools/gen-graphics.py` and `tools/gen-math-tables.py` rewrite their marked regions of `koi.h` in place.
- **JSPI hook** (User): `koi_jspi.js` stays a separate file that `koicc` adds when linking for wasm. It is a link-time hook, not library code.
- **Tests:** the existing suite, which now builds through the single header, plus a header test: user code under `-std=c11 -Wall -Wextra -Werror` (Clang and gcc), the implementation compiling cleanly (natively and for wasm), and a file that includes `koi.h` twice with `KOI_IMPLEMENTATION`.

**Done when:** the repository has one header and no runtime sources, and every test passes through it.

**Depends on:** M15.

### M17: Raw WebGPU textures and samplers

**Goal:** kernels and shaders take WebGPU's own `WGPUTextureView` and `WGPUSampler`, which the program creates and owns, by default. A higher-level, opt-in texture API is built on top of those raw types (User).

**Scope**

- **Low-level API, the default** (User): raw WebGPU types everywhere.
  - A texture parameter is a `WGPUTextureView` and a sampler parameter is a `WGPUSampler`. An attribute on the parameter gives the WGSL type (User; spellings Claude → User):
    - `koi_texture_type(dim, sample)`. `dim` is `1d`, `2d`, `2d_array`, `cube`, `cube_array`, `3d` or `2d_ms`. `sample` is `f32`, `i32`, `u32` or `depth`.
    - `koi_storage_texture_type(dim, format)` or `koi_storage_texture_type(dim, format, access)`. Without `access`, it is inferred from the uses, as today (Claude).
    - `koi_sampler_type(filtering | nonfiltering | comparison)`. A sampler parameter without the attribute is a filtering sampler.
  - A `WGPUTextureView` parameter without `koi_texture_type` or `koi_storage_texture_type` is a compile error (Claude → User), since Koi can't guess a texture's dimension.
  - The program creates textures, views and samplers with WebGPU (`wgpuDeviceCreateTexture(koiw_context_get_device(koi_get_context()), …)`) and releases them. Destroying the context doesn't touch them. `koi_texture_wrap`, `koi_texture_get_texture` and the context's texture list go.
  - Copies take WebGPU's types: `koiw_memcpy_to_texture(const WGPUTexelCopyTextureInfo *dst, const WGPUExtent3D *size, const void *src, …)` and `koiw_memcpy_from_texture`. Koi still infers whether the pointer is host or device memory, and reads into host memory block, as with `koi_memcpy` (Claude).
  - Render-pass attachments take a `WGPUTextureView` with its format and sample count (User). The `texture` field of `koiw_color_attachment` goes.
- **Layouts without queries** (Claude). WebGPU can't report a view's format or dimension, or a sampler's type, so bind group layouts come from the shader:
  - Depth, signed and unsigned textures come from the parameter's type.
  - A float texture is filterable when the shader samples it, and unfilterable when it only loads from it or samples it only with a `nonfiltering` sampler.
  - The sampler's binding type comes from its attribute. A filtering slot also accepts a sampler that doesn't filter.
- **Errors for raw views** (Claude → User). Koi can't check a raw view against its parameter, so a mismatch is a WebGPU validation error, reported at the next synchronizing call. With `KOI_VALIDATE=1`, the runtime wraps bind-group creation in WebGPU error scopes and adds the kernel or shader and the parameter name to the message.
- **High-level API, opt-in** (User; shape Claude → User):
  - `koiw_texture` is a value struct with public raw handles: `typedef struct koiw_texture { WGPUTexture texture; WGPUTextureView view; } koiw_texture;`. The program passes `tex.view` to kernels, shaders and render passes, and `tex.texture` to WebGPU.
  - `koiw_texture_create(&desc, &tex)` keeps today's defaults (usage flags, mip and layer counts, format features). `koiw_texture_view` (mip levels, layers, format) returns another `koiw_texture` sharing the storage. `koiw_texture_destroy` releases both handles.
  - Copies to and from a `koiw_texture` stay as simple as before: `koiw_texture_write` and `koiw_texture_read` take an optional region relative to the texture's first mip level and layer (Claude).
  - Typedef shorthands name the WGSL type, as today: `koi_texture2d`, `koi_itexture2d`, `koi_depth_texture_cube`, `koi_storage_texture2d` with `__texture_format__`, `koi_sampler`, `koi_sampler_comparison`, plus a new `koi_sampler_nonfiltering` (User). Each is a `WGPUTextureView` or `WGPUSampler` with the matching attribute, so one kernel can mix both spellings (User).
  - `koiw_sampler_create` returns a `WGPUSampler` with Koi's defaults (a zero `lodMaxClamp` means 32, a zero `maxAnisotropy` means 1). Samplers need no other high-level object (Claude).
- **The registry** (Claude → User) is how the high-level API works, and programs never see it. The runtime records every view that a `koiw_texture` hands out, with its texture's metadata, and removes the record when it releases the view, so a reused pointer can't match a stale record. When a recorded view is an argument:
  - Koi checks it against the parameter and names the parameter in errors, as today;
  - it binds a view of the shape the parameter needs from its cache instead, for example a cube view of a 6-layer texture or the depth-only view of a depth-stencil texture (User);
  - as a render attachment, its format and sample count can be left out (User).
  
  Views the program made itself are never recorded and pass through untouched.
- **Builtins** such as `koi_texture_cube_sample` accept either spelling. The device pass checks the attribute, so calling a cube function on a parameter declared 2D is a compile error (Claude → User).
- **Tests:** the texture, sampler, render-pass and copy tests run with raw WebGPU objects and with `koiw_texture`, including mixed spellings, a cube and a depth-only view swapped in by the registry, a non-filtering sampler of an `r32float` texture, the compile errors (a missing attribute, a builtin of the wrong shape) and a `KOI_VALIDATE=1` error naming its parameter. `examples/basics/triangle.c` uses the high-level API, and a new example draws with raw WebGPU objects.

**Done when:** every texture and sampler feature works through raw WebGPU types and through `koiw_texture`, on native, wasm and both browsers, and the tests above pass.

**Depends on:** M16.

### M18: Command encoders and render passes on the thread

**Goal:** compute launches, copies and draws are recorded into one command encoder (Koi's or the program's) and submitted together. The pending encoder and the current render pass are thread-local, like the current context, so `koi_launch` and the copy functions keep their signatures (User).

**Scope**

- **A pending encoder per thread** (User): the first launch, upload, device copy, `koi_memset`, texture write or draw on a thread creates a Koi command encoder for that thread and the current context, and later calls record into it. There is no `koi_begin`, `koi_abort` or "end" call (User).
- **Submitting** (User):
  - `koi_submit()` submits the calling thread's pending encoder.
  - Calls that need submitted work submit it first, instead of failing: reads into host memory (`koi_memcpy`, `koi_memcpy_async`, `koiw_texture_read`, `koiw_memcpy_from_texture`, `koi_arena_allocator_used`), `koi_device_synchronize`, `koi_event_record`, `koi_event_wait` and `koi_wait_frame`. An unaligned upload or copy submits and then merges its edges through the host, as before.
  - An optional limit submits automatically after a number of recorded commands. It defaults to no limit (User). It is set with `koi_set_submit_limit(commands)` for the current context, or `KOI_SUBMIT_COMMANDS` (Claude). There is no byte limit: uploads submit the pending encoder and then do a queue write, so nothing is staged in it (User).
- **Threads** (User): each thread's pending work is its own. Another thread sees it only after this thread submits it, by `koi_submit` or a call that submits, so threads that hand work to each other submit first. `koi_device_synchronize` waits for the work submitted so far, which includes the calling thread's pending encoder but not other threads'. A thread's pending encoder is submitted when the thread exits (Claude).
- **Ordering:** device copies are recorded into the encoder. An upload from host memory (to a buffer or a texture) submits the pending encoder and then uses a queue write, so it lands after the work before it and the source can be reused at once (User). Into the program's encoder, which Koi can't submit, the data goes into a staging buffer by a queue write and a copy is recorded (Claude).
- **Launches** (User): consecutive launches share one compute pass in Koi's encoder. In the program's encoder each launch gets its own compute pass, closed before `koi_launch` returns, so the program can record its own commands between Koi calls.
- **Low-level encoders** (User):
  - `koiw_set_command_encoder(WGPUCommandEncoder)` makes the program's encoder current (NULL clears it), after submitting the thread's pending Koi encoder. Koi records into the program's encoder and never finishes, submits or releases it. While it is set, calls that need submitted work return an error.
  - `koiw_get_command_encoder()` returns the program's encoder, or Koi's pending one (created if there is none), so the program can record its own commands in order with Koi's (User). It is NULL on CPU contexts.
  - The program calls `koi_submit()` before its own queue operations (`wgpuQueueSubmit`, `wgpuQueueWriteBuffer`, `wgpuSurfacePresent`) when they must come after Koi's pending work.
- **Render passes are implicit** (User):
  - `koiw_draw(vs, fs, config, (vs args), (fs args))`, `koiw_draw_prepare` and `koiw_draw_depth_only` lose their pass argument. The config names the targets: `.color[i]` (`koiw_color_attachment`: view, format, sample count, resolve view, depth slice, `discard`, and the target's `blend` and `write_mask`, which replace `koi_color_target`) and `.depth` (`koiw_depth_stencil_attachment`: view, format, sample count, read-only flags, `discard`) (Claude → User).
  - Consecutive draws to the same targets (the same views, resolve views, depth slices and flags) share one render pass in the pending encoder. A draw to other targets, or anything else recorded or submitted, ends it (User, Claude).
  - Draws load and store their targets. `koiw_texture_clear(view, color)` and `koiw_clear_depth(view, format, depth, stencil)` clear them: a pending clear becomes the next pass's load operation on that target, or gets a pass of its own (User). `koiw_clear_depth` takes the format, which a `koiw_texture`'s view can leave out, to know the aspects (Claude).
  - The dynamic state moves into the config: `viewport`, `scissor`, `stencil_reference`, `blend_constant`, where zero means the default (User). A draw that goes back to a default viewport or scissor starts a new pass, since WebGPU resets them only per pass (Claude).
  - `koi_render_pass_begin`, `koi_render_pass_end`, `koi_render_pass_wrap`, the `koi_render_pass` type, `koi_render_pass_desc` and the `koi_render_pass_set_*` forwards go (User).
  - The program's own render pass (for occlusion queries, timestamps or other load operations): `koiw_set_render_pass(WGPURenderPassEncoder, const koiw_render_targets *)` makes it current (NULL clears it), and draws whose config names no targets go into it. While it is current, launches, copies and calls that need submitted work return an error, since Koi can't end it (User). `koiw_render_targets` gives the formats and sample count WebGPU can't report.
  - `koiw_get_render_pass()` returns the current `WGPURenderPassEncoder`: the program's, or Koi's for the latest draws (Claude).
- **Device memory in WebGPU commands** (User): `koiw_get_buffer(ptr, &buffer, &offset)` returns the WebGPU buffer and offset of a device pointer, for the program's own copies, bind groups and pipelines.
- **Errors** (Claude): calls return argument and pipeline errors at once, as now. Validation errors in Koi's encoder are collected when it is submitted and reported by the next synchronizing call. Errors in the program's encoder surface when the program finishes and submits it. Device `printf` and `assert` output is printed by the next synchronizing call.
- **Contexts** (Claude): the pending encoder and render pass belong to the context current when they were made. A call on another context submits the pending encoder first (an error while a render pass is current). Destroying a context drops every thread's pending encoder for it.
- **CPU contexts** (User: the compute API runs correctly on CPU and GPU): launches and copies run at once, so there is never pending work and `koi_submit` does nothing. The rules that can make a call fail on a GPU (the program's encoder set, a render pass current) can't arise there, since `koiw_set_command_encoder` and the graphics API need a GPU (Claude).
- **Tests:**
  - one encoder holding a compute pass that writes a vertex buffer, a render pass that draws from it, and a second compute pass that reads the rendered texture, submitted once, with Koi's encoder and with the program's;
  - several launches with different arguments and uploads between them, landing in order before one submit, and a read that submits;
  - the submit limits;
  - the read and synchronize errors with the program's encoder or render pass current;
  - implicit passes: draws to the same targets sharing a pass, a launch ending it, clears folded into a pass or recorded on their own, dynamic state in the config;
  - `koiw_get_buffer` and `koiw_get_command_encoder` used for the program's own commands;
  - `printf` from a launch in the pending encoder;
  - one thread's pending work, visible to another after `koi_submit`;
  - the compute tests on CPU contexts, unchanged.

**Done when:** compute and graphics work recorded into one encoder, Koi's or the program's, gives the same results as before on native, wasm and both browsers, and the compute API behaves the same on CPU contexts.

**Depends on:** M17.

### M19: Rename to Koi

**Goal:** the project, its header, its tools and every public and private name change from CWUA to Koi before the first release (User).

**Scope**

- **Identifiers** (User):
  - the `cw_` prefix becomes `koi_` and `cw__` becomes `koi__`, for functions, types, macros, statics and generated symbols (`__cw_stub_` → `__koi_stub_`);
  - `CW_` constants and macros become `KOI_` (`CW_SUCCESS` → `KOI_SUCCESS`, `CW_ERROR_*` → `KOI_ERROR_*`), and `CW__` becomes `KOI__`;
  - `__CW_DEVICE__` becomes `__KOI_DEVICE__`, and the plugin's attribute and annotation names (`cw_host`, `cw_device`, `cw_intrinsic:`) take `koi_`.
- **The device language's keywords stay** (User): `__compute__`, `__vertex__`, `__fragment__`, `__device__`, `__arena__`, `__workgroup__` and the rest have no prefix today.
- **Files and tools** (User):
  - `cwua.h` → `koi.h`, `CWUA_IMPLEMENTATION` → `KOI_IMPLEMENTATION`;
  - `cwuacc` → `koicc`, `cwuacc.cfg` → `koicc.cfg`;
  - `cwua-device` → `koi-device`, `cwua-plugin.so` → `koi-plugin.so`, `device/cwua_device.h` → `device/koi_device.h`;
  - `cwua_jspi.js` → `koi_jspi.js`;
  - `tests/include/cwtest.h` → `koitest.h` (Claude).
- **Environment and build variables** (User): every `CWUA_*` variable becomes `KOI_*`, both the runtime ones (`KOI_ADAPTER`, `KOI_VALIDATE`, `KOI_SUBMIT_COMMANDS`, `KOI_DEBUG`, …) and the CMake and test ones (`KOI_LLVM_DIR`, `KOI_DEPS_DIR`, `KOI_BROWSER_TESTS`, …). The old names are not read: nothing has been released (Claude).
- **Prose** (User): "Koi" in prose, lowercase `koi` in code and command lines. Messages print as `koi: error: …`.
- **Infrastructure** (User):
  - the Gitea repository becomes `hollin/koi` (Gitea redirects the old URL); the local remote is updated;
  - the CI runner service `cwua-gitea-runner` becomes `koi-gitea-runner`, from `~/.local/share/koi-ci/`;
  - the dependency cache `~/.cache/cwua-deps` becomes `~/.cache/koi-deps`;
  - the local checkout is `~/.t3/projects/koicc` (moved from `cwua` with the T3 Code project, renamed koicc, after M26).
- **Documents** (User): the README and `plan.md` use the new names throughout. The execution report and research documents are history and keep the old names, with one note at the top of each saying CWUA was renamed to Koi in M19.
- **Tests:** the full suite, renamed, passes on native, wasm and both browsers. A check fails the build if `cw_`, `CW_`, `cwua` or `CWUA` appears in code, scripts or the README outside the history documents (Claude).

**Done when:** no CWUA name is left outside the history documents, and the suite passes in CI from the renamed repository and runner.

**Depends on:** M18.

### M20: Device pointer type

**Goal:** device pointers have their own type, `koi_dptr(T)`, so host code that dereferences one or passes it where a host pointer belongs fails to compile, and host pointers passed to kernels fail to compile too (User).

**Scope**

- **The type** (User: typed): `koi_dptr(T)` is a pointer to `T` in device memory, `koi_dptr(float) d;`. It keeps the element type, pointer arithmetic (`d + 4`, `end - d`), comparisons and `NULL`, so it fits everywhere a `float *` device pointer did.
- **Where the checks run** (Claude): in the device pass, which reads every file whatever the host compiler is. There, `koi_dptr(T)` is `T __attribute__((noderef)) *`, Clang's sugar for pointers that must not be dereferenced, which follows the pointer through arithmetic, `__typeof__`, struct fields and casts. The plugin's host-code checker reports the misuses as errors. The host pass stays plugin-free: there, `koi_dptr(T)` is a plain `T *`, so any C compiler still builds Koi programs and the generated code doesn't change.
- **Errors in host code** (User: compile errors):
  - dereferencing a `koi_dptr`: `*d`, `d[i]`, `d->field`;
  - converting one to a host pointer implicitly: assigning it to a `float *` or `void *`, or passing it to a function that takes one (`memcpy`, `fwrite`, the program's own functions);
  - passing a host pointer (a pointer that isn't a `koi_dptr`) to a kernel's or shader's pointer parameter through `koi_launch`, `koiw_draw` or `koiw_draw_prepare`. Arrays decay to host pointers, so `koi_launch(k, g, host_array)` is an error.
  - An explicit cast (`(float *)d`) is allowed: it is deliberate, and it is the way out for code that needs the address (Claude).
- **Device code is exempt** (User): kernel, shader and device function bodies use `koi_dptr` values as ordinary pointers, including `koi_dptr` fields of shared structs. On CPU contexts, where kernels run on the host, the same holds, since the host pass has no checks.
- **Kernels keep their signatures** (Claude): parameters stay `float *out`, `const float *in`. `koi_launch` passes `koi_dptr` arguments to them without an error, since that's the one place a device pointer meets a kernel. A kernel parameter declared as `koi_dptr(float)` is allowed and means the same.
- **The API takes `koi_dptr`** (Claude):
  - `koi_malloc(&d, size)` where `d` is a `koi_dptr(T)`; the plugin requires the address of a `koi_dptr`, so an allocation can't land in a host pointer. The old `koi_malloc((void **)&d, size)` spelling still works when `d` is a `koi_dptr`.
  - `koi_free`, `koi_memset`, `koiw_get_buffer` and the device side of `koiw_memcpy_to_texture` / `koiw_memcpy_from_texture` take `koi_dptr(void)` or `koi_dptr(const void)`.
  - `koi_memcpy` and `koi_memcpy_async` take `koi_dptr(void)` and `koi_dptr(const void)` for both ends: a host pointer converts to a `koi_dptr` silently, so one function still infers the direction from the pointers. Passing a host pointer where a device pointer is required stays a runtime error ("is not a device pointer"), as now.
  - Public structs that hold device pointers use `koi_dptr`: `koi_arena_allocator` (`arena`, `state`), the draw config's index and indirect buffers.
- **Arenas** (Claude): structs shared between host and device code declare their pointer fields as `koi_dptr(struct node) next`, so the host can write device pointers into them without a cast and can't follow them. Device code reads them as ordinary pointers.
- **Other compilers** (Claude): `koi_dptr` is also defined for host-only translation units compiled without `koicc` (plain `T *`), so code that includes `koi.h` without Koi kernels still builds.
- **Migration** (User: everything): every test and example declares its device pointers as `koi_dptr`, since the launch check rejects plain pointers. The README's examples and the API docs in `koi.h` use `koi_dptr`.
- **Tests:**
  - `-verify` diagnostic tests for each error above: dereference, `d[i]`, `d->field`, implicit conversion by assignment and by argument, a host pointer and a host array passed through `koi_launch` and `koiw_draw`, `koi_malloc` into a host pointer;
  - the allowed uses compile without diagnostics: arithmetic, comparisons, `NULL`, explicit casts, `koi_memcpy` in each direction, `koi_dptr` struct fields written on the host and read in a kernel, kernels with `koi_dptr` parameters;
  - the existing compute, graphics, arena and CPU-context tests, migrated, passing unchanged on native, wasm and both browsers.

**Done when:** every test and example uses `koi_dptr`, the diagnostic tests pass, and dereferencing a device pointer or launching with a host pointer fails to compile on native and wasm.

**Depends on:** M19.

### M21: macOS

**Goal:** Koi builds and passes its tests on macOS on Apple Silicon, as it does on Linux x86_64 (User: Linux and macOS).

**Scope**

- **Platforms** (Claude → User): macOS arm64 joins Linux x86_64. Intel Macs and Linux arm64 come later: LLVM publishes no Intel macOS release, so an Intel `koicc` would mean building LLVM.
- **Where it is tested** (User): on a MacBook (M2, macOS 26) on the local network, over SSH as the `koidev` user. CI stays on the Linux runner until a Mac mini becomes a macOS runner, in a later milestone (User: getting one).
- **Dependencies** (Claude): `tools/fetch-deps.sh` picks each download by `uname`: LLVM 21.1.8 `macOS-ARM64`, Dawn's `macos-latest` release (`lib/` instead of `lib64/`), and a pinned CMake, since the Mac has no package manager. zstd, Unity, emsdk and the node `webgpu` package fetch as on Linux; the libxml2 build for lld is Linux-only. The macOS SDK comes from the installed Xcode or Command Line Tools.
- **Building the toolchain** (Claude, tried): the pinned Clang builds `koicc`, `koi-device` and the plugin, as on Linux. `koi-device` links with the pinned `ld64.lld`; the plugin is a `koi-plugin.dylib` that resolves Clang's symbols when it is loaded (`-undefined dynamic_lookup`). One construct that libc++ rejects (a `std::vector` built from a Clang field iterator) is rewritten.
- **`koicc` on macOS** (Claude, tried):
  - finds itself with `_NSGetExecutablePath` instead of `/proc/self/exe`;
  - gives the device pass the SDK (`SDKROOT`, or `xcrun --show-sdk-path` once, cached);
  - asks Apple's linker for its map with `-Wl,-map,<file>`; the link-time checks read it unchanged, since it names archive members the same way;
  - links Dawn with its frameworks (`Metal`, `QuartzCore`, `Foundation`, `IOKit`, `IOSurface`, `CoreFoundation`) and libc++, without `-ldl` and `-lrt`;
  - points `EMSDK_PYTHON` at emsdk's own Python when it has one (macOS's `python3` is too old for Emscripten).
- **Fibers use minicoro** (User): the CPU runtime's barrier fibers switch with [minicoro](https://github.com/edubart/minicoro), on Linux and macOS, instead of `ucontext`, which macOS deprecates. It is copied into `koi.h`'s implementation part from a pinned release by a generator, with its names given the `koi__` prefix so a program can use its own minicoro (Claude). It is public domain or MIT-0, listed in `THIRD_PARTY_NOTICES.md`. wasm keeps Emscripten fibers under Asyncify and one call per invocation under JSPI.
- **Workgroup memory** (Claude, tried): `__workgroup__` variables go in the Mach-O section `__DATA,__koi_wg` as thread-local zero-fill data, so each thread's copies stay together as they do in ELF's `koi_wg`. The runtime finds this thread's copy from a thread-local anchor in the section: its address on this thread, minus its offset in the section's template (the anchor's `$tlv$init` symbol and `getsectiondata`).
- **Device code under Apple's headers** (Claude): `assert` expands to `__builtin_expect` and `__assert_rtn` instead of glibc's `__assert_fail`, and `<math.h>` spells `sincosf` as `__sincosf`. The device pass recognizes both, so device `assert` and the math library work unchanged.
- **Adapters** (Claude): there is no lavapipe on macOS. The `gpu` tests run on Metal, and so do the `uniform` ones (argument blocks in uniform buffers); the `cpu` tests, which need lavapipe, are not registered; the `host` tests run the CPU runtime. `KOI_ADAPTER=cpu` asks Dawn for a fallback adapter, which macOS doesn't have.
- **Tests** (Claude):
  - `tests/run/threads.c` uses a small barrier of its own instead of `pthread_barrier_t`, which macOS lacks.
  - The SIMD comparison runs natively for AArch64 NEON on the Mac, instead of under qemu; the x86 variants and the gcc build are Linux-only.
  - wasm runs under node, as on Linux. The browser tests stay Linux-only for now.
- **Device math has the device's accuracy** (User, during M21): the `koi_safe_` functions are removed. Dawn compiles Metal shaders with relaxed math, which broke their exact float-float steps, and strict math would slow every kernel. `<math.h>` in device code uses WGSL built-ins, short formulas for `log10f`, `log1pf`, `expm1f`, `cbrtf` and `hypotf`, and the exact functions; `erff`, `erfcf`, `tgammaf` and `lgammaf` become compile errors ([Math library](#math-library)). The math test checks results loosely (1e-3 relative) on ordinary inputs, and the exact functions bit for bit.
- **Docs:** the README's build steps cover macOS; the plan's platform notes say which tests run where.

**Done when:** on the MacBook, a fresh clone builds with `tools/fetch-deps.sh` and CMake, and the native (Metal and CPU runtime) and wasm (node) tests pass; Linux CI passes, including the CPU runtime on minicoro. Browser tests on macOS wait for the macOS runner (Claude: they need macOS builds of both browsers and Metal launch flags in the runner).

**Depends on:** M20.

### M22: Native WebGPU features

**Goal:** Koi uses the native-only Dawn features that make programs faster without leaving WebGPU: zero-copy memory where the device allows it, and subgroups. WebGPU-specific API moves to its own prefix, ready for the other backends (User). Research: [R22](../research/r22-webgpu-native-features.md).

**Scope**

- **WebGPU-specific API becomes `koiw_*`** (User). Each backend gets its own prefix for the API that is specific to it: `koiw_` WebGPU, `koiv_` Vulkan, `koim_` Metal, `koigles20_` OpenGL ES 2.0. The backend-neutral API keeps `koi_` ([R26](../research/r26-unified-api.md#what-is-backend-specific-today)). Renamed in M22, before any other backend adds its prefix (Claude → User):
  - contexts: `koiw_context_create(WGPUDevice)`, `koiw_context_get_device`;
  - interop: `koiw_get_buffer`, `koiw_set_command_encoder`, `koiw_get_command_encoder`, `koiw_set_render_pass`, `koiw_get_render_pass`, `koiw_render_targets`;
  - graphics: `koiw_draw`, `koiw_draw_prepare`, `koiw_draw_depth_only`, `koiw_draw_config` and its attachment, viewport and scissor types, `koiw_texture_clear`, `koiw_clear_depth`, the `koiw_blend_*` presets;
  - textures and samplers: `koiw_texture` and its functions, `koiw_sampler_create`, `koiw_memcpy_to_texture`, `koiw_memcpy_from_texture`;
  - inline WGSL: `koiw_wgsl`, `koiw_wgsl_file`, `koiw_binding`.
  - Unchanged: `koi_init_default`, `koi_init_host`, contexts, memory, launches, events, errors, `printf`, arenas, `koi_submit` and `koi_wait_frame`.
  - The old names are removed, not kept as aliases, since Koi has no release yet (Claude). Every test, example, the README and the API docs in `koi.h` move to the new names.
- **Feature query** (Claude → User): `koi_device_has(KOI_FEATURE_F16)`, and likewise for `KOI_FEATURE_SUBGROUPS`, on the current context.
- **Kernel support check** (User): helpers that say whether a kernel, or a vertex and fragment shader pair, will run on the current context, before launching it. A sketch: `koi_kernel_supported(kernel)` returns `KOI_SUCCESS`, or the error and message a launch would give (a missing feature now; a backend the program wasn't compiled for from M23). Names are settled during M22 (Claude).
- **Subgroups** (User: runtime error, not a compile-time requirement):
  - device built-ins with Koi names, such as `koi_subgroup_add`, `koi_subgroup_broadcast`, `koi_subgroup_shuffle`, `koi_subgroup_ballot`, `koi_subgroup_size` and `koi_subgroup_id`, translated to WGSL's `subgroups` built-ins (Claude);
  - the device pass records which kernels use them, as it does for f16, and launching one on a device without subgroups returns `KOI_ERROR_UNSUPPORTED` naming the kernel and the feature;
  - on the CPU runtime a subgroup is one invocation (size 1), so the built-ins have trivial host bodies (Claude);
  - subgroup sizes differ (8 on lavapipe, 32 on the RTX 2080 and the M2), so the docs say never to assume one.
- **Subgroup matrices** come later (User).
- **Dawn's `allow_unsafe_apis` toggle is on by default** (Claude → User): the memory features need it. Dawn is pinned, so their experimental APIs change only when Koi upgrades Dawn.
- **Zero-copy memory tiers** (Claude → User), chosen per device when the context is created, with `koi_malloc`, `koi_memcpy`, `koi_memset` and `koi_free` unchanged:

  | Device | Tier | What changes |
  |---|---|---|
  | One heap that is device-local and host-visible (the M2) | Wrapped host memory (`HostMappedPointer`) | `koi_malloc` commits real pages at the address it reserved and wraps them as the GPU buffer; copies are one `memcpy` after waiting for GPU work |
  | `BufferMapExtendedUsages` without the above | Direct mapping | Read backs map the allocation itself instead of a staging buffer |
  | Discrete GPUs, lavapipe, the browser | Today's copy path | Nothing |

  - Wrapped host memory on a discrete GPU only on request, through an allocation flag, because kernels then read system RAM over PCIe (Claude → User).
  - `KOI_MEMORY=copy`, `map` or `wrap` forces a tier, so CI tests every path on Linux: wrap on the RTX 2080, which has `HostMappedPointer`, and map on lavapipe, which also has `BufferMapExtendedUsages` (Claude, during M22). Forcing a tier the device lacks fails context creation with `KOI_ERROR_UNSUPPORTED`.
  - Software adapters (lavapipe) stay on the copy path unless forced (Claude, during M22): lavapipe reports one heap that is device-local and host-visible, but the browser takes the copy path, and lavapipe is how CI tests it.
  - The allocation flag is `koi_malloc_flags(&d, size, KOI_MALLOC_HOST)`, a hint that falls back to an ordinary allocation without `HostMappedPointer` (Claude, during M22).
  - Freed wrapped memory is decommitted after a wait shows the GPU is done with it (Claude, during M22). Dawn's Vulkan backend calls the dispose callback only when the device is destroyed, so the callback can't release it.
- **Host access** (User: one call that works whether a copy is needed or not; Claude → User: as a pair):

  ```c
  koi_result koi_host_acquire(koi_dptr(const void) src, size_t len, unsigned flags,
                              void *buf, size_t buf_len, void **out, size_t *required);
  koi_result koi_host_release(koi_dptr(void) src, const void *out, size_t len, unsigned flags);
  ```

  - Where the device memory is host-accessible, `*out = src` and nothing is copied. Otherwise acquire copies into `buf` (unless `flags` is write-only) and release copies back (if `flags` includes `KOI_HOST_WRITE`).
  - If `buf_len < len` where a copy is needed, acquire fails with the new `KOI_ERROR_BUFFER_TOO_SMALL` and sets `*required` (User). `buf = NULL` asks for the size.
  - Acquire always waits for GPU work on the range. Launching a kernel that uses an acquired range is a race; `KOI_VALIDATE=1` reports it at the launch (Claude).
  - It works on every context: the CPU runtime returns the memory itself.
- **Tests:**
  - every test and example on the new names;
  - subgroup kernels on the RTX 2080 and lavapipe, and on the CPU runtime; `KOI_ERROR_UNSUPPORTED` and the support check on a device without subgroups (forced off in a test);
  - the memory tests under each tier (forced with `KOI_MEMORY` on the RTX 2080), and natively on the M2;
  - host access: in-place and copied, the size query, `KOI_ERROR_BUFFER_TOO_SMALL`, write-only and read-only flags;
  - wasm and both browsers on the copy path.

**Done when:** the suite passes on Linux (RTX 2080 and lavapipe), wasm and both browsers, and on the Mac; programs use the `koiw_` names; a kernel using subgroups runs where they exist and fails clearly where they don't; and on the M2, `koi_memcpy` and host access no longer go through staging.

Tests and CI run on the MacBook only while Metal features are developed, plus one cleanup pass at the end of M22–M26 that fixes any Mac issues (User, during M22).

**Depends on:** M21.

**Investigations**

| ID | Investigation |
|---|---|
| I22.1 | ~~`hostMappedPointerAlignment` on each GPU, and wrapping pages inside Koi's address reservation.~~ **Done:** 4096 on the RTX 2080, lavapipe and the M2, whose pages are 16 KiB. Koi aligns wrapped allocations to the larger of the two and commits them with `mmap(MAP_FIXED)` inside its reservation. Wrapped buffers take every usage Koi gives device buffers. |
| I22.2 | ~~Speed of each tier on the M2 against today's path, 1 MiB to 1 GiB.~~ **Done** in the final Mac cleanup (`tests/bench/tiers.c`): wrap, the M2's default, moves 1 GiB each way in 20 ms against 123–127 ms through the copy path, about 6 times faster from 16 MiB up; map speeds up only read backs; kernels take the same time on every tier (6 ms for 1 GiB), as the memory is the same. Metal matches wrap ([execution report](execution-report.md#final-mac-cleanup)). |
| I22.3 | ~~Kernel speed on wrapped memory on the RTX 2080, to confirm it stays opt-in on discrete GPUs.~~ **Done:** saxpy on 16 MiB takes 2.6 ms on wrapped memory against 0.125 ms in device memory, about 20 times slower, while uploads and read backs get 7–10 times faster. It stays opt-in. |
| I22.4 | ~~Whether direct mapping costs more than it saves for small read backs.~~ **Done** on lavapipe, the only Linux device with `BufferMapExtendedUsages`: a 1 MiB read back takes 0.08 ms mapped against 0.81 ms through staging, and 16 MiB takes 1.6 ms against 23 ms. Not measured on a GPU. |
| I22.5 | Subgroups in Chrome and Firefox through emdawnwebgpu. In node's `webgpu` package they work on both Linux devices. |

### M23: Vulkan backend

**Goal:** device code runs on Vulkan directly, without WGSL or Dawn, and uses the Vulkan features WebGPU can't express, starting with real pointers (User). Research: [R23](../research/r23-vulkan.md).

**Scope**

- **Four backend APIs, each raw and high-level** (User, decided during M23): WebGPU (`koiw_`), Vulkan (`koiv_`), Metal (`koim_`) and OpenGL ES 2.0 (`koigles20_`). Each has a raw layer that takes native objects (`VkImageView` and `VkSampler` parameters, raw image views as draw targets, the program's own command buffer and render pass) and a high-level layer built on it (Koi-managed memory, textures, samplers, launches, draws and readback). The generic API is built over the four in M26.
  - **Namespaced keywords** (User): `__koiw_compute__`, `__koiw_vertex__`, `__koiw_fragment__`, `__koiw_device__`, the same with `__koiv_` and `__koim_`, and `__koigles20_vertex__`, `__koigles20_fragment__` and `__koigles20_device__` (no compute on GLES 2.0). Namespaced code is compiled for its backend only, whatever `--koi-backends` says, and its errors are errors. A function may carry several backends' keywords (User) and is then compiled for those the target has; code for none of the target's backends is an error (Claude). Namespaced code has no CPU version, and calling another backend's device function is a compile error (Claude).
  - **Resource types per backend** (User): `koiw_texture2d` (a `WGPUTextureView`), `koiv_texture2d` (a `VkImageView`), `koiv_sampler` (a `VkSampler`), and so on, with the `koi_texture_type` family of attributes for the rest. The texture intrinsics keep their `koi_` names and take every backend's handles (User); the device pass rejects another backend's types in namespaced code (Claude).
  - **Per-backend calls** (User): `koiw_launch`, `koiv_launch`, `koiw_malloc`, `koiv_memcpy` and the rest on the one `koi_context` type. They check that the context and the kernel are the backend's (`KOI_ERROR_INVALID_VALUE`, `KOI_ERROR_UNSUPPORTED`).
  - **Inline native source** (User): `koiw_wgsl` for WebGPU, `koiv_glsl` for Vulkan and `koim_msl` for Metal.
  - **The generic API meanwhile** (User): `__compute__`, `__vertex__`, `__fragment__`, `__device__`, `koi_launch`, `koi_malloc` and the `koi_texture2d` types keep working unchanged as the seed of the generic API, with no new features until M26. `--koi-backends` selects only the backends generic code is compiled for, and the leniency of default backends applies to generic code only (User).
  - **Order** (User): the namespaced keywords, resource types and the `koiw_` split first, then Vulkan's two layers.
- **Choosing backends at compile time** (User): the device pass is told which backends to compile for, and compiles device code once per backend. Code that a selected backend can't run is a compile error, as on WebGPU today. Code that must differ per backend uses `#ifdef` with one macro per backend, such as `__KOI_BACKEND_WEBGPU__` and `__KOI_BACKEND_VULKAN__` (User). Details (Claude, tentative):
  - `koicc --koi-backends=webgpu,vulkan,cpu`; the default is every backend the platform supports (Claude → User): WebGPU, Vulkan, OpenGL ES 2.0 and CPU on Linux; WebGPU, Metal, OpenGL ES 2.0 and CPU on macOS; WebGPU, OpenGL ES 2.0 and CPU on the web. Backends arrive with their milestones.
  - The CPU runtime runs kernels compiled by the host pass, which also compiles host code, so how `__KOI_BACKEND_CPU__` is defined there needs care (I23.7).
  - Launching on a backend the program wasn't compiled for returns `KOI_ERROR_UNSUPPORTED`, naming the kernel and the backend (Claude → User). The support check from M22 reports it too (User).
- **The emitter is split** (Claude): `device/emitter.cpp` writes WGSL directly while it walks the AST. Its analysis (checks, layouts, pointer provenance, kernel metadata) is separated from the output, so WGSL, GLSL, MSL and GLSL ES share it. M23 does this because lavapipe tests every Vulkan feature in CI (Claude → User: Vulkan before Metal).
- **GLSL output** (User: GLSL, since LLVM's SPIR-V target produces invalid Vulkan modules from C): GLSL 4.60 with `GL_EXT_buffer_reference`, the explicit arithmetic types (`int8`, `int16`, `int64`, `float16`), 8- and 16-bit storage, subgroups and 64-bit and float atomics.
- **Compiled at run time** (User): object files register GLSL fragments as they register WGSL today; a kernel's module is assembled on first launch and compiled with glslang, linked into the program. Vulkan's pipeline cache is saved to disk so later runs skip compiling (Claude).
- **Pointers are GPU addresses** (Claude, verified in R23): a Koi device pointer on Vulkan is the allocation's buffer device address. Kernel arguments, pointers included, go in push constants (256 bytes). On Vulkan this lifts ([R23](../research/r23-vulkan.md#restrictions-that-go-away)):
  - the rule that a pointer's buffer is known at compile time, per-buffer specialization and alias patterns;
  - the bans on stored pointers, pointer comparison, subtraction, NULL checks and casts;
  - the bans on byte and 16-bit stores, `long` and `double`;
  - relaxed-only 32-bit atomics (64-bit and float atomics are allowed; acquire, release and seq_cst in Vulkan code, I23.5);
  - arenas become ordinary memory.
  - Recursion, function pointers, `goto` and mutable globals stay banned.
- **Address collisions** (Claude): each allocation's GPU address range is also reserved in the host's address space, so `koi_memcpy` can't mistake a host pointer for a device pointer (I23.4).
- **Memory** (Claude): device-local memory with staging by default; on devices where all memory is device-local and host-visible (integrated GPUs, lavapipe), allocations are mapped and copies become one `memcpy`. `koi_host_acquire` returns the mapped memory where it can.
- **Features, in order** (Claude → User):
  1. pointers, 64-bit types, byte and 16-bit stores, atomics, subgroups;
  2. ~~mesh, task, geometry and tessellation shaders, and cooperative matrices (as backend-specific built-ins, with shapes from a query)~~ **Done.** Design (Claude → User, 2026-12-11): Vulkan API only until M26; keywords `__koiv_geometry__`, `__koiv_tess_control__`, `__koiv_tess_eval__`, `__koiv_task__` and `__koiv_mesh__`; geometry shaders take an array of the vertex output struct and call `koiv_emit_vertex` and `koiv_end_primitive`; tessellation control sets per-patch levels (`koiv_set_tess_levels`); mesh shaders call `koiv_set_mesh_outputs` and write output arrays, task shaders `koiv_emit_mesh_tasks` with a payload; `koiv_draw_tess`, `koiv_draw_geometry` and `koiv_draw_tess_geometry` draw them (the config has `.patch_control_points`; Claude, since C can only name the fragment shader's input type from a call or the program), and `koiv_draw_mesh` draws a workgroup grid; cooperative matrices are opaque types (`koiv_coopmat_f16_16x16_a`) with load, store, fill and multiply-add built-ins, `koiv_coopmat_shapes` lists the device's shapes, and an unsupported shape fails the launch with `KOI_ERROR_UNSUPPORTED`. Three pull requests: geometry and tessellation, mesh and task, cooperative matrices;
  3. ray queries: after the release.
- **Vulkan API** (User: backend-specific, prefix `koiv_`), mirroring `koiw_`:
  - raw: `koiv_init`, `koiv_context_create(VkInstance, VkPhysicalDevice, VkDevice, queue family, queue)`, `koiv_get_buffer` (`VkBuffer` and offset), `koiv_set_command_buffer`, `koiv_set_rendering` (the program's own dynamic rendering, as `koiw_set_render_pass`), `koiv_texture2d` and `koiv_sampler` parameters (`VkImageView`, `VkSampler`), and `koiv_draw` with a `koiv_draw_config` of Vulkan state whose targets are `koiv_color_attachment`s (view, format, sample count, layout, load and store ops, clear value, resolve view, blend; Vulkan's zero values mean load, store, no clear) and a depth attachment. Raw views need their format, and the config an extent;
  - high-level: `koiv_texture` (image, view, format, size; create, read, write, clear) and `koiv_sampler`. A Koi texture's view as a draw target fills in its format, size and sample count. `koiv_texture_handle` and `koiv_sampler_handle` gave the handles for generic `koi_texture2d` and `koi_sampler` parameters until M26 (replaced by `koi_texture_from_koiv` and `koi_sampler_from_koiv`).
  - Images Koi creates stay in `VK_IMAGE_LAYOUT_GENERAL`; attachments take a `.layout` (default `GENERAL`), raw parameters bind as `GENERAL`, and the program transitions its own images (User).
  - `koi_init_default` picks the backend from `KOI_BACKEND` (Claude, tentative).
- **Graphics:** `__koiv_vertex__` and `__koiv_fragment__` shaders (and generic ones) as GLSL; render passes with dynamic rendering, so Vulkan 1.3 is required (Claude). Presenting stays the program's job.
- **Platforms** (User): Linux. No MoltenVK on macOS.
- **Dependencies** (Claude): Vulkan headers and glslang in `tools/fetch-deps.sh`; programs load `libvulkan.so.1` at run time (I23.6).
- **Tests:** the runtime and graphics suites on Vulkan, on the RTX 2080 and on lavapipe in CI; diagnostic tests for code a selected backend can't run, and for `#ifdef` per backend; pointer tests for what Vulkan allows (stored pointers, NULL checks, byte stores, `long`, `double`); feature-set 2 tests on both devices.

**Done when:** the runtime and graphics suites pass on Vulkan on both Linux devices; `koiw_` and `koiv_` each have their raw and high-level layers, with namespaced code compiled per backend; a program compiled for WebGPU and Vulkan runs on either; a host-built linked list is walked by a Vulkan kernel without arena declarations; and the emitter produces WGSL unchanged (the existing tests pass).

**Depends on:** M22.

**Investigations**

| ID | Investigation |
|---|---|
| I23.1 | ~~Launch overhead and small-kernel throughput on Vulkan against Dawn.~~ **Done** (`tests/bench/roundtrip.c`, RTX 2080): a queued launch takes 0.8 µs on Vulkan against 2.7 µs through Dawn, a launch including completion 4.4 µs against 6.5, and a 4 KiB upload, launch and read back 61 µs against 64. On lavapipe: 0.2 µs against 7.7 queued, and about 50 µs either way including completion. |
| I23.2 | ~~Size added by glslang, and its compile time per kernel.~~ **Done:** glslang is in every Linux program's runtime: about 2 MB of code by its symbols, in binaries of 20 MB of code that are mostly Dawn. Compiling a small kernel takes about 90 ms, the first launch on the RTX 2080 97 ms against 10–20 ms through Dawn. Koi caches the SPIR-V on disk, after which a first launch takes 7 ms. |
| I23.3 | ~~The on-disk pipeline cache's effect on startup.~~ **Done:** small next to glslang: about 1 ms of a first launch on the RTX 2080, none on lavapipe, which compiles through LLVM on every run (110 ms). |
| I23.4 | ~~Reserving GPU address ranges in the host's address space on NVIDIA, Mesa and lavapipe.~~ **Done:** on the RTX 2080 every allocation's range was free and is reserved with `MAP_FIXED_NOREPLACE`; on lavapipe the device address is the driver's own host mapping, so it is reserved already. Other Mesa drivers are untested (no such GPU here). |
| I23.5 | ~~C11 memory orders other than relaxed under the Vulkan memory model.~~ **Done:** fences (`memoryBarrier` with `GL_KHR_memory_scope_semantics`, queue-family scope, buffer and workgroup storage) around Koi's relaxed atomics, in modules compiled with `use_vulkan_memory_model` whose pointer blocks and shared variables are `nonprivate`; seq_cst is acquire-release, since Vulkan's model has no single total order. Generic code stays relaxed-only (WGSL). Message passing holds on the RTX 2080 and lavapipe. |
| I23.6 | ~~Loading `libvulkan` at run time against linking it.~~ **Done:** loaded with `dlopen`, so programs start on machines without a Vulkan loader and fail only when a Vulkan context is asked for (`KOI_ERROR_NO_DEVICE`). |
| I23.7 | ~~The CPU backend's macro, given that the host pass compiles both host code and CPU kernels.~~ **Done:** `__KOI_BACKEND_CPU__` is defined in the host compile, so host code sees it too. The device pass sees the first GPU backend's macro. |

### M24: Metal backend

**Goal:** device code runs on Metal directly, as MSL emitted the way WGSL is, with Metal's own features (User). Research: [R24](../research/r24-metal.md).

**Scope**

- **MSL output** (User), from the emitter split in M23. MSL is C++-based, so pointers, structs holding pointers, byte stores and 64-bit integers are native; there is no `double`.
- **Compiled at run time** by Metal (`newLibraryWithSource`), with no toolchain needed, and cached across runs with binary archives (Claude, I24.2).
- **Pointers are GPU addresses** (Claude, verified in R24): `MTLBuffer.gpuAddress` in the argument block, cast to pointers in MSL. The pass declares the allocations it uses with `useResource` (I24.1). The same restrictions lift as on Vulkan, except `double`; the address reservation from M23 applies.
- **Shared memory by default** (Claude → User): allocations are `MTLStorageModeShared`, so copies are one `memcpy` after waiting for GPU work, and `koi_host_acquire` returns the memory itself. Koi supports only Apple silicon, which always has unified memory.
- **Metal 3 (MSL 3.0) as the base**, with Metal 4 features as extras where the device has them, chosen at run time (Claude → User). M24 adds no Metal 4 API; I24.5 is a written evaluation (Claude → User).
- **Features, in order** (Claude → User):
  1. pointers, 64-bit integers, byte stores, subgroups (SIMD-groups), unified memory;
  2. mesh and object shaders, SIMD-group matrices, tile memory (imageblocks, tile shaders and framebuffer reads on Apple GPUs). Design (Claude → User), mirroring Vulkan's: `__koim_object__` and `__koim_mesh__` with `koim_draw_mesh`, `koim_simdgroup_matrix_*` built-ins, `__koim_tile__` kernels, `koim_color_attachment_read(i)` in fragment shaders, and imageblocks as far as tile kernels need them;
  3. ray tracing: after the release.
- **The runtime's Metal part is Objective-C** (Claude → User), compiled by `koicc` on Apple. Public handles in the C API are opaque pointers holding the Objective-C objects.
- **Metal API** (User: prefix `koim_`, raw and high-level as for every backend, from M23):
  - raw: `koim_init`, `koim_context_create(id<MTLDevice>, id<MTLCommandQueue>)`, `koim_get_buffer`, `koim_set_command_buffer`, the program's own render command encoder (as `koiw_set_render_pass`), `koim_texture2d` and `koim_sampler` parameters (`id<MTLTexture>`, `id<MTLSamplerState>`), `koim_draw` with a `koim_draw_config` of Metal state, and `koim_msl` for inline MSL;
  - high-level: `koim_texture` and `koim_sampler`, `koim_launch`, `koim_malloc` and the other per-backend calls.
- **Graphics:** `__koim_vertex__` and `__koim_fragment__` functions (and generic ones) in MSL, with Koi's implicit passes as render command encoders. Presenting (`CAMetalLayer`) stays the program's job.
- **No macOS CI runner yet** (User, 2026-12-11, replacing the MacBook runner): Metal tests run by hand on the MacBook until a Mac mini is set up as a runner. Mac dependencies come from `tools/fetch-deps.sh`, without Homebrew (Claude → User).
- **Tests:** the runtime and graphics suites on Metal, run by hand on the MacBook; a program compiled for WebGPU and Metal running on either on the Mac; feature-set 2 tests.

**Done when:** the runtime and graphics suites pass on Metal on the M2 (run by hand), and Linux CI still passes.

**Depends on:** M23 (the emitter split, backend selection and the pointer model).

**Investigations**

| ID | Investigation |
|---|---|
| I24.1 | Declaring every allocation with `useResource` (or Metal 4 residency sets) against tracking what a kernel can reach |
| I24.2 | Run-time MSL compile time, and binary archives |
| I24.3 | Where MSL struct layout differs from the host's (`float3`, `half`) |
| I24.4 | Launch overhead on Metal against Dawn's Metal backend |
| I24.5 | Metal 4's command model and shader tensors |

### M25: OpenGL ES 2.0 backend

**Goal:** Koi's graphics API runs on OpenGL ES 2.0, which is much harder to use directly, with compute kernels on the CPU (User). Research: [R25](../research/r25-gles2.md).

**Scope**

- **One combined context** (User): an OpenGL ES 2.0 context is the CPU runtime for compute plus OpenGL ES 2.0 for graphics. `koi_launch` runs kernels on the CPU; `koigles20_draw` draws with GLES. The program creates the window and EGL context (or the canvas on the web) and makes it current; `koigles20_init` wraps it (Claude).
- **Memory** (Claude): device memory is host memory, as on the CPU runtime. Each allocation gets a GL buffer the first time a draw uses it; launches and copies that write an allocation mark it dirty, and a draw uploads dirty allocations it uses.
- **Shaders in strict GLSL ES 1.00** (Claude → User). When compiling for OpenGL ES 2.0, a shader that needs more (unsigned integers, bitwise operators, `while` loops, dynamic indexing outside the cases below, writable pointers) is a compile error with `--koi-backends=gles20`, and left out with its reason (drawing it fails) when `gles20` is a default backend (Claude, as for Vulkan and Metal), and `#ifdef __KOI_BACKEND_GLES20__` gives it a GLES 2.0 version (User, from M23).
- **Shader parameters** (Claude, from R25):
  - `__vertex__` and `__instance__` attribute records become vertex attributes (instancing needs `EXT_instanced_arrays`);
  - by-value parameters, and pointers read as one element, become uniforms, filled from host memory at each draw;
  - pointers that are indexed (`lights[i]`) become float data textures that the shader reads with `texture2D` (User); this needs `OES_texture_float`;
  - textures and samplers become `sampler2D` and `samplerCube`, with sampler state set on the texture.
- **Targets** (Claude → User: the window is in scope): the current EGL surface's framebuffer, and textures through framebuffer objects (several targets with `EXT_draw_buffers`).
- **API** (User: prefix `koigles20_`, raw and high-level as for every backend, from M23): raw: `koigles20_init`, textures as `GLuint` names (`koigles20_texture2d` parameters), the program's current framebuffer as a target, and `koigles20_draw` with a `koigles20_draw_config`; high-level: `koigles20_texture` and the memory calls. Shaders are `__koigles20_vertex__` and `__koigles20_fragment__` (and generic ones); there is no `__koigles20_compute__`, so kernels on a GLES 2.0 context are generic ones run by the CPU runtime.
- **Platforms** (User: all of them):
  - Linux: the system's EGL and GLES (Mesa, NVIDIA);
  - the web: WebGL 1 through Emscripten;
  - macOS: ANGLE on Metal, shipped by Koi (User). ANGLE has no official binaries, so `fetch-deps.sh` takes `libEGL` and `libGLESv2` from a pinned Chrome for Testing build, or builds a pinned ANGLE if those can't give a strict ES 2.0 context (Claude → User, I25.2).
- **Not available:** compute shaders (kernels run on the CPU), multisampled render-to-texture, 3D and array textures, storage textures. (Indirect draws were added after M26: the records are read on the host.)
- **Tests** (Claude): the graphics tests that strict GLSL ES 1.00 allows, on llvmpipe (headless EGL) in CI and in both browsers under WebGL 1, which is the only strict GLES 2.0 implementation in CI (desktop drivers hand back GLES 3.x contexts); a program whose CPU kernel writes vertex data that the next draw uses; diagnostic tests for shaders GLES 2.0 can't run.

**Done when:** the GLES 2.0 graphics tests pass on llvmpipe, in Chrome and Firefox under WebGL 1, and on the Mac through ANGLE (checked in the final Mac cleanup, Claude → User); and an example draws to a window on Linux (EGL with Xlib or Wayland, no new dependency; CI builds it and draws headless, Claude → User).

**Depends on:** M23 (backend selection and the emitter split), M11 (the CPU runtime).

**Investigations**

| ID | Investigation |
|---|---|
| I25.1 | Strict GLES 2.0 contexts through ANGLE (backward-compatible contexts off), on macOS and possibly Linux CI |
| I25.2 | Building ANGLE in `fetch-deps.sh`, or taking it from a pinned Chromium build |
| I25.3 | Cost of re-uploading dirty allocations per draw |
| I25.4 | Which existing graphics tests strict GLSL ES 1.00 allows |

### M26: Unified API

**Goal:** one API over the backends, close to WebGPU, that still lets programs specialize per backend (User). Research: [R26](../research/r26-unified-api.md).

Planned in detail at the start of the milestone (Claude, from the decisions below and the user's rule to decide and record). Decided so far:
- **Built over the four backend APIs** (User): the generic API is a layer over `koiw_`, `koiv_`, `koim_` and `koigles20_`, each complete with its raw and high-level layers first (M23–M25).
- **Everything generic is `koi_`** (User): resource types for textures, samplers and formats; the keywords `__compute__`, `__vertex__`, `__fragment__` and `__device__`; memory and the other helpers; and a context that wraps any backend. The backend APIs keep `koiw_`, `koiv_`, `koim_` and `koigles20_`.
- **Generic code compiles for several backends; one is chosen at run time** (User): the generic keywords and resource types let device code compile for every selected backend, and the generic context runs the kernels compiled for its backend.
- **Generic textures and samplers are opaque Koi objects** (User), made by the generic API's own texture and sampler calls and convertible to native handles. The generic parameter types (`koi_texture2d`) become those handles instead of WebGPU typedefs; programs passing raw WebGPU views move to the `koiw_` types (from M23).
- **Generic code is compiled for every backend in `--koi-backends`** (User; by default all of the target's): a default backend leaves out what it can't translate, with the reason at launch; a backend named explicitly makes it a compile error. Beyond the common subset, code specializes with the per-backend macros from M23 and namespaced device functions.
- **One context type** (User): a generic context is its backend's context, so the backend APIs accept it when the backend matches (`koiv_draw` on a Vulkan-backed `koi_context`).
- **Choosing the backend at run time** (User): `koi_init` takes an optional preference list, `KOI_BACKEND` overrides it, and backends the program wasn't compiled for are skipped. The default order is native first (Claude → User): Vulkan, WebGPU, OpenGL ES 2.0, CPU on Linux; Metal, WebGPU, OpenGL ES 2.0 (ANGLE), CPU on macOS; WebGPU, WebGL 1, CPU on the web.
- **Defaults are the fast configuration** (User): a slower backend, memory tier or fallback is opt-in, never chosen by default when a faster one works.
- **The generic feature set** (Claude → User) is about WebGPU's, in Koi's descriptors. What a backend can't do fails at run time with `KOI_ERROR_UNSUPPORTED`, with a query to check first, except compute on OpenGL ES 2.0, which runs on the CPU (User). Mesh shaders, cooperative matrices, tile memory and the like stay in the backend APIs.
- **Breaking renames before the release** (Claude → User): generic names change freely, with every test, example and document updated and no compatibility aliases.
- **Native handles both ways** (Claude → User): `koi_texture_from_koiv`, `koi_texture_get_koiv` and the like for textures, samplers and buffers, per backend.
- **Koi's own descriptors and enums** (User), not `webgpu.h` types: `koi_format`, blend, compare and the rest, mapped to each backend. A format a backend lacks fails with `KOI_ERROR_UNSUPPORTED`, with a query to check first.
- On OpenGL ES 2.0, a generic context is the CPU runtime for kernels plus GLES for graphics (from M25).
- Queries for the backend, features and limits (Claude, tentative).

**Scope** (Claude), in four pull requests:

1. **Contexts and backend choice.** A public `koi_backend` enum (`KOI_BACKEND_WEBGPU`, `_VULKAN`, `_METAL`, `_GLES20`, `_CPU`) with `koi_backend_name`. `koi_init(order, &ctx)` replaces `koi_init_default`: `order` is a list ending in `KOI_BACKEND_NONE`, or `NULL` for the default order above, and each backend is tried in turn until one gives a device. `KOI_BACKEND` names the one backend to use instead, without falling back. Backends the program wasn't compiled for are skipped: koicc compiles the runtime with the program's `--koi-backends`, and so are backends the runtime lacks. `KOI_BACKEND` naming a backend the program wasn't compiled for is an error. `koi_context_get_backend` is the query (limits follow in the fourth); `koi_device_has` stays the feature query. The test runner sets `KOI_BACKEND=webgpu` for suites that don't name a backend, as they assumed WebGPU was the default.
2. ~~**Generic textures and samplers.**~~ **Done** (decisions in the execution report: Vulkan and Metal have 2D textures and arrays for now, OpenGL ES 2.0 its own formats). `koi_format` (Koi's own enum: the 8-, 16- and 32-bit color formats, `rgb10a2`, `bgra8`, depth and stencil formats), `koi_texture` and `koi_sampler` as opaque Koi objects with `koi_texture_create` / `_destroy` / `_write` / `_read` / `_clear`, `koi_sampler_create` with Koi's filter, address mode and compare enums, and each made on the current context's backend through its high-level layer. The generic parameter types (`koi_texture2d`, `koi_sampler`, ...) become those objects' handles; the runtime turns a handle into the backend's native one at each launch and draw. Native handles go both ways: `koi_texture_get_koiw`, `_get_koiv`, `_get_koim`, `_get_koigles20`, and `koi_texture_from_*` (likewise for samplers). Programs passing raw WebGPU views use the `koiw_` types.
3. ~~**Generic draws.**~~ **Done** (decisions in the execution report: the generic graphics suite is the new `tests/run/gdraw.c`, while `graphics.c` and `textures.c` stay tests of the WebGPU API; Vulkan draws to level 0 and layer 0 for now). `koi_draw`, `koi_draw_prepare` and `koi_draw_depth_only` with `koi_draw_config` (Koi's enums for primitives, culling, compare, blend factors and operations, stencil operations, index formats; color targets are `koi_texture`s with a mip level and layer) on every backend, through the backend's raw draw. The generic graphics tests (`graphics.c`, `textures.c`, the triangle examples) move to the generic API and run on WebGPU, Vulkan, Metal and, where GLSL ES 1.00 allows, OpenGL ES 2.0.
4. ~~**Done.**~~ **Done** (decisions in the execution report: the examples of a backend's own API, `triangle_raw.c` and `gles/window.c`, stay on it; the CPU runtime reports WebGPU's portable limits). README and examples on the generic API, the generic test matrix in CI, `koi_context_get_limits` (`koi_limits`: the largest 2D texture, workgroup size and invocations, workgroup memory, and the subgroup sizes), and the done check.

**Done when** (Claude): the generic runtime and graphics suites pass on WebGPU (Dawn on Vulkan and lavapipe), Vulkan (RTX 2080 and lavapipe), OpenGL ES 2.0 (llvmpipe, and WebGL 1 in Chrome for the tests GLSL ES 1.00 allows) and the CPU runtime in Linux CI; on Metal and WebGPU on the Mac in the final Mac cleanup; one program compiled with the defaults runs on each backend by `KOI_BACKEND` alone; and every example uses the generic API.

**Depends on:** M25.

### M27: Optional WebGPU

**Goal:** WebGPU is a backend like the others, not a dependency: `koi.h` builds without `<webgpu/webgpu.h>`, programs that leave WebGPU out don't link Dawn, and Koi itself builds without Dawn (User: "Right now WebGPU is a required dependency, it is not guarded in koi.h").

Decided (User, from the questions at the start of the milestone):
- **The switch is `KOI_NO_WEBGPU`**, as `KOI_NO_VULKAN`, `KOI_NO_METAL` and `KOI_NO_GLES20`, and `koi.h` defines `KOI_WEBGPU` when WebGPU is on.
- **On by default when its headers are found** (`__has_include(<webgpu/webgpu.h>)`; always under Emscripten, whose port has them).
- **`koicc --koi-backends` without `webgpu` defines `KOI_NO_WEBGPU`** and doesn't link Dawn. A CPU-only program then links with the C compiler and no C++ library; a Vulkan-only one needs only glslang.
- **`cmake -DKOI_WEBGPU=OFF` builds Koi without Dawn**: nothing of Dawn's is fetched, built or installed, koicc leaves `webgpu` out of its defaults, and the tests that need WebGPU aren't registered.
- **Its own milestone**, M27; the release becomes M28.

**Done when** (Claude): the full suites pass as before with WebGPU on; programs build and run with `--koi-backends=cpu`, `gles20,cpu` and `vulkan,cpu` without Dawn's headers or library; a `-DKOI_WEBGPU=OFF` build passes its suite in CI.

Added during the milestone (User: "koicc should not link dawn, the user of koicc should be able to link their own implementation of WebGPU, either Dawn or wgpu_native" / "Or, there should be an option to not link it"; the answers to the questions, User: wgpu-native support in this PR, Claude's suggestions for the rest):
- **`--koi-webgpu-lib=dawn|none`** (`KOI_WEBGPU_LIB`): with `none`, koicc links no WebGPU library and the program links its own. Dawn stays the default.
- **`--koi-webgpu-include=DIR`** (`KOI_WEBGPU_INCLUDE`): the `webgpu.h` that every compile pass and the cached runtime use. It is part of the runtime's cache key, and it implies `--koi-webgpu-lib=none`.
- **wgpu-native support in `koi.h`**, in this PR rather than a milestone of its own. Its suites are on Linux with the GPU and on lavapipe.
- **The web is unchanged** (emdawnwebgpu).

**Depends on:** M26.

### M28: Builds without koicc

**Goal:** a project written with Koi builds with a vanilla C compiler (clang or gcc), without koicc or Koi's LLVM, and one runtime serves any number of libraries built with Koi (User: "allow users of libraries created with koicc to use them without needing to compile using koicc" / "I want a user to be able to use a koi project with vanilla clang").

**Background** (Claude, measured before planning): koicc already compiles each file in three steps, and only the first needs Koi's Clang: `koi-device` writes a C stub (the shaders as string constants, the kernel descriptors, the launch functions and a constructor that registers them with the runtime), then the host compiler compiles the unchanged source and the stub. A stub generated once and compiled by the system's clang 21 or gcc 15, with the source, a runtime from `koi.h` and `main.c`, ran on WebGPU, Vulkan and the CPU. What stands in the way is that the runtime needs koicc's flags (`-D_GNU_SOURCE`, `-std=gnu11`), host code needs `-D__KOI_BACKEND_CPU__`, the stub is generated for one backend set and one target (sizes such as `long`'s and the target's `#ifdef`s are fixed in it), Vulkan needs glslang at run time, and the runtime accepts only modules of its own ABI.

Decided (User, from the questions at the start of the milestone):
- **Generated sources, as protobuf or bison** (User: keep embedding): shaders stay embedded in C, not in a separate `.koi` file. The author generates `foo.koi.c` for each `foo.c` that has device code; consumers compile both with any C compiler. Koi's checks run when the file is generated; builds from generated files skip koicc's checks across files.
- **The command is `koicc --koi-emit=DIR foo.c`**, writing `DIR/foo.koi.c` after the usual checks.
- **The author decides where generated files live**, in the repository or only in source releases. Each records a hash of its source, and koicc warns when one is stale.
- **One portable file per source.** Whatever the consumer's compiler can compute (the CPU call frame, host struct layouts) is written as `sizeof` and `offsetof`. What is fixed in the shaders (a `long` parameter's width, a struct's layout on the device) is checked by `_Static_assert`s that name the source to regenerate. Fixed-width types (`int64_t`) in kernel signatures keep a file portable everywhere.
- **Every backend in every file**: WGSL, SPIR-V, MSL and GLSL ES, each under `#ifndef KOI_NO_<NAME>`. A consumer chooses backends with the same `KOI_NO_*` defines as koicc users. `koi-device` already writes MSL on Linux.
- **SPIR-V is compiled when the file is generated** (also for programs koicc builds), so neither consumers nor koicc programs link glslang or SPIRV-Tools, if nothing needs GLSL compiled at run time (I28.2). MSL stays source, which Metal compiles with no library; WGSL has no binary form.
- **Device code is resolved per library, at generation and at link** (User, option 1 of three, after I28.2): a kernel's code includes device functions and structs from other files of the program, which the runtime found by name across every registered module. That kept SPIR-V from being compiled per file, and two libraries defining the same name differently couldn't share a runtime (I28.3). Instead, a link step resolves every kernel's items within a set of files: the files of a program when koicc links it, or the files of a library given together to `koicc --koi-emit`. Its output, a generated link file, holds each kernel's resolved items for WGSL, GLSL and MSL, and its SPIR-V. The runtime stops looking items up by name and no longer links glslang. A device function called from outside the set is an error at the link step; libraries share host APIs, not device code.
- **The runtime builds with any C11 compiler and no extra flags**: `#define KOI_IMPLEMENTATION` before `#include <koi.h>` in one file, with no `_GNU_SOURCE` or `-std=gnu11`. The install includes a one-line `koi.c` that does that.
- **One runtime, many libraries**: libraries built with different Koi versions share one runtime and one context. Until the release, a module must match the runtime's ABI exactly; from the release on, the runtime accepts modules from every earlier release.
- **CPU kernels on by default in host code**: `koi.h` defines `__KOI_BACKEND_CPU__` unless `KOI_NO_CPU` is defined.
- **A CMake helper for authors**, `koi_generate(target ...)`, which runs `koicc --koi-emit` and adds the generated files. Consumers need nothing of Koi's but `koi.h` (and `koi.c`).
- **Its own milestone**, M28; the release becomes M29.

**Scope** (Claude), in five pull requests:

1. ~~**A runtime any compiler builds.**~~ **Done** (decisions in the execution report: koicc no longer passes `_GNU_SOURCE`, so the full suites build the runtime as vanilla builds do; the runtime is warning-free under `-Wall -Wextra` for every backend set). `koi.h` without the `_GNU_SOURCE` and GNU C requirements (what needs them is declared or replaced), the installed `koi.c` and `koi.m`, and `__KOI_BACKEND_CPU__` by default.
2. ~~**Device code linked ahead, and SPIR-V.**~~ **Done** (decisions in the execution report: the link step is in `koicc`, which links glslang, rather than `koi-device`; atomics' device needs come from the SPIR-V's capabilities). Each object's note carries its items and kernels for every backend. A link step reads the notes of a set of objects, resolves each kernel's items within the set, and writes a link file: the items each kernel uses, per backend, and its SPIR-V, assembled as the Vulkan runtime assembles it now. The device-specific part of that GLSL (the null page for lavapipe) becomes a specialization constant. A module registers its link data with the source hash of each kernel, so a kernel finds its own; the runtime no longer finds items by name or compiles GLSL. koicc runs the link step when it links a program (cached like the runtime), so programs no longer link glslang.
3. ~~**Portable generated files.**~~ **Done** (decisions in the execution report: the stub is the generated file, with each backend under the guards `koi.h` sets from `KOI_NO_<NAME>` and the platform; asserts only for what a file's device code fixes; a set missing a device function is an error). Every backend in each file under `KOI_NO_*`; host-side sizes and offsets as `sizeof` and `offsetof`; `_Static_assert`s for what the shaders fix; `koicc --koi-emit=DIR a.c b.c ...` writing a `.koi.c` per source and one link file for the set, with the source hash and the stale-file warning.
4. ~~**One runtime, many libraries.**~~ **Done** (decisions in the execution report: kernels find their device code by a hash of their file's text, not its path; nothing else needed keeping apart; `koi_init_shared` instead of acquire and release; generated files check their ABI when compiled). What the runtime still shares across modules (printf and assert format ids, texture formats) kept apart per library (I28.3; items are done in 2); the ABI rule above; libraries that use the current context instead of making their own.
5. ~~**CMake helper, docs and the done check.**~~ **Done** (decisions in the execution report: generated files kept in the source tree are used as they are without koicc; a static library's link file is pulled in by its stubs). `koi_generate`, the README section on shipping a Koi library, and the tests below.

**Done when** (Claude): a test library with kernels on every backend, generated once, builds with the system's clang and gcc (no koicc, no Koi LLVM, no glslang) together with a program that uses it, and runs on WebGPU, Vulkan, OpenGL ES 2.0 and the CPU in Linux CI, and on Metal in the final Mac cleanup; two such libraries built separately share one runtime and one context in one program; a generated file compiled for a target its `_Static_assert`s rule out fails to compile with the message; the full suites pass as before with koicc.

**Depends on:** M27.

**Investigations**

| ID | Investigation |
|---|---|
| I28.1 | What in the runtime needs `_GNU_SOURCE` or GNU C (`dl_iterate_phdr`, `pthread` extensions, statement expressions), and a portable replacement for each |
| I28.2 | What the Vulkan runtime builds into GLSL at run time (shared items, device features, print buffers, argument blocks), and whether all of it can be compiled ahead |
| I28.3 | Which names the runtime matches across modules (shared items, formats, kernel names), and how to keep libraries from colliding |
| I28.4 | Which values in a stub depend on the target, and which of them the consumer's compiler can compute |
| I28.5 | SPIR-V size in stubs against GLSL source, and the effect on startup time |

### M29: Runtime shader hooks

**Goal:** a program's users plug their own shader code into the program's kernels and shaders at run time, on every backend, with no compiler in the runtime but Koi's own (User: "I want a feature where users can include custom shader code into existing shaders at runtime").

The decisions below come from the design discussion; the scope is planned at the start of the milestone (Claude).

![A hook point: koicc emits each backend's code with the default hook in a marked slot, and the runtime compiles the user's hook and replaces it](diagrams/hooks.svg)

**Background** (Claude): on three of the four GPU backends, Koi already compiles source at run time: Metal compiles MSL with `newLibraryWithSource`, WebGPU compiles WGSL in `createShaderModule`, and OpenGL ES 2.0 compiles GLSL ES with `glShaderSource`. Vulkan takes only SPIR-V, which koicc compiles ahead (M28). Skia's runtime effects (`SkRuntimeEffect`) are the model: users write SkSL, a restricted GLSL-like language, against fixed entry points (`half4 main(float2 coords)` for a shader). Their inputs are uniforms and child effects (`child.eval(coords)`), and images reach them only as child shaders. Skia's own compiler emits GLSL, MSL, WGSL and SPIR-V directly, with no glslang, and its CPU rasterizer runs the same code in an interpreter. Skia builds every shader at run time, so the user's code joins the program before compiling. Koi's kernels are compiled ahead, so the runtime must put the user's code into code koicc emitted.

Decided (User, from the design discussion; Claude's suggestions marked):
- **Hook points** (Claude → User): a kernel or shader declares a hook, a function with a fixed signature and a default body. The runtime replaces the body with the user's code and builds a variant of the pipeline. A program that sets no hook runs the default code unchanged.
- **Declared with `__hook__`** (Claude → User) on a device function with a body, which becomes the default. Its texture slots and uniforms' size limit are attributes (`koi_hook_textures(...)`, `koi_hook_uniforms(bytes)`). See [the example](#m29-example).
- **Hooks are bound on the context and per draw or launch** (Claude → User): `koi_hook_bind(point, hook)` sets a hook point's hook for every later draw and launch, and a hook given to one draw or launch overrides it for that call.
- **The hook language is valid Koi C** (Claude → User; User: "Stay valid koi C"): a subset of Koi device code, so a hook can be pasted into device code or compiled on the host with `koi.h` to test it. It has Koi's scalar, vector and matrix types (`koi_f32_4`), and vector math is functions (`koi_mul`, `koi_lerp`), not operators. Koi's own compiler in the runtime compiles it; that compiler is written from scratch (Claude → User, after comparing chibicc and TinyCC, below).
- **Swizzle functions** (User: "we should have functions that work for swizzling. These should work in hooks and normal Koi C on all platforms"): Koi C gets swizzles as functions, in device code on every backend, on the host and in hooks. Suggested names (Claude, tentative): `koi_xyz(v)`, `koi_wzyx(v)` and every other pattern of two to four of `x`, `y`, `z`, `w` for reading, as `_Generic` macros over typed functions (`koi_f32_4_swizzle3(v, 0, 1, 2)`, with constant indices); `koi_with_xy(v, u)` returns `v` with those components replaced. The device pass emits each backend's own swizzle (`v.xyz`). They don't depend on hooks, so they can come first in the milestone.
- **OpenGL ES 2.0's limits** (Claude → User; User: "this makes it work for GLES20 also"): loops with constant bounds, no recursion, no pointers.
- **A hook reads its parameters, its uniforms, child hooks and textures, but not buffers** (Claude → User). Later (User, for koivg's effects): buffer slots, read and write, like texture slots; see "Buffer slots in hooks" in the execution report. **Textures are whitelisted** (User) **through texture slots** (Claude → User): the hook point declares named texture slots in the program's source, which koicc needs anyway to reserve their bindings in the templates. The program binds a `koi_texture` to each slot, and user code names slots, never textures.
- **Vulkan's SPIR-V comes from a template koicc prepares** (User: option 2 of two, "I want to be able to hook user code in at runtime"): koicc emits each kernel or shader with a hook as a complete SPIR-V module using the default body, plus a table that lets the runtime swap the hook function without a general SPIR-V linker. The other option, linking a separately compiled module into ordinary SPIR-V, needs ID renumbering and type merging (SPIRV-Tools' `spirv-link` does this, at its size).
- **WGSL, MSL and GLSL ES keep the default hook in a marked slot**, and the runtime replaces the slot's text with the user's code translated to that language.
- **The CPU backend runs hooks in a bytecode interpreter** (Claude → User). The CPU backend runs code compiled ahead by the C compiler, so it can't splice code in.
- **Hooks in compute kernels, vertex shaders and fragment shaders** (Claude → User).
- **Loops can't run away** (Claude → User): loop bounds are constants, and the total iterations a hook can run are capped (the program sets the cap; 4096 by default), both checked when compiling.
- **Opt-in with `KOI_HOOKS`** (Claude → User): the hook compiler is in `koi.h`'s implementation only when `KOI_HOOKS` is defined, so programs without hooks don't carry it.
- **Variants can be built ahead**, with `koi_hook_prepare` (Claude → User), so programs can avoid a stall the first time a variant is used.
- **Its own milestone, M29, before the release** (Claude → User); the release becomes M30.

**Design sketch** (Claude; as built, with the decisions in the execution report):
- **Vulkan's template is the module koicc compiles** (no table): its GLSL keeps, though nothing calls them, helpers that read the hook point's uniforms and sample its slots (`koi_hkh_*`; glslang's keep-uncalled option). The runtime finds the hook function and the helpers by their names, reuses the module's types, adds new types, constants and the `GLSL.std.450` import where the module lacks them, writes the hook's functions with new IDs from the bound, and replaces the hook function's body ([I29.1](#m29-investigations)).
- **Uniforms** go in the kernel's or shader's arguments, after its own, as an array of `koi_f32_4` per hook point (WebGPU's argument struct, Vulkan's push constants or argument block, Metal's `KoiArgs`, GLSL ES uniforms), so a hook needs no new bindings. The compiler reads each uniform at its offset in that array; a child's uniforms follow its parent's.
- **Children** are compiled the same way, as more functions.
- **Variants are cached by each hook's identity and generation** (and its children's), per backend, so setting a uniform or a texture never recompiles.
- **Compile errors** are returned by `koi_hook_create` with a line, a column and a message.

**Compiler: written from scratch** (Claude → User; User: "Maybe even look at minicc if we could just plug our own backends into it, or if making it from scratch is easier" / "Look at tinycc too"). The two small C compilers meant (User: "I was thinking chibicc and tinycc") were checked:
- **chibicc** (MIT, about 8,500 lines; parser, types and tokenizer about 4,500): a clean recursive-descent parser that builds an AST with structured `if` and `for` nodes, which suits WGSL, MSL and GLSL ES text and structured SPIR-V. But it is a command-line compiler, not a library: errors call `exit(1)`, it never frees memory (by design), and its state is global, so it can't compile twice in one process or on two threads. It lowers arrays and member access to pointer arithmetic, which the shader languages can't express. It has no vector types, swizzles or matrices, and its preprocessor and most of C (pointers, unions, `goto`, varargs) would be removed.
- **TinyCC** (LGPL 2.1, about 22,000 lines including x86-64 and arm64 code generators; only some authors agreed to relicense under MIT): a real library (`tcc_new`, `tcc_compile_string`, `tcc_delete`, errors by `longjmp`). But it compiles in one pass with no AST: the parser calls the code generator directly, and loops and `if`s arrive at the backend as conditional jumps (`gvtst`, `gjmp`, `gsym`). SPIR-V and the text languages need structured control flow, so a backend would have to rebuild the structure from jumps. The LGPL also doesn't fit `koi.h`, a single header under MIT, and TinyCC lacks vector types too. As a JIT for CPU hooks (instead of the interpreter) it would be fast, but only as an opt-in library loaded at run time, and not on wasm.

The hook language is small (declarations, expressions, `if`, bounded `for`, `return`, calls to the math library, vector constructors and swizzles), so a tokenizer, parser and type checker written for it, structured like chibicc's, is less work than cutting either compiler down and adding vectors. It builds an AST that every emitter (WGSL, MSL, GLSL ES, SPIR-V, bytecode) walks.

**Depends on:** M28.

**Example** <a id="m29-example"></a> (Claude → User; the names are tentative until the milestone is planned)

The program declares the hook point and calls it like any device function:

```c
/* The body is the default. Two texture slots are whitelisted, with up to 256 bytes of uniforms. */
__hook__ koi_hook_textures(albedo, detail) koi_hook_uniforms(256)
koi_f32_4 surface(koi_f32_2 uv, koi_f32_4 base) {
  return base;
}

__fragment__ koi_f32_4 fs(Varyings in, koi_texture2d tex, koi_sampler s) {
  koi_f32_4 t = koi_texture2d_sample(tex, s, in.uv);
  return surface(in.uv, koi_mul(t, in.color));
}
```

The user's code, a string the program loads at run time, defines the same function. It can name only the declared slots:

```c
koi_hook_uniform float strength;
koi_hook_uniform koi_f32_4 tint;

koi_f32_4 surface(koi_f32_2 uv, koi_f32_4 base) {
  koi_f32_4 d = koi_hook_sample(detail, koi_scale(uv, 8.0f));
  koi_f32_4 c = base;
  for (int i = 0; i < 4; i++) /* constant bounds only */
    c = koi_with_xyz(c, koi_lerp(koi_xyz(c), koi_mul(koi_xyz(d), koi_xyz(tint)), strength * 0.25f));
  return c;
}
```

The program compiles it, binds textures and uniforms, and binds the hook:

```c
koi_hook *h;
koi_hook_error err;
if (koi_hook_create(surface, user_src, &h, &err) != KOI_SUCCESS) {
  fprintf(stderr, "material.koi:%d:%d: %s\n", err.line, err.column, err.message);
  return 1;
}
koi_hook_set_texture(h, "detail", noise, sampler); /* only declared slots */
koi_hook_set_f32(h, "strength", 0.5f);              /* never recompiles */
koi_hook_set_f32_4(h, "tint", koi_f32_4_make(1.0f, 0.8f, 0.6f, 1.0f));
koi_hook_prepare(h);         /* optional: compile every shader that calls surface now */

koi_hook_bind(surface, h);   /* later draws and launches that call surface use h */
CHECK(koi_draw(vs, fs, config, (dverts, 0.9f), (tex, s)));
koi_hook_bind(surface, NULL); /* back to the default body */
koi_hook_destroy(h);
```

Child hooks work like texture slots: the hook point declares `koi_hook_children(pattern)`, the program binds a `koi_hook *` to it, and user code calls `pattern(uv)`.

**Scope** (Claude, tentative), in six pull requests:

1. ~~**Swizzle functions.**~~ **Done** (decisions in the execution report: patterns a vector can't take don't compile; `with` is a select, so arguments are evaluated once). `koi_xyz`, `koi_with_xy` and the rest, by index and typed, generated with the other vector functions; each device emitter writes its language's swizzle, and a select (`select`, `mix` with a `bvec`, or a helper on OpenGL ES 2.0) for `koi_with_*`.
2. ~~**Hook points in koicc.**~~ **Done.** `__hook__` with its attributes, checked like other device functions; the default body in a marked slot in the WGSL, MSL and GLSL ES; the SPIR-V template and its table; each hook point's signature, slots and uniform size in the generated and link files; the runtime's registry of hook points, with `koi_hook_bind(point, NULL)` and the default code everywhere.
3. ~~**The hook compiler, for the text backends.**~~ **Done.** `KOI_HOOKS`; the tokenizer, parser and type checker for the hook language, its limits and errors; `koi_hook_create`, uniforms, `koi_hook_bind`, the per-draw and per-launch override, `koi_hook_prepare` and the variant cache; WGSL, MSL and GLSL ES output into the slots.
4. ~~**Vulkan.**~~ **Done.** SPIR-V output for the hook language and the template swap ([I29.1](#m29-investigations)).
5. ~~**The CPU backend.**~~ **Done.** The bytecode, its interpreter, and the CPU backend's hook points calling it ([I29.3](#m29-investigations)).
6. ~~**Texture slots, child hooks and the done check.**~~ **Done.** Slots and children on every backend, the README section, an example, and the tests below.

**Open questions:** none.

**Investigations** <a id="m29-investigations"></a>

| ID | Investigation |
|---|---|
| I29.1 | What a hook function can add to a SPIR-V module beyond the template's types (capabilities such as `Float16`, new types, extended instructions), and whether koicc can declare all of it ahead |
| I29.2 | Time to build a variant on each backend, and how much each backend's pipeline cache saves |
| I29.3 | The interpreter's speed against compiled CPU code, for typical hooks |
| I29.4 | The hook compiler's size in a program, with every emitter |

Results (Claude, measured on the Linux machine and the Mac):
- **I29.1**: nothing needs declaring ahead. The hook language has no 16-bit types, so it needs no new capabilities; the runtime adds the types and constants it uses and the `GLSL.std.450` import when the module lacks them. Resources are the template's: the hook reaches them through the helpers koicc keeps.
- **I29.2**: compiling a hook takes 0.02–0.05 ms. Building a variant: Vulkan about 8 ms (the SPIR-V and the compute pipeline, on Mesa), WebGPU about 7 ms on its first launch (Dawn on Vulkan), Metal 0.2 ms (Metal caches compiled shaders itself). Pipelines are cached per variant for the program's life; no on-disk cache was added.
- **I29.3**: the interpreter runs a typical hook (a loop of 8 `sinf`) about 5 times slower than the compiled default (62 ms against 12 ms for a million calls on one core).
- **I29.4**: about 105 KB of x86-64 code at `-O2` (the runtime's text grows from 302 KB to 408 KB with `KOI_HOOKS`), with every emitter and the interpreter.

**Done when** (Claude, tentative): a program with hook points in a compute kernel and a fragment shader runs hooks given as source at run time (with uniforms, a child hook and a whitelisted texture) on WebGPU, Vulkan, OpenGL ES 2.0 and the CPU in Linux CI, and on Metal in the Mac cleanup; a hook whose source is its default body gives the same results as the default code; a program that doesn't define `KOI_HOOKS` is unchanged; invalid hook source fails with the line and the message.

### M30: OpenGL ES 3.0 and WebGL 2 backend

**Goal:** a backend that works like OpenGL ES 2.0's ([M25](#m25-opengl-es-20-backend)) on OpenGL ES 3.0 and WebGL 2, whose shader language, GLSL ES 3.00, takes device code that GLSL ES 1.00 can't (User: "This backend should function similarly to the GLES2.0 backend, but support WebGL and GLES3.0").

**Background** (Claude): the request comes from koivg, the vector graphics library built with koicc. koivg is adding a renderer in the style of vello_hybrid: the CPU processes and bins paths, and a vertex and fragment pass rasterizes them into a texture and composites. It wants that renderer written once in Koi C, sharing code between host and device, and running on WebGL 2 and inside GL programs such as Raylib. GLSL ES 1.00 can't take koivg's shared code: it has no unsigned integers, no bitwise operators, no `while` or `switch`, and indexing only by loop counters. M25's data textures are also float textures, exact only to 2^24, and koivg's data is bit-packed 32-bit words. GLSL ES 3.00 has all of these, and OpenGL ES 3.0 adds integer textures read with `texelFetch`, instancing, several render targets and `in`/`out` variables. It still has no compute shaders or storage buffers, so kernels still run on the CPU.

![The OpenGL ES 3.0 backend: koicc emits GLSL ES 3.00 next to GLSL ES 1.00, and the runtime draws with it on EGL, WebGL 2, ANGLE or a host's GL context](diagrams/gles30.svg)

Decided (User, from the design questions; Claude's suggestions marked):
- **Like the OpenGL ES 2.0 backend**: a context is the CPU runtime for kernels plus OpenGL ES 3.0 for draws, device memory is host memory uploaded to GL buffers and textures when a draw uses it, and the program makes its context (or canvas) current for Koi to wrap.
- **OpenGL ES 3.0 and WebGL 2.**
- **The OpenGL ES 2.0 and WebGL 1 backend stays**, but **emitting it becomes opt-in** (User: "make emitting gles 2.0 opt-in instead of by default. The default should emit code compatible with GLES 3.0"). koicc's default backends include `gles30` and leave out `gles20`; a program that wants OpenGL ES 2.0 or WebGL 1 names `gles20` in `--koi-backends`. This changes M26's rule that the defaults are all of the target's backends.
- **The name `gles30`** (Claude → User): `--koi-backends=...,gles30`, `__KOI_BACKEND_GLES30__`, `KOI_NO_GLES30`, `KOI_BACKEND_GLES30`, and the API prefix `koigles30_` with raw and high-level layers as `koigles20_`'s. Shaders are `__koigles30_vertex__` and `__koigles30_fragment__`, or generic ones.
- **Data textures of 32-bit words for every type** (Claude → User): a pointer the shader indexes becomes an `RGBA32UI` texture of the allocation's words, read with `texelFetch` and bit-cast (`uintBitsToFloat`). Floats, integers and packed data are then bit-exact, structs keep the host's layout, and `OES_texture_float` isn't needed. Pointers read as one element and by-value parameters stay uniforms, as on M25.
- **Desktop OpenGL 3.3 core in this milestone** (Claude → User), for programs such as Raylib on the desktop, which uses it through GLFW (and CGL on macOS), not EGL. It is a kind of `gles30` context, not another backend: the runtime puts `#version 330 core` in place of `#version 300 es`, and loads GL through a loader.
- **Drawing into a host's GL context** (Claude → User): `koigles30_init` takes an optional function loader (`glfwGetProcAddress`), and Koi draws into the current context, OpenGL ES 3.0, WebGL 2 or OpenGL 3.3 core, with no EGL. Draws can target a framebuffer the host names (`GLuint`) as well as Koi's textures.
- **The GL state a draw changes is documented, and restoring it is opt-in** (Claude → User), since restoring by default would read state back at every draw. Hosts that cache GL state (Raylib's `rlgl`) reset their cache after Koi's draws, or turn restoring on.
- **An OpenGL ES 3.0 context runs `gles30` code only** (Claude → User), not code compiled only for `gles20`. Programs that also want WebGL 1 compile for both.
- **Its own milestone, M30, before the release** (Claude → User); the release becomes M31.

Decided while building (Claude):
- **Namespaces stay strict.** `__koigles20_` code is compiled for `gles20` only and `__koigles30_` code for `gles30` only, as the decision above has it; the two APIs' types (`koigles20_texture2d`, `koigles30_texture2d`, ...) are the same ones, so either is taken in either's code.
- **Depth and stencil formats stay renderbuffers** on OpenGL ES 3.0, as on 2.0 (OpenGL ES 3.0 can't read depth back, and Koi's GL shaders have no comparison sampling): `depth24plus`, `depth32float` and `depth32float-stencil8` join them.
- **Textures on OpenGL ES 3.0** take every generic format but the bgra ones, as sized formats, with 2D arrays (a 2D texture with more than one layer) and 3D textures; reads and kernels' read-backs take the unorm8, float and integer formats at any level, in their texels' own layout.
- **A fix outside M30**: a scalar `koi_vertex_field(uint32)`, `(sint32)` or `(float32)` had a WGSL type name (`u32`) in Vulkan's GLSL and in MSL; they are `uint`, `int` and `float` now.
- **After M30 (a program's report, User: fix all of it)**: the packed formats in GLSL ES 3.00 shaders, as their words; a pointer index that reads another pointer; device functions that index the pointers a shader passes them (a copy of the function for each set of them, on both GL backends), which `&p[i]` in them also takes; `KOI_TEXTURE_2D_ARRAY`, a 2D array even with one layer, and on OpenGL ES 3.0 a copy of a texture of the other kind for 2D and 2D array parameters; reads clearing GL errors left by earlier calls, and with `KOI_DEBUG` draws checking after their bindings; `KOI_GL_DEBUG` for the driver's messages; one- and two-word elements sharing data texture texels; and a draw that made or uploaded a second data texture binding it to the first one's unit (found by the program's reduced test, now `test_gdraw3_strips`).

**Also proposed** (Claude, tentative):
- **The emitter is the GLSL ES 1.00 emitter with a GLSL ES 3.00 mode**: the same parameter mapping, with GLSL ES 1.00's limits lifted (`uint`, bitwise operators, `while`, `do`, `switch`, dynamic indexing of local arrays), `in` and `out`, `texture`, and fragment outputs with locations. A generic shader is compiled for each of `gles20` and `gles30` that are selected, each with its own limits.
- **Vertex input**: instancing without an extension, and integer attributes (`glVertexAttribIPointer`).
- **Targets**: the current framebuffer, a host's framebuffer, or textures through framebuffer objects, with up to the context's draw buffers (at least 4). Float targets (`rgba16float`, `rgba32float`) need `EXT_color_buffer_float` on OpenGL ES 3.0 and WebGL 2 (core in OpenGL 3.3); a query reports them. Integer formats are renderable.
- **Textures**: the generic API's formats that OpenGL ES 3.0 has (integer, sRGB and depth formats included), 2D textures and arrays, and sampler objects for sampler state.
- **Platforms**, as M25's: Linux through the system's EGL and GLES (Mesa, NVIDIA); the web through Emscripten with a WebGL 2 context (`majorVersion = 2`); macOS through the ANGLE that M25 ships, whose OpenGL ES 3.0 runs on Metal; and hosts' OpenGL 3.3 core contexts on Linux and macOS.
- **The default backend order** puts OpenGL ES 3.0 before 2.0: Vulkan, WebGPU, OpenGL ES 3.0, OpenGL ES 2.0, CPU on Linux; Metal, WebGPU, OpenGL ES 3.0, OpenGL ES 2.0, CPU on macOS; WebGPU, WebGL 2, WebGL 1, CPU on the web. (OpenGL ES 2.0 is tried only when the program was compiled for it.)
- **Hook points** ([M29](#m29-runtime-shader-hooks)) work in its shaders: hooks become GLSL ES 3.00 text, and kernels on its contexts run hooks in the interpreter.
- **Not available**: compute shaders (kernels run on the CPU), storage buffers and textures, writes through pointers in shaders, and transform feedback.

**Open questions:** none.

**Scope** (Claude, tentative), in five pull requests:

1. **The emitter.** The GLSL ES 3.00 mode, its parameters and word data textures, `__KOI_BACKEND_GLES30__`, koicc's `gles30` backend in the defaults and `gles20` out of them; the device error tests for what it can't take.
2. **The runtime on Linux.** The `koigles30_` API and the generic context on EGL with OpenGL ES 3.0: memory and word data textures, draws, targets, textures and samplers; the generic graphics tests on llvmpipe.
3. **The web.** WebGL 2 through Emscripten, and the browser tests in Chrome and Firefox.
4. **Hosts' contexts.** The loader, OpenGL 3.3 core contexts, host framebuffers, the list of the state a draw changes and the opt-in to restore it. A test makes a desktop OpenGL 3.3 core context itself (EGL with `EGL_OPENGL_API` on Mesa), draws its own content around Koi's draws, and checks the state Koi leaves (Claude → User: Mesa, no Raylib in CI).
5. **Hooks and the done check.** Hook points in `gles30` shaders, README, an example, and the done check.

**Investigations**

| ID | Investigation |
|---|---|
| I30.1 | Which of the generic graphics tests GLSL ES 3.00 takes, and what it still can't |
| I30.2 | The cost of word data textures (`texelFetch` per word, bit casts) against M25's float textures, on llvmpipe and in browsers |
| I30.3 | The cost of reading and restoring GL state per draw, on Mesa, ANGLE and WebGL 2 |
| I30.4 | The same GLSL ES 3.00 body as `#version 330 core` on Mesa and on macOS's OpenGL 4.1 core, and ANGLE's OpenGL ES 3.0 on the Mac |

**Done when** (Claude, tentative): the generic graphics tests that GLSL ES 3.00 takes pass on llvmpipe (EGL), in Chrome and Firefox under WebGL 2, and on the Mac through ANGLE in the Mac cleanup; a shader using unsigned integers, bitwise operators, `switch` and indexed word data draws the same on `gles30`, Vulkan and WebGPU; programs compiled with the default backends emit no GLSL ES 1.00, and the OpenGL ES 2.0 suites pass as before with `gles20` named; and the host-context test passes on Mesa's OpenGL 3.3 core.

**Depends on:** M25, M26, M29.

### M31: Direct3D 12 backend

**Goal:** device code runs on Direct3D 12, as HLSL compiled to DXIL, with its own `koid12_` API like Vulkan's and Metal's, developed and tested on Linux before Koi runs on Windows (User: "Would you be able to develop a D3D12 backend on this Linux computer somehow?", then "Go for it").

**Background** (Claude, from a spike on 2026-12-23): D3D12 can be developed on Linux. vkd3d-proton (D3D12 on Vulkan, the layer Proton uses) also builds as a Linux library, `libvkd3d-proton-d3d12.so`, which takes D3D12 calls from a Linux program with no Wine. A C program through it ran a DXC-compiled compute shader at shader model 6.6 on the RTX 2080, and on lavapipe at feature level 11_0 (where vkd3d-proton reports shader model 6.0, though the 6.6 shader ran; I31.1). The same program built for Windows with llvm-mingw ran under Wine 11 with vkd3d-proton's DLLs (with Xvfb, since Wine's DXGI needs a display). A pointer made of a descriptor index and a byte offset, read through SM 6.6's `ResourceDescriptorHeap`, worked on both devices, with 16-bit stores. Koi doesn't build for Windows yet (`koi.h` uses pthreads, `mmap` and `dlopen`, and koicc targets Linux, macOS and wasm), so D3D12 on Windows waits for a Windows milestone.

![The Direct3D 12 backend: koicc emits HLSL and compiles it to DXIL with DXC in its link step, and the runtime runs it through D3D12, on Linux through vkd3d-proton](diagrams/d3d12.svg)

Decided (User, from the design questions; Claude's suggestions):
- **Its own milestone, M31, before the release**, which becomes M32 (and M33 after [M32](#m32-direct3d-11-backend)).
- **Linux only in this milestone**, through a pinned vkd3d-proton built as a Linux library, and **opt-in there**: a program asks for it with `KOI_BACKEND=d3d12` or the `koid12_` API, and it isn't in Linux's default backend order, since it runs on Vulkan, which Koi uses directly.
- **Windows is its own milestone after this one**, planned in its own plan pull request: koicc building for Windows, the runtime ported, the tests under Wine, and D3D12 first in Windows' default order. It supports both ABIs (User: "use llvm-mingw and MSVC ABI", "It means support both"): the mingw ABI through llvm-mingw, and the MSVC ABI. Where it falls against the release is settled in that plan.
- **Done on vkd3d-proton**: M31 is done when its tests pass through vkd3d-proton; the first run on Windows itself (a machine or a CI runner) belongs to the Windows milestone.
- **The prefix `koid12_`** (User). Shaders and kernels are `__koid12_compute__`, `__koid12_vertex__`, `__koid12_fragment__` and `__koid12_device__`, inline HLSL is `koid12_hlsl`, the backend is `d3d12` in `--koi-backends` and `KOI_BACKEND`, its macro `__KOI_BACKEND_D3D12__`, and `KOI_NO_D3D12` leaves it out (Claude).
- **HLSL output**, from a new `device/hlsl.cpp` beside `msl.cpp` and `glsl.cpp` on the shared analysis, compiled to DXIL by DXC.
- **Compiled at link time**, as Vulkan's GLSL is since [M28](#m28-builds-without-koicc) (User; the question first said, wrongly, that Vulkan compiles at run time, and the answer was changed once corrected): koicc's link step (`driver/devlink.cpp`) assembles each kernel's HLSL with the items it uses and compiles it to DXIL with DXC's library (`libdxcompiler.so`), so programs carry DXIL and don't need DXC. Hooks ([M29](#m29-runtime-shader-hooks)) can't write DXIL by hand, as Vulkan's hooks write SPIR-V, so a program built with `KOI_HOOKS` loads DXC at run time (`libdxcompiler.so`, `dxcompiler.dll`) to compile kernels with hooks in them, and caches their DXIL on disk.
- **Feature level 11_0 and shader model 6.6** at least: SM 6.6's dynamic resources (`ResourceDescriptorHeap`, `SamplerDescriptorHeap`) are what pointers and texture parameters stand on.
- **Pointers are a descriptor index and an offset.** Every allocation has a raw buffer view (`RWByteAddressBuffer`) in Koi's shader-visible heap, and a slot in a range of host addresses Koi reserves, as on Vulkan ([I23.4](#m23-vulkan-backend)), so a device pointer is an ordinary-looking address that `koi_memcpy` can tell from host memory. A shader takes the slot's number as the descriptor's index and the rest as the byte offset (`ResourceDescriptorHeap[NonUniformResourceIndex(i)].Load<T>(off)`). The restrictions Vulkan lifts are lifted ([M23](#m23-vulkan-backend)): stored pointers, NULL checks, comparison, subtraction and casts, byte and 16-bit stores, `long`, and `double` where the device has it (`DoublePrecisionFloatShaderOps`). Slot size and count are I31.2.
- **What HLSL lacks is emulated**, as on WebGPU: byte stores and float atomics are compare-and-swap loops on 32-bit words; 64-bit atomics are taken where the device reports them (`D3D12_FEATURE_DATA_D3D12_OPTIONS9` and 11); subgroups are wave operations (SM 6.0).
- **Raw layer**: `koid12_init`, `koid12_context_create(ID3D12Device *, ID3D12CommandQueue *)`, `koid12_get_buffer` (`ID3D12Resource *` and offset), `koid12_set_command_list` (the program's own `ID3D12GraphicsCommandList`), texture and sampler parameters as the program's CPU descriptor handles (`koid12_texture2d`, `koid12_sampler`, D3D12's counterpart of `VkImageView` and `VkSampler`), which Koi copies into its shader-visible heaps (`CopyDescriptorsSimple`), and `koid12_draw` with a `koid12_draw_config` whose targets are RTV and DSV handles with their resources.
- **High-level layer**: `koid12_texture` and `koid12_sampler` (create, read, write, clear), `koid12_launch`, `koid12_malloc`, `koid12_memcpy` and the other per-backend calls, on the one `koi_context`.
- **Memory**: default-heap (GPU-local) memory with upload and readback staging by default; on devices with unified memory (`D3D12_FEATURE_DATA_ARCHITECTURE1.UMA`) or GPU upload heaps (resizable BAR, `D3D12_FEATURE_DATA_D3D12_OPTIONS16.GPUUploadHeapSupported`), memory the host maps, and copies become one `memcpy`, as on Vulkan.
- **Graphics in two feature sets.** Set 1: compute, vertex and pixel shaders, vertex input, textures and samplers, blending, depth and stencil, and render passes. Set 2, in later pull requests in the milestone: mesh and amplification, geometry, and hull and domain (tessellation) shaders. Cooperative matrices (wave matrices) and ray tracing come after the release.
- **The generic API** ([M26](#m26-unified-api)): D3D12 is one of its backends. Generic `__compute__`, `__vertex__` and `__fragment__` code is compiled for it when `--koi-backends` names `d3d12`, and `koi_texture_from_koid12` and `koi_sampler_from_koid12` convert handles.
- **Dependencies, built with CMake** (User: "Use cmake if possible"): `tools/fetch-deps.sh d3d12` fetches the pinned DXC Linux release (`libdxcompiler.so`, `libdxil.so`, `dxc`), vkd3d-proton's source at a pinned tag with its submodules, and llvm-mingw (for `widl`, which turns D3D12's IDL into C headers; the Windows milestone builds with it). vkd3d-proton has only a Meson build, so Koi has its own CMake project for it (`tools/vkd3d-proton/CMakeLists.txt`: its libraries, the C headers from `widl`, its internal shaders through glslang, and dxil-spirv through its own CMake build). Tried while planning: it builds vkd3d-proton 3.2 with no Meson, and the bindless test passes through it on the RTX 2080.
- **CI** runs the runtime and graphics suites on D3D12 on the RTX 2080 and on lavapipe (as I31.1 allows).

**Also proposed** (Claude, tentative):
- **One root signature for every kernel and shader**: up to 64 32-bit root constants (256 bytes, as Vulkan's push constants) for arguments, a root CBV for the [argument block](#argument-block) when the arguments don't fit, and `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and `SAMPLER_HEAP_DIRECTLY_INDEXED`, so there are no descriptor tables to build per launch. Pipeline states are cached as Vulkan's pipelines.
- **Loading D3D12 at run time**: Koi loads `libvkd3d-proton-d3d12.so` (Linux) with `dlopen`, as `libvulkan`, from `KOI_D3D12_LIBRARY` or Koi's dependencies, so programs start without it and fail only when a D3D12 context is asked for (`KOI_ERROR_NO_DEVICE`).
- **Headers**: on Linux, `koi.h` takes the C headers that vkd3d-proton's IDL gives (`vkd3d_d3d12.h`); on Windows, the SDK's or mingw's `d3d12.h`. Both come from the same IDL, but methods returning a struct (`GetCPUDescriptorHandleForHeapStart`, `GetDesc`) have different C macros in the two, so Koi calls them through the vtable with an out parameter, which both ABIs take. On Linux the D3D12 runtime is in `koi.h` only when the program names `d3d12` in `--koi-backends`.
- **Resource states**: Koi's own buffers and textures are tracked by Koi (`UNORDERED_ACCESS`, `COPY_*`, `RENDER_TARGET`, `PIXEL_SHADER_RESOURCE`), with barriers between launches and draws as Vulkan's; the program's resources (raw targets and parameters) take a `.state` (default `COMMON`), and Koi leaves them in it, as Vulkan's `.layout` (Claude).
- **Synchronization**: one direct queue and one fence per context; `koi_event`s are fence values. C11 memory orders other than relaxed in `koid12_` code are fences around atomics (`DeviceMemoryBarrier`), as Vulkan's (I31.5).
- **Shaders in set 2** take Vulkan's design with D3D12's names: `__koid12_geometry__` with `koid12_emit_vertex` and `koid12_end_primitive`, `__koid12_hull__` and `__koid12_domain__` with `koid12_set_tess_levels`, and `__koid12_amplification__` and `__koid12_mesh__` with `koid12_set_mesh_outputs`, `koid12_dispatch_mesh` and `koid12_draw_mesh`.
- **Not available**: `double` on devices without it, float atomics as hardware operations (they are loops), and pointers into allocations above a slot's size.

**Open questions:** none.

**Scope** (Claude, tentative), in six pull requests:

1. **Dependencies and the runtime's base.** `fetch-deps.sh d3d12`, vkd3d-proton's CMake build, DXC in koicc's link step; the `koid12_` context on a D3D12 device through `dlopen`, memory and staging, the host address slots and descriptors; a test with a hand-written HLSL kernel.
2. **The HLSL emitter and compute.** `device/hlsl.cpp`, `d3d12` in koicc, `__koid12_` keywords and `koid12_hlsl`, pointers, 64-bit types, byte and 16-bit stores, atomics and their emulation, wave operations, workgroup memory; the runtime suite on D3D12; the device error tests.
3. **Graphics, set 1.** Vertex and pixel shaders, pipeline states, render passes, textures, samplers and their raw and high-level layers, and `koid12_draw`; the graphics suite on D3D12.
4. **The generic API, hooks and the done check.** D3D12 in the generic API, `KOI_BACKEND=d3d12`, hooks in HLSL with DXC at run time, CI jobs, README, an example and the done check.
5. **Geometry and tessellation shaders.**
6. **Mesh and amplification shaders.**

**Investigations**

| ID | Investigation |
|---|---|
| I31.1 | lavapipe under vkd3d-proton: why it reports shader model 6.0, and whether SM 6.6's dynamic resources work there reliably; if not, D3D12 runs on the RTX 2080 only in CI, recorded |
| I31.2 | Pointer slots: their size (the largest allocation) against their number, the descriptor heap's size, and the cost of `NonUniformResourceIndex` loads against bound buffers |
| I31.3 | DXC: compile time per kernel in the link step, and for hooks at run time with the DXIL cache |
| I31.4 | Launch overhead and small-kernel throughput on D3D12 through vkd3d-proton against Vulkan directly |
| I31.5 | C11 memory orders in HLSL: `DeviceMemoryBarrier` around atomics against SM 6.8's `Barrier` with semantics |
| I31.6 | Where vkd3d-proton is more lenient than Windows drivers (resource states, validation, DXIL signing), as a list for the Windows milestone to check |

**Done when** (Claude, tentative): the runtime and graphics suites pass on D3D12 through vkd3d-proton on the RTX 2080 (and on lavapipe as I31.1 allows), in CI; `koid12_` has its raw and high-level layers, with namespaced code compiled for `d3d12` only; a program compiled for Vulkan and D3D12 runs on either; a host-built linked list is walked by a D3D12 kernel; generic code runs on D3D12; set 2's tests pass on the RTX 2080; and the existing suites pass as before.

**Depends on:** M23 (the pointer model and address reservation), M26, M29.

### M32: Direct3D 11 backend

**Goal:** device code runs on Direct3D 11 as HLSL compiled to DXBC (shader model 5.0), with its own `koid11_` API like the other backends, and on the program's own D3D11 device and immediate context, as Unity on Windows gives a native plugin (User: "Feasibility, then build", from koivg's request: koivg's Unity integration draws on Unity's device, on Unity's render thread, and Unity on Windows defaults to D3D11). It is developed and tested on Linux, as M31 was.

**Background** (Claude, from a spike on 2026-12-29): D3D11 can be developed on Linux. DXVK 2.7.1 (D3D11 on Vulkan) builds as Linux libraries (`libdxvk_d3d11.so`, `libdxvk_dxgi.so`), which take D3D11 calls from a Linux C program with no Wine. Its DXGI factory needs a window system: SDL3 built as a console build, with SDL's `offscreen` video driver, is enough. vkd3d 2.2's `vkd3d-shader` compiles HLSL to SM 5.0 DXBC, and `libvkd3d-utils` exports `D3DCompile`, the same entry point as Windows' `d3dcompiler_47.dll`.
- **The spike kernel:** shaped as the emitter would write it. It has a read-only buffer as a `Buffer<uint>` SRV and written buffers as `RWBuffer<uint>` UAVs (`R32_UINT` views, element offsets in the constant buffer). It also uses `InterlockedAdd`, zeroed `groupshared` memory with barriers, `SampleLevel` on an `R8G8B8A8_UNORM` view of a typeless texture, and a store to an `RWTexture2D<float4>`.
- **Results:** it ran correctly through DXVK at feature level 11_1 on the RTX 2080 and on lavapipe.
- **Three findings:**
  - vkd3d-shader can't compile the atomic methods of `RWByteAddressBuffer`, while typed `RWBuffer<uint>` atomics work.
  - One UAV bound to two slots of a dispatch makes it do nothing, so a launch must bind each allocation once, as WebGPU's bindings already do.
  - D3D11 doesn't allow a buffer's SRV and UAV to be bound together.

![The Direct3D 11 backend: koicc emits SM 5.0 HLSL and compiles it to DXBC with D3DCompile in its link step, and the runtime runs it on D3D11, on Linux through DXVK](diagrams/d3d11.svg)

Decided (User, from the feasibility questions; Claude's suggestions):
- **A native backend**: not WebGPU through Dawn's D3D11 backend (`RequestAdapterOptionsD3D11Device`), which would bring Dawn back into programs that left it out (koivg's Unity plugin went from 26 MB to 13.6 MB without it), would need feature level 11_1, and would put a second renderer's state on the program's immediate context.
- **Feature level 11_0 at least, with 11_1's limits where the device has them**: 8 UAVs per stage at 11_0 and 64 at 11_1. Past the cap a launch or draw returns `KOI_ERROR_UNSUPPORTED` with the counts, as WebGPU's storage-buffer cap does. koivg counted its 85 kernels: at most 6 writable pointers.
- **Linux through DXVK in this milestone**, and **opt-in there**, as Direct3D 12 is. **The Windows port is a later milestone**, covering Direct3D 12 and 11 together on a Windows machine or runner; koivg's Unity build on Windows waits for it.

**Also proposed** (Claude, tentative):
- **The prefix `koid11_`**:
  - Shaders and kernels are `__koid11_compute__`, `__koid11_vertex__`, `__koid11_fragment__` and `__koid11_device__`, and inline HLSL is `koid11_hlsl`.
  - The backend is `d3d11` in `--koi-backends` and `KOI_BACKEND`, its macro is `__KOI_BACKEND_D3D11__`, and `KOI_NO_D3D11` leaves it out.
- **SM 5.0 HLSL from `device/hlsl.cpp`**: a `d3d11` mode of M31's emitter, sharing its expressions, types, textures and hooks. It has no `ResourceDescriptorHeap`, wave operations or 16-bit types.
- **Pointers follow WebGPU's model, not Direct3D 12's.** SM 5.0 has no dynamic resources, so `koid11_` code has the generic rules, as on WebGPU: no stored pointers (except arenas), and no pointer casts or NULL. Koi's generic code already keeps to them.
  - A launch binds each allocation it uses once: a `Buffer<uint>` SRV if the launch only reads it, a `RWBuffer<uint>` UAV if it writes it. Each pointer is its allocation's binding plus an element offset in the constant buffer.
  - Other types are loaded and stored as words (`asfloat`, `asint`). Byte and 16-bit stores are atomic AND and OR on their word, and float atomics are compare-and-swap loops, as WGSL's are.
  - Typed `R32_UINT` views rather than raw ones: vkd3d-shader compiles their atomics, and the same buffer can also be a vertex, index or indirect-argument buffer.
- **Arguments in a constant buffer at `b0`**, updated per launch with `UpdateSubresource` (a `DEFAULT` buffer, so an indirect launch can copy its counts in after), with the workgroup counts after them; printf's buffer is UAV `u0`. A constant buffer holds 64 KiB, so no separate argument block is needed.
- **Limits**:
  - UAVs: writable allocations, storage textures, the printf buffer when the program prints, and hook buffer slots. Vertex shaders have none at 11_0, and a pixel shader's share the 8 with its render targets (`OMSetRenderTargetsAndUnorderedAccessViews`).
  - 128 SRVs, 16 samplers and 14 constant buffers per stage.
  - No subgroups (`KOI_FEATURE_SUBGROUPS` is 0, and koivg takes its non-subgroup path) and no `koi_f16`.
  - `double` only where `D3D11_FEATURE_DOUBLES` says so; no 64-bit integers or atomics in device code.
  - Storage textures as WebGPU's: typed stores in any storage format, loads in the `r32` ones only, and no sRGB storage textures (D3D11 has no sRGB UAVs).
- **DXBC at the link step**: koicc compiles each kernel's HLSL with `D3DCompile` (`cs_5_0`, `vs_5_0`, `ps_5_0`), through `libvkd3d-shader` on Linux and `d3dcompiler_47.dll` on Windows. Programs then carry DXBC.
- **Hooks**: a program built with `KOI_HOOKS` loads the same library at run time to compile kernels with hooks in them, and caches their DXBC in `~/.cache/koi/dxbc`.
- **Raw layer**:
  - `koid11_init` (Koi's own device, `D3D11CreateDevice`) and `koid11_context_create(ID3D11Device *, ID3D11DeviceContext *)` for the program's device and immediate context.
  - `koid11_get_buffer` (`ID3D11Buffer *` and offset).
  - Texture and sampler parameters as views: `koid11_texture2d` is an `ID3D11ShaderResourceView *`, `koid11_storage_texture2d` an `ID3D11UnorderedAccessView *`, `koid11_sampler` an `ID3D11SamplerState *`.
  - `koid11_draw` with a `koid11_draw_config` whose targets are RTVs and a DSV.
- **High-level layer**: `koid11_texture` and `koid11_sampler` (create, read, write, clear), `koid11_launch`, `koid11_malloc`, `koid11_memcpy` and the other per-backend calls, on the one `koi_context`.
- **The program's device and immediate context**:
  - Koi records its work on the context in order, in the program's frame. It never calls `Flush` or `Present`, and waits only where a call needs finished work (`koi_memcpy` to the host, `koi_synchronize`).
  - Koi leaves the program's pipeline state as it found it by swapping its own `ID3DDeviceContextState` in and out around each call (`ID3D11DeviceContext1::SwapDeviceContextState`, D3D11.1's runtime), so the program's state cache stays right. I32.3 measures this against saving and restoring what Koi touches.
- **Wrapping the program's textures**: `koi_texture_from_koid11` takes an `ID3D11Texture2D` or `ID3D11Resource` (Unity's `GetNativeTexturePtr`) and a `koi_format`, which a typeless resource needs. Koi makes the views the format and the resource's bind flags allow: an RTV, an SRV, and a UAV only where the format isn't sRGB. BC textures are sampled, as M31's compressed formats are.
- **Memory**: `DEFAULT` buffers with SRV, UAV, vertex, index and indirect-argument use, read back through cached `STAGING` buffers and written with `UpdateSubresource` or staging. Device pointers are addresses in a range the context reserves, as WebGPU's, so `koi_memcpy` tells them from host memory (SM 5.0 can't index buffers by address, so Direct3D 12's slots would buy nothing). An allocation is at most 512 MiB, a typed view's reach.
- **Indirect work**: `DispatchIndirect`, `DrawInstancedIndirect` and `DrawIndexedInstancedIndirect`. D3D11 has no multi-draw indirect, and Koi has none elsewhere either.
- **Graphics**: compute, vertex and pixel shaders, vertex input, textures and samplers in every dimension, blending, depth and stencil, and render passes, with state objects cached by their descriptions. Geometry and tessellation shaders come after the release, if asked for.
- **The generic API**: D3D11 is one of its backends, through `KOI_BACKEND=d3d11`, and `koi_texture_from_koid11` and `koi_sampler_from_koid11` convert handles.
- **Dependencies, built with CMake**: `tools/fetch-deps.sh d3d11` fetches DXVK, SDL3 and vkd3d at pinned tags and builds each through Koi's own CMake projects (`tools/dxvk/`, `tools/vkd3d-shader/`). DXVK has only a Meson build and vkd3d only autotools. vkd3d-shader's HLSL parser needs bison and flex (I32.1).
- **CI** runs the runtime and graphics suites on D3D11 through DXVK on the RTX 2080 and on lavapipe.

**Open questions:** none.

**Scope** (Claude, tentative), in four pull requests:

1. **Dependencies and the runtime's base.** `fetch-deps.sh d3d11` and the CMake builds. The `koid11_` context on Koi's own device and on the program's, through `dlopen`. Memory, staging, copies and events. (The test with a hand-written HLSL kernel moved to the second pull request, as M31's did.)
2. **The SM 5.0 emitter and compute.** `hlsl.cpp`'s `d3d11` mode, `d3d11` in koicc, `__koid11_` keywords and `koid11_hlsl`. Bindings per allocation, words, byte stores, atomics and their loops, workgroup memory, printf, indirect launches, and `vkd3d_shader_compile` in the link step. The runtime suite on D3D11, and the device error tests. (Koi declares the D3D11 it uses itself, so `d3d12` and `d3d11` share a program.)
3. **Textures, samplers and draws.** Their raw and high-level layers, `koid11_draw` and its state objects, and the limits. The graphics suite on D3D11.
4. **The generic API, the program's device, hooks and the done check.** `KOI_BACKEND=d3d11`, wrapping (typeless and compressed textures), `SwapDeviceContextState`, indirect draws, hooks through `D3DCompile` at run time, CI jobs, README, an example and the done check.

**Investigations**

| ID | Investigation |
|---|---|
| I32.1 | Building vkd3d-shader with CMake: where its build gets bison and flex (pinned prebuilt packages, or Koi's own build of them) |
| I32.2 | vkd3d-shader against FXC: HLSL the emitter writes that one compiles and the other doesn't, as a list for the Windows milestone |
| I32.3 | `SwapDeviceContextState` per call against saving and restoring the state Koi touches: cost per launch and draw |
| I32.4 | `SV_VertexID` and `SV_InstanceID` through DXVK: whether they include the first vertex, base vertex and first instance, as M31 measured for D3D12 |
| I32.5 | Where DXVK is more lenient than Windows drivers (hazards between views, validation), as a list for the Windows milestone |
| I32.6 | Launch overhead and small-kernel throughput on D3D11 through DXVK against Vulkan directly |

**Done when** (Claude, tentative):
- The runtime and graphics suites pass on D3D11 through DXVK on the RTX 2080 and on lavapipe, in CI.
- `koid11_` has its raw and high-level layers, with namespaced code compiled for `d3d11` only.
- Koi draws on the program's device and immediate context, into a wrapped typeless `R8G8B8A8` texture, sampling a wrapped BC texture, and leaves the program's state as it was (koivg's `engine_tests` pattern).
- A program compiled for Vulkan and D3D11 runs on either.
- Generic code, hooks included, runs on D3D11.
- The existing suites pass as before.

**Depends on:** M26, M29, M31 (`device/hlsl.cpp`, the host address slots).

### M33: Release packaging and public documentation

**Goal:** the first public release under the MIT license (User: an eventual public release with documentation).

Not planned yet (User).

---

## Design

The sections below follow the milestone order.

### Toolchain

#### Components

| Component | Language | Role |
|---|---|---|
| `koicc` | C++ (User) | The compiler driver, a drop-in for `cc`. Runs the device pass, the host compiler and the linker. Never touches WebGPU. |
| `koi-device` | C++ (User) | The device compiler: a Clang plugin, also built as a standalone binary ([LLVM pin and distribution](#llvm-pin-and-distribution)) |
| `koi.h` | C11 (User) | The one header: API, definitions, and the runtime (its implementation part, which `koicc` compiles and links). Read by both passes. The runtime drives WebGPU through Dawn's C API. |

#### Compile pipeline

![koicc compile pipeline: device pass, host pass, stub compile, merge](diagrams/compile.svg)

For each `koicc -c foo.c -o foo.o` (Claude → User, demonstrated in the spike):

1. **Device pass:** `clang -fsyntax-only -w -D__KOI_DEVICE__ -fplugin=koi-device …`, with the user's preprocessor flags and the host's target.
   - It checks the host/device rules over the whole translation unit.
   - It translates device code to WGSL and writes `foo.stub.c`, which holds the WGSL fragments, a registration constructor, the kernel launch stubs and the link anchors.
   - It is the only source of Koi errors. `-w` stops it from repeating the host compiler's warnings.
2. **Host pass:** the user's compiler compiles the unmodified source.
3. **Stub compile:** the host compiler compiles `foo.stub.c`.
4. **Merge:** `cc -r` combines the host and stub objects into the single `foo.o` that build systems expect.

**Link:** `koicc` calls the host's **C++** driver (`c++` or `em++`), because Dawn and emdawnwebgpu are C++ (R4). It adds the runtime (`koi.h` compiled with `KOI_IMPLEMENTATION`, cached) and Dawn.

**Flag handling** (R1-F1, in M1):
- `-MD`/`-MF` and other dependency flags go only to the host pass, so the device pass never overwrites dependency files.
- `-E` and `-S` pass straight through to the host compiler.
- Multiple sources per command, response files (`@file`), and `-x c` are supported.
- Compile-only, link-only, and compile-and-link modes are told apart the way `cc` does.

#### Attributes and the plugin-free host pass

`koi.h` defines the Koi keywords one way for the device pass (plugin-registered attributes) and another way for the host pass (plain C). The full table is in [R1](../research/r1-toolchain.md#attributes). Consequences:

- **Any C compiler can be the host compiler**, including emcc, whose Clang is a trunk build no plugin could target (Claude → User).
- **Device-only bodies are compiled into the host binary as dead code.** Built-ins such as `koi_global_id` exist on the host as `_Thread_local` variables in the runtime. This keeps the door open for a CPU runtime ([M11](#m11-cpu-runtime)).
- **Kernels must have external linkage.** The launch stub is a global symbol (User).
- **User code must also parse with Clang**, because the device pass reads every file. gcc-only extensions such as nested functions fail (R1-F3; documented limitation).

#### Launch macro

`koi_launch(kernel, groups, args...)` is one macro with the launch configuration first (User). It declares the generated stub with `__typeof__(kernel)`, so arguments are converted and type-checked exactly as in a direct call to the kernel. `groups` goes into a thread-local slot that the stub reads straight away. `__typeof__` is a GNU extension supported by gcc, Clang and emcc, and is standard in C23 ([R1](../research/r1-toolchain.md#launch-macro)).

#### Device linking

![Device linking: objects register fragments, the runtime builds a kernel's module on first launch](diagrams/devlink.svg)

Device linking happens **at runtime, not at link time** (Claude → User):

- Each object's stub file registers its WGSL items (structs and functions, each listing the names it depends on) from a constructor function.
- On a kernel's first launch with a given [alias pattern](#binding-model-and-aliasing), the runtime collects everything the kernel needs and writes one WGSL module: a fixed prelude, the items, and an entry point for that alias pattern.
- **Link anchors** make the normal linker pull static-library members that only device code uses, and turn a missing device function into an ordinary undefined-symbol link error ([R1](../research/r1-toolchain.md#link-anchors-and-static-libraries)).
- **Templates.** A device function with pointer parameters is registered as a template. The runtime creates one copy per combination of pointer targets used at the call sites ([Pointer model](#pointer-model)). Recursion is banned, so this always terminates.

#### WGSL naming

Generated names are prefixed by kind (`f_` functions, `S_` structs, `v_` locals, `m_` members), because WGSL reserves many common words; for example, `get` is reserved. `static` functions get a per-file hash suffix. Structs are named by a hash of their layout, so identical definitions from a shared header merge. (Spike: worked in R1. Status: tentative.)

#### LLVM pin and distribution

- **One supported LLVM major version, upgraded deliberately** (User). Currently LLVM 21.1.8. The device pass always uses that pinned Clang, whatever the host compiler.
- **Release builds:** a standalone `koi-device` with Clang's libraries statically linked. **Development builds:** a `.so` plugin loaded into the developer's Clang 21. Both come from the same source (Claude → User).
- **Dawn:** pinned to one release tag, using Google's prebuilt native libraries and the matching emdawnwebgpu package. Currently `v20261105.214757`, the version emsdk 7.0.4 bundles (Claude, tentative).

#### Repository layout

(Claude, tentative)

```
CMakeLists.txt
LICENSE                     MIT (User; zlib until 2026-12-27), plus THIRD_PARTY_NOTICES for Dawn and LLVM
koi.h                      the whole C side: API, definitions and runtime (M16)
device/                     koi-device: plugin + standalone main + WGSL emitter (C++)
driver/                     koicc (C++)
tests/                      device, diagnostics, runtime, wasm tests
examples/
tools/fetch-deps.sh         downloads the pinned LLVM, Dawn and emsdk (not committed)
.gitea/workflows/ci.yml
docs/
```

#### Build, tests and CI

- **Build:** CMake. Pinned dependencies are downloaded by `tools/fetch-deps.sh` into an ignored directory, so the repo stays small (Claude, tentative).
- **Tests** (Claude, tentative), run through CTest:
  - **Diagnostic tests** use Clang's built-in `-verify` mode in the device pass. Source files carry `// expected-error {{…}}` comments. No FileCheck or lit needed; neither ships in the LLVM release tarball.
  - **WGSL tests** validate every emitted module with Tint. A few key cases have golden-file comparisons.
  - **Runtime tests** are C programs built with `koicc` that check results on the GPU.
- **CI:** Gitea Actions (User), with workflows in `.gitea/workflows/`.
  - Jobs: build, native tests, and from M3 wasm tests.
  - Tests run on lavapipe (CPU Vulkan), so CI needs no GPU, and also on a real GPU when the runner has one.
  - The runner is a host-mode Gitea runner (v6.0.1, the newest release at least two weeks old) on this machine, registered to the repo with the label `linux-gpu`. It runs as the systemd user service `koi-gitea-runner` from `~/.local/share/koi-ci/`. Jobs run directly as the local user, with no container isolation.
  - The host has no system Node.js, so JavaScript actions such as `actions/checkout` don't run. Workflows check out with plain `git` and the job token. M1 can install Node if marketplace actions become useful (Claude, tentative).

### Runtime

#### API sketch

**Error style** (User): every call that can fail returns a `koi_result` enum. A human-readable message for the most recent failure on the calling thread is available from `koi_get_error_string()`; for example, the WebGPU validation text or "kernel uses 9 distinct buffers; device allows 8". Asynchronous GPU errors are reported in the `koi_result` of the next call that synchronizes ([Synchronization, async and errors](#synchronization-async-and-errors)).

**Copy direction** (User): inferred from the pointers. Koi can always tell device pointers from host pointers ([Device pointers](#device-pointers)).

Names other than those two are tentative (Claude) and settled during M2:

```c
typedef enum { KOI_SUCCESS = 0, KOI_NOT_READY, KOI_ERROR_OUT_OF_MEMORY,
               KOI_ERROR_INVALID_VALUE, KOI_ERROR_LIMIT_EXCEEDED,
               KOI_ERROR_VALIDATION, KOI_ERROR_DEVICE_LOST, /* … */ } koi_result;

/* contexts */
koi_result koi_init_default(koi_context **out);          /* instance, adapter, device; max limits */
koi_result koiw_context_create(WGPUDevice device, koi_context **out);
void        koi_set_context(koi_context *ctx);            /* thread-local current context */
void        koi_context_destroy(koi_context *ctx);

/* memory */
koi_result koi_malloc(void **dptr, size_t size);
koi_result koi_free(void *dptr);
koi_result koi_memcpy(void *dst, const void *src, size_t n);    /* direction inferred */
koi_result koi_memset(void *dptr, int value, size_t n);

/* launch and synchronization */
koi_result koi_launch(kernel, groups, ...);               /* macro, see below */
koi_result koi_device_synchronize(void);

/* async (power users) */
koi_result koi_memcpy_async(void *dst, const void *src, size_t n, koi_event **out);
koi_result koi_event_wait(koi_event *e);
koi_result koi_event_query(koi_event *e);                /* KOI_SUCCESS or KOI_NOT_READY */
void        koi_event_destroy(koi_event *e);

/* errors */
const char *koi_get_error_string(void);                    /* message for this thread's last failure */
```

For `koi_launch` to yield a `koi_result`, the macro becomes a GNU statement expression, `({ … })`, that returns the stub's result. gcc, Clang and emcc all support statement expressions, like the `__typeof__` the macro already uses (Claude, tentative).

#### Contexts and threads

- The user sets up WebGPU and hands Koi a `WGPUDevice`, or calls `koi_init_default()`, which creates everything and requests the adapter's maximum buffer limits (User). Each thread has a current context (User, from the [abstract](../notes/abstract.md)).
- **Native:** multi-threaded use is expected to work. It will be tested (I2.1) and supported if it does (User).
- **wasm:** a context can only be used from the thread that created it. emdawnwebgpu doesn't share WebGPU objects between threads (R4).

#### Device pointers

`koi_malloc` returns a value the host can do arithmetic on and pass to launches, but must never dereference (R3; Claude, tentative):

- **Native:** addresses come from a range reserved with `mmap(PROT_NONE)`, so a host dereference crashes immediately.
- **wasm32:** addresses come from above the maximum size of linear memory, where any access traps.
- An interval table maps an address to (buffer, byte offset).

#### Launch path

![Launch path from koi_launch through the runtime to the GPU queue](diagrams/launch.svg)

A launch:
1. resolves each pointer argument to (buffer, offset);
2. groups the pointers by buffer into an **alias pattern**;
3. checks the device limits;
4. finds or creates the pipeline for (kernel, alias pattern), device-linking on first use;
5. fills the [argument block](#argument-block);
6. encodes the dispatch and submits it **without waiting** (Claude → User, R3/R4).

#### Binding model and aliasing

![One binding per distinct buffer; offsets in the argument block; aliased parameters share a binding](diagrams/binding.svg)

The memory model is one GPU buffer per allocation (User). The design for binding those buffers to kernels:

- **One binding per distinct buffer.** Whole buffers are bound, so WebGPU's 256-byte offset alignment never applies. Element offsets travel in the argument block. (Claude → User)
- **Every binding is `read_write`.** WebGPU requires a pointer's access mode to match exactly, so mixing `read` and `read_write` breaks calls between functions. `const` is enforced by the C front end. (Claude → User)
- **Aliasing.** WebGPU rejects two bindings of the same buffer when either is writable. That was measured on hardware for both read_write + read_write and read_write + read. So parameters that point into the same buffer share one binding, and each alias pattern gets its own generated entry prologue and cached pipeline.
- Aliased parameters with different element types are a launch error until [M10](#m10-void--arena-buffers).
- **Limits** (User): a launch that needs more distinct buffers than the device allows, or a buffer bigger than `maxStorageBufferBindingSize`, is a runtime error. Users can request higher limits when creating their device.

#### Argument block

Scalar parameters, by-value structs and per-pointer element offsets go in one argument block. It is passed as WebGPU **immediates** when the device supports them and the block fits (64 bytes measured on Dawn), and as a uniform buffer otherwise (Claude → User).

#### Synchronization, async and errors

(Claude → User, from R4)

| Operation | Behavior |
|---|---|
| `koi_launch` | Asynchronous |
| Host → device copy | Returns once the source has been copied (WebGPU's `writeBuffer` copies immediately) |
| Device → host copy | Blocks. Ordered after earlier launches on WebGPU's single queue. |
| `koi_device_synchronize` | Blocks until all submitted work is done |
| `koi_memcpy_async` + events | For power users. WebGPU has one queue, so there are no streams. |
| Errors | Immediate errors (bad arguments, exceeded limits) are returned by the call itself. WebGPU validation errors are asynchronous; they are collected with error scopes and returned by the next synchronizing call. In every case `koi_get_error_string()` gives the message (User). |

Native blocking uses `wgpuInstanceWaitAny` with the `TimedWaitAny` instance feature. A blocking device → host round trip measured about 345 µs natively, about 20× CUDA ([Appendix B](#appendix-b-measured-limits-and-costs)). That's why launches don't block.

### wasm

#### Host compiler integration

When the host compiler is emcc:
- the device pass takes its target and sysroot from `emcc --cflags`, so its layout and predefined macros match the host pass;
- objects are merged with `emcc -r`;
- the link uses `em++ --use-port=emdawnwebgpu -sJSPI` (or `-sASYNCIFY`).

The R1 spike produced the same WGSL for native and wasm builds (R1, R4).

#### Blocking on wasm

![Blocking on wasm: JSPI suspends the wasm stack while the browser event loop keeps running](diagrams/wasm-sync.svg)

emdawnwebgpu implements timed `WaitAny` by suspending wasm, and only enables it when the build uses JSPI or Asyncify. The same synchronous C code passed every test under both (R4). JSPI is the default and Asyncify the option (Claude → User). Asyncify made the probe's wasm 50% larger and slightly slower. JSPI is on by default in Chrome 137+ and Firefox 153+, and reportedly in Safari 27 (R4).

#### Frame loops

Under JSPI, blocking only works below a "promising" entry point such as `main`. Blocking inside an `emscripten_set_main_loop` callback traps (measured). Frame loops written in `main` with a suspending frame wait work, and Asyncify handles both styles. M3 adds a clear error for blocking without a promising frame. The frame-wait helper is `koi_wait_frame()` ([Render passes](#render-passes)).

### Device language

The translation rules are in [R2](../research/r2-ast-to-wgsl.md). This section records the decisions that shape M4.

#### Types

- `int`, `unsigned`, `float`, `_Bool` (not in buffers), enums, structs and fixed arrays are supported.
- **Rejected:**
  - `double` (User), including unsuffixed floating constants that make an expression `double`. Users write `0.5f` (User).
  - 64-bit integers.
  - `char` and `short` as value types. Buffers of them are covered in [Byte and 16-bit data](#byte-and-16-bit-data).
  - unions, bit-fields and variable-length arrays.
  - `long` where it is 64-bit.

#### Vector and matrix types

Koi defines its own vector and matrix types, with the same alignment and usage on host and device (User). Examples: `koi_f32_2/3/4`, `koi_i32_2/3/4`, `koi_u32_2/3/4`, `koi_f16_2/4`, `koi_f32_4x4`.

- They are plain C structs, so any host compiler accepts them.
- `_Alignas` on the C side gives them WGSL's layout: `koi_f32_3` has alignment 16, like `vec3<f32>`.
- The device pass maps them to WGSL `vecN` and `matCxR`.
- Operations come in both forms (User): typed functions (`koi_dot3(a, b)`, `koi_add4(a, b)`) and type-generic `_Generic` macros over them (`koi_dot(a, b)`, `koi_add(a, b)`).

#### Half precision

f16 is supported (User):

- **Device:** WGSL `f16` with `enable f16;`. The runtime checks the adapter's `shader-f16` feature and reports an error if a kernel needs f16 and the device lacks it.
- **Host:** at minimum, users must be able to define and store f16 values. `koi_f16` is `_Float16` where the host compiler supports it (gcc ≥ 12 and Clang on x86_64, emscripten on wasm32). Otherwise it is 16-bit storage with conversion functions. Full CPU arithmetic is not required.
- `array<f16>` stores don't race the way byte stores do ([Byte and 16-bit data](#byte-and-16-bit-data)), because each f16 element is its own memory location in WGSL.

#### Expressions and control flow

(Claude, from R2; tentative except where marked)

- **Implicit conversions** become explicit WGSL conversions.
- **Side effects inside expressions** (`a[i++]`, `x = y = 0`) are linearized into statements in C's evaluation order.
- **Where C has undefined behavior** (division by zero, signed overflow, wide shifts), WGSL's defined result is used.
- **Constant expressions** are folded by the device pass. Overflow in a constant expression is a C-level error, because erroring constants would make WGSL module creation fail.
- **Loops** lower to WGSL `loop` with `continuing`.
- **`switch` fallthrough after statements** is a compile error for now (Claude → User).
- **Rejected:** `goto` (User). Recursion, variadic functions and function pointers are rejected too.

#### Globals, workgroup memory and built-ins

- **Mutable globals** in device code are rejected for now (User).
- **`static const` globals** become WGSL constants.
- **Workgroup memory** is declared with `__workgroup__` (User).
- **Built-ins** use WebGPU names with no parentheses (User): `koi_global_id`, `koi_local_id`, `koi_workgroup_id`, `koi_num_workgroups`, `koi_local_index`.
- **Barriers:** `koi_workgroup_barrier()` and `koi_storage_barrier()`.

#### Struct layout

For structs of 4-byte scalars, nested structs and arrays, C layout and WGSL storage layout are identical (R3). The device pass compares each shared struct's host layout, computed for the host target, with its WGSL layout. It emits `@size`/`@align` where they differ, and reports an error if no attributes can make them match. Pointers and `_Bool` are rejected in buffer structs. (Claude, tentative)

#### Validation and diagnostics

- WGSL rejects barriers in non-uniform control flow, and its error points at WGSL lines.
- Tint is linked into `koi-device` (User), which validates each kernel at build time when its whole call graph is in one file. Errors are mapped back to C lines through a WGSL-line → C-location table. Kernels that span files are validated at device link with the same mapping (Claude, tentative).
- Every rejected construct has a negative test in the conformance suite.

### Pointers, bytes and atomics

#### Pointer model

(Claude, from R2 and verified in Tint; tentative)

WGSL pointers can't be stored, offset, or passed with a mismatched type, and two pointers to one buffer can't both be passed when either is written. So:

- A C pointer is a **(buffer, element offset)** pair. Pointer arithmetic changes only the offset, and a pointer variable becomes a fixed buffer plus a mutable offset.
- **Each pointer's buffer must be known at compile time.** `p = cond ? a : b` across different buffers is an error (until [M10](#m10-void--arena-buffers)).
- **Device functions with pointer parameters are specialized per buffer** at device link. Buffers are referenced directly as module-scope bindings, which sidesteps WGSL's aliasing and access-mode rules. Function-local and workgroup targets are passed as typed WGSL pointers plus an offset.
- **Rejected:**
  - pointer comparison, subtraction, casts, integer conversions, `NULL` checks;
  - pointers stored in structs;
  - `void *` in device code;
  - pointers to fields inside buffer elements (`&buf[i].x`), which may be added later.

#### Byte and 16-bit data

WGSL buffers can only be written a 32-bit word at a time. A byte store is a read-modify-write of a whole word, and neighboring threads writing neighboring bytes erase each other's writes. Decided (User):

- **Byte and 16-bit loads** are allowed. They are extracted from words.
- **Plain byte and 16-bit stores are compile errors** that explain the race and offer two fixes:
  - **packed stores** through a whole-word type such as `koi_u8_4`: fast and race-free;
  - **explicit atomic stores** through `_Atomic unsigned char *` / `_Atomic unsigned short *` ([Atomics](#atomics)): correct, but slower, and they make the whole binding atomic.

#### Atomics

Device atomics use standard `<stdatomic.h>` (User). Clang represents every operation as an `AtomicExpr` with a constant memory order, whichever host header is in use (verified).

| C | WGSL |
|---|---|
| `_Atomic int *`, `_Atomic unsigned *` parameters | `array<atomic<i32>>`, `array<atomic<u32>>` |
| `__workgroup__ _Atomic unsigned x` | `var<workgroup> x: atomic<u32>` |
| `atomic_*_explicit(…, memory_order_relaxed)` load/store/exchange/fetch-add/sub/and/or/xor | `atomicLoad` … `atomicXor` |
| `atomic_compare_exchange_weak/strong_explicit` | `atomicCompareExchangeWeak` (strong = loop) |
| `_Atomic unsigned char/short *` stores | `atomicAnd` + `atomicOr` on the containing word |

- Only `memory_order_relaxed` is accepted, because every WGSL atomic is relaxed (User).
- Non-`_explicit` operations, and `++`, `--` or assignment on `_Atomic` objects, are errors, because they imply `seq_cst`.
- Fences are errors.
- Passing one allocation as both atomic and non-atomic in the same launch is a launch error.

### Math library

(Decisions: User. Details: R5.) M6 built accurate `koi_safe_` functions with the same bounds on the CPU and the GPU; M21 removed them (User: no slower math by default), after Dawn's relaxed math on Metal broke them. The design now:

- **Device math has the device's accuracy** (User): Koi asks for no particular precision, and GPU compilers may use faster math than WGSL's bounds (Dawn's Metal backend does). The host uses libm.
- **WGSL built-ins** for the `<math.h>` float functions WGSL has (`sinf`, `expf`, `powf`, ...).
- **Short formulas** in `koi.h` for a few it lacks (User): `log10f`, `log1pf`, `expm1f`, `cbrtf`, `hypotf`.
- **Exact functions** in `koi.h`, the same bits on both sides: `roundf`, `fmodf`, `remainderf`, `nextafterf`, `fdimf`, plus the WGSL built-ins that are exact (`floorf`, `rintf`, `ldexpf`, ...).
- **Compile errors** for double versions, `fmaf` (no guaranteed fused multiply-add), and `erff`, `erfcf`, `tgammaf` and `lgammaf` (no built-in or short formula) (User).
- **Operators:** C's `/` is 2.5 ULP on the GPU and correctly rounded on the CPU.

### Graphics

Shaders are C functions like kernels, and a draw is a host call like a launch. The program owns the window and swap chain; Koi draws into any texture or texture view (Claude → User).

![Draw path: the koiw_draw macro calls both shaders' stubs; the runtime resolves each stage, finds the modules and the render pipeline, and encodes the draw](diagrams/draw.svg)

#### Shaders and varyings

- `__vertex__` returns its output: a `koi_f32_4` clip-space position, or a struct of varyings with one `koi_f32_4` field marked `__position__` (Claude → User).
- The first parameter of a `__fragment__` function is its input, of the vertex shader's return type (Claude → User). It returns a scalar or vector for color target 0, a struct with one field per target, or `void`.
- Field attributes (Claude → User): `__flat__`, `__linear__`, `__perspective__`, `__centroid__`, `__sample__`, `__invariant__`, and for fragment outputs `__frag_depth__` and `__sample_mask__`. Integer fields are always flat. Locations are assigned in field order.
- Other parameters are as for kernels: pointers, values, textures and samplers. Vertex shaders cannot write memory, so their pointers must point to const (Claude).
- Built-ins: `koi_vertex_index`, `koi_instance_index`, `koi_frag_coord`, `koi_front_facing`, `koi_sample_index`, `koi_sample_mask`. A built-in, `koi_discard()`, a derivative or an implicit-derivative sample used in the wrong stage is a compile error, checked through the call graph (Claude).

#### Vertex input

Both hardware vertex attributes and storage-buffer vertex pulling (User: attributes in M7, not later).

- **Attribute records** are pointer parameters: `__vertex__ const Vertex *v` (per vertex) and `__instance__ const Inst *i` (per instance) (names: User; pointer form: Claude → User). The host passes a device pointer to an array of records. In the shader the pointer refers to the current record: `v->pos`; indexing it is an error.
- **Each field is an attribute**, with the vertex format of its type: 32-bit scalars and vectors, `koi_f16_2`/`koi_f16_4`, matrices (one attribute per column) and the packed types (Claude → User).
- **Other formats** (Claude → User: "type macro + unpack"):
  - `koi_vertex_field(unorm8x4) color;` declares a field of any of the 42 WebGPU vertex formats, with a storage type of the format's size (`koi_vertex_unorm8x4`). `koi_vertex_unpack(v->color)` reads it, converted by the GPU in a shader and by the same C conversion on the host (Claude, during execution; see the execution report).
  - The packed wrappers `koi_unorm8x4`, `koi_snorm8x4`, `koi_unorm16x2/x4`, `koi_snorm16x2/x4` and `koi_unorm10_10_10_2` are usable anywhere, buffers included, with `_pack` and `_unpack` functions.
- **Vertex pulling** needs nothing new: `const Vertex *verts; verts[koi_vertex_index]`.

#### Draw calls

```c
koiw_draw(pass, vs, fs, koiw_draw_config(.vertex_count = 3), (vs args), (fs args));
```

- Two argument groups in bare parentheses, one per shader (User). The fragment group leaves out the input parameter.
- The macro calls both shaders' generated stubs, so each group is converted and type-checked as in `koi_launch`. The fragment stub's first argument is a `static __typeof__(vs(vs args))`, so passing a fragment shader whose input type differs from the vertex shader's output is a C type error (Claude).
- `config` is a `const koiw_draw_config *`: counts, first vertex and instance, an index buffer and format, base vertex, an indirect-arguments buffer, and the render state below.
- `koiw_draw_prepare` takes the same arguments and only creates the pipeline. `koiw_draw_depth_only` draws without a fragment shader (Claude).

#### Pipelines and render state

- **Implicit and cached** (Claude → User). The key is both stages' modules (shader plus binding key), the pass's attachment formats and sample count, and the config's state.
- **WebGPU's own types** carry the state (User): `WGPUPrimitiveState`, `WGPUDepthStencilState`, `WGPUMultisampleState`, `WGPUBlendState` and color write masks per target, with presets `koiw_blend_alpha`, `koiw_blend_additive` and `koiw_blend_premultiplied`. Zero fields take WebGPU's defaults (Claude).
- Dynamic state is set on the pass: viewport, scissor, blend constant, stencil reference (User: the program controls all render pass state).

#### Render passes

Both forms (Claude → User):
- `koi_render_pass_begin(desc)` begins a pass on texture views (with their formats, which a `koiw_texture`'s view can leave out), with load and store operations, clear values, resolve targets, a depth/stencil attachment, occlusion queries and timestamps. `koi_render_pass_end` submits it without waiting. (M18 makes passes implicit: the targets go in `koiw_draw_config`, and clears are `koiw_texture_clear` and `koiw_clear_depth`.)
- `koi_render_pass_wrap(encoder, desc)` draws into a render pass the program began itself.

`koi_wait_frame()` lives in `koi.h` (Claude → User). On the web it waits for the next animation frame, so a render loop can be a plain loop in `main` under JSPI ([Frame loops](#frame-loops)). Natively it returns at once, because presenting already paces frames.

#### Textures and samplers

- **Every WebGPU texture format** (User; the texture design otherwise Claude → User). Formats that need a device feature fail with `KOI_ERROR_UNSUPPORTED` without it. `koi_init_default` requests every format feature the adapter offers (Claude).
- **Parameter types** (M17) are WebGPU's `WGPUTextureView` and `WGPUSampler`, with an attribute giving the WGSL type (`koi_texture_type`, `koi_storage_texture_type`, `koi_sampler_type`), or a shorthand that means the same: `koi_texture2d` and the other dimensions (`i`/`u` prefixes for integer textures), `koi_depth_texture*`, `koi_storage_texture*` with `__texture_format__(rgba8unorm)` on the parameter, `koi_sampler`, `koi_sampler_nonfiltering` and `koi_sampler_comparison`. Bind group layouts come from the shader, since WebGPU can't report a view's or sampler's type ([M17](#m17-raw-webgpu-textures-and-samplers)).
- **Functions** are `koi_<type>_<op>` with WGSL's semantics (`koi_texture2d_sample`, `koi_storage_texture2d_store`). A storage texture's access is inferred from its uses (Claude). Passing a texture or sampler of another type is a compile error, since all the spellings are one C type.
- **Handles cannot be stored or copied.** They are passed by name to kernels, shaders and device functions (Claude).
- **Host API** (M17): the program creates and releases textures, views and samplers with WebGPU; `koiw_memcpy_to_texture` and `koiw_memcpy_from_texture` copy between a `WGPUTexelCopyTextureInfo` and host or device memory; `koiw_sampler_create` makes a `WGPUSampler` with Koi's defaults. The opt-in `koiw_texture` (`koiw_texture_create`, `_view`, `_destroy`, `_write`, `_read`) is a `{texture, view}` pair whose views the runtime checks and reshapes per parameter.

#### Graphics bindings

The [binding model](#binding-model-and-aliasing) carries over, per stage (Claude):
- Group 0 holds the vertex shader's buffers and its argument block, and group 1 its textures and samplers. Groups 2 and 3 hold the fragment shader's. Kernels use groups 0 and 1.
- Shaders always take their argument block in a uniform buffer, or a read-only storage buffer for structs and arrays where WGSL `uniform_buffer_standard_layout` is missing (Firefox).
- A buffer binding is read-only when every parameter bound to it points to const.
- `koi_malloc` buffers can also be vertex, index and indirect buffers.

### Browser validation

Covered by [M8](#m8-browser-validation). Node with Dawn's `webgpu` package is the everyday wasm test environment (User). The same tests run in headless Chrome and Firefox on the GPU, on pull requests labeled `gfx` (User).

- Chrome (Dawn) passes everything with JSPI and with Asyncify.
- Firefox (wgpu and Naga) passes everything with three workarounds in Koi: arguments in a storage buffer (no `uniform_buffer_standard_layout`); a trailing `return` after infinite loops (Naga's return rule); and `KOI_ERROR_UNSUPPORTED` for vertex formats it lacks (`snorm10-10-10-2`).
- Chrome runs unsandboxed and restricted to 127.0.0.1, because its sandbox cannot start on the CI machine without root (Claude → User).
- Safari is not tested (User).

---

## Appendix A: Research documents

| Doc | Topic | Status |
|---|---|---|
| [R1](../research/r1-toolchain.md) | Plugin and driver feasibility | Complete, spike run |
| [R2](../research/r2-ast-to-wgsl.md) | AST → WGSL translation | Complete, verified in Tint |
| [R3](../research/r3-kernel-abi.md) | Kernel ABI | Complete, measured on hardware |
| [R4](../research/r4-sync-wasm.md) | Synchronous semantics on native and wasm | Complete; tested in Chrome and Firefox in M8 |
| [R5](../research/r5-device-stdlib.md) | Device standard library | Complete |
| [R6](../research/r6-graphics.md) | Graphics integration | Complete; decided in M7 |
| [R7](../research/r7-arenas.md) | Arenas | Complete; built in M10 |
| [R22](../research/r22-webgpu-native-features.md) | Native WebGPU features: zero-copy memory, subgroups | Surveyed; under discussion |
| [R23](../research/r23-vulkan.md) | Vulkan backend | Surveyed; under discussion |
| [R24](../research/r24-metal.md) | Metal backend | Surveyed; under discussion |
| [R25](../research/r25-gles2.md) | OpenGL ES 2.0 backend | Surveyed; under discussion |
| [R26](../research/r26-unified-api.md) | Unified API over the backends | Surveyed; under discussion |

## Appendix B: Measured limits and costs

NVIDIA RTX 2080 SUPER, Vulkan, Dawn `v20261105.214757`, Ubuntu 26.04 (R3, R4).

| Limit | Spec default | This adapter |
|---|---|---|
| Storage buffers per shader stage | 8 | 16 |
| Max storage buffer binding size | 128 MiB | 2047 MiB |
| Min storage buffer offset alignment | 256 B | 256 B |
| Max immediate size | — | 64 B |
| Workgroup storage | 16 KiB | 16 KiB |
| Invocations per workgroup | 256 | 256 |

| Operation | Native | wasm (JSPI) | wasm (Asyncify) |
|---|---|---|---|
| Blocking init | 388 ms | 226 ms | — |
| Queued dispatch | 15 µs | 53 µs | 57 µs |
| HtoD + dispatch + blocking DtoH | 345 µs | 407 µs | 460 µs |

## Appendix C: Spike artifacts

The research prototypes live outside the repository, in `~/.cache/koi-research/`. **Nothing in them is decided** unless this plan says so.

| Path | Contents |
|---|---|
| `spike-r1/` | Device-pass plugin (C++), `koi.h`, stand-in runtime, Python `koicc`, multi-file test project |
| `spike-r2/` | Tint experiments for the translation rules |
| `spike-r34/` | Dawn probe (`probe.c`), wasm builds, node runner, main-loop experiments |
| `LLVM-21.1.8-Linux-X64/`, `dawn/`, `emsdk/` | Pinned toolchains used by the spikes |
| `spec/wgsl.bs` | WGSL spec source used for R2 and R5 |
