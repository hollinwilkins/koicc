# R1: Plugin and driver feasibility

> **Renamed:** CWUA was renamed to Koi in M19 (`cw_` → `koi_`, `cwua.h` → `koi.h`, `cwuacc` → `koicc`, `CWUA_*` → `KOI_*`). This document is history and keeps the old names; see the [plan](../planning/plan.md#m19-rename-to-koi).

**Status:** complete (spike run 2026-12-09)
**Question:** Can CWUA be built as a drop-in `cc` replacement on vanilla Clang, without a fork, for both native and Emscripten builds?
**Answer:** Yes. A Clang plugin is needed for the device pass only. The host pass is the user's own compiler with no plugin.

## Contents

- [Summary](#summary)
- [Pipeline](#pipeline)
- [How each piece works](#how-each-piece-works)
  - [Attributes](#attributes)
  - [Host pass without a plugin](#host-pass-without-a-plugin)
  - [Launch macro](#launch-macro)
  - [Device linking at runtime](#device-linking-at-runtime)
  - [Link anchors and static libraries](#link-anchors-and-static-libraries)
  - [Name mangling](#name-mangling)
  - [Diagnostics](#diagnostics)
  - [Emscripten](#emscripten)
- [Decisions](#decisions)
- [Known limitations and follow-ups](#known-limitations-and-follow-ups)
- [Spike environment](#spike-environment)

## Summary

| Question | Finding |
|---|---|
| Can a plugin register `__device__`, `__host__`, `__compute__` and `cwua_workgroup_size`? | Yes. `ParsedAttrInfo` plugins in stock Clang 21 register GNU-style attributes, including ones with constant arguments. The plugin attaches them to declarations as `AnnotateAttr`. |
| Can the host pass replace kernel bodies with stubs? | It doesn't need to. The host compiles the source unmodified. The device pass generates the launch stubs in a separate C file, which gets merged into the same object. |
| Does Emscripten need a plugin built for emsdk's clang? | No. emsdk ships a trunk Clang (24.0.0git, statically linked), which would make a plugin hard to build. Because the host pass never loads a plugin, the problem doesn't arise. |
| Does device linking need a link-time step? | No. Each object registers its WGSL fragments at startup. The runtime assembles each kernel's module on first launch. The normal linker, `ar` and static libraries work unchanged. |
| Can errors point at source lines? | Yes. The device pass reports every CWUA rule violation as a Clang diagnostic with an exact location. |
| Compile-time cost | The device pass is front-end only (`-fsyntax-only`), so it costs much less than a host compile. The driver also runs a stub compile and a relocatable link per object. |

## Pipeline

`cwuacc [flags] -c foo.c -o foo.o` runs four steps:

1. **Device pass.** Runs `clang -fsyntax-only -w -D__CWUA_DEVICE__ -fplugin=cwua.so` with the user's flags and the host's target. The plugin:
   - checks host/device rules over the whole translation unit;
   - translates device functions from the Clang AST to WGSL;
   - writes `foo.stub.c`.

   This pass is the single source of CWUA errors. `-w` stops it from repeating the host compiler's warnings.
2. **Host pass.** `$HOSTCC [flags] -c foo.c` compiles the unmodified source. `$HOSTCC` can be gcc, clang or emcc. `cwua.h` defines the attributes as plain C.
3. **Stub compile.** `$HOSTCC -c foo.stub.c`.
4. **Merge.** `$HOSTCC -r -nostdlib host.o stub.o -o foo.o` produces one relocatable object, so build systems see a single output.

Linking is the host compiler plus `libcwua`.

The device pass must use the same target as the host pass. Otherwise `sizeof`, alignment and predefined macros in the device view of the code would differ from the host's. Native builds use the host triple. Emscripten builds take the target and sysroot flags from `emcc --cflags` (see [Emscripten](#emscripten)).

## How each piece works

### Attributes

`cwua.h` defines the user-facing names differently in each pass:

| Spelling | Device pass | Host pass |
|---|---|---|
| `__device__` | `__attribute__((cwua_device))` | `__attribute__((unused))` |
| `__host__` | `__attribute__((cwua_host))` | *(empty)* |
| `__compute__` | `__attribute__((cwua_compute))` | `__attribute__((unused))` |
| `cwua_workgroup_size(x,y,z)` | `__attribute__((cwua_workgroup_size(x,y,z)))` | *(empty)* |

The plugin classifies each function by the attributes on any of its declarations:

| Attributes | Kind |
|---|---|
| none | host only |
| `__device__` | device only |
| `__host__ __device__` | both |
| `__compute__` | kernel |

### Host pass without a plugin

The host pass compiles every function, including device-only ones, as ordinary C. Device-only bodies end up in the host binary as dead code.

Built-ins (`cwua_global_id` and so on) are macros for `__cwua_builtin_*` variables. On the host, the runtime defines these as `_Thread_local` variables, which is what lets device-only bodies link. That also opens a later CPU emulation mode: the runtime could run a kernel on the host by setting these variables for each invocation.

Misuse is diagnosed by the device pass, which sees the whole translation unit, including host functions.

### Launch macro

```c
#define cwua_launch(kernel, groups, ...)                 \
  do {                                                   \
    extern __typeof__(kernel) __cwua_stub_##kernel;      \
    cwua__set_launch(groups);                            \
    __cwua_stub_##kernel(__VA_ARGS__);                   \
  } while (0)
```

- The stub is declared with the kernel's own function type, so arguments are converted and type-checked exactly like a direct call. In the spike, an `int` argument of `2` arrived as `2.0f`, and a wrong argument count was a compile error.
- The groups value goes into a thread-local slot that the stub reads straight away, so there is no user-visible two-step launch.
- `__typeof__` is a GNU extension (standard as `typeof` in C23). gcc, clang and emcc all support it.

The generated stub packs pointer arguments into a buffer array and scalars into a uniform struct, then calls `cwua__dispatch` with the kernel descriptor. The spike writes pointer parameters as `void *`. That matches the user's pointer types on every target we care about, but it is technically a type mismatch across translation units.

### Device linking at runtime

Each generated stub file contains:

- **An item table.** One entry per WGSL struct or function: the name, the names it depends on, and the WGSL text. A constructor function registers the table with the runtime at startup.
- **One descriptor per kernel.** The kernel's name, its direct dependencies, its workgroup size, its buffer count, and the WGSL for its bindings and entry point.

On a kernel's first launch, the runtime:

1. follows dependencies from the kernel's own list, across all registered items, to collect everything the kernel needs;
2. writes a module from a fixed prelude, those items and the kernel's entry point. WGSL module-scope declarations can appear in any order, so concatenation is enough.

**Built-ins in non-entry functions.** The entry point copies its builtin arguments into `var<private>` globals from the prelude. Any device function can then read `cwua_global_id` without extra parameters.

**Duplicates.** Registering an item whose name already exists is ignored if the text is identical. If the text differs, the runtime aborts with an error.

### Link anchors and static libraries

For every device function with external linkage that it defines, a stub file defines a marker symbol, `const char __cwua_devfn_<name>`. For every external device function it calls but doesn't define, it references that function's marker. This has two effects:

- The linker pulls the static-library member that defines a device function even when only device code calls it. The spike verified this with a kernel whose only use of `libutil.a` was a device call.
- A missing device function is an ordinary `undefined reference to __cwua_devfn_scale` link error, not a runtime failure.

### Name mangling

| C entity | WGSL name |
|---|---|
| Device function, external linkage | `f_<name>` |
| Device function, `static` | `f_<name>_t<hash of main file path>` |
| Struct | `S_<name>_<hash of field names and WGSL types>` |
| Local variable or parameter | `v_<name>` (parameters arrive as `p_<name>` and are copied, because WGSL parameters are immutable) |
| Struct member | `m_<name>` |

The prefixes rule out clashes with WGSL keywords. Because struct names come from the struct's layout, a struct included from a shared header gets the same WGSL name in every file, and the runtime de-duplicates it.

### Diagnostics

All of these were produced by the device pass, with source locations, in the spike:

- `double` anywhere in device code, including an unsuffixed floating constant that turns an expression into a double operation
- `long long`, 8- and 16-bit integers, and `long` where it is 64-bit
- recursion, detected as a cycle in the file's device call graph
- `goto` and labels
- calling a host function (for example `printf`) from device code
- calling a `__device__` function or a kernel from host code
- using built-ins in host code
- a kernel without `cwua_workgroup_size`, a non-void kernel, a `static` kernel
- function-pointer calls, `static` locals, and global variables accessed from device code
- launch argument mismatches (reported by Clang's normal type checking)

### Emscripten

The device pass takes the target and sysroot from `emcc --cflags`, minus the `-mllvm` and `-f` flags: `-target wasm32-unknown-emscripten`, `--sysroot=…`, and the `-iwithsysroot` include directories.

Clang 21 knows that target, so the device pass parses with the same layout and macros as the emcc host pass. `emcc -r` merges objects, and `emar` builds static libraries. The spike's WGSL was byte-identical to the native build, apart from the per-file hashes, and the program ran under node.

## Decisions

| Decision | Source |
|---|---|
| A wrapper driver, `cwuacc`, accepts `cc` flags and runs device pass → host pass → stub compile → merge | Claude proposed; user agreed |
| Only the device pass uses Clang and the plugin. The host compiler can be any C compiler (gcc, clang, emcc). | Claude, from the spike; user agreed |
| Device linking happens at runtime from registered fragments, with link anchors for static libraries and link errors | Claude, from the spike; user agreed |
| Unsuffixed floating constants that make an expression `double` are a compile error in device code. Users write `0.5f`. No opt-in relaxation. | User |
| Device-only bodies stay in the host binary as dead code, with built-ins as host thread-locals. A CPU-side emulation mode is a possible future feature. | User |
| Kernels must have external linkage (no `static` kernels) | User |
| Distribution: for releases, a standalone `cwua-device` binary with Clang statically linked; for development, a `.so` plugin for the developer's own Clang. Both are built from the same source. | Claude proposed; user agreed |

## Known limitations and follow-ups

| ID | Item | Where it goes |
|---|---|---|
| R1-F1 | The real `cwuacc` needs full `cc` flag handling: `-MD`/`-MF` (the device pass must not write dependency files), `-E`, `-S`, multiple sources per command, response files, `-x c`, and link-only vs. compile+link | Driver milestone |
| R1-F2 | The spike driver is Python. Shipping one would make Python a requirement, so the real driver should probably be C or C++. | Driver milestone |
| R1-F3 | With gcc as host, user code must also parse in Clang. gcc-only extensions such as nested functions fail in the device pass. | Document as a limitation |
| R1-F4 | `long` is 32-bit on wasm32 and 64-bit on x86_64, so device code using `long` builds for one target and not the other | Document; R2 |
| R1-F5 | Problems that span files (recursion across files, conflicting definitions) are found at first launch. An optional check at link time could find them earlier. | Later |
| R1-F6 | The spike's emitter covers only a subset: pointers only as kernel parameters, no `switch`, no assignment used as a value, and `?:` lowered to `select` (which evaluates both sides) | [R2](r2-ast-to-wgsl.md) |
| R1-F7 | Uniform padding, binding layout, and C vs. WGSL layout for buffers of structs | [R3](r3-kernel-abi.md) |
| R1-F8 | The plugin must be built against the exact Clang that loads it. Untested: whether a plugin built from the LLVM 21.1.8 release headers loads into Ubuntu's `clang-21` package. | Development setup |

## Spike environment

- LLVM 21.1.8 release tarball, emsdk 7.0.4 (its Clang is 24.0.0git), naga-cli for WGSL validation. Ubuntu 26.04, gcc as the default host compiler.
- Spike code (not in the repo): `~/.cache/cwua-research/spike-r1/`
  - `plugin/cwua_plugin.cpp` (about 700 lines)
  - `include/cwua.h`
  - `rt/` (registry and runtime device link, with a stand-in for GPU dispatch)
  - `cwuacc` (Python driver)
  - `test/`
