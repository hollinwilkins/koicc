# R3: Kernel ABI

> **Renamed:** CWUA was renamed to Koi in M19 (`cw_` → `koi_`, `cwua.h` → `koi.h`, `cwuacc` → `koicc`, `CWUA_*` → `KOI_*`). This document is history and keeps the old names; see the [plan](../planning/plan.md#m19-rename-to-koi).

**Status:** complete (2026-12-09, measured on hardware)
**Question:** How do kernel arguments, device allocations and host/device data layout map onto WebGPU, given the buffer-per-allocation decision?
**Answer:** Bind each *distinct buffer* among a launch's pointer arguments once, as a whole and `read_write`. Pass element offsets and scalar arguments in a small argument block, using immediates where available and a uniform buffer otherwise. Within a C struct of 4-byte scalars, C layout already equals WGSL storage layout. The device pass checks every shared struct and adds WGSL `@size`/`@align` where needed. One WebGPU rule can't be avoided: two writable bindings of the same buffer range are a validation error. CWUA handles it by merging aliased parameters into one binding.

## Contents

- [Evidence](#evidence)
- [Measured limits](#measured-limits)
- [Binding model](#binding-model)
  - [Aliasing](#aliasing)
  - [Offsets and pointer arithmetic](#offsets-and-pointer-arithmetic)
- [Scalar arguments](#scalar-arguments)
- [Struct layout](#struct-layout)
- [Device pointers on the host](#device-pointers-on-the-host)
- [Memory operations](#memory-operations)
- [Launch sequence](#launch-sequence)
- [Open questions](#open-questions)

## Evidence

A C probe (`~/.cache/cwua-research/spike-r34/probe.c`) was built three ways from one source:
- against prebuilt Dawn `v20261105.214757`, native, Vulkan on an NVIDIA RTX 2080 SUPER;
- against emdawnwebgpu from the same Dawn version, as wasm with JSPI;
- the same as wasm with Asyncify.

The two wasm builds ran in node 24 with Dawn's `webgpu` npm bindings standing in for `navigator.gpu`. All three gave the same results:

| Test | Result |
|---|---|
| R1 spike's device-linked `saxpy` WGSL, real buffers, readback | Correct on all 1024 elements |
| Same buffer bound to two `read_write` bindings, overlapping ranges | **Validation error:** "Writable storage buffer binding aliasing found …" |
| Same buffer, two `read_write` bindings, disjoint ranges | OK |
| Same buffer bound to `read_write` and `read`, overlapping | **Validation error:** "usage (Storage(read-write)\|Storage(read-only)) includes writable usage and another usage in the same synchronization scope" |
| Binding offset of 4 bytes | **Validation error:** offset must be a multiple of `minStorageBufferOffsetAlignment` (256) |
| Binding offset of 256 bytes | OK |
| `var<immediate>` argument block with `setImmediates` | OK, correct results |
| A `read_write` storage pointer passed to a function expecting `read` | Tint error (access modes must match) |

## Measured limits

Measured on the RTX 2080 SUPER through Dawn. The spec column gives WebGPU's guaranteed defaults, which a device gets unless it requests more.

| Limit | Spec default | Adapter maximum | What it means for CWUA |
|---|---|---|---|
| `maxStorageBuffersPerShaderStage` | 8 | 16 | Maximum distinct buffers per kernel launch |
| `maxStorageBufferBindingSize` | 128 MiB | 2047 MiB | Largest allocation a kernel can access whole |
| `maxBufferSize` | 256 MiB | 1 TiB (reported) | Largest allocation |
| `minStorageBufferOffsetAlignment` | 256 | 256 | Why CWUA binds whole buffers |
| `maxUniformBufferBindingSize` | 64 KiB | 64 KiB | Argument-block fallback |
| `maxImmediateSize` | — | 64 bytes | Immediate argument block |
| `maxBindGroups` / `maxBindingsPerBindGroup` | 4 / 1000 | 4 / 1000 | Not a constraint |
| `maxComputeWorkgroupStorageSize` | 16 KiB | 16 KiB | `__workgroup__` memory per workgroup |
| `maxComputeInvocationsPerWorkgroup` | 256 | 256 | Product of `cwua_workgroup_size` |
| `maxComputeWorkgroupsPerDimension` | 65535 | 65535 | Launch grid per dimension |

`cwua_init_default()` should request the adapter's maximum for the first four. A context created from a user's own `WGPUDevice` gets whatever that device was created with, and CWUA reports clear errors against it: for example "kernel uses 9 distinct buffers; device allows 8". Other features the adapter reported: `shader-f16`, `subgroups`. Supported WGSL language features include `unrestricted_pointer_parameters`, `pointer_composite_access`, `uniform_buffer_standard_layout`, `immediate_address_space` and `buffer_view`.

## Binding model

- **One binding per distinct buffer.** Each pointer parameter of a kernel refers to a device allocation, which is one `WGPUBuffer`. At launch, the stub resolves every pointer argument to (buffer, byte offset) and gives each *distinct* buffer one storage binding.
- **Whole buffer, always `read_write`.** Binding the whole buffer means the 256-byte offset alignment never applies. Using `read_write` everywhere avoids the access-mode mismatches shown in [R2](r2-ast-to-wgsl.md#wgsl-pointer-rules). `const` is enforced by the C front end, so nothing is lost semantically.
- **Element offsets in the argument block.** The entry point refers to buffers through `let` pointers, and each parameter gets an element offset from the argument block:

```wgsl
@group(0) @binding(0) var<storage, read_write> b0: array<f32>;
var<immediate> args: Args;          // { off_y: u32, off_x: u32, a: f32, n: i32 }
@compute @workgroup_size(64) fn saxpy(...) {
  let y = &b0;  let x = &b0;        // this launch: y and x are the same allocation
  y[args.off_y + i] = args.a * x[args.off_x + i] + y[args.off_y + i];
}
```

### Aliasing

Calls like `saxpy(d, d)`, or `kernel(d, d + n)` where the two parameters point into one allocation, are ordinary CUDA code. WebGPU rejects two bindings of the same buffer if either is writable and the ranges overlap. Because CWUA binds whole buffers, any two parameters on the same buffer overlap.

**Solution: specialize each kernel by alias pattern.** The runtime generates the entry point's `let` prologue from the launch's mapping of parameters to bindings. It caches one pipeline per alias pattern; almost every kernel will only ever see one or two patterns. In the example above, `x` and `y` both refer to `b0`, which validates in Tint. Device functions called with these pointers are specialized by root too ([R2](r2-ast-to-wgsl.md#proposed-model-root--offset-specialized-by-root)), so WGSL's rule against aliased pointer arguments never comes up.

If two aliased parameters have different element types (`float *` and `int *` on one allocation), they need different WGSL array types for one binding. The runtime reports that as a launch error until the arena milestone provides untyped access.

### Offsets and pointer arithmetic

Host-side pointer arithmetic on device pointers (`d + 10`) works at element granularity, and kernels see `root[off + i]`. An offset that isn't a multiple of the parameter's element size is a launch error.

## Scalar arguments

Scalar kernel parameters, by-value structs and the per-parameter element offsets together form the **argument block**:

| Mechanism | Size | Availability | Cost |
|---|---|---|---|
| `var<immediate>` + `setImmediates` | 64 bytes here | Dawn native and emdawnwebgpu. Chrome added WebGPU immediates in 149–150 ([Chrome blog](https://developer.chrome.com/blog/new-in-webgpu-149-150)). Other browsers unknown. | No buffer, no bind group entry |
| Uniform buffer | 64 KiB | Everywhere | One `writeBuffer` per launch into a ring buffer with dynamic offsets |

Recommendation: emit both forms. The runtime picks immediates when `immediate_address_space` is supported and the block fits, and the uniform buffer otherwise.

With `uniform_buffer_standard_layout` (supported here), uniform layout equals storage layout. Without it, the device pass must apply the stricter uniform rules: arrays and structs aligned to 16, and array strides rounded up to 16.

## Struct layout

WGSL storage layout (spec §14.4):

| Type | Align | Size |
|---|---|---|
| `i32`, `u32`, `f32` | 4 | 4 |
| `f16` | 2 | 2 |
| `vec2<T>` (4-byte T) | 8 | 8 |
| `vec3<T>` (4-byte T) | 16 | 12 |
| `vec4<T>` (4-byte T) | 16 | 16 |
| `array<E, N>` | align(E) | N × roundUp(align(E), size(E)) |
| `struct` | max member align | roundUp(align, end of last member) |

C on x86_64 and wasm32 uses the same rules for 4-byte scalars, nested structs and arrays. **So any struct built from `int`, `unsigned`, `float`, nested structs and fixed arrays has the same layout in C and WGSL**, and arrays of them have the same stride.

Differences appear only with WGSL vector types, where `vec3` has alignment 16 and size 12. They are handled in two places:

- **The device pass verifies layout.** It compares the host layout (Clang's `ASTRecordLayout`, computed for the host target) with the WGSL layout. Where they differ, it emits `@align(n)` and `@size(n)` so WGSL matches C. For example `struct P { @size(16) v: vec3<f32>, w: f32 }` validates in Tint. If no attributes can make them match, it reports an error.
- **Rejected in buffer and argument structs:** `_Bool` (not host-shareable), pointers, and anything rejected in [R2](r2-ast-to-wgsl.md#types).

## Device pointers on the host

`cwua_malloc` returns a pointer-typed value the host can do arithmetic on and pass to `cwua_launch`, but must never dereference.

- **Native:** reserve address space with `mmap(PROT_NONE)` and hand out addresses inside it. A host dereference crashes immediately, which is a useful bug signal. An interval table maps an address to (buffer, offset).
- **wasm32:** there is no `PROT_NONE`, but wasm traps on any access beyond the end of linear memory. Handing out addresses above the maximum memory size (for example 0x80000000 and up when memory is capped at 2 GiB) gives the same "dereference traps" behavior. Total device allocations on wasm32 are then limited to the remaining address range.

## Memory operations

| CWUA call | WebGPU | Blocks? | Measured |
|---|---|---|---|
| `cwua_memcpy` host → device | `wgpuQueueWriteBuffer` (the data is copied at call time) | No | — |
| `cwua_memcpy` device → host | `copyBufferToBuffer` into a staging buffer, `mapAsync`, wait, `memcpy` | Yes | ≈345 µs per HtoD + dispatch + DtoH round trip (native); ≈410 µs (wasm, JSPI) |
| `cwua_memcpy` device → device | `copyBufferToBuffer` | No | — |
| `cwua_memset(…, 0, …)` | `clearBuffer` | No | — |
| `cwua_memset` with a non-zero value | Small built-in fill kernel | No | — |
| `cwua_launch` | encode + submit | No | ≈15 µs per queued dispatch (native), ≈53 µs (wasm) |

Staging buffers for readback should be pooled. The timings are with a fresh staging buffer per call, so they are upper bounds. [R4](r4-sync-wasm.md) covers waiting, errors and the async API.

## Launch sequence

1. `cwua_launch` stores the groups value in a thread-local slot and calls `__cwua_stub_<kernel>` with the kernel's own prototype ([R1](r1-toolchain.md#launch-macro)).
2. The stub passes the runtime its pointer arguments, scalar arguments and kernel descriptor.
3. The runtime:
   1. resolves each pointer to (buffer, offset);
   2. groups pointers by buffer to get the alias pattern;
   3. checks element-size alignment and the device limits;
   4. looks up or creates the pipeline for (kernel, alias pattern), device-linking the WGSL on first use;
   5. fills the argument block;
   6. creates or reuses the bind group, encodes the dispatch and submits it.
4. It returns without waiting.

## Open questions

| ID | Question | Notes |
|---|---|---|
| ~~R3-Q1~~ | **Decided (user):** option 3. Byte and 16-bit loads are allowed (extracted from `u32` words). Plain byte and 16-bit stores are compile errors that explain the race and offer two fixes: packed stores through a whole-word vector type such as `cwua_uchar4` (fast, no race), or explicit opt-in atomic sub-word stores (correct, slower; makes the binding `array<atomic<u32>>`). The opt-in spelling is open; see [atomics](r2-ast-to-wgsl.md#atomics). | |
| ~~R3-Q2~~ | **Decided (user agreed with recommendation):** immediates when supported and the block fits, uniform buffer otherwise | |
| ~~R3-Q3~~ | **Decided (user):** runtime error at launch when a kernel needs more distinct buffers than the device allows | |
| ~~R3-Q4~~ | **Decided (user):** runtime error. Users can request a larger `maxStorageBufferBindingSize` when creating their device, or `cwua_init_default` requests the adapter maximum. | |
