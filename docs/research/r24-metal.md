# R24: Metal backend

**Status:** surveyed; key mechanisms verified on the M2 Max (macOS 26.7.3, Xcode 26.3). Nothing here is decided except where marked (User).
**Question:** How would Koi run device code on Metal directly, by emitting MSL as it emits WGSL today, and which Metal-only features could it expose?
**Answer:**
- **MSL fits Koi better than WGSL does.** MSL is based on C++, so C pointers, pointer arithmetic, structs holding pointers, casts between integers and pointers, and 64-bit integers all exist as they are.
- **Verified on the M2:** a host-built linked list in shared memory was walked by a kernel through GPU addresses, with no copies. Metal compiles MSL source at run time with no extra dependency.
- **Most of the WGSL pointer restrictions would go away**, as on Vulkan ([R23](r23-vulkan.md#restrictions-that-go-away)).
- Metal-only features worth exposing: unified memory by default, SIMD-group functions and matrices, tile memory and framebuffer reads on Apple GPUs, mesh shaders, ray tracing, and GPU-driven command encoding. Metal has no geometry shaders, no tessellation shaders and no `double`.
- **The main cost:** the Metal API is Objective-C, so the runtime's Metal part must be Objective-C or call the Objective-C runtime from C.

## Contents

- [Evidence](#evidence)
- [MSL as the output](#msl-as-the-output)
  - [When MSL is compiled](#when-msl-is-compiled)
- [Pointer model](#pointer-model)
- [Memory](#memory)
- [Device features](#device-features)
- [Calling Metal from C](#calling-metal-from-c)
- [Host API](#host-api)
- [Graphics](#graphics)
- [Platforms and testing](#platforms-and-testing)
- [Risks](#risks)
- [Investigations](#investigations)
- [Open questions](#open-questions)

## Evidence

Prototypes are in `~/.cache/koi-research/m22/metal/`:

| File | What it showed |
|---|---|
| `q.m` | Device properties: unified memory, Metal 3 and Metal 4 families, Apple 7 and 8 families (not 9), argument buffers tier 2, ray tracing, a maximum buffer of 38.9 GiB |
| `k.metal` | A kernel that chases pointers stored in structs (`device node *next`), with 64-bit integers, compiles for MSL 3.0 to 4.0 |
| `p.metal` | Casting a 64-bit integer to a `device float *` compiles |
| `run.m` | End to end: 256 linked lists built by the host in a shared buffer, using the buffer's `gpuAddress`. Kernel arguments go through `setBytes`, and the kernel walks the lists and writes 64-bit sums. All correct. |

One finding from `k.metal`: `simd_sum` (a SIMD-group reduction) rejects 64-bit integers. Not every built-in accepts every type that plain arithmetic does.

## MSL as the output

The emitter would write MSL, Metal's C++-based shading language. Compared with WGSL:

| C feature | WGSL | MSL |
|---|---|---|
| Pointers, arithmetic, comparison, NULL | Emulated as (binding, offset) | Native: `device T *` |
| Pointers stored in memory | Arenas only, as `vec2<u32>` | Native |
| `char`, `short` loads and stores | Word extraction; stores are errors | Native |
| 64-bit integers | No | `long`, `ulong` |
| `double` | No | No |
| `goto`, recursion | No | No |
| Function pointers | No | Visible functions on Apple GPUs (not explored) |
| `switch` fall-through | Rewritten | Native |
| Struct layout | Must match WGSL's rules | C-like; matches the host for most types (I24.3) |

So the MSL emitter would be closer to a pretty-printer than the WGSL one is.

### When MSL is compiled

Metal compiles MSL source at run time (`newLibraryWithSource`), with no toolchain installed. So the WGSL design carries over unchanged: object files register MSL fragments, and the runtime assembles and compiles a module on a kernel's first launch. The offline compiler (`xcrun metal`) is a separate download in Xcode 26 ("Metal Toolchain") and isn't needed. Compiled pipelines can be cached across runs with Metal binary archives (I24.2).

## Pointer model

As on Vulkan, a Koi device pointer would be the GPU address (`MTLBuffer.gpuAddress`). Kernels receive it as a 64-bit integer in their argument block and cast it to a pointer:

```metal
struct args { ulong heads, out; uint n; };
kernel void walk(constant args &A [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  device node *nd = reinterpret_cast<device node *>(A.heads) + i;
  ...
}
```

The program must tell Metal which buffers a pass uses (`useResource`), since Metal can't see addresses inside argument data. Koi knows every live allocation, so it can declare all of them, or the ones a kernel's arguments point into (I24.1).

The GPU address differs from the host address of the same shared memory: `0x1500000000` against `0x100b7c000` in `run.m`. The same collision concern as Vulkan applies ([R23](r23-vulkan.md#device-addresses-on-the-host)).

Restrictions that go away are the same as on Vulkan ([R23](r23-vulkan.md#restrictions-that-go-away)), except `double`, which Metal doesn't have.

## Memory

Every Apple-silicon Mac has unified memory, so the Metal backend can make zero-copy the default:
- `koi_malloc` creates `MTLStorageModeShared` buffers. The host can read and write them through `contents`, and the GPU through `gpuAddress`.
- `koi_memcpy` becomes "wait for GPU work on the range, then `memcpy`": one copy instead of two, and no staging.
- The [host access API](r22-webgpu-native-features.md#host-access-api) returns the buffer's own memory, with no copy at all.

Intel Macs with discrete GPUs would need private buffers and staging. Koi's macOS support is Apple silicon only (M21), so this can be left out.

## Device features

| Feature | On the M2 | Koi exposure (proposed) |
|---|---|---|
| Unified memory | Verified | Default memory model |
| Real pointers, 64-bit integers | Verified | The pointer model, `long` |
| SIMD-groups (size 32) | Verified via Dawn ([R22](r22-webgpu-native-features.md#subgroups)) | The same subgroup built-ins as WebGPU and Vulkan |
| SIMD-group matrices (8×8, f32 and f16) | Shapes reported via Dawn | Backend-specific built-ins |
| Threadgroup memory, imageblocks, tile shaders | Apple GPUs (not tested) | Tile memory on tile-based GPUs: fast per-tile storage between draws |
| Framebuffer reads in fragment shaders | Apple GPUs (not tested) | Reading the current target color (programmable blending) |
| Raster order groups | Not tested | Ordered access in fragment shaders |
| Mesh and object shaders (Metal 3) | Metal 3 family: yes | Same shader kinds as Vulkan's mesh and task |
| Ray tracing | `supportsRaytracing` = yes | Intersection in kernels; acceleration structures from host API |
| Argument buffers tier 2 | Yes | Bindless textures |
| Indirect command buffers | Not tested | GPU-driven encoding of draws and dispatches |
| Metal 4 (macOS 26) | Metal 4 family: yes | New command model and tensors in shaders; not explored |
| Geometry, tessellation shaders | No | Not available. Tessellation exists as compute-generated factors plus post-tessellation vertex functions. |
| `double` | No | Not available |

## Calling Metal from C

The Metal API is Objective-C. `koi.h` is C, and `koicc` compiles the runtime from it itself ([plan: components](../planning/plan.md#components)). Options:

| Option | How | Trade-off |
|---|---|---|
| (a) Objective-C runtime part | `koicc` compiles the Metal part of the runtime as Objective-C (`-x objective-c`, ARC off) on Apple | Natural Metal code; the runtime is still one file with a guarded section; the user's own compiler must accept Objective-C (Apple Clang does) |
| (b) Plain C via `objc_msgSend` | Call Metal through the Objective-C runtime's C functions | Stays C; verbose and easy to get wrong (every call is a cast of `objc_msgSend`) |
| (c) metal-cpp | Apple's C++ wrapper | Needs C++ in the runtime |

Suggestion: (a). Public handles in the C API would be `void *` (or opaque typedefs) holding `id<MTLDevice>`, `id<MTLBuffer>` and so on, which Objective-C callers bridge with a cast.

## Host API

Backend-specific, as for Vulkan ([R23](r23-vulkan.md#host-api)) (User):

| Today (WebGPU) | Metal equivalent (sketch) |
|---|---|
| `koi_context_create(WGPUDevice)` | `koi_mtl_context_create(id<MTLDevice>, id<MTLCommandQueue>)` |
| `koi_get_buffer` | `koi_mtl_get_buffer(ptr, &id<MTLBuffer>, &offset)` |
| `koi_set_command_encoder` | `koi_mtl_set_command_buffer(id<MTLCommandBuffer>)` |
| Texture and sampler parameters | `id<MTLTexture>`, `id<MTLSamplerState>` |
| `koi_draw_config` | A Metal draw config: `MTLRenderPassDescriptor`-like targets, pipeline state |

## Graphics

`__vertex__` and `__fragment__` map to MSL `vertex` and `fragment` functions. Varyings become a `[[stage_in]]` struct; interpolation, attribute records, blending and multiple targets all have equivalents. Koi's implicit render passes map to `MTLRenderCommandEncoder`s. Presentation to a window (`CAMetalLayer`) stays the program's job, as on WebGPU.

## Platforms and testing

- **macOS on Apple silicon** only. iOS would be similar but is out of scope.
- **No CI coverage today.** The Mac is reached over SSH for manual runs (M21). Without a macOS runner, each Metal change needs a manual test run (R24-Q4).
- No new dependencies: Metal and Foundation are system frameworks.

## Risks

- The emitter split ([R23: work this needs](r23-vulkan.md#work-this-needs)) must already exist, or Metal pays for it.
- Objective-C in the runtime is a new language for the codebase.
- Without CI, regressions on Metal surface late.

## Investigations

| ID | Investigation |
|---|---|
| I24.1 | Cost of declaring every allocation with `useResource` (or residency sets on Metal 4) for each pass, against tracking which allocations a kernel can reach |
| I24.2 | Run-time MSL compile time per kernel, and binary archives for caching |
| I24.3 | Struct layout: where MSL's alignment rules differ from the host's (vectors such as `float3`, `half`) |
| I24.4 | Launch overhead on Metal against Dawn's Metal backend |
| I24.5 | Metal 4's command model and shader tensors: worth targeting directly? |

## Open questions

| ID | Question | Suggested answer |
|---|---|---|
| R24-Q1 | Metal part of the runtime in Objective-C, plain C through `objc_msgSend`, or metal-cpp? | Objective-C, compiled by `koicc` on Apple |
| R24-Q2 | Shared (zero-copy) memory as the default on Metal? | Yes; Koi supports only Apple silicon |
| R24-Q3 | Which Metal features in the first Metal milestone? | Pointers, 64-bit integers, byte stores, subgroups, unified memory; then mesh shaders, SIMD-group matrices, tile memory; ray tracing later |
| R24-Q4 | Add a macOS CI runner on the MacBook before this milestone? | Yes |
| R24-Q5 | Target Metal 3 or Metal 4? | Metal 3 (MSL 3.0) for the base, Metal 4 features as extras |
