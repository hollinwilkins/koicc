# R26: Unified API

**Status:** framing only. This milestone comes after the backend-specific milestones; this document records what they need to keep in mind.
**Question:** Once Koi has WebGPU, Vulkan, Metal, GLES 2.0 and CPU backends, each with its own API, what single API should sit over them? How do programs still use one backend's features when they want to?
**Answer:**
- **The plan, as given by the user:** backend-specific APIs come first, exposing everything each backend can do, as Koi exposes WebGPU today. A unified API, probably close to WebGPU, comes after as its own milestone, and must let programs specialize per backend when they want to (User).
- **Most of the compute API is already unified.** `koi_malloc`, `koi_memcpy`, `koi_launch`, events and the device language don't mention WebGPU. What is backend-specific is graphics, textures, samplers and interop.
- Questions that affect the earlier milestones are marked "needed early".

## Contents

- [What is backend-specific today](#what-is-backend-specific-today)
- [Shape of a unified API](#shape-of-a-unified-api)
- [Specializing host code](#specializing-host-code)
- [Specializing device code](#specializing-device-code)
- [Differences the unified API must absorb](#differences-the-unified-api-must-absorb)
- [Decisions](#decisions)
- [Open questions](#open-questions)

## What is backend-specific today

| Area | Backend-neutral | Uses WebGPU types |
|---|---|---|
| Contexts | `koi_init_default`, `koi_init_host`, `koi_set_context` | `koi_context_create(WGPUDevice)`, `koi_context_get_device` |
| Memory | `koi_malloc`, `koi_free`, `koi_memcpy`, `koi_memset` | `koi_get_buffer` (returns `WGPUBuffer`) |
| Launches, events, errors, `printf` | All | |
| Command recording | `koi_submit` | `koi_set_command_encoder`, `koi_set_render_pass` |
| Graphics | `koi_draw` and `koi_draw_prepare` (the macros) | `koi_draw_config` (WebGPU state structs, `WGPUTextureView` targets), `koi_texture_clear`, `koi_clear_depth` |
| Textures, samplers | | `koi_texture` (wraps `WGPUTexture`), `koi_sampler_create`, texture copies, `WGPUTextureView`/`WGPUSampler` parameters |
| Device language | Everything, except: | Inline WGSL (`koi_wgsl`, M14) is WGSL-only |

So the backend-specific milestones mostly duplicate the graphics and texture surface per backend. Kernels and memory need no new API.

**Naming (decided).** Backend-specific API gets one prefix per backend (User):

| Backend | Prefix |
|---|---|
| WebGPU | `koiw_` |
| Vulkan | `koiv_` |
| Metal | `koim_` |
| OpenGL ES 2.0 | `koiges20_` (spelling to confirm) |

Today's WebGPU-specific names (`koi_context_create(WGPUDevice)`, `koi_get_buffer`, `koi_draw_config`, `koi_texture`, and so on) are renamed to `koiw_*`. The backend-neutral API keeps `koi_*`, and the unified API will use `koi_*` too. Which milestone does the rename is open (R26-Q4).

## Shape of a unified API

Directions to choose between in this milestone, not now:

| Option | Handles | Descriptors and enums |
|---|---|---|
| (a) Koi objects | `koi_texture`, `koi_sampler`, Koi pipeline state: owned by Koi, backed by whichever backend | Koi's own, modeled on WebGPU's |
| (b) WebGPU vocabulary | Koi objects, as in (a) | WebGPU's own structs and enums from `webgpu.h`, which compile without Dawn, used on every backend |
| (c) Thin | No unified objects; programs pick a backend's API, and Koi unifies only what is already neutral | |

Option (b) saves writing and documenting a second copy of WebGPU's descriptors. Option (a) avoids tying non-WebGPU backends to WebGPU's header and release cycle.

## Specializing host code

Whatever the shape, programs need escape hatches:
- **Native handles from unified objects:** `koi_texture_get_vk(t)` returns the `VkImage` and `VkImageView`; the WebGPU and Metal equivalents return theirs.
- **Unified objects from native handles:** wrap a program's own `VkImage` or `id<MTLTexture>` as a `koi_texture`.
- **Queries:** `koi_context_backend(ctx)`, the feature query proposed in [R22](r22-webgpu-native-features.md#subgroups) (`koi_device_has`), and limits.

## Specializing device code

Kernels need a way to use a backend's own built-ins (SIMD-group matrices on Metal, cooperative matrices on Vulkan) and fall back elsewhere. This is **needed early**: the first backend with its own built-ins faces it. Options:

| Option | How | Trade-off |
|---|---|---|
| (a) Per-backend preprocessor | The device pass compiles each source once per backend, defining `__KOI_BACKEND_METAL__` and so on; code uses `#ifdef` | Plain C and familiar; device compile time multiplies by the number of backends |
| (b) Backend constant | A built-in `koi_backend` that the emitter folds to a constant per backend; backend-only built-ins are allowed only inside `if (koi_backend == KOI_BACKEND_METAL)` | One compile; needs the emitter to treat the guard specially |
| (c) Host selection | Separate kernels per backend; the host picks one with `koi_context_backend` or `koi_device_has` | No new mechanism; duplicated kernel code |

Options (a) and (c) work together, and (c) needs nothing new.

**Decided:** option (a). The device pass compiles for the backends the program selects, and code uses `#ifdef` to differ per backend (User, [R23-Q1](r23-vulkan.md#decisions)).

## Differences the unified API must absorb

Examples already measured:
- **Matrix shapes:** the RTX 2080 offers 16×16×16 and 16×8×16 tiles; the M2 only 8×8×8. There is no common shape ([R22](r22-webgpu-native-features.md#subgroup-matrices)).
- **Subgroup sizes:** 32 on the RTX 2080 and M2, 8 on lavapipe, and 1 on the CPU runtime.
- **Pointers:** real addresses on Vulkan, Metal and the CPU runtime; bindings on WebGPU; none in GLES 2.0 shaders.
- **Shader kinds:** geometry and tessellation shaders exist on Vulkan only; mesh shaders on Vulkan and Metal; compute is CPU-only on GLES 2.0.
- **Memory:** unified on the M2, discrete on the RTX 2080, host memory on the CPU runtime and GLES 2.0.

These suggest the unified API is mostly queries plus a common core, rather than emulating every feature everywhere.

## Decisions

Answered by the user on 2026-12-10.

| ID | Question | Decision |
|---|---|---|
| R26-Q1 | Naming of backend-specific API | `koiw_`, `koiv_`, `koim_`, `koiges20_` per backend; today's WebGPU-specific names become `koiw_*` (User) |
| R26-Q2 | Specializing device code | Per-backend preprocessor macros, for the backends selected at compile time (User) |
| R26-Q3 | Unified API vocabulary | Koi's own descriptors, not `webgpu.h` types (User) |

## Open questions

| ID | Question | Suggested answer |
|---|---|---|
| R26-Q4 | Which milestone renames today's WebGPU-specific API to `koiw_*`? | M22, before any other backend adds its own prefix |
