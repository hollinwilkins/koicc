# R22: Native WebGPU features

**Status:** surveyed and measured on three GPUs. Nothing here is decided except where marked (User).
**Question:** Which of Dawn's native-only features can Koi use without leaving WebGPU? How would memory management change, and what happens on a device without them?
**Answer:** Two groups of features are worth a milestone:
- **Zero-copy memory.** On the M2, a device buffer can be mapped directly (`BufferMapExtendedUsages`). On the M2 and the RTX 2080, host memory can be wrapped as a GPU buffer (`HostMappedPointer`).
- **Subgroups and subgroup matrices.** Both GPUs have them; the M2 and the RTX 2080 also expose their matrix units (tensor cores, SIMD-group matrices).

All of these appear only with Dawn's `allow_unsafe_apis` toggle, apart from plain subgroups, and none of them exist in the browser. Each one can be detected when the device is created. So fallback is graceful as long as the API doesn't promise anything the copy path can't do.

## Contents

- [Evidence](#evidence)
- [What the GPUs offer](#what-the-gpus-offer)
- [Memory management today](#memory-management-today)
- [Zero-copy tiers](#zero-copy-tiers)
  - [Tier 1: mapping device buffers directly](#tier-1-mapping-device-buffers-directly)
  - [Tier 2: wrapping host memory](#tier-2-wrapping-host-memory)
  - [Choosing a tier](#choosing-a-tier)
  - [What stays the same](#what-stays-the-same)
- [Host access API](#host-access-api)
- [Subgroups](#subgroups)
- [Subgroup matrices](#subgroup-matrices)
- [Fallback summary](#fallback-summary)
- [Risks](#risks)
- [Investigations](#investigations)
- [Open questions](#open-questions)

## Evidence

The probe is `~/.cache/koi-research/m22/dawn/features.c`. It creates an adapter with the pinned Dawn (`v20261105.214757`), with and without the `allow_unsafe_apis` toggle, and prints the features, the subgroup sizes, the memory heaps and the subgroup matrix shapes. It was run on:
- the RTX 2080 Super (Vulkan backend, Linux);
- lavapipe (Vulkan backend, Linux);
- the Apple M2 Max (Metal backend, macOS 26.7).

## What the GPUs offer

| Feature | RTX 2080 Super | lavapipe | M2 Max | Browser | Needs unsafe APIs |
|---|---|---|---|---|---|
| `Subgroups` | yes | yes | yes | Chrome only (I22.5) | no |
| `ChromiumExperimentalSubgroupMatrix` | yes | not checked | yes | no | yes |
| `BufferMapExtendedUsages` | no | no | yes | no | yes |
| `BufferMapWriteExtendedUsages` | no | no | no | no | yes |
| `HostMappedPointer` | yes | no | yes | no | yes |
| `SharedBufferMemoryHostPointer` | no | no | no | no | yes |
| `AdapterPropertiesMemoryHeaps` | yes | yes | yes | no | no |

Without the toggle, the RTX 2080 and the M2 report only `Subgroups` and `AdapterPropertiesMemoryHeaps` from this list.

Memory heaps reported by `AdapterPropertiesMemoryHeaps`:

| GPU | Heap | Properties | Size |
|---|---|---|---|
| RTX 2080 Super | 0 | DeviceLocal, HostUncached | 8 GiB (VRAM) |
| | 1 | HostVisible, HostCoherent, HostUncached, HostCached | 23 GiB (system RAM) |
| | 2 | DeviceLocal, HostVisible, HostCoherent, HostUncached | 246 MiB (the PCIe BAR window) |
| M2 Max | 0 | DeviceLocal, HostVisible, HostCoherent, HostCached | 52 GiB (unified) |

So the M2 is one unified heap. The RTX 2080 has a small window of VRAM the host can map directly, and system RAM the GPU reaches over PCIe.

## Memory management today

- **Addresses.** `koi_malloc` hands out addresses from a 1 TiB range reserved with `mmap(PROT_NONE)` (above linear memory on wasm). They are never dereferenced on the host; `koi_dptr` makes that a compile error ([plan: device pointers](../planning/plan.md#device-pointers)).
- **Storage.** Each allocation is one GPU-only buffer (`Storage | CopySrc | CopyDst`).
- **Host to device.** Koi submits pending work, then calls `wgpuQueueWriteBuffer`. Dawn copies the data into its own staging memory, then the GPU copies it into the buffer: two copies.
- **Device to host.** The GPU copies into a staging buffer, Koi maps it, waits, and copies out with `memcpy`: two copies and a round trip.

On the M2 every one of those copies moves data within the same physical memory.

## Zero-copy tiers

### Tier 1: mapping device buffers directly

`BufferMapExtendedUsages` allows `MapRead` and `MapWrite` together with `Storage`. With it:
- `koi_malloc` creates buffers with `MapRead` added;
- a device-to-host copy maps the buffer itself instead of copying into a staging buffer, then copies out with `memcpy`.

That saves one copy on every read back. Writes don't change, because `BufferMapWriteExtendedUsages` isn't offered by any of the three GPUs. A mapped buffer can't be used by the GPU, so Koi must unmap before the next submit that uses it. The change is internal and small. Only the M2 has the feature.

### Tier 2: wrapping host memory

`HostMappedPointer` creates a GPU buffer over memory the program already owns (`WGPUBufferHostMappedPointer`: the pointer, plus a callback for when Dawn stops using it). The pointer must be aligned to `WGPUDawnHostMappedPointerLimits.hostMappedPointerAlignment`, which is the page size (I22.1).

Koi's address reservation fits this well. `koi_malloc` would:
1. commit real pages at the address it already reserved (`mmap(MAP_FIXED)` over the `PROT_NONE` range);
2. wrap those pages as the allocation's GPU buffer.

The device pointer is then also a valid host pointer:
- **Host to device** becomes "wait for GPU work that uses the destination, then `memcpy`".
- **Device to host** becomes "wait for GPU work that writes the source, then `memcpy`".
- There is no staging memory at all.
- Optionally, the host can read and write the allocation in place ([Host access API](#host-access-api)).

**On a discrete GPU this is a trap.** On the RTX 2080 the wrapped memory stays in system RAM, so every kernel access crosses PCIe. That is fine for data written once and read once in order, and very slow for anything a kernel reads repeatedly.

### Choosing a tier

Koi picks per device, when the context is created:

| Device | Default | Why |
|---|---|---|
| One heap that is both `DeviceLocal` and `HostVisible` (M2) | Tier 2 | All memory is the same RAM |
| Has Tier 1 only | Tier 1 | |
| Discrete GPU (RTX 2080) | Today's copy path | Wrapped memory is slow for kernels |
| Browser, lavapipe | Today's copy path | No features |

On a discrete GPU, wrapped memory could still be offered on request, like CUDA's pinned host memory. That would need an allocation flag (R22-Q3).

An environment variable such as `KOI_MEMORY=copy` would force a lower tier, so the fallbacks can be tested on capable hardware.

### What stays the same

- `koi_malloc`, `koi_memcpy`, `koi_memset` and `koi_free` keep their signatures and meaning.
- **Synchronization stays.** A kernel in flight owns its buffers, so the host must still wait before touching them. The tiers remove copies, not waits.
- The binding model, aliasing rules and per-buffer WGSL specialization are unchanged. Kernels still see one binding per buffer; only where the buffer's memory lives changes.

## Host access API

The user proposed one call that returns device memory itself where possible and copies where not, so callers write one code path (User). As proposed, it takes a destination, a source, the destination buffer's length and an output for the required size. Under unified memory the destination is set to the source. If a copy is needed and the buffer is too small, it fails and reports the size needed.

Discussion before this document suggested four changes (Claude, not yet answered):
1. **Separate the caller's buffer from the result pointer.** If one argument is both the caller's buffer and the output, unified memory overwrites the caller's only pointer to their buffer.
2. **An explicit source length**, instead of "to the end of the allocation".
3. **A distinct error** for "buffer too small" rather than `KOI_ERROR_OUT_OF_MEMORY`, which means an allocation failed.
4. **A matching release call.** Under unified memory, writes through the returned pointer reach device memory. On the copy path they land in the caller's buffer and are lost unless something copies them back.

The resulting sketch:

```c
/* Make len bytes at device pointer src accessible to the host.
 * Unified memory: *out = src and *required = 0; buf may be NULL.
 * Copy path: waits for GPU work on src, copies into buf (unless write-only), *out = buf.
 *   If buf_len < len: fails, sets *required = len and copies nothing. */
koi_result koi_host_acquire(koi_dptr(const void) src, size_t len, unsigned flags,
                            void *buf, size_t buf_len, void **out, size_t *required);
/* Ends host access. Copy path with KOI_HOST_WRITE: copies buf back to src. */
koi_result koi_host_release(koi_dptr(void) src, const void *out, size_t len, unsigned flags);
```

Rules:
- `flags` is `KOI_HOST_READ`, `KOI_HOST_WRITE` or both. A write-only acquire skips the copy in; a read-only one skips the copy back.
- Calling with `buf = NULL` asks for the size. Under unified memory that call already succeeds with `*out = src`, so the usual "ask, allocate, call" pattern never allocates on the M2.
- Acquire always waits for GPU work on `src`, on every tier.
- Launching a kernel that uses a range while it is acquired is a race. Debug builds could track acquired ranges and fail such launches.

## Subgroups

A subgroup is the set of invocations that run in lockstep on one SIMD unit (a warp on NVIDIA, a SIMD-group on Apple). WGSL exposes them with `enable subgroups;` and built-ins such as `subgroupAdd`, `subgroupBroadcast`, `subgroupShuffle`, `subgroupBallot`, `subgroup_size` and `subgroup_invocation_id`.

| GPU | Subgroup size |
|---|---|
| RTX 2080 Super | 32 |
| M2 Max | 32 |
| lavapipe | 8 (from Vulkan, [R23](r23-vulkan.md#evidence)) |

Proposal:
- **Device built-ins** mirror the WGSL ones with Koi names, such as `koi_subgroup_add(x)`, `koi_subgroup_size` and `koi_subgroup_id`. On the CPU runtime a subgroup is one invocation (size 1), so every built-in has a trivial host body.
- **A runtime error when missing** (User). The device pass records that a kernel uses subgroups, as it already does for `f16` (`koi__kernel_flags`). Launching it on a device without the feature returns `KOI_ERROR_UNSUPPORTED` with a message naming the kernel and the feature. It is not a compile-time requirement.
- **A feature query** so a program can choose a kernel before launching, such as `koi_device_has(KOI_FEATURE_SUBGROUPS)` (R22-Q1).
- Code must not assume a size: it varies from 8 to 32 on the three GPUs above.

## Subgroup matrices

`ChromiumExperimentalSubgroupMatrix` gives a subgroup cooperative access to the GPU's matrix units: load a tile, multiply-accumulate, store. The shapes differ between GPUs:

| GPU | Inputs → result | Shapes (M×N×K) |
|---|---|---|
| RTX 2080 Super | f16 → f16, f16 → f32 | 16×16×16, 16×8×16, 16×8×8 |
| | u8/i8 → u32/i32 | 16×16×32, 16×8×32 |
| M2 Max | f32 → f32, f16 → f16 | 8×8×8 |

No shape is common to both GPUs. So portable code must ask which shapes exist and choose, and the API needs a query that returns the list (from `WGPUAdapterPropertiesSubgroupMatrixConfigs`). Device built-ins would take the shape as compile-time constants, and launching a kernel whose shape the device lacks would be a runtime error, as for subgroups.

This is the most experimental item here: the feature is marked Chromium-experimental, and its WGSL syntax may change with Dawn releases. It could be split into its own later step (R22-Q4).

## Fallback summary

| Feature | Without it |
|---|---|
| Tier 1 or 2 memory | Today's copy path. Identical results; only speed differs. |
| Host access API | Copies into the caller's buffer. Same results. |
| Subgroups | `KOI_ERROR_UNSUPPORTED` at launch (User); a query lets programs choose another kernel |
| Subgroup matrices | Same, plus a shape query |

The one thing the copy path can't emulate is a promise that host code may dereference device pointers directly. The proposal above never makes that promise: host access always goes through acquire and release.

## Risks

- **Unsafe APIs.** Everything except plain subgroups needs `allow_unsafe_apis`. It exposes experimental features; their API can change between Dawn releases. Koi pins Dawn, so a change shows up only when Koi upgrades Dawn, but each upgrade could break these paths.
- **Two memory paths to test.** CI has lavapipe and the RTX 2080, neither of which has unified memory. Tier 2 can be tested on the RTX 2080 (it has `HostMappedPointer`), which covers correctness but not the M2's performance.
- **Wrapped memory lifetime.** Dawn calls the dispose callback when it no longer uses the memory. `koi_free` must not unmap the pages before that.

## Investigations

| ID | Investigation |
|---|---|
| I22.1 | `hostMappedPointerAlignment` on each GPU (expected: page size, 16 KiB on Apple), and whether wrapping a range inside Koi's reservation works |
| I22.2 | Speed of each tier on the M2: read back and upload at 1 MiB to 1 GiB, against today's path |
| I22.3 | Kernel speed on wrapped memory on the RTX 2080 (PCIe), to confirm it should stay opt-in on discrete GPUs |
| I22.4 | Whether the Tier 1 map and unmap around every read back costs more than it saves for small reads |
| I22.5 | Subgroups in Chrome and Firefox through emdawnwebgpu |

## Open questions

| ID | Question | Suggested answer |
|---|---|---|
| R22-Q1 | A general feature query, `koi_device_has(feature)`, covering f16, subgroups and subgroup matrices? | Yes |
| R22-Q2 | Host access: the acquire and release pair, with read and write flags, in place of a single call? | Yes; without release, writes are silently lost on the copy path |
| R22-Q3 | Wrapped host memory on discrete GPUs: never, or on request through an allocation flag? | On request only |
| R22-Q4 | Subgroup matrices in this milestone, or later? | Later; the feature is experimental and shapes differ per GPU |
| R22-Q5 | "Buffer too small": reuse `KOI_ERROR_INVALID_VALUE`, or add `KOI_ERROR_BUFFER_TOO_SMALL`? | Add the new code |
| R22-Q6 | Is turning on `allow_unsafe_apis` by default acceptable? | Yes, since Dawn is pinned |
