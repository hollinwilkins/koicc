# R23: Vulkan backend

**Status:** surveyed; key mechanisms verified on the RTX 2080 and lavapipe. Nothing here is decided except where marked (User).
**Question:** How would Koi run device code on Vulkan directly, without WGSL or Dawn, and which Vulkan-only features could it expose?
**Answer:**
- **Generating SPIR-V with LLVM doesn't work for C.** LLVM 21's Vulkan SPIR-V target is built for HLSL. On plain C it produced invalid modules and dropped a pointer index.
- **GLSL works**, which the user accepted as the fallback (User: "If SPIR-V is not an easy path, make Vulkan work like WebGPU and Metal, and emit GLSL"). Koi would emit GLSL 4.60 the way it emits WGSL today, and compile it with glslang.
- **The big gain is real pointers.** With `GL_EXT_buffer_reference` (buffer device address), C pointers become 64-bit GPU addresses. A host-built linked list was walked by a kernel on both devices, with no copies. Most of the pointer restrictions WGSL forces would go away on Vulkan.
- Both devices also offer 64-bit integers and floats, byte stores, 64-bit and float atomics, subgroups, cooperative matrices, mesh, geometry and tessellation shaders, and ray queries.

## Contents

- [Evidence](#evidence)
- [Why not LLVM's SPIR-V target](#why-not-llvms-spir-v-target)
- [GLSL as the output](#glsl-as-the-output)
  - [When GLSL is compiled](#when-glsl-is-compiled)
- [Pointer model](#pointer-model)
  - [Restrictions that go away](#restrictions-that-go-away)
  - [Device addresses on the host](#device-addresses-on-the-host)
- [Memory](#memory)
- [Device features](#device-features)
- [Host API](#host-api)
- [Graphics](#graphics)
- [Kernels that only some backends can run](#kernels-that-only-some-backends-can-run)
- [Platforms and testing](#platforms-and-testing)
- [Work this needs](#work-this-needs)
- [Risks](#risks)
- [Investigations](#investigations)
- [Decisions](#decisions)

## Evidence

Prototypes are in `~/.cache/koi-research/m22/`:
- `llvm-spirv/`: C compiled with the pinned Clang 21 for `spirv-unknown-vulkan1.3-compute` and `spirv64-unknown-unknown`.
- `vk/walk.comp` and `vk/probe.c`: a GLSL kernel compiled with glslang 16.7.0, run through the plain Vulkan API (headers 1.4.341). The probe prints each device's features, then builds 256 linked lists (up to 256 nodes each) directly in mapped memory. A kernel walks them through device addresses, and the probe checks the sums.

| Device | Vulkan | Linked-list walk |
|---|---|---|
| RTX 2080 Super (NVIDIA 620.73) | 1.4 | correct |
| lavapipe (Mesa 26.2, LLVM 22) | 1.4 | correct |

## Why not LLVM's SPIR-V target

The user suggested LLVM may already emit SPIR-V. It does, but not usefully for this:

- **`spirv64-unknown-unknown`** produces OpenCL-flavored SPIR-V (`Kernel`, `Addresses`, `Physical64 OpenCL` memory model). Vulkan doesn't accept it.
- **`spirv-unknown-vulkan1.3-compute`** produces Vulkan-flavored SPIR-V (`Logical GLSL450`), but the module is wrong for plain C:
  - it declares both `Shader` and `Kernel` capabilities, which Vulkan rejects;
  - for `y[i] = a * x[i] + y[i]`, the index `i` disappeared: logical addressing has no pointer arithmetic, and the backend silently dropped it.

The Vulkan path exists for Clang's HLSL front end, which marks resources with HLSL types. Making it work for C would mean writing our own LLVM IR lowering for buffer device addresses, inside a backend we don't control. Emitting SPIR-V directly from the AST is possible but means writing a binary module builder and structured control flow by hand. GLSL needs neither.

## GLSL as the output

The emitter would write GLSL 4.60 for Vulkan with these extensions, all available on both devices:

| Extension | Used for |
|---|---|
| `GL_EXT_buffer_reference` | Pointers as 64-bit addresses |
| `GL_EXT_shader_explicit_arithmetic_types_int64` (and `int8`, `int16`, `float16`) | `long`, `char` and `short` arithmetic, `_Float16` |
| `GL_EXT_shader_8bit_storage`, `GL_EXT_shader_16bit_storage` | Byte and 16-bit loads and stores |
| `GL_KHR_shader_subgroup_*` | Subgroups |
| `GL_EXT_shader_atomic_int64`, `GL_EXT_shader_atomic_float` | 64-bit and float atomics |
| `GL_KHR_cooperative_matrix` | Matrix units |

GLSL is C-like, so the emitter's output is closer to the input than WGSL is: structs, `for`, `do`/`while`, `switch` with fall-through, `?:` and casts all exist. There are still no `goto`, recursion or function pointers.

### When GLSL is compiled

Today WGSL fragments are registered by each object file, assembled into a module on a kernel's first launch, and compiled by Dawn ([plan: device linking](../planning/plan.md#device-linking)). Vulkan has no GLSL compiler built in, so Koi has to bring one. Options:

| Option | How | Trade-off |
|---|---|---|
| (a) glslang in the runtime | Same design as WGSL: assemble GLSL on first launch, compile with glslang linked into the program | One design for every backend; adds glslang to every Vulkan program (size: I23.2) |
| (b) glslang in `koicc` | Compile each kernel to SPIR-V at build time | No runtime dependency; but kernels whose device functions come from other object files can't be compiled until link time, so `koicc` would compile at link time instead |

WGSL needed runtime assembly because each alias pattern gets its own entry point. With device addresses, Vulkan kernels need no per-call specialization ([Pointer model](#pointer-model)), so (b) is possible. (a) is simpler and matches Metal ([R24](r24-metal.md#when-msl-is-compiled)). Suggestion: (a) first, with Vulkan's pipeline cache saved to disk to avoid recompiling on every run (I23.3).

## Pointer model

Every Koi device pointer is a 64-bit GPU address (`VK_KHR_buffer_device_address`, core in Vulkan 1.2). In GLSL, a pointer to `T` is a `buffer_reference` block type holding `T`, and arithmetic is done on the address as a `uint64_t`:

```glsl
layout(buffer_reference) buffer Node;
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Node { int v; int pad; Node next; };
layout(push_constant) uniform Args { Node heads; I64s out_; uint n; } a;
...
Node nd = Node(uint64_t(a.heads) + 16ul * i);
while (uint64_t(nd) != 0ul) { s += nd.v; nd = nd.next; }
```

(Excerpt from `vk/walk.comp`.) Kernel arguments, pointers included, go in push constants: 256 bytes on both devices, against the 64 bytes WebGPU immediates allow. There are no descriptor sets and no bindings for buffers.

### Restrictions that go away

| Restriction on WebGPU today | On Vulkan |
|---|---|
| A pointer's buffer must be known at compile time | Gone: a pointer is an address |
| No pointers stored in structs or arrays | Gone |
| No pointer comparison, subtraction, NULL checks, integer casts | Gone |
| Device functions specialized per buffer and alias pattern | Gone: one function, one pipeline per kernel |
| Aliased arguments share a binding | Gone: aliasing is just two addresses |
| Byte and 16-bit stores are compile errors | Allowed (8- and 16-bit storage) |
| No 64-bit integers or `double` | Allowed |
| Atomics are relaxed 32-bit only | 64-bit atomics, float atomics; other memory orders need the Vulkan memory model (I23.5) |
| Arenas are a separate pointer model ([R7](r7-arenas.md)) | Arenas are ordinary memory |

Still banned: recursion, function pointers, `goto` and mutable globals.

### Device addresses on the host

The address the GPU uses is not the address the host maps the memory at. On the RTX 2080 the first buffer's device address was `0x55f0000`. On lavapipe it is a real host address, because lavapipe's memory is host memory.

Koi already treats device pointers as values the host never dereferences, and arenas already store device addresses in memory ([R7](r7-arenas.md#pointers-in-memory)). So on Vulkan, a Koi device pointer would simply *be* the GPU address. One problem: `koi_memcpy` infers the copy direction by looking up the pointer in Koi's table of allocations. If a GPU address ever equals a real host address, a host pointer could be mistaken for a device pointer. A fix is to reserve each GPU address range in the host's address space (`mmap(PROT_NONE)` with `MAP_FIXED_NOREPLACE`), so no host data can live there, and reallocate on the rare collision (I23.4).

## Memory

Vulkan lets Koi choose the memory type per allocation. The RTX 2080 and lavapipe both have a type that is device-local *and* host-visible. On the RTX 2080 that's the 246 MiB PCIe BAR window ([R22](r22-webgpu-native-features.md#what-the-gpus-offer)); with Resizable BAR enabled in firmware it would be all of VRAM.

- **Default:** device-local memory, with uploads and read backs through a staging buffer, as today.
- **Unified memory devices** (integrated GPUs, lavapipe): map allocations directly. This is [R22's Tier 2](r22-webgpu-native-features.md#tier-2-wrapping-host-memory) with no special feature: the host maps the allocation's memory, and `koi_host_acquire` returns the mapped pointer.
- **Host memory on request:** `VK_EXT_external_memory_host` wraps the program's memory, as `HostMappedPointer` does on Dawn.

The [host access API](r22-webgpu-native-features.md#host-access-api) works the same on Vulkan, so programs that use it get zero-copy wherever the device allows it.

## Device features

Measured on both devices (all supported on both):

| Feature | Koi exposure (proposed) |
|---|---|
| Buffer device address | The pointer model |
| `shaderInt64`, `shaderFloat64`, `shaderInt8`, `shaderInt16`, `shaderFloat16` | `long`, `double`, `char`/`short` arithmetic, `_Float16` |
| 8- and 16-bit storage | Byte and 16-bit stores |
| 64-bit atomics, float32 atomic add | `_Atomic long`, `_Atomic float` |
| Subgroups (size 32 on the RTX 2080, 8 on lavapipe) | The same built-ins as [R22](r22-webgpu-native-features.md#subgroups) |
| Cooperative matrix | Backend-specific built-ins, shapes from a query |
| Mesh and task shaders | New shader kinds (`__mesh__`, `__task__`) |
| Geometry and tessellation shaders | New shader kinds; Metal has neither ([R24](r24-metal.md#device-features)) |
| Ray query | Device built-ins over acceleration structures; needs host API for building them |
| Descriptor indexing (bindless) | Arrays of textures indexed at run time |
| Push constants (256 bytes) | The argument block |
| Specialization constants | Compile-time constants set at pipeline creation |

Host-side features: several queues (compute running beside graphics, a dedicated transfer queue), timeline semaphores, dynamic rendering, and sharing memory and semaphores with other APIs.

Exposing all of this is a lot of language and API surface. The milestone should probably pick a first set (R23-Q3).

## Host API

The user wants backend-specific APIs first, as Koi exposes WebGPU today, and a unified API later as its own milestone (User; [R26](r26-unified-api.md)). For Vulkan that means native handles in the API:

| Today (WebGPU; becoming `koiw_*`) | Vulkan equivalent (sketch) |
|---|---|
| `koi_context_create(WGPUDevice)` | `koiv_context_create(VkInstance, VkPhysicalDevice, VkDevice, queue family, queue)` |
| `koi_context_get_device` | `koiv_context_get(...)` returning those handles |
| `koi_get_buffer(ptr, &buffer, &offset)` | `koiv_get_buffer(ptr, &VkBuffer, &offset)` |
| `koi_set_command_encoder(WGPUCommandEncoder)` | `koiv_set_command_buffer(VkCommandBuffer)` |
| `WGPUTextureView`, `WGPUSampler` kernel parameters | `VkImageView`, `VkSampler` parameters |
| `koi_draw_config` with WebGPU state structs | A Vulkan draw config with Vulkan state |

`koi_launch`, `koi_malloc`, `koi_memcpy` and events are already backend-neutral and would work unchanged.

## Graphics

`__vertex__` and `__fragment__` map directly to GLSL vertex and fragment shaders. Varyings, interpolation attributes, vertex attribute records, render targets and blending all have Vulkan equivalents. Render passes would use dynamic rendering (`vkCmdBeginRendering`), which matches Koi's implicit passes better than Vulkan's older render-pass objects. Presenting to a window stays the program's job, as on WebGPU.

## Kernels that only some backends can run

Lifting restrictions on Vulkan creates kernels that can't be translated to WGSL: a kernel that stores pointers in a struct, for example. Today the device pass rejects such code. With several backends it needs a rule. Options:

| Option | Behavior |
|---|---|
| (a) Per-backend availability | The device pass emits each backend's code where it can. Where it can't, it records the reason. Launching on that backend returns `KOI_ERROR_UNSUPPORTED` with the reason. Consistent with the user's choice for subgroups (User). |
| (b) Target list at build time | `koicc --koi-backends=vulkan,metal` lists the backends the program needs; code that one of them can't run is a compile error, as today |
| (c) Both | (b) chooses which backends are compile errors; the rest follow (a) |

Suggestion: (c), with the default being every backend Koi supports on that platform, and (a) for anything outside the list. This needs deciding before the first new backend, because it shapes the device pass (R23-Q1).

Code also needs a way to use backend-only features and provide a fallback elsewhere. That question is shared by every backend and is in [R26](r26-unified-api.md#specializing-device-code).

## Platforms and testing

- **Linux:** NVIDIA, Mesa drivers and lavapipe. lavapipe supports every feature in the table above, so CI can test the whole backend in software.
- **macOS:** only through MoltenVK, which translates Vulkan to Metal. Not tested. Metal itself is [R24](r24-metal.md).
- **Browser:** no Vulkan.
- **Dependencies:** Vulkan headers and glslang would be added to `fetch-deps.sh`. Programs link the system's `libvulkan.so.1` (the loader), or load it at run time so a program without Vulkan still starts (I23.6).

## Work this needs

- **Splitting the emitter.** `device/emitter.cpp` (5,300 lines) writes WGSL strings directly as it walks the AST. A second language means separating the analysis (checks, layouts, pointer tracking) from the output. The first new backend pays for this. Since lavapipe gives CI coverage, Vulkan is a good candidate to go first.
- A second pointer model in the emitter (addresses) beside the WGSL one (bindings).
- The runtime's backend layer: today `koi_context` is either Dawn or the CPU runtime. A third kind needs the backend calls separated cleanly.

## Risks

- **Size of the language surface.** Each lifted restriction is a feature that WebGPU users can't use, so docs and diagnostics must make the per-backend story clear.
- **glslang** is a large C++ library (I23.2).
- **Vulkan's verbosity.** Memory types, barriers and queue ownership are hand-managed. Koi's single-queue, in-order model keeps this bounded, but it is still the largest runtime piece of the four milestones.

## Investigations

| ID | Investigation |
|---|---|
| I23.1 | Launch overhead and small-kernel throughput on Vulkan against Dawn on the same GPU |
| I23.2 | Size added to a program by linking glslang, and its compile time per kernel |
| I23.3 | Vulkan pipeline cache saved to disk: effect on startup |
| I23.4 | Reserving GPU address ranges in the host address space: does it ever collide on NVIDIA, Mesa and lavapipe? |
| I23.5 | Memory orders other than relaxed under the Vulkan memory model, for C11 atomics |
| I23.6 | Linking `libvulkan` against loading it at run time |

## Decisions

Answered by the user on 2026-12-10.

| ID | Question | Decision |
|---|---|---|
| R23-Q1 | Kernels that only some backends can run | The device pass is told which backends to compile for, and code is compiled for each of them. Code that a selected backend can't run is a compile error, and the program uses `#ifdef` with per-backend macros to write it differently for each backend (User). This is option (b) of [Kernels that only some backends can run](#kernels-that-only-some-backends-can-run), plus the per-backend preprocessor from [R26](r26-unified-api.md#specializing-device-code). Launching on a backend the program wasn't compiled for returns `KOI_ERROR_UNSUPPORTED`, with a message naming the kernel and the backend (Claude → User). |
| R23-Q6 | Backends compiled for when the build names none | Every backend the platform supports: WebGPU, Vulkan, GLES 2.0 and CPU on Linux; WebGPU, Metal, GLES 2.0 and CPU on macOS; WebGPU, GLES 2.0 and CPU on the web (Claude → User) |
| R23-Q7 | Checking support before launching | Koi adds helpers that tell whether a kernel (or a shader pair) will run on a backend or on the current context: compiled for that backend, and every feature it uses available on the device (User). Names and signatures are for the plan; a sketch: `koi_kernel_supported(kernel, ctx)` returning `KOI_SUCCESS` or the error and reason a launch would give. |
| R23-Q2 | When GLSL is compiled | At run time, with glslang in the program (User) |
| R23-Q3 | Feature order | First pointers, 64-bit types, byte stores, atomics and subgroups; then mesh and geometry shaders and cooperative matrices; ray queries later (Claude → User) |
| R23-Q4 | Vulkan before Metal? | Yes (Claude → User) |
| R23-Q5 | MoltenVK on macOS? | No (User) |
