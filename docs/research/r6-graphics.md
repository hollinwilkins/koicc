# R6: Graphics integration

> **Renamed:** CWUA was renamed to Koi in M19 (`cw_` → `koi_`, `cwua.h` → `koi.h`, `cwuacc` → `koicc`, `CWUA_*` → `KOI_*`). This document is history and keeps the old names; see the [plan](../planning/plan.md#m19-rename-to-koi).

**Status:** options surveyed. The decisions are deferred to the graphics milestone (user, 2026-12-09).
**Question:** How should `__vertex__` and `__fragment__` functions connect to WebGPU render pipelines, vertex data, render targets and textures, in the same single-source style as compute?
**Answer:** This is mostly a design question, not a feasibility question. Everything below uses WebGPU features that work in Dawn. One thing was verified here: storage buffers are readable from vertex shaders, which "vertex pulling" relies on. This document lays out a proposed model and the decisions it needs.

## Contents

- [What WebGPU needs for a draw](#what-webgpu-needs-for-a-draw)
- [Proposed model](#proposed-model)
  - [Shader signatures](#shader-signatures)
  - [Vertex input: pulling vs attributes](#vertex-input-pulling-vs-attributes)
  - [Varyings and outputs](#varyings-and-outputs)
  - [Resources: textures and samplers](#resources-textures-and-samplers)
  - [Drawing](#drawing)
  - [Pipeline state and caching](#pipeline-state-and-caching)
  - [Interop with the user's WebGPU objects](#interop-with-the-users-webgpu-objects)
- [Constraints from other research](#constraints-from-other-research)
- [Open questions](#open-questions)

## What WebGPU needs for a draw

A render pipeline fixes:
- vertex and fragment entry points;
- vertex buffer layouts (stride, attribute formats and offsets);
- primitive topology and culling;
- color target formats and blend state;
- the depth/stencil format and tests;
- multisampling;
- the bind group layout.

A draw then needs:
- a render pass (attachments with load and store operations);
- the pipeline;
- bind groups;
- vertex and index buffers;
- vertex and instance counts.

Compute needs only an entry point, bindings and a dispatch size, so graphics has far more state to place somewhere.

## Proposed model

The aim is that the C code says what it means, and CWUA derives the WebGPU state from types and call sites, the same way compute derives bindings from kernel parameters.

### Shader signatures

```c
typedef struct { cwua_float3 pos; cwua_float2 uv; } Vertex;
typedef struct { cwua_float4x4 mvp; } Globals;
typedef struct {
  cwua_float4 position __position__;   /* clip-space position builtin */
  cwua_float2 uv;                      /* interpolated, location assigned automatically */
} Varyings;

__vertex__ Varyings vs(const Vertex *verts, const Globals *g) {
  Vertex v = verts[cwua_vertex_index];
  Varyings o = { cwua_mul(g->mvp, cwua_float4_make(v.pos, 1.0f)), v.uv };
  return o;
}

__fragment__ cwua_float4 fs(Varyings in, cwua_texture2d tex, cwua_sampler smp) {
  return cwua_texture_sample(tex, smp, in.uv);
}
```

- Pointer parameters are storage buffers, as in compute.
- The argument-block rules from [R3](r3-kernel-abi.md#scalar-arguments) apply to scalars.
- Built-ins follow the compute style: `cwua_vertex_index`, `cwua_instance_index`, `cwua_frag_coord`, `cwua_front_facing`.

### Vertex input: pulling vs attributes

| | (a) Vertex pulling | (b) Attributes derived from a struct |
|---|---|---|
| Source code | Vertex data is a pointer parameter, indexed with `cwua_vertex_index` | A by-value `Vertex` parameter to `__vertex__` |
| WebGPU | A storage buffer read in the vertex stage (verified in Tint) | A vertex buffer layout generated from the C struct's offsets and types |
| Consistency with compute | Identical: pointers are buffers everywhere | A second way to pass data |
| Index buffers | Work: `drawIndexed` sets `vertex_index` to the index value | Work |
| Formats | Only 32-bit types unless unpacked by hand (R3-Q1) | Packed formats like `unorm8x4` decoded in hardware |
| Performance | Equal on modern desktop GPUs. Some mobile GPUs prefer real attributes. | The conventional fast path |
| Limits | Counts against `maxStorageBuffersPerShaderStage`. Not available in WebGPU compatibility mode. | `maxVertexBuffers`, `maxVertexAttributes` |

Recommendation: (a) first, since it needs no new concepts, and (b) as a later addition.

### Varyings and outputs

- The struct returned by the vertex shader is the fragment shader's input. The device pass assigns `@location(n)` automatically. One field carries `__position__`.
- Optional attributes on fields control interpolation: `__flat__`, `__linear__`, `__perspective__`.
- A fragment shader returns `cwua_float4` for one color target, or a struct for several targets (`@location(i)` per field, plus an optional depth output).
- When a pair is used together, CWUA checks that the vertex shader's output type is the fragment shader's input type. That check happens at compile time if both are in the same file, and at device link otherwise.

### Resources: textures and samplers

- Opaque handle types: `cwua_texture2d`, `cwua_texture2d_array`, `cwua_texture3d`, `cwua_texture_cube`, `cwua_sampler`, plus storage textures for compute.
- These are parameter types only; they can't be stored or have their address taken. This matches WGSL's handle types.
- Functions: `cwua_texture_sample`, `cwua_texture_load`, `cwua_texture_store`, `cwua_texture_dimensions`.
- Host side:
  - `cwua_texture_create(width, height, format, usage)`
  - `cwua_memcpy_to_texture` / `cwua_memcpy_from_texture` (blocking, like buffer copies)
  - wrapping a `WGPUTexture` the user already has
- `cwua_texture_sample` needs uniform control flow (the derivative rule, [R2](r2-ast-to-wgsl.md#uniformity)). It can be relaxed per call with `@diagnostic(off, derivative_uniformity)`, or the user calls `cwua_texture_sample_level`, which has no derivatives.

### Drawing

Following the launch-macro decision (one macro, configuration first):

```c
cwua_render_pass *rp = cwua_begin_render_pass(&(cwua_render_pass_desc){
    .color = { { .view = swapchain_view, .clear = {0, 0, 0, 1} } },
    .depth = depth_view });
cwua_draw(rp, vs, fs, cwua_draw_config(.vertices = n, .topology = CWUA_TRIANGLES,
                                       .blend = CWUA_BLEND_ALPHA),
          CWUA_ARGS(d_verts, d_globals),        /* vs arguments */
          CWUA_ARGS(tex, smp));                 /* fs arguments */
cwua_end_render_pass(rp);
```

- The two shader argument lists stay separate. `CWUA_ARGS(...)` groups each list so the macro can split them, and each list is type-checked against its shader's prototype through a stub declared with `__typeof__`, like `cwua_launch` ([R1](r1-toolchain.md#launch-macro)).
- The stub for each (vertex, fragment) pair is generated by the device pass, which sees `cwua_draw` call sites in host code. Pairs used in a different file from the shaders work from the prototypes alone.
- A pair could share one argument list instead: the union of both shaders' parameters, with matching names merged. That reads as simpler but is more magical.

### Pipeline state and caching

- The user never creates a pipeline. The runtime caches pipelines by (vertex shader, fragment shader, attachment formats, topology, blend, depth and stencil state, cull mode, sample count, alias pattern).
- Attachment formats come from the render pass's texture views. Other state comes from `cwua_draw_config` fields, all with defaults.
- **First use of a new state combination compiles a pipeline**, which can take milliseconds. Pipelines can be warmed up ahead of time with `cwua_draw_prepare(...)`, which takes the same arguments without drawing. On wasm under JSPI, pipeline creation can use `createRenderPipelineAsync` and the CWUA call blocks on it.

### Interop with the user's WebGPU objects

The abstract says the user sets up WebGPU and hands CWUA a device. For graphics, that extends to:

- render pass attachments that accept any `WGPUTextureView`, including the user's surface or swap-chain texture;
- `cwua_render_pass_from_encoder(WGPURenderPassEncoder)`, so CWUA draws can mix with the user's own WebGPU draws;
- surface creation and presentation staying with the user, or with `cwua_init_default` helpers in an optional windowing add-on.

## Constraints from other research

- **JSPI frame loops** ([R4](r4-sync-wasm.md#main-loops-and-callbacks)): on the web, a render loop must be written as a loop in `main` with `cwua_wait_frame()`, or built with Asyncify. Blocking inside `emscripten_set_main_loop` callbacks traps under JSPI.
- **Atomics** aren't allowed in vertex shaders ([R2](r2-ast-to-wgsl.md#atomics)).
- **Byte-sized vertex data** (colors as `unorm8x4`) runs into R3-Q1 if vertex pulling is used. This is a reason to add attribute-based input (option b) eventually.
- **Vector and matrix types** depend on R2-Q1. Graphics code can't be written without them.

## Open questions

| ID | Question | Options |
|---|---|---|
| R6-Q1 | Vertex input | (a) pulling first, attributes later (recommended); (b) attributes only; (c) both from the start |
| R6-Q2 | Draw argument lists | Separate `CWUA_ARGS(...)` groups per shader (recommended), or one merged list |
| R6-Q3 | Pipeline creation | Implicit, cached, with optional `cwua_draw_prepare` (recommended), or explicit pipeline objects |
| R6-Q4 | Render passes | CWUA-managed passes from texture views, plus wrapping a user's encoder (recommended); or wrapping only |
| R6-Q5 | Windowing and presentation | User-owned (recommended for the core), with an optional helper add-on later |
| R6-Q6 | Spelling of position and interpolation attributes | `__position__`, `__flat__` etc. as field attributes, or built-in field types such as `cwua_position` |
