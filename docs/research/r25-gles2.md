# R25: OpenGL ES 2.0 backend

**Status:** surveyed; contexts and limits measured on Linux and macOS. Nothing here is decided except where marked (User).
**Question:** How would Koi's graphics API run on OpenGL ES 2.0, with compute kernels on the CPU, and what can shaders do there?
**Answer:**
- **The motivation** is that Koi's graphics API is much easier to use than OpenGL ES 2.0 (User). The scope is graphics on the GPU, with compute on the CPU (User).
- **It's feasible everywhere Koi runs:**
  - Linux through EGL (verified on the NVIDIA driver and Mesa's llvmpipe);
  - macOS through ANGLE, Google's GLES implementation on top of Metal (verified with the copy inside Chrome);
  - browsers through WebGL 1, which Emscripten maps GLES 2.0 onto.
- **Shaders are the hard part.** GLSL ES 1.00 has no storage buffers, no unsigned integers, no bitwise operators, and only loops with constant bounds. Many of Koi's shader features can't be translated, so most of this milestone is deciding what a GLES 2.0 shader may contain.
- **The compute half already exists:** it's the M11 CPU runtime.

## Contents

- [Evidence](#evidence)
- [What GLES 2.0 has](#what-gles-20-has)
  - [Extensions](#extensions)
  - [GLSL ES 1.00](#glsl-es-100)
- [Context model](#context-model)
- [Memory](#memory)
- [Shader parameters](#shader-parameters)
- [What a GLES 2.0 shader can contain](#what-a-gles-20-shader-can-contain)
- [Draws, targets and textures](#draws-targets-and-textures)
- [Windows and presentation](#windows-and-presentation)
- [Platforms and testing](#platforms-and-testing)
- [Risks](#risks)
- [Investigations](#investigations)
- [Decisions](#decisions)
- [Open questions](#open-questions)

## Evidence

Prototypes are in `~/.cache/koi-research/m22/gles/`:
- `probe.c` (Linux) opens a headless EGL display on each GPU, creates a GLES 2.0 context with a 4×4 offscreen surface, prints extensions and limits, draws a triangle, reads a pixel back, and compiles a shader that uses a bitwise operator.
- `angle-mac.c` does the same on the Mac through ANGLE's `libEGL.dylib` and `libGLESv2.dylib`, copied from Chrome 151.

| Platform | Renderer | Version returned | Draw |
|---|---|---|---|
| Linux, NVIDIA 620.73 | RTX 2080 Super | OpenGL ES 3.2 | correct |
| Linux, Mesa 26.2 | llvmpipe | OpenGL ES 3.2 | correct |
| macOS 26.7 | ANGLE 2.1 on "OpenGL 4.1 Metal" | OpenGL ES 3.0 | correct (clear) |

**Every implementation returned a newer version than asked for.** A context requested as 2.0 accepts 3.x calls, so these drivers don't enforce GLES 2.0's API limits. They do enforce the GLSL ES 1.00 *language*: both Linux drivers rejected `^` in a `#version 100` shader. Strict GLES 2.0 behavior comes from WebGL 1 in browsers, and from ANGLE with backward-compatible contexts turned off (`EGL_ANGLE_create_context_backwards_compatible`, I25.1).

## What GLES 2.0 has

Core GLES 2.0 is small:
- vertex and fragment shaders only, no compute;
- vertex attributes, uniforms and 2D and cube textures as shader inputs; no storage buffers;
- one color target, 16-bit indices, no instancing, no 3D or array textures, no multisampled textures;
- textures whose sides aren't powers of two can't repeat or have mipmaps;
- guaranteed minimums: 8 vertex attributes, 128 vertex and 16 fragment uniform vectors, 8 varyings, and **0** vertex texture units.

### Extensions

Measured (both Linux drivers):

| Extension | NVIDIA | llvmpipe | What it adds |
|---|---|---|---|
| `OES_element_index_uint` | yes | yes | 32-bit indices |
| `OES_texture_float` | yes | yes | Float textures |
| `EXT_color_buffer_float` | yes | yes | Rendering to float targets |
| `EXT_draw_buffers` | yes | yes | Several color targets |
| `OES_depth_texture` | yes | yes | Sampling depth |
| `OES_standard_derivatives` | yes | yes | `dFdx`, `dFdy`, `fwidth` |
| `OES_vertex_array_object` | yes | yes | Vertex array objects |
| `OES_texture_npot` | yes | yes | Full non-power-of-two textures |
| `EXT_instanced_arrays` | no | yes | Instancing (`ANGLE_instanced_arrays` in WebGL) |
| `EXT_frag_depth` | yes | yes | Writing depth from fragment shaders |
| `EXT_shader_texture_lod` | yes | no | Explicit mip level |

Vertex texture units: 32 on both. Desktop drivers report far more than GLES 2.0 requires. Phones and WebGL 1 don't.

### GLSL ES 1.00

GLES 2.0's shading language lacks a lot that Koi shaders use:
- **No unsigned integers, bitwise operators, `%` or shifts.** Integers may be implemented as floats; the guaranteed range is only ±2¹⁶.
- **Loops:** the spec's Appendix A only guarantees `for` loops with a constant bound and a loop index that isn't changed in the body. `while` and `do` are optional.
- **Array indexing:** only constant indices or loop indices, except uniform arrays in vertex shaders.
- **Precision:** fragment shaders aren't required to support `highp` (32-bit) floats.
- No `switch`, no integer textures, no structs as shader inputs or outputs, no `flat` interpolation.

Desktop drivers relax several of these (they ran `while` loops in testing), but WebGL 1 enforces Appendix A.

## Context model

The user's model is graphics on the GPU with compute on the CPU (User). Two ways to present that:

| Option | How | Trade-off |
|---|---|---|
| (a) One combined context | `koiges20_init` creates one context: `koi_launch` runs kernels on the CPU runtime, `koi_draw` uses GLES. Device memory is host memory. | One context to manage; a kernel's output can be drawn directly |
| (b) Two contexts | A CPU context (M11) for compute plus a GLES 2.0 context for graphics, with copies between them, as M11 already allows for a CPU context and a GPU context | No new kind of context; the program copies data between them by hand |

Suggestion: (a). The point of the backend is convenience, and (a) lets a CPU kernel write vertex data that the next draw uses without the program thinking about which context owns it.

## Memory

With option (a), device memory is host memory (`koi_malloc` as on the CPU runtime), and the GPU sees it through GL buffer objects:
- each allocation gets a GL buffer the first time a draw uses it;
- a kernel launch, `koi_memcpy` or `koi_memset` that writes an allocation marks it dirty;
- a draw uploads dirty allocations it uses (`glBufferSubData`) first.

Koi already knows which arguments a kernel can write (non-`const` pointers), so marking is exact enough. GLES 2.0 also allows vertex data straight from host memory (client-side arrays), but WebGL doesn't, so uploads are the portable path.

## Shader parameters

Koi shaders take pointers to device memory, values, textures and samplers ([plan: graphics](../planning/plan.md#graphics)). GLES 2.0 has no storage buffers, so pointer parameters need another home:

| Koi parameter | GLES 2.0 mapping |
|---|---|
| `__vertex__` / `__instance__` attribute records | Vertex attributes. A direct fit (instancing needs the extension). |
| By-value scalars, vectors, structs | Uniforms |
| `const T *` read as one element (`g->field`) | Uniforms, read from the CPU-side memory at each draw. The memory is host memory, so this is cheap. |
| `const T *` indexed (`lights[i]`) | (a) a uniform array, which fails above the uniform limit and only indexes in loops; or (b) a float data texture (`OES_texture_float`), read with `texture2D`; or (c) an error |
| Writable pointers (fragment shaders writing memory) | Error: GLES 2.0 shaders can't write memory |
| Textures, samplers | `sampler2D` and `samplerCube`, with the sampler state set on the texture (GLES 2.0 has no separate samplers) |
| `koi_vertex_index`, `koi_instance_index` | No such inputs in GLSL ES 1.00; error unless Koi supplies them as attributes |

## What a GLES 2.0 shader can contain

This is the main design question (R25-Q2). GLSL ES 1.00 can't express much of what Koi accepts today. Options:

| Option | Behavior |
|---|---|
| (a) Strict | The device pass translates what GLSL ES 1.00 can do. Anything else (bitwise operators, unsigned integers, `while` loops, dynamic indexing, writable pointers) makes the shader unavailable on GLES 2.0, with the reason given at the draw ([R23-Q1](r23-vulkan.md#decisions)). |
| (b) Emulate | Translate more: unsigned integers and bitwise operators as float arithmetic, `while` loops as `for` loops with a large constant bound and a `break`, dynamic indexing as data textures. Slower and with sharper edge cases. |
| (c) Strict, desktop-relaxed | Strict where the device enforces it (WebGL 1), and use the relaxations desktop drivers allow |

Suggestion: (a). It keeps the backend small, keeps "no surprises", and covers the typical GLES 2.0 shader: transform vertices, sample textures, light. Emulation can come later where a real program needs it.

## Draws, targets and textures

- **Draws** map to `glDrawArrays` and `glDrawElements`, with pipeline state (blend, depth, cull) set as GL state before each draw. Koi can skip state that hasn't changed.
- **Targets:** textures through framebuffer objects, one color target (several with `EXT_draw_buffers`), and depth through renderbuffers or depth textures.
- **Textures:** a backend-specific texture type holding the GL texture name (`GLuint`), with format support checked against the extensions above.
- **Not available:** multisampled render-to-texture (core GLES 2.0 has only multisampled default framebuffers), 3D and array textures, storage textures, indirect draws, timestamp queries.

## Windows and presentation

On WebGPU, Koi draws into textures, and the program presents its own surface. GLES 2.0 programs usually draw into the window's default framebuffer, which isn't a texture. So the GLES 2.0 draw config needs "the current EGL surface" as a target. The program still creates the window and the EGL context (or the canvas on the web), and makes it current (R25-Q4).

## Platforms and testing

| Platform | Implementation | Testing |
|---|---|---|
| Linux | System EGL and GLES (Mesa, NVIDIA) | llvmpipe in CI (headless EGL, verified) |
| macOS | ANGLE on Metal | Manual; ANGLE has no official prebuilt binaries, so Koi would build it or take it from a Chromium build (I25.2) |
| Browser | WebGL 1 through Emscripten | Headless Chrome and Firefox, already in CI. This is the only strict GLES 2.0 test. |

Headers come from Khronos's registries, as for Vulkan.

## Risks

- **ANGLE on macOS** is the largest packaging question: building it needs Chromium's toolchain, and shipping it adds two dynamic libraries.
- **Enforcing GLES 2.0 limits:** desktop drivers don't, so CI on Linux won't catch shaders or API use that only work there. Browser tests and Koi's own checks have to.
- **Shader scope** could grow without end if emulation is chosen.

## Investigations

| ID | Investigation |
|---|---|
| I25.1 | Strict GLES 2.0 contexts: ANGLE with backward-compatible contexts off, and whether Linux CI can use ANGLE too |
| I25.2 | Building ANGLE for macOS (and Linux) in `fetch-deps.sh`, or taking it from a pinned Chromium build |
| I25.3 | Cost of re-uploading dirty allocations per draw for typical sizes |
| I25.4 | Which Koi graphics tests could pass under the strict shader option |

## Decisions

Answered by the user on 2026-12-10.

| ID | Question | Decision |
|---|---|---|
| R25-Q1 | Context model | One combined context: the "OpenGL ES 2.0" context is the CPU runtime for compute plus OpenGL ES 2.0 for graphics (User) |
| R25-Q2 | Shader scope | Strict GLSL ES 1.00 translation. When compiling for GLES 2.0, a shader that needs more is a compile error, and `#ifdef` gives it a GLES 2.0 version ([R23-Q1](r23-vulkan.md#decisions)) (Claude → User) |
| R25-Q4 | Drawing into the window's framebuffer | In scope (Claude → User) |
| R25-Q5 | Platforms | All of them: Linux (system EGL), the web (WebGL 1), and macOS with ANGLE shipped by Koi (User) |

## Open questions

| ID | Question | Suggested answer |
|---|---|---|
| R25-Q3 | A shader pointer parameter that is indexed, such as `const Light *lights` read as `lights[i]`, has nowhere to live in GLES 2.0, which has no storage buffers. Should it become a uniform array (limited to about 16 to 128 four-float rows, and indexable only by loop counters in fragment shaders), a float texture that the shader reads with `texture2D`, or a compile error? | Uniform arrays when they fit, otherwise a compile error; float textures later |
