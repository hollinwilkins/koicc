<p align="center">
    <img src="assets/icon.png" width="128px" style="margin: auto" alt="">
    <h1 align="center">koicc</h1>
</p>

**Write your host and device code in C11! Works on WebGPU, Metal, Vulkan, and WebGL.**

Koi lets you write kernels and shaders in C11 in the same source files as your host code. The Koi runtime gets rid of *thousands* of lines of boilerplate and resource management so you can focus on writing your library or application. Compile your device kernels using `koicc`, a drop-in replacement for `cc`. After you compile your shader bundle, vanilla `clang` or `gcc` compiles your project the rest of the way.

| Backend | Platform | Target |
|---|---|---|
| Vulkan | Linux, MoltenVK | SPIR-V |
| Metal | macOS | Metal Shading Language |
| WebGPU | Dawn, wgpu-native, or emdawnwebgpu | WGSL |
| OpenGL ES 3.0 / WebGL 2 | Linux, macOS, browser | GLSL ES 3.00 (CPU for compute) |
| OpenGL ES 2.0 / WebGL 1 | Linux, macOS, browser, SOCs | GLSL ES 1.00 (CPU for compute) |
| Direct3D 12 | vkd3d-proton, windows needs testing | DXIL |
| Direct3D 11 | DXVK, windows needs testing | DXBC |
| CPU | everywhere | simulated on fibers |

Koi is in early development. The API still changes, and there is no release
yet.

## AI disclosure

Koi is written with AI. Most of its code, tests and documentation were written by Claude, directed by the project's author, who decides what gets built and merged.

## Getting started

You need CMake 3.20+, Python 3, `curl`, `git` and 10 to 15 GB of disk for
the pinned dependencies (most of it LLVM). On Linux (x86_64) you also need a
Vulkan driver: a GPU's, or Mesa's lavapipe. On macOS (Apple Silicon) you need
Xcode or its Command Line Tools.

```sh
git clone https://github.com/hollinwilkins/koicc && cd koicc
cmake -S . -B build             # fetches the dependencies (about 3 GB), then configures
cmake --build build -j
cmake --install build --prefix ~/.local/koi
export PATH="$HOME/.local/koi/bin:$PATH"
```

A first program:

```c
#include <koi.h>
#include <stdio.h>

__compute__ koi_workgroup_size(64, 1, 1)
void saxpy(float *y, const float *x, float a, int n) {
  int i = koi_global_id.x;
  if (i < n) y[i] = a * x[i] + y[i];
}

int main(void) {
  float hx[1024], hy[1024];
  for (int i = 0; i < 1024; ++i) { hx[i] = i; hy[i] = 1; }

  koi_init(NULL, NULL);                       /* the first backend that starts */
  koi_dptr(float) x, y;                       /* device pointers */
  koi_malloc(&x, sizeof hx);
  koi_malloc(&y, sizeof hy);
  koi_memcpy(x, hx, sizeof hx);
  koi_memcpy(y, hy, sizeof hy);
  koi_launch(saxpy, koi_dim3_make(1024 / 64, 1, 1), y, x, 2.0f, 1024);
  koi_memcpy(hy, y, sizeof hy);               /* waits for the kernel */
  printf("%g\n", hy[10]);                     /* 21 */
  return 0;
}
```

```sh
koicc -O2 saxpy.c -o saxpy                    # or: make CC=koicc
./saxpy
KOI_BACKEND=webgpu ./saxpy                    # or vulkan, metal, gles30, gles20, cpu
KOI_HOSTCC=emcc koicc -O2 saxpy.c -o saxpy.js # WebAssembly, for node or the browser
```

The test suite runs with `cd build && ctest -j$(nproc)`.
[`docs/reference.md`](docs/reference.md#building-koi) has the build options,
such as leaving out WebGPU, and the browser tests.

## Compute: a prefix sum

An exclusive prefix sum of unsigned ints, `out[i] = in[0] + ... + in[i-1]`,
over a million elements. It is the `u32` case of the scan in `koi_algo.h`
(in [`dependencies/hw`](https://github.com/hollinwilkins/hw)), which is
generic over the element and monoid types. Device code uses workgroup memory
and barriers, and the host launches three kernels through the generic API:

```c
#define WG 256

/* Inclusive scan of one value per invocation; sh[WG - 1] ends up as the total. */
__device__ static unsigned workgroup_scan(unsigned *sh, unsigned v) {
  unsigned l = koi_local_index;
  sh[l] = v;
  for (unsigned off = 1; off < WG; off <<= 1) {
    koi_workgroup_barrier();
    if (l >= off) v += sh[l - off];
    koi_workgroup_barrier();
    sh[l] = v;
  }
  koi_workgroup_barrier();
  return v;
}

/* sums[g] = the total of workgroup g's inputs */
__compute__ koi_workgroup_size(WG, 1, 1)
void scan_reduce(const unsigned *in, unsigned *sums, unsigned n) {
  __workgroup__ unsigned sh[WG];
  unsigned i = koi_global_id.x;
  unsigned total = workgroup_scan(sh, i < n ? in[i] : 0);
  if (koi_local_index == WG - 1) sums[koi_workgroup_id.x] = total;
}

/* sums[g] = the total of workgroups [0, g), by one workgroup in chunks */
__compute__ koi_workgroup_size(WG, 1, 1)
void scan_sums(unsigned *sums, unsigned groups) {
  __workgroup__ unsigned sh[WG];
  unsigned carry = 0;
  for (unsigned base = 0; base < groups; base += WG) {
    unsigned i = base + koi_local_index, v = i < groups ? sums[i] : 0;
    unsigned incl = workgroup_scan(sh, v);
    if (i < groups) sums[i] = carry + incl - v;
    carry += sh[WG - 1];
    koi_workgroup_barrier();
  }
}

/* out[i] = the workgroup's prefix plus the inputs before i in the workgroup */
__compute__ koi_workgroup_size(WG, 1, 1)
void scan_apply(const unsigned *in, const unsigned *sums, unsigned *out, unsigned n) {
  __workgroup__ unsigned sh[WG];
  unsigned i = koi_global_id.x, v = i < n ? in[i] : 0;
  unsigned incl = workgroup_scan(sh, v);
  if (i < n) out[i] = sums[koi_workgroup_id.x] + incl - v;
}
```

```c
const unsigned n = 1000003, groups = (n + WG - 1) / WG;
koi_init(NULL, NULL);
koi_dptr(unsigned) in, sums, out;
koi_malloc(&in, n * sizeof(unsigned));
koi_malloc(&sums, groups * sizeof(unsigned));
koi_malloc(&out, n * sizeof(unsigned));
koi_memcpy(in, host_in, n * sizeof(unsigned));

koi_launch(scan_reduce, koi_dim3_make(groups, 1, 1), in, sums, n);
koi_launch(scan_sums, koi_dim3_make(1, 1, 1), sums, groups);
koi_launch(scan_apply, koi_dim3_make(groups, 1, 1), in, sums, out, n);
koi_memcpy(host_out, out, n * sizeof(unsigned));   /* waits for the kernels */
```

The same program runs on Vulkan, Metal, WebGPU, Direct3D 12 and 11, and the CPU.
OpenGL ES 2.0 (and 3.0) have no compute shaders, so there Koi falls back to
its CPU runtime: the kernels run on the host as their compiled C, with the
same results. The full program, with error checks, is
[`examples/basics/scan.c`](examples/basics/scan.c).

## Graphics: a triangle

Vertex and fragment shaders are C functions too. A kernel fills a
checkerboard texture, and a draw samples it on a triangle:

<img src="assets/triangle.png" width="256" height="256" alt="A triangle with a red, green and blue gradient over a checkerboard texture, on a dark background">

```c
typedef struct {
  koi_f32_2 pos, uv;
  koi_vertex_field(unorm8x4) color;   /* 4 bytes, converted by the GPU */
} Vertex;

typedef struct {
  koi_f32_4 pos __position__;         /* clip-space position */
  koi_f32_2 uv;
  koi_f32_4 color;
} Varyings;

__vertex__ Varyings vs(__vertex__ const Vertex *v, float scale) {
  Varyings o;
  o.pos = koi_f32_4_make(v->pos.x * scale, v->pos.y * scale, 0.0f, 1.0f);
  o.uv = v->uv;
  o.color = koi_vertex_unpack(v->color);
  return o;
}

__fragment__ koi_f32_4 fs(Varyings in, koi_texture2d tex, koi_sampler s) {
  koi_f32_4 t = koi_texture2d_sample(tex, s, in.uv);
  return koi_f32_4_make(t.x * in.color.x, t.y * in.color.y, t.z * in.color.z, 1.0f);
}
```

```c
koi_texture *target;
koi_texture_create(koi_texture_desc(.width = 256, .height = 256), &target);
koi_draw(vs, fs,
         koi_draw_config(.color = {{target, .clear = 1, .clear_color = {0.1, 0.1, 0.15, 1}}},
                         .vertex_count = 3),
         (verts, 0.9f),       /* the vertex shader's arguments */
         (tex, sampler));     /* the fragment shader's */
koi_texture_read(target, 0, 0, pixels, 0);
```

Each argument group is type-checked against its shader, and so is the
fragment shader's input against the vertex shader's output. The full program
is [`examples/basics/triangle.c`](examples/basics/triangle.c), and it draws
this image on every backend with graphics.

## Graphics: a rotating cube

The classic: indexed vertices, a depth buffer, back faces culled, a light,
and the matrices computed on the host with Koi's vector types.

<img src="assets/cube.gif" width="256" height="256" alt="A cube with differently colored faces, lit from above, turning about its vertical axis">

```c
typedef struct {
  koi_f32_4 pos, normal;
  koi_vertex_field(unorm8x4) color;
} Vertex;

typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 normal;
  koi_f32_4 color;
} Varyings;

__vertex__ Varyings cube_vs(__vertex__ const Vertex *v, koi_f32_4x4 mvp, koi_f32_4x4 model) {
  Varyings o;
  o.pos = koi_mul(mvp, v->pos);
  o.normal = koi_mul(model, v->normal);
  o.color = koi_vertex_unpack(v->color);
  return o;
}

__fragment__ koi_f32_4 cube_fs(Varyings in) {
  float d = in.normal.x * 0.196f + in.normal.y * 0.588f + in.normal.z * 0.784f;
  float k = 0.5f + 0.5f * d;          /* a light from above, toward the viewer */
  return koi_f32_4_make(in.color.x * k, in.color.y * k, in.color.z * k, 1.0f);
}
```

```c
koi_texture *depth;
koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_DEPTH16_UNORM, .width = W, .height = H,
                                    .usage = KOI_TEXTURE_USAGE_RENDER_TARGET), &depth);
for (int frame = 0; frame < FRAMES; ++frame) {
  koi_f32_4x4 model = koi_mul(rotate_x(0.5f), rotate_y(6.2831853f * frame / FRAMES));
  koi_draw(cube_vs, cube_fs,
           koi_draw_config(.color = {{target, .clear = 1, .clear_color = {0.1, 0.1, 0.15, 1}}},
                           .depth = {depth, .clear = 1, .clear_depth = 1},
                           .indices = indices, .index_format = KOI_INDEX_UINT16, .index_count = 36,
                           .cull_mode = KOI_CULL_BACK),
           (vertices, koi_mul(view_proj, model), model), ());
}
```

The full program, with the vertices and the matrix helpers, is
[`examples/basics/cube.c`](examples/basics/cube.c).

### In a window

[`examples/example`](examples/example) shows these scenes in a GLFW window on
Metal, Vulkan, WebGPU or OpenGL, drawing straight into the window's images.
It also draws them headless into PNGs: the cube's animation above is 72 of
its frames.

```sh
cmake -S examples/example -B build-example -DCMAKE_C_COMPILER=koicc   # fetches GLFW if it isn't installed
cmake --build build-example
build-example/example cube                    # --backend metal|vulkan|webgpu|gl
build-example/example --headless all --out .  # triangle.png, cube.png
```

## Backend APIs

The generic API (`__compute__`, `koi_launch`, `koi_draw`) is a layer over one
API per backend: `koiw_` for WebGPU, `koiv_` for Vulkan, `koim_` for Metal,
`koid12_` and `koid11_` for Direct3D 12 and 11, and `koigles20_`/`koigles30_`
for OpenGL ES. Code
marked with a backend's keywords is compiled for that backend only, and can
use everything the backend has.

**WebGPU**: inline WGSL, and subgroups:

```c
__koiw_device__ static unsigned bits(unsigned x) {
  unsigned r = 0;
  koiw_wgsl("$r = countOneBits($x);");      /* $x is the C variable x */
  return r;
}

__koiw_compute__ koi_workgroup_size(64, 1, 1)
void sum_bits(const unsigned *in, _Atomic unsigned *total) {
  unsigned s = koi_subgroup_add(bits(in[koi_global_id.x]));
  if (koi_subgroup_invocation_id == 0) atomic_fetch_add_explicit(total, s, memory_order_relaxed);
}
```

**Vulkan**: device pointers are real addresses, so the host can link
structures in device memory and kernels can follow them, in `double`
precision:

```c
typedef struct Node { double value; struct Node *next; } Node;

__koiv_compute__ koi_workgroup_size(1, 1, 1)
void sum_list(const Node *head, double *sum) {
  double s = 0.0;
  for (const Node *p = head; p != NULL; p = p->next) s += p->value;
  *sum = s;
}
```

Vulkan also has geometry, tessellation and mesh shaders, and cooperative
matrices (`koiv_coopmat_*`) for the GPU's matrix units.

**Metal**: SIMD-group matrices, mesh shaders and Apple GPUs' tile memory. A
tile shader runs once per pixel inside a render pass, reading and writing the
targets while they are still in tile memory:

```c
__koim_compute__ koi_workgroup_size(32, 1, 1)
void tile(const koi_f16 *a, const koi_f16 *b, float *c) {   /* C = A * B, 8x8 */
  koim_simdgroup_matrix_f16_8x8 ma, mb;
  koim_simdgroup_matrix_f32_8x8 mc;
  koim_simdgroup_matrix_load(ma, a, 8u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
  koim_simdgroup_matrix_load(mb, b, 8u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
  koim_simdgroup_matrix_fill(mc, 0.0f);
  koim_simdgroup_matrix_mul_add(mc, ma, mb, mc);
  koim_simdgroup_matrix_store(mc, c, 8u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
}

__koim_tile__ koi_workgroup_size(16, 16, 1)
void darken(float k) {
  koi_f32_4 c = koim_color_attachment_read(0);
  koim_color_attachment_write(0, koi_f32_4_make(c.x * k, c.y * k, c.z * k, c.w));
}

koim_dispatch_tile(darken, koim_draw_config(.color = {{target.texture}}), (0.5f));
```

Each backend has a complete example, built with `make CC=koicc && make run`:
[`examples/webgpu`](examples/webgpu/webgpu.c),
[`examples/vulkan`](examples/vulkan/vulkan.c),
[`examples/metal`](examples/metal/metal.c),
[`examples/d3d12`](examples/d3d12/d3d12.c),
[`examples/d3d11`](examples/d3d11/d3d11.c),
[`examples/gles`](examples/gles/offscreen.c) and
[`examples/cpu`](examples/cpu/cpu.c).

## Advanced: working with your own GPU objects

Koi doesn't have to own the device. A program that already has a renderer can
hand Koi its device, its textures and its command buffers, and Koi's launches
and draws go in order with the program's own work. In WebGPU:

```c
koi_context *ctx;
koiw_context_create(device, &ctx);              /* the program's WGPUDevice; Koi doesn't own it */

/* The program's texture, for generic kernels and draws */
koi_texture *tex;
koi_texture_from_koiw((koiw_texture){my_texture, my_view}, &tex);
koi_launch(fill, koi_dim3_make(32, 32, 1), tex);

/* Koi's commands recorded into the program's command encoder */
WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(device, NULL);
koiw_set_command_encoder(enc);
koi_launch(simulate, grid, particles);
koiw_set_command_encoder(NULL);
/* ... the program's own passes ... */
WGPUCommandBuffer cmds = wgpuCommandEncoderFinish(enc, NULL);
wgpuQueueSubmit(wgpuDeviceGetQueue(device), 1, &cmds);

/* The WGPUBuffer behind a device pointer */
WGPUBuffer buffer;
uint64_t offset;
koiw_get_buffer(particles, &buffer, &offset);
```

The other backends have the same calls:

| | Device | Textures | Command buffers | Render passes | Buffers |
|---|---|---|---|---|---|
| WebGPU | `koiw_context_create` | `koi_texture_from_koiw` | `koiw_set_command_encoder` | `koiw_set_render_pass` | `koiw_get_buffer` |
| Vulkan | `koiv_context_create` | `koi_texture_from_koiv` | `koiv_set_command_buffer` | `koiv_set_rendering` | `koiv_get_buffer` |
| Metal | `koim_context_create` | `koi_texture_from_koim` | `koim_set_command_buffer` | `koim_set_render_encoder` | `koim_get_buffer` |
| Direct3D 12 | `koid12_context_create` | `koi_texture_from_koid12` | `koid12_set_command_list` | `koid12_set_render_targets` | `koid12_get_buffer` |
| Direct3D 11 | `koid11_context_create` (its immediate context, its state left as it was) | `koi_texture_from_koid11` | | | `koid11_get_buffer` |
| OpenGL ES | the current GL context (`koigles30_init`) | `koi_texture_from_koigles20` | | `.framebuffer` in the draw config | |

`koi_texture_get_koiw` (and the rest) go the other way, from a Koi texture to
the backend's own. Samplers work the same way.
[`examples/example/present.c`](examples/example/present.c) puts all of this
together: it makes the Vulkan and WebGPU devices itself, wraps each swapchain
image or drawable as a `koi_texture` for the frame, and has Koi record into
its Vulkan and Metal command buffers.

One limit applies while Koi records into the program's Vulkan command buffer:
a kernel's or shader's arguments must fit in Vulkan's 128 bytes of push
constants. Larger arguments, such as two matrices, go in device memory.

Other advanced features, all in [`docs/reference.md`](docs/reference.md):

- runtime shader hooks: users' shader code, compiled at run time, replacing
  a function in your kernels and shaders;
- arenas: linked structures in device memory on every backend;
- GPU timestamps, debug labels and captures for Xcode and RenderDoc;
- `koicc --koi-emit`, which ships a Koi library as plain C, for users
  without `koicc`.

## How it works

```
             your .c files
                   │
                 koicc  ── same arguments as cc
           ┌───────┴────────┐
     koi-device          your C compiler
   (Clang plugin)        (host code, with koi.h)
           │
   device code ─> WGSL, GLSL/SPIR-V, MSL, HLSL/DXIL, GLSL ES, C
           └───────┬────────┘
            one object file per source
                   │
       link: koi.h runtime + a link file
                   │
            one program, every backend
```

- **The device compiler** (`koi-device`, in [`device/`](device)) is built on
  Clang 21. It reads every C file, checks the rules for device code (no
  recursion, pointers that stay in one buffer, and so on), and translates
  each kernel and shader, with the device functions it calls, into every
  backend's language. Unsupported code is a compile error, never a silent
  mistranslation. WGSL errors, such as a barrier in non-uniform control flow,
  are found at build time and reported at the C line.
- **The host side** is compiled by your C compiler as usual. A kernel call
  like `koi_launch(saxpy, ...)` becomes a call to a generated stub that packs
  and type-checks the arguments.
- **`koicc`** (in [`driver/`](driver)) runs both, merges the results into
  one object file per source, and at link time resolves each kernel's device
  functions across all the objects. For Vulkan it compiles the SPIR-V, for
  Direct3D 12 the DXIL and for Direct3D 11 the DXBC then, so the program
  doesn't link a shader compiler.
- **The runtime** is [`koi.h`](koi.h), a single STB-style header: the API,
  then every backend's implementation under `KOI_IMPLEMENTATION`. `koicc`
  compiles it once per configuration and caches it. Backends a program wasn't
  built for are left out entirely.
- **At run time** `koi_init` starts the first backend that works (or the one
  `KOI_BACKEND` names). Koi records launches, copies and draws into the
  thread's pending command buffer and submits them when the results are
  needed, so a run of launches costs one submission. Pipelines are built on
  first use and cached.
- **The CPU runtime** runs kernels as their compiled C bodies, with
  workgroups on a thread pool and barriers as fibers, so a kernel can be
  stepped in a debugger. OpenGL ES contexts use it for their kernels.

## License

MIT; see [`LICENSE`](LICENSE). Programs built with Koi for WebGPU include
Dawn (BSD-3-Clause); see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
