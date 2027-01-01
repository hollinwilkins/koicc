# Koi reference

The full guide to Koi: what works, building it, `koicc`, every backend and its
own API, hooks, WebAssembly and the runtime environment. The
[README](../README.md) is the short introduction.

## Status

Early development; milestones M1 (toolchain), M2 (runtime), M3 (wasm),
M4 (device language), M5 (pointers, bytes, atomics), M6 (math library),
M7 (graphics), M8 (browser validation), M9 (fixes), M10 (arenas), M11
(CPU runtime), M12 (device `printf` and `assert`), M13 (link-time
checks), M14 (inline WGSL), M15 (SIMD vector math on the host), M16
(single-header `koi.h`), M17 (raw WebGPU textures and samplers), M18
(command encoders on the thread), M19 (the rename to Koi), M20 (the
device pointer type), M21 (macOS), M22 (native WebGPU features), M23
(Vulkan: compute, then shaders, textures and `koiv_draw`), M24 (Metal),
M25 (OpenGL ES 2.0 and WebGL 1) and M26 (the generic API: one program on
every backend, with generic textures, samplers and draws).
Linux x86_64 and macOS (Apple Silicon) hosts; native and WebAssembly
targets.
What works:

- `koicc` as a `cc` replacement: compile, link, multiple sources,
  dependency files (`-MD`), response files, `-E`/`-S`, static libraries of
  device functions, `CC=koicc make`.
- The device language: `int`, `unsigned`, `float`, `koi_f16`, enums,
  structs and arrays; `char` and `short` locals, parameters and return values
  (wrapping as in C); `koi_size` and `koi_ptrdiff`, 32-bit on both sides; all operators, including side effects inside
  expressions; `if`, loops, `switch`; constants; device functions calling
  each other across files; `__host__ __device__` functions.
- Vector and matrix types (`koi_f32_4`, `koi_i32_3`, `koi_f32_4x4`,
  ...) with the same layout on host and device, and
  operations as typed functions, `koi_<type>_<op>` (`koi_f32_4_dot`), and
  generic macros (`koi_dot(a, b)`). In host code they use SIMD instructions
  (x86 SSE2/SSE4.1, AArch64 NEON, WebAssembly SIMD128 with `-msimd128`;
  half vectors with x86 F16C or AArch64, natively with its FP16 extension)
  with the same results as plain C, which is the fallback elsewhere or with
  `KOI_NO_SIMD`. Swizzles are functions as well, in host and device code on
  every backend: `koi_xyz(v)`, `koi_wzyx(v)` and every other pattern of two
  to four components read them, and `koi_with_xz(v, u)` returns `v` with
  those components replaced by `u`'s (also by index, `koi_swizzle3(v, 2, 1,
  0)` and `koi_with2(v, u, 0, 2)`, with constant indices in device code).
- Runtime shader hooks: a device function marked `__hook__` is a hook
  point whose body is the default, and code given as a string at run time
  (Koi C) replaces it in kernels, vertex shaders and fragment shaders on
  every backend, with uniforms, texture slots, child hooks and lists of
  hooks chosen per call. See
  [Runtime shader hooks](#runtime-shader-hooks).
- Kernels taking pointers, scalars, vectors and structs; structs in buffers
  are laid out exactly as on the host.
- Indirect launches: `koi_launch_indirect(kernel, counts, args...)` takes
  the workgroup counts from device memory (a `koi_dispatch_indirect_args`,
  three `uint32_t`), so one kernel can size the next without a trip to the
  host; zero counts launch nothing. The backend APIs have
  `koiw_launch_indirect`, `koiv_launch_indirect` and `koim_launch_indirect`.
  On the CPU runtime and OpenGL ES 2.0 contexts the counts are read when
  the launch is called.
- Pointers in device code: pointer variables and arithmetic, `p[i]`, `*p`,
  `p->f`, comparing pointers into the same array, addresses of locals
  (`divmod(a, b, &q, &r)`), and functions taking pointers to buffers,
  local arrays or workgroup arrays. Each pointer must always point into the
  same buffer or array, which the compiler checks; a function taking
  pointers is compiled once for each combination it is called with.
- Arenas: untyped device memory holding linked structures. A `void *` or
  `__arena__ T *` kernel parameter is an arena: cast it, store pointers in
  it (as device addresses, so the host can build and read the structures
  too), follow them, compare them with `NULL`. `koi_arena_allocator` hands
  out arena memory from device code (`koi_arena_alloc`). See "arenas" in
  `koi.h` and [R7](research/r7-arenas.md): arena access costs the same as
  typed access on GPUs.
- Uniform parameters: a `__uniform__ const T *` kernel or shader parameter
  binds as a uniform buffer on WebGPU (allocated with
  `koi_malloc2(&d, n, &(koi_malloc_options){.uniform = 1})`), so it doesn't
  count against WebGPU's 8 storage buffers per stage; elsewhere it is the
  ordinary pointer. Const pointers bind read-only there, so loads through
  them, like the workgroup built-ins, are uniform under WGSL's analysis. See
  "uniform parameters" in `koi.h`.
- `koi_workgroup_uniform_load(&x)`: a workgroup barrier, then a load of a
  workgroup variable, whose value is uniform. On WebGPU it is WGSL's
  `workgroupUniformLoad`, so code can branch on a value one invocation
  stored (an early return before a later barrier) and pass Tint's
  uniformity analysis; elsewhere it is a barrier and a load.
- The CPU runtime: `koi_init_host` (or `KOI_ADAPTER=host`) makes a context
  whose kernels run on the host as their compiled C bodies, with workgroups
  in parallel on a thread pool natively and one at a time on wasm, and
  barriers as fibers. Device memory is host memory, and so are its
  textures, which kernels load, store and sample as on a GPU. It is compute
  only, can be used alongside GPU contexts, and kernels can be stepped in a debugger:
  build with `-g`, `break` on the kernel, and print built-ins as
  `__koi_builtin_local_index` and so on (`koi_local_index` is a macro). It
  runs natively and on wasm (node, Chrome, Firefox; JSPI and Asyncify).
- Checks across files when `koicc` links: recursion through several files,
  a device function defined differently in two files, a called device
  function no object defines, and vertex and fragment shaders drawn
  together whose varyings differ, each naming both source locations.
  Archive members count when the linker used them (from a linker map).
- `printf` and `assert` in kernels, device functions and fragment shaders.
  Formats are checked at compile time and stay on the host; the device
  writes ids and values to a buffer (1 MiB, `koi_set_printf_buffer_size`)
  that the host prints at the next synchronizing call. A failed assert
  makes that call return `KOI_ERROR_DEVICE_ASSERT`, which stays until
  `koi_get_last_error()`. See "printf and assert" in `koi.h`.
- Inline WGSL where C can't express it: `koiw_wgsl("$r = countOneBits($x);");`
  as a statement in any device code (`$x` is the C name `x`), or a `.wgsl`
  file as a kernel's or shader's body (`koiw_wgsl_file("blur.wgsl")`, found
  like an `#include` and listed in dependency files). With a file
  body every parameter is bound by hand (`koiw_binding(group, binding)`);
  inline WGSL reaches pointer parameters as `$p[i]`. See "inline WGSL" in `koi.h`.
- Bytes and 16-bit data: reads through `unsigned char *`, `short *` etc.;
  writes through the packed types `koi_u8_4`, `koi_i8_4`,
  `koi_u16_2`, `koi_i16_2` (GPU memory is written in 32-bit words).
- Atomics: C11 `<stdatomic.h>` on `_Atomic int` and `_Atomic unsigned` in
  buffers and workgroup memory, `memory_order_relaxed`, plus
  `koi_atomic_fetch_min/max_explicit`; byte and 16-bit atomic loads and
  stores.
- Workgroup memory (`__workgroup__`) and barriers.
- `<math.h>` in device code: the float functions (`sinf`, `expf`, `powf`,
  ...) compile to the GPU's built-ins, with whatever accuracy the GPU
  gives; a few WGSL lacks come from short formulas in `koi.h` (`log10f`,
  `log1pf`, `expm1f`, `cbrtf`, `hypotf`), and `roundf`, `fmodf` and the
  like are exact. `erff`, `erfcf`, `tgammaf` and `lgammaf` are errors in
  device code. The host uses libm as usual.
- Errors in the generated WGSL (for example a barrier in non-uniform
  control flow) are found at build time and reported at the C line.
- The runtime: contexts (`koi_init` on any backend, or your own device),
  device memory, copies in any direction, asynchronous launches, events and
  asynchronous copies, error reporting, use from several threads.
- Device pointers have their own type, `koi_dptr(float)`: they keep pointer
  arithmetic and comparisons, and `koicc` rejects host code that
  dereferences one, converts one to a host pointer without a cast, or passes
  a host pointer to a kernel or shader. Device code uses them as ordinary
  pointers, and kernels keep their `float *` parameters.
- Command encoders handled for you: launches, uploads, device copies and
  draws are recorded into the calling thread's pending command encoder, in
  program order, and submitted together by the next call that needs the
  results (a read, `koi_device_synchronize`, an event) or by `koi_submit()`.
  `koiw_set_command_encoder` records into your own encoder instead,
  `koiw_get_command_encoder` lets you record into Koi's, and `koiw_get_buffer`
  gives the `WGPUBuffer` behind a device pointer. See "command encoders" in
  `koi.h`.

- Graphics: `__vertex__` and `__fragment__` shaders, drawn into textures
  with `koiw_draw(vs, fs, config, (vs args), (fs args))`, where the config
  names the targets (`.color = {{.view = target.view}}`). Each
  argument group is type-checked against its shader, and so is the fragment
  shader's input against the vertex shader's output. Covered:
  - varyings as a returned struct (`__position__`, `__flat__`, ...);
  - hardware vertex attributes from records (`__vertex__ const Vertex *v`,
    `__instance__`) in every WebGPU vertex format;
  - indexed, instanced and indirect draws;
  - pipelines created implicitly and cached;
  - the full render state as WebGPU's own structs (depth, stencil, blending,
    multisampling, several targets);
  - implicit render passes: consecutive draws to the same targets share one,
    and `koiw_texture_clear` / `koiw_clear_depth` become its load operation;
    your own render pass works too (`koiw_set_render_pass`).

  Windows and swap chains are the program's own; `koi_wait_frame()` paces a
  render loop on the web. See `examples/basics/triangle.c` and
  `examples/basics/triangle_raw.c`.
- Textures and samplers in kernels and shaders, with `koi_<type>_<op>`
  functions. Generic parameters (`koi_texture2d`, `koi_sampler`, ...) take
  Koi's own objects on any backend (see "Generic textures and samplers"
  below). WebGPU code can take WebGPU's own `WGPUTextureView` and
  `WGPUSampler` instead, in any WebGPU format, which your program creates
  and owns; an attribute gives the WGSL type
  (`koi_texture_type(cube, f32) WGPUTextureView env`), or a shorthand such as
  `koiw_texture2d` or `koiw_sampler` does. Copies between textures and host or
  device memory take `WGPUTexelCopyTextureInfo`. `KOI_VALIDATE=1` names
  the parameter a raw view or sampler doesn't fit.
- `koiw_texture`, an opt-in convenience layer: a `{texture, view}` pair that
  Koi creates with sensible defaults. The runtime checks its views against
  each parameter and binds the view the parameter needs (cube, array,
  depth-only, single mip), and draw targets and clears don't need its format.
- Subgroups in kernels: `koi_subgroup_add`, `koi_subgroup_inclusive_add`,
  `koi_subgroup_shuffle`, `koi_subgroup_ballot`, `koi_subgroup_size` and the
  rest, on WGSL's `subgroups` feature. Sizes differ between GPUs (8 on
  lavapipe, 32 on the RTX 2080 and the M2), so never assume one. Where a
  device lacks subgroups, launching such a kernel returns
  `KOI_ERROR_UNSUPPORTED`; on CPU contexts a subgroup is one invocation.
  `koi_device_has(KOI_FEATURE_SUBGROUPS)` and `koi_kernel_supported(kernel)`
  check before launching. See "subgroups" in `koi.h`.
- Zero-copy memory where the device allows it, with the same `koi_malloc`
  and `koi_memcpy`: on GPUs whose memory the host can see (Apple silicon),
  allocations are host pages the GPU uses in place, and copies are a
  `memcpy`. `koi_host_acquire` / `koi_host_release` give the host a pointer
  to device memory, without a copy where none is needed.
  `koi_malloc_flags(&d, n, KOI_MALLOC_HOST)` asks for such memory on a
  discrete GPU. See "Memory tiers" in `koi.h`.
- WebAssembly through Emscripten and emdawnwebgpu: set `KOI_HOSTCC=emcc`.

Not supported: pointers to struct fields, null pointers, pointer casts,
pointers stored in memory or returned, except for arena pointers; atomics in
arenas; orders other than relaxed for atomics (Vulkan code has them); and
textures or samplers stored in variables. Anything unsupported
is a compile error, never silently mistranslated.

Half precision (`koi_f16`) needs the GPU's shader-f16 feature, and host
arithmetic on it needs `_Float16` (gcc 12+, Clang) or Emscripten.

## Building Koi

Requirements: CMake 3.20+, Python 3, `curl`, `git` and 10 to 15 GB of disk
for the pinned dependencies (most of it LLVM). On Linux (x86_64), a Vulkan
driver (a GPU's, or Mesa's lavapipe for CPU-only machines); on macOS (Apple
Silicon), Xcode or its Command Line Tools, and for Vulkan there, MoltenVK
and the Vulkan loader (`brew install molten-vk vulkan-loader`; optional).

```sh
cmake -S . -B build                  # fetches what's missing, then configures
cmake --build build -j               # koicc, koi-device and the test binaries
cmake --install build --prefix ~/.local/koi
export PATH="$HOME/.local/koi/bin:$PATH"
```

Configuring runs `tools/fetch-deps.sh`, which downloads the pinned
dependencies into `~/.cache/koi-deps` (`KOI_DEPS_DIR`, or the `KOI_DEPS`
environment variable): LLVM 21.1.8, zstd, Dawn, emsdk, Dawn's node
bindings, Unity, glslang and the Vulkan headers; CMake and ANGLE on
macOS. The first run takes a while (about 3 GB of downloads); later ones
only check. `-DKOI_FETCH_DEPS=OFF` skips it, for dependencies fetched by
hand (`tools/fetch-deps.sh [what...]`). A Mac without CMake can bootstrap
with `brew install cmake`, or `tools/fetch-deps.sh cmake` and then
`~/.cache/koi-deps/cmake-4.2.3/bin/cmake`.

WebGPU is optional: `-DKOI_WEBGPU=OFF` builds Koi without Dawn (nothing of
Dawn's is fetched or installed, and Dawn's node bindings aren't either).
`koicc` then compiles for Vulkan, Metal (macOS), OpenGL ES 3.0 and
the CPU, and the test suite is the `nowebgpu` tests, since the rest need
WebGPU.

The install is self-contained (about 90 MB): `koicc`, `koi-device`,
`koi.h`, Dawn (unless built without it), Clang's resource headers, the Vulkan headers and ANGLE on
macOS, where programs `koicc` links find ANGLE for OpenGL ES by an rpath
to it (or `KOI_ANGLE_DIR`, or next to the program). `build/bin/koicc` also
works straight from the build tree.

Tests:

```sh
cd build && ctest -j$(nproc)         # tests run on the GPU, on lavapipe, and as wasm in node
```

On macOS the GPU is Metal (there is no lavapipe, so the CPU-adapter tests
are not registered). The suite runs on WebGPU (Dawn on Metal), on Koi's own
Metal backend as `run.*.metal` (`ctest -L metal`), and on OpenGL ES 2.0
through ANGLE as `run.*.gles20-angle`.

Editors using clangd (such as VS Code with the clangd extension) find
include paths through `.clangd`, which reads `build/compile_commands.json`.
Copy the template and configure into `build` first:
`cp .clangd.template .clangd`. `.clangd` is ignored by git, so you can
change it locally, for example to point at another build directory.

The runtime tests are [Unity](https://github.com/ThrowTheSwitch/Unity)
tests (`tests/run/*.c`, plus the examples in `examples/basics/`), built into
a few binaries that share one GPU context across tests. To run some directly:
`build/tests/bin/native/runtime --list`, then `--filter test_math`.

Without `emsdk` and `node` (with `-DKOI_FETCH_DEPS=OFF`) the wasm runtime and
tests are skipped.

The same tests also run in headless Chrome and Firefox (current stable) on
the machine's GPU:

```sh
cmake -S . -B build -DKOI_BROWSER_TESTS=ON   # also fetches current stable Chrome and Firefox
cd build && ctest -L browser -j6
```

CI runs them on pull requests labeled `gfx`. Chrome runs without its
sandbox (it cannot start one from an unpacked download on Ubuntu) and with
every host but 127.0.0.1 unresolvable.

The build uses the pinned Clang from the dependency cache.

## Using koicc

`koicc` accepts the same arguments as `cc`. For each C file it runs the
Koi device compiler (`koi-device`, built on Clang 21) and then your C
compiler, and merges the results into one object file. Linking adds the
runtime, a link file and the libraries of the selected backends: Dawn for
WebGPU, which is C++, so then it links with the matching C++ driver; a
program for the CPU, Vulkan, Metal or OpenGL ES 2.0 alone links as C.

The link file holds each kernel's and shader's device code, resolved across
the files being linked: the device functions and structs it uses from any of
the objects or archive members, for every backend, and for Vulkan the
complete SPIR-V, which `koicc` compiles with glslang (built into `koicc`;
programs don't link it). The SPIR-V and the compiled link file are cached in
`~/.cache/koi`. A program and each shared library `koicc` links have their own
link file, so kernels resolve device functions within their own program or
library: two libraries can each have a device function of the same name. A
kernel whose device function no file defines fails to launch
(`KOI_ERROR_INVALID_KERNEL`, naming it) rather than failing the link, as do
kernels in archive members the program doesn't use.

`koi.h` is a single STB-style file: the API and definitions, then the
runtime inside `#ifdef KOI_IMPLEMENTATION`. Programs only include it;
`koicc` compiles the implementation itself (once per compiler, target and
code-generation flags, cached in `~/.cache/koi`) and links it, so you never
define `KOI_IMPLEMENTATION`. It needs C11.

Without `koicc`, any C11 compiler (clang, gcc, emcc) builds the runtime
with no other flags: compile `share/koi/koi.c` from the install, or any file
that defines `KOI_IMPLEMENTATION` and includes `koi.h`. Use the same
`KOI_NO_<NAME>` defines as the program's other files. On macOS with Metal
the runtime is Objective-C, so compile `share/koi/koi.m` with clang,
without `-fobjc-arc`.

### Builds without koicc

`koicc --koi-emit=DIR a.c b.c ...` writes C that any C compiler builds, for a
library or program: `DIR/a.koi.c` for each source (its kernels' descriptors
and launch stubs, with every backend's code) and `DIR/koi-link.c` for the
set (each kernel's device code resolved across the files, and its SPIR-V for
Vulkan). It compiles the files with all of `koicc`'s checks, for every
backend, on Linux and macOS alike (Vulkan's SPIR-V and Metal's MSL
included, whichever platform runs it; `--koi-backends` narrows the list),
and checks them together as
a link would. A kernel that calls a device function none of the files define
is an error. Then, with no `koicc`, Koi Clang or glslang:

```sh
cc -I koi/include a.c b.c DIR/a.koi.c DIR/b.koi.c DIR/koi-link.c koi/share/koi/koi.c \
   -lpthread -ldl -lm      # WebGPU: Dawn too, or -DKOI_NO_WEBGPU
```

The generated files keep each backend's code under `KOI_NO_<NAME>`, as
`koi.h` does: what a build leaves out (and Metal's code off macOS) isn't
compiled in. They are portable across compilers and targets except where
the device code fixed something about the target it was generated on, which
an `_Static_assert` naming the source then checks: pointers stored in device
memory (struct fields, arenas) fix their width, `long` its width, `char` its
sign, and a struct passed by value its size. Fixed-width types keep a file
portable. Device code under `#if`s that test the target is generated for the
target it was generated on. Sources are named as they were given (like
`__FILE__`), so run it from the project.

Each generated file records a hash of its source. `koicc` compiles a
generated file as plain C, and warns when its source changed after it was
generated. Build a library's sources with the C compiler when you use its
generated files: `koicc` would compile their kernels a second time.

For the web, generate the files with Emscripten (`KOI_HOSTCC=emcc koicc
--koi-emit=...`), which fixes wasm32's sizes; another Emscripten (4.0.20,
for one) then builds them and `runtime/koi.c` with the same `KOI_NO_<NAME>`
defines (`-DKOI_NO_WEBGPU -DKOI_NO_GLES20` for `gles30,cpu`), linked with
`-lGL -sMAX_WEBGL_VERSION=2`. Kernels with barriers need `-sASYNCIFY` (with
`-sASYNCIFY_STACK_SIZE=65536`) or `-sJSPI` (with `koi_jspi.js` as
`--post-js` and `-sJSPI_EXPORTS=koi__jspi_invocation`, as `koicc` links):
a launch of one suspends to the browser's event loop, and without either
it fails with `KOI_ERROR_UNSUPPORTED`. Other kernels, draws and copies
don't block on WebGL.

One runtime serves every library in a program. Each library's link file
keeps its kernels' device code apart, so libraries may reuse file and
kernel names (a hidden kernel, or one in another shared library). A library
calls `koi_init_shared(&ctx)` rather than `koi_init`: it gets the context
current on the thread, else the program's (the first one made), else a new
one that becomes the program's. Until Koi's first release, every library
must be built with the runtime's `koi.h`: a generated file doesn't compile
with another version's, and a runtime stops a program whose libraries were
built for another.

### Shipping a Koi library

A library written with Koi can ship so that its users need neither `koicc`
nor anything of Koi's but `koi.h` and the runtime (`share/koi/koi.c`, or
`koi.m` on macOS with Metal). With CMake, `koi_generate` does it:

```cmake
include(${KOI_ROOT}/share/koi/cmake/KoiGenerate.cmake)
add_library(shapes src/fill.c src/draw.c)
koi_generate(shapes SOURCES src/fill.c src/draw.c OUTPUT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/gen)
```

With `koicc` (`KOI_KOICC`, else the `PATH`), the build runs
`koicc --koi-emit` and adds `gen/fill.koi.c`, `gen/draw.koi.c` and
`gen/koi-link.c` to the target. It regenerates them when a source, or a
header one includes, changes, and passes the target's include directories,
definitions and C standard to `koicc`. The sources themselves are compiled
by the project's own compiler. Without `koicc`, the files already in `gen`
are used as they are, so committing `gen` (or putting it in source
releases) lets anyone build the library with any C compiler. `BACKENDS`
narrows the backends, and `OPTIONS` passes more flags to `koicc`.

Without CMake, run `koicc --koi-emit=gen src/fill.c src/draw.c` from the
project, with `-MMD` for a dependency file (`gen/koi-link.d`) that lists
what the sources read.

The program that uses the library compiles the runtime once, whatever
libraries it has:

```sh
cc -I koi/include app.c libshapes.a koi/share/koi/koi.c -lpthread -ldl -lm   # WebGPU: Dawn too, or -DKOI_NO_WEBGPU
```

A library calls `koi_init_shared` for its context (above). A static
library's `koi-link.c` is linked whenever one of its kernels is: each
generated file refers to it. Until Koi's first release, build libraries and
the runtime with the same version of `koi.h`.

| Variable | Meaning |
|---|---|
| `KOI_HOSTCC` | Host C compiler (default `cc`) |
| `KOI_HOSTCXX` | Host C++ driver used for linking (default: derived from `KOI_HOSTCC`) |
| `KOI_VERBOSE=1` | Print every command `koicc` runs |
| `KOI_KEEP=1` | Keep intermediate files (generated stubs) |
| `KOI_CACHE_DIR` | Where compiled runtimes are kept (default `$XDG_CACHE_HOME/koi` or `~/.cache/koi`) |
| `KOI_PLUGIN_CLANG` | Run the device pass as a plugin in this Clang 21 binary instead of `koi-device` |

`-Xkoi <arg>` passes an argument to the device pass only.

Your code must also parse with Clang, because the device compiler reads
every file. GCC-only extensions such as nested functions are not supported.

## Backends

The device pass compiles device code for each selected backend:
`koicc --koi-backends=webgpu,vulkan,gles30,cpu` (the default on Linux;
macOS has `webgpu,metal,vulkan,gles30,cpu` and the web `webgpu,gles30,cpu`).
OpenGL ES 2.0 and WebGL 1 (`gles20`) are opt-in: a program names them
(`--koi-backends=default,gles20`; `default` is the platform's list, and a
backend written `gles20?` is lenient: code it can't take is left out
without an error, and its draws report why).
`koi_init(order, &ctx)` makes a context on the first backend in `order`
that starts; `order` NULL means native first: Vulkan, WebGPU, OpenGL ES
3.0, OpenGL ES 2.0, CPU on Linux; Metal, WebGPU, Vulkan (through MoltenVK,
where it is installed), OpenGL ES 3.0, OpenGL ES 2.0, CPU on macOS; WebGPU, WebGL 2, WebGL 1, CPU on the web. Backends the
program wasn't compiled for are skipped, and `KOI_BACKEND=vulkan`,
`metal`, `gles30`, `gles20`, `webgpu` or `cpu` picks one instead. `koi_context_get_backend` says which it is, and
`koi_context_get_limits` gives the device's limits for choosing sizes at
run time: the largest 2D texture, the workgroup size, invocations and
memory, the range of subgroup sizes, and the largest allocation (the CPU
runtime, which has no fixed limits, reports WebGPU's portable ones).
`koiw_init`,
`koiv_init`, `koim_init`, `koigles30_init` and `koigles20_init` make one backend's context
directly (`koiv_context_create` and `koim_context_create` wrap the
program's own device). On Vulkan, `koiv_device_config_get` gives the
extensions and features Koi would enable on a physical device, for the
program's `vkCreateDevice`, and `koiv_context_create2` is told what the
device enabled, so Koi uses its optional extensions (push descriptors for
texture parameters, color attachment reads, mesh shaders, cooperative
matrices).

Each backend also has its own API: `koiw_` for WebGPU, `koiv_` for Vulkan
`koim_` for Metal, `koigles30_` for OpenGL ES 3.0 and `koigles20_` for
OpenGL ES 2.0, each a
raw layer of native objects with a high-level layer over it. Code in a
backend's namespace is compiled for that backend only, whenever the
program is built for it, and may use everything the backend has:

```c
__koiv_device__ static long long triple(long long x) { return x * 3; }  /* Vulkan only */
__koiv_compute__ koi_workgroup_size(64, 1, 1) void wide(long long *p) { p[koi_global_id.x] = triple(p[koi_global_id.x]); }
__koiw_compute__ koi_workgroup_size(1, 1, 1) void tex(koiw_texture2d t, float *o) { o[0] = koi_texture2d_load(t, koi_i32_2_make(0, 0), 0).x; }
__koiw_compute__ __koiv_compute__ koi_workgroup_size(64, 1, 1) void both(int *p) { p[koi_global_id.x] = 1; }
```

Direct3D 12 (`d3d12`, the `koid12_` API) is built on Linux (M31), where it
runs through vkd3d-proton (`tools/fetch-deps.sh d3d12`, built with CMake),
needs shader model 6.6 and resource binding tier 3, and is opt-in: a program
names it (`--koi-backends=default,d3d12`) and `KOI_BACKEND=d3d12` picks it
(Windows itself waits for a Windows milestone). It has memory, copies, events, `koid12_context_create` for a program's
own `ID3D12Device`, and kernels: the device pass translates them to HLSL
(`__koid12_compute__` code may use inline HLSL, `koid12_hlsl`, as `koiw_wgsl`
works for WGSL), and `koicc`'s link step compiles that to DXIL with DXC.
Launches go through `koi_launch` or `koid12_launch` and
`koid12_launch_indirect`. Vertex and fragment shaders draw with
`koid12_draw` into render target and depth stencil views (a
`koid12_texture`'s, or the program's resources with their states), and
texture and sampler parameters are CPU descriptor handles
(`koid12_texture2d`, `koid12_sampler`), which Koi copies into its
shader-visible heaps for each launch and draw; `koid12_texture` and
`koid12_sampler_create` make them. Hull, domain and geometry shaders
(`__koid12_hull__`, `__koid12_domain__`, `__koid12_geometry__`) are Vulkan's
tessellation and geometry shaders with D3D12's names, drawn with
`koid12_draw_tess`, `koid12_draw_geometry` and `koid12_draw_tess_geometry`;
the tessellation layout (`koid12_tess_layout`) goes on the hull shader, where
D3D12 takes it. Mesh and amplification shaders (`__koid12_mesh__`,
`__koid12_amplification__`) are Vulkan's mesh and task shaders, drawn with
`koid12_draw_mesh` and `koid12_draw_mesh_amplified`. Generic code runs there as on the other
backends: `koi_texture`, `koi_sampler` and `koi_draw` are Direct3D 12 ones
on a D3D12 context (`koi_texture_get_koid12`, `koi_texture_from_koid12` and
`koi_sampler_from_koid12` convert them), and hooks compile kernels and
shaders again with DXC, which the program loads when it first draws or
launches with one (`libdxcompiler.so`, beside vkd3d-proton in Koi's
dependencies; `KOI_DXC_LIBRARY` names another) and whose DXIL it caches. On lavapipe
(`KOI_ADAPTER=cpu`), vkd3d-proton reports shader model 6.0 though 6.6's
shaders run there, and `KOI_D3D12_SHADER_MODEL=6.6` takes Koi past that check
(without 16-bit types or doubles).

Backends left out of `--koi-backends` are left out of `koi.h` too: `koicc`
defines `KOI_NO_WEBGPU`, `KOI_NO_VULKAN`, `KOI_NO_METAL` or
`KOI_NO_GLES30` or `KOI_NO_GLES20` for each, so their APIs aren't declared, their code isn't
in the runtime and their libraries aren't linked; with `KOI_NO_CPU`,
`koi_init` doesn't choose the CPU backend. `--koi-backends=cpu`
builds a program with no GPU dependency; `vulkan,cpu` one without Dawn.
`koi.h` defines `KOI_WEBGPU` (and `KOI_VULKAN`, `KOI_METAL`, `KOI_GLES20`)
for the backends it has, which host code can test. Without `KOI_NO_WEBGPU`,
WebGPU is on when `<webgpu/webgpu.h>` is found.

### Your own WebGPU library: Dawn or wgpu-native

By default `koicc` links the Dawn it was built with. Two options change
this, and each also has an environment variable:

- `--koi-webgpu-lib=dawn|none` (`KOI_WEBGPU_LIB`). With `none`, `koicc`
  links no WebGPU library, and the program links its own. That can be a
  Dawn build or [wgpu-native](https://github.com/gfx-rs/wgpu-native).
- `--koi-webgpu-include=DIR` (`KOI_WEBGPU_INCLUDE`). Every compile uses the
  `webgpu/webgpu.h` in `DIR`, and so does the runtime that `koicc` compiles
  and caches. Giving it implies `--koi-webgpu-lib=none`. Give it when
  linking too, because that is when the runtime is compiled.

```sh
WGPU=~/.cache/koi-deps/wgpu-native-29.0.1.1
koicc --koi-webgpu-include=$WGPU/include -O2 app.c -o app \
      $WGPU/lib/libwgpu_native.a -lm
```

`koi.h` detects the implementation from its headers:

- `KOI__DAWN` is set when the header is Dawn's.
- `KOI__WGPU_NATIVE` is set when `<webgpu/wgpu.h>` is present.

On wgpu-native, Koi:

- waits by polling the device, since `wgpuInstanceWaitAny` isn't implemented;
- copies through staging buffers, since Dawn's host-mapped memory isn't available;
- uses wgpu-native's immediates feature for small arguments, except in kernels that use f16;
- supports no 16-bit unorm texture formats;
- supports no vertex formats newer than `unorm10-10-10-2`.

wgpu-native also has these limits of its own:

- A validation error at queue submit aborts the process. Koi doesn't submit
  once an error is pending, but launching a kernel whose arguments don't
  match its pipeline still aborts it.
- It reports no shader compilation messages.

The web build is unchanged: it always uses emdawnwebgpu.

The keywords are `__koiw_compute__`, `__koiw_vertex__`, `__koiw_fragment__`
and `__koiw_device__`, and the same with `__koiv_`, `__koim_`, `__koigles30_` and
`__koigles20_` (the last two have no compute). A function may carry
several backends' keywords; it is compiled for those the target has.
Namespaced code has no CPU version, and calling another backend's device
function is a compile error. `koiw_launch`, `koiv_launch`, `koiw_malloc`,
`koiv_memcpy` and the like are the generic calls for one backend: they
check that the current context and the kernel are that backend's.
`koiw_init` makes a WebGPU context whatever `KOI_BACKEND` says. The
generic API (`__compute__`, `koi_launch`, `koi_texture2d`) is a layer over
the four backend APIs.

Each backend API has an example of what only it does, built with its
Makefile (`make CC=koicc && make run`):
[`examples/webgpu`](../examples/webgpu/webgpu.c) (inline WGSL, subgroups,
multisampling, `webgpu.h` on the context's device),
[`examples/vulkan`](../examples/vulkan/vulkan.c) (a list of doubles walked
through real pointers, a geometry shader, a cooperative matrix),
[`examples/metal`](../examples/metal/metal.c) (a SIMD-group matrix, a mesh
shader, tile memory), [`examples/d3d12`](../examples/d3d12/d3d12.c) (a list
the host links walked through real pointers, a generic kernel's texture
drawn with `koid12_draw`; Linux, through vkd3d-proton),
[`examples/gles`](../examples/gles/offscreen.c)
(kernels on the CPU feeding GLES draws, offscreen and in an X11 window) and
[`examples/cpu`](../examples/cpu/cpu.c) (a kernel on the CPU runtime, debugged
as C, checked against a GPU). [`examples/example`](../examples/example/main.c)
shows generic scenes in a GLFW window on Metal, Vulkan, WebGPU or OpenGL,
on devices and swapchains of the program's own (see its `present.c`).

### Generic textures and samplers

`koi_texture_create` and `koi_sampler_create` make Koi objects on the
current context's backend, through its high-level layer. A `koi_texture *`
is what generic texture parameters take (`koi_texture2d`,
`koi_storage_texture2d`, `koi_texture_cube`, ...), and a `koi_sampler` what
sampler parameters take; each launch and draw passes the backend's own
handle. Formats are Koi's (`koi_format`: `KOI_FORMAT_RGBA8_UNORM`, the
default, through the 8-, 16- and 32-bit color formats, `RGB10A2`,
`BGRA8` and the depth and stencil formats), as are filters, address modes
and comparisons:

```c
__compute__ koi_workgroup_size(8, 8, 1) void fill(__texture_format__(rgba8unorm) koi_storage_texture2d t) { ... }
__compute__ koi_workgroup_size(1, 1, 1) void blur(koi_texture2d src, koi_sampler s, float *out) { ... }

koi_texture *tex;
koi_sampler lin;
koi_texture_create(koi_texture_desc(.width = 256, .height = 256), &tex);   /* rgba8unorm, every usage */
koi_sampler_create(koi_sampler_desc(.min_filter = KOI_FILTER_LINEAR, .mag_filter = KOI_FILTER_LINEAR), &lin);
koi_texture_write(tex, 0, 0, pixels, 0);       /* level 0, layer 0, tightly packed rows */
koi_texture_write_extent(tex, 0, 0, koi_texture_extent(.x = 32, .y = 48, .width = 16, .height = 16),
                         tile, 0);              /* just a 16x16 tile (koi_texture_read_extent reads one) */
koi_launch(fill, koi_dim3_make(32, 32, 1), tex);
koi_launch(blur, koi_dim3_make(1, 1, 1), tex, lin, out);
koi_texture_clear(tex, &(koi_clear_value){{0, 0, 0, 1}});
koi_texture_read(tex, 0, 0, pixels, 0);
koi_texture_destroy(tex);
koi_sampler_destroy(lin);
```

What a backend can't make returns `KOI_ERROR_UNSUPPORTED` with the reason,
and `koi_format_supported(format)` checks first. WebGPU has every format
and dimension; Vulkan and Metal have 2D textures and 2D arrays for now;
OpenGL ES 3.0 has 2D, cube, 2D array and 3D textures in every format but
the `bgra` ones, depth and stencil formats as renderbuffers, no comparison
samplers, and reads back the unorm8, float (with `EXT_color_buffer_float`)
and integer formats at any level. OpenGL ES 2.0 has 2D and cube textures in
`rgba8unorm`, `r8unorm`, `r16float`, `rgba16float`, `r32float` and
`rgba32float` (the float formats with their extensions) and depth and
stencil renderbuffers, samples the base level only, has no comparison
samplers and reads back level 0 of `rgba8unorm` textures. The CPU runtime keeps textures in host memory, in
every dimension and in every format whose texels have a size of their own.

Kernels that run on the host (the CPU runtime's, and OpenGL ES's) take
`koi_texture`s and `koi_sampler`s like any other, and the texture functions
work there as on a GPU: loads, stores, sizes, and sampling with nearest or
linear filtering, every address mode, mip levels and comparisons (without
derivatives the level of detail is 0). Texels are read and written in the
texture's format. Out-of-range loads give 0 and out-of-range stores are
dropped. So one kernel can fill, say, an `rgba32uint` storage texture on
every backend. On OpenGL ES 3.0 and 2.0:

- A texture GL can't hold (a format GL lacks, such as `rgba32uint` on 2.0,
  or a 1D texture, or an array or 3D one on 2.0) is kept in host memory
  only. Kernels and copies
  use it; draws can't.
- A GL texture gets a copy in host memory when a kernel first uses it, or
  from the start with `KOI_TEXTURE_USAGE_STORAGE`; textures no kernel uses
  have none. Kernels' stores reach GL before its next draw (only the rows
  they changed), `koi_texture_read` reads the copy in any format, writes go
  to both, and a draw into the texture is read back before the next kernel
  uses it.
- OpenGL ES 2.0 reads back only `rgba8unorm` textures of one level (3.0:
  those it reads back, of one level). Another texture
  written or drawn to before any kernel used it can't get its copy: the
  launch returns `KOI_ERROR_UNSUPPORTED`, saying so. Make such textures with
  `KOI_TEXTURE_USAGE_STORAGE`.

Compressed formats (`KOI_FORMAT_BC1_RGBA_UNORM` to `BC7`, `ETC2_*` and
`EAC_*`, and `ASTC_<w>X<h>_UNORM` from 4x4 to 12x12, each with its `_SRGB`
form) are sampled textures: kernels and shaders load and sample them as any
float texture, and they are never draw targets, storage textures or
cleared. `koi_texture_create` takes them with usage `SAMPLED` (or 0), as
2D textures, 2D arrays and cubes, and `koi_format_supported` says whether
the device has them: WebGPU and Vulkan with the device's BC, ETC2 or ASTC
features, Metal BC on Macs and ETC2, EAC and ASTC on Apple GPUs, Direct3D
12 BC, OpenGL ES what its `GL_COMPRESSED_TEXTURE_FORMATS` lists (there
only draws sample them, and they aren't read back), the CPU runtime none.
`koi_format_block(format, &w, &h)` gives a block's bytes and size, and
`koi_format_size` a block's bytes. `koi_texture_write` and
`koi_texture_read` copy rows of blocks (`bytes_per_row` apart, 0 for packed,
each the level's width in blocks across, rounded up), and an extent starts
on a block's corner and is whole blocks or ends at the level's edge; WebGPU
and Direct3D 12 also need level 0's width and height to be whole blocks:

```c
koi_texture *t; /* 256x256 BC7, all its levels; data: each level's blocks, packed */
koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_BC7_RGBA_UNORM, .width = 256, .height = 256,
                                    .mip_levels = 9), &t);
for (unsigned l = 0; l < 9; ++l) koi_texture_write(t, l, 0, level_blocks[l], 0);
```

Wrapping a backend's compressed texture (`koi_texture_from_koim` and the
rest) gives its `koi_format`, so textures an engine loaded are sampled by
generic code where they are.

Native objects go both ways: `koi_texture_get_koiw` (`_koiv`, `_koim`,
`_koigles30`, `_koigles20`) gives the backend's texture of a `koi_texture`, and
`koi_texture_from_koiw` (and the rest) wraps a backend texture of the
current context for generic parameters without taking it over; likewise
`koi_sampler_get_*` and `koi_sampler_from_*`.

### Generic draws

`koi_draw(vs, fs, config, (vertex args), (fragment args))` draws on the
current context's backend through its raw draw. Its targets are
`koi_texture`s, and the rest of `koi_draw_config` uses Koi's enums:
primitives, culling, depth compare, stencil operations, blend factors and
operations, index formats. Zero fields take WebGPU's defaults (a triangle
list, no culling, depth `LESS`, blending off, every channel written, the
whole target as the viewport). `koi_draw_prepare` makes the pipeline
without drawing, and `koi_draw_depth_only(vs, config, (vertex args))` draws
without a fragment shader.

```c
koi_draw(vs, fs,
         koi_draw_config(.color = {{target, .clear = 1, .clear_color = {0, 0, 0, 1}, .blend = koi_blend_alpha}},
                         .depth = {depth, .clear = 1, .clear_depth = 1},
                         .indices = idx, .index_format = KOI_INDEX_UINT16, .index_count = 36,
                         .cull_mode = KOI_CULL_BACK),
         (verts, mvp), (tex, sampler));
```

Up to `KOI_MAX_COLOR_TARGETS` (8) color targets, each with a mip level,
layer, clear, resolve target, blend (`koi_blend_alpha`, `_additive`,
`_premultiplied`, or a `koi_blend` of your own) and write mask; one depth
and stencil target, which can be read-only; indexed, instanced and
indirect draws; stencil state per face; viewport and scissor. What a
backend can't do is `KOI_ERROR_UNSUPPORTED` with the reason: Vulkan draws
to level 0 and layer 0 of its targets and has no `NEVER` depth compare for
now; OpenGL ES 3.0 and 2.0 have no first instance or base vertex (also in indirect
records, which it reads on the host), resolve targets, or min and max blending, at most 4 targets
(`EXT_draw_buffers` on 2.0) and one blend state and write mask for all of them.
The CPU runtime has no draws. [`examples/basics/triangle.c`](../examples/basics/triangle.c)
draws a textured triangle on any backend.

A fragment shader can read its target's current value at its pixel with
`koi_color_attachment_read(i)` (`_u`, `_i` for integer formats) and write
the blended result itself, with blending off. Metal does it on Apple GPUs
(framebuffer fetch) and Vulkan with `VK_KHR_dynamic_rendering_local_read`
(input attachments, behind a by-region barrier Koi puts before each such
draw); `koi_limits.color_attachment_read` says whether the context can,
and elsewhere (WebGPU, OpenGL ES 2.0) such draws are
`KOI_ERROR_UNSUPPORTED`. Fragments of one draw that overlap a pixel read in
an undefined order unless `koi_limits.color_attachment_read_ordered` is
set (Apple GPUs; Vulkan with `VK_EXT_rasterization_order_attachment_access`).

```c
__fragment__ koi_f32_4 over(Varyings in) {
  koi_f32_4 dst = koi_color_attachment_read(0), src = in.color;
  return koi_f32_4_add(src, koi_f32_4_scale(dst, 1.0f - src.w));  /* premultiplied "over" */
}
```

Consecutive draws to the same targets share one render pass, so on tiled
GPUs the targets stay in tile memory between them, as long as the later
draw clears nothing and keeps the store actions, and no earlier draw in the
pass may write memory (a non-const pointer or writable storage texture
parameter). Any other command (a kernel launch, a copy or fill, a texture
read, write or clear, `koi_device_synchronize`, a submission) ends the pass;
draws into the program's own command buffer get a pass each. WebGPU keeps a
pass the same way.

A fragment shader can also keep a struct per pixel across the draws of a
pass: pixel-local storage, its second parameter (after the input), marked
`__pixel_local__`. It reads and writes the struct as it likes, with dynamic
indexing, and the draw passes `KOI_PIXEL_LOCAL` in its place:

```c
typedef struct State { koi_float16x4 stack[6]; unsigned depth; } State;
__fragment__ void push(Varyings in, __pixel_local__ State *s, koi_f32_4 v) {
  s->stack[s->depth++] = koi_float16x4_pack(v);
}
__fragment__ koi_f32_4 resolve(Varyings in, __pixel_local__ State *s) { ... }

koi_draw(vs, push, koi_draw_config(.color = {{target}}, ...), (...), (KOI_PIXEL_LOCAL, color));
```

The struct holds 32-bit scalars and vectors, packed formats
(`koi_float16x4`, ...), and structs and fixed arrays of them. It is
undefined when a pass starts and discarded when it ends, never stored;
draws whose shaders take one of the same size share the pass under the
usual rules, and a draw that takes none or another size ends it. Writes to
it aren't memory writes, and draws see what earlier ones wrote, ordered as
`koi_color_attachment_read` is. `koi_limits.pixel_local` says whether the
context has it: Metal on Apple GPUs (an explicit imageblock; the struct and
color targets share 64 bytes per sample) and Vulkan with
`VK_KHR_dynamic_rendering_local_read` (16-byte `rgba32ui` attachments after
the color targets, lazily allocated where the device can, up to 112 bytes);
`koi_limits.max_pixel_local_bytes` is the largest struct. Elsewhere, and
for larger structs, the draw is `KOI_ERROR_UNSUPPORTED`.

A fragment shader's pointer marked `__pixel_private__` promises that what
it writes there is read only by later draws' fragments at the same pixel in
the pass, or after it; those writes don't end the pass. Metal puts the
pointer in raster order group 0 (overlapping fragments access it in draw
order); Vulkan puts a by-region barrier before the pass's next draw;
WebGPU and OpenGL ES 2.0 end the pass as for other writes.

Transient textures (`KOI_TEXTURE_USAGE_RENDER_TARGET |
KOI_TEXTURE_USAGE_TRANSIENT`) are targets that live only within a pass:
cleared or undefined when it starts and never stored, read back with
`koi_color_attachment_read` by later draws in it. They take no memory on
Apple GPUs (memoryless) and on Vulkan devices with lazily allocated memory
(`koi_limits.transient_textures`), and are ordinary discarded targets
elsewhere. Sampling, storage, copies, clears and reads of them fail with
`KOI_ERROR_INVALID_VALUE`.

Code that must differ per backend tests `__KOI_BACKEND_WEBGPU__`,
`__KOI_BACKEND_VULKAN__`, `__KOI_BACKEND_METAL__`, `__KOI_BACKEND_GLES20__`
or `__KOI_BACKEND_CPU__`
(host code and CPU kernels: `koi.h` defines it in host code unless
`KOI_NO_CPU` is defined, which `koicc` does when `--koi-backends` leaves
`cpu` out). A backend named in `--koi-backends` must
translate every kernel, or compilation fails. A default backend is lenient:
on Vulkan, Metal or OpenGL ES 2.0, a kernel or shader it
can't translate (inline WGSL without an `#ifdef`, say) is left out, and
launching it, or `koi_kernel_supported`, returns `KOI_ERROR_UNSUPPORTED`
with the reason and source location.

On Vulkan a device pointer is the allocation's buffer device address, so
device code can store pointers in memory, compare and subtract them, test
them for NULL, and use `long long`, `double`, and byte and 16-bit stores; a
list built by the host is walked by a kernel without arena declarations.
`__koiv_` code may also use acquire, release and seq_cst atomics and
`atomic_thread_fence`, as fences under the Vulkan memory model (seq_cst is
acquire-release there; the device needs `vulkanMemoryModel`).

Metal works the same way: a device pointer is the buffer's GPU address,
and device code can store, compare and subtract pointers and use
`long long` and byte stores, but not `double` (Metal has none). Memory is
shared with the host, so copies are one `memcpy` once the GPU is idle and
`koi_host_acquire` returns the memory in place (at its host address, which
on Metal differs from the device pointer). 64-bit atomics are min and max
only (Apple8, M2, and later); acquire and release atomics and fences need
macOS 15. `koim_get_buffer` gives the `id<MTLBuffer>` behind a pointer;
Metal handles are `void *` in the C API.
Graphics on Metal follow Vulkan's two layers. The raw layer takes Metal's
objects as `void *`: `koim_draw` attachments are `id<MTLTexture>`s with
Metal's load and store actions, clear values, resolve and blend state; texture
and sampler parameters of `__koim_` shaders and kernels (`koim_texture2d`,
`koim_sampler`, ...) take an `id<MTLTexture>` and an `id<MTLSamplerState>`;
and `koim_set_command_buffer` and `koim_set_render_encoder` make Koi record
into the program's command buffer and render encoder, which the program ends
and commits. The high-level layer is `koim_texture` (create, write, read,
clear) and `koim_sampler_create`:

```c
koim_texture rt;
koim_texture_create(koim_texture_desc(.format = MTLPixelFormatRGBA8Unorm, .width = 256, .height = 256), &rt);
koim_draw(vs_main, fs_main, koim_draw_config(.color = {{rt.texture, .blend = koim_blend_alpha}}, .vertex_count = 3),
          (vertices), (tex.texture, sampler));     /* __koim_fragment__ fs_main(..., koim_texture2d t, koim_sampler s) */
koim_texture_read(&rt, 0, 0, pixels, 0);
```

Generic shaders draw on Metal too (with `koi_texture_from_koim` and
`koi_sampler_from_koim`), and `koim_msl("...")` is inline MSL for Metal code.
Each shader is its own Metal library; render pipelines and depth-stencil
states are cached by their state. `koim_draw_config` also has depth, stencil,
several targets, blend constants, viewports, scissors and indirect draws.
Zero means Metal's usual default (load, store, less, triangles, every
channel), and `KOIM_DONT_CARE`, `KOIM_NEVER` and the like name the values
that are zero in Metal. Textures are `MTLStorageModePrivate`, written and
read through staging buffers.
Kernels are SPIR-V, compiled when `koicc` links (see "Using koicc");
Vulkan's pipeline cache is kept in `~/.cache/koi`. Vulkan 1.3 with buffer
device addresses, timeline semaphores, 8/16/64-bit integers and scalar
block layout is required.

Graphics on Vulkan come in the same two layers. The raw layer is Vulkan's
own objects: `koiv_draw` takes `VkImageView` attachments with their format,
layout, load and store ops, clear value, resolve and blend state; texture and
sampler parameters of `__koiv_` shaders and kernels (`koiv_texture2d`,
`koiv_sampler`, ...) take a `VkImageView` and a `VkSampler`; and
`koiv_set_command_buffer` and `koiv_set_rendering` make Koi record into the
program's command buffer and dynamic rendering instance, which the program
submits (`koiv_queue_submit` shares Koi's queue). The high-level layer is
`koiv_texture` (create, write, read, clear) and `koiv_sampler_create`,
whose views need no format or extent in a draw:

```c
koiv_texture rt;
koiv_texture_create(koiv_texture_desc(.format = VK_FORMAT_R8G8B8A8_UNORM, .width = 256, .height = 256), &rt);
koiv_texture_clear(&rt, NULL);
koiv_draw(vs_main, fs_main, koiv_draw_config(.color = {{rt.view, .blend = koiv_blend_alpha}}, .vertex_count = 3),
          (vertices), (tex.view, sampler));        /* __koiv_fragment__ fs_main(..., koiv_texture2d t, koiv_sampler s) */
koiv_texture_read(&rt, 0, 0, pixels, 0);
```

Generic shaders (`__fragment__` with `koi_texture2d`) draw on Vulkan too,
given generic textures and samplers (`koi_texture_from_koiv` wraps a
`koiv_texture`).
`koiv_glsl("...")` is inline GLSL for Vulkan code, as `koiw_wgsl` is WGSL
for WebGPU code. Clip space is y-up and front faces are counter-clockwise,
as on WebGPU. Koi's images stay in `VK_IMAGE_LAYOUT_GENERAL`; descriptors
are pushed (`VK_KHR_push_descriptor`), and arguments go in push constants,
or in an argument block in memory when a kernel's or shader's take more than
its 128 bytes. `koiv_draw_config` also has stencil state, blend constants and
indirect draws (`.indirect`, `.draw_count`).

Vulkan also has tessellation and geometry shaders. Each takes the previous
stage's output as an array, its first parameter:

```c
__koiv_geometry__ koiv_geometry_output(triangle_strip, 4)
void sprite(const Varyings in[1], float half) {          /* a point in, a square out */
  for (int i = 0; i < 4; ++i) {
    Varyings o = in[0];
    o.pos.x += (i & 1) ? half : -half;
    o.pos.y += (i & 2) ? half : -half;
    koiv_emit_vertex(o);
  }
}
koiv_draw_geometry(vs_main, sprite, Varyings, fs_main,
                   koiv_draw_config(.color = {{rt.view}}, .vertex_count = n, .topology = KOIV_TOPOLOGY_POINT_LIST),
                   (points), (0.05f), ());
```

`__koiv_tess_control__` shaders return their control point and set the
patch's levels with `koiv_set_tess_levels`; `__koiv_tess_eval__` shaders
place each vertex from `koiv_tess_coord`. They draw with `koiv_draw_tess`,
or `koiv_draw_tess_geometry` with a geometry shader too.

Mesh shading (`VK_EXT_mesh_shader`) works the same way. A `__koiv_mesh__`
shader runs in workgroups, as a kernel does, and its first parameters are
the vertex and index arrays its workgroup fills:

```c
__koiv_mesh__ koi_workgroup_size(4, 1, 1) koiv_mesh_output(4, 2)
void quad(Varyings *verts, koi_u32_3 *tris, const koi_f32_4 *corners) {
  unsigned i = koi_local_index;
  koiv_set_mesh_outputs(4, 2);
  verts[i].pos = corners[koi_workgroup_id.x * 4 + i];
  if (i < 2) tris[i] = i == 0 ? koi_u32_3_make(0, 1, 2) : koi_u32_3_make(2, 1, 3);
}
koiv_draw_mesh(quad, Varyings, fs_main, ((koi_dim3){n, 1, 1}), koiv_draw_config(.color = {{rt.view}}), (corners), ());
```

A `__koiv_task__` shader fills a payload (its first parameter, the mesh
shader's `__koiv_payload__` one) and chooses the mesh grid with
`koiv_emit_mesh_tasks`; `koiv_draw_mesh_tasks` draws the pair. With
`.indirect` in the config, the grids come from device memory instead
(`.draw_count` records of three `uint32_t`), on Metal too.

Cooperative matrices (`VK_KHR_cooperative_matrix`) are types such as
`koiv_coopmat_f16_16x16_a`, which a subgroup holds together and multiplies
on the GPU's matrix units:

```c
__koiv_compute__ koi_workgroup_size(32, 1, 1)
void tile(const koi_f16 *a, const koi_f16 *b, float *c) {
  koiv_coopmat_f16_16x16_a ma;
  koiv_coopmat_f16_16x16_b mb;
  koiv_coopmat_f32_16x16_acc mc;
  koiv_coopmat_load(ma, a, 16, KOIV_COOPMAT_ROW_MAJOR);
  koiv_coopmat_load(mb, b, 16, KOIV_COOPMAT_ROW_MAJOR);
  koiv_coopmat_fill(mc, 0.0f);
  koiv_coopmat_mul_add(mc, ma, mb, mc);
  koiv_coopmat_store(mc, c, 16, KOIV_COOPMAT_ROW_MAJOR);
}
```

Devices support only a few shapes (16x16x16 and others on NVIDIA, 8x8x8 on
lavapipe): `koiv_coopmat_shapes` lists them, and a kernel multiplying a
shape the device lacks fails its launch with `KOI_ERROR_UNSUPPORTED`.

Metal has the same kinds of features under its own names. `__koim_mesh__`
and `__koim_object__` shaders work as Vulkan's mesh and task shaders
(`koim_mesh_output`, `koim_set_mesh_outputs`, `koim_emit_mesh_tasks`,
`__koim_payload__`), drawn with `koim_draw_mesh` and
`koim_draw_mesh_objects`; a mesh has at most 256 vertices and 512
primitives. SIMD-group matrices are 8x8 (`koim_simdgroup_matrix_f32_8x8`,
`_f16_8x8`) with `koim_simdgroup_matrix_fill`, `_load`, `_store` and
`_mul_add`, as above. Tile memory is Apple GPUs' own: a fragment shader
reads its targets with `koim_color_attachment_read(i)` (blending of its
own), and a `__koim_tile__` shader runs once per pixel of each tile inside a
render pass, reading and writing the targets in tile memory and sharing
`__workgroup__` memory across the tile:

```c
__koim_tile__ koi_workgroup_size(16, 16, 1)   /* the tile size: 16x16, 32x16 or 32x32 */
void darken(float k) {
  koi_f32_4 c = koim_color_attachment_read(0);
  koim_color_attachment_write(0, koi_f32_4_make(c.x * k, c.y * k, c.z * k, c.w));
}
koim_dispatch_tile(darken, koim_draw_config(.color = {{rt.texture}}), (0.5f));
```

In a pass of Koi's own, the targets are loaded and stored around the tile
shader; in the program's render encoder (`koim_set_render_encoder`) the
draws and the tile shader share tile memory, as the hardware intends.

### GPU timestamps

`koi_profile_begin(capacity)` starts recording when the GPU ran each launch,
draw, copy, fill and clear; `koi_profile_end(records, &count)` waits for the
work and returns `koi_profile_record`s (name, kind, start and end in
nanoseconds after the first) in submission order, and
`koi_timestamp_mark(label)` adds a timestamp after the work before it.

```c
koi_profile_begin(256);
koi_launch(flatten, grid, ...);
koi_draw(strip_vs, strip_fs, ...);
koi_profile_record rec[256];
uint32_t n = 256;
koi_profile_end(rec, &n);
for (uint32_t i = 0; i < n; ++i)
  printf("%-40s %8.3f ms\n", rec[i].name, (rec[i].end_ns - rec[i].start_ns) / 1e6);
```

Launches are named after their kernels (`"flatten"`), draws after their
shaders (`"strip_vs+strip_fs"`), and other commands by what they do
(`"copy"`, `"upload"`, `"download"`, `"fill"`, `"texture write"`,
`"texture read"`, `"clear"`). More commands than `capacity` return the
first `capacity` records and `KOI_ERROR_OUT_OF_MEMORY`.

How finely the GPU is timed is `koi_limits.timestamps`:

| | `timestamps` | records |
|---|---|---|
| Vulkan | 2 | every command, each draw in a render pass too (`vkCmdWriteTimestamp` between Koi's barriers) |
| Metal, Apple GPUs | 1 | each launch, copy and fill (in an encoder of its own while profiling); a render pass is one `KOI_PROFILE_PASS` record named after its draws (`"vs+fs; vs2+fs2"`); clears are not timed |
| Metal, Intel and AMD GPUs | 2 | every launch, draw and copy (samples at dispatch, draw and blit boundaries) |
| WebGPU | 1 | each launch (in a compute pass of its own while profiling), and render passes as on Apple GPUs; copies, fills and clears are not timed |
| CPU, OpenGL ES 2.0 | 0 | none: `koi_profile_begin` returns `KOI_ERROR_UNSUPPORTED` |

Draws in one Vulkan render pass are timed one after another inside it, so
on tile-based GPUs their times are approximate. Profiling's own cost is a
pair of timestamps per command, and on Metal and WebGPU a compute pass per
launch where launches would have shared one. Dawn's rounding of
timestamps is turned off; browsers keep theirs. WebGPU and Metal
hold at most 2048 records per profile.

### Debug labels and captures

Koi names what it makes so that GPU tools (Xcode's Metal debugger and
Instruments, RenderDoc, the validation layers, browser devtools) show your
kernels and shaders rather than anonymous objects:

- Pipelines and shader modules are always named after their kernel
  (`"flatten"`) or shaders (`"strip_vs/strip_fs"`). On Metal the entry
  point is the kernel's name too, unless that name can't be an MSL
  function's (a keyword, or a name used elsewhere in the generated MSL),
  when it stays `koi_main`.
- With `KOI_DEBUG_LABELS=1` every command is a debug group of its own, so
  each launch, draw and copy is visible by name in a capture's timeline,
  even launches that share an encoder. Launches carry their kernel's name,
  draws their shaders' (`"vs+fs"`), and copies say what they do
  (`"upload"`, `"download"`, `"copy"`, `"fill"`, `"texture write"`,
  `"texture read"`, `"clear"`). It is off by default because it costs a
  little per command.

```c
koi_set_label(positions, "particle positions");   /* a device allocation */
koi_texture_create(koi_texture_desc(.width = 512, .height = 512, .label = "albedo"), &tex);
koi_texture_set_label(tex, "albedo (mip 0)");

koi_push_debug_group("simulate");                  /* groups nest, up to 64 */
koi_launch(integrate, grid, positions, velocities, dt);
koi_launch(collide, grid, positions);
koi_pop_debug_group();
```

The program's debug groups cover everything recorded while they are open,
across submits and waits: each new command buffer or encoder starts
inside the groups that are open, and ends them before it is submitted.

`koi_capture_begin(path)` and `koi_capture_end()` capture the GPU work
between them:

| | capture |
|---|---|
| Metal | `MTLCaptureManager`: with a path, a `.gputrace` document (set `MTL_CAPTURE_ENABLED=1` when not running under Xcode); with `NULL`, into Xcode's GPU tools |
| Vulkan, OpenGL ES 2.0, WebGPU on Dawn's Vulkan | RenderDoc's in-application API, when the program runs under RenderDoc (`path` is its capture file template) |
| otherwise | `KOI_ERROR_UNSUPPORTED` |

Labels reach every backend Koi drives: Vulkan through `VK_EXT_debug_utils`
on instances Koi creates (not on the program's own, `koiv_context_create`),
OpenGL ES 2.0 through `GL_KHR_debug` where the driver has it, Metal and
WebGPU always. On wgpu-native a buffer or texture can't be renamed once
made: there `koi_set_label` does nothing, and `koi_texture_set_label` only
changes what `koi_texture_get_desc` returns (a `koi_texture_desc` label
still names the texture).

### OpenGL ES 2.0

OpenGL ES 2.0 and WebGL 1 are opt-in (`--koi-backends=default,gles20`):
programs that don't name them get no GLSL ES 1.00, and OpenGL ES 3.0 is
the default GL backend (below).

An OpenGL ES 2.0 context (`koigles20_init`, or `KOI_BACKEND=gles20`) is the
CPU runtime plus OpenGL ES 2.0 for graphics: kernels run on the CPU (with
`koi_texture`s through a copy in host memory, see above), device memory is
host memory, and `koigles20_draw` draws with GLES. EGL and GLES are
loaded at run time (`libEGL.so.1` and `libGLESv2.so.2`; ANGLE's dylibs from
`KOI_ANGLE_DIR` on macOS, which `tools/fetch-deps.sh angle` fetches from
Chrome for Testing), so nothing new is linked. On the web it is WebGL 1
through Emscripten. `koigles20_init` wraps the program's current EGL context
(its window; on the web, its current WebGL context), or makes a headless one
when none is current: on the GPU's EGL device, or Mesa's software one
(llvmpipe) with `KOI_ADAPTER=cpu`; on the web, WebGL 1 on a hidden canvas.
[`examples/gles/window.c`](../examples/gles/window.c) opens an X11 window with
an EGL context and draws into it each frame (Xlib and EGL loaded with
`dlopen`, so it needs neither's headers). Each allocation a draw reads gets a GL buffer or a
float data texture the first time; launches and copies that write it mark
it, and the next draw uploads it again.

Shaders are compiled to GLSL ES 1.00, which is strict: no unsigned integers
(`unsigned` becomes `int`), no bitwise operators, `while`, `do` or `switch`,
`for` loops with constant bounds only, and arrays indexed by constants and
loop indices only. A shader that needs more is left out (the default
backend is lenient) and its draw fails with `KOI_ERROR_UNSUPPORTED` and the
reason; `#ifdef __KOI_BACKEND_GLES20__` gives it a version of its own.
Parameters map as follows: by-value parameters, and pointers read at
constant indices, are uniforms set at each draw; pointers read at other
indices (`pts[koi_vertex_index]`) are RGBA32F data textures
(`OES_texture_float`, or OpenGL ES 3); `__vertex__` and `__instance__`
records are attributes (instancing needs `ANGLE_instanced_arrays`,
`EXT_instanced_arrays` or OpenGL ES 3); textures are `sampler2D` and
`samplerCube`, with the state of the sampler each is sampled with set on the
texture. `koi_vertex_index` and `koi_instance_index` are hidden float
attributes (exact up to 2^24).

```c
koigles20_texture rt;
koigles20_texture_create(koigles20_texture_desc(.width = 256, .height = 256), &rt);   /* GL_RGBA, GL_UNSIGNED_BYTE */
koi_launch(make_vertices, koi_dim3_make(1, 1, 1), verts);                             /* on the CPU */
koigles20_draw(vs_main, fs_main,
               koigles20_draw_config(.color = {{rt.texture, .clear = 1}}, .vertex_count = 3,
                                     .blend = koigles20_blend_alpha),
               (verts), (tex, sampler));       /* a koi_texture * and a koi_sampler */
koigles20_texture_read(&rt, 0, pixels);
```

The raw layer takes GL names: color targets are texture names (with a level
and cube face), the depth and stencil target a renderbuffer, and texture
parameters of `__koigles20_` shaders (`koigles20_texture2d`,
`koigles20_texture_cube`) take `koigles20_texture_name(name)`. A draw
without targets draws to the program's current framebuffer (its window when
that is framebuffer 0), which `.color = {{.clear = 1, .clear_color = ...}}`
clears. The high-level layer is `koigles20_texture` (2D,
cube, and depth and stencil renderbuffers; create, write, read, clear) and
`koigles20_sampler_create`. `koigles20_draw_config` has depth, stencil,
blending (one state for every target), several targets (`EXT_draw_buffers`),
viewports, scissors and culling, in WebGPU's conventions: rows and
viewports from the top left, depth from 0 to 1, and front faces as on the
screen, though render targets are drawn upside down so that their row 0 is
the top. GL errors are only checked with `KOI_DEBUG` (reads clear errors
earlier calls left, so they report their own), and `KOI_GL_DEBUG=1` prints
the driver's own messages (KHR_debug) at the call that causes them. There
are no compute
shaders, 3D, array, multisampled or storage textures. Indirect draws
(`.indirect`, `.draw_count`) read their records on the host as the draw is
issued.

### OpenGL ES 3.0 shaders

An OpenGL ES 3.0 context (`koigles30_init`, or `KOI_BACKEND=gles30`) works
like OpenGL ES 2.0's: kernels run on the CPU, device memory is host memory
uploaded when a draw uses it, and draws use GL. Its kernels are the CPU
backend's code, so a program that launches kernels on it lists `cpu` too
(`--koi-backends=gles30,cpu`: with `gles30` alone they aren't compiled for
the host, and the link fails on their `__koi_stub_` symbols). It runs on the system's EGL
and GLES on Linux, ANGLE on macOS, and WebGL 2 on the web, and it is in
koicc's defaults. Shaders are compiled to GLSL ES 3.00, which takes much
more device code than GLSL ES 1.00:

- `unsigned` is `uint`, with `%`, bitwise operators and shifts; `while`,
  `do`, `switch` and general `for` loops; local arrays indexed by anything.
- Pointers a shader indexes (`cmds[i]`) are `RGBA32UI` data textures of the
  allocation's 32-bit words, read with `texelFetch` and bit-cast: floats,
  integers and packed data are exact, and structs keep the host's layout
  (elements of one or two words share texels; larger ones start one each).
  By-value parameters and pointers read at constant indices are uniforms.
  Device functions may index the pointers a shader passes them: each call
  with them gets its own copy of the function, which reads them as the
  shader does.
- The packed formats (`koi_unorm8x4`, `koi_float16x4`, ...) are their words
  (`uint`, `uvec2`), with their pack and unpack functions (on desktop
  OpenGL, from `ARB_shading_language_packing` or Koi's own).
- `__vertex__` records take every vertex format but `unorm8x4_bgra`,
  integer ones too (`glVertexAttribIPointer`); instancing is built in.
- Varyings are `in` and `out`; integer ones must be `__flat__`
  (`__linear__` and `__sample__` interpolation aren't available).
  Fragment outputs may be integers, for integer targets, up to the
  context's draw buffers (4 or more).
- Textures are 2D, cube, 2D array and 3D, float and integer (`koi_utexture2d`
  and so on), sampled, loaded (`texelFetch`) and sized; depth textures are
  sampled as floats. OpenGL ES binds 2D textures and 2D arrays to their own
  shader types: a 2D texture given to a `koi_texture2d_array` parameter
  (or an array to a 2D one) is copied, at each draw, into one of that kind
  (layer 0); make it a `KOI_TEXTURE_2D_ARRAY`, a 2D array even with one
  layer, to bind it as it is. `koi_vertex_index` and `koi_instance_index`
  are `gl_VertexID` and `gl_InstanceID`.
- Not available: compute shaders (kernels run on the CPU), writes through
  pointers, storage, multisampled, 1D and cube array textures, and comparison
  samplers.

```c
__host__ __device__ static unsigned step(unsigned v, unsigned w, unsigned x, unsigned y) {
  unsigned x0 = (w >> 4) & 63u, y0 = (w >> 10) & 63u, x1 = (w >> 16) & 63u, y1 = (w >> 22) & 63u;
  if (x < x0 || x > x1 || y < y0 || y > y1) return v;
  switch (w & 15u) {
  case 0: v ^= w; break;
  case 1: v = (v << 3) | (v >> 29); break;
  default: v = ~v;
  }
  return v * 16777619u;
}
__fragment__ Pixel words_fs(Out in, const unsigned *cmds, unsigned n) {   /* cmds: words */
  Pixel p = {0x811c9dc5u};
  for (unsigned i = 0; i < n; ++i) p.v = step(p.v, cmds[i], (unsigned)koi_frag_coord.x, (unsigned)koi_frag_coord.y);
  return p;                                                                /* an r32uint target */
}
```

`examples/basics/words.c` draws the same image on Vulkan, WebGPU and
OpenGL ES 3.0 (WebGL 2 in the browser too), and the host checks every pixel
with the same `step`.

The `koigles30_` API is `koigles20_`'s (its functions and types under both
names); on these contexts `koigles20_texture_create` also takes OpenGL ES
3.0's sized formats (`GL_R32UI`, `GL_RGBA16F`, ...), `.layers` for 2D
arrays and `.depth` for 3D textures, and reads and clears integer and float
targets. `__koigles30_` shaders take raw GL texture names
(`koigles30_texture2d`, `koigles30_texture2d_array`, ...). Code compiled
only for `gles20` doesn't run on an OpenGL ES 3.0 context: a program that
wants both compiles for both.

**In a program's own GL context.** `koigles30_init(get_proc, &ctx)` with
the program's GL loader (`glfwGetProcAddress`, `SDL_GL_GetProcAddress`,
`eglGetProcAddress`) wraps the context current on the thread, loading GL
through the loader and no EGL: OpenGL ES 3.0, WebGL 2, or desktop OpenGL
3.3 core and later, whose shaders get `#version 330 core`. A draw goes into
the program's current framebuffer, a framebuffer it names
(`koigles30_draw_config(.framebuffer = fbo, .viewport = ...)`), or Koi's
textures. GL state is shared with the program, so `koigles20_draw_config`
lists what a draw changes; `.restore_state = 1` puts it back (at the cost
of reading it first), and without it a draw leaves vertex array 0 and no
buffers bound and the framebuffer binding as it was. Programs that cache GL
state (Raylib's `rlgl`) reset their cache after Koi's draws, or restore.
For a frame of Koi's work (many generic `koi_draw`s, uploads, reads),
`koigles30_state_save(&st)` before it and `koigles30_state_restore(&st)`
after put back `restore_state`'s list for every texture unit up to 32,
with the read framebuffer and renderbuffer bindings and the pack
alignment, once (`koigles30_state` is opaque, on the stack). The filter
and wrap parameters Koi's draws give the textures they sample aren't in
it: they are the textures' own.

```c
koi_context *kc;
koigles30_init(glfwGetProcAddress, &kc);   /* the window's context, current */
koigles30_draw(vs, fs, koigles30_draw_config(.framebuffer = fbo, .viewport = {0, 0, w, h},
                                             .vertex_count = 3, .restore_state = 1),
               (), (cmds, n));
```

## Runtime shader hooks

A program can let its users plug their own shader code into its kernels and
shaders at run time. A hook point is a device function marked `__hook__`;
its body is the default, and a hook, compiled at run time from Koi C source,
replaces it ([examples/basics/hooks.c](../examples/basics/hooks.c)):

```c
/* Two texture slots the user's code may sample, and 256 bytes of uniforms. */
__hook__ koi_hook_textures(albedo, detail) koi_hook_uniforms(256)
koi_f32_4 surface(koi_f32_2 uv, koi_f32_4 base) {
  return base;
}

__fragment__ koi_f32_4 fs(Varyings in, koi_texture2d tex, koi_sampler s) {
  return surface(in.uv, koi_mul(koi_texture2d_sample(tex, s, in.uv), in.color));
}
```

The user's code defines the same function, with its own uniforms and
helpers:

```c
koi_hook_uniform float strength;

koi_f32_4 surface(koi_f32_2 uv, koi_f32_4 base) {
  koi_f32_4 d = koi_hook_sample(detail, koi_scale(uv, 8.0f));
  return koi_lerp(base, koi_mul(base, d), strength);
}
```

```c
koi_hook *h;
koi_hook_error err;
if (koi_hook_create(surface, user_src, &h, &err) != KOI_SUCCESS)
  fprintf(stderr, "surface.koi:%d:%d: %s\n", err.line, err.column, err.message);
koi_hook_set_f32(h, "strength", 0.5f);            /* never recompiles */
koi_hook_set_texture(h, "detail", noise, sampler); /* only the declared slots */
koi_hook_bind(surface, h);    /* later launches and draws that reach surface */
koi_hook_bind(surface, NULL); /* the default again */
```

- **Hooks need `KOI_HOOKS`** where the runtime is built (`koicc -DKOI_HOOKS`
  when linking, or defined where `koi.h`'s implementation is compiled). It
  adds Koi's hook compiler, about 100 KB of code. Without it, hook points
  run their defaults and `koi_hook_create` returns
  `KOI_ERROR_UNSUPPORTED`.
- **Hook points** take and return `int`, `unsigned`, `float`, Koi's 32-bit
  vectors and its square float matrices. A kernel or shader must reach the
  hook point from its own file. Attributes: `koi_hook_textures(names...)`
  (up to 8 slots), `koi_hook_uniforms(bytes)` (up to 1024; 0 by default)
  and `koi_hook_children(points...)`: hook points whose hooks the program
  binds into this one's (`koi_hook_set_child`), and which user code calls.
  `koi_hook_buffers(names...)` (up to 8 slots) names buffer slots: device
  memory the program binds per hook (`koi_hook_set_buffer(h, "params",
  ptr, bytes)`, rebinding never recompiles), for what uniforms can't hold,
  such as one set of parameters per draw found by an index.
- **The hook language** is Koi C: uniforms (`koi_hook_uniform`), helper
  functions, `if`, `for` loops with constant bounds (iterations capped:
  `koi_hook_set_loop_cap`, 4096 by default), arithmetic on scalars, Koi's
  vector, matrix and swizzle functions, `<math.h>`'s float functions,
  `koi_hook_sample(slot, uv)` (fragment shaders) and
  `koi_hook_sample_level(slot, uv, lod)`, and on buffer slots, which are
  32-bit words: `koi_hook_load(slot, i)` (word `i` as a float),
  `koi_hook_load_i32`, `_u32` and `_f32_4` (words `4i` to `4i + 3`), the
  same `koi_hook_store`s, and `koi_hook_length(slot)`. A load past the end
  gives 0 and a store past it does nothing. Stores are statements in the
  hook function and in void helpers, not ordered between invocations, with
  no atomics; vertex, tessellation and geometry shaders and OpenGL ES
  shaders don't store (`KOI_ERROR_UNSUPPORTED`; on OpenGL ES a slot is read
  from a data texture), and on OpenGL ES 2.0 words are floats. Integers
  have C's bitwise operators, `& | ^ ~ << >>` and `&= |= ^= <<= >>=`, with
  C's precedence (`(i & 1) == 0` needs its parentheses); `>>` is arithmetic
  on `int` and logical on `unsigned`, and shifting by 32 or more isn't
  defined. OpenGL ES 2.0 shaders lack them, so Koi uses float arithmetic
  there, exact for magnitudes below 2^24 (and slower). No pointers, arrays,
  structs or recursion. Uniforms are floats; an `int` uniform
  holds a float value. A hook compiles on the host too, as plain C with
  `koi.h`, to test it.
- **Binding**: `koi_hook_bind(point, hook)` on the current context, or for
  one call: `koi_launch_hooks(kernel, groups, hooks, args...)` and
  `koi_draw_config`'s `.hooks`, NULL-terminated arrays of hooks.
- **How it runs**: WebGPU, Metal and OpenGL ES shaders get the hook
  translated to WGSL, MSL and GLSL ES (3.00 or 1.00) in place of the
  default. On Vulkan Koi writes the hook's SPIR-V into the module koicc
  prepared. The CPU backend (and OpenGL ES's kernels) run hooks in an interpreter, about
  5 times slower than compiled code. A kernel or shader with a new hook is
  built the first time it runs with it (milliseconds; `koi_hook_prepare`
  builds it ahead). Setting a uniform, a texture or a buffer never
  rebuilds.
- **Hook lists**: a hook point marked `koi_hook_many(sel)`, `sel` one of
  its `int` or `unsigned` parameters, runs one of a list of hooks per call:

  ```c
  __hook__ koi_hook_many(which) koi_hook_buffers(params) koi_hook_uniforms(64)
  koi_f32_4 shade(unsigned which, koi_f32_2 p, int at) { return koi_f32_4_splat(0.0f); }
  ```

  The selector stays in the signature (each hook defines the same
  function). `koi_hook_bind_many(shade, hooks, n)` binds a list on the
  context; `koi_hook_list_create(shade, hooks, n, &list)` makes a list hook
  that goes wherever a hook goes (`koi_hook_bind`, a launch's or draw's
  hooks, `koi_hook_prepare`). A call with `which == i` runs `hooks[i]`;
  out of range, or with no hooks, the default body. Up to
  `KOI_HOOK_LIST_MAX` (256) hooks, and a list counts as one of the 32 hook
  points a context binds. Kernels and shaders are built once per list,
  known by its hooks in order: binding a list seen before builds nothing,
  another order builds anew. Each hook keeps its own uniforms
  (`koi_hook_uniforms` bytes per hook, in a buffer Koi fills when they
  change, which can't happen inside the program's own render pass; that
  buffer takes the eighth buffer slot). The list's hooks share each buffer
  slot's binding (one hook binds it, or all bind the same memory). Texture
  slots and children aren't supported on such a point yet.
- **Per-call params**: a hook point marked `koi_hook_params(slot, at)`,
  `slot` one of its buffer slots and `at` one of its `int` or `unsigned`
  parameters, lets hooks declare named, read-only params at file scope:

  ```c
  __hook__ koi_hook_buffers(args) koi_hook_params(args, at)
  koi_f32_4 brush(koi_f32_2 p, int at) { return koi_f32_4_splat(0.0f); }

  // a hook
  koi_hook_param float width = 10.0f;
  koi_hook_param koi_f32_2 offset;
  koi_hook_param koi_f32_4 tint = koi_f32_4_make(1.0f, 0.5f, 0.0f, 1.0f);
  ```

  Each is a `float`, `koi_f32_2`, `koi_f32_3` or `koi_f32_4`, laid out in
  order as float words with no padding (`width` at 0, `offset` at 1 and 2,
  `tint` at 3 to 6). Component `c` of a param at offset `k` reads
  `koi_hook_load(slot, at + k + c)`, so each call reads its own block,
  wherever the program puts it in the slot; the hook function and its
  helpers read them alike. The host writes the words: Koi doesn't. It
  reports each param, with its default (constant numbers, negated or not,
  or `koi_f32_N_make` or `{...}` of them; zeros if none), without a
  context. (Compiling a hook as plain C, write a vector's default as
  `{...}`: C wants a constant.)

  ```c
  for (unsigned i = 0; i < koi_hook_param_count(hook); ++i) {
    koi_hook_param_info p;
    koi_hook_param_get(hook, i, &p); // p.name, p.type, p.offset, p.components, p.defaults
  }
  unsigned words = koi_hook_param_words(hook); // the block's size
  ```

  Assigning a param, a default that isn't constant, or a param on a point
  without `koi_hook_params` fails to compile, with the place. Params share
  one namespace with uniforms, slots, children and functions. Raw
  `koi_hook_load` of the slot still works, and in a hook list each hook has
  its own params, or none.

## WebAssembly

```sh
KOI_HOSTCC=emcc koicc -O2 saxpy.c -o saxpy.js
```

`koicc` links emdawnwebgpu (`--use-port=emdawnwebgpu`) and enables JSPI so
the blocking calls (`koi_memcpy` to the host, `koi_device_synchronize`)
work. Pass `-sASYNCIFY` to use Asyncify instead: it works in more places but
makes the program about 50% larger. `koicc` then reserves 64 KiB for the
stack Asyncify saves at a blocking call, instead of Emscripten's 4 KiB
(which traps with `unreachable` when it overflows); `-sASYNCIFY_STACK_SIZE=N`
overrides it. Under JSPI, blocking is only possible
below `main`. Blocking in an `emscripten_set_main_loop` callback stops the
program with an error saying so. A Koi context belongs to the thread that
created it.

Tested in Chrome and Firefox. Known gaps in Firefox: no immediates or
`uniform_buffer_standard_layout`, so arguments travel in a uniform buffer,
or a read-only storage buffer when a struct among them breaks WGSL's
uniform layout rules (an array whose stride isn't a multiple of 16, a
nested struct not at a multiple of 16, a member less than the struct's
size rounded up to 16 after it; `KOI_DEBUG=1` names it); no
`snorm10-10-10-2` vertex format (`koiw_draw` returns
`KOI_ERROR_UNSUPPORTED`). Safari is untested.

## Runtime environment

| Variable | Meaning |
|---|---|
| `KOI_BACKEND` | `webgpu`, `vulkan` (Linux; macOS through MoltenVK), `metal` (macOS), `gles30` or `gles20` (Linux, macOS, the web) or `cpu`: the one backend `koi_init` uses (default: the first that starts, native first) |
| `KOI_ADAPTER` | `high-performance` (default), `low-power`, `cpu` (software rendering via lavapipe; llvmpipe on OpenGL ES), or `host` (the CPU runtime, `koi_init_host`) |
| `KOI_ANGLE_DIR` | macOS: the directory with ANGLE's `libEGL.dylib` and `libGLESv2.dylib` for OpenGL ES contexts |
| `KOI_HOST_THREADS` | Threads of a CPU-runtime context (default: one per CPU) |
| `KOI_DEBUG=1` | Print the selected adapter and memory tier (and on OpenGL ES, check GL errors after each draw) |
| `KOI_GL_DEBUG=1` | On OpenGL ES, print the driver's debug messages (KHR_debug, synchronous) as the calls that cause them are made |
| `KOI_MEMORY` | Force a memory tier: `copy`, `map` or `wrap` (see "Memory tiers" in `koi.h`) |
| `KOI_NO_SUBGROUPS=1` | Act as if the device lacks subgroups |
| `KOI_NO_COOPMAT=1` | Don't enable cooperative matrices on Vulkan devices Koi creates |
| `KOI_NO_ATTACHMENT_READ=1` | Don't enable color attachment reads (`VK_KHR_dynamic_rendering_local_read`) on Vulkan devices Koi creates |
| `KOI_SUBMIT_COMMANDS=<n>` | Submit a thread's pending command encoder once it holds `n` commands (default: no limit; `koi_set_submit_limit`) |
| `KOI_VALIDATE=1` | Check each raw texture view and sampler argument against its parameter, and report launches on memory acquired with `koi_host_acquire` |
| `KOI_DUMP_WGSL=<dir>` | Write each generated WGSL module to `<dir>` |
| `KOI_DUMP_MSL=<dir>` | Write each kernel's assembled MSL (Metal) to `<dir>` (`.metal`) |
| `KOI_DUMP_GLSL=<dir>` | Set when `koicc` links or runs `--koi-emit`: write each kernel's and shader's assembled GLSL (Vulkan) to `<dir>` (`.comp`, `.vert`, `.frag`, `.tesc`, `.tese`, `.geom`, `.task`, `.mesh`) |
| `KOI_NO_PIPELINE_CACHE=1` | Don't read or write the Vulkan pipeline cache |
| `KOI_DEBUG_LABELS=1` | Make each launch, draw and copy a debug group named after it, for GPU tools (see "Debug labels and captures") |
| `KOI_VULKAN_VALIDATION=1` | Enable the Khronos validation layer on Vulkan contexts `koi_init` and `koiv_init` make |
| `KOI_NO_IMMEDIATES=1` | Pass kernel arguments in a uniform buffer even where immediates are supported |
| `KOI_MAX_STORAGE_BUFFERS=N` | Cap WebGPU's storage buffers per stage at N (as on a device with WebGPU's default of 8), so kernels binding more fail at launch |
| `KOI_NO_STD_UNIFORM=1` | Act as if WGSL `uniform_buffer_standard_layout` is missing: arguments with a struct breaking WGSL's uniform layout rules go in a read-only storage buffer |

Every runtime call that can fail returns a `koi_result`;
`koi_get_error_string()` describes the most recent failure on the calling
thread. Launches are asynchronous; errors that happen on the GPU are reported
by the next call that waits (a device-to-host copy,
`koi_device_synchronize()` or `koi_event_wait()`).

Contexts can be shared between threads, or each thread can have its own;
the current context is per thread (`koi_set_context`). Libraries use the
program's context with `koi_init_shared`. Dawn's `webgpu.h` is
on the include path, so programs can mix Koi with their own WebGPU code
(`koiw_context_create`, `koiw_context_get_device`).

## Repository layout

```
koi.h          the whole C side: API, definitions and runtime (C11)
device/         koi-device: Clang plugin and standalone device compiler (C++)
driver/         koicc (C++)
tests/          compile-error, runtime and driver tests (ctest)
examples/       basics/ (the generic API), one directory per backend API
                (webgpu/, vulkan/, metal/, d3d12/, gles/, cpu/), multifile/,
                example/ (the scenes in a GLFW window on any backend)
tools/          dependency fetching, generators for regions of koi.h
dependencies/hw the hw submodule (github.com/hollinwilkins/hw): each merge to
                main copies koi.h to its top level and runtime/koi.c, koi.m
                to its koi/ (tools/sync-hw.sh); the build doesn't use it
docs/           research notes and the project plan
```

## License

MIT; see [`LICENSE`](../LICENSE). Programs built with Koi for WebGPU include Dawn
(BSD-3-Clause); see [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
