<img src="assets/icon.svg" width="64" height="64" alt="">

# CWUA

**C/WebGPU Unified Architecture**: CUDA-style GPU programming in plain C11,
running on WebGPU.

Write device functions, kernels and shaders in ordinary C, mark them with
`__device__`, `__compute__`, `__vertex__` or `__fragment__`, and build with
`cwuacc`, a drop-in replacement for `cc`. Device code is translated to WGSL at compile time and runs through
[Dawn](https://dawn.googlesource.com/dawn) on Vulkan, Metal or D3D12, and later in
the browser through WebAssembly.

```c
#include <cwua.h>

__compute__ cw_workgroup_size(64, 1, 1)
void saxpy(float *y, const float *x, float a, int n) {
  int i = cw_global_id.x;
  if (i < n) y[i] = a * x[i] + y[i];
}

int main(void) {
  float hx[1024], hy[1024], *x, *y;
  /* ... fill hx, hy ... */
  cw_init_default(NULL);
  cw_malloc((void **)&x, sizeof hx);
  cw_malloc((void **)&y, sizeof hy);
  cw_memcpy(x, hx, sizeof hx);
  cw_memcpy(y, hy, sizeof hy);
  cw_launch(saxpy, cw_dim3_make(1024 / 64, 1, 1), y, x, 2.0f, 1024);
  cw_memcpy(hy, y, sizeof hy);   /* waits for the kernel */
  return 0;
}
```

```sh
cwuacc -O2 saxpy.c -o saxpy        # or: make CC=cwuacc
```

## Status

Early development; milestones M1 (toolchain), M2 (runtime), M3 (wasm),
M4 (device language), M5 (pointers, bytes, atomics), M6 (math library),
M7 (graphics), M8 (browser validation), M9 (fixes), M10 (arenas), M11
(CPU runtime), M12 (device `printf` and `assert`), M13 (link-time
checks), M14 (inline WGSL), M15 (SIMD vector math on the host), M16
(single-header `cwua.h`) and M17 (raw WebGPU textures and samplers).
Linux x86_64 hosts; native and WebAssembly targets.
What works:

- `cwuacc` as a `cc` replacement: compile, link, multiple sources,
  dependency files (`-MD`), response files, `-E`/`-S`, static libraries of
  device functions, `CC=cwuacc make`.
- The device language: `int`, `unsigned`, `float`, `cw_f16`, enums,
  structs and arrays; `char` and `short` locals, parameters and return values
  (wrapping as in C); `cw_size` and `cw_ptrdiff`, 32-bit on both sides; all operators, including side effects inside
  expressions; `if`, loops, `switch`; constants; device functions calling
  each other across files; `__host__ __device__` functions.
- Vector and matrix types (`cw_f32_4`, `cw_i32_3`, `cw_f32_4x4`,
  ...) with the same layout on host and device, and
  operations as typed functions, `cw_<type>_<op>` (`cw_f32_4_dot`), and
  generic macros (`cw_dot(a, b)`). In host code they use SIMD instructions
  (x86 SSE2/SSE4.1, AArch64 NEON, WebAssembly SIMD128 with `-msimd128`;
  half vectors with x86 F16C or AArch64, natively with its FP16 extension)
  with the same results as plain C, which is the fallback elsewhere or with
  `CW_NO_SIMD`.
- Kernels taking pointers, scalars, vectors and structs; structs in buffers
  are laid out exactly as on the host.
- Pointers in device code: pointer variables and arithmetic, `p[i]`, `*p`,
  `p->f`, comparing pointers into the same array, addresses of locals
  (`divmod(a, b, &q, &r)`), and functions taking pointers to buffers,
  local arrays or workgroup arrays. Each pointer must always point into the
  same buffer or array, which the compiler checks; a function taking
  pointers is compiled once for each combination it is called with.
- Arenas: untyped device memory holding linked structures. A `void *` or
  `__arena__ T *` kernel parameter is an arena: cast it, store pointers in
  it (as device addresses, so the host can build and read the structures
  too), follow them, compare them with `NULL`. `cw_arena_allocator` hands
  out arena memory from device code (`cw_arena_alloc`). See "arenas" in
  `cwua.h` and [R7](docs/research/r7-arenas.md): arena access costs the same as
  typed access on GPUs.
- The CPU runtime: `cw_init_host` (or `CWUA_ADAPTER=host`) makes a context
  whose kernels run on the host as their compiled C bodies, with workgroups
  in parallel on a thread pool natively and one at a time on wasm, and
  barriers as fibers. Device memory is host memory. It is compute only, can
  be used alongside GPU contexts, and kernels can be stepped in a debugger:
  build with `-g`, `break` on the kernel, and print built-ins as
  `__cw_builtin_local_index` and so on (`cw_local_index` is a macro). It
  runs natively and on wasm (node, Chrome, Firefox; JSPI and Asyncify).
- Checks across files when `cwuacc` links: recursion through several files,
  a device function defined differently in two files, a called device
  function no object defines, and vertex and fragment shaders drawn
  together whose varyings differ, each naming both source locations.
  Archive members count when the linker used them (from a linker map).
- `printf` and `assert` in kernels, device functions and fragment shaders.
  Formats are checked at compile time and stay on the host; the device
  writes ids and values to a buffer (1 MiB, `cw_set_printf_buffer_size`)
  that the host prints at the next synchronizing call. A failed assert
  makes that call return `CW_ERROR_DEVICE_ASSERT`, which stays until
  `cw_get_last_error()`. See "printf and assert" in `cwua.h`.
- Inline WGSL where C can't express it: `cw_wgsl("$r = countOneBits($x);");`
  as a statement in any device code (`$x` is the C name `x`), or a `.wgsl`
  file as a kernel's or shader's body (`cw_wgsl_file("blur.wgsl")`, found
  like an `#include` and listed in dependency files). With a file
  body every parameter is bound by hand (`cw_binding(group, binding)`);
  inline WGSL reaches pointer parameters as `$p[i]`. See "inline WGSL" in `cwua.h`.
- Bytes and 16-bit data: reads through `unsigned char *`, `short *` etc.;
  writes through the packed types `cw_u8_4`, `cw_i8_4`,
  `cw_u16_2`, `cw_i16_2` (GPU memory is written in 32-bit words).
- Atomics: C11 `<stdatomic.h>` on `_Atomic int` and `_Atomic unsigned` in
  buffers and workgroup memory, `memory_order_relaxed`, plus
  `cw_atomic_fetch_min/max_explicit`; byte and 16-bit atomic loads and
  stores.
- Workgroup memory (`__workgroup__`) and barriers.
- `<math.h>` in device code: the float functions (`sinf`, `expf`, `powf`,
  ...) compile to the GPU's built-ins, with WebGPU's accuracy; functions
  WGSL lacks (`erff`, `tgammaf`, `roundf`, ...) come from `cwua.h`.
  The host uses libm as usual.
- Accurate versions, `cw_safe_sinf`, `cw_safe_expf`,
  ..., with the same documented error bounds on CPU and GPU (≤ 1 ULP for
  sqrt and division, ≤ 2 ULP for exp, log, pow and trig over the full range,
  ≤ 4 ULP for the others), measured on every test configuration.
- Errors in the generated WGSL (for example a barrier in non-uniform
  control flow) are found at build time and reported at the C line.
- The runtime: contexts (your own `WGPUDevice` or `cw_init_default`),
  device memory, copies in any direction, asynchronous launches, events and
  asynchronous copies, error reporting, use from several threads.
- Command encoders handled for you: launches, uploads, device copies and
  draws are recorded into the calling thread's pending command encoder, in
  program order, and submitted together by the next call that needs the
  results (a read, `cw_device_synchronize`, an event) or by `cw_submit()`.
  `cw_set_command_encoder` records into your own encoder instead,
  `cw_get_command_encoder` lets you record into CWUA's, and `cw_get_buffer`
  gives the `WGPUBuffer` behind a device pointer. See "command encoders" in
  `cwua.h`.

- Graphics: `__vertex__` and `__fragment__` shaders, drawn into textures
  with `cw_draw(vs, fs, config, (vs args), (fs args))`, where the config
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
    and `cw_texture_clear` / `cw_clear_depth` become its load operation;
    your own render pass works too (`cw_set_render_pass`).

  Windows and swap chains are the program's own; `cw_wait_frame()` paces a
  render loop on the web. See `examples/basics/triangle.c` and
  `examples/basics/triangle_raw.c`.
- Textures and samplers in kernels and shaders, in any WebGPU format, with
  `cw_<type>_<op>` functions. Kernels and shaders take WebGPU's own
  `WGPUTextureView` and `WGPUSampler`, which your program creates and owns;
  an attribute gives the WGSL type
  (`cw_texture_type(cube, f32) WGPUTextureView env`), or a shorthand such as
  `cw_texture2d` or `cw_sampler` does. Copies between textures and host or
  device memory take `WGPUTexelCopyTextureInfo`. `CWUA_VALIDATE=1` names
  the parameter a raw view or sampler doesn't fit.
- `cw_texture`, an opt-in convenience layer: a `{texture, view}` pair that
  CWUA creates with sensible defaults. The runtime checks its views against
  each parameter and binds the view the parameter needs (cube, array,
  depth-only, single mip), and draw targets and clears don't need its format.
- WebAssembly through Emscripten and emdawnwebgpu: set `CWUA_HOSTCC=emcc`.

Not supported: pointers to struct fields, null pointers, pointer casts,
pointers stored in memory or returned, except for arena pointers; atomics in
arenas; orders other than relaxed for atomics; and textures or samplers
stored in variables. Anything unsupported
is a compile error, never silently mistranslated.

Half precision (`cw_f16`) needs the GPU's shader-f16 feature, and host
arithmetic on it needs `_Float16` (gcc 12+, Clang) or Emscripten.

## Building CWUA

Requirements: CMake 3.20+, Python 3, a Vulkan driver (a GPU's, or Mesa's
lavapipe for CPU-only machines), and about 12 GB of disk for LLVM.

```sh
tools/fetch-deps.sh                  # pinned LLVM 21.1.8, zstd, Dawn, emsdk, node webgpu, Unity into ~/.cache/cwua-deps
cmake -S . -B build
cmake --build build -j               # also builds the test binaries
cd build && ctest -j$(nproc)         # tests run on the GPU, on lavapipe, and as wasm in node
```

Editors using clangd (such as VS Code with the clangd extension) find
include paths through `.clangd`, which reads `build/compile_commands.json`;
configure into `build` first.

The runtime tests are [Unity](https://github.com/ThrowTheSwitch/Unity)
tests (`tests/run/*.c`, plus the examples in `examples/basics/`), built into
a few binaries that share one GPU context across tests. To run some directly:
`build/tests/bin/native/runtime --list`, then `--filter test_math`.

`emsdk` and `node` are optional; without them the wasm runtime and tests are
skipped.

The same tests also run in headless Chrome and Firefox (current stable) on
the machine's GPU:

```sh
tools/fetch-deps.sh browsers         # current stable Chrome and Firefox
cmake -S . -B build -DCWUA_BROWSER_TESTS=ON
cd build && ctest -L browser -j6
```

CI runs them on pull requests labeled `gfx`. Chrome runs without its
sandbox (it cannot start one from an unpacked download on Ubuntu) and with
every host but 127.0.0.1 unresolvable.

The build uses the pinned Clang from the dependency cache. `build/bin/cwuacc`
can be used straight from the build tree, or installed with
`cmake --install build --prefix <dir>`.

## Using cwuacc

`cwuacc` accepts the same arguments as `cc`. For each C file it runs the
CWUA device compiler (`cwua-device`, built on Clang 21) and then your C
compiler, and merges the results into one object file. Linking uses the
matching C++ driver (Dawn is C++) and adds the runtime and Dawn.

`cwua.h` is a single STB-style file: the API and definitions, then the
runtime inside `#ifdef CWUA_IMPLEMENTATION`. Programs only include it;
`cwuacc` compiles the implementation itself (once per compiler, target and
code-generation flags, cached in `~/.cache/cwua`) and links it, so you never
define `CWUA_IMPLEMENTATION`. It needs C11.

| Variable | Meaning |
|---|---|
| `CWUA_HOSTCC` | Host C compiler (default `cc`) |
| `CWUA_HOSTCXX` | Host C++ driver used for linking (default: derived from `CWUA_HOSTCC`) |
| `CWUA_VERBOSE=1` | Print every command `cwuacc` runs |
| `CWUA_KEEP=1` | Keep intermediate files (generated stubs) |
| `CWUA_CACHE_DIR` | Where compiled runtimes are kept (default `$XDG_CACHE_HOME/cwua` or `~/.cache/cwua`) |
| `CWUA_PLUGIN_CLANG` | Run the device pass as a plugin in this Clang 21 binary instead of `cwua-device` |

`-Xcwua <arg>` passes an argument to the device pass only.

Your code must also parse with Clang, because the device compiler reads
every file. GCC-only extensions such as nested functions are not supported.

## WebAssembly

```sh
CWUA_HOSTCC=emcc cwuacc -O2 saxpy.c -o saxpy.js
```

`cwuacc` links emdawnwebgpu (`--use-port=emdawnwebgpu`) and enables JSPI so
the blocking calls (`cw_memcpy` to the host, `cw_device_synchronize`)
work. Pass `-sASYNCIFY` to use Asyncify instead: it works in more places but
makes the program about 50% larger. `cwuacc` then reserves 64 KiB for the
stack Asyncify saves at a blocking call, instead of Emscripten's 4 KiB
(which traps with `unreachable` when it overflows); `-sASYNCIFY_STACK_SIZE=N`
overrides it. Under JSPI, blocking is only possible
below `main`. Blocking in an `emscripten_set_main_loop` callback stops the
program with an error saying so. A CWUA context belongs to the thread that
created it.

Tested in Chrome and Firefox. Known gaps in Firefox: no immediates or
`uniform_buffer_standard_layout`, so arguments travel in a uniform buffer,
or a read-only storage buffer when they include structs or arrays; no
`snorm10-10-10-2` vertex format (`cw_draw` returns
`CW_ERROR_UNSUPPORTED`). Safari is untested.

## Runtime environment

| Variable | Meaning |
|---|---|
| `CWUA_ADAPTER` | `high-performance` (default), `low-power`, `cpu` (software rendering via lavapipe), or `host` (the CPU runtime, `cw_init_host`) |
| `CWUA_HOST_THREADS` | Threads of a CPU-runtime context (default: one per CPU) |
| `CWUA_DEBUG=1` | Print the selected adapter |
| `CWUA_SUBMIT_COMMANDS=<n>` | Submit a thread's pending command encoder once it holds `n` commands (default: no limit; `cw_set_submit_limits`) |
| `CWUA_SUBMIT_BYTES=<n>` | ... or `n` bytes of staged uploads (default: no limit) |
| `CWUA_VALIDATE=1` | Check each raw texture view and sampler argument against its parameter |
| `CWUA_DUMP_WGSL=<dir>` | Write each generated WGSL module to `<dir>` |
| `CWUA_NO_IMMEDIATES=1` | Pass kernel arguments in a uniform buffer even where immediates are supported |
| `CWUA_NO_STD_UNIFORM=1` | Act as if WGSL `uniform_buffer_standard_layout` is missing: arguments with structs or arrays go in a read-only storage buffer |

Every runtime call that can fail returns a `cw_result`;
`cw_get_error_string()` describes the most recent failure on the calling
thread. Launches are asynchronous; errors that happen on the GPU are reported
by the next call that waits (a device-to-host copy,
`cw_device_synchronize()` or `cw_event_wait()`).

Contexts can be shared between threads, or each thread can have its own;
the current context is per thread (`cw_set_context`). Dawn's `webgpu.h` is
on the include path, so programs can mix CWUA with their own WebGPU code
(`cw_context_create`, `cw_context_get_device`).

## Repository layout

```
cwua.h          the whole C side: API, definitions and runtime (C11)
device/         cwua-device: Clang plugin and standalone device compiler (C++)
driver/         cwuacc (C++)
tests/          compile-error, runtime and driver tests (ctest)
examples/       example projects
tools/          dependency fetching, generators for regions of cwua.h
docs/           research notes and the project plan
```

## License

zlib; see `LICENSE`. Programs built with CWUA include Dawn (BSD-3-Clause);
see `THIRD_PARTY_NOTICES.md`.
