# Execution report: M1–M6

Decisions made while executing the plan without asking first, as agreed, so
they can be reviewed and changed. Each entry says what was decided, why, and
where it lives. Entries are grouped by milestone. Findings from the plan's
investigations are listed too.

Tags: **(Claude)** decided during execution; **(Finding)** measured or
discovered.

## M1: Toolchain foundation

### Build and dependencies

1. **The whole project builds with the pinned Clang 21.1.8 by default** (Finding → Claude). The LLVM release's static libraries are LTO bitcode, not machine code, so `cwua-device` can only be linked by the matching Clang and lld. Building everything with that Clang was simpler than mixing compilers. `CC`/`CXX` or `-DCMAKE_C_COMPILER` still override. (`CMakeLists.txt`)
2. **lld wrapper** (Finding → Claude). The release's `ld.lld` needs `libxml2.so.2`, but Ubuntu 26.04 only ships `libxml2.so.16`. `tools/fetch-deps.sh llvm` creates `cwua-ld/ld.lld` in the LLVM directory, which runs lld with a `libxml2.so.2` symlink pointing at the system library. lld only uses libxml2 for Windows manifests. It is hacky; the alternative is building libxml2 2.13 in `fetch-deps.sh`.
3. **Static zstd 1.5.7** is built by `tools/fetch-deps.sh zstd`, because LLVM's static libraries need it and no static zstd is installed (Claude).
4. **I1.2 result** (Finding): standalone `cwua-device` is 45 MB (39 MB stripped). Its only shared libraries are libc, libm, libstdc++, libgcc_s and libz. It needs no system LLVM. The LTO link takes about 55 s on this machine.
5. **I1.1** passed (recorded earlier). The plugin form is tested in CI against Ubuntu's `clang-21` (`plugin.saxpy` test).
6. **I1.3 speed** (Finding): on lavapipe each runtime test takes about 0.7 s, mostly process start and device creation. The whole suite takes about 2 s with `ctest -j8`.

### Driver (`cwuacc`)

7. **Configuration file** `cwuacc.cfg` next to the binary, with paths relative to it, so the build tree and an install both work (Claude). The install layout is `bin/{cwuacc,cwua-device,cwuacc.cfg}`, `lib/{libcwua.a,libwebgpu_dawn.a}`, `lib/cwua/clang/21/include`, `include/`.
8. **The standalone `cwua-device` is the default device pass**. `CWUA_PLUGIN_CLANG=/path/to/clang-21` switches to the plugin (Claude).
9. **`cwua-device` adds `-fsyntax-only` and `-D__CWUA_DEVICE__` itself** and finds Clang's resource headers next to its binary or in the LLVM tree it was built from (Claude).
10. **Flag routing** (Claude):
    - The device pass gets preprocessor and language flags only: `-I -D -U -include -isystem … -std= -m32/-m64 -target --sysroot -funsigned-char …`.
    - The stub compile gets the code-generation flags (`-O`, `-g`, `-fPIC`, `-m*`) plus `-w`. No warnings, so `-Werror` builds can't fail on generated code.
    - `-MD`/`-MMD` without `-MF` gets `-MF <object>.d`. Without `-MT` it gets `-MT <object>`, so dependency files name the real object, not the temporary one.
    - `-E`, `-S`, `-M`, `-MM`, and calls without inputs (`cc -dumpversion`) go straight to the host compiler.
    - The link line drops preprocessor, language, dependency and warning flags. It keeps `-Wl,`, `-m32/-m64`, `-pthread` and `--sysroot`.
11. **`-Xcwua <arg>`** passes an argument to the device pass only (Claude).
12. **The C++ link driver is derived from `CWUA_HOSTCC`**: `gcc`→`g++`, `clang`→`clang++`, `cc`→`c++`, `emcc`→`em++`, keeping prefixes and suffixes such as `x86_64-linux-gnu-gcc-14`. `CWUA_HOSTCXX` overrides (Claude).

### Device compiler

13. **Kernel argument block** (Claude, tentative): one 4-byte slot per kernel parameter, in parameter order. A scalar slot holds its value; a pointer slot holds its element offset. It is passed in a uniform buffer created per launch. The plan's preference for immediates when available moves to M2 together with I2.2 (buffer reuse).
14. **Entry point and buffer placeholders** (Claude): the device pass writes buffer parameter *k* as `$bk$` and its offset as `cw_args.ok`. At device link the runtime replaces `$bk$` with the binding chosen for that launch's alias pattern. The entry point is always `cw_main`, so kernel names never clash with WGSL keywords.
15. **Kernel parameter types in M1**: `int`, `unsigned`, `float`, and pointers to complete non-pointer types. Anything else is an error until M4 (Claude).
16. **Launch stubs use `void *` for pointer parameters**, which is ABI-compatible with the kernel's real pointer types (Claude). By-value structs (M4) will need a matching type in the stub.
17. **Double diagnostics are reported once** (Claude): a double operation caused by an unsuffixed constant is reported at the constant ("add an 'f' suffix"), not again for each implied conversion.
18. **`int += float`** is lowered as `lhs = i32(f32(lhs) + rhs)`. This evaluates `lhs` twice; side effects inside `lhs` will be handled by M4's linearization (Claude).
19. **Built-ins added**: `cwua_num_workgroups` (`cwua_uint3`) and `cwua_local_index` (`unsigned`), as listed in the plan's design. `cwua_uint3` is 16-byte aligned on the host to match WGSL `vec3<u32>` (Claude).

### Runtime

20. **`cwua_result` codes**: `SUCCESS, NOT_READY, ERROR_INVALID_VALUE, ERROR_OUT_OF_MEMORY, ERROR_NO_CONTEXT, ERROR_NO_DEVICE, ERROR_LIMIT_EXCEEDED, ERROR_UNSUPPORTED, ERROR_INVALID_KERNEL, ERROR_VALIDATION, ERROR_DEVICE_LOST, ERROR_INTERNAL`, plus `cwua_result_name()` (Claude).
21. **`cwua_get_error_string()` is not cleared by successful calls.** It always describes the most recent failure on the thread (Claude).
22. **`CWUA_ADAPTER=cpu`** (Finding → Claude): the prebuilt Dawn has no SwiftShader, so `forceFallbackAdapter` finds no adapter. Instead, if the user hasn't set `VK_ICD_FILENAMES`/`VK_DRIVER_FILES`, the runtime points the Vulkan loader at Mesa's lavapipe ICD (`VK_DRIVER_FILES`, process-wide) and requests a normal adapter. Only if no lavapipe is found does it fall back to `forceFallbackAdapter`. Verified: selects "llvmpipe".
23. **`cwua_init_default` requests all of the adapter's limits**, not just the buffer limits (Claude). It's simpler, and a superset of the plan.
24. **Device pointers** (Claude): each context reserves 1 TiB of `PROT_NONE` address space. Allocations are handed out in increasing order, 256-byte aligned, with a 4 KiB gap so a one-past-the-end pointer never lands in the next allocation. Addresses are not reused in M1; M2 can add reuse.
25. **Unaligned copies** (Claude). WebGPU copies need 4-byte alignment.
    - Device→host stages the surrounding aligned range.
    - Host→device with unaligned edges reads the two edge words (blocking) and merges them.
    - Device→device that isn't 4-aligned goes through the host.
26. **`cwua_memset`** uses `clearBuffer` for zero on aligned ranges; otherwise it writes a host-filled block (Claude).
27. **Asynchronous errors** (Claude). Every asynchronous operation runs inside an out-of-memory error scope and a validation error scope. The scope futures are waited for at the next synchronizing call (device→host copy, `cwua_device_synchronize`, the first launch of a kernel), which reports the first error. A device-lost callback is installed only on devices CWUA creates itself.
28. **One mutex per context** guards all use of its device (Claude). I2.1 in M2 decides whether that's needed.
29. **Explicit bind group layouts**: every buffer binding and the argument block are declared even if the kernel doesn't use them (Claude). Auto layouts drop unused bindings, which made bind groups invalid.
30. **Launch checks done immediately**: grid larger than `maxComputeWorkgroupsPerDimension` → `CWUA_ERROR_LIMIT_EXCEEDED`. An empty grid (any dimension 0) succeeds without dispatching (Claude).
31. **Noise on stderr** (Finding): Dawn prints "maxDynamic…BuffersPerPipelineLayout artificially reduced" and Mesa prints driver-probe warnings (`/dev/dri/renderD128: Permission denied`). Not addressed yet; candidate for M2.

### Tests and CI

32. **Test runner** `tests/runner.py`, driven by CTest (Claude):
    - `diag.*`: the device pass with `-Xclang -verify`;
    - `run.*.{gpu,cpu}`: programs that check their own results, run on the default adapter and with `CWUA_ADAPTER=cpu`. Every generated WGSL module is validated with `tint`;
    - `driver.cc_compat`: cc compatibility;
    - `sample.multifile.*`: `make CC=cwuacc` on `samples/multifile`;
    - `plugin.saxpy`: plugin form in Ubuntu's clang-21.
33. **Float comparisons in tests allow a small tolerance** where GPUs may fuse multiply-add (Claude).
34. **CI**: one `native` job on the `linux-gpu` runner. It runs fetch-deps from the shared cache, then configure, build, and ctest (Claude).

### Licensing

35. **LICENSE**: zlib, "Copyright (c) 2026 Hollin Wilkins" (from the git author name) (Claude).
36. **THIRD_PARTY_NOTICES.md** lists Dawn, LLVM/Clang, zstd and emdawnwebgpu with their licenses and links. The full license texts are deferred to release packaging (Claude).

## M2: Runtime core

### Findings

1. **I2.1** (Finding): native multithreading works. Threads with their own contexts, and threads sharing one context, both pass on the RTX 2080 and lavapipe (`tests/run/threads.c`). Sharing relies on the per-context mutex from M1 #28. Concurrent work on one context is serialized.
2. **I2.2** (Finding): a new staging buffer per device→host copy dominated small copies, because of creation and Dawn's lazy zero-initialization. Reusing staging buffers cut a 4 KiB copy-in + launch + copy-out round trip from **367 µs to 55 µs**. A queued launch costs about 13 µs and was left alone; bind group caching would save at most a few µs. The benchmark is `tests/bench/roundtrip.c`.
3. **Dawn's Null backend** (Finding): when no real adapter exists, Dawn returns its Null backend, which accepts all work and computes nothing. `cwua_init_default` rejects it with `CWUA_ERROR_NO_DEVICE` (Claude).
4. **Noise on stderr** (Finding, follow-up to M1 #31): Dawn's "artificially reduced" warning is printed during adapter creation, before any device exists. Dawn's logging callback is per device, so CWUA can't silence it. Left as is.

### Decisions

5. **Immediates are the default argument block** when the device supports the `immediate_address_space` WGSL feature and the block fits `maxImmediateSize` (64 B on both test adapters). Otherwise a uniform buffer is used. `CWUA_NO_IMMEDIATES=1` forces the uniform path, and the test suite runs every runtime test that way too (label `uniform`). Pipelines are cached per mode (Claude).
6. **Staging pool**: per context, up to 8 buffers in power-of-two sizes from 256 B up to 16 MiB. Larger copies use one-off buffers (Claude).
7. **Events** (Claude):
   - `cwua_event_record(&e)` (not in the plan's sketch) marks a point after all submitted work, so a program can wait for kernels without `cwua_device_synchronize`;
   - `cwua_memcpy_async` is truly asynchronous only for device→host copies; other directions are already asynchronous on the GPU side, or plain host copies, and return an event;
   - `cwua_event_wait` and `cwua_event_query` report errors from earlier asynchronous work;
   - `cwua_event_destroy` on an incomplete event waits for it first, so host memory is never written after destroy.
8. **`cwua_context_get_device()`** (not in the plan's sketch) returns the context's `WGPUDevice` for interoperation. `cwuacc` now puts Dawn's `webgpu.h` on the include path with `-idirafter`, so a user's own copy wins. Installs put it in `include/cwua/webgpu/` (Claude).
9. **Device loss**: a device destroyed under CWUA (`wgpuDeviceDestroy`) now counts as lost, except during `cwua_context_destroy`. After loss, every call that touches the device returns `CWUA_ERROR_DEVICE_LOST`. For devices supplied by the user, loss is only noticed when a copy or map fails, because the lost callback can only be set at device creation (Claude).
10. **`CWUA_ADAPTER=cpu` is decided once per process** (`pthread_once`). This fixes a race when several threads create contexts at once. If the user has set `VK_ICD_FILENAMES`/`VK_DRIVER_FILES`, `cpu` takes the normal adapter from those drivers instead of forcing a fallback (Claude).
11. **Pointer-parameter templates moved from M2 to M5** (Claude). The plan put the runtime half of device-function templates in M2. Without the device-pass half there's nothing to produce or test them, and the item format is best designed together with the M5 pointer model. M2 ships everything else in its scope.
12. **Samples**: `samples/basics/` has vector add, reduction (repeated pairwise passes, because workgroup memory comes in M4), matrix multiply and in-place aliased updates. They run as tests. Comparisons use exact values where the arithmetic is exact, and a tolerance where GPU division or fused multiply-add may differ (Claude).
13. **Error-path tests** (`tests/run/errors.c`, `memory.c`) build some kernels by hand against `cwua/internal.h`, to reach failures the compiler never produces: invalid WGSL, unregistered dependencies, an argument block smaller than the shader expects (asynchronous validation error), too many buffers, aliased arguments with different element types, and a binding that is too large (lavapipe only: 128 MiB limit). They also cover device loss, no adapter and bad `CWUA_ADAPTER` values. `CWUA_ERROR_UNSUPPORTED` and `CWUA_ERROR_INTERNAL` have no trigger yet (Claude).

## M3: wasm parity

### Findings

1. **I3.1** (Finding): node 24 + `webgpu` 0.6.2 runs the wasm tests on lavapipe when node's `VK_DRIVER_FILES` points at it, and on the RTX 2080 otherwise.
2. **I3.2** (Finding): Asyncify is fast enough. On the round-trip benchmark (RTX 2080, node) JSPI takes 64 µs per queued launch and 194 µs per copy-in, launch and copy-out; Asyncify takes 65 µs and 219 µs. The `.wasm` grows from 71 KB to 107 KB. `-sASYNCIFY_ONLY` tuning isn't worth it.
3. **wasm costs** (Finding): a queued launch costs about 64 µs in node versus 13 µs natively, mostly in Dawn's node bindings. This needs re-measuring in a browser in M8.
4. **Polling on wasm** (Finding): an event only completes after control returns to the JS event loop, so a loop that only calls `cwua_event_query` never ends. Documented in `cwua.h`; the test yields with `emscripten_sleep(0)`.

### Decisions

5. **The wasm runtime is built by the main CMake build** when emsdk is in the dependency cache: `build/lib/wasm32/libcwua.a`, installed to `lib/wasm32/`. There is no separate `emcmake` build (Claude).
6. **Device pointers on wasm32** start above the largest size linear memory can grow to (`emscripten_get_heap_max()`, rounded to 64 KiB) and end at `0xFFFF0000`. Any access traps. Builds with `-sMAXIMUM_MEMORY` above about 4 GB minus 64 MiB get a clear error from context creation (Claude).
7. **Blocking outside a promising frame under JSPI** (Claude). `cwuacc` links `cwua_jspi.js` (`--post-js`), which wraps Emscripten's promising exports to count active calls. Before blocking, the runtime checks the count. If it is zero, the runtime prints a message naming the problem and the fixes (block below `main`, or `-sASYNCIFY`), then aborts. Abort rather than return an error, because continuing would hit the bare trap. Caveat: while `main` itself is suspended, a main-loop callback still sees a count above zero, so that case still traps.
8. **`cwua_context_create` on wasm** creates its own instance for waiting, because emdawnwebgpu has no `wgpuDeviceGetAdapter`/`wgpuAdapterGetInstance` (Claude).
9. **`CWUA_ADAPTER=cpu` on wasm** means `forceFallbackAdapter`. The lavapipe redirection is native-only (Claude).
10. **`cwuacc` with emcc** (Claude):
    - the host pass and the device pass use emdawnwebgpu's headers (`--use-port=emdawnwebgpu`) instead of native Dawn's;
    - Emscripten settings (`-sFOO`) and JS options (`--pre-js` …) are kept out of compile steps, where emcc warns about them (which broke `-Werror` builds). The separate `-s FOO` form isn't supported;
    - linking adds `-sJSPI` unless the user passed `-sASYNCIFY` or `-sJSPI`, and adds `--post-js cwua_jspi.js` for JSPI.
11. **wasm test variants** (Claude): every runtime test and basic sample except `threads` runs three more ways: `wasm` (JSPI, GPU), `wasm-cpu` (JSPI, lavapipe) and `wasm-asyncify` (lavapipe). `tests/wasm/*.c` holds wasm-only tests. Test files can declare `// cwua-test: expect-fail <text>`. The node runner is `tests/wasm/run.mjs`; it passes node's environment through to `getenv`.
12. **Not run on wasm** (Claude): threads (no pthreads build; a context belongs to its creating thread, per the plan), the `make` sample and the driver tests, which check native `cc` behavior.
