# Execution report: M1–M8

> **Renamed:** CWUA was renamed to Koi in M19 (`cw_` → `koi_`, `cwua.h` → `koi.h`, `cwuacc` → `koicc`, `CWUA_*` → `KOI_*`). This document is history and keeps the old names; see the [plan](plan.md#m19-rename-to-koi).

Decisions made while executing the plan without asking first, as agreed, so
they can be reviewed and changed. Each entry says what was decided, why, and
where it lives. Entries are grouped by milestone. Findings from the plan's
investigations are listed too.

Tags: **(Claude)** decided during execution; **(Finding)** measured or
discovered; **(User)** decided in the review after M6. M7's design was
settled with the user before it was built (see the plan); the entries below
are what was decided while building it. M8's scope (Chrome and Firefox,
current stable, on pull requests labeled `gfx`) was the user's.

## M1: Toolchain foundation

### Build and dependencies

1. **The whole project builds with the pinned Clang 21.1.8 by default** (Finding → Claude). The LLVM release's static libraries are LTO bitcode, not machine code, so `cwua-device` can only be linked by the matching Clang and lld. Building everything with that Clang was simpler than mixing compilers. `CC`/`CXX` or `-DCMAKE_C_COMPILER` still override. (`CMakeLists.txt`)
2. **lld wrapper** *(superseded by R8)* (Finding → Claude). The release's `ld.lld` needs `libxml2.so.2`, but Ubuntu 26.04 only ships `libxml2.so.16`. `tools/fetch-deps.sh llvm` creates `cwua-ld/ld.lld` in the LLVM directory, which runs lld with a `libxml2.so.2` symlink pointing at the system library. lld only uses libxml2 for Windows manifests. It is hacky; the alternative is building libxml2 2.13 in `fetch-deps.sh`.
3. **Static zstd 1.5.7** is built by `tools/fetch-deps.sh zstd`, because LLVM's static libraries need it and no static zstd is installed (Claude).
4. **I1.2 result** (Finding): standalone `cwua-device` is 45 MB (39 MB stripped). Its only shared libraries are libc, libm, libstdc++, libgcc_s and libz. It needs no system LLVM. The LTO link takes about 55 s on this machine.
5. **I1.1** passed (recorded earlier). The plugin form is tested in CI against Ubuntu's `clang-21` (`plugin.saxpy` test).
6. **I1.3 speed** (Finding): on lavapipe each runtime test takes about 0.7 s, mostly process start and device creation. The whole suite takes about 2 s with `ctest -j8`.

### Driver (`cwuacc`)

7. **Configuration file** `cwuacc.cfg` next to the binary, with paths relative to it, so the build tree and an install both work (Claude). The install layout is `bin/{cwuacc,cwua-device,cwuacc.cfg}`, `lib/{libcwua.a,libwebgpu_dawn.a}`, `lib/cwua/clang/21/include`, `include/`.
8. **The standalone `cwua-device` is the default device pass**. `CWUA_PLUGIN_CLANG=/path/to/clang-21` switches to the plugin (Claude).
9. **`cwua-device` adds `-fsyntax-only` and `-D__CW_DEVICE__` itself** and finds Clang's resource headers next to its binary or in the LLVM tree it was built from (Claude).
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
19. **Built-ins added**: `cw_num_workgroups` (`cw_u32_3`) and `cw_local_index` (`unsigned`), as listed in the plan's design. `cw_u32_3` is 16-byte aligned on the host to match WGSL `vec3<u32>` (Claude).

### Runtime

20. **`cw_result` codes**: `SUCCESS, NOT_READY, ERROR_INVALID_VALUE, ERROR_OUT_OF_MEMORY, ERROR_NO_CONTEXT, ERROR_NO_DEVICE, ERROR_LIMIT_EXCEEDED, ERROR_UNSUPPORTED, ERROR_INVALID_KERNEL, ERROR_VALIDATION, ERROR_DEVICE_LOST, ERROR_INTERNAL`, plus `cw_result_name()` (Claude).
21. **`cw_get_error_string()` is not cleared by successful calls.** It always describes the most recent failure on the thread (Claude).
22. **`CWUA_ADAPTER=cpu`** (Finding → Claude): the prebuilt Dawn has no SwiftShader, so `forceFallbackAdapter` finds no adapter. Instead, if the user hasn't set `VK_ICD_FILENAMES`/`VK_DRIVER_FILES`, the runtime points the Vulkan loader at Mesa's lavapipe ICD (`VK_DRIVER_FILES`, process-wide) and requests a normal adapter. Only if no lavapipe is found does it fall back to `forceFallbackAdapter`. Verified: selects "llvmpipe".
23. **`cw_init_default` requests all of the adapter's limits**, not just the buffer limits (Claude). It's simpler, and a superset of the plan.
24. **Device pointers** (Claude): each context reserves 1 TiB of `PROT_NONE` address space. Allocations are handed out in increasing order, 256-byte aligned, with a 4 KiB gap so a one-past-the-end pointer never lands in the next allocation. Addresses are not reused in M1; M2 can add reuse.
25. **Unaligned copies** (Claude). WebGPU copies need 4-byte alignment.
    - Device→host stages the surrounding aligned range.
    - Host→device with unaligned edges reads the two edge words (blocking) and merges them.
    - Device→device that isn't 4-aligned goes through the host.
26. **`cw_memset`** uses `clearBuffer` for zero on aligned ranges; otherwise it writes a host-filled block (Claude).
27. **Asynchronous errors** (Claude). Every asynchronous operation runs inside an out-of-memory error scope and a validation error scope. The scope futures are waited for at the next synchronizing call (device→host copy, `cw_device_synchronize`, the first launch of a kernel), which reports the first error. A device-lost callback is installed only on devices CWUA creates itself.
28. **One mutex per context** guards all use of its device (Claude). I2.1 in M2 decides whether that's needed.
29. **Explicit bind group layouts**: every buffer binding and the argument block are declared even if the kernel doesn't use them (Claude). Auto layouts drop unused bindings, which made bind groups invalid.
30. **Launch checks done immediately**: grid larger than `maxComputeWorkgroupsPerDimension` → `CW_ERROR_LIMIT_EXCEEDED`. An empty grid (any dimension 0) succeeds without dispatching (Claude).
31. **Noise on stderr** (Finding): Dawn prints "maxDynamic…BuffersPerPipelineLayout artificially reduced" and Mesa prints driver-probe warnings (`/dev/dri/renderD128: Permission denied`). Not addressed yet; candidate for M2.

### Tests and CI

32. **Test runner** `tests/runner.py`, driven by CTest (Claude):
    - `errors.*`: the device pass with `-Xclang -verify`;
    - `run.*.{gpu,cpu}`: programs that check their own results, run on the default adapter and with `CWUA_ADAPTER=cpu`. Every generated WGSL module is validated with `tint`;
    - `driver.cc_compat`: cc compatibility;
    - `example.multifile.*`: `make CC=cwuacc` on `examples/multifile`;
    - `plugin.saxpy`: plugin form in Ubuntu's clang-21.
33. **Float comparisons in tests allow a small tolerance** where GPUs may fuse multiply-add (Claude).
34. **CI**: one `native` job on the `linux-gpu` runner. It runs fetch-deps from the shared cache, then configure, build, and ctest (Claude).

### Licensing

35. **LICENSE**: zlib (MIT since 2026-12-27, User), "Copyright (c) 2026 Hollin Wilkins" (from the git author name) (Claude).
36. **THIRD_PARTY_NOTICES.md** lists Dawn, LLVM/Clang, zstd and emdawnwebgpu with their licenses and links. The full license texts are deferred to release packaging (Claude).

## M2: Runtime core

### Findings

1. **I2.1** (Finding): native multithreading works. Threads with their own contexts, and threads sharing one context, both pass on the RTX 2080 and lavapipe (`tests/run/threads.c`). Sharing relies on the per-context mutex from M1 #28. Concurrent work on one context is serialized.
2. **I2.2** (Finding): a new staging buffer per device→host copy dominated small copies, because of creation and Dawn's lazy zero-initialization. Reusing staging buffers cut a 4 KiB copy-in + launch + copy-out round trip from **367 µs to 55 µs**. A queued launch costs about 13 µs and was left alone; bind group caching would save at most a few µs. The benchmark is `tests/bench/roundtrip.c`.
3. **Dawn's Null backend** (Finding): when no real adapter exists, Dawn returns its Null backend, which accepts all work and computes nothing. `cw_init_default` rejects it with `CW_ERROR_NO_DEVICE` (Claude).
4. **Noise on stderr** (Finding, follow-up to M1 #31): Dawn's "artificially reduced" warning is printed during adapter creation, before any device exists. Dawn's logging callback is per device, so CWUA can't silence it. Left as is.

### Decisions

5. **Immediates are the default argument block** when the device supports the `immediate_address_space` WGSL feature and the block fits `maxImmediateSize` (64 B on both test adapters). Otherwise a uniform buffer is used. `CWUA_NO_IMMEDIATES=1` forces the uniform path, and the test suite runs every runtime test that way too (label `uniform`). Pipelines are cached per mode (Claude).
6. **Staging pool**: per context, up to 8 buffers in power-of-two sizes from 256 B up to 16 MiB. Larger copies use one-off buffers (Claude).
7. **Events** (Claude):
   - `cw_event_record(&e)` (not in the plan's sketch) marks a point after all submitted work, so a program can wait for kernels without `cw_device_synchronize`;
   - `cw_memcpy_async` is truly asynchronous only for device→host copies; other directions are already asynchronous on the GPU side, or plain host copies, and return an event;
   - `cw_event_wait` and `cw_event_query` report errors from earlier asynchronous work;
   - `cw_event_destroy` on an incomplete event waits for it first, so host memory is never written after destroy.
8. **`cw_context_get_device()`** (not in the plan's sketch) returns the context's `WGPUDevice` for interoperation. `cwuacc` now puts Dawn's `webgpu.h` on the include path with `-idirafter`, so a user's own copy wins. Installs put it in `include/cwua/webgpu/` (Claude).
9. **Device loss**: a device destroyed under CWUA (`wgpuDeviceDestroy`) now counts as lost, except during `cw_context_destroy`. After loss, every call that touches the device returns `CW_ERROR_DEVICE_LOST`. For devices supplied by the user, loss is only noticed when a copy or map fails, because the lost callback can only be set at device creation (Claude).
10. **`CWUA_ADAPTER=cpu` is decided once per process** (`pthread_once`). This fixes a race when several threads create contexts at once. If the user has set `VK_ICD_FILENAMES`/`VK_DRIVER_FILES`, `cpu` takes the normal adapter from those drivers instead of forcing a fallback (Claude).
11. **Pointer-parameter templates moved from M2 to M5** (Claude). The plan put the runtime half of device-function templates in M2. Without the device-pass half there's nothing to produce or test them, and the item format is best designed together with the M5 pointer model. M2 ships everything else in its scope.
12. **Samples**: `examples/basics/` has vector add, reduction (repeated pairwise passes, because workgroup memory came in M4; rewritten to use it in M4), matrix multiply and in-place aliased updates. They run as tests. Comparisons use exact values where the arithmetic is exact, and a tolerance where GPU division or fused multiply-add may differ (Claude).
13. **Error-path tests** (`tests/run/errors.c`, `memory.c`) build some kernels by hand against `cwua/internal.h`, to reach failures the compiler never produces: invalid WGSL, unregistered dependencies, an argument block smaller than the shader expects (asynchronous validation error), too many buffers, aliased arguments with different element types, and a binding that is too large (lavapipe only: 128 MiB limit). They also cover device loss, no adapter and bad `CWUA_ADAPTER` values. `CW_ERROR_UNSUPPORTED` and `CW_ERROR_INTERNAL` have no trigger yet (Claude).

## M3: wasm parity

### Findings

1. **I3.1** (Finding): node 24 + `webgpu` 0.6.2 runs the wasm tests on lavapipe when node's `VK_DRIVER_FILES` points at it, and on the RTX 2080 otherwise.
2. **I3.2** (Finding): Asyncify is fast enough. On the round-trip benchmark (RTX 2080, node) JSPI takes 64 µs per queued launch and 194 µs per copy-in, launch and copy-out; Asyncify takes 65 µs and 219 µs. The `.wasm` grows from 71 KB to 107 KB. `-sASYNCIFY_ONLY` tuning isn't worth it.
3. **wasm costs** (Finding): a queued launch costs about 64 µs in node versus 13 µs natively, mostly in Dawn's node bindings. This needs re-measuring in a browser in M8.
4. **Polling on wasm** (Finding): an event only completes after control returns to the JS event loop, so a loop that only calls `cw_event_query` never ends. Documented in `cwua.h`; the test yields with `emscripten_sleep(0)`.

### Decisions

5. **The wasm runtime is built by the main CMake build** when emsdk is in the dependency cache: `build/lib/wasm32/libcwua.a`, installed to `lib/wasm32/`. There is no separate `emcmake` build (Claude).
6. **Device pointers on wasm32** start above the largest size linear memory can grow to (`emscripten_get_heap_max()`, rounded to 64 KiB) and end at `0xFFFF0000`. Any access traps. Builds with `-sMAXIMUM_MEMORY` above about 4 GB minus 64 MiB get a clear error from context creation (Claude).
7. **Blocking outside a promising frame under JSPI** (Claude). `cwuacc` links `cwua_jspi.js` (`--post-js`), which wraps Emscripten's promising exports to count active calls. Before blocking, the runtime checks the count. If it is zero, the runtime prints a message naming the problem and the fixes (block below `main`, or `-sASYNCIFY`), then aborts. Abort rather than return an error, because continuing would hit the bare trap. Caveat: while `main` itself is suspended, a main-loop callback still sees a count above zero, so that case still traps.
8. **`cw_context_create` on wasm** creates its own instance for waiting, because emdawnwebgpu has no `wgpuDeviceGetAdapter`/`wgpuAdapterGetInstance` (Claude).
9. **`CWUA_ADAPTER=cpu` on wasm** means `forceFallbackAdapter`. The lavapipe redirection is native-only (Claude).
10. **`cwuacc` with emcc** (Claude):
    - the host pass and the device pass use emdawnwebgpu's headers (`--use-port=emdawnwebgpu`) instead of native Dawn's;
    - Emscripten settings (`-sFOO`) and JS options (`--pre-js` …) are kept out of compile steps, where emcc warns about them (which broke `-Werror` builds). The separate `-s FOO` form isn't supported;
    - linking adds `-sJSPI` unless the user passed `-sASYNCIFY` or `-sJSPI`, and adds `--post-js cwua_jspi.js` for JSPI.
11. **wasm test variants** (Claude): every runtime test and basic sample except `threads` runs three more ways: `wasm` (JSPI, GPU), `wasm-cpu` (JSPI, lavapipe) and `wasm-asyncify` (lavapipe). `tests/wasm/*.c` holds wasm-only tests. Test files can declare `// cwua-test: expect-fail <text>`. The node runner is `tests/wasm/run.mjs`; it passes node's environment through to `getenv`.
12. **Not run on wasm** (Claude): threads (no pthreads build; a context belongs to its creating thread, per the plan), the `make` sample and the driver tests, which check native `cc` behavior.

## M4: Device language

### Findings

1. **Tint links from the Dawn release** (Finding): `libwebgpu_dawn.a` already contains Tint and absl, so `cwua-device` links it directly. Tint's public headers include a Dawn-internal `src/utils/compiler.h` that the release doesn't ship. It only needs three macros, so `device/tint_shim/` provides them. Tint's headers need C++20, so the project now builds as C++20. `cwua-device` grew from 45 MB to 64 MB.
2. **Clang 21 has no `_Float16` on wasm32** (Finding): the plan assumed Emscripten supports it. It doesn't, but `__fp16` with `-fnative-half-type -fnative-half-arguments-and-returns` behaves as a native half type. A sample computation gave bit-identical results to gcc's `_Float16`.
3. **WGSL constant rules** (Findings, checked with Tint):
   - a shift by a constant ≥ 32 and an integer division by constant zero are shader-creation errors, even when the other operand is a runtime value;
   - `2147483647i + 1i` is accepted (concrete i32 constants wrap);
   - `-2147483648i` is rejected (the literal is out of range);
   - `1.0f / 0.0f` is rejected;
   - a `const` array can be indexed with a runtime index;
   - `continue` inside a `switch` inside a loop works;
   - unreachable code is only a warning.
4. **Arrays cannot be immediates** (Finding): Tint rejects arrays in `var<immediate>`. Uniform buffers accept stride-4 arrays (uniform_buffer_standard_layout), and Dawn exposes that language feature.
5. **f16 everywhere tested** (Finding): the RTX 2080, lavapipe and node's Dawn all offer shader-f16.
6. **Tint stops at the first resolver error**, so build-time validation reports one WGSL error (with its notes) per kernel per build.

### Decisions

7. **Validation scope** (Claude):
   - each kernel whose whole call graph is in the file is validated at build time. The module mirrors the runtime's, with each pointer parameter in its own binding and arguments in a uniform buffer;
   - kernels that call device functions from other files are validated only by Dawn at run time. The plan's tentative device-link mapping table was replaced by source markers (next item);
   - the plugin form of `cwua-device` does not link Tint and skips build-time validation.
8. **Source markers** (Claude): every generated WGSL line ends in `// file.c:LINE:COL`. Build-time Tint errors and notes are reported at that C location, with WGSL names translated back to C (`'p_v'` → `'v'`, `'cw_b0'` → the pointer parameter's name, `'f_name_t1234abcd'` → `'name'`). The markers stay in the shipped WGSL, so Dawn and browser error messages, which quote the failing line, point at C too. The cost is larger WGSL strings in binaries.
9. **Linearization** (Claude):
   - side effects inside expressions become pre-statements in C order, with temporaries `t_N`;
   - an assignment or `++` used as a value re-reads its target, and a postfix one saves the old value;
   - a target whose address computation has side effects (`a[i++] += 1`, `a[f()]`) is evaluated once into a WGSL pointer (`let t = &…`), except vector components, which can't be pointed to;
   - when a later operand has pre-statements, an earlier operand with side effects is evaluated into a temporary first, so calls keep their order;
   - orders that are undefined behavior in C are not specified.
10. **`?:`, `&&`, `||`** (Claude):
    - `?:` is `select()` when both branches are side-effect-free scalars or vectors, and an `if`/`else` with a temporary otherwise (struct results, side effects);
    - function calls count as side effects, so `c ? f(x) : g(x)` calls only one function;
    - `&&`/`||` keep WGSL's short-circuit operators unless the right operand has pre-statements; then they become an `if` on a temporary.
11. **`switch`** (Claude):
    - consecutive labels merge into one WGSL case, including `default`;
    - `default: {}` is added when missing;
    - errors: fallthrough after statements (reported at the next label), labels nested inside other statements, statements before the first label, and GNU case ranges;
    - each case is its own WGSL block.
12. **Constants** (Claude):
    - every int, float and half constant expression is folded with Clang's evaluator, so C semantics apply (unsigned wraparound, for example);
    - errors: signed overflow (detected through the evaluator's notes), integer division by constant zero, constant shift counts outside 0–31, and constants that are infinite or NaN in their type;
    - `INT_MIN` is emitted as `i32(-2147483648)`.

    Signed overflow is a CWUA rule rather than a WGSL requirement (Finding 3): keep it or relax it?
13. **Return paths** (Claude): a non-void function that can fall off its end gets a trailing `return T();`, because WGSL requires a return on every path and in C using the value would be undefined behavior. Loops whose condition is constant-true emit no exit test, so WGSL sees that they don't exit.
14. **Loop scoping** (Claude): the body of a `for` with an increment, and of a `do`/`while`, is emitted as its own block. Otherwise its declarations would be visible in WGSL's `continuing` block and could shadow variables used by the increment or condition.
15. **Small translation rules** (Claude): unary minus on `unsigned` is `0u - x`, `++`/`--` on floats is `x = x + 1.0f`, and `long` is accepted where it is 32-bit (wasm32). `char` and `short` value types remain errors, because byte buffers come in M5.
16. **Struct layout** (Claude):
    - the WGSL layout is computed and matched to the host's:
      - `@size` on the previous field moves a field to its host offset;
      - `@align` on the first field covers over-aligned structs;
      - `@size` on the last field covers tail padding;
    - a struct whose layout can't be matched, or that contains `_Bool`, is still usable in device code. Using it in a buffer or as a kernel parameter is an error that says why;
    - packed structs are rejected.
17. **By-value struct, vector, matrix and half kernel parameters** (Claude):
    - the argument block is laid out by WGSL rules;
    - the launch stub is compiled without the user's headers, so it reproduces user struct types field by field with `_Alignas`;
    - arrays in the block force the uniform-buffer path;
    - user structs mark the kernel as needing uniform_buffer_standard_layout. A device without it gets `CW_ERROR_UNSUPPORTED` at launch unless immediates are used;
    - `_Bool` parameters are rejected.
18. **Kernel ABI 2** (Claude): items and kernels carry flags (`CW__F16`, `CW__NO_IMMEDIATES`, `CW__UNIFORM_STD`). Objects built for ABI 1 are refused with a message to rebuild.
19. **Vector and matrix API naming** *(superseded by R5)* (Claude → User): functions are named `cw_<op>_<type>` (`cw_add_float4`, `cw_dot_int3`, `cw_mul_float4x4_float4`) rather than the plan's `cw_add4`/`cw_dot3`, because float, int, uint and half vectors share each arity. The type-generic macros are `cw_<op>` (`cw_add`, `cw_mul` for vectors, m·v and m·m).
    - Vector operations: make, splat, add, sub, mul, div, scale, neg, abs, min, max, clamp and dot. Float and half vectors also have length, normalize, lerp and cross.
    - Matrices are float 2x2, 3x3 and 4x4 only (no half or non-square). They have make, identity, mul and transpose.
    - Components are `.x .y .z .w`. Matrix columns are `m.c[i]`, initialized as `{{c0, c1, …}}`.
    - `include/cwua/vec.h` is generated by `tools/gen-vec.py`.
20. **Intrinsics** (Claude): in the device pass, header functions are declarations annotated `cw_intrinsic:<WGSL template>`. Calls emit WGSL operators and built-ins directly. In the host pass the same functions are `static inline` C. The device pass maps vector and matrix types by their struct tag name.
21. **f16** (Claude):
    - `cw_f16` is `_Float16` where the compiler has it;
    - in the device pass and under emcc it is native `__fp16`. `cwuacc` adds the flags and `-D__CW_NATIVE_FP16__` to emcc's host and stub compiles, so wasm hosts get full half arithmetic;
    - other hosts without `_Float16` get 16-bit storage with `cw_f16_from_f32`/`cw_f16_to_f32`. Device code that does half arithmetic doesn't compile there;
    - device code uses `h` literals. The runtime adds `enable f16;` when any item needs it, requests shader-f16 whenever the adapter offers it, and fails launches of f16 kernels without it (`CW_ERROR_UNSUPPORTED`).
22. **Barriers are device-only** (Claude → User): the plan said host no-ops in libcwua. Instead, calling them from host code or a `__host__ __device__` function is an error, because they mean nothing on the CPU. They are `static inline` no-ops in the host pass only so that device-only bodies compile.
23. **`__workgroup__`** (Claude):
    - it expands to `static` plus an attribute, at file or function scope;
    - initializers are errors (workgroup memory starts at zero);
    - workgroup variables can't be used in host code or in `__host__ __device__` functions;
    - each becomes a `var<workgroup>` item per file.
24. **Constants in device code** (Claude):
    - const-qualified globals with constant initializers, at file scope or as `static const` locals, become WGSL `const` items;
    - an `extern const` defined in another file is an error.
25. **Diagnostics** (Claude): some rejected types (`char`, `long long`) get one error per mention rather than one per declaration.
26. **Tests** (Claude):
    - `run/linearize.c`, `control.c` (switch, return paths, loops), `consts.c`, `structs.c`, `vectors.c`, `half.c` (skips without shader-f16) and `workgroup.c` each compare device results with the same `__host__ __device__` code on the CPU. They run on all six variants;
    - `errors/rejected.c` has one negative test per rejected M4 construct;
    - `errors/wgsl.c` checks that Tint errors and notes map to C lines.

## M5: Pointers, bytes and atomics

### Decisions

1. **Pointer representation** (Claude): a pointer is a storage known at compile time plus a `u32` element offset held in a WGSL variable. Kernel pointer parameters start from their argument-block offset; local arrays, workgroup arrays and constant arrays have offset 0. A pointer variable can be declared without a value. Its first assignment fixes its storage, and assigning a pointer into different storage later is an error, as is a `?:` whose two pointers point into different storage.
2. **Templates and kernel ABI 3** (Claude): a device function with pointer parameters is emitted as a template item (`CW__TEMPLATE`). Its head is `fn $fn{H}$…`, its storages are `$pK$`, and calls of it are `$call{NAME|H|ARGS}$…)`. The format is documented in `cwua/internal.h`.
    - The runtime instantiates templates at device link, once per combination of argument storages, named `NAME_<FNV-1a hash>`. The device pass does the same for build-time validation.
    - A buffer or workgroup array is used directly by name inside the instance. A local array is passed as an extra `ptr<function, T>` parameter, so a function that writes through a pointer works on locals too.
    - Objects built for ABI 2 are refused with a message to rebuild.
3. **Pointer comparison and subtraction are allowed within one storage** (Claude → User): the plan rejected them. Allowing them when both pointers provably point into the same buffer or array costs only an offset comparison, and it covers common C (`for (p = a; p < a + n; ++p)`, `end - p`). Pointers into different storage are still an error. The difference is `i32`, not 64-bit `ptrdiff_t`, so `int n = end - p;` works but `ptrdiff_t n = …` does not.
4. **Addresses of locals** (Claude): a local or parameter whose address is taken anywhere in the function is emitted as `array<T, 1>`. This makes `divmod(a, b, &q, &r)` and `swap(&x, &y)` work. `&workgroup_scalar` is allowed (for atomics) but cannot be passed to a function, because there is nothing to index; use a one-element array.
5. **Rejected pointer forms** (Claude), each with its own message: null pointers and null checks, pointer casts (including `void *`), pointers to struct fields (`&s->a`), pointers into arrays inside structs and into nested arrays, functions returning pointers, pointers stored in arrays or structs, global pointer variables, string literals. A pointer whose initializer was rejected is marked bad, so later uses report nothing more.
6. **Bytes and 16-bit buffers** (Claude): `char` and `short` buffers are `array<u32>` (or `array<atomic<u32>>`), and their offsets count bytes or halfwords. Loads are `extractBits` on the containing word, sign-extending for signed types. A byte view and a word view of one allocation share a binding, so mixing them works.
7. **`char` and `short` are still not value types** *(superseded by R6)* (Claude → User): locals, parameters and return values of these types are errors ("use int or unsigned"). Byte values exist only inside expressions, held in an `i32`/`u32`, and conversions to `char`/`short` wrap as in C. So `unsigned char c = p[i];` must be written `unsigned c = p[i];`. This keeps the rule simple; allowing such locals as 32-bit variables that wrap on assignment would be easy if wanted.
8. **Packed types** (Claude): `cw_u8_4`, `cw_i8_4`, `cw_u16_2` and `cw_i16_2` in `<cwua/vec.h>` are one `u32` on the device. Their components are read with `extractBits` and assigned with `insertBits`. A component assignment is a read-modify-write of the word, which is not atomic; the header says so.
    - Functions: `cw_make_<t>` (from components), `cw_pack_<t>` (from `cw_u32_4`/`int4`/`uint2`/`int2`) and `cw_unpack_<t>`. All keep the low bits of each value.
    - The arithmetic is plain shifts and masks, not `pack4xU8`, which would need a WGSL language feature.
    - There are no type-generic macros for packed types.
9. **Bit casts** (Claude): `cw_f32_as_u32`, `cw_u32_as_f32`, `cw_f32_as_i32` and `cw_i32_as_f32` were added to `<cwua/vec.h>`, as WGSL `bitcast`. Atomic float accumulation (compare-exchange on the bits) needs them, and M6 builds on them.
10. **Atomics** (Claude):
    - `atomic_*_explicit` with `memory_order_relaxed` only, as planned. Plain reads, assignment, `++` and non-explicit operations on `_Atomic` objects are errors that explain the seq_cst problem.
    - Compare-exchange updates `expected` on failure, as C requires. The strong form loops until it succeeds or sees a different value.
    - `cw_atomic_fetch_min_explicit` and `cw_atomic_fetch_max_explicit` (in `cwua.h`) give WGSL's `atomicMin`/`atomicMax`, which C11 lacks. They map to Clang's `__c11_atomic_fetch_min/max`; host code compiled by GCC gets a compare-exchange loop.
    - `_Atomic unsigned char`/`short` support load and store only.
11. **Sub-word atomic stores use a compare-exchange loop** (Claude → User): the plan said `atomicAnd` + `atomicOr` on the containing word. That lets a concurrent reader see the byte as 0, a value nobody stored. A compare-exchange loop on the word is a true atomic store.
12. **Tests** (Claude):
    - `run/pointers.c`: pointer variables, out-parameters, templates over a buffer, a local array and a workgroup array, nested template calls, offset launch pointers;
    - `run/bytes.c`: signed and unsigned byte and 16-bit loads, packed types, byte atomics;
    - `run/atomics.c`: histograms in buffers and workgroup memory, min/max, exchange, weak and strong compare-exchange;
    - `errors/pointers.c`: one negative test per rejected form;
    - the `multifile` sample now calls a pointer-taking library function from another file.

## M6: Device math library

### Findings

1. **GPU drivers simplify floating-point algebra** (Finding, I6.1): both the NVIDIA driver and lavapipe (Mesa's NIR) compiled `(1 + x) - 1` to `x`, and reordered chains like `(a - b) - c`. WebGPU allows this, and Dawn's SPIR-V carries no `NoContraction`. The result is that float-float arithmetic (two-sum, Dekker products, Cody–Waite corrections) silently gives wrong answers: `log1pf` was off by 8 million ULP, and `sinf` of large arguments by up to 800 ULP. WGSL has no `precise` qualifier. Tint itself does not reassociate. The fix is decision 4.
2. **Measured bounds** (Finding): `tests/run/math.c` measures every function over 32768 sampled inputs per function, on all six test configurations (RTX 2080, lavapipe, uniform-buffer path, and three wasm variants in node), against double-precision libm. On the RTX 2080 and the CPU the worst errors are about:
    - 0.5 ULP: `sqrtf`, `divf`, `hypotf`, `cbrtf`, `logf`, `log2f`, `log10f`;
    - 0.9–1.3 ULP: exp, pow and trig (over the full float range);
    - 1.4–2.7 ULP: inverse trig, hyperbolic functions, `erff`/`erfcf`, `tgammaf`/`lgammaf`.

   All of these are within the targets. lavapipe's numbers are the same or slightly better.

### Decisions

3. **One C implementation in a header** (Claude): `<cwua/math.h>` holds every function as `static inline __host__ __device__` C, plus `<cwua/math_tables.h>`, generated by `tools/gen-math-tables.py`.
    - The algorithms use only exact operations (`ldexp`, `frexp`, `floor`, `rint`, bit operations), correctly rounded `+ - *`, and float-float arithmetic with bit-mask splits, so FMA contraction can't break them. `/` appears only where its error is corrected.
    - Host builds need no libm.
    - The generator needs only Python's `Decimal`. It computes 2/π in 24-bit pieces, Taylor tables for erfc from the ODE g' = 2xg − 2/√π, and Chebyshev fits for Γ and lgamma.
4. **`cw__opaque`** (Claude → User): in device code, values whose rounding errors matter pass through `bitcast<f32>(bitcast<u32>(v) | (cw_num_workgroups.x >> 31u))`. This is always v, because WebGPU limits a dispatch to 65535 workgroups, but the compiler can't prove it, so it can't cancel across it.
    - The cost is an integer OR and shift per protected operation.
    - It reads the compute built-in `num_workgroups`, so M7's vertex and fragment shaders will need another source for the opaque zero, such as a uniform.
    - On the host it is the identity: C compilers keep the order unless `-ffast-math` is used. With `-ffast-math` the bounds are void, as the header says.
5. **Full-range trig reduction** (Claude): x times 2/π, in 24-bit pieces whose products are exact as float-float, removing whole quadrants as they appear (a float variant of Payne–Hanek). It is used for every |x| > π/4, so one path serves all arguments.
6. **Bounds per function** (Claude): ≤ 1 ULP for `sqrtf`, `divf` and `hypotf`; ≤ 2 ULP for exp/exp2/expm1/log/log2/log10/log1p/pow and sin/cos/tan/sincos; ≤ 4 ULP for the rest. Inverse trig and hyperbolic functions count as "the rest", as the plan's wording allowed.
    - `lgammaf` is bounded only for x > 0: near its negative roots no fixed relative bound is achievable without special handling. It is still computed accurately in absolute terms there.
    - `roundf`, `fmodf`, `remainderf`, `nextafterf` and `fdimf` are exact.
7. **`cw_fast_*`** *(superseded by R1–R3)* (Claude): device code uses WGSL built-ins (sqrt, rsqrt, div, trig, inverse trig, exp/exp2/log/log2/pow, hyperbolic). On the host these call the accurate functions, which satisfy WGSL's bounds, rather than libm, so the host never needs `-lm`.
8. **`<math.h>` in device code** *(superseded by R1)* (Claude): `fabsf floorf ceilf truncf rintf nearbyintf fminf fmaxf ldexpf frexpf modff copysignf` and integer `abs` translate directly; `copysignf` uses bit operations. The double versions (`floor`) are errors that suggest the `f` version. Other math functions are errors naming `cw_<name>f` (and `cw_fast_<name>f`). `isnan` and friends point to `cw_isnanf`, and `fma` is an error because WebGPU has no guaranteed fused multiply-add.
9. **Unused `static` device functions are not compiled** (Claude): a `static` device function is translated only if emitted code calls it. Otherwise every file including `<cwua/math.h>` would translate and ship all of it. Errors in an unused static device function therefore go unreported, much like an uninstantiated C++ template.
10. **Fixes found along the way** (Claude):
    - The recursion check could blame a function that wasn't recursive.
    - `cwuacc` passed `-l`/`-L`/`-Wl,` to per-file compiles. GCC ignores them, but emcc's Clang rejects them under `-Werror`.
11. **Tests** (Claude): `run/math.c` (the measurement above; the runner gained a `// cwua-test: ldflags -lm` directive for the reference functions) and `errors/math.c` (the `<math.h>` rules).
12. **Serialized context teardown and test timeouts** (Claude): `run.threads.gpu` hung CI on PR #6. It hung in about 40% of runs on the RTX 2080 and never on lavapipe.
    - Stack traces showed a deadlock inside the NVIDIA 620.x driver. One thread's `vkDestroyDevice` joins a driver thread that is waiting on a worker thread that is exiting (thread-local destructors in libEGL_nvidia) while other threads block on the Vulkan loader lock.
    - `cw_context_destroy` now holds a process-wide lock around Vulkan instance and device teardown. That gave 0 hangs in 120 runs.
    - The lock doesn't stop a user's own threads from exiting during teardown, so a narrower variant of this driver race may remain. Worth revisiting on a newer driver.
    - Every ctest test now defaults to a 300 s timeout, so a hang fails CI instead of blocking it.

## Review revisions (after M6)

Changes from reviewing this report. Entries marked superseded above point here.

R1. **`<math.h>` in device code is fast by default** (User). The float functions compile to WGSL built-ins with WebGPU's accuracy (`sqrtf sinf cosf tanf asinf acosf atanf atan2f sinhf coshf tanhf asinhf acoshf atanhf expf exp2f logf log2f powf`), and the host uses libm as usual.
   - Functions without a WGSL built-in call the `<cwua/math.h>` implementation: `expm1f log10f log1pf cbrtf hypotf erff erfcf tgammaf lgammaf`, and the exact `roundf fmodf remainderf nextafterf fdimf` (Claude). Formulas such as `exp(x) - 1` would lose all accuracy near 0, so these functions have no fast form.
   - `<cwua.h>` includes `<cwua/math.h>` for host and device code alike (User), so these functions and `cw_safe_*` need no extra include, and both compiles see the same declarations.
   - `isnan isinf isfinite isnormal signbit` are bit tests (Claude). In device code `<cwua/math.h>` redefines them as Clang built-ins, because musl (Emscripten) defines them with double arithmetic. `sincosf` works too.
   - Double versions and `fmaf` are still errors. Unsuffixed double constants also stay errors (User).
   - Measured default accuracy (32768 samples): on the RTX 2080, `expf` 59 ULP (WebGPU allows 3 + 2|x|), `powf` 41, `logf` 2.5, `sqrtf` 0.9, `sinf` 3.3e-7 absolute on [−π, π]. lavapipe: `expf` 61, `powf` 36, `logf` 1.6, `sqrtf` 0.5.
R2. **No range reduction for `sinf`/`cosf`/`tanf`** (User): they are WGSL's `sin`/`cos`/`tan`. WebGPU bounds them only on [−π, π]; programs needing more reduce the argument themselves or use `cw_safe_sinf`.
R3. **`cw_fast_*` removed; the accurate functions are `cw_safe_<name>f`** (User): `cw_safe_sqrtf divf hypotf cbrtf expf exp2f expm1f logf log2f log10f log1pf powf sinf cosf sincosf tanf asinf acosf atanf atan2f sinhf coshf tanhf asinhf acoshf atanhf erff erfcf tgammaf lgammaf`.
   - The exact functions and the classification functions no longer have `cw_` names; use the `<math.h>` names (Claude).
   - The opaque barrier (M6 #4) is now paid only by `cw_safe_*` calls.
   - There is no fast reciprocal square root (WGSL `inverseSqrt`) any more; programs can write their own if needed (User).
R4. **Confirmed unchanged** (User): M4 #12 (signed overflow in constants is an error), M4 #22 (barriers are device-only) and M6 #9 (unused static device functions are not compiled).
R5. **Vector API naming `cw_<type>_<op>`** (User): `cw_f32_4_add`, `cw_f32_3_cross`, `cw_f32_4x4_identity`, `cw_f32_4x4_mul` (m·m), `cw_f32_4x4_mul_f32_4` (m·v), `cw_u8_4_make/pack/unpack`. The generic macros stay `cw_<op>`.
   - Names that already follow the pattern are unchanged: `cw_dim3_make`, `cw_f16_from_f32`/`cw_f16_to_f32`, `cw_f32_as_u32` and the other bit casts (Claude).
   - Atomics keep C11's names (`cw_atomic_fetch_min_explicit`), and math functions keep `<math.h>`'s (Claude).
R6. **`char` and `short` locals** (User): they are held in an `i32`/`u32` that wraps on every assignment, `+=`, `++` and initialization, as in C.
   - Parameters and return values work the same way (Claude).
   - Still errors: taking their address, arrays of them, struct fields, kernel parameters, workgroup variables.
   - Byte and 16-bit buffers are unchanged: plain stores are errors (User); `_Atomic` stores use the compare-exchange loop (M5 #11, kept after discussion).
   - Test: `run/smallint.c`.
R7. **`cw_size` and `cw_ptrdiff`** (User): `unsigned` and `int` typedefs in `<cwua.h>`, 32-bit on host and device, so they work in shared structs, buffers and kernel parameters. A pointer difference converts to `cw_ptrdiff`.
   - Where `size_t`, `ptrdiff_t`, `ssize_t`, `intptr_t` or `uintptr_t` is 64-bit, device code using it gets an error naming the replacement (Claude). On wasm32 they are 32-bit and work.
   - Inside a function, comparing or subtracting two pointer parameters stays an error (M5 rule, confirmed by User), even if every caller passes the same buffer, because each parameter is its own storage.
R8. **libxml2 is built for lld** (User): `tools/fetch-deps.sh llvm` builds libxml2 2.13.9 (no Python, iconv, zlib or ICU) into the LLVM release's `lib/`, where the prebuilt `ld.lld` finds it through its `$ORIGIN/../lib` runpath. The wrapper and the system-library symlink are gone.
   - This lld only links `cwua-device` when building CWUA. `cwuacc` links user programs with the host compiler.

## M7: Graphics

### Findings

1. **The host pass compiles shader bodies** (Finding). The planned `cw_vertex_field(unorm8x4)`, read as a `cw_f32_4` in the device pass and stored as 4 bytes on the host, broke as soon as a shader used the field: `v->color.x` is not valid C for the host's storage type. A field cannot have two types. Decision 1 replaces it.
2. **WebGPU enum values are the same in Dawn and emdawnwebgpu** (Finding), except Dawn's native-only multi-planar formats. The runtime's format table therefore covers formats 0x01–0x65 for both, and both define all 42 vertex formats (including `snorm10_10_10_2`, which the design's count of 41 had missed).
3. **Clang wraps `f().x` on a struct in a `MaterializeTemporaryExpr`**, even in C (Finding). The device pass rejected it. It mattered as soon as texture loads returned vectors (`cw_texture2d_load(t, p, 0).x`). Fixed in all device code.
4. **Node's Dawn runs the graphics tests** (Finding): the three wasm configurations pass the same render and texture tests as native, read-write storage textures included.

### Decisions

1. **`cw_vertex_unpack`** (Claude, refines the plan's "type macro + unpack"). A `cw_vertex_field(fmt)` member has the format's storage type (`cw_vertex_unorm8x4`, a struct holding `unsigned char v[4]`) in both passes. Shaders read it with `cw_vertex_unpack(v->color)`, a `_Generic` over 42 per-format `cw_vertex_<fmt>_unpack` functions.
   - In a shader it is the attribute the GPU already converted.
   - On the host it is the same conversion in C, so host code can use it too.
   - Using the member any other way in device code is an error that names `cw_vertex_unpack`. All 42 storage types are distinct structs, scalar formats included, so `_Generic` can tell them apart.
   - The device pass no longer replays a host layout: both passes see the same struct. (`include/cwua/graphics.h`, `tools/gen-graphics.py`, `device/emitter.cpp`)
2. **Draw errors** (Claude): `cw_draw` reports argument errors and render pipelines WebGPU rejects at once. Validation errors in a pass's commands are reported at the next synchronizing call, as for launches. `cw_render_pass_end` submits without waiting, so a frame loop never blocks on error scopes.
3. **Zero means default in `cw_draw_config`** (Claude):
   - Stencil read and write masks of 0 mean all bits; to keep the stencil, use the Keep operations.
   - A multisample mask of 0 means all samples, and an undefined depth compare means "always".
   - A write mask of 0 means all channels; `CW_COLOR_WRITE_NONE` writes none.
   - The config-wide `blend` applies only to targets whose format can blend.
   - Targets the fragment shader has no output for get write mask none, so one shader can draw into a pass with more targets.
4. **Pipeline cache key** (Claude): a zeroed struct holding both stages' module pointers, the attachment formats and sample count, and the state structs (chain pointers cleared), compared bytewise. Modules live as long as the context, so their pointers identify shader plus binding key.
5. **Bind groups** (Claude, as proposed in the design): groups 0–1 for the vertex shader, 2–3 for the fragment shader, with an empty group where a stage has nothing; kernels use 0–1. Shaders always take their argument block in a uniform buffer. A buffer binding is read-only when all parameters bound to it point to const. Shaders reuse the kernel module cache, keyed per stage.
6. **Fragment-only operations** (Claude): `cw_discard`, derivatives and implicit-derivative sampling (`_sample`, `_sample_bias`, `_sample_compare`) used outside a fragment shader are compile errors, checked through the call graph like the stage built-ins.
7. **Storage texture access is inferred** from `_load` and `_store` uses (Claude): write-only, read-only or read-write. Storage textures therefore cannot be passed to device functions defined in other files, which is a compile error.
8. **Textures** (Claude):
   - **Default usage** is TextureBinding, CopySrc and CopyDst. Formats that allow it also get RenderAttachment and StorageBinding (BGRA8 storage only with its feature). Multisampled textures get TextureBinding and RenderAttachment.
   - **`cw_texture_view` makes a child `cw_texture`** sharing the WebGPU texture. A texture with views cannot be destroyed (`CW_ERROR_INVALID_VALUE`).
   - **WebGPU views are cached** per texture by dimension, aspect and mip range.
   - **Depth textures bind their depth aspect, stencil-only bindings their stencil aspect.** 32-bit float textures bind as unfilterable unless the device has float32-filterable.
   - **Unknown formats** (outside the table) can be created and bound, but not copied (`CW_ERROR_UNSUPPORTED`).
9. **Texture copies** (Claude): host sources go through `wgpuQueueWriteTexture`. Host destinations go through a pooled staging buffer with rows padded to 256 bytes, then are copied row by row to the caller's layout. Device memory needs `bytes_per_row` to be a multiple of 256, as WebGPU requires, and is copied directly. Depth/stencil copies take the aspect from the region; single-aspect formats default to theirs.
10. **Samplers** (Claude): a NULL descriptor is nearest filtering with clamp to edge. A zero `lodMaxClamp` (with zero `lodMinClamp`) means 32, and a zero `maxAnisotropy` means 1. The binding type follows the descriptor: comparison if it has a compare function, filtering if any filter is linear.
11. **Device features** (Claude): `cw_init_default` requests every texture-format and draw-state feature the adapter offers (compressed formats, depth32float-stencil8, texture-formats tiers, float32 filterable and blendable, RG11B10 renderable, BGRA8 storage, depth clip control, indirect first instance, dual-source blending, clip distances).
12. **Buffers** from `cw_malloc` also have Vertex, Index and Indirect usage (Claude).
13. **Misuse at run time** (Claude): `cw_launch` of a shader and `cw_draw` of a kernel return `CW_ERROR_INVALID_VALUE`. The device pass already rejects calling a shader directly.
14. **`cw_wait_frame`** (Claude, implementing the design): on wasm it awaits `requestAnimationFrame` (`setTimeout` under node) through `EM_ASYNC_JS`, with the same "outside main" check as other blocking calls. Natively it processes WebGPU events and returns.
15. **The device pass reports each error once** (Claude). Types are checked at every use, so a bad varyings struct used by two shaders was reported twice.
16. **Build changes** (Claude): `cwua.h` includes `<webgpu/webgpu.h>`, so the stub compile and the `-verify` diagnostic tests now get the WebGPU include path. The runtime gained `texture.c` and `render.c`, and `launch.c` was reorganized around shared per-stage argument resolution (`cw__resolve_stage`) and a module cache used by kernels and shaders.
17. **The opaque zero in shaders** (Claude, the follow-up M6 #4 asked for): shader entry points set the private `cw_num_workgroups` from a value that is always zero but that the compiler cannot prove: `vertex_index >> 31` in vertex shaders, `frag_coord.x < 0` in fragment shaders. `cw_safe_*` functions therefore keep their bounds in shaders, and `cw_num_workgroups` itself stays a kernel-only built-in.
18. **Tests** (Claude):
    - `run/graphics.c` covers clears and load ops, vertex pulling, attributes with instancing and 16-bit indices, integer targets with flat varyings, depth, stencil with scissor, 4× multisampling with resolve, blending and blend constants, two targets with `__frag_depth__`, a fragment shader writing a buffer, sampling with nearest and linear samplers, culling with `cw_front_facing` and `cw_frag_coord`, indirect draws, depth-only draws, `cw_draw_prepare`, a wrapped encoder, and `cw_wait_frame`.
    - `run/textures.c` covers storage writes and read-write storage, padded and device-memory copies, mip-level and layer views, integer, array and depth textures with a comparison sampler, mismatch errors, compressed formats and wrapped textures.
    - `run/vformats.c` checks one vertex with 20 attributes in every format family against the host conversions.
    - `errors/graphics.c` covers the compile errors.
    - The `examples/basics/triangle.c` sample renders a textured triangle.
    - 166 tests pass on the RTX 2080, lavapipe, the uniform-buffer path and the three wasm configurations.

## M8: Browser validation

### Findings

1. **Both browsers run CWUA headless on the RTX 2080** (Finding): Chrome 159 (Dawn on Vulkan) and Firefox 162 (wgpu on Vulkan) both expose WebGPU and JSPI. All 26 runtime tests and samples pass in Chrome with JSPI, Chrome with Asyncify, and Firefox with JSPI: 78 tests, about 50 s with `-j6`.
2. **Firefox lacks immediates and `uniform_buffer_standard_layout`** (Finding). Kernels taking structs or arrays by value failed with `CW_ERROR_UNSUPPORTED`. Decision 2 removes the failure.
3. **Naga rejects a function ending in an infinite loop** (Finding). WGSL's behavior analysis accepts `fn f() -> i32 { loop { ... return x; ... } }`, as Tint does. Naga (Firefox) requires a final `return`. Firefox's validation error says only "Concrete error is available via `get_compilation_info`".
4. **Firefox 162 lacks the `snorm10-10-10-2` vertex format** (Finding). `createRenderPipeline` throws a `TypeError`, which aborted the program.
5. **A wasm32 size bug in `cw_malloc`** (Finding): its `ROUND_UP` masked with a 32-bit `uintptr_t`, so on wasm the 64-bit size check wrapped to 0. Chrome's `maxBufferSize` of 4 GiB − 4 exposed it: `cw_malloc(maxBufferSize + 1)` succeeded. Fixed.
6. **Math bounds hold on both browsers' GPU stacks** (Finding, I6.1): every function's maximum error in Chrome and Firefox matches native Dawn on the same GPU, except `expm1f` (1.38 ULP, compared with 1.24 natively; the bound is 2). Firefox compiles WGSL through Naga to SPIR-V, a different path from Tint, so this is a second compiler stack on NVIDIA. Other vendors remain unmeasured; the CI machine has one GPU.
7. **Chrome adapter information is empty** (Finding): `CWUA_DEBUG` prints an empty vendor and architecture in both browsers. Firefox hides it on purpose; emdawnwebgpu does not fill it in without the `adapter.info` request either. Cosmetic.

### Decisions

1. **Browser tests** (Claude): `tests/runner.py run --browser chrome|firefox` builds the test for the web (`-sENVIRONMENT=web`) and serves it with `tests/browser/harness.html` from a local HTTP server. It then starts the browser headless with a fresh profile. The page posts the exit status, the output and the WGSL modules dumped to the in-memory file system. The runner validates those modules with tint, as for the other tests. No automation library (WebDriver, Puppeteer) is needed. The variants are `browser-chrome`, `browser-firefox` and `browser-chrome-asyncify`, enabled by `-DCWUA_BROWSER_TESTS=ON`.
2. **Argument blocks in a read-only storage buffer** (Claude): without immediates and without `uniform_buffer_standard_layout`, a kernel or shader whose arguments include structs or arrays gets them in a `var<storage, read>` buffer. Storage layout equals the host layout. This replaces `CW_ERROR_UNSUPPORTED`, at the cost of one more storage buffer binding. `CWUA_NO_STD_UNIFORM=1` forces it for testing (`run.structs.storage-args`, `run.pointers.storage-args`).
3. **A trailing zero `return` in non-void functions** (Claude) unless every path ends in a `return` statement, which is Naga's rule. After an infinite loop Tint calls that return unreachable, but only as a warning in the tint CLI. Dawn does not report it.
4. **Compiler messages in "module rejected" errors** (Claude): when a module is rejected, the runtime appends the error messages from `wgpuShaderModuleGetCompilationInfo` that the validation error lacks. This is how Firefox's errors become readable.
5. **Vertex formats the browser lacks** (Claude): under Emscripten, each vertex format is probed once with a throwaway pipeline in an error scope. `cw_draw` returns `CW_ERROR_UNSUPPORTED` naming the format instead of aborting. `run/vformats.c` draws `snorm10_10_10_2` separately and accepts that result.
6. **Chrome runs without its sandbox** (Claude → User): the SUID helper needs a root-owned binary, and Ubuntu's AppArmor (`kernel.apparmor_restrict_unprivileged_userns=1`) blocks the namespace sandbox. `fetch-deps.sh` deletes `chrome-sandbox`, and the tests pass `--no-sandbox` with `--host-resolver-rules` making every host but 127.0.0.1 unresolvable. Chrome only ever loads the local test page. The alternatives need root on the CI machine: install `chrome-sandbox` root-owned and setuid, or add an AppArmor profile allowing user namespaces for the unpacked Chrome.
7. **Chrome flags** (Claude), each found by measurement:
    - `--enable-features=Vulkan --use-angle=vulkan`: WebGPU on the NVIDIA GPU.
    - `--disable-gpu-compositing`: headless has no Vulkan surface. While the compositor fails over, `requestAdapter` returns null.
    - `--password-store=basic`: without it, profile loading waits about 25 s for a keyring, and every page load waits with it.
8. **Firefox profile** (Claude): `dom.webgpu.enabled` and `gfx.webgpu.ignore-blocklist`, with first-run, telemetry and default-browser prompts off, in a fresh profile's `user.js`.
9. **Browsers are current stable, not pinned** (User): `tools/fetch-deps.sh browsers` asks Google's version history API and Mozilla's download redirect for the current versions. It keeps each version in its own directory, with `chrome-stable` and `firefox-stable` links. A new browser release can therefore break CI without a commit; the version is in the test log.
10. **CI** (User: on pull requests labeled `gfx`): `.gitea/workflows/browsers.yml` runs on `opened`, `synchronize`, `reopened` and `labeled` events. It skips unless the pull request has the `gfx` label. It builds with `-DCWUA_BROWSER_TESTS=ON` and runs `ctest -L browser`.
11. **`errors.c` skips the "no Vulkan drivers" case on wasm** (Claude): a browser chooses its own drivers, and Chrome offers a CPU fallback adapter (SwiftShader), so `CWUA_ADAPTER=cpu` succeeds there.
12. **Safari is untested** (User): there is no macOS runner.

13. **Identifier prefixes are `cw_` and `cw__`** (User): the public API uses `cw_`/`CW_` (formerly `cwua_`/`CWUA_`). Everything private uses `cw__`/`CW__`: the ABI shared with generated code, and runtime internals (formerly `rt_`, `RT_` and bare names such as `ROUND_UP`, `sbuf` or `g_lock`), statics and macros included. Every symbol `libcwua.a` defines now starts with `cw_` or `cw__`. Environment and CMake variables keep `CWUA_` (`CWUA_ADAPTER`, `CWUA_BROWSER_TESTS`), as do the project, tool and file names (`cwuacc`, `<cwua.h>`, `libcwua`). Three runtime internals were renamed to avoid clashing with ABI names: `cw__launch_kernel`, `cw__compiled` and `cw__bound_stage`.

## After M8: faster tests

The suite without browser tests took 36 s at `-j8`. It now takes 18 s at `-j16`, using about 35% less CPU.

1. **Each program is built once per toolchain** (Claude): a `build.<kind>.<name>.<toolchain>` test is a CTest fixture, and every run test of that program reuses it (`runner.py build`, then `run --prebuilt`). The toolchains are native, node-jspi, node-asyncify, web-jspi and web-asyncify. Native programs were built four times (gpu, cpu, uniform, storage-args) and node JSPI programs twice. Chrome and Firefox now share the web build. CTest adds the fixture's build test automatically when a run test is selected with `-R` or `-L`. Build tests are labeled `build`, and web builds also `browser`, so `-LE browser` skips them. The wasm-only tests are now named `wasm.<name>.cpu`.
2. **Native test programs link with LLVM's lld** (Claude) through `-B<llvm>/bin -fuse-ld=lld`, which `cwuacc` passes to the link: 0.07 s instead of 0.37 s with GNU ld on Dawn's static library. The driver and `make` sample tests still use the default linker.
3. **node builds link at `-O1`** (Claude): the C code is still compiled at `-O2`, but Binaryen's post-link `-O2` passes (`wasm-opt`, import/export minification) more than doubled the emcc link (0.96 s → 0.40 s). Browser builds keep `-O2`, so pull requests labeled `gfx` still cover those passes.
4. **CI runs `ctest -j $(nproc)`** (Claude), 16 jobs on the CI machine instead of 8.
5. **GPU device creation serializes** (Finding): 16 processes creating a device on the RTX 2080 at once take 2.5 s, about 0.16 s each, with or without `VK_DRIVER_FILES` restricted to the NVIDIA driver. The suite's 60 or so GPU processes (native and node) therefore set a floor of about 10 s. Lowering it would mean running fewer tests on the GPU, so it stays.

## After M8: one test binary, Unity

The suite without browser tests now takes 3.2 s at `-j16` (from 18 s), and the browser suites 15 s at `-j6`.

1. **Tests share a GPU context** (User): creating a device costs about 0.155 s on the RTX 2080 and 0.04 s to destroy, and the driver serializes it across processes, so one process per test set a floor of about 10 s. The runtime tests are now compiled into one binary, `runtime`, whose tests share one context. The runner creates it before the first test and makes it current before each test. After each test it calls `cw_device_synchronize()`, so asynchronous errors fail the test that caused them. If a test fails, the runner destroys the context and the next test gets a fresh one. `errors` and `threads` make their own contexts, so they are separate binaries.
2. **Unity is the test framework** (User), version 2.7.0, fetched by `tools/fetch-deps.sh unity`. Each test file defines `void test_<file>(void)` functions using `tests/include/cwtest.h` (`OK`, `EXPECT` and `CHECK` on top of Unity's assertions). `tests/unity/gen_cases.py` generates the test table from the sources, and `tests/unity/runner.c` is the `main` (`--list`, `--filter PREFIX,...`, `--shard I/N`).
3. **A few shards per adapter** (User): ctest runs `runtime` as `run.<i>of4.<variant>` (3 shards for browsers, 4 for Firefox), each running every 4th test, plus `run.errors.<variant>` and, natively, `run.threads.<variant>`. `run.storage-args` uses `--filter test_structs,test_pointers`.
4. **Test binaries are built by `cmake --build`** (User), with `cwuacc` custom commands and dependency files, into `build/tests/bin/<toolchain>/`. The `build.*` fixture tests and `runner.py build` are gone. `runner.py run --program P --args "..."` runs a binary and validates its WGSL with tint, as before. wasm objects are compiled once and linked for node-jspi, node-asyncify, web-jspi and web-asyncify, since those settings only matter at link time.
5. **Samples are Unity tests** (Claude): each `examples/basics/*.c` is compiled with `-Dmain=cwt_example_main_<name>` and `-include tests/unity/shared_context.h`, which maps `cw_init_default` to the shared context and makes `cw_context_destroy` do nothing. `test_example_<name>` passes if the sample returns 0. A sample's own `CHECK` exits the process, which fails the whole shard; that is acceptable, since the shard's log names the sample.
6. **wasm exceptions for setjmp** (Claude): Unity's `TEST_PROTECT` uses setjmp. Emscripten's default JavaScript longjmp fails under JSPI, because a suspension cannot cross the `invoke_*` JavaScript frame. Test objects and links use `-sSUPPORT_LONGJMP=wasm`, which works under both JSPI and Asyncify.
7. **`cwuacc` passes code-generating `-s` settings to the compile** (Claude): it treated every `-sX` as a link setting, so `-sSUPPORT_LONGJMP=wasm` never reached the compiler. Settings that change code generation (`SUPPORT_LONGJMP`, `DISABLE_EXCEPTION_CATCHING`, `WASM_LEGACY_EXCEPTIONS`, `MEMORY64`, `SHARED_MEMORY`, `WASM_WORKERS`, `USE_PTHREADS`, `RELOCATABLE`, `MAIN_MODULE`, `SIDE_MODULE`) now go to both compile and link, including the merge of host and device objects.
8. **Asyncify test links use `-sASYNCIFY_STACK_SIZE=65536`** (Claude): with Unity's frames under each test, unwinding `test_graphics` overflowed the default 4 KiB and trapped with `unreachable`.
9. **Clashing symbols renamed** (Claude): kernels `fill` in `events.c` and `textures.c` became `fill_value` and `fill_texture`, and `vs`/`fs` in `vformats.c` became `vf_vs`/`vf_fs`. `memory.c` now tests the no-context errors by clearing the current context instead of running before one exists.
10. **The plugin test builds `examples/basics/vecadd.c`** (Claude) as `plugin.vecadd`, since `saxpy.c` is no longer a whole program.


## M9: Fixes

1. **`cwua-device` no longer translates expressions Clang rejected** (Claude): it crashed on a compound assignment to an invalid expression, such as `p[cw_global_id().x] += 1` (calling a built-in like a function). `expr()` and `effect()` now skip any expression that `containsErrors()`, and `type()` accepts null and dependent types. Only Clang's own error is reported now, without the follow-on "'<dependent type>' is not supported" errors. `tests/errors/invalid.c` covers it.
2. **`cwuacc` reserves 64 KiB for Asyncify's saved stack** (Claude) unless the program passes `-sASYNCIFY_STACK_SIZE`. Emscripten's 4 KiB default trapped with `unreachable` under a few frames with large locals (`test_graphics` under Unity). The asyncify test builds rely on it, so they cover it. Also fixed: `-sASYNCIFY_STACK_SIZE=...` alone counted as `-sASYNCIFY`.
3. **Test files split into Unity cases** (Claude): `graphics.c` (15 cases), `textures.c` (8), `errors.c` (3: adapter selection, kernels and limits on one context, device loss), `memory.c` (3) and `events.c` (2), each case with its own setup and cleanup. The other files test one scenario each and stay single cases. The runtime binary now holds 49 cases instead of 25.
4. **`errors.c` restores the environment** (Claude): it unset `CWUA_ADAPTER` and `VK_DRIVER_FILES`, so its `cpu` and `uniform` variants created their later contexts on the GPU. It now restores both, and `runner.py` sets `VK_DRIVER_FILES` to lavapipe for native `cpu` runs, since the runtime picks the driver once per process.
5. **The thread-teardown driver race did not reproduce** (Finding): on NVIDIA 620.73.04, `tests/stress/teardown_race.c` (one thread creating and destroying contexts while short-lived threads use a shared context and exit) ran about 1,470 context cycles against about 250,000 thread exits without a hang, and the threads test passed 100 runs in a row. The lock stays; the stress program is kept for newer drivers.

## M10: Arenas

### Findings

1. **Arena access costs the same as typed access on GPUs** (I10.1, [R7](../research/r7-arenas.md#cost-i101)). Streaming reads and struct reads through `array<u32>` match typed bindings to within noise on the RTX 2080 and in Chrome. Pointer chasing through arena nodes is as fast as chasing indices through two typed arrays, or faster. lavapipe is about 1.7× slower on chasing. Firefox takes about 2 ms per launch whatever the kernel, so it can't separate them.
2. **An address-space qualifier doesn't fit C** (Finding): Clang rejects `struct node *p = arena;` when `__arena__` is an address space, because implicit conversions between address spaces are errors in C. That made ordinary code fail to compile.

### Decisions

1. **R7 was written alongside the code** (Claude), not strictly before it: the representation questions were settled by building the generator and trying it, and the cost measurements needed the generator.
2. **Pointers are byte offsets in code and device addresses in memory** (Claude). The plan had tentatively proposed offsets in memory too. With addresses, the host builds and reads structures with its own pointer values, and struct layouts match the host's. Converting costs one subtraction against the allocation's address, which travels in the argument block (two words after the offset) and sits in `var<private> cw_bJ_base`.
3. **Arena-ness follows values, not types** (Claude, from finding 2). `__arena__` is a parameter attribute, and a `void *` parameter is an arena. Pointers derived from arena pointers, and pointers read from memory, are arena pointers. A pointer read from outside an arena (a typed buffer of pointers, a local array) points into the function's only arena, and having several arenas is then an error.
4. **Null is `0xffffffff`** (Claude), and only arena pointers can be null. Comparing a typed pointer with `NULL` is an error with that message.
5. **An allocator kernel parameter expands into two buffer parameters** (Claude): the arena (`CW__P_ARENA`) and an `atomic<u32>` state buffer. The stub passes `a.arena` and `a.state`, so the runtime needed no new binding concept. Allocation rounds up to 16 bytes with one `atomicAdd`, returns `NULL` when full, and memory is freed only all at once (`cw_arena_allocator_reset`). Allocators are kernel parameters only for now.
6. **Device functions may return arena pointers** (Claude), into their first arena parameter, checked at each `return`.
7. **Kernel-only** (Claude): vertex and fragment shaders can't take arenas yet. Nothing prevents it except testing.
8. **64-bit constant expressions that fit in 32 bits are folded** (Claude), so `sizeof` arithmetic (`bytes + 3 * sizeof(struct rec)`) works in device code. A 64-bit *variable* is still an error.
9. **ABI 5**: the `CW__P_ARENA` parameter flag and its three-word slot.

Tests: `tests/run/arena.c` covers a host-built list, 300 device-built lists from an allocator (also read back on the host), a 200-node BST built by one invocation and searched by 256 with a `find()` returning an arena pointer, and typed access (casts, byte and vector loads, nested fields and arrays, `&p->field`, arithmetic, comparison, `+=`, `++`, struct copies, `NULL`). `tests/errors/arena.c` covers the errors. All variants pass: native GPU, lavapipe, uniform, node (JSPI, lavapipe, Asyncify), Chrome (JSPI and Asyncify) and Firefox.

## M11: CPU runtime

### Findings

1. **Emscripten fibers don't work under JSPI** (I11.1). `emscripten_fiber_swap` needs Asyncify's unwind and rewind, which a JSPI build doesn't have. Under Asyncify they work.
2. **Under Asyncify, a fiber switch from `main` loses main's return** (Finding). The switch unwinds the C stack up to the JS that called into wasm. When that is `main`, Emscripten's `callMain` sees a return at the first unwind and never exits when `main` really returns: the browser tests hung. Node exited only because its event loop emptied.
3. **Workgroup memory must be cleared per workgroup** (Finding). `__workgroup__` variables are thread-local on the host, and a thread runs many workgroups one after another, so counters kept counting (`test_atomics` on wasm). The GPU zeroes workgroup memory at the start of each workgroup.

### Decisions

1. **One kernel body, two callers** (Claude). The launch stub has a thunk, `cw__h_<kernel>`, that unpacks a frame struct of the launch arguments and calls the user's kernel. `cw__kernel.host` points to it, and `cw__launch` takes the frame. Kernels with texture or sampler parameters have no thunk, and launching them on a CPU context returns `CW_ERROR_UNSUPPORTED`.
2. **Built-ins are thread-local variables set before each invocation** (Claude), in `runtime/builtins.c` (`cw__set_invocation`). Device code is unchanged.
3. **Barriers switch fibers** (Claude). A kernel that may reach a barrier gets the `CW__BARRIER` flag from the device pass (it calls a barrier, or a function not defined in its file). Then each invocation of a workgroup is a fiber: `ucontext` natively, Emscripten fibers under Asyncify. A barrier switches to the next invocation, round by round. Other kernels run their invocations as plain calls, one after another.
4. **Under JSPI, each invocation is its own promising call** (Claude, from finding 1): `cw__jspi_invocation` is a `-sJSPI_EXPORTS` export (`cwuacc` adds it), each call gets its own C stack (`stackSave`/`stackRestore`), and a barrier awaits a promise that resolves when every live invocation has arrived. This needs a stack that can suspend, so a barrier kernel launched outside `main` under JSPI returns `CW_ERROR_UNSUPPORTED`.
5. **Under Asyncify, a barrier launch sleeps first** (Claude, from finding 2). `main` unwinds as for any blocking call. Then JS runs the workgroups through a second export, `cw__asyncify_run`, and wakes `main`. It saves `Asyncify.currData` (main's sleep) and undoes the keep-alive pushes from the fiber switches.
6. **`__workgroup__` variables live in section `cw_wg`** (Claude, from finding 3). On the host they are `static _Thread_local __attribute__((section("cw_wg")))`, and the runtime clears the section before each workgroup. On wasm, `__start_cw_wg`/`__stop_cw_wg` cover it directly. Natively they are the TLS template, and `dl_iterate_phdr` gives this thread's copy (`dlpi_tls_data`). This needs the kernels and `libcwua` in the same ELF module, which a static `libcwua.a` ensures.
7. **Launches on a CPU context are synchronous** (Claude). Copies, events and synchronization need no queue: events complete at once.
8. **Workgroups in parallel natively** (Claude): a thread pool per CPU context (`CWUA_HOST_THREADS`, default one per CPU), with the launching thread working too. A single-workgroup launch runs on the calling thread, which is easier to follow in a debugger. Workgroups run one at a time on wasm.
9. **Device memory is host memory** (Claude): `cw_malloc` is a zeroed 256-byte-aligned allocation, so device pointers are real host pointers, and arenas (including `cw_arena_alloc`, done with C11 atomics) work unchanged.
10. **Compute only** (Claude): `cw_draw`, render passes, textures and samplers return `CW_ERROR_UNSUPPORTED`, and `cw_context_get_device` returns `NULL`.
11. **ABI 6**: `cw__kernel.host`, the `frame` argument and `CW__BARRIER`.

Tests: the runtime binary on CPU contexts natively (`run.*.host`, `run.threads.host`), in node (`wasm-host`, JSPI and Asyncify), and in Chrome (JSPI and Asyncify) and Firefox. These leave out the graphics and texture tests. `tests/run/host.c` runs a kernel with workgroup memory, an atomic and a barrier on a CPU context and on the shared context, both live at once, and checks that graphics calls are unsupported. gdb stops in a kernel, steps it, shows its arguments and `__workgroup__` arrays, and moves to the next invocation at a barrier.

## M12: Device printf and assert

### Findings

1. **WebGPU vertex shaders cannot write to memory** (Finding). A `read_write` storage binding, which atomics need, is a validation error when visible to the vertex stage. So `printf` and `assert` work in kernels, device functions and fragment shaders, but not in vertex shaders: that is a compile error when the vertex shader's file shows it, and `CW_ERROR_UNSUPPORTED` at draw time otherwise. The plan had vertex shaders in scope.
2. **glibc's `assert` has three forms** (Finding): a GNU statement expression (`((void) sizeof (...), __extension__ ({ if (e) ; else __assert_fail (...); }))`), a conditional under `-std=c11`, and musl's (Emscripten) `(void)((e) || (__assert_fail(...), 0))`. The device pass recognizes all three around the `__assert_fail` call.

### Decisions

1. **Records are ids and words** (Claude). A record is its format's id and one word per value (integers as they are, floats as `f32` bits, `%p` as one device address of 1 or 2 words). One `atomicAdd` on the header reserves the whole record, so records never interleave. When it doesn't fit, the header's drop counter goes up instead. The order of output is the order of reservation.
2. **Format ids are hashes** (Claude): FNV-1a of the kind, file, line and text. The stub registers the formats with the object's module, so ids need no link step. Identical formats from a header compiled twice share an id. A real collision prints a warning at startup.
3. **`%s` literals go into the format at compile time** (Claude), formatted with their flags, width and precision. `%p` takes arena pointers and prints their device address: typed pointers have no address on the device. `h` and `hh` are allowed; `l`, `ll`, `z`, `j`, `t`, `L` and `*` are errors. A `double` constant passed to `%f` is narrowed to `float`; a `double` variable is an error, as everywhere in device code.
4. **One print buffer per context, binding 127** (Claude), in group 0 for kernels and group 2 for fragment shaders. It is created at the first launch that prints and counts against the storage-buffer limit. Header: words used, records dropped, two reserved.
5. **Synchronizing calls drain it** (Claude): `cw_device_synchronize`, device-to-host `cw_memcpy` and `cw_event_wait` (and so `cw_context_destroy`). A drain reads the header, then only the used words, then clears the header. Output that is never synchronized is lost, as in CUDA.
6. **Assert records carry the invocation** (Claude): `num_workgroups.x` (zero outside kernels: shaders set it to an opaque zero), workgroup and local ids, and the fragment position. The message names the file, line, function and condition, and the workgroup and thread, or the fragment position.
7. **"Until the error is read" means `cw_get_last_error()`** (Claude). It's a new call that returns and clears the sticky `CW_ERROR_DEVICE_ASSERT`. Until then launches, draws and synchronizing calls return it. `CW_ERROR_DEVICE_ASSERT` comes after `CW_ERROR_INTERNAL` in `cw_result`, so existing values don't change.
8. **On a CPU context, `printf` and `assert` are the host's** (Claude): output appears at once and a failed assert aborts, so a debugger stops there.
9. **Output streams can be redirected for tests** (Claude): `cw__set_print_streams` (internal). The tests capture with `open_memstream`, which works natively and on wasm.
10. **ABI 7**: `cw__module.fmts`, `CW__PRINT` and `CW__PRINT_BINDING`.

Tests: `tests/run/printf.c` covers every conversion with flags, widths and precisions (kernel and device function), 200 invocations each printing (drained by a copy), a 64-byte buffer dropping 60 of 64 records, a failed assert (message, sticky launches and syncs, `cw_get_last_error`, recovery), an `NDEBUG` assert removed, and a fragment shader printing. `tests/errors/printf.c` covers the errors. All variants pass: native GPU, lavapipe, uniform, CPU runtime (kernels only), node (JSPI, Asyncify), Chrome (JSPI, Asyncify) and Firefox.

## M13: Link-time checks

### Findings

1. **Weak device functions did not link** (Finding): each object defining one also defined a strong link anchor `__cw_devfn_<name>`, so two files with the same weak function failed with "multiple definition of `__cw_devfn_<name>`". Anchors are weak now. A weak definition still pulls in its archive member.
2. **Conflicting definitions are rare after the linker** (Finding). Two strong definitions of a device function or constant already fail as duplicate host symbols. Structs can't conflict, because their WGSL names carry a hash of their layout. What's left is weak (and similar) functions. So the check is cheap insurance, and the test uses weak functions.
3. **C rejects mismatched varyings in one file** (Finding): `cw_draw` passes the vertex output to the fragment stub, so differing types are a C type error. A link-time mismatch needs the drawing file to see a different definition of the shared type than the shader's file did. The test does exactly that.

### Decisions

1. **The note is plain bytes in the object** (Claude): a string between `\001CWUA-NOTE-1` and `\001CWUA-END`, in a used `static const char` array in the stub. ELF and wasm objects both store it verbatim, so `cwuacc` finds it by scanning the file with no object-format reader. Archive members are read with a small `ar` reader (GNU, BSD, thin). The note costs a few hundred bytes per object in the program.
2. **Note lines** (Claude): `I` items (name, hash of the WGSL, definition location), `C` calls between device functions (caller, callee, call location, callee's declaration location), `S` shaders (stage, name, I/O type, varyings), `W` shader pairs drawn together (found from the `cw_draw` expansion).
3. **Used archive members come from the linker map** (User): `cwuacc` adds `-Wl,-Map=<temp>` (GNU ld, lld and wasm-ld all accept it) and takes every `lib.a(member)` it names. If the program passes its own `-Map=`, that file is read. With another `-Map` spelling, the checks are skipped.
4. **The checks run after a successful link** (Claude). If one fails, the output file is removed and `cwuacc` exits 1, like a linker error.
5. **A missing device function is explained after the linker fails** (Claude). Its anchor is undefined, so the link fails first; `cwuacc` then finds `__cw_devfn_<name>` in the linker's "undefined" lines, and names each call and the declaration. It searches the command-line objects and every member of the command-line archives and `-l` libraries found on `-L` paths, since there's no map.
6. **Only recursion spanning files is reported at link** (Claude). Cycles within one file are already compile errors.
7. **Programs linked without `cwuacc` keep the runtime's checks** (as planned).

Tests: `driver.linkcheck` and `driver.linkcheck.wasm`. They cover recursion across two objects, and through an archive member; an unused archive member that isn't checked; a weak function defined differently; a missing function; and mismatched varyings. Each error names both locations. The rest of the suite still links: 79 tests pass.

## M14: Inline WGSL

### Findings

1. **Locals used only in WGSL are unused to the host compiler** (Finding). The host pass can't see names inside the WGSL string, so `-Werror=unused-variable` builds need `(void)x;`. `cwua.h` says so.
2. **Users see generated member names** (Finding). Struct fields are `m_<field>` in WGSL, so inline WGSL writes `$p.m_count`. Translating `.count` would mean parsing WGSL expressions; documenting the prefix was simpler.

### Decisions

1. **`cw_wgsl("...")` is a call to a declared device function** (Claude), `__cw_wgsl`, which the emitter turns into statements. It must be a statement and take a string literal (adjacent literals are joined, `\n` splits lines). Each line gets the statement's `// file.c:L:C` marker, so Tint's errors point at the `cw_wgsl` line.
2. **`$name` resolution order** (Claude): an explicitly bound parameter (`b_x`, `u_x`, `h_x`), a parameter or local seen so far (`v_x`), a built-in (`$cw_global_id`), then a file-scope name: a constant or `__workgroup__` variable, a typedef or struct tag (its WGSL type), or a device function without pointer parameters (called by its generated name, and counted as a call for dependencies and recursion checks). `$$` is a literal `$`. Pointers, `char`/`short` and atomics are errors. Locals are looked up by name in the order seen, not by C scope; a name used out of scope fails in Tint instead.
3. **Light parsing of the WGSL** (Claude): the device pass checks brackets balance (outside comments) and every `$name` resolves. The rest is Tint's job, which validates kernels whose call graph is complete in the file, at build time.
4. **The `.wgsl` file holds `fn main()` and helpers** (Claude). The body of `fn main` becomes the kernel's or shader's body; its signature is ignored, so a shader writes `fn main() -> $VsOut` for readability. Everything else in the file is one item, `cw_wgsl_<kernel>`, at module scope. Helper names are the user's to keep unique; generated names start with `cw_` or one or two letters and `_`. The file is loaded into Clang's source manager, so errors (from `$name` or Tint) point at `file.wgsl:line:col`.
5. **`cw_wgsl_file` goes on a kernel or shader declaration** (Claude). The declaration defines the kernel, so it belongs in one `.c` file, like a definition. It's found next to the file containing the declaration, then in the `-I` directories. Device functions use `cw_wgsl` statements instead (a file body for them would need a calling convention).
6. **Dependency files** (Claude): the stub lists the files read as `// CWUA-DEP <path>` lines, and `cwuacc` appends a rule for them (and empty rules, like `-MP`) to the host pass's `.d` file, with `-MF`/`-MT` honored.
7. **A C body is optional** (as planned). With one, CPU contexts run it and GPUs run the file. Without one, the kernel's `host` is NULL and its new flag `CW__WGSL_BODY` makes the launch on a CPU context return `CW_ERROR_UNSUPPORTED` with that reason. A `cw_wgsl` statement reached on a CPU context makes the launch return `CW_ERROR_UNSUPPORTED`, naming the file and line; `#ifdef __CW_DEVICE__` gives the C alternative.
8. **What a bound parameter becomes** (Claude). A pointer becomes `var<storage>` `array<T>`, read-only when `const` or in a vertex shader. It's bound from the pointer to the end of its allocation, so the pointer must be aligned to `minStorageBufferOffsetAlignment` (256 on CPU contexts too, so programs behave the same). A value becomes `var<uniform>`, with its bytes after the argument block's own fields and its own small uniform buffer per launch. A texture or sampler keeps its WGSL type. Arenas can't be bound explicitly.
9. **Kernels can mix, shaders can't** (Claude). A kernel's runtime-bound buffers and values keep group 0 and its textures group 1, so bound parameters must use other groups (checked at compile time). A shader binds all its parameters or none: the runtime's shader groups (vertex 0–1, fragment 2–3) are whole groups. When drawn together, the two shaders must use different groups, checked at `cw_draw` (`CW_ERROR_INVALID_VALUE`). Binding 127 of the print group (0 for kernels, 2 for fragment shaders) is reserved.
10. **The runtime's layouts are per absolute group** (Claude). `cw__compiled.bgl[4]` is indexed by group, gaps get the empty layout and bind group, and a fragment shader's own layouts now sit at 2 and 3 instead of being moved there by the draw. Explicitly bound parameters carry `group` and `binding` in `cw__param` with the flag `CW__P_EXPLICIT`, and their declarations go in `handles_decl`. **ABI 8.**

Tests: `tests/run/wgsl.c` covers inline statements in a kernel and a device function (locals, a struct type, a static device function, built-ins, `$$`); a kernel with no C alternative (42 on GPUs, `CW_ERROR_UNSUPPORTED` on CPU contexts); a kernel mixing runtime-bound and bound parameters, including a bound pointer at element 64 and a misaligned one; `.wgsl` file kernels with and without a C body, with helpers before and after `main`; a bound storage texture; and a vertex shader from a file with a fragment shader binding a uniform and a buffer, plus a draw rejected because both shaders use group 2. `tests/errors/inline_wgsl.c` covers the errors, and `driver.cc_compat` checks the dependency file, a `make` rebuild after editing the `.wgsl` file, and errors at lines of the `.wgsl` file. All 80 tests pass: native GPU, lavapipe, uniform, CPU runtime, node (JSPI, Asyncify), Chrome and Firefox.

## M15: SIMD vector math on the host

M15 was added by the user before the release, which moves to M16 (User).

### Findings

1. **Lane-wise SIMD matches plain C exactly, with care** (Finding). Arithmetic is the same IEEE operation per lane. SSE's `minps`/`maxps` are exactly `a < b ? a : b` and `a > b ? a : b`, NaNs and signed zeros included. WebAssembly's `pmin(b, a)` and `pmax(b, a)` are too. NEON's `vminq`/`vmaxq` are not (NaN and -0), so NEON uses compare and select. `clamp` is two compare-and-selects, which match the C conditionals even when `lo > hi`.
2. **The scalar `abs` disagreed with WGSL** (Finding): `a < 0 ? -a : a` keeps -0 negative, while WGSL's `abs` and the SIMD sign-clearing don't. The plain C version uses `fabsf` now.
3. **Compiler contraction is the one difference** (Finding). On AArch64, Clang fuses the plain C's multiply-adds into FMA by default (`-ffp-contract=on`), so dot products and matrix products can differ by an ULP from the SIMD version, which doesn't fuse. The test compiles with `-ffp-contract=off` and sees bit-identical results on every target. Built with fusion, it reports the ULP differences, which shows the comparison is sensitive.
4. **Speed** (Finding): a loop of `float4x4 × float4`, `add`, `normalize` and `dot` takes 5.6 ns per iteration with SSE2 against 7.7 ns plain (Clang -O2, which already vectorizes some plain code), and 7.8 against 12.5 ns on wasm in node. The gain is modest because single 4-wide operations are short and `sqrt` and division dominate.
5. **AArch64 can be tested without root** (Finding): `apt-get download` and `dpkg -x` unpack qemu-user and an AArch64 libc and libgcc. The pinned Clang and lld build static AArch64 programs against them, which run under `qemu-aarch64`.

### Decisions

1. **Instruction sets** (Claude): SSE2 on x86-64, the baseline every x86-64 CPU has, with SSE4.1 (`pmulld`, `pminsd`, `blendv`) and SSSE3 (`pabsd`) when the build enables them; NEON on AArch64 only, since 32-bit NEON has no float division; SIMD128 on wasm with `-msimd128`. The choice is made at compile time from the compiler's target macros. There's no runtime dispatch, since everything is inline.
2. **No AVX and no FMA** (Claude). The types are 4 lanes wide, so 256-bit AVX would only help batched work, which these functions don't do. FMA would round differently from plain C.
3. **Bit-identical results are the contract** (Claude). Sums (dot, length, normalize, matrix × vector) add lanes in the plain C's order, so SIMD and plain C agree. `cwua.h` users get the same numbers whichever path compiles.
4. **What stays plain C** (Claude): constructors (`make`, `splat`), which compilers already turn into vector moves; integer division (no SIMD instruction); packed types; bit casts. Half vectors were plain C at first; see the follow-up below.
5. **`CW_SIMD` and `CW_NO_SIMD`** (Claude). `CW_SIMD` is defined as the instruction set's name, so programs and tests can tell; `CW_NO_SIMD` before `cwua.h` forces plain C. The SIMD layer is private (`cw__vf`, `cw__vi`, `cw__addf`, ...).
6. **The wasm tests build with `-msimd128`** (Claude), so node, Chrome and Firefox run the SIMD path. `cwuacc` passes the flag to the host compiler as given. It doesn't add the flag itself, since a program's flags are its own choice. All current browsers support SIMD128.
7. **`tools/fetch-deps.sh arm64`** (Claude) fetches qemu-user and the AArch64 sysroot from the host's apt archive. Like `browsers`, it isn't pinned, because the archive keeps only current versions. CI fetches it. Without it, the AArch64 test is skipped with a message.

Tests: `simd.sse2`, `simd.sse41`, `simd.avx2` (on CPUs with AVX2), `simd.gcc`, `simd.neon` (qemu) and `simd.wasm` (node). Each builds `tests/simd/ops.c` twice, with SIMD and with `CW_NO_SIMD`, runs 106 operations over 400 inputs each (including NaN, infinities, signed zeros, denormals, `INT_MIN`), and compares every result bit for bit. It also checks that `CW_SIMD` names the expected instruction set. The runtime tests use SIMD too: `vectors.c` fails to compile on x86-64, AArch64 and wasm if `CW_SIMD` isn't defined. All 86 tests pass.


### Follow-up after review

1. **`$x.count` in inline WGSL** (User). After a `$name`, struct fields are written as in C, and the device pass adds the `m_` prefix by following the C type through `.field`, `[...]` (pointers, arrays and bound buffers) and `(...)` (`$S(1).n`, `$f(x).n` for types and device functions). It also drops a matrix's `.c` (`$m.c[1]` becomes `m[1]`). Vector swizzles and packed types are left as written. An unknown field is an error naming the struct. WGSL text not reached from a `$name`, including `cw_wgsl_file` bodies, still uses `m_<field>`.
2. **SIMD for half vectors** (User asked; Claude chose the details). Every path rounds each operation to f16 once, as WGSL's f16 and f16 hardware do:
   - With the Armv8.2 FP16 extension, the lanes are native f16 (`float16x4_t`).
   - With x86 F16C, or on any AArch64, the lanes are f32 holding f16 values and are rounded back to f16 after each operation. That gives the f16 result exactly, because f32's 24 bits are enough for double rounding to be harmless with 11-bit f16.
   - The plain C now casts every intermediate result to `cw_f16`. Before, Clang and gcc on x86 kept `_Float16` intermediates in float, so `dot`, `lerp` and `cross` rounded once at the end, and the result depended on the compiler.
   - `CW_SIMD_HALF` names the path (`"f16c"`, `"neon"`, `"neon-fp16"`).
   - WebAssembly and x86 without F16C stay plain C. wasm SIMD128 has no f16 conversion.
   - AVX-512 FP16 isn't used: this machine lacks it and qemu can't emulate it, so it couldn't be tested.
3. **Speed** (Finding): a `half4` add, lerp and dot loop takes 10.3 ns with F16C SIMD against 14.2 ns plain C (`-march=x86-64-v3`). Without F16C both take about 280 ns, because the compiler converts f16 through library calls. The header recommends `-mf16c` where half math matters.

Tests: the SIMD comparison now also covers `half2`/`half3`/`half4`, 149 operations in all. Two variants are new: `simd.gcc-v3` (gcc with F16C) and `simd.neon-fp16` (native f16 under qemu). The expected strings include the half path (`sse4.1+f16c`, `neon+neon-fp16`). Removing one of the f16 roundings makes the comparison fail, as expected. `errors/inline_wgsl.c` and `run/wgsl.c` use C field names. All 88 tests pass.
4. **`cw_binding` only with `cw_wgsl_file`** (User). Outside a WGSL file body the compiler chooses the bindings, so hand bindings only added collision rules: groups the runtime uses, all-or-none for shaders, and the printf binding. They are now an error there, and those rules are gone. Inline `cw_wgsl` used `cw_binding` to reach pointer memory. Instead it now indexes pointer parameters and variables directly: `$p[i]` becomes the element in the runtime's buffer at `p`'s offset, followed by any C field access. It works for 32-bit and larger elements; arena pointers and byte or halfword elements are compile errors. The runtime still supports bound groups next to its own, and the draw-time check that two shaders' groups are disjoint stays, since a WGSL file shader can be bound in any group.

## Vector type names

The user decided this after M15. Vector, matrix and packed types are named `cw_<WGSL scalar>_<shape>`: `cw_f32_4`, `cw_i32_3`, `cw_u32_2`, `cw_f16_4`, `cw_f32_4x4`, `cw_u8_4`, `cw_i8_4`, `cw_u16_2` and `cw_i16_2`. The scalar `cw_half` is now `cw_f16`, and functions follow the types: `cw_f32_4_dot`, `cw_f32_4x4_mul_f32_4`, `cw_f16_from_f32`, `cw_f32_as_u32` and `cw_f32_dpdx`.

What stays the same:
- the `cw_` prefix, per the project's prefix rule;
- the generic macros (`cw_dot`, `cw_mul`, ...);
- `cw_dim3`;
- the WebGPU vertex-format wrappers (`cw_unorm8x4`, ...), whose names are WebGPU's own;
- `CW_HAVE_FLOAT16`.

The old names are gone, not kept as aliases, since nothing has been released. Earlier sections of this report use the new names too.

## Repository layout and editor support

1. **`samples/` is now `examples/`** (User). The CTest names (`example.multifile.*`), the runner mode, the Unity case names (`test_example_<name>`) and the paths in the docs follow. Wording elsewhere in this report keeps "sample".
2. **`.clangd`** (User asked; Claude chose the approach) points clangd at `build/compile_commands.json`, which CMake now exports.
   - The tests and examples are really built through `cwuacc` custom commands, so they wouldn't otherwise have entries. A never-built object library, `cwua-editor`, gives them entries with their real include paths: `include/`, `tests/include/`, Unity and Dawn.
   - Headers borrow a nearby file's flags.
   - Paths stay out of `.clangd`, because the dependency cache's location differs per machine.
   - `clangd --check` resolves `tests/run/wgsl.c`, `examples/basics/triangle.c` and `include/cwua.h` without errors.
3. **`tests/diag/` is now `tests/errors/`** (User). The CTest names and label (`errors.<file>`, `-L errors`) and the runner mode follow. These tests compile code that must fail, and `-verify` checks each `expected-error` comment. They don't clash with the runtime test binary `run.errors.*`, which checks runtime error codes.

## M16: Single-header cwua.h

`cwua.h` at the root of the repository is now all of CWUA's C side, about 8,300 lines. `include/` and `runtime/` are gone.

### Findings

1. **The runtime merged into one translation unit with two name clashes** (Finding): two file-static mutexes named `cw__lock` and two `cw__on_map` callbacks. They are now `cw__registry_lock`, `cw__module_lock` and `cw__on_texture_map`.
2. **gcc had never compiled the runtime** (Finding). It warns about comparing the section-boundary arrays (`__start_cw_wg == __stop_cw_wg`); they are now compared as pointers. gcc's `-pedantic` rejects `__VA_OPT__` before C23, which the draw macros already used, so the header test uses `-Wall -Wextra` without `-pedantic`.
3. **Users compiling with `-Wextra` used to get hundreds of unused-parameter warnings** from the host stubs of the graphics functions. The stubs now cast their parameters to void, and the header test checks `-Wall -Wextra -Werror` with Clang and gcc.
4. **First build** (Finding): every variant compiles from an empty cache in about 6 s of wall time during a full `-j16` build (native, two node optimization levels, browsers). After that the cached objects are reused.

### Decisions

1. **Layout** (User): the definitions inside `#ifndef CWUA_H`. Then, outside that guard, the implementation inside `#ifdef CWUA_IMPLEMENTATION` and `#ifndef CWUA_IMPLEMENTED`. The sections, in order:
   - the API;
   - the vec and graphics regions;
   - the internal ABI;
   - math with its tables region;
   - then, in the implementation part, the runtime declarations and one section per former runtime file.
2. **`cwuacc` compiles the implementation** (User), so programs never define `CWUA_IMPLEMENTATION`.
   - It compiles `/dev/null` with `-include cwua.h`, so the compiler treats `cwua.h` as a header and doesn't warn about unused static functions. Flags are `-std=gnu11 -D_GNU_SOURCE -DCWUA_IMPLEMENTATION -w`.
   - It adds the link command's `-O`, `-g`, `-fsanitize`, `-m`, `-pthread`, PIC, target and sysroot flags, defaulting to `-O2`.
   - On wasm it adds `--use-port=emdawnwebgpu`.
3. **Cache** (Claude): `$CWUA_CACHE_DIR`, `$XDG_CACHE_HOME/cwua` or `~/.cache/cwua`.
   - Objects are named by an FNV-1a hash of `cwua.h`'s contents and the full compile command.
   - Parallel links take an `flock` on `<object>.lock`, so the first one compiles while the others wait. Each object is written under a temporary name and renamed into place.
   - Without a usable cache directory the object is built in the link's temporary directory.
4. **Builtins in the implementation** (Claude): `CW__BUILTIN` drops `const` when `CWUA_IMPLEMENTATION` is defined, so the runtime defines `cw_global_id` and the others with the declared types. Before, a separate file had to avoid including `cwua.h`.
5. **Generated regions** (Claude): `tools/region.py` writes a generator's output between `BEGIN GENERATED <name>` and `END GENERATED <name>` markers. Running all three generators reproduces `cwua.h` byte for byte.
6. **Build tree** (Claude): CMake copies `cwua.h` into `build/include/`, mirroring the install, which is where `cwuacc` looks. Test objects and links depend on that copy, so editing `cwua.h` rebuilds them, and the new hash makes `cwuacc` compile a new runtime. `cwua_jspi.js` moved to `driver/`, and CMake copies it to `lib/wasm32/`.
7. **Requirements** (User): C11 and system headers. The implementation needs `_GNU_SOURCE`, for `mmap` flags, `ucontext` and `dl_iterate_phdr`, and stops with an `#error` without it. Only `cwuacc` compiles it, and it defines `_GNU_SOURCE`.

Tests:
- `driver.header` is new:
  - user code including `cwua.h` twice under `-std=c11` and `-std=gnu17` with `-Wall -Wextra -Werror`, with Clang and gcc;
  - the implementation with `-Wall -Wextra -Wno-unused-parameter -Werror`, with Clang, gcc and emcc;
  - a file defining `CWUA_IMPLEMENTATION` that includes the header twice.
- The SIMD tests include `cwua.h` now.
- An installed `cwuacc` built and ran `examples/basics/vecadd.c`.
- All 89 tests pass.

## M17 planning: raw WebGPU textures and samplers

M17 is planned and the release moves to M18 (User). The full scope is in the [plan](plan.md#m17-raw-webgpu-textures-and-samplers).

### Findings

1. **WebGPU has no getters for views or samplers** (Finding). Dawn's `webgpu.h` has `wgpuTextureGet*` but no `wgpuTextureViewGet*` or `wgpuSamplerGet*`. So CWUA can't check a raw view against its parameter, and bind group layouts have to come from the shader.
2. **Keying a cache on raw `WGPUTexture` pointers is unsafe** (Finding). WebGPU doesn't report when a texture is released, so a new texture can reuse an old pointer and match a stale cache entry. That was the main reason for today's `cw_texture` handle.

### Decisions

1. **The low-level API is the default and uses raw WebGPU types** (User). Kernels and shaders take `WGPUTextureView` and `WGPUSampler`, which the program creates and releases.
2. **Attributes give the WGSL type of raw parameters** (Claude → User): `cw_texture_type(dim, sample)`, `cw_storage_texture_type(dim, format[, access])` and `cw_sampler_type(filtering | nonfiltering | comparison)`. A sampler without the attribute is a filtering sampler. A texture without one is a compile error.
   - Storage-texture access stays optional and inferred from uses, as today (Claude). The first proposal required it, but M7 already infers it.
3. **The high-level API is opt-in** (User): `cw_texture` becomes a value struct `{ WGPUTexture texture; WGPUTextureView view; }`. The typedef shorthands (`cw_texture2d`, `cw_sampler`, ...) mean a raw type plus the matching attribute, with a new `cw_sampler_nonfiltering`.
4. **Both spellings can be mixed in one kernel or shader** (User), since they're the same type.
5. **A registry of the views `cw_texture` hands out** (Claude → User). It gives those views today's checks and named errors, and binds a view of the shape the parameter needs, such as cube or depth-only, from a cache. Raw views the program made pass through untouched.
6. **Render-pass attachments** (User) need a format and sample count with raw views. Both can be left out for registry views.
7. **`CWUA_VALIDATE=1`** (Claude → User) wraps bind-group creation in WebGPU error scopes, so validation errors from raw views name the kernel or shader and the parameter.

## M17: Raw WebGPU textures and samplers

Kernels and shaders now take `WGPUTextureView` and `WGPUSampler`. `cw_texture` is an opt-in `{texture, view}` pair on top.

### Findings

1. **The shorthand types were never checked against each other** (Finding). Every texture shorthand was a typedef of one handle type, so passing a `cw_texture_cube` to `cw_texture2d_load` compiled, and Tint rejected the generated WGSL. Raw types make this more likely, so the device pass now compares the argument's and parameter's texture or sampler type at every call.
2. **A depth texture can't pair with a filtering sampler** (Finding). WebGPU only lets depth textures pair with non-filtering and comparison samplers. The old runtime got the sampler's binding type from its descriptor (nearest filtering meant non-filtering). With raw samplers it comes from the shader instead, so a plain `cw_sampler` used to sample a depth texture binds as non-filtering.
3. **Shader-derived float filterability covers the old cases** (Finding). A float texture that is only loaded binds as unfilterable float. WebGPU accepts filterable formats and depth formats there too, so formats such as `r32float` work without the float32-filterable feature unless they're sampled with a filtering sampler.

### Decisions

1. **How a texture's and sampler's binding types are inferred** (Claude). The device pass's pre-pass (now `HandlePass`, which used to infer only storage access) also records which textures each sampler samples, through device-function calls.
   - A sampler used with a depth texture is non-filtering.
   - A float texture sampled with a filtering sampler is filterable float; every other float texture is unfilterable float.
   - A `cw_wgsl_file` body can't be inspected, so its float textures are filterable when the function has a filtering sampler parameter.
   - Two new parameter flags carry this, `CW__P_FILTERED` and `CW__P_NONFILTERING`, and the ABI is now 9.
2. **Attributes** (Claude → User). Each macro passes its arguments to the attribute as one string, `"cube,f32"`, which the emitter parses. That keeps `2d` and `rgba8unorm` as plain words in the source.
   - `cw_storage_texture_type` takes an optional access.
   - Errors are reported for an unknown dimension, sample type, format, access or sampler kind.
   - Errors are also reported for an attribute on a parameter that already has a shorthand type, for an attribute on the wrong raw type or on a non-handle, and for a declared access the code exceeds.
3. **API** (Claude).
   - `cw_texture_wrap`, `cw_texture_get_texture`, `cw_texture_get_format` and `cw_sampler_destroy` are gone. The program uses the struct's fields and `wgpuSamplerRelease`.
   - `cw_memcpy_to_texture` and `cw_memcpy_from_texture` take a `WGPUTexelCopyTextureInfo` and an optional `WGPUExtent3D`, in which zeros mean "to the edge", sized with `wgpuTextureGet*`. An unset aspect means "all".
   - `cw_texture_write` and `cw_texture_read` keep the region form, relative to a `cw_texture_view`'s first level and layer.
   - The colour and depth attachments lose `texture` and `resolve_texture`.
4. **Registry** (Claude → User): an open-addressing hash table in the context, from a `cw_texture`'s view to its record.
   - A `cw_texture`'s own view covers all of its mip levels and layers, and is 2D-array when it has more than one layer.
   - At a launch or draw, a recorded view gets the old checks and is replaced by a cached view of the parameter's dimension and aspect, with a single mip level for storage textures.
   - In a render pass, a recorded view gets a single level and layer, and the attachment's format and sample count come from the record.
   - Functions given a `cw_texture` that isn't recorded, such as a raw pair or one already destroyed, fail with "not a cw_texture of the current context".
   - `cw_render_pass_wrap` now takes the context lock, since it reads the registry.
5. **`CWUA_VALIDATE=1`** (Claude → User).
   - The context reads it when created.
   - Each texture and sampler argument is bound alone, in a one-entry bind group inside an error scope, and the runtime waits for the result.
   - The error reads like "kernel probe: texture argument 't': …".
   - It is slow, being meant for debugging, and it checks `cw_texture` views as well.
6. **Examples** (Claude): `triangle.c` uses `cw_texture`, and the new `triangle_raw.c` draws the same image with WebGPU objects only.

Tests:
- New in `textures.c`:
  - raw objects for everything, with the raw and shorthand spellings mixed in one kernel;
  - a cube bound from a 6-layer `cw_texture`;
  - the depth and stencil aspects of one depth-stencil `cw_texture`;
  - `r32float` sampled with a non-filtering sampler, in both spellings, and with a filtering one, which needs float32-filterable;
  - a comparison sampler in a filtering slot, reported by WebGPU at the next synchronization;
  - `CWUA_VALIDATE=1` naming the parameter;
  - `cw_texture` functions rejecting raw views.
- New in `graphics.c`: `test_graphics_raw`, which draws with a raw target, texture and sampler, and needs the raw view's format.
- New in `tests/errors/graphics.c`: the attribute and type-mismatch errors.
- All 89 CTest tests pass, including both browsers. The generators still reproduce `cwua.h` byte for byte.

## M18 planning: command encoders and render passes on the thread

M18 is planned and the release moves to M19 (User). The full scope is in the [plan](plan.md#m18-command-encoders-and-render-passes-on-the-thread).

### Decisions

1. **The current command encoder is thread-local** (User), like the current context, so `cw_launch` and the copy functions keep their signatures. This replaces the `cw_dispatch(WGPUComputePassEncoder, ...)` that was first proposed.
2. **Names** (User).
   - High-level: `cw_begin`, `cw_submit`, which submits and releases the encoder, and `cw_abort`, which releases it without submitting.
   - Low-level: `cw_set_command_encoder` and `cw_get_command_encoder`.
   - `cw_submit` and `cw_abort` return an error for the program's own encoder, since CWUA never finishes or releases it (Claude → User).
3. **Compute passes** (Claude → User). Each launch gets its own compute pass in the program's encoder. Consecutive launches may share one in a `cw_begin` encoder.
4. **Ordering** (Claude → User). Uploads and device-to-device copies are recorded into the current encoder. Reads into host memory, `cw_device_synchronize` and events return an error until the encoder is submitted.
5. **Render passes are thread-local too** (Claude → User). `cw_draw_begin` and `cw_draw_end` replace `cw_render_pass_begin` and `cw_render_pass_end` (User: names). `cw_set_render_pass(rpe, &targets)` is the low-level form. `cw_draw` loses its pass argument. `cw_render_pass_wrap` and the `cw_render_pass_set_*` forwards go, and the internal `cw__draw_begin` and `cw__draw_end` get other names.
6. **`cw_get_buffer`** (Claude → User) maps a device pointer to its WebGPU buffer and offset.
7. **CPU contexts** (User). The compute API, encoders included, must run correctly on CPU and GPU contexts alike, while graphics stays GPU-only. The encoder calls are no-ops for the work there, but follow the same rules, so a read inside `cw_begin` … `cw_submit` fails on both (Claude).

### Revised: implicit encoders

Before M18 was built, the explicit `cw_begin` / `cw_submit` / `cw_abort` design was replaced (User):

8. **A pending encoder is always there** (User). The first recorded call on a thread creates it. Calls that need submitted work submit it instead of failing, and `cw_submit()` forces a submit. `cw_begin` and `cw_abort` go (User: "use your suggestion" for abort). This replaces decisions 2 (for the high-level names), 4 and the "same errors on CPU" part of 7.
9. **One pending encoder per thread** (User), not per context. Threads that hand work to each other submit first, which keeps the execution model explicit.
10. **Optional submit limit** (User): after a number of commands, defaulting to no limit. It is set with `cw_set_submit_limit` or `CWUA_SUBMIT_COMMANDS` (Claude). `cw_wait_frame` also submits (User). A byte limit on staged uploads was built first, then removed once uploads became queue writes, which leave nothing staged in the encoder (User).
11. **`cw_get_command_encoder()` returns CWUA's pending encoder** when the program hasn't set its own, creating it if needed, so the program can record into it (User).
12. **While a render pass is current**, a read or synchronize still returns an error, as do launches and copies (User).
13. **Render passes are implicit too** (User). The targets go in `cw_draw_config`, and consecutive draws to the same targets share a pass. `cw_draw_begin` and `cw_draw_end` go, and the program's own pass (`cw_set_render_pass`) is the only explicit form, used for occlusion queries and timestamps (User).
14. **Clears are separate calls** (User): `cw_texture_clear` and `cw_clear_depth`, folded into the next pass on the target. A clear field in the config was considered and declined, since a config shared by several draws would clear before each (User: "keep it as is").
15. **Dynamic state in the config** (User): viewport, scissor, stencil reference and blend constant.
16. **Per-target options and pass identity** (Claude; not changed by the User). The targets' options (resolve view, depth slice, `discard`, read-only flags) are on the config's attachments, and two draws share a pass when all of these match.

### Built

- The pending encoder and the current render pass live in one thread-local struct. A context keeps a list of the threads' states that hold an encoder, so destroying it drops them all. A pthread key submits a thread's pending work when it exits (Claude).
- Freed buffers and destroyed textures are released without `wgpuBufferDestroy` / `wgpuTextureDestroy` while any thread has pending commands for the context, since those commands may still use them. WebGPU frees them once the work is done (Claude).
- **Device creation is serialized with teardown** (Claude). `run.threads` aborted about once in 300 runs, either with a glibc assertion in `pthread_mutex_lock` (a mutex in a bad state) or a crash in the Vulkan loader's `vkGetDeviceProcAddr`, inside `wgpuAdapterRequestDevice` from `test_threads_own_contexts`: one thread created its device while another destroyed its own. The lock that already serialized teardown (for an NVIDIA deadlock in concurrent `vkDestroyDevice`) is now `cw__device_lock`, and `cw_init_default` holds it too.
- **Uploads submit, then use queue writes** (User). The first build staged each upload in a `mappedAtCreation` buffer and recorded a copy, which kept a whole batch in one submit. On the NVIDIA RTX 2080 SUPER (Dawn, Vulkan, driver 620.73) whole 4 KiB pages of those buffers were sometimes still zero when the copy ran. That made `run.threads.gpu` and `test_math` fail about once in 40 runs, and a stress loop (two 128 KiB uploads, a launch and a read, 0.5 ms apart) fail 3 times in 6000 iterations. Queue writes never failed (0 in 6000), and lavapipe never failed either way. An upload now submits the pending encoder, then calls `wgpuQueueWriteBuffer` or `wgpuQueueWriteTexture`. Into the program's encoder, the data goes into a plain staging buffer by a queue write, and a copy is recorded. `mappedAtCreation` is no longer used (Claude). Argument uniform buffers are new for each launch, so their queue writes can't be reordered against anything.
- `cw_arena_allocator_reset` is a recorded device copy through a 4-byte scratch buffer, since WebGPU can't copy within one buffer (Claude).
- `cw_set_context` returns nothing, so switching contexts is checked by the next call instead: it submits the other context's pending encoder, and fails only while that context's program encoder or render pass is current (Claude).
- `cw_memcpy_async` submits, since its event needs the copy submitted (Claude).
- WebGPU's default depth clear value (NaN) is set to 0 on every depth attachment: the wasm bindings reject NaN even when the depth is loaded (Claude).
- Tests: `tests/run/encoders.c` (order, unaligned copies, async copies, limits, the program's encoder, CWUA's encoder, arena), thread hand-off in `tests/run/threads.c` (by `cw_submit`, by thread exit, by the limits), and in `tests/run/graphics.c` one encoder holding compute, render and compute (CWUA's and the program's), implicit passes, and the program's pass. 89/89 ctest pass locally.

## M19 and M20 planning: rename to Koi, device pointer type

Two pre-release milestones are planned, and the release moves to M21 (User). The full scope is in the [plan](plan.md#m19-rename-to-koi).

### Findings

- Clang's `noderef` type attribute (built for Linux's `__user` pointers) reports dereferencing a marked pointer and converting it to an unmarked one, and lets arithmetic, comparisons and conversion *to* a marked pointer through. Tested with the pinned Clang 21.1.8.
- The host pass is plugin-free and any C compiler can run it, so the launch stubs (declared with `__typeof__(kernel)`) can't take marked parameters there. The device pass reads every file and already checks host code (`HostChecker`), so the checks go there.

### Decisions

1. **The rename comes first** (User), so the device pointer work is written with the new names.
2. **Names** (User): `cw_`/`cw__` → `koi_`/`koi__`, `CW_` → `KOI_`, `CWUA_*` → `KOI_*`, `__CW_DEVICE__` → `__KOI_DEVICE__`; `cwua.h` → `koi.h`, `cwuacc` → `koicc`, `cwua-device` → `koi-device`, `cwua-plugin.so` → `koi-plugin.so`, `cwua_jspi.js` → `koi_jspi.js`. The device language's keywords keep their names.
3. **Prose** (User): "Koi", with lowercase `koi` in code and commands.
4. **Infrastructure** (User): the repository becomes `hollin/koi`, the runner `koi-gitea-runner`, the dependency cache `~/.cache/koi-deps`. The local checkout keeps its path.
5. **History documents** (User): the execution report and research documents keep the old names, with a note at the top.
6. **Device pointers are typed** (User): `koi_dptr(T)`, keeping element types and arithmetic.
7. **Misuse is a compile error** (User): dereferencing, implicit conversion to a host pointer, and passing a host pointer to a kernel or shader through `koi_launch` or `koi_draw`. Explicit casts are allowed (Claude).
8. **Device code is exempt** (User), including `koi_dptr` struct fields read in kernels on CPU contexts.
9. **Everything migrates** (User): tests, examples, the README and the API docs.

## M19: Rename to Koi

The full scope is in the [plan](plan.md#m19-rename-to-koi).

### Decisions

- **One script did the rename** (Claude): word-boundary rules over every tracked file except the history documents, so `cw_` and `CW_` change only at the start of an identifier (including after an underscore, as in `__cw_stub_` and the `cw_wg` section's `__start_cw_wg`). `CWUA` in prose became "Koi"; `CWUA` at the start of an identifier became `KOI`. JavaScript's `cwPromisingDepth` and friends became `koiPromisingDepth`.
- **Links keep working** (Claude): links from renamed files into the history documents keep the old anchors, and the history documents' links into the plan follow its renamed headings.
- **Three places assumed the old prefix's length** (Claude) and broke silently: the built-in name mapping for inline WGSL (`$koi_global_id`), the `__koi_stub_` prefix stripped from draw stubs, and the `// KOI-DEP` marker that joins inline WGSL files to the dependency file. They now use the names or `sizeof` of the literal.
- **The leftover-name check** (Claude) is the `names` CTest test (`tools/check-names.py`), over the tracked files outside the history documents and the plan's M19 section.
- **The dependency cache moved** (Claude): `~/.cache/cwua-deps` is now `~/.cache/koi-deps`, with a symlink at the old path for branches on the old names. Emscripten keeps its install path in `cache/sanity.txt` and clears its cache when the path changes, so the move needs `embuilder build sysroot` (or any emcc run before the first `koicc --target wasm`). The compiled-runtime cache starts again empty in `~/.cache/koi`.
- **The acronym goes** (Claude): "C/WebGPU Unified Architecture" no longer spells the name, so the README's tagline and `koi.h`'s first line drop it, and the plan mentions it once as the former name. The icon's letter is now K. `docs/notes/abstract.md`, the original abstract, is history like the research documents.
- **The obsolete `cwua-ld` cleanup** in `tools/fetch-deps.sh` is gone; it only removed a wrapper from before libxml2 was built there.

### Built

- 103 files renamed in place, six moved (`koi.h`, `device/koi_device.h`, `driver/koicc.cpp`, `driver/koicc.cfg.in`, `driver/koi_jspi.js`, `tests/include/koitest.h`).
- The generators still reproduce `koi.h` byte for byte. All 90 CTest tests pass, including `names` and both browsers.

## M20: Device pointer type

The full scope is in the [plan](plan.md#m20-device-pointer-type).

### Decisions

- **`koi_dptr(T)` is `__typeof__(T __attribute__((noderef)) *)` in the device pass and `__typeof__(T *)` in the host pass** (Claude). The `__typeof__` makes the type one unit, so `koi_dptr(float) a, b;` declares two device pointers, as `float *a, b;` would not.
- **Checks by destination type** (Claude): `noderef` is type sugar, so storing a `koi_dptr(float)` into a `float *` makes no cast node at all. The checker looks at every place a value is stored (initializers, assignments, return values, call arguments, initializer-list elements) and compares the stored expression's type with the destination's, instead of looking for casts.
- **What stays allowed** (Claude): explicit casts; `&d[i]` and `&d->field`, which compute addresses; `sizeof`, `_Alignof` and `__typeof__` operands; null pointers passed to kernels; texture and sampler handles, which are pointers to WebGPU objects, not memory.
- **`__host__ __device__` functions are exempt** (Claude), like device code: they also run on the device, where the pointers are theirs to use.
- **`koi_malloc(&d, size)`** (Claude): `koi_malloc` is also a macro that casts its first argument, so `&d` needs no `(void **)`. The checker requires the argument (under any casts) to point to a `koi_dptr`, so `koi_malloc((void **)&d, size)` still works for a `koi_dptr` and fails for a host pointer.
- **API signatures** (Claude): `koi_free`, `koi_memcpy`, `koi_memcpy_async`, `koi_memset`, `koi_get_buffer`, `koi_arena_allocator_create`, `koi_memcpy_to_texture`, `koi_memcpy_from_texture`, `koi_texture_write` and `koi_texture_read` take `koi_dptr(void)` or `koi_dptr(const void)`; host pointers convert to them silently, so the copies still infer their direction. `koi_arena_allocator`'s `arena` and `state` and the draw config's `indices` and `indirect` are `koi_dptr`.
- **Tests that pass a host pointer on purpose** (`memory.c`, for the runtime's "not a device pointer" error) cast it to `koi_dptr`.

### Built

- The checks are in the device pass's `HostChecker` (`device/emitter.cpp`), for host-only functions.
- 40 test and example files migrated, most by a script that redeclared every variable passed to `koi_malloc`, the rest by hand: helpers that take or return device pointers, arrays of device pointers, and the arena test's shared `struct node`, whose `next` is now a `koi_dptr`.
- New `tests/errors/dptr.c` (every error, and the allowed uses with no diagnostics) and `test_memory_dptr_params` (a kernel declared with `koi_dptr` parameters).

## M21 planning

macOS support is planned as M21, and the release moves to M22 (User: "compile for Linux and MacOS"). Linux x86_64 already builds, so the milestone is macOS on Apple Silicon. The full scope is in the [plan](plan.md#m21-macos).

### Decisions

- **Tested on a real Mac** (User): a MacBook on the local network, over SSH as `koidev`. Cross-compiling from Linux (osxcross) was the first choice, but it only shows that code compiles, and it needs Apple's SDK copied off a Mac. CI stays Linux-only until a Mac mini can be a runner (User).
- **Fibers use minicoro** (User), on Linux too, so both systems share one fiber path.
- **A trial build came first** (Claude), with throwaway patches on the Mac: `koicc`, `koi-device` and the plugin build with the pinned LLVM's macOS release, and the compute examples (`vecadd`, `reduce`, `matmul`, `inplace`) run on Metal. It found every item in the plan's scope that is marked "tried", and the device-code and test problems listed there.
- **Workgroup memory on Mach-O** (Claude, tried): a custom thread-local zero-fill section, found per thread from an anchor variable and its `$tlv$init` template symbol, clears file-scope and function-local `__workgroup__` variables on each thread separately.

## M21: macOS

The full scope is in the [plan](plan.md#m21-macos).

### Decisions

- **The accurate math functions are gone** (User: "abandon the safe math module, and just allow for whatever math the code is executing on. I don't want to slow things down by default."). On Metal, `koi_safe_sinf` and friends were off by up to whole quadrants for large arguments. Dawn compiles Metal shaders with relaxed math (`#pragma METAL fp math_mode(relaxed)`) unless a shader module asks for strict math (`WGPUShaderModuleCompilationOptions`, behind the `ShaderModuleCompilationOptions` feature), and Apple's compiler then rewrites the float-float steps even through the opaque zero. Strict math would have fixed them but slowed every kernel. Removed: the `koi_safe_` functions, the float-float helpers, the opaque zero, the `math-tables` region and `tools/gen-math-tables.py`, about 900 lines of `koi.h`.
- **What replaced them** (User, from Claude's suggestions): short formulas for `log10f`, `log1pf`, `expm1f`, `cbrtf` and `hypotf`; compile errors for `erff`, `erfcf`, `tgammaf` and `lgammaf`; a math test that checks the built-ins and formulas within 1e-3 (relative, or absolute below 1) on ordinary inputs, and the exact functions bit for bit. Metal's `tanf` near its poles and `asinhf` beyond about 100 miss even that, so the inputs stay away from them.
- **A void call done in pre-statements left a placeholder statement** (Claude): `sincosf(x, &s, &c);` as a statement emitted `0i;`, which WGSL rejects. Nothing called `sincosf` directly in device code before the new math test. The statement is now dropped.
- **Each thread's command state lives on the heap** (Claude): on macOS, thread-locals are already cleared when pthread key destructors run, so the destructor that submits an exiting thread's pending encoder found an empty state, and `test_threads_pending_exit` failed. The state is now allocated per thread and found through a thread-local pointer; the key's destructor gets the allocation itself.
- **`uniform` tests run on Metal** (Claude): they only need argument blocks in uniform buffers, not lavapipe, so macOS keeps them. `run.storage-args` too. `KOI_ADAPTER=cpu` on macOS asks Dawn for a fallback adapter, which fails with `KOI_ERROR_NO_DEVICE`.
- **`_GNU_SOURCE` stays** (Claude): macOS ignores it, and with ucontext gone nothing needs `_XOPEN_SOURCE` or `_DARWIN_C_SOURCE`.
- **emsdk's Python** (Claude): emsdk ships Python 3.13 on macOS, whose own `python3` (3.9) is too old for Emscripten. `fetch-deps.sh` bootstraps emsdk with any Python 3.10+ it finds, `koicc` sets `EMSDK_PYTHON` to emsdk's when unset, and the tests pass it to the scripts that run emcc directly.
- **minicoro is pinned at its last commit** (Claude), 02dad0f (December 2024), three small commits after v0.1.3; the only addition, a virtual-memory stack allocator, stays off. `tools/gen-minicoro.py` checks the file's hash.
- **Browser tests on macOS wait** (Claude) for the macOS runner: they need macOS builds of Chrome and Firefox in `fetch-deps.sh` and Metal launch flags in the runner. `fetch-deps.sh browsers` says it is Linux-only for now.
- **Linker output** (Claude): Apple's `ld` lists undefined symbols under "Undefined symbols for architecture arm64:", one quoted name per line, which the missing-device-function explanation now reads too. Its link map (`-map`) names archive members as GNU's does.
- **SIMD on Apple Silicon** (Claude): the NEON comparison runs natively. Apple's default CPU has FP16 arithmetic, so the plain `neon` variant builds for `-march=armv8-a`.

### Built

- macOS arm64: `tools/fetch-deps.sh` picks LLVM, Dawn and CMake per system; `koi-device` links with `ld64.lld`; `koi-plugin.dylib`; `koicc` ports (executable path, SDK for the device pass, `-map`, frameworks, emsdk's Python); workgroup memory in a Mach-O thread-local section; Apple's `assert` and `__sincosf` in the device pass; a libc++ fix in the emitter.
- minicoro fibers on Linux and macOS (`tools/gen-minicoro.py`, region `minicoro` in `koi.h`), replacing ucontext.
- On the MacBook (M2, macOS 26.7, Xcode 26.3) all 63 registered tests pass: native on Metal, the CPU runtime, wasm in node, errors, driver, link checks, NEON and wasm SIMD. On Linux all 91 pass, including both browsers.

## M22–M26 planning

Four milestones are added before the release, and a fifth for a unified API, so the release moves to M27 (User). Research documents are numbered by milestone (User): [R22](../research/r22-webgpu-native-features.md) to [R26](../research/r26-unified-api.md). The full scope is in the [plan](plan.md#m22-native-webgpu-features).

### Decisions

- **Native WebGPU features first** (User): zero-copy memory and subgroups through Dawn, measured on the RTX 2080, lavapipe and the M2 (R22). The memory features need Dawn's `allow_unsafe_apis` toggle (Claude → User).
- **Host access is one API whether or not a copy is needed** (User), as an acquire and release pair (Claude → User), with a new `KOI_ERROR_BUFFER_TOO_SMALL` (User).
- **Subgroups are a runtime error where missing**, not a compile-time requirement (User).
- **Vulkan through GLSL** (User: "If SPIR-V is not an easy path, make Vulkan work like WebGPU and Metal, and emit GLSL"). LLVM 21's Vulkan SPIR-V target produced invalid modules from plain C and dropped a pointer index (R23). Real pointers through buffer device addresses were verified on both Linux devices.
- **Metal through MSL** (User), with real pointers and unified memory verified on the M2 (R24), and the runtime's Metal part in Objective-C (Claude → User). A macOS runner on the MacBook runs only for PRs labeled `metal` (User).
- **OpenGL ES 2.0 for graphics, with compute on the CPU** (User), because Koi's graphics API is much easier to use; one combined context (User); all platforms, shipping ANGLE on macOS (User); indexed shader pointers as float data textures (User).
- **Backends are chosen at compile time** (User): the device pass compiles for the selected backends, defaulting to every backend the platform supports (Claude → User), and code differs per backend with `#ifdef` (User). Launching on a backend the program wasn't compiled for is `KOI_ERROR_UNSUPPORTED` (Claude → User), with helpers to check first (User).
- **Backend-specific APIs first, a unified API later** (User): prefixes `koiw_`, `koiv_`, `koim_` and `koigles20_` (User), with today's WebGPU-specific names renamed in M22 (Claude → User). The unified API will use Koi's own descriptors (User).

## M22: Native WebGPU features

The full scope is in the [plan](plan.md#m22-native-webgpu-features).

### Decisions

- **The rename to `koiw_`** (User) covers every name in the plan's list, the `koiw_wgsl_file` and `koiw_binding` attributes, and `KOIW_COLOR_WRITE_NONE` and `KOIW_MAX_COLOR_ATTACHMENTS` (Claude). Device-language texture types and functions (`koi_texture2d`, `koi_sampler`, `koi_texture2d_sample`, ...) keep `koi_`: every backend will have textures. `tools/check-names.py` fails on any pre-M22 name, including one right after an escape such as `\n` in a string, which the rename first missed in `tests/runner.py`.
- **Subgroup built-in names** (Claude): `koi_subgroup_invocation_id`, not `koi_subgroup_id`, because WGSL's `subgroup_id` is the subgroup's index in the workgroup; and `koi_subgroup_broadcast_first`, since WGSL's `subgroupBroadcast` needs a constant lane. Each operation is typed (`koi_subgroup_add_u32`) with a `_Generic` wrapper (`koi_subgroup_add`) for `int`, `unsigned` and `float`. `koi_subgroup_size` and `koi_subgroup_invocation_id` are compute-only for now, and vertex shaders can't use subgroups at all (WGSL). WGSL's `subgroup_uniformity` diagnostic is turned off, since C code can't say which values are uniform.
- **`koi_kernel_supported(kernel)`** (Claude): a macro over `koi__kernel_supported`, reaching the kernel's descriptor through a symbol every stub exports, `__koi_kinfo_<name>`. It returns the result and message a launch would give. Shader pairs get the same check later, if needed. `KOI__ABI_VERSION` went from 9 to 10.
- **`koi_device_has(feature)`** (Claude) takes `KOI_FEATURE_F16` or `KOI_FEATURE_SUBGROUPS`; CPU contexts have both. `KOI_NO_SUBGROUPS=1` turns subgroups off, for the test of the unsupported path.
- **Long WGSL entry points** (Claude): a subgroup kernel's entry point was cut at 512 bytes by the runtime's string builder, which truncated silently. It now moves to the heap when longer.
- **Memory tiers** (Claude → User for the tiers, Claude for the details): the context picks wrap on one device-local, host-visible heap (not on software adapters), map with `BufferMapExtendedUsages`, else copy; `KOI_MEMORY` forces one. Wrapped allocations commit pages at the reserved device address and wrap them with `HostMappedPointer`, so the device address and the host address are the same. H→D and D→H copies, unaligned D→D copies and nonzero `memset`s of wrapped memory are host `memcpy`s after waiting for submitted work; aligned D→D copies and zero `memset`s stay on the GPU. The wait is skipped when nothing was submitted since the last one (unless the program brought its own device, which may have its own work). When the program's command encoder is current, Koi can't wait for it, so copies take the queue path.
- **Freed wrapped memory** (Claude): Dawn's Vulkan backend called the dispose callback only at device destruction in every test, while Metal called it after the buffer was destroyed and its work finished. Koi decommits freed ranges itself, after a wait that began with no recorded commands outstanding; the address reservation never reuses addresses, so nothing new can be there.
- **Host access** (User for the shape, Claude for details): in place on CPU contexts and wrapped allocations (`*required = 0`), else a copy into `buf`. Read-only acquires don't copy back; write-only acquires don't fill `buf`. Each allocation counts its outstanding acquires; `KOI_VALIDATE=1` makes a launch with an acquired argument fail, and releasing a range that isn't acquired is `KOI_ERROR_INVALID_VALUE`.
- **`allow_unsafe_apis`** is chained into both the adapter request and the device descriptor, natively only (Claude).
- **Mac runs** (User): "Avoid running tests or CI on the MacBook, only run it when you are developing the Metal features", with one cleanup pass at the end of M22–M26 to fix Mac issues. One run had finished before that instruction (all 75 tests passed, with the M2 choosing the wrap tier); I22.2 waits for M24.

### Built

- `koiw_` names everywhere outside the research documents and this report.
- Subgroups in the emitter and `koi.h` (built-ins, operations, host versions), `koi_device_has`, `koi_kernel_supported`, `KOI_ERROR_UNSUPPORTED` for subgroup kernels where they are missing.
- Memory tiers, `KOI_MEMORY`, `koi_malloc_flags` with `KOI_MALLOC_HOST`, `koi_host_acquire` / `koi_host_release`, `KOI_ERROR_BUFFER_TOO_SMALL`.
- Tests: `tests/run/subgroups.c`, `tests/run/hostaccess.c` (host access, `KOI_MALLOC_HOST`, copies of every alignment under each tier, many allocations freed); suites `mem-wrap` (RTX 2080) and `mem-map` (lavapipe), `run.no-subgroups`, `run.host-access-validate`. On Linux all 103 tests pass.
- Investigations I22.1, I22.3 and I22.4 in the [plan](plan.md#m22-native-webgpu-features).

## M23: Vulkan backend (compute)

The full scope is in the [plan](plan.md#m23-vulkan-backend). M23 lands in two pull requests: compute on Vulkan first, then shaders, textures and `koiv_draw` (Claude, to keep each review a reasonable size).

### Decisions

- **A separate GLSL emitter instead of splitting the WGSL one** (Claude, a deviation from the plan). `device/glsl.cpp` walks the same AST with its own pointer model: buffer device addresses read through `buffer_reference` blocks, while local and workgroup pointers are resolved at compile time as in WGSL. Separating the WGSL emitter's analysis from its output would have touched every line of a 5,400-line file that the tests pin down. The two emitters share the device pass's front end, attributes and kernel metadata (`KernelInfo`, which now carries each backend's code). Whether MSL and GLSL ES reuse the GLSL emitter's pointer model or the WGSL one's is decided in M24 and M25.
- **Vulkan is lenient when it is only a default** (Claude). The plan makes code a selected backend can't run a compile error. That stays true for backends named in `--koi-backends`. When Vulkan is selected only by default, existing programs with inline WGSL, shaders or textures would no longer compile, so a kernel Vulkan can't translate is left out instead. A launch, or `koi_kernel_supported`, returns `KOI_ERROR_UNSUPPORTED` with the first reason and its source location. Kernel signatures must still be valid on every backend.
- **Reparsing per backend** (Claude): the device pass parses once. When the file tests a `__KOI_BACKEND_*` macro (seen by a preprocessor callback), it parses again for Vulkan with `__KOI_BACKEND_VULKAN__` defined in place of the WebGPU macro. Otherwise it reuses the AST. The host compile, which also builds CPU kernels, defines `__KOI_BACKEND_CPU__` (I23.7).
- **One device per adapter** (Claude). Contexts from `koiv_init` share a `VkInstance` and `VkDevice` per adapter choice, kept until exit, and submit under one queue lock. Destroying a device while another thread exits deadlocked NVIDIA's driver (620.73): `vkDestroyDevice` holds a driver mutex while joining a driver thread whose TSD destructor waits on an exiting application thread, which waits on that mutex. The threads test hung in about half of the runs before this change and never after. `koiv_context_create` contexts use the program's device as given.
- **lavapipe loads through NULL** (Claude). In Mesa 26.2, a load whose address is uniform reads from the first active lane's address even when no lane is active, so a loop that ends on a NULL pointer faults at address 8. On lavapipe, addresses pass through `koi_addr`, which moves the lowest 64 KiB into a zeroed buffer; elsewhere it is the identity. It is a function, not a macro, so its argument is evaluated once.
- **Pointer checks at launch** (Claude): a pointer argument must lie in one of the context's allocations and be aligned for its type, since Vulkan can't check either.
- **Workgroup memory starts zeroed** (Claude): shared variables are declared `= {}` with `shaderZeroInitializeWorkgroupMemory`. lavapipe left them uninitialized, which broke atomics on workgroup counters that WGSL zeroes.
- **libm functions without a GLSL built-in** call `koi.h`'s exact versions (`koi__fmodf` and others). Byte and 16-bit atomics use a compare-and-swap loop on the containing word.
- **Staging and caches** (Claude): uploads up to 64 KiB go into the command buffer (`vkCmdUpdateBuffer`). Larger copies reuse a per-context cache of staging buffers, because `vkAllocateMemory` per copy made a staged round trip take 779 µs on the RTX 2080; it now takes 61 µs, against Dawn's 64. SPIR-V is cached on disk by a hash of the source, alongside Vulkan's pipeline cache, since glslang takes about 90 ms per kernel.
- **`koi_init_default(NULL)`** works for every backend.
- **Not yet built:** shaders, textures and samplers, `koiv_draw` and `koiv_texture` (next pull request); `koiv_set_command_buffer`; a fallback for arguments beyond 256 bytes of push constants (a launch fails with `KOI_ERROR_LIMIT_EXCEEDED`); feature set 2; memory orders other than relaxed (I23.5).

### Built

- `device/glsl.cpp`, `koicc --koi-backends`, `__KOI_BACKEND_<NAME>__`, ABI 11 (`koi__kernel` gains the backends mask and GLSL code; GLSL items per module).
- The Vulkan runtime in `koi.h` (`KOI_VULKAN`): `koiv_init`, `koiv_context_create`, `koiv_get_buffer`, `koiv_context_get_device`, `KOI_BACKEND`, memory mapped on unified devices and staged otherwise, host address reservation, printf, arenas, events, async copies, the threads model, `KOI_DUMP_GLSL`, `KOI_VULKAN_VALIDATION`.
- Tests: the runtime binary and the threads test on Vulkan on the RTX 2080 and lavapipe (`run;vulkan` labels; graphics and texture tests excluded); `tests/errors/vulkan.c` (strict Vulkan, through a `// koi-backends:` line the runner reads); `tests/run/backends.c` (`#ifdef` per backend, 64-bit types, a lenient kernel reported as unsupported, plain pointers in a host-built list). All 114 tests pass on Linux.
- Investigations I23.1–I23.4, I23.6 and I23.7 in the [plan](plan.md#m23-vulkan-backend).

## M23: Backend APIs and namespaced keywords

The first Vulkan graphics PR (#42) put Koi objects behind the generic `koi_texture2d` and `koi_sampler` types on Vulkan. The user asked instead for four backend APIs (WebGPU, Vulkan, Metal, OpenGL ES 2.0), each a raw layer of native objects with a high-level layer on top, and namespaced keywords per backend, with the generic API built over the four in M26. #42 was closed; its texture, pipeline and draw code moves into the `koiv_` layers in the next PR. The [plan](plan.md#m23-vulkan-backend) records the design, and M26's decisions, as the user gave them.

### Decisions

- **Namespaced keywords are the generic ones plus a backend tag** (Claude): `__koiv_compute__` is `__attribute__((koi_compute, koi_backend("vulkan")))`, so the emitters' kind checks stay as they were, and one function can carry several tags.
- **Namespaced device functions too** (Claude, beyond the keywords the user listed): `__koiw_device__`, `__koiv_device__` and so on. Without them, a shared helper using `double` for Vulkan code would still have to compile as WGSL. Calling another backend's device function, from namespaced or generic code, is a compile error that names the keyword.
- **Code for several backends is compiled for those the target has** (Claude, refining the agreed rule that a missing backend is an error): `__koiw_compute__ __koiv_compute__` compiles on the web as WebGPU only; code naming none of the target's backends is an error. Metal and OpenGL ES 2.0 code says which milestone brings its backend.
- **The device pass learns the target's other backends** through `-koi-backends`: koicc appends them as `name-` (generic code isn't compiled for them, namespaced code is), next to `name?` for lenient defaults.
- **The per-backend calls share the generic implementation** for now (Claude): `koiw_malloc` checks the context's backend and calls `koi_malloc`'s code, and `koiw_launch` also checks the kernel's backend mask. They become the layers the generic API calls in M26. `koiw_init` makes a WebGPU context whatever `KOI_BACKEND` and `KOI_ADAPTER=host` say.
- **`koiw_` resource types** are the `koi_` ones renamed (`koiw_texture2d`, `koiw_sampler`, …), since the generic types become opaque Koi handles in M26.

### Built

- `device/attrs.cpp` (`koi_backend`, `entryBackends`), per-function backend selection in the device pass (`device/emitter.cpp`, `device/glsl.cpp`), no CPU version for namespaced kernels (`device/stub.cpp`), koicc passing the target's other backends.
- `koi.h`: the namespaced keywords, `koiw_` resource types, `koiw_init`, `koiw_launch`, `koiv_launch`, and `koiw_`/`koiv_` `malloc`, `free`, `memcpy`, `memcpy_async` and `memset`.
- Tests: `tests/run/backendapis.c` (namespaced kernels and device functions, a kernel for both GPU backends, the per-backend calls' checks, a `koiw_texture2d` parameter) on WebGPU, Vulkan and CPU contexts, and in the WebAssembly builds without Vulkan; `tests/errors/backendapis.c` and `tests/errors/backendapis_vulkan.c`. All 116 tests pass on Linux.

## M23: Vulkan graphics

The second M23 graphics pull request: shaders, textures, samplers and `koiv_draw` on Vulkan, as the Vulkan API's raw and high-level layers. It carries #42's pipeline, shader and texture code (cherry-picked) and replaces #42's handle design, which put Koi objects behind the generic types.

### Decisions

- **Vulkan's resource types are Vulkan's handles** (the user's layering, decided in the previous PR): `koiv_texture2d`, `koiv_storage_texture2d` and the rest are `VkImageView`, and `koiv_sampler` is `VkSampler`. Every texture argument on a Vulkan context is a `VkImageView` and every sampler a `VkSampler`, so the magic-number handle structs and `koiv_texture_wrap`/`koiv_sampler_wrap` are gone. Generic shaders take `koiv_texture_handle(&t)` and `koiv_sampler_handle(s)`, which cast the view and sampler to the generic (still WebGPU-typed) parameters until M26.
- **The raw draw takes attachments** (Claude): `koiv_color_attachment` has the view, format, sample count, layout, load and store ops, clear value, resolve view and layout, and blend state; `koiv_depth_attachment` likewise, with `read_only` and the compare op. Zero fields take defaults (load, store, `GENERAL`), and a view of a `koiv_texture` needs no format or extent: Koi looks it up. A view Koi doesn't know without a format is `KOI_ERROR_INVALID_VALUE`.
- **The program's command buffer and rendering** (Claude): `koiv_set_command_buffer` makes Koi record launches, draws, clears, device-to-device copies, memsets and uploads up to 64 KiB (through `vkCmdUpdateBuffer`) into the program's command buffer, with a barrier before each; calls that need finished work or a staging buffer fail while it is current. `koiv_set_rendering` describes the program's own dynamic rendering instance (formats, samples, extent), and `koiv_draw` without targets draws into it, recording only state and draw commands. `koiv_context_get_queue` and `koiv_queue_submit` let the program submit on Koi's queue under Koi's lock.
- **Each API's handle types belong to its code** (Claude): a `koiv_` or raw `VkImageView`/`VkSampler` parameter in WebGPU or generic code, or a `koiw_` one in `__koiv_` code, is a compile error naming the types to use. The host versions of the `koi_texture*` intrinsics take any backend's handles (transparent unions), so one set of intrinsics serves every API, as agreed.
- **`koiv_glsl("...")` is inline GLSL** (the user's decision 8): `$name` for parameters, locals, built-ins, constants, workgroup variables, types and device functions, `$p[i]` for pointers of any element type (through Koi's buffer-address access), `$$` for `$`. WebGPU code using it is an error; generic code keeps it under `#ifdef __KOI_BACKEND_VULKAN__`. Struct fields are `m_<field>`, as in WGSL text.
- **Images stay in `VK_IMAGE_LAYOUT_GENERAL`** (Claude), with a full memory barrier between recorded commands. There are no layout transitions to track; tracking them waits for a benchmark that shows the cost on discrete GPUs.
- **Push descriptors and push constants** (Claude): descriptor set 0 is pushed per launch and draw (`VK_KHR_push_descriptor`); vertex handles bind at their index and fragment handles at 16 plus theirs. A vertex shader's arguments take push-constant bytes 0–127 and the fragment shader's start at 128; more than 128 bytes for a vertex shader is a compile error.
- **Draws follow WebGPU's conventions** (Claude): clip space is y-up (negative viewport height), front faces default to counter-clockwise, and zero in `koiv_draw_config` means a triangle list, `VK_COMPARE_OP_LESS`, no culling and the whole render area. Pipelines are cached per context by shaders, formats, samples and fixed-function state.
- **Link-time varying checks cover WGSL shaders only** (Claude): a Vulkan-only shader has no WGSL interface to compare, so mismatches with it show when the pipeline is created.

### Built

- `device/glsl.cpp`: vertex and fragment shaders (varyings, hardware vertex attributes and instancing, built-ins, several targets, `frag_depth`, sample masks, `koi_discard`), texture and sampler parameters with every texture intrinsic, Vulkan-API handle types, `koiv_glsl`. `device/emitter.cpp`: handle types per API, the cross-API checks.
- `koi.h`: `koiv_texture_*`, `koiv_sampler_create`/`_destroy`/`_handle`, `koiv_draw` with attachments, `koiv_draw_prepare`, `koiv_draw_depth_only`, blend presets, `koiv_set_command_buffer`, `koiv_set_rendering`, `koiv_context_get_queue`, `koiv_queue_submit`, `koiv_glsl`. `tools/gen-graphics.py` now also writes the `koiw_` types and the host intrinsics' transparent-union parameters.
- `tests/runner.py` gives error tests the native headers koicc adds (Vulkan's), so `koiv_` types are visible there.
- Tests: `tests/run/vkgraphics.c` (generic and `__koiv_` shaders and kernels, pulled and hardware vertices, instancing, indices, integer targets, depth, depth-only draws, two targets, blending, storage and sampled textures, built-ins, printf, raw attachments with a clear load op, a view without a format, the program's command buffer and rendering submitted through `koiv_queue_submit`), `tests/run/backendapis.c` (`koiv_glsl`), `tests/errors/backendapis_handles.c`, and additions to `tests/errors/backendapis.c` and `backendapis_vulkan.c`. Passing on the RTX 2080 and lavapipe.
- **Still not built:** the push-constant overflow fallback, feature set 2, I23.5; stencil state and indirect draws on Vulkan.

## M23: Vulkan limits, stencil, indirect draws and memory orders

### Decisions

- **Arguments beyond push constants go in an argument block** (Claude): when a kernel's or shader's arguments and the print buffer's address take more than its 128 bytes of push constants (bytes 0–127 for kernels and vertex shaders, 128–255 for fragment shaders), the device pass puts them in a `buffer_reference` block and the push constants hold its address. The runtime fills blocks in 64 KiB chunks of host-visible memory, freed when the work that used them has finished. 128 bytes is Vulkan's guaranteed minimum, so the layout doesn't depend on the device. With the program's command buffer current, such a launch is `KOI_ERROR_UNSUPPORTED`, since Koi can't tell when the program's work finishes. The vertex-shader argument limit is no longer a compile error.
- **Stencil, blend constants and indirect draws in `koiv_draw_config`** (Claude): `stencil_test` with `VkStencilOpState` front and back state (the reference is dynamic), stencil load and store ops on the depth attachment, stencil-only formats, `blend_constant` (dynamic), and `indirect` with `draw_count` (records packed; more than one needs `multiDrawIndirect`, which `koiv_init` enables).
- **I23.5: memory orders other than relaxed in Vulkan code** (Claude): fences under the Vulkan memory model around the relaxed atomics Koi already emits, with pointer blocks and shared variables marked `nonprivate` in those modules only (other kernels compile as before). seq_cst is acquire-release. `atomic_thread_fence` works too. A kernel using them on a device without `vulkanMemoryModel` reports `KOI_ERROR_UNSUPPORTED`. Before this, Vulkan code compiled every order as relaxed without a word.

### Built

- `device/glsl.cpp` (argument blocks, memory-order fences, `nonprivate` blocks), `device/stub.cpp`, `koi.h` (`koi__kcode.args_block`, the argument-block allocator, stencil, blend constants, indirect draws, the memory-model prelude and check).
- Tests: `test_backends_big_args` (a 192-byte struct and ten pointers, on every backend), `test_vkgraphics_big_args` (both shaders past their push constants, with printf), `test_vkgraphics_stencil_blend_constant`, `test_vkgraphics_indirect`, `test_backendapis_memory_orders` (message passing, seq_cst read-modify-writes, a fence). Passing on the RTX 2080 and lavapipe.
- **Still not built:** feature set 2 (mesh, task, geometry and tessellation shaders, cooperative matrices).

## M23–M26: working without check-ins

On 2026-12-11 the user approved feature set 2's design and answered the open questions for M24–M26, so that the milestones can be worked through without stopping (the [plan](plan.md#m23-vulkan-backend) records each answer where it applies).

### Decisions

- **Claude decides details the plan leaves open** (User), records them here as (Claude), and stops only for destructive or external actions or to change a user decision. A feature a test device can't run is recorded, reported unsupported there, and listed at the end (User). Investigations don't block a milestone (User).
- **Defaults are the fast configuration** (User): "make sure any defaults don't default to unperformant configurations, they should be opt-in".
- **No Mac CI runner until a Mac mini** (User): Metal work is tested by hand on the MacBook, which replaces the planned `metal`-labeled runner. The ANGLE check of M25 happens in the final Mac cleanup, with the full Mac suites and I22.2 (Claude → User).
- **OpenGL ES 2.0 under the generic API** (User): kernels fall back to the CPU, so a GLES 2.0 context is the CPU for compute and OpenGL ES 2.0 for graphics.
- The rest (feature set 2's shape, Metal's feature set 2 and Metal 4, ANGLE from Chrome for Testing, the Linux window example, backend order, generic feature set, breaking renames, native handle conversions) were Claude's suggestions, accepted by the user.

## M23: Tessellation and geometry shaders

The first of feature set 2's three pull requests ([plan](plan.md#m23-vulkan-backend)).

### Decisions

- **Draw macros instead of config slots** (Claude, refining the accepted design of `.geometry`, `.tess_control` and `.tess_eval` slots in `koiv_draw_config`): the draw macro calls the fragment shader's stub with a value of its input type, which C can only name from a call's result or from the program. A tessellation evaluation shader returns its vertex, so `koiv_draw_tess(vs, tcs, tes, fs, ...)` takes the type from it; a geometry shader emits, so `koiv_draw_geometry(vs, gs, gout, fs, ...)` and `koiv_draw_tess_geometry` take the emitted type as an argument. `.patch_control_points` is in the config as planned, defaulting to the control shader's input size.
- **Tessellation levels through `koiv_set_tess_levels(outer, inner)`** (Claude), instead of a `__patch__` output struct: the levels are the per-patch outputs every tessellation pipeline needs. Per-patch varyings of the program's own are left for later.
- **Inputs are arrays** (Claude): the first parameter, such as `const vout in[3]`, gives the input primitive (geometry: 1, 2, 3, 4 or 6 vertices) or the patch size (tessellation control), checked by the device pass.
- **Arguments in a storage buffer** (Claude): the 256 bytes of push constants are the vertex and fragment shaders', so the middle stages read theirs from a pushed storage-buffer descriptor (bindings 120–122) in the argument chunk. Their textures and samplers start at bindings 32, 48 and 64.
- **`KOIV_TOPOLOGY_POINT_LIST`** (Claude): a zero topology means a triangle list, so point lists, which geometry shaders over points need, have their own name.
- The device's `tessellationShader` and `geometryShader` features are enabled where present; drawing without them is `KOI_ERROR_UNSUPPORTED`.

### Built

- `__koiv_tess_control__`, `__koiv_tess_eval__` and `__koiv_geometry__`; `koiv_geometry_output`, `koiv_tess_layout`, `koiv_emit_vertex`, `koiv_end_primitive`, `koiv_set_tess_levels`, `koiv_invocation_id`, `koiv_primitive_id` and `koiv_tess_coord`; `koiv_draw_tess`, `koiv_draw_geometry` and `koiv_draw_tess_geometry`.
- Tests: `test_vkgraphics_geometry` (points to squares, with a pointer and a value argument and `koiv_primitive_id`) and `test_vkgraphics_tessellation` (a subdivided patch, a culled one, and tessellation with a geometry shader), on the RTX 2080 and lavapipe; compile errors in `tests/errors/backendapis_vulkan.c`.

## M23: Task and mesh shaders

The second of feature set 2's three pull requests.

### Decisions

- **Leading parameters, as for geometry** (Claude): a mesh shader's parameters start with its vertex and index arrays (the index type gives the primitive: `unsigned` points, `koi_u32_2` lines, `koi_u32_3` triangles), after a `__koiv_payload__` pointer when a task shader feeds it; a task shader's first parameter is its payload. The draw macros pass null for them, and the rest are ordinary arguments.
- **Outputs staged in workgroup memory** (Claude): the arrays are `shared` in GLSL, so C code indexes and writes them like any memory, and the end of the shader copies them, strided over the workgroup, to the mesh outputs after a barrier. So every invocation must reach the end of a mesh shader. `koiv_set_mesh_outputs` records the counts the copy uses.
- **`koiv_draw_mesh(ms, vout, fs, groups, ...)` and `koiv_draw_mesh_tasks(ts, ms, vout, fs, groups, ...)`** (Claude): the grid is an argument, and `vout`, the vertex type, is named for the fragment shader's stub call, as for geometry. Mesh draws take no indices or indirect records.
- **Arguments** (Claude): a mesh shader's are push constants, as a vertex shader's; a task shader's are in a storage buffer (binding 123), as the middle stages'.
- **`VK_EXT_mesh_shader` on Koi's own devices** (Claude): enabled with `meshShader` and `taskShader` where present; for a program's device (`koiv_context_create`) mesh draws are `KOI_ERROR_UNSUPPORTED`, since Koi can't see which extensions it enabled. Per-primitive outputs, mesh draws through the program's indirect records and multiview are left out.

### Built

- `__koiv_task__`, `__koiv_mesh__`, `__koiv_payload__`, `koiv_mesh_output`, `koiv_set_mesh_outputs`, `koiv_emit_mesh_tasks`, `koiv_draw_mesh` and `koiv_draw_mesh_tasks`.
- Tests: `test_vkgraphics_mesh` (two mesh workgroups, then two task workgroups with payloads) on the RTX 2080 and lavapipe; compile errors in `tests/errors/backendapis_vulkan.c`.

## M23: Cooperative matrices

The last of feature set 2's three pull requests, which completes M23's features.

### Decisions

- **One C type per element, shape and use** (Claude): `koiv_coopmat_<elem>_<rows>x<cols>_<use>` for f16, f32, i8, u8, i32 and u32, 8, 16 and 32 rows and columns, and uses a, b and acc, as opaque structs that are GLSL's `coopmat<...>` in device code. The device pass checks that a multiply's shapes and uses fit.
- **Built-ins name the matrix written first** (Claude): `koiv_coopmat_fill(m, x)`, `koiv_coopmat_load(m, p, stride, layout)`, `koiv_coopmat_store(m, p, stride, layout)` and `koiv_coopmat_mul_add(d, a, b, c)`, since C can't return a value whose type depends on the arguments without a 162-way `_Generic`. Pointers are device memory (as `buffer_reference` arrays, 16-byte aligned) or `__workgroup__` arrays; the layout is a constant.
- **The shape check at launch** (Claude): each multiply leaves a `// koi-coopmat: M,N,K,A,B,C,R` line in the GLSL, and the runtime checks the assembled module against the device's subgroup-scope shapes before compiling it, so device functions are covered and the kernel ABI is unchanged.
- **No shape both test devices share** (found): the RTX 2080 has 16x16x16, 16x8x16 and 16x8x8 for f16 (with f16 or f32 accumulators) and 16x16x32 and 16x8x32 for 8-bit integers; lavapipe has 8x8x8 for f16 and 8-bit integers. The tests pick the device's shape from `koiv_coopmat_shapes` and check that the other fails.
- `KOI_NO_COOPMAT=1` leaves the extension off, as `KOI_NO_SUBGROUPS` does subgroups.

### Built

- The `koiv_coopmat_` types and built-ins, `KOIV_COOPMAT_ROW_MAJOR` and `_COL_MAJOR`, `koiv_coopmat_shape` and `koiv_coopmat_shapes`; `VK_KHR_cooperative_matrix` on Koi's own devices.
- Tests: `tests/run/coopmat.c` (a tile multiply from device and workgroup memory, stored row- and column-major, the unsupported shape, a fill) on the RTX 2080 and lavapipe; compile errors in `tests/errors/backendapis_vulkan.c`.

## M23: Done

Checked against the plan's "done when":

- **The runtime and graphics suites pass on Vulkan on both Linux devices:** the runtime suite runs on Vulkan on the RTX 2080 and lavapipe in CI (`run.*.vulkan-gpu`, `run.*.vulkan-cpu`). The generic graphics tests (`test_graphics`, `test_textures`, `test_example_triangle`, `test_vformats`) draw with `koiw_draw` and WebGPU's types, so they stay WebGPU's; Vulkan's graphics suite is `tests/run/vkgraphics.c` (15 tests) with `tests/run/coopmat.c`, which runs in the same jobs. Generic graphics on every backend is M26's (Claude).
- **`koiw_` and `koiv_` each have their raw and high-level layers, with namespaced code compiled per backend:** yes (#43, #44).
- **A program compiled for WebGPU and Vulkan runs on either:** the runtime binary is, and runs under `KOI_BACKEND=webgpu` and `vulkan`.
- **A host-built linked list is walked by a Vulkan kernel without arena declarations:** `test_backends_pointers`.
- **The emitter produces WGSL unchanged:** the WebGPU, wasm and browser suites pass.
- Feature set 2 is built (#46, #47 and this pull request); ray queries wait for after the release, as planned.


## M24: Metal compute

The first of M24's pull requests ([plan](plan.md#m24-metal-backend)): kernels on Metal. Graphics, textures and feature set 2 follow.

### Decisions

- **A third emitter, `device/msl.cpp`** (Claude): MSL is C++, so it keeps C's pointer model instead of GLSL's or WGSL's. Pointers are native `device T *` everywhere (locals, struct fields, arguments), and each device function is a template over its pointer parameters' address spaces, so one C function serves device, threadgroup and thread pointers. Structs keep the C layout, with explicit padding where C aligns a field further (`_Alignas`), and a `static_assert` on each struct's size. Byte and 16-bit vectors are MSL's `uchar4`, `char4`, `ushort2` and `short2`.
- **One Metal library per kernel** (Claude): the runtime joins the prelude, the kernel's items (dependencies first) and its code, and compiles them with `newLibraryWithSource` on first launch. Workgroup variables live in the kernel function, reached through pointers in the context struct each device function takes. `KOI_DUMP_MSL=dir` saves the source.
- **Arguments through `setBytes`** (Claude): a struct at buffer 0 holds the arguments at their C offsets, with GPU addresses for pointers and the printf buffer's address last; past 4 KiB it goes in a buffer. MSL allows no pointer to a pointer in that struct, so those arguments arrive as addresses and are cast back.
- **I24.1: every allocation declared per encoder** (Claude): each compute encoder calls `useResources` on all live allocations once, and `useResource` for ones made while it is open. Tracking what each kernel can reach would cost a walk per launch, and a stored pointer can reach anything, so it would have to be conservative anyway.
- **Shared memory, used in place** (Claude, as planned): copies to and from the host are a `memcpy` once the GPU is idle (a blit through a staging buffer while work is pending). `koi_host_acquire` returns the memory itself, at its host address: Metal can't give a buffer the same address on the host and the GPU, so on Metal `*out` differs from `src` (the documentation and `tests/run/hostaccess.c` now say so). The host address range at each GPU address is reserved where free, as on Vulkan.
- **Relaxed math by default** (Claude): `MTLMathModeRelaxed` (macOS 15 and later) allows fast math without assuming there are no NaNs or infinities, which Koi's tests and C code rely on. Earlier systems compile without fast math.
- **Acquire and release need MSL 3.2** (Claude): kernels using memory orders or fences compile as MSL 3.2 (macOS 15) with `atomic_thread_fence`; others as MSL 3.0. Without it they report `KOI_ERROR_UNSUPPORTED`.
- **64-bit atomics are min and max only** (found): Metal has `atomic_min` and `atomic_max` on 64-bit integers (Apple8 and later), and no other 64-bit read-modify-write. Other 64-bit atomics are a compile error on Metal; 64-bit atomic loads and stores are plain volatile accesses. 8- and 16-bit atomics are compare-and-swap loops on the word holding them, as on WebGPU.
- **No doubles** (found): Metal has no 64-bit floats, so `double` is a compile error in Metal code (`test_backends_wide` is ignored there).
- **Grid limit** (Claude): at most 2^31 − 1 workgroups in each dimension, as desktop Vulkan, and 2^32 − 1 invocations, since `thread_position_in_grid` is 32-bit.
- **`KOI_ADAPTER` on Metal** (Claude): high-performance takes the system default device; low-power takes an integrated GPU on Macs with two; cpu fails with `KOI_ERROR_NO_DEVICE`.
- **WebGPU stays the default backend in M24** (Claude): `KOI_BACKEND=metal` (or `koim_init`) selects Metal. The switch to native-first order comes with M26's generic API, as the user decided.
- **Handles are `void *`** (Claude): `koim_context_create(device, queue, &ctx)`, `koim_context_get_device`, `koim_context_get_queue` and `koim_get_buffer` take and return `id<MTLDevice>`, `id<MTLCommandQueue>` and `id<MTLBuffer>` as `void *`, so C programs can include `koi.h`. The implementation is Objective-C without ARC, compiled by `koicc` with `-x objective-c` on Apple.
- **Errors**: a command buffer that fails with a page fault, timeout or removed device marks the context lost (`KOI_ERROR_DEVICE_LOST`); other failures are `KOI_ERROR_INTERNAL` with Metal's message.

### Built

- `device/msl.cpp`, with `FlagWorkgroupVar` and `FlagAtomic64` in the device pass; `device/stub.cpp` writes each kernel's MSL and the MSL items; `device/emitter.cpp` runs the Metal pass when Metal is a backend (by default on Apple, leniently, as Vulkan on Linux).
- `koi.h` (ABI 12): the Metal runtime (contexts, memory, launches, printf and asserts, events and asynchronous copies, arenas) and `koim_init`, `koim_context_create`, `koim_context_get_device`, `koim_context_get_queue`, `koim_get_buffer`, `koim_launch`, `koim_malloc`, `koim_free`, `koim_memcpy`, `koim_memcpy_async`, `koim_memset`. `koicc` compiles the runtime as Objective-C on Apple and links Metal and Foundation.
- Tests: the runtime suite and the threads test with `KOI_BACKEND=metal` (`run.*.metal`, macOS only, by hand), with `koitest_metal()` for the WebGPU- and Vulkan-only cases. All pass on the M2 Max (macOS 26). The Vulkan-only error tests are now Linux-only, since macOS has no Vulkan headers.
- **Still not built:** graphics, textures and samplers, `koim_msl`, `koim_set_command_buffer`, feature set 2, binary archives (I24.2), the I24 measurements.

## M24: Metal graphics

The second of M24's pull requests ([plan](plan.md#m24-metal-backend)): shaders, textures, samplers and draws on Metal. Feature set 2, binary archives and the I24 measurements follow.

### Decisions

- **Shaders are templates called by a small entry point** (Claude): a shader's body becomes `koi_entry`, a template over its context and pointer parameters like any device function, and `koi_main` (`vertex` or `fragment`) builds the context, reads the stage inputs and calls it. Vertex output is one `KoiOut` struct (`[[position]]`, `[[user(locnN)]]`, a point size of 1); fragment input carries the interpolation qualifiers, and sample, mask and SIMD-group inputs are declared only when the shader (or a function it calls) uses them.
- **Attribute records through `[[stage_in]]`** (Claude): `__vertex__` and `__instance__` records become `[[attribute(n)]]` members, with Koi's vertex formats read as MSL's own types; vertex buffers are at buffer index 1 and up, the argument struct at 0 as for kernels.
- **Each shader is its own library** (Claude): as for kernels, compiled on first use. Render pipelines are cached by their state (shaders, formats, blend, sample count, topology class), and depth-stencil states by theirs.
- **One render encoder per draw that has targets** (Claude): Koi's implicit passes are render encoders that load and store, so a draw sees the previous one's results without the program managing passes. Every live allocation is declared with `useResources` for the vertex and fragment stages, as for compute (I24.1).
- **Zero means Metal's default** (Claude): in `koim_draw_config`, zero is load, store, less, triangles and every channel, so designated initializers stay short. Where zero is a real Metal value that isn't the default (`MTLLoadActionDontCare`, `MTLCompareFunctionNever`, point primitives, no color writes), the config takes `KOIM_DONT_CARE`, `KOIM_NEVER`, `KOIM_PRIMITIVE_POINT` and `KOIM_WRITE_NONE`.
- **Textures are private by default** (Claude, user's rule that defaults are fast): `koim_texture` uses `MTLStorageModePrivate`, the fast mode for render targets and sampling; writes and reads blit through a staging buffer. A program wanting shared textures makes them itself and passes the `id<MTLTexture>`.
- **Indirect draws loop** (Claude): `.indirect` with `.draw_count` issues one indirect draw per record (16-byte records, 20 with indices), as Metal has no multi-draw indirect outside indirect command buffers.
- **The program's command buffer** (Claude): with `koim_set_command_buffer`, launches and clears encode into it and calls that wait for the GPU (copies to the host, `koi_synchronize`) fail with `KOI_ERROR_INVALID_VALUE`, since the work isn't committed. `koim_set_render_encoder` gives a render encoder with its targets' formats; draws without targets go into it. The state is per thread.
- **Storage access is inferred** (Claude): a storage texture parameter is `access::read`, `write` or `read_write` from the built-ins the shader calls on it, as Metal requires the access in the type.
- **Inline MSL** (Claude): `koim_msl("...")` is a statement; `$name` names a C variable in scope and `$f(...)` calls a device function. It is a compile error in WGSL and GLSL code.
- **Vulkan-only stages stay Vulkan's** (Claude): tessellation, geometry, task and mesh shaders with the generic or Vulkan keywords are a compile error for Metal, naming `__koiv_`. Metal's mesh and object shaders come with feature set 2.

### Built

- `device/msl.cpp`: vertex and fragment entry points, built-in inputs (`koi_vertex_index`, `koi_instance_index`, `koi_frag_coord`, `koi_front_facing`, `koi_sample_index`, `koi_sample_mask`), attribute records, textures and samplers (sampled, depth, storage and cube, with every `koi_texture*` built-in), `koi_discard`, `koim_msl`, and several fragment outputs with depth and sample mask.
- `koi.h`: `koim_texture` (create, destroy, write, read, clear, handle), `koim_sampler_create`, `koim_draw`, `koim_draw_prepare`, `koim_draw_depth_only`, `koim_draw_config` with blend presets, depth, stencil, viewport, scissor and indirect draws, `koim_set_command_buffer` and `koim_set_render_encoder`; `koim_texture2d` and the other handle types; generic draws (`koi_draw`) on a Metal context.
- Tests: `tests/run/mtgraphics.c` (13 tests: generic and `__koim_` shaders, vertex pulling and attributes, depth and several targets, integer targets, blending, stencil and blend constants, sampled and storage textures shared with kernels, built-ins and printf, large arguments, indirect draws, load and clear actions, inline MSL, and the program's command buffer and render encoder). All pass on the M2 Max (macOS 26) with the rest of the Metal runtime suite; Linux CI is unchanged.
- **Still not built:** feature set 2, binary archives (I24.2), the I24 measurements and evaluation.

## M24: Metal feature set 2

The third of M24's pull requests ([plan](plan.md#m24-metal-backend)): feature set 2 on Metal, as the user approved its design. Binary archives and the I24 measurements follow.

### Decisions

- **Mesh and object shaders mirror Vulkan's** (Claude, from the approved design): `__koim_mesh__` and `__koim_object__`, `koim_mesh_output`, `koim_set_mesh_outputs`, `koim_emit_mesh_tasks`, `__koim_payload__`, `koim_draw_mesh` and `koim_draw_mesh_objects` (Metal's name for task shaders is object shaders). The shader writes its vertices and indices to arrays, as on Vulkan; in MSL they are threadgroup arrays copied to Metal's `mesh<>` output at the end, so every thread must reach the end. Metal caps a mesh at 256 vertices and 512 primitives, a compile error past that. One thread of the object workgroup sets the mesh grid.
- **SIMD-group matrices are 8x8, f32 and f16** (Claude): `koim_simdgroup_matrix_f32_8x8` and `_f16_8x8`, with `fill`, `load`, `store` and `mul_add` as Vulkan's cooperative matrices, and a row- or column-major layout (`simdgroup_load`'s transpose). Metal has no separate left, right and accumulator types, so neither does Koi's. bfloat16 (Apple9) is left out.
- **Tile memory: implicit imageblocks only** (Claude): `koim_color_attachment_read(i)` (and `_u`, `_i`) in fragment and tile shaders, and `koim_color_attachment_write(i, v)` in tile shaders, reach the color attachments at the thread's pixel. Explicit imageblock layouts (per-pixel structs that fragment shaders write and tile shaders read) are not supported; the approved design limited imageblocks to what tile shaders need, and attachments cover that.
- **A tile shader's workgroup size is its tile size** (Claude, found): Metal's tiles are 16x16, 32x16 or 32x32, so those are the sizes; one thread per pixel, with `koi_local_index` row-major (Metal numbers a tile's threads in quads). In a pass of Koi's own the pass takes the shader's tile size and threadgroup memory; the program's pass must set both (`tileWidth`, `tileHeight`, `threadgroupMemoryLength`), and a tile larger than the pass's is an error.
- **Tile shaders' workgroup variables are one struct** (Claude, found): Metal rejects threadgroup variables declared in tile functions, so a tile shader's `__workgroup__` variables are fields of one struct in a `[[threadgroup(0)]]` buffer, sized from the pipeline's reflection.
- **A tile dispatch in a pass of Koi's own loads and stores its targets** (Claude): Koi's implicit passes are one render encoder per draw, so tile memory pays off when the draws and the tile shader share the program's render encoder. Koi doesn't merge consecutive draws into one pass.
- **Fix: compare-exchange's failure order** (found): the MSL and GLSL emitters read an atomic's failure order for every atomic, which for anything but compare-exchange reads past the end of clang's operands. It crashed `koi-device` now and then on `tests/run/atomics.c`. Only compare-exchange has one now.

### Built

- Device pass: the `koi_tile` kind (`__koim_tile__`); `device/msl.cpp` emits `[[mesh]]`, `[[object]]` and tile functions, SIMD-group matrices and color attachment access.
- `koi.h`: the macros and built-ins above; the Metal runtime builds mesh pipelines (`MTLMeshRenderPipelineDescriptor`) and tile pipelines (`MTLTileRenderPipelineDescriptor`), binds object, mesh and tile arguments and resources, and draws with `drawMeshThreadgroups` and `dispatchThreadsPerTile`.
- Tests: `tests/run/mtsimdmatrix.c` (3 tests), `test_mtgraphics_mesh`, `test_mtgraphics_tile_memory` and `test_mtgraphics_tile_memory_program_pass`, and `tests/errors/backendapis_metal.c`. The Metal runtime suite (101 tests) passes on the M2 Max with Metal's API validation on.
- **Still not built:** binary archives (I24.2), the I24 measurements and evaluation; explicit imageblocks and bfloat16 matrices.

## M24: Investigations

The last of M24's pull requests ([plan](plan.md#m24-metal-backend)): I24.2, I24.4 and I24.5, measured on the M2 Max (macOS 26) with `tests/bench/roundtrip.c`, which now also times the first launch.

- **I24.1: declaring every allocation per encoder** (Claude, from the compute pull request): `useResources` on all live allocations once per encoder, for compute, render, object, mesh and tile stages. Residency sets (`MTLResidencySet`, macOS 15) would replace the per-encoder call with one set updated on `koi_malloc` and `koi_free`; with launches at 0.2 µs (I24.4) there is nothing to win yet, so they wait for a workload that shows the cost.
- **I24.2: no binary archives** (Claude, measured): compiling a kernel's MSL on first launch takes about 56 ms. Metal keeps compiled libraries in the system's shader cache, keyed by their source, so the first launch in later runs takes 1.6–2.1 ms with nothing from Koi (a changed kernel compiles again: 58 ms, then 1.8 ms). Binary archives would save only those 2 ms per kernel, for the cost of managing an archive per device and OS on disk, so Koi doesn't use them.
- **I24.3: struct layout** (Claude, from the compute pull request): MSL structs keep the C layout, with explicit padding where C aligns further, and a `static_assert` on each struct's size, so a mismatch is a compile error rather than wrong data; `float3` and `half` fields read as the C types do.
- **I24.4: launch overhead against Dawn's Metal backend** (measured; Koi's Metal against `KOI_BACKEND=webgpu`, Dawn on Metal, same binary):

  | | Metal | Dawn (Metal) |
  |---|---|---|
  | queued launch | 0.2 µs | 0.9 µs |
  | launches including completion | 1.8–6.3 µs | 3.5–7.5 µs |
  | 4 KiB host to device, launch, device to host | 148–250 µs | 155–202 µs |
  | first launch, compiled before / new source | 1.7 / 57 ms | 2.6 / 54 ms |

  A queued launch on Metal records into the open compute encoder with `setBytes`, about 4 times cheaper than Dawn's. A round trip is dominated by waiting for the command buffer to finish, on both.
- **I24.5: Metal 4** (Claude, a written evaluation as the user decided; no Metal 4 API in M24):
  - **Command model.** Metal 4 separates command buffers from queues and allocators, binds resources through argument tables instead of per-encoder `set*` calls, makes residency sets the only way to make resources resident, merges compute and blit work into one encoder, and leaves hazard tracking to explicit barriers. Koi's Metal backend already matches the parts that matter for it: one encoder for many launches, arguments by bytes, and everything resident. Moving would mean barriers between dependent launches (as the Vulkan backend has) in exchange for lower CPU cost per launch, which is already 0.2 µs. It needs macOS 26 and an Apple7 or later GPU, so it would be an extra path beside Metal 3, not a replacement.
  - **Shader tensors.** Metal 4 adds tensor resources and tensor operations in MSL (matrix multiplies and convolutions over tiles larger than SIMD-group matrices, which several SIMD-groups share, and which newer GPUs run on their neural accelerators). This is the successor to `koim_simdgroup_matrix_*` for machine learning kernels, and the natural `koim_` extension for it is a tensor type and `matmul` built-ins in the way cooperative matrices are exposed today.
  - **Recommendation** (Claude): keep Metal 3 as the base. Add residency sets first when a workload shows the per-encoder cost, then Metal 4 tensors as a `koim_` feature after the release, beside ray tracing; adopt the Metal 4 command model only once the minimum macOS reaches 26.

## M24: Done

Checked against the plan's "done when":

- **The runtime and graphics suites pass on Metal on the M2 (run by hand):** the runtime suite with `KOI_BACKEND=metal` (101 tests, with Metal's API validation on) and the threads test. As on Vulkan, the generic graphics tests (`test_graphics`, `test_textures`, `test_example_triangle`, `test_vformats`) draw with `koiw_draw` and WebGPU's types, so they stay WebGPU's; Metal's graphics suite is `tests/run/mtgraphics.c` (16 tests) with `tests/run/mtsimdmatrix.c`. Generic graphics on every backend is M26's.
- **Linux CI still passes:** yes, for each pull request (#49, #50, #51 and this one).
- **A program compiled for WebGPU and Metal runs on either on the Mac:** the runtime binary passes with `KOI_BACKEND=webgpu` (134 tests, Dawn on Metal) and `metal`; the error tests pass on the Mac (15).
- **`koim_` has its raw and high-level layers:** yes (#49, #50). Feature set 2 is built (#51), except explicit imageblock layouts and bfloat16 matrices; ray tracing waits for after the release, as planned.
- **Investigations:** I24.1–I24.5 above.

## M25: OpenGL ES 2.0

The first of M25's pull requests ([plan](plan.md#m25-opengl-es-20-backend)): the GLSL ES 1.00 emitter and the `koigles20_` runtime, tested on headless EGL. WebGL 1, the Linux window example and the I25 investigations follow.

### Decisions

- **Lenient by default, like the other native backends** (Claude): `gles20` is one of koicc's default backends on Linux and macOS, so a shader strict GLSL ES 1.00 can't express (bitwise operators, `while`, unsigned arithmetic that needs it) is left out with its reason rather than failing the compile; drawing it returns `KOI_ERROR_UNSUPPORTED` with the reason. Naming `gles20` in `--koi-backends` makes every shader required, as the plan's strict mode says.
- **`unsigned` is `int`** (Claude): GLSL ES 1.00 has no unsigned type. Values above 2^31 and wrapping differ, which is rare in shader code; 8-, 16- and 64-bit integers, `half` and `double` are compile errors.
- **`%` is a helper** (Claude): GLSL ES 1.00 has no integer `%`; `a % b` becomes `koi_imod(a, b)` (C's truncating remainder). Comparisons are wrapped as `int(...)` where C uses their value.
- **Pointers by how they are read** (Claude, from R25): a pointer read only at constant indices becomes uniforms (one per leaf field, or a uniform array); one read at other indices becomes an RGBA32F data texture with each element starting a texel, read through a generated `koi_fetch<i>(int)`; a device function's pointer parameters become `in` or `inout` copies. Data textures are cached per allocation and uploaded again only when a launch, copy or `koi_host_acquire` wrote the allocation since (a per-allocation write generation).
- **Hidden index attributes** (Claude): GLSL ES 1.00 has no `gl_VertexID` or `gl_InstanceID`, so a shader that uses `koi_vertex_index` or `koi_instance_index` gets float attributes fed from a shared counting buffer (exact to 2^24), with divisor 1 for the instance index.
- **Render targets are drawn upside down** (Claude): the vertex shader multiplies `gl_Position.y` by a `koi_flip` uniform, so that a texture's row 0 is the top as in WebGPU, Vulkan and Metal and `koigles20_texture_read` returns rows top first; the front face is reversed to match, and `koi_frag_coord` is corrected with a `koi_fcy` uniform. Framebuffer 0 (a window) is drawn the right way up. Depth is mapped from 0..1 to GL's -1..1 in the vertex shader.
- **Sampler state lives on the texture** (Claude): OpenGL ES 2.0 has no sampler objects, so a texture parameter takes the state of the one sampler it is sampled with in the shader (two samplers on one texture is a compile error), set before each draw. `koigles20_sampler` is a small struct of GL enums.
- **The context is made current where it is used** (Claude): `koigles20_init` wraps the current EGL context, or makes a headless one (an EGL device display, Mesa's surfaceless platform, or the default display with a 1x1 pbuffer) when none is current. Koi's own context is made current on the calling thread before each GL call; a program's context must already be current.
- **EGL devices for adapters** (Claude): GLVND picks the first vendor's EGL, so the headless context chooses an EGL device itself (`EGL_EXT_device_enumeration`): a hardware one by default, Mesa's software one (llvmpipe) with `KOI_ADAPTER=cpu`, as `KOI_ADAPTER=cpu` picks lavapipe on Vulkan.
- **GL errors only with `KOI_DEBUG`** (Claude, user's rule that defaults are fast): `glGetError` stalls some drivers, so draws check it only in debug mode; shader compile and link errors are always reported.
- **Raw textures are pointer-sized handles** (Claude): `koigles20_texture2d` and `koigles20_texture_cube` parameters take `koigles20_texture_name(name)`, so that `__koigles20_` shaders call the same `koi_texture2d_sample` as generic ones (the built-ins take a union of every backend's handle).
- **No vertex shader texture limits beyond the device's** (Claude): a draw that needs more texture units than `GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS` (or vertex ones) fails with `KOI_ERROR_LIMIT_EXCEEDED`.
- **Not supported on OpenGL ES 2.0** (Claude, user's rule to list them): compute shaders (kernels run on the CPU), device functions called across files from shaders, 3D, array, multisampled, integer and storage textures, `koi_texture*_load` and the other non-sampling built-ins, indirect draws, sample masks and indices, and reading back textures other than `GL_RGBA`/`GL_UNSIGNED_BYTE`.

### Built

- `device/gles.cpp`: the GLSL ES 1.00 emitter (types, expressions, Appendix-A loops, constant-index checks, struct and array initializers, device functions, uniforms and data textures from two-phase pointer probing, attribute records, textures and samplers, built-ins, several fragment outputs with `EXT_draw_buffers`, `gl_FragDepthEXT`), the binding records the runtime reads, and `#ifdef __KOI_BACKEND_GLES20__`.
- `koi.h`: `koigles20_init` and the EGL getters, `koigles20_has_extension`, the memory calls, `koigles20_draw`, `koigles20_draw_prepare`, `koigles20_draw_depth_only` and `koigles20_draw_config` (depth, stencil, blending, several targets, viewport, scissor, culling, indices, instancing), `koigles20_texture` (2D, cube, depth and stencil renderbuffers; create, destroy, write, read, clear, handle), `koigles20_sampler_create`; EGL and GLES loaded with `dlopen` (ANGLE from `KOI_ANGLE_DIR` on macOS); `KOI_BACKEND=gles20`.
- Tests: `tests/run/glesgraphics.c` (14 tests: generic and `__koigles20_` shaders, viewport and scissor, vertex pulling with data a kernel writes, uniforms with structs and matrices, attributes with instancing and 16- and 32-bit indices, 2D and cube textures and render-to-texture, depth and depth-only draws, blending, stencil, several targets, built-ins and culling, loops and discard, shaders GLES 2.0 can't run). CI runs the runtime suite with `KOI_BACKEND=gles20` on the RTX 2080's EGL device and on llvmpipe; both return OpenGL ES 3.2 contexts, so the strict ES 2.0 check waits for WebGL 1.
- **Still not built:** WebGL 1, the Linux window example, the I25 investigations.

## M25: WebGL 1, the window example and investigations

The second of M25's pull requests: OpenGL ES 2.0 contexts on the web as WebGL 1, the Linux window example, I25.1–I25.4 and the done check.

### Decisions

- **WebGL 1 without EGL** (Claude): under Emscripten the runtime takes the GL functions from Emscripten's WebGL library (`-lGL`, which koicc adds) and replaces EGL with its html5 WebGL calls: Koi's own context is WebGL 1 on a hidden canvas of its own (`#koi-gles20`) with WebGL's extensions enabled, and a program's current WebGL context is wrapped with the extensions Koi uses enabled. `gles20` joins the web's default backends (`webgpu,gles20,cpu`).
- **Extension names** (Claude): WebGL's are `GL_WEBGL_draw_buffers` and `GL_ANGLE_instanced_arrays`; Koi accepts them where it looks for `GL_EXT_draw_buffers`. In shaders the directive is still `GL_EXT_draw_buffers`, which WebGL accepts.
- **Clearing the program's framebuffer** (Claude): a draw without targets clears the current framebuffer with `color[0].clear` (a color attachment without a texture) and `depth.clear`, so a window's frame is one call.
- **The window example loads Xlib and EGL itself** (Claude, plan's "no new dependency"): the runner has neither X11 nor EGL headers, so `examples/gles/window.c` declares the few functions it uses and loads `libX11.so.6` and `libEGL.so.1` with `dlopen`. Without `$DISPLAY` (or with `--headless`) it draws one frame into a 256x256 pbuffer, checks it and saves `window.ppm`; CI runs that (`example.gles.window`).
- **WebGL 1 in CI is Chrome's** (Claude): headless Firefox on Linux has no WebGL without a display server ("Exhausted GL driver options", whatever the `webgl.force-enabled`, EGL and sandbox settings), and the runner has no Xvfb. Chrome's WebGL 1 runs on ANGLE, a strict OpenGL ES 2.0 implementation, which is what the test is for.

### Investigations

- **I25.1: strict OpenGL ES 2.0 contexts.** Native drivers return OpenGL ES 3.2 contexts for a version 2 request (NVIDIA 620 and Mesa 26 llvmpipe both), which accept GLSL ES 1.00 shaders but lift ES 2.0's limits (NPOT textures, float textures and 32-bit indices without extensions). Chrome's WebGL 1 is a strict ES 2.0 context on ANGLE, and the GLES suite passes on it (`run.gles20.browser-chrome`: the 14 OpenGL ES 2.0 tests and `test_saxpy`, every one run, several targets included). Firefox's WebGL 1 needs a display server on Linux (above). The Chrome stable package links ANGLE statically, so it has no `libEGL.so`/`libGLESv2.so` to load natively; ANGLE's libraries for macOS come from Chrome for Testing in the final Mac cleanup, as decided.
- **I25.2: where ANGLE comes from.** Not built: the user chose Chrome for Testing's ANGLE for macOS, checked in the final Mac cleanup. On Linux CI the strict check is WebGL 1 (I25.1), so no ANGLE is fetched for Linux.
- **I25.3: re-uploading written allocations.** The draw of N points reading N elements, best of 10 on the RTX 2080 (on llvmpipe drawing dominates and the difference is noise):

  | N | data texture, unchanged | data texture, written | attributes, unchanged | attributes, written |
  |---|---|---|---|---|
  | 4,096 | 0.05 ms | 0.07 ms | 0.05 ms | 0.05 ms |
  | 65,536 | 0.09 ms | 0.28 ms | 0.09 ms | 0.17 ms |
  | 1,048,576 | 0.85 ms | 4.9 ms | 0.84 ms | 2.3 ms |

  Unchanged allocations cost nothing extra (the per-allocation write generation works). A written one is uploaded whole: about 1.4 ms per 8 MB as a buffer and 4 ms per 16 MB as a data texture (repacked to whole texels). Decision (Claude): keep whole-allocation uploads. Tracking written ranges would help only programs that rewrite a small part of a large allocation every frame, and OpenGL ES 2.0's targets are small devices where such buffers are rare.
- **I25.4: which existing graphics shaders strict GLSL ES 1.00 allows.** With `--koi-backends=webgpu,gles20,cpu`, about half of the generic shaders in `graphics.c` (12), `vkgraphics.c` and `mtgraphics.c` (13 each) compile, and most of those in `vformats.c` (whose one attribute shader fails on its integer formats). What stops the rest: bitwise index math in the full-screen-triangle vertex shader every file shares (`(i << 1) & 2`; `glesgraphics.c` writes it with comparisons), integer and `__flat__` varyings, integer color targets, fragment shaders that write memory or call `printf`, packed `koi_unorm8x4` values, and integer and packed vertex formats. These are what OpenGL ES 2.0 lacks, so the GLES suite is its own (`glesgraphics.c`) rather than these files under `#ifdef`s.

### Built

- `koi.h`: the Emscripten path (WebGL 1 contexts, Emscripten's GL functions, the canvas's drawing buffer as framebuffer 0's size), clears of the program's framebuffer; `driver/koicc.cpp`: `gles20` in the web's default backends, `-lGL`.
- `examples/gles/window.c` and its Makefile; the `example.gles.window` test.
- Tests: `run.gles20.browser-chrome` (WebGL 1, with the browser tests), `example.gles.window`.

## M25: Done

Checked against the plan's "done when":

- **The GLES 2.0 graphics tests pass on llvmpipe:** yes, `glesgraphics.c` (14 tests) with the rest of the runtime suite (`run.*.gles20-cpu`), and on the RTX 2080's EGL device (`run.*.gles20-gpu`).
- **In Chrome and Firefox under WebGL 1:** Chrome yes (`run.gles20.browser-chrome`, every test run). Firefox not in CI: headless Firefox on Linux has no WebGL without a display server (I25.1); it is listed with the unsupported items.
- **On the Mac through ANGLE:** the final Mac cleanup, as decided.
- **An example draws to a window on Linux:** `examples/gles/window.c`, an X11 window with EGL, no new dependency; CI builds it and draws headless into a pbuffer (`example.gles.window`).
- **Investigations:** I25.1–I25.4 above.

## M26: Contexts and backend choice

The first of M26's pull requests ([plan](plan.md#m26-unified-api)): the milestone's detailed plan, `koi_init` with a backend order, and the backend query.

### Decisions

- **The milestone in four pull requests** (Claude): contexts and backend choice; generic textures and samplers; generic draws; then docs, examples, limits and the done check. The plan has the scope of each.
- **`koi_init(order, &ctx)` replaces `koi_init_default`** (Claude, breaking renames allowed): there is one way to make a generic context, and `koiw_init`, `koiv_init`, `koim_init` and `koigles20_init` stay the per-backend ones. `order` is a `KOI_BACKEND_NONE`-terminated list, so `NULL` is the default and a single backend is `(const koi_backend[]){KOI_BACKEND_VULKAN, KOI_BACKEND_NONE}`.
- **`koi_backend` values are the runtime's backend bits** (Claude): 1, 2, 4, 8, 16, so the enum converts without a table and a mask of backends is an `unsigned`.
- **Falling back** (Claude): each backend in the order is tried until one starts; when none does, the error lists each backend's reason. With `KOI_DEBUG` each failure is printed as it happens. `KOI_BACKEND` names exactly one backend, with no fallback, and naming one the program wasn't compiled for, or one the runtime lacks, is `KOI_ERROR_UNSUPPORTED`. `KOI_ADAPTER=host` still means the CPU runtime, and an unknown `KOI_ADAPTER` is `KOI_ERROR_INVALID_VALUE` up front (otherwise the CPU at the end of the order would hide it).
- **The program's backends reach the runtime** (Claude): koicc builds the runtime object with `KOI__PROGRAM_BACKENDS` when `--koi-backends` is given, so a program compiled for `webgpu,cpu` never starts on Vulkan. Without the flag the runtime object is the shared one (every backend).
- **Tests keep WebGPU unless they name a backend** (Claude): the runner sets `KOI_BACKEND=webgpu` when a test doesn't set it, since the suites without one were written for WebGPU. `test_errors_backend_choice` checks the order, the fallback past a missing backend, `KOI_BACKEND`, and the native default. Examples using `koiw_` textures call `koiw_init` until they move to the generic API.

## M26: Generic textures and samplers

The second of M26's pull requests: `koi_texture` and `koi_sampler` as Koi objects on every backend, and the generic parameter types as their handles.

### Decisions

- **`koi_texture *` and `koi_sampler`** (Claude): a texture is an object made and freed through a pointer, like `koi_context`, so `koi_texture2d` and the other texture parameter types are `koi_texture *`. Samplers keep the name the parameter type already had, `koi_sampler`, now a handle to a Koi object (`struct koi__sampler *`), as `koiv_sampler` and `koim_sampler` are handles.
- **Generic handles become native ones at each launch and draw** (Claude): live objects are in a hash set; `koi__launch` and `koi__shader_args` replace a registered handle with its backend's (a `WGPUTextureView`, `VkImageView`, `id<MTLTexture>` or GL texture name), and pass anything else through, so the backend parameter types (`koiv_texture2d` in a `__koiv_` shader beside a generic `koi_sampler`) still take raw handles. A texture of another context fails the launch with `KOI_ERROR_INVALID_VALUE`. No compiler change was needed: the emitter finds the types by their typedef names.
- **The backends' `*_texture_handle` and `*_sampler_handle` are gone** (Claude, breaking renames allowed): they cast native handles to WebGPU types for generic parameters, which now take Koi objects. `koi_texture_from_koiv` and the like replace them. Tests and examples of the WebGPU API that passed raw views to generic parameters use the `koiw_` types (`koiw_texture2d`, `koiw_sampler`); PR 3 moves the generic ones to generic draws.
- **`koi_format`** (Claude): WebGPU's set of plain color formats, `RGB10A2_UNORM`, `RG11B10_UFLOAT`, and the depth and stencil formats, zero being `RGBA8_UNORM` so a zeroed descriptor is the common texture. One table maps each to WebGPU, Vulkan, Metal and OpenGL ES 2.0. `DEPTH24_PLUS` is `D32_SFLOAT` on Vulkan and `Depth32Float` on Metal (WebGPU allows any depth of at least 24 bits; Apple GPUs have no 24-bit depth), and `DEPTH24_PLUS_STENCIL8` is `D24_UNORM_S8_UINT` on Vulkan, or `D32_SFLOAT_S8_UINT` where the device lacks it. `koi_format_supported` is the query.
- **One descriptor** (Claude): dimension (2D, cube, 3D, 1D), format, size, layers, levels, samples and usage (sampled, storage, render target; zero for everything the format allows, as each backend's high-level layer already does). Copies are of a whole level of one layer, as in the Vulkan and Metal APIs, with an optional row pitch; on OpenGL ES 2.0 Koi repacks rows. Clears take a `koi_clear_value` (color as doubles, integers for integer formats; depth; stencil) and clear every level and layer: on WebGPU through a view per level and layer, made the first time and kept.
- **What each backend has for now** (Claude): WebGPU everything; Vulkan and Metal 2D textures and 2D arrays (their high-level layers make only those; cube, 3D and 1D wait for a need); OpenGL ES 2.0 2D and cube textures in the formats it has (`rgba8unorm`, `r8unorm` as luminance, the 16- and 32-bit float ones with their extensions) and depth and stencil renderbuffers, which shaders can't read; the CPU runtime none, since CPU kernels can't read textures. WebGPU's 3D textures clear to zero only. Each is `KOI_ERROR_UNSUPPORTED` with the reason, and listed with the unsupported items at the end.
- **Generic samplers on OpenGL ES 2.0 sample the base level** (Claude): a mipmapped minification filter makes an incomplete texture of any texture without a full mip chain on OpenGL ES 2.0, which can't limit the levels; `koigles20_sampler_desc` still gives mipmapped filters. Comparison samplers are `KOI_ERROR_UNSUPPORTED` there.
- **Objects left at `koi_context_destroy` are freed with it** (Claude), natives included, so the hash set never holds a dead context's objects.
- **Metal is written but not run** until the final Mac cleanup (as decided for Mac work).

### Built

- `koi.h`: `koi_format`, `koi_texture_desc`, `koi_texture_create` / `_destroy` / `_get_desc` / `_write` / `_read` / `_clear`, `koi_sampler_desc`, `koi_sampler_create` / `_destroy`, `koi_format_supported`, `koi_format_name`, `koi_format_size`, `koi_texture_get_*` / `koi_texture_from_*` and `koi_sampler_get_*` / `koi_sampler_from_*` per backend, handle translation at launches and draws.
- Tests: `tests/run/gtextures.c` (formats, round trips with levels and row pitches, kernels writing storage textures and loading sampled and integer ones, clears of levels and layers, depth, samplers, native handles both ways, errors), run on WebGPU (RTX 2080 and lavapipe), Vulkan (both), OpenGL ES 2.0 (both, and WebGL 1 in Chrome) and the CPU runtime (unsupported); `vkgraphics.c`, `mtgraphics.c` and `glesgraphics.c` pass generic objects to generic shaders and kernels.

## M26: Generic draws

The third of M26's pull requests: `koi_draw`, `koi_draw_prepare` and `koi_draw_depth_only` with `koi_draw_config` on every backend.

### Decisions

- **The generic draw is a translation to the backend's raw draw** (Claude): `koi_draw_config` (targets as `koi_texture`s with a level and layer, Koi's enums for primitives, culling, compare, stencil operations, blend factors and operations, index formats) is turned into the current backend's draw config, the views or GL names of its targets looked up, and the backend's own draw path started, so pipelines are cached as before. Zero fields are WebGPU's defaults (depth `LESS`, `KOI_BLEND_DEFAULT` for one and zero, `KOI_COLOR_WRITE_NONE` as its own bit so zero means every channel). A bad enum is `KOI_ERROR_INVALID_VALUE`, and a draw on the CPU runtime `KOI_ERROR_UNSUPPORTED`.
- **What each backend can't do for now** (Claude): Vulkan draws to level 0 and layer 0 of its targets (its high-level layer makes one view per texture) and has no `NEVER` depth compare; OpenGL ES 2.0 has no indirect draws, first instance, base vertex, resolve targets or min and max blending, at most 4 color targets, and one blend state and write mask for every target. Each is `KOI_ERROR_UNSUPPORTED` with the reason, listed with the unsupported items at the end.
- **A new generic suite instead of moving `graphics.c` and `textures.c`** (Claude, changing the plan): those test the WebGPU API's own draw config, formats and pipelines in depth, and stay as they are with the `koiw_` types. `tests/run/gdraw.c` is the generic suite: clears, scissors, viewports, sampling, depth compares and read-only depth, depth-only draws, alpha, additive and reverse-subtract blending, write masks, indexed draws with 16-bit indices, strips, culling, stencil, and two targets, on every backend. `examples/basics/triangle.c` moved to the generic API (the host writes its checkerboard on OpenGL ES 2.0, where kernels can't write textures) and now runs on Vulkan and OpenGL ES 2.0 too; `triangle_raw.c` stays WebGPU's.
- **Stencil operations on OpenGL ES 2.0 accept `KOIGLES20_ZERO`** (Claude, a fix): the raw config's zero meant "keep", so `GL_ZERO` couldn't be asked for; stencil operations now go through the same zero-means-default mapping as blend factors.
- **A lavapipe bug, worked around in the test** (Claude): on Vulkan with lavapipe, a fragment shader's by-value parameters, which Koi puts in push constants after the vertex shader's at offset 128, read as zero after some vertex shaders (one reading hardware vertex attributes, or one with only scalar parameters and a `koi_f32_4` output), though not after one pulling vertices from a pointer. The same SPIR-V works on the RTX 2080 and through Dawn on lavapipe. Splitting the push constant ranges per stage and changing the bind order made no difference. The indexed test's fragment shader takes no by-value parameter; the bug is listed with the unsupported items at the end, to report to Mesa.
- **Node runs the wasm tests with `--single-threaded`** (Claude, a fix): with the new tests, the first JSPI shard on the CPU runtime ended every test and printed its results, then hung in `process.exit`, its main thread waiting on a V8 worker thread. No test caused it alone (each passed by itself, and the same tests passed under a filter); it depended on which tests ran together. Without V8's worker threads it exits every time, and the wasm suites take no longer.
- **Metal is written but not run** until the final Mac cleanup.

### Built

- `koi.h`: `koi_draw_config`, `koi_color_target`, `koi_depth_target`, `koi_blend`, `koi_blend_component` with `koi_blend_alpha`, `_additive` and `_premultiplied`, `koi_primitive`, `koi_cull_mode`, `koi_index_format`, `koi_blend_op`, `koi_blend_factor`, `koi_stencil_op`, `koi_stencil_face`, `koi_viewport`, `koi_scissor`, `KOI_COLOR_WRITE_*`, `KOI_MAX_COLOR_TARGETS`, and `koi_draw` / `koi_draw_prepare` / `koi_draw_depth_only`, translated for WebGPU, Vulkan, Metal and OpenGL ES 2.0.
- Tests: `tests/run/gdraw.c`, run on WebGPU (RTX 2080 and lavapipe), Vulkan (both), OpenGL ES 2.0 (both, and WebGL 1 in Chrome) and the CPU runtime (unsupported); `test_example_triangle` on every backend.

## M26: Done

The last of M26's pull requests: limits, the README and examples on the generic API, and the done check.

### Decisions

- **`koi_context_get_limits`** (Claude): a `koi_limits` of the largest 2D texture, the workgroup size per dimension, invocations and `__shared__` bytes, the range of subgroup sizes (0 when kernels have no subgroup operations), and the largest allocation. WebGPU reports the device's limits and the adapter's subgroup range; Vulkan its device limits, and the subgroup range from Vulkan 1.3's properties (the fixed subgroup size before 1.3; Koi doesn't ask for a size, so a pipeline may get any in the range); Metal the device's threadgroup limits, 16384 for textures, and 32 for Apple GPUs' SIMD groups (8 to 64 on Intel and AMD Macs); OpenGL ES 2.0 `GL_MAX_TEXTURE_SIZE`, with the CPU runtime's values for kernels. The CPU runtime has no fixed limits, so it reports WebGPU's portable ones (256 × 256 × 64, 256 invocations, 16384 bytes) and subgroups of one, so that sizes chosen from them work on every backend.
- **Examples of a backend's own API stay on it** (Claude): every example uses the generic API except `triangle_raw.c` (WebGPU's objects, beside the generic `triangle.c`) and `gles/window.c`, which draws into the program's own EGL window, framebuffer 0, which generic draws have no target for (window surfaces are not part of the generic API).
- **The done check** (Claude): `example.backends.gpu` and `.cpu` build `examples/basics/triangle.c` with koicc's defaults and run the one binary with `KOI_BACKEND=webgpu`, `vulkan`, `gles20`, unset (Vulkan, the native default), and `cpu` (which fails with `KOI_ERROR_UNSUPPORTED` and the reason, as the CPU runtime has no textures). The generic suites (`gtextures.c`, `gdraw.c`) and the examples already ran in every Linux variant of the runtime binary (WebGPU, Vulkan and OpenGL ES 2.0 on the RTX 2080 and on lavapipe or llvmpipe, the CPU runtime, wasm and WebGL 1 in Chrome), which is the generic test matrix in CI.
- **Done when**: met on Linux. The Metal side (generic textures and draws, limits) and WebGPU on the Mac wait for the final Mac cleanup, as decided.

### Built

- `koi.h`: `koi_limits` and `koi_context_get_limits` for WebGPU, Vulkan, Metal, OpenGL ES 2.0 and the CPU runtime.
- Tests: `test_gtextures_limits` (portable minimums, and a texture of the largest size); `example.backends.*` in `tests/CMakeLists.txt` with `runner.py backends`.
- README: the backends, status and introduction describe every backend and the generic API.

## Final Mac cleanup

The cleanup pass at the end of M22–M26 on the MacBook (M2 Max, macOS 26), as decided: the full suites, I22.2, ANGLE, and the list of what Koi doesn't support.

### Results

- **The full suites pass on the Mac**: 83 tests before ANGLE, 89 with it, on WebGPU (Dawn on Metal), Metal, OpenGL ES 2.0 on ANGLE, the CPU runtime, wasm in node, and the memory tiers. The Metal side of M26, written without running it, passed the first time: generic textures, samplers, draws, `koi_context_get_limits` (16384, 1024 × 1024 × 1024, 1024 invocations, 32 KiB, subgroups of 32) and the triangle example.
- **Fixed**: the header test compiled the implementation as C, while on macOS it is Objective-C (as koicc builds it); and the macOS-14 fallback for `MTLCompileOptions.fastMathEnabled`, behind `@available`, warned under `-Werror` on newer SDKs, so the warning is silenced there.

### Decisions

- **ANGLE from Chrome for Testing 151** (Claude, keeping the user's choice of source): Chrome for Testing shipped ANGLE as `libEGL.dylib` and `libGLESv2.dylib` up to version 151; from 152 Chrome links it in (as Electron does), so no current release has the libraries. `tools/fetch-deps.sh angle` (macOS, and part of the default there) fetches 151.0.7922.138's and keeps the two libraries in `angle-151.0.7922.138/`. A newer ANGLE would have to be built from source. On the M2 it is ANGLE 2.1.28232 on Metal, giving an OpenGL ES 3.0 context, like Linux's drivers (I25.1).
- **OpenGL ES 2.0 on the Mac in the suites** (Claude): `run.*.gles20-angle` and `run.threads.gles20-angle` run the runtime binary with `KOI_BACKEND=gles20` and `KOI_ANGLE_DIR`, when ANGLE is fetched. Every OpenGL ES 2.0 test, `gdraw.c`, `gtextures.c` and the triangle pass on it. `examples/gles/window.c` is X11 and stays Linux-only.
- **The done check on the Mac** (Claude): `example.backends.gpu` there runs the one triangle binary on WebGPU, Metal, OpenGL ES 2.0 (ANGLE), the default (Metal) and the CPU runtime (unsupported, with the reason). M26's done criteria are now met on both platforms.
- **I22.2** (Claude, `tests/bench/tiers.c`: upload, a kernel over the buffer, and read back; the best of four runs; ms):

  | Size | copy: up / kernel / down | map | wrap (default) | Metal |
  |---|---|---|---|---|
  | 1 MiB | 0.04 / 0.43 / 0.20 | 0.03 / 0.21 / 0.03 | 0.03 / 0.45 / 0.04 | 0.03 / 0.47 / 0.03 |
  | 16 MiB | 2.1 / 0.36 / 0.71 | 2.0 / 0.37 / 0.50 | 0.47 / 0.62 / 0.37 | 0.49 / 0.69 / 0.52 |
  | 256 MiB | 30 / 2.0 / 33 | 29 / 2.0 / 5.1 | 5.0 / 2.0 / 5.1 | 5.1 / 2.0 / 5.1 |
  | 1 GiB | 123 / 6.8 / 127 | 120 / 5.9 / 21 | 20 / 6.4 / 20 | 20 / 6.3 / 20 |

  Wrap is the fastest from 16 MiB up, about 6 times the copy path both ways, and kernels run at the same speed on every tier, so wrap stays the M2's default. Map only speeds up read backs. Below 4 MiB the tiers are within noise of each other. The Metal backend matches wrap, as its memory is shared too.

### Not supported

What Koi can't do, by backend and device, from M22–M26 and the test devices (each is `KOI_ERROR_UNSUPPORTED` with the reason, or a compile error where noted):

- **The CPU runtime**: textures, samplers and draws (CPU kernels are C; there is no rasterizer). Device `printf` prints from the host and `assert` aborts the process.
- **Vulkan**: generic textures are 2D and 2D arrays only (no cube, 3D or 1D); draws target level 0 and layer 0; no `NEVER` depth compare in generic draws; inline WGSL (`koiw_wgsl`); mesh draws on a program's own device (`koiv_context_create`), since Koi can't see its extensions. lavapipe: a fragment shader's by-value parameters can read as zero after some vertex shaders (a driver bug, worked around in `gdraw.c`; see "M26: Generic draws"), to report to Mesa.
- **Metal**: `double` and 64-bit types (a compile error); generic textures are 2D and 2D arrays only; explicit imageblock layouts and bfloat16 SIMD-group matrices; ray tracing and Metal 4 (after the release, I24.5); binary archives (I24.2); acquire and release orders before macOS 15 (MSL 3.2).
- **OpenGL ES 2.0**: compute shaders (kernels run on the CPU, by the user's decision); 3D, array, multisampled and storage textures; formats beyond `rgba8unorm`, `r8unorm` and the float ones with their extensions; sampling below the base level; comparison samplers; reading back other than level 0 of `rgba8unorm`; first instance and base vertex (in indirect records too), resolve targets, min and max blending, more than 4 targets and per-target blending; shaders strict GLSL ES 1.00 can't express (unsigned arithmetic, bitwise operators, `while`, dynamic indexing; left out by the lenient default). Per device: several targets need `EXT_draw_buffers`, which the RTX 2080's driver lacks; WebGL 1 in Chrome has no `depth24plus-stencil8`. Window surfaces are only the program's own (`gles/window.c`); generic draws have no window target.
- **WebGPU**: 3D textures clear to zero only. Firefox: `snorm10_10_10_2` vertex formats; WebGL 1 needs a display server on Linux, so it isn't in CI.
- **Generic API**: mesh, task, geometry and tessellation shaders, cooperative and SIMD-group matrices, tile memory and the like stay in the backend APIs; window surfaces aren't generic.
- **Platforms**: Safari is untested (no macOS runner), and there is no Mac CI runner until the Mac mini.
- **Device pointers to atomics**: `koi_dptr(_Atomic T)` is rejected by koicc's checks; use `koi_dptr(void)` for buffers of atomics.

## Examples for every backend

After the final Mac cleanup (User: "Can you create the examples for every backend?").

### Decisions

- **One directory per backend API** (Claude): `examples/webgpu/`, `vulkan/`, `metal/`, `gles/` and `cpu/`, beside `basics/` (the generic API) and `multifile/`. Each program shows what only its backend's API does, checks its results, prints `ok`, and optionally writes an image; each directory has a Makefile like `gles/`'s (`make CC=koicc && make run`).
  - `webgpu.c`: inline WGSL (`countOneBits`) in a `__koiw_device__` function, subgroup sums where the device has them, a 4× multisampled `koiw_texture` resolved into another, and `webgpu.h` on the context's `WGPUDevice`. It also runs in node (checked by hand with JSPI).
  - `vulkan.c`: a list of `double`s the host links with device addresses, walked by a `__koiv_compute__` kernel; a geometry shader turning points into squares; a cooperative-matrix tile at the shape the device lists (16×16×16 on the RTX 2080, 8×8×8 on lavapipe).
  - `metal.c`: an 8×8 SIMD-group matrix tile; a mesh shader drawing quads, whose fragment shader blends by reading its target in tile memory; a tile shader shading each 16×16 tile.
  - `gles/offscreen.c` (new, beside `window.c`): a kernel on the CPU lays out a ribbon that `__koigles20_` shaders draw as a triangle strip of hardware attributes, sampling a repeating texture by its GL name, alpha-blended. It runs on Linux and, through ANGLE, on macOS; `window.c` stays Linux-only.
  - `cpu.c`: a histogram kernel (workgroup memory, a barrier, C11 atomics, `printf`) on a CPU context, with how to step it in a debugger, then the same kernel on the GPU backend `koi_init` starts beside it, whose result must match.
- **Tests** (Claude): `example.cpu`, `example.webgpu`, `example.vulkan` and `example.gles` on Linux, and `example.cpu`, `example.webgpu`, `example.metal` and `example.gles` (with ANGLE) on macOS, each `make` and `make run` with `KOI_BACKEND` unset. `example.gles.window` became part of `example.gles`.
- **`koi_dptr(_Atomic unsigned)` is not a device pointer type** (found): the `noderef` attribute doesn't attach through `_Atomic`, so koicc's checks reject it; buffers of atomics are `koi_dptr(void)`, as in the tests. Listed with the unsupported items.

## Indirect dispatch

After the backend examples (User: "We need to add support for indirect dispatch of shaders." and "Also indirect dispatch for draw calls and any others that make sense").

### Decisions

- **`koi_launch_indirect(kernel, indirect, args...)`** (Claude): `koi_launch` with the grid replaced by a device pointer to a `koi_dispatch_indirect_args` (`x`, `y`, `z`, `uint32_t`, 4-byte aligned), so a kernel can size the next launch on the device. It is `wgpuComputePassEncoderDispatchWorkgroupsIndirect` on WebGPU, `vkCmdDispatchIndirect` on Vulkan and `dispatchThreadgroupsWithIndirectBuffer` on Metal. CPU and OpenGL ES 2.0 contexts run kernels on the host, which reads the counts at the call (after the work before it, as every host launch is synchronous). `num_workgroups` is a built-in on every backend, so kernels see the counts they were launched with. Zero counts launch nothing; counts above the device's limit are the backend's undefined behavior, not checked, as checking would need a read back.
- **Backend versions** (Claude): `koiw_launch_indirect`, `koiv_launch_indirect` and `koim_launch_indirect`, as `koiw_launch` and the others: `KOI_ERROR_INVALID_VALUE` on another backend's context.
- **Checks** (Claude): the pointer must be Koi device memory holding 12 bytes from a 4-byte-aligned offset, else `KOI_ERROR_INVALID_VALUE`; a NULL pointer is `KOI_ERROR_INVALID_VALUE`.
- **Indirect draws on every backend** (Claude): `.indirect` with `.draw_count` (0 means 1) was on WebGPU (one record), Vulkan and Metal. Now:
  - WebGPU draws `draw_count` records, one indirect draw each (WebGPU has no multi-draw indirect).
  - OpenGL ES 2.0 reads the records on the host as the draw is issued (its device memory is host memory) and issues one `glDrawArrays`/`glDrawElements` (instanced where needed) per record, skipping empty ones. A nonzero `first_instance` or `base_vertex` in a record is `KOI_ERROR_UNSUPPORTED`. Generic `koi_draw` passes `.indirect` and `.draw_count` through on every GPU backend.
  - Mesh draws (`koiv_draw_mesh`, `koiv_draw_mesh_tasks`, `koim_draw_mesh`, `koim_draw_mesh_objects`) take `.indirect`: `draw_count` records of three `uint32_t`, the grid of the first shader, replacing the `groups` argument. Vulkan uses `vkCmdDrawMeshTasksIndirectEXT` (more than one record needs `multiDrawIndirect`, as for other draws); Metal loops `drawMeshThreadgroupsWithIndirectBuffer`.
- **Left out** (Claude): indirect draw counts read from device memory (`vkCmdDrawIndirectCount`; WebGPU and Metal have no equivalent outside indirect command buffers), and Metal indirect command buffers. Tile dispatches (`koim_dispatch_tile`) have no indirect form in Metal.
- **Kernel parameters named like the stub's locals** (found): a kernel parameter named `args` (or `ptrs`, `handles`, `frame`, `r`) collided with the host stub's locals; the stub's locals are now `koi__`-prefixed.

### Built

- `koi.h`: `koi_launch_indirect`, `koi_dispatch_indirect_args`, `koiw_`/`koiv_`/`koim_launch_indirect`; indirect dispatch in each backend's launch; `draw_count` in `koiw_draw_config`; `indirect` and `draw_count` in `koigles20_draw_config`; indirect mesh draws on Vulkan and Metal.
- `device/stub.cpp`: the stub's locals renamed.
- Tests: `tests/run/indirect.c` (`test_indirect_launch`: a kernel writes the counts another launch uses, zero counts, a record past the first, and the NULL, misaligned and too-short errors; `test_indirect_backend_api`), `test_gdraw_indirect` (several records, empty ones, indexed and not, too few records, and base vertex on OpenGL ES 2.0), and indirect grids in `test_vkgraphics_mesh` and `test_mtgraphics_mesh`.

## Building with CMake alone

After indirect dispatch (User: "Make it so cmake fetches all of the dependencies and can build koicc, including ANGLE.").

### Decisions

- **Configuring fetches** (Claude): `KOI_FETCH_DEPS` (on by default) runs `tools/fetch-deps.sh` before `project()`, since the pinned Clang it fetches is the compiler, so `cmake -S . -B build` is the whole setup. The script stays the one place the pins live; it skips what's there, so a reconfigure takes under a second. It runs the script's default set (on macOS that includes ANGLE), and with `KOI_BROWSER_TESTS` the browsers too, once (they're the current stable ones, looked up online). `KOI_DEPS_DIR` defaults to `$KOI_DEPS`, else `~/.cache/koi-deps`. The CMake the script would fetch on macOS is still needed to start: `brew install cmake` or `tools/fetch-deps.sh cmake`.
- **ANGLE in the install** (Claude): `cmake --install` puts `libEGL.dylib` and `libGLESv2.dylib` in `lib/koi/angle`; `koicc.cfg` gains `angle_dir`, and `koicc` links native macOS programs with an rpath to it. The runtime looks in `KOI_ANGLE_DIR`, then next to the program (`@executable_path`, which replaces the current directory), then `@rpath`, then the library path. So programs built by an installed `koicc` run OpenGL ES 2.0 with no environment, and a program shipped elsewhere can carry the two libraries beside it. ANGLE is in `THIRD_PARTY_NOTICES.md`.

## M27: Optional WebGPU

After building with CMake alone (User: "Right now WebGPU is a required dependency, it is not guarded in koi.h"). The questions and answers are in the [plan](plan.md#m27-optional-webgpu).

### Decisions

- **`koi.h` without `<webgpu/webgpu.h>`** (Claude): everything that names a WebGPU type is under `#ifdef KOI_WEBGPU`: the `koiw_` API (contexts, launches, draws, textures, samplers, the native-handle conversions to and from `koiw_`) and the runtime's WebGPU code. What the backends share keeps its shape: the `koiw_` texture and sampler handle types and the generic handle unions are `struct WGPUTextureViewImpl *` and `struct WGPUSamplerImpl *`, which is what `webgpu.h` defines them as, so they need no header. Without WebGPU, the runtime declares the WebGPU handles it keeps in shared structs as opaque pointers, and the context's limits are a struct of the six fields Koi reads. `koi__draw_begin` is the draw setup the other backends shared with `koi__draw_start` (which stays WebGPU's). `koi__queue_idle` has nothing to wait for without WebGPU.
- **`--koi-backends` leaves the other GPU backends out too** (Claude, from the answer that a CPU-only program links no C++): koicc defines `KOI_NO_<NAME>` for every GPU backend not listed, in the device and host passes, the stub and the runtime, and links only the listed backends' libraries: Dawn for WebGPU, glslang for Vulkan, `-framework Metal` for Metal, ANGLE's rpath for OpenGL ES 2.0. With neither WebGPU nor Vulkan it links with the C compiler. Namespaced code for a backend that is left out isn't compiled (the device pass no longer gets it as `name-`); before, it was, though the runtime couldn't run it.
- **glslang's own SPIRV-Tools without Dawn** (found): glslang needs SPIRV-Tools, which programs got from Dawn's library (glslang's copy would duplicate it). A program with Vulkan but not WebGPU links the SPIRV-Tools libraries of the glslang release (`spirv_tools_libs` in `koicc.cfg`; installed beside glslang).
- **`koicc.cfg` splits the link libraries** (Claude): `link_libs` (always), `webgpu_libs`, `vulkan_libs`, `spirv_tools_libs`; `webgpu_include` is empty in a Koi built without WebGPU, whose koicc leaves `webgpu` out of its defaults and rejects `--koi-backends=webgpu` with the reason.
- **`-DKOI_WEBGPU=OFF`** (User; details Claude): fetches the default set without Dawn and node, skips `find_package(Dawn)`, builds `koi-device` without Tint's WGSL validation (only WGSL needs it), installs no Dawn, and registers only the `nowebgpu` tests: the rest of the suite runs on WebGPU or compares against it.
- **Stubs name raw handles without `webgpu.h`** (found): generated stubs declared texture and sampler parameters as `WGPUTextureView` and `WGPUSampler`; they are now `struct WGPUTextureViewImpl *` and `struct WGPUSamplerImpl *`, the same types.
- **CPU-only and `gles20,cpu` programs had no kernels** (found, from before M27): the kernel descriptors in stubs came from the WebGPU, Vulkan or Metal pass, so with none of those `koi_launch` didn't link. With no WebGPU, Vulkan or Metal in the list, the WGSL emitter still describes the kernels and its WGSL is dropped, so those programs get the checks a default build has.

### Built

- `koi.h`: the `KOI_WEBGPU` guards above, `KOI_WEBGPU` defined when WebGPU is on.
- `driver/koicc.cpp`: `addBackendFlags` (WebGPU's headers when selected, `KOI_NO_<NAME>` for the rest), the split link libraries and the choice of link driver; `driver/CMakeLists.txt` and `koicc.cfg.in`: the new keys.
- `CMakeLists.txt`, `device/CMakeLists.txt`: the `KOI_WEBGPU` option.
- `device/emitter.cpp`: kernel descriptors without a GPU pass; the raw handle C types.
- Tests: `nowebgpu.cpu`, `nowebgpu.gles20-cpu` and `nowebgpu.vulkan-cpu` (`metal-cpu` on macOS) build `examples/basics` with those lists and run them on the backend `koi_init` starts. They check that no WebGPU symbol is linked and, without Vulkan, no C++ library, and that the triangle fails with the reason on the CPU. CI also builds and tests Koi with `-DKOI_WEBGPU=OFF`.

### Your own WebGPU library

Added during the milestone (User: "koicc should not link dawn, the user of koicc should be able to link their own implementation of WebGPU, either Dawn or wgpu_native"). The decisions are in the [plan](plan.md#m27-optional-webgpu).

- **koicc** (Claude): `--koi-webgpu-lib=none` leaves Dawn's libraries out of the link. The program links its own library. `--koi-webgpu-include=DIR` gives the `webgpu.h` for every pass:
  - It is passed as `-isystem`, ahead of Koi's, where Koi's own include is `-idirafter`.
  - The runtime's cache key includes `webgpu/webgpu.h` and `webgpu/wgpu.h`.
  - The runtime object now comes first on the link line, so a static WebGPU library the program names after its objects resolves the runtime's references.
- **Detecting the implementation** (Claude):
  - `KOI__DAWN`: Dawn's header, recognised by `WGPU_DAWN_TOGGLES_DESCRIPTOR_INIT`.
  - `KOI__WGPU_NATIVE`: `<webgpu/wgpu.h>` is present.
  - Dawn's toggles, host-mapped memory, extended map usages and `wgpuDeviceGetAdapter` are used only under `KOI__DAWN`. Another implementation gets the copy memory tier and an instance of its own.
- **wgpu-native gaps** (found, v29.0.1.1). It doesn't implement:
  - `wgpuInstanceWaitAny`. Koi uses `AllowProcessEvents` callbacks and waits with `wgpuDevicePoll` and `wgpuInstanceProcessEvents`.
  - `wgpuBufferGetMapState`. A staging buffer is unmapped, and reused, only when its map succeeded.
  - `wgpuShaderModuleGetCompilationInfo`, so there are no compilation messages.
  - `wgpuDeviceGetAdapterInfo`, so subgroup sizes come from `wgpuAdapterGetInfo`.

  Immediates are its native feature `WGPUNativeFeature_Immediates`. Koi doesn't use std-layout uniforms there, and leaves immediates off for kernels that use f16, which Naga rejects in immediates.
- **wgpu-native aborts where Dawn reports** (found):
  - A validation error at queue submit panics. Koi skips the submit once an error is pending. `errors.c` leaves out its malformed-launch case on wgpu-native.
  - A vertex format it doesn't map panics: BGRA formats and the formats newer than `unorm10-10-10-2`. Koi reports those formats as unsupported, and `test_vformats` is excluded from its suites.
  - A lost device arrives as a validation error, "Parent device is lost". Koi turns it into `KOI_ERROR_DEVICE_LOST`.
  - On llvmpipe it picks its GL backend unless the instance is limited to Vulkan and Metal, so Koi limits it.
- **Signed remainder on NVIDIA** (found, on wgpu-native): the driver gets `OpSRem` wrong for negative operands. Tint works around this and Naga doesn't. The WGSL emitter now writes `%` on `i32` and `vecN<i32>` as a helper, `koi__srem_<type>`, that computes `a - (a / d) * d` and guards division by zero and `INT_MIN % -1`. That helper runs on every implementation.
- **Workgroup memory on lavapipe** (found): with wgpu-native, lavapipe leaves workgroup memory uninitialised, so `test_atomics` is excluded on `wgpu-cpu`.
- **A static Dawn with Vulkan** (found): Dawn's static library has SPIRV-Tools in it, and so do glslang's libraries. A program that links Dawn's static library itself has to leave Vulkan out, or link Dawn's shared library. The README says so.
- **Not run on macOS**: wgpu-native is fetched for macOS, but its suites are registered only on Linux.

#### Built

- `driver/koicc.cpp`: the two options and their environment variables, `webgpuIncludeFor`, the link order and the cache key.
- `koi.h`: the detection macros and the wgpu-native paths above.
- `device/emitter.cpp`: `koi__srem_<type>`.
- `tools/fetch-deps.sh`: `wgpu` (the wgpu-native release), in the default set and CI.
- Tests:
  - The `wgpu-gpu` and `wgpu-cpu` suites run the unity, runtime and errors binaries built against wgpu-native (label `wgpu`).
  - `webgpulib.dawn` checks that `--koi-webgpu-lib=none` doesn't link without a library, and that it links and runs with Dawn's library named by hand.

## M28: Builds without koicc

A project written with Koi builds with a vanilla C compiler (User: "I want a user to be able to use a koi project with vanilla clang"). The decisions and the scope are in the [plan](plan.md#m28-builds-without-koicc).

### A runtime any compiler builds

#### Decisions

- **What needed `_GNU_SOURCE` (I28.1, found):** compiled as strict C11 with clang 21 and gcc 15, only three things failed, and none of them needs GNU C:
  - `dl_iterate_phdr` and `struct dl_phdr_info`, which the CPU runtime uses to find each thread's copy of workgroup memory. glibc declares them only with `_GNU_SOURCE`, so `koi.h` declares them itself when glibc hasn't. The layout is glibc's ABI, and the callback checks the `size` it is given before reading `dlpi_tls_data`.
  - `strdup`, which is POSIX: replaced by `koi__strdup`.
  - `setenv`, also POSIX, which points the Vulkan loader at lavapipe for `KOI_ADAPTER=cpu`: `koi.h` declares it with the system's prototype.

  Defining `_GNU_SOURCE` inside `koi.h` wouldn't work. A feature macro counts only before the first system header, and a file may include others before `koi.h`.
- **koicc stops passing `-D_GNU_SOURCE`** (Claude). The plan had koicc keep its flags. Dropping `_GNU_SOURCE` instead means every suite builds the runtime the way a vanilla build does. koicc keeps `-std=gnu11`, which only matters for compilers whose default is older than C11.
- **Warning-free** (Claude): a project may compile `koi.c` with its own `-Wall -Wextra -Werror`. The runtime now compiles with no warnings under `-Wall -Wextra` with clang 21, gcc 15 and emcc, at `-O0`, `-O1` and `-O2`, in strict C11 (and GNU17 in the header test; C17 and C23 also compile), for every set of backends (Linux: all, without WebGPU, without Vulkan, without OpenGL ES 2.0, OpenGL ES 2.0 and CPU, CPU only, and wgpu-native's header). The fixes:
  - Vulkan structures are designated initializers (`{.sType = ...}`), which `-Wmissing-field-initializers` accepts.
  - Helpers only some backend sets use are `KOI__UNUSED`, and variables and parameters only some sets use are cast to `void`.
  - The compilation-info message is copied with `memcpy`. gcc's `-Wformat-truncation` flagged the `snprintf`, even with its result checked, at `-O1`.

  `-pedantic` still warns, about things outside ISO C that every supported compiler accepts: `__VA_OPT__` in the public macros, function pointers from `dlsym`, Dawn's `*_INIT` macros, and long GLSL strings.
- **`__KOI_BACKEND_CPU__` by default** (User): `koi.h` defines it in host code (`__KOI_DEVICE__` not defined) unless `KOI_NO_CPU` is defined. `KOI_NO_CPU` also keeps `koi_init` from choosing the CPU backend, like the other `KOI_NO_<NAME>` switches. koicc passes `KOI_NO_CPU` when `--koi-backends` leaves `cpu` out, instead of passing `-D__KOI_BACKEND_CPU__` when it is in. The test of the macro sits inside `#ifndef __KOI_DEVICE__` (found): the device pass parses a file once per backend when the file tests any `__KOI_BACKEND_*__` macro, and Clang reports a `defined()` even in a condition that is false anyway. A test of the form `#if !defined(__KOI_DEVICE__) && ...` made every file look backend-specific, so every file was parsed again for each backend. Two error tests caught it.
- **`koi.c` and `koi.m`** (User; `koi.m` Claude): one file each that defines `KOI_IMPLEMENTATION` and includes `koi.h`, installed in `share/koi`. On macOS with Metal the runtime is Objective-C, so it needs `koi.m`. The `#error` for compiling it as C now says so. Not run on the Mac yet: that is the final Mac cleanup.

#### Built

- `koi.h`: the declarations and replacements above, `KOI__UNUSED`, the warning fixes, `__KOI_BACKEND_CPU__` and `KOI_NO_CPU`.
- `driver/koicc.cpp`: no `_GNU_SOURCE`; `KOI_NO_CPU` in `addBackendFlags`.
- `runtime/koi.c`, `runtime/koi.m`, installed in `share/koi`.
- Tests: `driver.header` builds the implementation in strict C11 and GNU17 with no feature macros and `-Werror` (`-Wall -Wextra`), for each set of backends and for wasm with and without WebGPU, and builds `runtime/koi.c` (`koi.m` on macOS) as a vanilla build would.

### Device code linked ahead, and SPIR-V

#### Decisions

- **Items are resolved at link time, per program or library** (User, option 1): see the plan. I28.2 found what made SPIR-V per file impossible: a kernel's GLSL includes device functions and structs from other files, which the runtime found by name in every registered module. I28.3 found the consequence for libraries: two libraries defining one name differently conflicted at run time.
- **The link step is in `koicc`, not `koi-device`** (Claude). The plan named `koi-device -koi-link`. The link step needs only the objects' notes and glslang, not Clang. `koicc` already reads notes for its link checks (`driver/linkcheck.cpp`), so `driver/devlink.cpp` joins it, and `koicc` links glslang and SPIRV-Tools (Linux). Programs no longer link either, and no longer need the C++ driver for Vulkan. A static Dawn now links beside Vulkan: the duplicate SPIRV-Tools symbols are gone, and so is the README's caveat and the `webgpulib.dawn` test's `--koi-backends`.
- **The note carries the device code** (Claude). After the check lines (I, C, S, W), each object's note has an `X` line per item and backend (WGSL, GLSL, MSL: name, flags, dependencies, escaped text) and a `K` line per kernel and shader: its name, its file's hash, its WGSL and MSL dependencies, and its GLSL flags, dependencies, declarations and body. The stub no longer has item tables. Its `koi__module` registers only printf formats, and its GLSL `koi__kcode` keeps the push-constant layout, with no text except a broken kernel's reason.
- **Kernels are found by name and file hash** (Claude). `koi__kernel` has `tu`, the hash of its file's real path, which the device pass already used for static names, and a `link` slot where the runtime caches the kernel's `koi__linked` once found. A link file registers a `koi__link_table`. Lookup searches the tables, so a program and its shared libraries each register their own and never see each other's items.
- **Every archive member is read** (Claude). The link file is compiled into the link, so it must exist before the linker says which members it used. The link step therefore resolves the kernels of every member. A member the program doesn't use costs link time only, and its kernels are never launched. An item defined differently in two places no longer fails at run time. A kernel takes its own object's definition, else the first. linkcheck still reports differing definitions among the objects and members the program does use, with both locations, as before. Koi's own archives (Dawn's) are skipped.
- **Missing items fail at launch** (Claude). linkcheck already fails the link when a used object calls a device function nothing defines. Elsewhere (unused members, a backend whose translation left an item out), a kernel's missing item becomes `KOI_ERROR_INVALID_KERNEL` when it is launched, naming the item. An untranslatable item becomes `KOI_ERROR_UNSUPPORTED`, with the reason, as before. A kernel no link step saw (a hand-built descriptor, or a program linked without the link file) can still launch on WebGPU and Metal if it uses no items; otherwise it fails with a message that names the link file.
- **The null page is a specialization constant** (Claude). lavapipe's workaround needs a device-specific address in every load. The runtime used to write it into the GLSL. Now `koi_addr` adds `(constant_id 1 << 32) | constant_id 0` below 64 KiB, and pipelines pass the address as specialization constants (compute and graphics). On other devices the constants are 0, and the driver folds `koi_addr` away.
- **Atomics' device needs come from the SPIR-V** (Claude). The runtime enabled `GL_EXT_shader_atomic_int64` and `GL_EXT_shader_atomic_float` only on devices that had them, so a kernel needing them failed to compile elsewhere. The link step always enables them, and records whether the SPIR-V declares `Int64Atomics` or `AtomicFloat32AddEXT`. The runtime checks those (`KOI__ATOMIC64`, new `KOI__ATOMIC_FLOAT`) against `shaderBufferInt64Atomics` and `shaderBufferFloat32AtomicAdd`, so such a kernel is now `KOI_ERROR_UNSUPPORTED` with the feature named, instead of a GLSL compile error.
- **Caches** (Claude). SPIR-V is cached by the hash of its GLSL in `KOI_CACHE_DIR`, as the runtime cached it, and the compiled link file by the hash of its text and flags. A rebuilt program whose kernels didn't change compiles nothing. `KOI_DUMP_GLSL` now applies when `koicc` links. `KOI_NO_PIPELINE_CACHE` covers only Vulkan's pipeline cache.
- **ABI 14** (Claude): `koi__kernel`, `koi__module` and `koi__kcode` changed.
- **Metal not run** (Claude, per the rule that the Mac runs only for Metal features and the final cleanup): MSL items now come from the link file like WGSL's, through the same code path. The Metal run is in the final Mac cleanup, as the plan's done check says.

#### Built

- `device/stub.cpp`: the note's `X` and `K` lines; no item tables; `tu` and the `link` slot.
- `driver/devlink.cpp` (new): reads notes (`readNotes`, shared with linkcheck), resolves items per backend, assembles each kernel's GLSL with the prelude moved from `koi.h`, compiles SPIR-V (cached), and writes the link file. `driver/koicc.cpp`: the link step on every link, the link file compiled (cached) and linked after the runtime, glslang out of program links, shared cache and compile helpers.
- `koi.h`: `koi__linked`, `koi__link_table`, `koi__register_link`; WGSL and MSL items from the link; Vulkan modules from linked SPIR-V with the null page as specialization constants; no glslang, GLSL prelude or name lookup.
- Build: glslang and SPIRV-Tools linked into `koicc`, no longer installed for programs; `koicc.cfg` loses `vulkan_libs` and `spirv_tools_libs`.
- Tests: `driver.linkcheck` links an archive whose unused member defines an item differently, and runs the program; the error tests' hand-built kernels follow the new descriptor; `webgpulib.dawn` links a static Dawn with every backend. The full suite passes (149 tests).

### Portable generated files

#### Decisions

- **The stub is the generated file** (Claude). `koi-device` now always writes each backend's part of the stub under a guard, and `koicc --koi-emit` copies it without koicc's note and its list of `.wgsl` files read. `koicc`'s own builds therefore compile the same text that other compilers do, and the full suites test it. The guards are `koi.h`'s (`KOI__IF_WEBGPU` ... `KOI__IF_CPU`), which follow `KOI_NO_<NAME>` and the platform, rather than a bare `#ifndef KOI_NO_<NAME>` as the plan said. A Linux build then carries no MSL, and a build without the Vulkan headers no SPIR-V. The link file is guarded the same way.
- **Every backend** (Claude). `--koi-emit` compiles for WebGPU, Vulkan, Metal, OpenGL ES 2.0 and the CPU on Linux (MSL is written on Linux), each as lenient as `koicc`'s defaults. On macOS there is no Vulkan, since `koicc` has no glslang there. Kernels in files generated on a Mac are therefore not available on Vulkan. `--koi-backends` narrows the list.
- **What depends on the target** (I28.4, measured). The stub's host-side layouts are the CPU call frame and the types of by-value parameters. The consumer's compiler already lays both out: the frame is a C struct of the parameters' types, and by-value structs are reproduced field by field with their alignments. Vertex attribute records hold only fixed-size types. What device code fixes about the target:
  - the width of pointers it stores in memory (device structs, arenas, `%p`), recorded where the WGSL pass sizes them and for pointer fields;
  - `long`'s width (device code accepts `long` only where it is 32-bit);
  - `char`'s sign;
  - the sizes of by-value structs.

  Each becomes an `_Static_assert` naming the source, and only when the file's device code depends on it. A file without any compiles for any target; a Linux-generated file compiles for wasm32 in the test. Not covered: device code under `#if`s that test the target (evaluated where the file was generated), and `-fshort-enums`.
- **A generated set is complete** (Claude). With `--koi-emit`, a kernel calling a device function that none of the files define is an error naming the kernel, the function and the file (`DevLinkOptions::Complete`). `koicc`'s own links keep the error at launch, since unused archive members may lack items. The files are also checked together as a link would check them (items defined differently, recursion).
- **Stale files** (Claude). Each generated file names its sources relative to itself, with a 64-bit FNV-1a hash of each source's bytes. `koicc` compiles a generated file as plain C, with the host compiler alone, and warns if a source it can find has changed. Headers aren't hashed; the CMake helper (PR 5) regenerates from the build's dependencies.
- **Paths as given** (Claude): sources are named in messages as they were given, like `__FILE__`. The test runs `--koi-emit` from the project with relative paths, and checks that no absolute path is left.
- **Sources with their generated files are compiled by the C compiler** (Claude). `koicc` would compile their kernels a second time, and the link would fail on duplicate stubs. The README says so.
- **No ABI change**: the descriptors are the same; only their initializers use the guards.

#### Built

- `koi.h`: `KOI__IF_<NAME>` guards.
- `device/stub.cpp`: each backend's code under its guard, the WGSL texts under `KOI__IF_WGSL`, the CPU body under `__KOI_BACKEND_CPU__`, the target asserts, and the note between markers.
- `device/emitter.cpp`: the target facts (`TuOutput::Asserts`) from `ptr64`, a visitor over device code (declarations and casts of `long` and `char`, pointer fields), and the stub types' sizes.
- `driver/devlink.cpp`: the link file's guards, `Complete`, and a header naming the sources.
- `driver/koicc.cpp`: `--koi-emit` (`emitFiles`), generated files compiled as plain C with the stale check.
- Tests: `driver.emit` (Linux). A two-file library with a cross-file device function, a by-value struct and a `char` is generated once. gcc and the pinned Clang build it without `koicc`, with `-Wall -Werror`, and it runs on Vulkan, OpenGL ES 2.0 and the CPU. `koicc` links the generated files with objects gcc compiled, and runs them on WebGPU. A changed source makes its files stale, a set without the device function is an error, and a file with a pointer in a device struct fails to compile for wasm32, with the message.

### One runtime, many libraries

#### Decisions

- **What the runtime matched across modules** (I28.3, found). After PR 2, the runtime matches three things across everything registered:
  - Kernels find their linked device code by kernel name and their file's hash. The hash was a 32-bit hash of the file's real path. A kernel's name is a C symbol, so two libraries can share one only when it is hidden or in another shared library. But two libraries generated in the same place (`/src` in a container) and sharing a kernel name had the same key, and one ran the other's code. The new test reproduced it: on Vulkan, library B ran library A's kernel.
  - Printf and assert formats are found by an id hashing kind, file name, line and text. Formats that match are the same text, so libraries can't print each other's. Two different formats share an id only by chance, and the runtime already reports that at load. Nothing to change.
  - Texture formats are matched by name against the runtime's own table, which no module registers into. Nothing to change.
- **The file's hash is of its text and name** (Claude). It hashes the main file's bytes and its name as given, not its path. A generated file is now the same wherever it is generated, and libraries generated in one place differ unless their files are identical. Identical files that differ only in macros (one file compiled twice with different `-D`s) still share a hash, as they did before.
- **`koi_init_shared` instead of acquire and release** (Claude). The first version had `koi_context_acquire` and `koi_context_release`, which destroyed a context it had made at the last release. The test showed the cost: a library that acquires and releases around each call made a new device each time. `koi_init_shared(&ctx)` returns the thread's current context; else the program's context (the first context made that still exists), made current on the thread; else a new one from `koi_init(NULL)`, which becomes the program's. Libraries never destroy what it returns. Every backend's init records the program's context, and `koi_context_destroy` clears it.
- **The ABI rule** (User, from the plan; how: Claude). Until the release, a library must be built with the runtime's `koi.h`. Two checks:
  - Generated files: a stub and a link file write the ABI they were generated for (from `koi.h`, read by CMake) and fail to compile with a `koi.h` of another ABI, naming the source. Before, they used the `koi.h` macro, so a mismatch compiled and the descriptors' initializers could land in the wrong fields.
  - Built libraries: every file with kernels now registers its module, not only files with printf formats, so the runtime checks every library's ABI at load. It still stops the program, now with the library's source and what to do.
- **Unloading a library is not supported** (Claude). The runtime keeps pointers to registered formats and link tables, and caches pipelines by kernel descriptor address, so `dlclose` of a library with kernels leaves them dangling. Libraries stay loaded while the runtime runs; unloading is a question for the release.
- **No ABI change**: no descriptor changed.

#### Built

- `koi.h`: `koi_init_shared` and the program's context; the ABI messages.
- `device/emitter.cpp`: the file's hash. `device/stub.cpp`, `driver/devlink.cpp`: the ABI check; a module for every file with kernels. CMake reads `KOI__ABI_VERSION` from `koi.h` and reconfigures when `koi.h` changes.
- Tests: `driver.libs` (Linux). Two libraries are generated from `src/lib.c`, one after the other. Each has a hidden kernel `apply`, a static device function `step`, and a printf on the same line with different text. gcc builds each as a shared library with `-fvisibility=hidden`, and the program links the runtime once. On Vulkan, OpenGL ES 2.0 and the CPU, both libraries use the program's context (on its thread and on another) or share the one the first makes, and each prints its own format. A generated file doesn't compile with a `koi.h` of another ABI, and a runtime of another ABI stops the program, naming `lib.c`.

### CMake helper, docs and the done check

#### Decisions

- **`koi_generate(target SOURCES ... [OUTPUT_DIR] [BACKENDS] [OPTIONS])`** (Claude), in `share/koi/cmake/KoiGenerate.cmake`. With `koicc` (`KOI_KOICC`, else the `PATH`), a custom command runs `koicc --koi-emit` from the source directory (sources named as written, so no absolute paths), with the target's include directories, definitions and C standard, and adds the generated files to the target. Without `koicc`, the files already in `OUTPUT_DIR` are used as they are, and a missing one is a configure error. So an author who keeps `OUTPUT_DIR` in the source tree ships a project that any C compiler builds, with one `CMakeLists.txt` for both. `KOI_INCLUDE_DIR` defaults to `koicc`'s.
- **One dependency file per `--koi-emit`** (Claude). With `-MD` or `-MMD` (`-MF`, default `DIR/koi-link.d`), each source's own dependency file is made apart and merged into one. Its targets are the generated files, and its prerequisites are what any source read (headers, `.wgsl` files), as absolute paths. `koi_generate` gives it to CMake as the command's `DEPFILE`, so a changed header regenerates the files, as the stale check couldn't (it hashes only sources).
- **A static library's link file is linked** (found by the done check). In an archive nothing referred to `koi-link.o`, whose contents are static data and a constructor, so the linker left it out. A kernel using device items then failed at launch with "no link step linked it". Each stub with GPU kernels now refers to a weak `koi__link_file_<file hash>` that the link file defines, so taking the stub takes the link file. The definitions are weak because two libraries may hold the same file. Without the link file at all, the program now fails to link, naming the symbol, instead of failing at launch. Stubs of CPU-only builds refer to nothing, since their link step writes no kernels.
- **The done check's Metal part** was run in this pass (the Mac was available for the milestone's Metal work). The shipped tree generated on Linux, built on macOS with Apple's clang and CMake and no `koicc` (the runtime as `koi.m`), ran its kernel and draw on Metal and its kernel on the CPU. OpenGL ES 2.0 on macOS needs ANGLE's libraries, which a plain build doesn't link.

#### Built

- `cmake/KoiGenerate.cmake`, installed in `share/koi/cmake`.
- `driver/koicc.cpp`: `--koi-emit`'s dependency file (`writeEmitDeps`). `device/stub.cpp`, `driver/devlink.cpp`: the link file's reference.
- README: "Shipping a Koi library".
- Tests: `driver.ship` (Linux), the done check. A CMake project has a static library with a kernel (whose scale comes from a header) and a draw, generated with `koi_generate` into its source tree. The author's build runs `koicc`, runs on WebGPU, Vulkan, OpenGL ES 2.0 and the CPU, doesn't regenerate when nothing changed, and does when the header changes. The tree as shipped then builds without `koicc` with gcc and the system's Clang, and runs on every backend. With `driver.emit` (a generated file failing to compile for wasm32 with its message) and `driver.libs` (two libraries sharing one runtime and context), every point of the done check is tested. The full suite passes (152 tests).

## M29: Runtime shader hooks

### Swizzle functions

#### Decisions

- **Every pattern by name, generated** (Claude): `koi_xx` to `koi_wwww` (336 patterns) read, and `koi_with_xy` to `koi_with_wzyx` (60 patterns, each component at most once) replace. Each is a macro over a `_Generic` that lists only the types with every component the pattern names, so `koi_xyz` of a `koi_f32_2` doesn't compile, in host code and device code alike. By index: `koi_swizzle2/3/4(v, i, ...)` and `koi_with2/3/4(v, u, i, ...)`; typed: `koi_<type>_swizzle<m>` and `koi_<type>_with<m>`, for the f32, i32, u32 and f16 vectors.
- **Device code needs constant indices** (Claude), from 0 to the vector's last component, and `with` can't set a component twice. Each emitter checks them, with the message at the call.
- **`with` is a select, so each argument is evaluated once** (Claude): WGSL's `select`, GLSL 4.50's `mix` with a `bvec`, MSL's `select`, and on OpenGL ES 2.0 the existing `koi_select` helper (GLSL ES 1.00 has no vector select).
- **Host code copies to an array** (Claude) rather than indexing from `&v.x`, which compilers may flag as out of bounds once inlined.

#### Built

- `tools/gen-vec.py`: the functions and macros, in the vec region of `koi.h`, and the documentation there; README.
- `device/emitter.cpp`: `swizzleTemplate`, used by the WGSL, GLSL, MSL and GLSL ES emitters.
- Tests: `test_swizzles` (`tests/run/vectors.c`: host results against values worked out by hand, then a kernel against the host), `test_gdraw_swizzle` (a fragment shader, so OpenGL ES 2.0's path runs), half vectors in `test_half`, and `errors.swizzle`. They pass on WebGPU, Vulkan, OpenGL ES 2.0 and the CPU on Linux, and on Metal on the Mac (Metal work: the MSL emitter changed). The full suite passes (160 tests).

### Hooks

#### Decisions

- **Hook data are hidden parameters** (Claude): for each hook point a kernel or shader reaches, koicc adds parameters after its own. The uniforms are an array of `koi_f32_4` in the arguments (WebGPU's argument struct, Vulkan's push constants or argument block, Metal's `KoiArgs`, GLSL ES uniforms), and each texture slot is a texture and a sampler. The kernel's description lists the hook points with their uniforms' offset and first handle, so the runtime fills them per launch or draw. Empty slots get a 1x1 transparent black texture, made once per context.
- **Uniforms are laid out** with the hook's own first, then each child's from a multiple of 16 bytes. A child hook's uniforms must fit its own point's `koi_hook_uniforms` and its parent's room.
- **A kernel reaches a hook point only through its own file** (Claude): koicc finds the hook points an entry reaches by following calls in its translation unit.
- **Default bodies are hook source** (Claude): koicc compiles each default with the hook compiler itself (in `koi.h`, built into koicc as `device/hookc.c`), with errors at the body's place. A default can't use uniforms, slots or children.
- **Children have no slots or children of their own** (Claude), but they may have uniforms.
- **The language has no 16-bit types or bitwise operators**, and uniforms are floats: an `int` or `unsigned` uniform holds a float value. The interpreter's integer division by zero gives the dividend, and `%` by zero gives 0, as WGSL's; the GPUs' code uses the hardware's division.
- **`koi_hook_sample` is for fragment shaders**; kernels and vertex shaders use `koi_hook_sample_level`. OpenGL ES 2.0's fragment shaders have no `koi_hook_sample_level` (GLSL ES 1.00 has no explicit level there). On WebGPU the hook's fragment function turns off the derivative uniformity diagnostic, since the user's code chooses its control flow.
- **Limits** (Claude): 16 parameters, 8 texture slots, 8 children, 1024 bytes of uniforms per hook point; 16 hook points per kernel or shader; 64 functions per hook with its children.
- **`-DKOI_HOOKS` on the koicc link command** (Claude) adds `KOI_HOOKS` to the runtime koicc builds. koicc drops other `-D` options when linking, so it looks for this one.
- **The CPU backend: weak defaults, strong dispatchers** (Claude): on the host, `__hook__` makes the definition weak; koicc's generated code defines the hook point again, strong, as a dispatcher that runs the launch's hook in the interpreter or a copy of the default. So a program compiled without koicc still runs its defaults. OpenGL ES 2.0's kernels run on the CPU, and so use the interpreter too.
- **Vulkan's SPIR-V is written at run time into the module koicc compiled** (Claude), not into a template with a table (the plan's sketch). koicc's GLSL adds helpers for each hook point it reaches: `koi_hkh_u_<point>(i)` reads uniform vector `i`, and `koi_hkh_l_<point>_<slot>(uv, lod)` and (fragment shaders) `koi_hkh_i_<point>_<slot>(uv)` sample. glslang drops functions nothing calls, so devlink compiles modules with helpers with its keep-uncalled option. The runtime finds the hook function and the helpers by their names (`OpName`), reuses the module's types (SPIR-V allows one declaration of each), adds the types and constants it lacks before the first function, writes the hook's functions with new IDs, and replaces the hook function's body, dropping the names of the old body's IDs. Locals are function variables and control flow is structured. The modules it writes pass `spirv-val` (Vulkan 1.3), checked by hand with SPIRV-Tools: the machine has no validation layer.
- **Metal reaches hook data through `koi_c`** (Claude): device functions take the kernel's context (`KoiC`), a template parameter, so a hook's uniforms (a pointer into `KoiArgs`) and its slots' textures and samplers are members of it, set at the entry point.
- **Variants are cached by each hook's identity and generation** (and its children's), per backend, until the program exits. A hook's source never changes, and setting uniforms or textures doesn't change its generation.
- **`koi_hook_prepare` builds what it can** (Claude): the hook's code in every kernel and shader used so far with its hook point (with the other hook points' current bindings), and the compute pipelines on Vulkan and Metal. WebGPU builds pipelines only at a launch, and shaders' pipelines depend on the draw, so those are built at first use. On the CPU it compiles the bytecode.

#### Built

- `koi.h`: the public API (the "hooks" section); the hook compiler (tokenizer, parser and type checker; WGSL, MSL and GLSL ES text; SPIR-V; bytecode and its interpreter) under `KOI_HOOKS`; the runtime's hooks (binding, variants, per-launch and per-draw hooks, `koi_hook_prepare`).
- `device/hooks.cpp`, `device/hookc.c`: hook points, their checks and hidden parameters. `device/emitter.cpp`, `glsl.cpp`, `msl.cpp`, `gles.cpp`, `stub.cpp`: each backend's hidden parameters and the hook points' descriptions; `driver/devlink.cpp`, `driver/koicc.cpp`.
- `examples/basics/hooks.c`; README: "Runtime shader hooks".
- Tests (`tests/run/hooks.c`): hook points in a kernel (through a device function) and a fragment shader, run with their defaults; hooks with uniforms, a loop, a helper, bound on the context and per launch; a child hook; much of the language against the same code compiled on the host; hooks whose source is the default body; compile errors with their places; a fragment shader's hook with uniforms and a texture slot, per draw and bound. `test_errors_hooks_without_koi_hooks` (a program without `KOI_HOOKS`) and `errors.hooks` (hook points koicc rejects). They pass on WebGPU, Vulkan, OpenGL ES 2.0 and the CPU on Linux, and on Metal on the Mac. The full suite passes (161 tests).

## M30: OpenGL ES 3.0 and WebGL 2 backend

### Decisions

- **The GLSL ES 1.00 emitter has a GLSL ES 3.00 mode** (Claude, as proposed): one `GlesEmitter` with `Es3`, so the parameter mapping, records and checks are shared, and GLSL ES 1.00's limits are lifted in the mode (`uint`, `%`, bitwise operators and shifts, `while`, `do`, `switch`, general `for`, dynamic indexing). Messages name the backend and language of the pass that reports them.
- **koicc's defaults leave out `gles20`** (User), and `--koi-backends` takes `default` (the platform's list) and a `name?` suffix that makes a backend lenient (code it can't take is left out, and its draws report why). A program built without `--koi-backends` (by another compiler, from generated files) tries every backend but OpenGL ES 2.0 (`KOI__PROGRAM_BACKENDS` 0x2f).
- **One GL runtime for both** (Claude): the OpenGL ES 2.0 runtime gained an ES 3.0 mode per context (`c->gl3`, `gl->es3`), and `koigles30_` is `koigles20_` under another name (aliases), with `koigles30_init(get_proc, out)`.
- **Namespaces stay strict** (Claude, from the user's decision that an OpenGL ES 3.0 context runs only `gles30` code): `__koigles20_` code is compiled for `gles20` only and `__koigles30_` for `gles30` only; the two APIs' handle types are the same, so either is taken in either's code.
- **Word data textures** (User): RGBA32UI, read with `texelFetch` and converted with `uintBitsToFloat`, `int()` and `!= 0u`; no `OES_texture_float` needed.
- **Depth and stencil formats stay renderbuffers** (Claude): OpenGL ES 3.0 can't read depth back and Koi's GL shaders have no comparison sampling, so `depth24plus`, `depth32float` and `depth32float-stencil8` join M25's as renderbuffers.
- **Textures** (Claude): the generic formats but the bgra ones map to sized formats; 2D textures with more than one layer are 2D arrays, and 3D textures are 3D. `GL_TEXTURE_MAX_LEVEL` is set to the texture's last level, without which levels past 0 aren't complete framebuffer attachments. Reads go through `glReadPixels` in RGBA of the format's class (bytes, floats, 32-bit integers) and are repacked into the format's own texels.
- **Hooks in GLSL ES 3.00** use GLSL 4.50's expressions (`'3'` in the hook text generator) with OpenGL ES's resource names, and `textureLod` in fragment shaders too.
- **Host contexts** (Claude → User): the loader replaces EGL (stub EGL functions; desktop GL's `glClearDepth` and `glDepthRange` stand in for the float forms), desktop OpenGL 3.3 core shaders get `#version 330 core`, and a draw can target the program's framebuffer (`.framebuffer`). `restore_state` reads the listed state before the draw's program is made (linking binds it) and puts it back after; without it a draw leaves vertex array 0 and no buffers bound.
- **WebGL 2 is tested in Chrome only** (Claude): headless Firefox on Linux has no WebGL, as for WebGL 1 (I25.1).

### Built

- `device/gles.cpp` (the GLSL ES 3.00 mode), `attrs.cpp`, `emitter.cpp`, `stub.cpp`, `koi_device.h`: the `gles30` backend and its kernel code slot; `driver/koicc.cpp`: the defaults, `default` and `name?`, `KOI_NO_GLES30`, `-sMAX_WEBGL_VERSION=2`.
- `koi.h`: `KOI_GLES30`, `KOI_BACKEND_GLES30`, `koigles30_init` and the `koigles30_` names; the GL runtime's ES 3.0 mode (functions, VAO, integer attributes, sized formats, arrays and 3D textures, integer clears and targets, layered attachments, word data textures, reads); the generic textures' OpenGL ES 3.0 formats; the loader, `.framebuffer` and `restore_state`; hooks in GLSL ES 3.00.
- A fix outside M30: scalar `koi_vertex_field(uint32)`, `(sint32)` and `(float32)` members had WGSL type names in Vulkan's GLSL, MSL and GLSL ES; they are `uint`, `int` and `float`.
- Tests: `errors.gles30`; the runtime shards and threads test on `gles30` (GPU and llvmpipe), on ANGLE (Mac), with debug labels, and on WebGL 2 in Chrome; `test_glesgraphics_es3` (integer attributes, flat varyings, integer data textures, integer targets, a 2D array); `driver.hostgl` (a desktop OpenGL 3.3 core context of the program's own on Mesa's surfaceless EGL); `example.words` (the done check); the driver and example checks run on `gles30` in place of `gles20`.
- `examples/basics/words.c`; README: "OpenGL ES 3.0 shaders", and the backends' lists.

### Investigations

- **I30.1** (Finding): every runtime test that the OpenGL ES 2.0 suite ran passes on `gles30` on llvmpipe and the RTX 2080, and more of the generic texture tests run there (mip levels, arrays, float clears, read-backs). Still unavailable: writes through pointers (`test_pixel_private`), storage textures, comparison samplers, pointers passed to device functions and indexed there (available since: see "After M30" below), and pixel-local storage.
- **I30.2**: not measured in M30.
- **I30.3**: not measured in M30.
- **I30.4** (Finding, Linux part): the same GLSL ES 3.00 bodies as `#version 330 core` run on Mesa's llvmpipe (4.6 core profile) and NVIDIA's OpenGL 3.3 core (`driver.hostgl`, also run by hand on NVIDIA). On the Mac, the runtime shards, the examples and the driver checks pass on ANGLE's OpenGL ES 3.0 and on Metal (27 tests, also covering the MSL vertex-field fix). macOS's own OpenGL 4.1 core was not run: `driver.hostgl` uses Mesa's surfaceless EGL, which macOS doesn't have.

### After M30: a program's report

A program trying `gles30` on macOS (ANGLE on GL and on Metal) reported what follows; the user asked for all of it to be fixed (User). Decisions are Claude's.

- **Wrong strips: the data texture unit** (Finding). A draw binds each data texture to its unit, but making or uploading one (`koigles20__data_texture`) bound it to the active unit first, which was the previous data texture's: with two indexed pointers the first read the second's texels. Draws that had made their textures already were right, so the tests (one indexed pointer, or textures made by an earlier draw) missed it. The unit is made active before. `test_gdraw3_strips` is the program's reduced draw, in all 128 of its modes, on every backend (32 of them under Emscripten: see below).
- **Packed formats** (`koi_unorm8x4`, `koi_float16x4`, ...) are `uint` and `uvec2` in GLSL ES 3.00, `.bits` the word or words. GLSL ES 3.00 has the 2x16 packs; the 4x8 ones and `unorm10_10_10_2` are helpers, rounding as WGSL does.
- **A pointer index reading another pointer** (`strips[firsts[i] + j]`): the probe pass that finds how a shader reads its pointers didn't walk an index it couldn't evaluate, so `firsts` looked unused. It walks it now.
- **Device functions indexing a shader's pointers** (Claude): a call that passes a shader parameter read from a data texture or a uniform array gets a copy of the function for it (`f_name_s<k>`, one per set of such parameters), which reads it as the shader does; the probe pass walks the function's body for how it uses them, through further calls. This also makes `const T *q = &p[i]` work in such functions, and it is the same on `gles20`. Writes through them are still errors, at the write and at the parameter. Hook point functions aren't copied.
- **Word data textures**: elements of one or two words now share texels (four or two to an `RGBA32UI` texel, `0` texels per element in the record); larger elements still start a texel each.
- **2D and 2D array textures** (Claude): OpenGL ES binds them to their own sampler types, and a texture of one layer was a 2D texture. `KOI_TEXTURE_2D_ARRAY` makes a 2D array even with one layer (elsewhere it is `KOI_TEXTURE_2D`; `koi_texture_get_desc` says which was asked, and wrapping a `koigles20_texture` with `.layers = 1` gives it); and a texture of the other kind given to a parameter is copied into one of that kind at each draw (every level of layer 0, by framebuffer blits), as Vulkan and Metal bind a view. Depth textures aren't copied (an error says to make the right kind). Raw GL names are the program's to get right.
- **GL errors** (Claude): draws don't call `glGetError` without `KOI_DEBUG` (it can stall, and in browsers each call is a round trip), so a draw's error was reported by the next read. Reads now clear errors earlier calls left before their own (printed with `KOI_DEBUG`); with `KOI_DEBUG` draws clear them as they begin and check after binding their textures, buffers and uniforms as well as at the end.
- **`KOI_GL_DEBUG=1`** installs a KHR_debug callback (synchronous output) that prints the driver's errors and warnings, not its notifications or Koi's own debug groups; Koi's own EGL contexts are made debug contexts with it.
- **Clearing 2D arrays** (a later report, User: fix it; the program's kernels-on-the-CPU path on OpenGL ES is not one to chase, User): `koi_texture_clear` of a texture with a host copy (storage usage, or used by a kernel) cleared the copy and uploaded only cube faces again, so layers past 0 kept their texels in GL (reads, which take the host copy, didn't show it; draws did). Every layer and slice is uploaded now. `test_gdraw3_array_clear` samples each layer after a clear, with a host copy and without.
- **The 2x16 packs on desktop OpenGL** (a later report, User: fix it): GLSL 3.30 (`#version 330 core`, for hosts' OpenGL 3.3 core contexts) lacks `packHalf2x16`, `unpackHalf2x16` and the unorm and snorm 2x16 packs that GLSL ES 3.00 has, so shaders unpacking `koi_float16x4` failed to compile on macOS's OpenGL. The runtime enables `GL_ARB_shading_language_packing` when the context lists it (and defines `KOI__GL_PACKING`); else the shader defines the functions itself (koicc adds them under `#if !defined(GL_ES) && !defined(KOI__GL_PACKING)`; halves round to nearest even, as Koi's host conversion). `driver.hostgl` draws through every 2x16 pack against the host, on Mesa's OpenGL 3.3 core with the extension and with it hidden from Koi.
- Tests: `tests/run/gdraw3.c` (`test_gdraw3_strips`, `test_gdraw3_pointers`: packed formats, an index read through a pointer, device functions indexing four of the shader's pointers and taking `&p[i]`, word and word-pair pointers, against the same code on the host; `test_gdraw3_array1`: 2D and one-layer 2D array textures given to each kind of parameter); in `test_glesgraphics_es3`, a draw leaving a GL error and a read after it; `errors.gles30`: a write through a shader's pointer in a device function, and 16-bit float vectors. They pass on OpenGL ES 3.0 (the RTX 2080 and llvmpipe), Vulkan and WebGPU on Linux, and with `KOI_DEBUG`.

### After M30: CI's time and its flaky tests

The user asked why some tests fail now and then, and for the suite to run faster: to find what takes the time (compiles, or contexts made and destroyed) and to cut it. Decisions are Claude's.

- **Where CI's time went** (Finding; PR #95's runs): the `ci` job took 258 s: 105 s building, 63 s of tests, then 82 s building again without WebGPU and 6 s of its tests. The `browsers` job took 113 s to build and 53 s to test. The runner wipes its work directory after each job, so every build starts from nothing.
  - Of a build, about 53 s was linking `koi-device`: LLVM's static libraries are ThinLTO bitcode, so every link optimized all of Clang again. Another 33 s was compiling the device pass, `emitter.cpp` alone 26 s. Compiling and linking the test binaries took about 19 s.
  - Contexts cost little (Finding): a test binary's tests already share one context, made in 0.06 to 0.3 s (OpenGL ES fastest, WebGPU on the GPU slowest). A shard of `runtime` takes about 0.6 s, its WGSL validation about 0.13 s of that. Merging the test sources into fewer compilation units would save about 2 s of wall time (koi.h is about 0.2 s of each file's 0.3 to 0.8 s, and the files compile in parallel), so they stay as they are.
  - Of the tests, one decided when they ended: `driver.header`, about 30 compiles of the whole runtime one after another (44 s alone, 53 s in CI), started 10 s late. With no `CTestCostData` in a fresh build directory, ctest starts tests in the order they are declared.
- **Build caches, on by default**: ccache for the C and C++ compiles when it is installed (with `base_dir` the source tree, so checkouts in other directories, as CI's are, share entries), and lld's ThinLTO cache for `koi-device` (`KOI_THINLTO_CACHE`, default `~/.cache/koi/thinlto`; entries unused for a week go, kept under 2 GB; empty turns it off). Both live outside the build tree. With the caches warm, `koi-device` links in 1.6 s instead of 62 s, and a fresh build in a new directory takes 21 s. On macOS the link doesn't use the cache yet (ld64.lld's options differ; not tried there).
- **Tests started by cost**: the long tests have a `COST` (Firefox's shards, `driver.ship`, `simd.*` and `driver.*`, then the examples, `nowebgpu`, `wasm-host` and the threads tests), so ctest starts them first. `driver.header` runs its compiles at once (44 s to 6 s alone) and `driver.ship` builds its projects with parallel jobs.
- **Firefox** (Finding): Firefox reports finished GPU work 100 ms at a time, so every wait for the GPU (a readback, a synchronize) takes up to 100 ms there. Its shards took 21, 42 and 51 s against Chrome's 2 to 4 s. `KOI_TEST_TIMES=1` makes a test binary print each test's time: `test_memory_tiers` took 31 s (32 rounds of about nine waits) and `test_gdraw3_strips` 13 s (128 readbacks). Under Emscripten the first does 4 rounds (its many rounds are for wrapped memory, which only native builds have) and the second 32 modes, its high five bits in every combination and the low two varying with them. Firefox has 4 shards; the longest takes 24 s.
- **The flaky tests** (Finding; CI's last 300 runs and this project's logs):
  - `test_profile_scale` checks that the GPU's time for a long kernel is at least half the host's wait. Under load, the host or the GPU busy with other processes (`ctest -j16`, or another job on the same GPU), one measurement's wait can be much longer than the kernel. It now takes the best of three tries (natively; browsers don't check that bound). That the GPU's time is at most the host's is still checked on every try.
  - Firefox's "Not enough memory left" and "device lost: Out of memory" (run 424) and two of the `test_profile_scale` failures (run 425) happened while the runner ran two jobs at once on the one GPU (runs 424 and 425 overlapped). No runs have overlapped since, and those failures haven't recurred.
  - A `wasm-host` shard timed out once (run 239); it hasn't recurred.


## Vulkan on macOS (MoltenVK)

A program on macOS (koivg) asked for Koi's Vulkan backend there, through MoltenVK: `KOI_BACKEND=vulkan` starting a context, Koi's tests passing on it (or the failures listed as MoltenVK's gaps), koicc's default build holding Metal and Vulkan code, and `koiv_context_create` taking a device the program made for its own surfaces. The user approved it (User). Decisions are Claude's.

### Decisions

- **Built in by default**: `KOI_VULKAN` is defined on macOS as on Linux (unless `KOI_NO_VULKAN`), the Vulkan headers are fetched and installed there too, and koicc's macOS default is `webgpu,metal,vulkan,gles30,cpu`. Nothing links to Vulkan: the loader is opened at run time (`libvulkan.1.dylib` from the library path, then Homebrew's `/opt/homebrew/lib` and `/usr/local/lib`), so a Mac without MoltenVK skips the backend.
- **Order**: `koi_init(NULL, ...)` on macOS tries Metal, WebGPU, Vulkan, OpenGL ES 3.0, OpenGL ES 2.0, CPU. Metal stays first, as MoltenVK translates to it.
- **Portability**: Koi's instance enables `VK_KHR_portability_enumeration` (loaders since 1.3.216 hide MoltenVK without it) and its device `VK_KHR_portability_subset`, where listed. A program's device given to `koiv_context_create` needs the same and the documented features (`shaderZeroInitializeWorkgroupMemory` is now listed); its surfaces and swapchains stay its own.
- **Doubles**: MoltenVK has no `shaderFloat64`. A kernel whose SPIR-V declares `Float64` and that fails to make a pipeline reports `KOI_ERROR_UNSUPPORTED` ("uses doubles"). Kernels that declare it but use no doubles (the hook tests' do) still run, so this isn't checked before trying.
- **Workgroup memory zero-initialized**: SPIRV-Cross's MSL zero-initialization of `shared` variables names `gl_WorkGroupSize`, which glslang no longer emits for SPIR-V 1.6. The device linker adds the `WorkgroupSize` built-in constant to compute modules that zero-initialize workgroup memory, from the module's `LocalSize`.
- **Pixel-private memory**: MoltenVK doesn't order a fragment's reads of the color attachment it writes, so on portability devices a draw reading pixel-private memory ends the render pass, as without `VK_KHR_dynamic_rendering_local_read`.
- **Command buffers encoded as they are recorded**: with MoltenVK's default (Metal command buffers encoded at submit), two threads' contexts on the one device lost it within a few rounds (`kIOGPUCommandBufferCallbackErrorInvalidResource`; MoltenVK 1.4.2; one thread was fine, and so was one context shared by threads). Koi's instance asks MoltenVK, through `VK_EXT_layer_settings`, for `MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS` = 1 (encoded at `vkEndCommandBuffer`; Koi's command buffers are one-time submits). Turning off Metal argument buffers didn't fix it. A program's own instance gets MoltenVK's default.
- **Host access**: `koi_host_access` and the in-place tiers give the mapped address on Vulkan, which may differ from the device pointer, as on Metal; the tests check that.

### Investigations

- **MoltenVK's gaps** (Finding; MoltenVK 1.4.2, Homebrew's loader 1.4.357, an M2 Max): no geometry or tessellation-geometry shaders (the tests skip them), no doubles, no cooperative matrices, no mesh shaders. The runtime shards, `threads`, `errors` and `vkcontext` pass on MoltenVK (`ctest -L vulkan`). The graphics and texture tests aren't run there (`test_graphics`, `test_textures`, `test_example_triangle_raw`, `test_vformats` are excluded); they are left for a later pass.
- **A program's device** (Finding): `test_vkcontext_program_device` makes an instance with `VK_KHR_surface`, `VK_EXT_metal_surface` and portability enumeration, a device with `VK_KHR_swapchain` and `VK_KHR_portability_subset` and only the documented features, gives it to `koiv_context_create` and runs a kernel. It passes on MoltenVK, and on Linux (with the extensions there).

## Argument blocks in uniform buffers without standard layout

koivg asked that on WebGPU without `uniform_buffer_standard_layout` (Firefox) a kernel's argument block stay in a uniform buffer when its layout already meets WGSL's uniform rules, falling back to a read-only storage buffer only otherwise, with a `KOI_DEBUG` note naming why and tests of both. The user approved it (User). Decisions are Claude's.

- **The rules checked** (koicc, per kernel): for each struct passed by value, recursively, array strides a multiple of 16; struct and array members at multiples of their alignment rounded up to 16; a member after a struct at least the struct's size rounded up to 16 after its start. The same for the struct's place in the argument block, against the member after it. Before, any struct passed by value took the fallback. Shareable structs have WGSL offsets equal to the host's, so Clang's record layout gives them.
- **The note**: the first reason heads the kernel's WGSL argument declaration as a comment (`// koi uniform: ...`), so the runtime's metadata is unchanged (no ABI change). With `KOI_DEBUG`, the runtime prints it when it makes a module whose block falls back ("kernel k: arguments in a read-only storage buffer (no uniform_buffer_standard_layout): argument 'q'.bias is at offset 4, not a multiple of 16").
- **Tests**: `test_structs_uniform_args` passes a struct meeting the rules and three breaking them (an array of stride 4, a struct at offset 4, an argument 4 bytes after a struct) and checks the results; natively on WebGPU it captures the `KOI_DEBUG` notes, and with `KOI_NO_STD_UNIFORM=1 KOI_NO_IMMEDIATES=1` (`run.storage-args`) checks that each breaking kernel falls back for its reason and the other doesn't. It passes in Firefox, where the conforming block is a uniform buffer.

## WebGPU: uniformity, uniform parameters and a storage-buffer cap

koivg, running its WebGPU path in Chrome, found Tint rejecting two kernels for uniformity (Naga, which wgpu-native uses, doesn't run that analysis), and asked for read-only const bindings, uniform workgroup built-ins, `__uniform__` pointer parameters with `koi_malloc2`, and `KOI_MAX_STORAGE_BUFFERS`. The user approved all of it, in one PR (User); for const pointers to atomics, the user said to bind them read-only with the plain type rather than keep them read_write (User). Other decisions are Claude's.

- **Const pointers bind read-only in kernels too** (`var<storage, read>`), as they did in shaders: a binding is read-only when every pointer into it is const. Loads through them are uniform, so `for (i = 0; i < meta[0]; ...) { ... koi_workgroup_barrier(); }` is valid. A const `_Atomic T *` binds as `array<T>` (WGSL has atomics in read_write storage only), its `atomic_load_explicit` a plain load, in the kernel and in device functions (the runtime rewrites `atomicLoad(&koi_bN[...])` for such bindings). Structs holding atomics behind const pointers stay read_write, as they'd need a second, non-atomic struct.
- **Workgroup built-ins**: `koi_main` declares `let koi_workgroup_id = wid; let koi_num_workgroups = nwg;` (and `koi_subgroup_size`), shadowing the module-scope privates in the kernel's body, so an early return on them before a barrier is valid. Device functions still read the privates (non-uniform under the analysis): one branching on the workgroup built-ins before a barrier would still be rejected. Passing them as hidden parameters needs every caller, across translation units, to know which functions read them; not done.
- **Every module through Tint**: koicc already validates each kernel's module with Tint (uniformity included) when its device functions are all in its file; its declarations now match the runtime's (read-only const buffers, plain atomics, uniform parameters). The runtime tests dump every module the runtime builds and run them through Tint's CLI.
- **`__uniform__ const T *p`** (Claude: the design; koivg's ask): on WebGPU `var<uniform> koi_uN: array<T, 1>`, bound at the pointer with size `sizeof(T)`, at binding `nbind + 1 + N` of the stage's group, not counted against the storage buffers; `*p`, `p[0]`, `p->f`, and passing it to device functions work as for any pointer. The `array<T, 1>` is what lets device functions take it like other buffers. On Vulkan, Metal (device pointers in the argument struct), OpenGL ES and the CPU it is the ordinary pointer, which binds no buffer there. koicc requires const and no atomics, and records why T breaks the uniform rules (#98's checker, plus its size a multiple of 16 for the array's stride) as `// koi uniform param NAME: why` in the argument declaration. Launch errors: an allocation without `.uniform` (WebGPU and the CPU runtime record it), the pointer not at a multiple of `minUniformBufferOffsetAlignment`, T over `maxUniformBufferBindingSize`, another argument writing the allocation, more uniform parameters than `maxUniformBuffersPerShaderStage` less the argument block's, and, without `uniform_buffer_standard_layout`, T breaking the rules (`KOI_ERROR_UNSUPPORTED`, naming why).
- **`koi_malloc2(&d, n, &(koi_malloc_options){...})`**: `.host` (KOI_MALLOC_HOST's hint) and `.uniform` (WebGPU's Uniform usage; such allocations aren't wrapped host memory). `koi_malloc_flags` stays.
- **`KOI_MAX_STORAGE_BUFFERS=N`** caps a WebGPU context's `maxStorageBuffersPerShaderStage` as it is made; a kernel binding more fails with the usual "uses 9 distinct buffers; the device allows 8". Vulkan and Metal pass pointers as addresses, so they have no such count.
- Tests: `tests/run/uniformity.c`, on every backend: a barrier in a loop bounded by a const load, an early return on the workgroup built-ins, const atomics in a kernel and a device function, a `__uniform__` struct in a kernel (and a device function) and a fragment shader, the launch errors (WebGPU), a 24-byte uniform type (fails without standard layout, under `KOI_NO_STD_UNIFORM=1` in `run.storage-args`), and `KOI_MAX_STORAGE_BUFFERS=8` with nine buffers.

## koi_workgroup_uniform_load

koivg asked for `koi_workgroup_uniform_load(p)`: in Chrome, Tint rejects a barrier after a branch on a workgroup variable's value (one invocation stores a flag, the workgroup returns early on it), as workgroup loads are non-uniform. The user approved it (User). Other decisions are Claude's.

- **The intrinsic**: `koi_workgroup_uniform_load(p)` is `(__koi_workgroup_uniform_barrier(), *(p))`. koicc emits `workgroupUniformLoad(&x)` for the pair on WebGPU (and records the barrier, as for `koi_workgroup_barrier`); MSL emits `threadgroup_barrier(mem_flags::mem_threadgroup)` then the load, GLSL `memoryBarrierShared(), barrier()` then the load, and the CPU runtime its fiber barrier then the load. `p` points at a workgroup scalar, array element or struct; types under 32 bits are an error (WGSL's workgroup variables of them are emulated in u32 words).
- **Metal fix**: `test_uniformity_const_atomics` (#99) failed on Metal, where `koi_atomic_load` on a `const device` pointer found no `atomic_load_explicit`; the MSL prelude's `koi_at` gained a `const device` overload. #99 wasn't run on the Mac.
- Tests: `test_uniformity_workgroup_uniform_load`, koivg's pattern (invocation 0 stores a flag, a uniform load, an early return on it, a barrier after), plus uniform loads of an array element and a struct, on every backend; Tint rejects the module when the flag is read plainly.

## Vulkan on the program's device: what it enabled, wrapped targets, layers and levels

koivg's MoltenVK presenter makes its own instance and device and hands the device to Koi with `koiv_context_create`. It asked for four things: a way to tell Koi what the device enabled, draws into `koi_texture_from_koiv` textures, draws to levels and layers above 0, and `_Bool` fields in local structs. The user approved all four (User). Other decisions are Claude's.

- **`koiv_context_create2(..., const koiv_context_options *, out)`**: `.enabled_extensions`, the device extensions the program enabled; `.enabled_features`, the `vkCreateDevice` pNext chain; `.debug_utils`, whether the instance enabled VK_EXT_debug_utils. Koi uses VK_KHR_push_descriptor, local read and rasterization order, mesh shaders, cooperative matrices and shader atomic float where they are listed. An extension's features count only when its feature struct is in the chain. For core features (Features2, Vulkan11, Vulkan12), Koi uses the struct where it is given; otherwise it takes what the physical device has, as before. `koiv_context_create` is `koiv_context_create2` with no options: none of the optional extensions. Before this change it took f32 atomics from the physical device; now, without options, it doesn't.
- **`koiv_device_config_get(instance, physical_device, &config)`** fills in what `koiv_init` enables: the extensions (required and the optional ones the device has), a feature chain from `config.features` with its structs held in the config (the config must not be moved), and a compute queue family. `koiv_init` now builds its device from it, so there is one list. Contexts sharing a `koiv_init` device now keep mesh shaders, cooperative matrices and f32 atomics (before, only the first context had them).
- **MoltenVK's `MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS`**: documented. A program's instance should set it when contexts on its device are used from more than one thread, as `koiv_init`'s instance does.
- **Wrapped targets**: generic `koi_draw` to a texture from `koi_texture_from_koiv` takes the format, sample count and extent from the `koiv_texture`. This applies to color and depth targets, and the extent also applies to Koi's own textures.
- **Levels and layers**: `koi_draw` on Vulkan renders to any level and layer of a texture Koi made, through a 2D view of that level and layer. Views are made once per (level, layer) and freed with the texture. The same applies to any mipmapped target, since attachments need a single level, and to resolve targets. For a texture Koi didn't make, it is `KOI_ERROR_UNSUPPORTED`: the program wraps a view of the level and layer it wants.
- **`_Bool` in local structs (GLSL)**: a struct holding a `_Bool` (directly, in an array or nested) is emitted with its fields and without C's layout. Buffer references (`kp`) and kernel parameters reject it with the old message. The front end already rejects such structs in buffers. Metal and WebGPU already took them.
- Tests:
  - `test_vkcontext_device_config`: a program device from the config plus a swapchain, `koiv_context_create2`, a texture parameter, and a draw into a wrapped koiv_texture. It runs on the GPU, lavapipe and MoltenVK.
  - `test_gdraw3_layers_and_levels`: draws to each layer and level, on every drawing backend. `test_gdraw3_array_clear`'s layer-2 draw is no longer allowed to fail on Vulkan.
  - `test_structs_bool_locals` runs on every backend.

## koi_memcpy_async: when a device-to-host copy reads its source

koivg found that on Metal and Vulkan (MoltenVK), a device-to-host `koi_memcpy_async` reads its source when the event completes, so later work that writes the source changes the result. It asked for the contract to be documented, with no staging inside Koi. The user chose to document the rule and leave the backends as they are (User).

- **The rule** (at `koi_memcpy_async`): nothing may write src after the copy until the event completes, neither later queued work nor the host. To reuse src sooner, copy it device to device into a buffer nothing else writes, then copy that one.
- **Where the backends differ** (documented): Metal and mapped Vulkan copy on the host when `koi_event_wait` or `koi_event_query` finds the event complete. WebGPU and staged Vulkan copy on the GPU at the copy's place in the queue. OpenGL ES and the CPU runtime copy before returning.
- Tests: `test_events_async_copy_reuse` covers the allowed pattern and the device-to-device reuse, on every backend (including Metal, MoltenVK and `KOI_MEMORY=copy`).

## M31: Direct3D 12 backend

### Decisions

- **vkd3d-proton is built with CMake** (User: "use cmake if possible"): `tools/vkd3d-proton/CMakeLists.txt` stands in for its meson build (dxil-spirv by `add_subdirectory`, the IDL headers by widl, the internal shaders by glslang, the app database headers by python), and `tools/fetch-deps.sh d3d12` fetches DXC 1.10.2611, llvm-mingw 20261215 and vkd3d-proton 3.2 and builds it (about 80 s). `koicc.cfg`'s `d3d12_dir` points at it, and programs `koicc` links find `libvkd3d-proton-d3d12.so` through an rpath to it.
- **`koid12_init` doesn't take Koi's device lock** (Claude): `koi_init` holds it while it tries each backend, and `D3D12CreateDevice` is thread safe.
- **Host address slots** (Claude, I31.2 in part): allocation slot `i` is the 4 GiB range at `(0x4000 + i) << 32`, reserved with `mmap(MAP_FIXED_NOREPLACE, PROT_NONE)` while it is in use. There are 16128 slots, shared by every context in the process, and each context's shader-visible heap has 16128 descriptors, a raw UAV at each slot's index. An allocation is at most 4 GiB less 64 KiB.
- **Resource states** (Claude): buffers decay to `COMMON` at the end of every command list, and a list moves an allocation to `UNORDERED_ACCESS` the first time it uses it. Copies go `UNORDERED_ACCESS` → `COPY_SOURCE`/`COPY_DEST` → `UNORDERED_ACCESS`. A submission is one command list; a fence counts submissions, and released resources wait in a list until the fence passes them.
- **Memory** (Claude): `DEFAULT` heap buffers with up to 8 cached `UPLOAD`/`READBACK` staging buffers. On cache-coherent UMA devices the memory is mapped (`KOI_MEMORY=copy` forces staging). `koi_memset` uploads a pattern filled on the host. A copy within one allocation goes through the host.
- **Quiet vkd3d-proton** (Claude): it logs at info level, so Koi sets `VKD3D_DEBUG=none` and `VKD3D_SHADER_DEBUG=none` before loading it, unless `KOI_DEBUG` or the program has set them.
- **The device pass leaves `d3d12` out until the HLSL emitter** (Claude): koicc takes `d3d12` in `--koi-backends` and builds the runtime for it, and launches report `KOI_ERROR_UNSUPPORTED`. The plan's test with a hand-written HLSL kernel moves to the second pull request, with the emitter and DXC in the link step.
- **Pointers in HLSL** (Claude, second pull request): a device pointer is a `uint64_t`, its slot in the high word and its byte offset in the low. Loads and stores index `ResourceDescriptorHeap` (with `NonUniformResourceIndex`) as a raw buffer, and slot 0 is a null view, so a NULL pointer reads zeros and drops writes. Bytes are stored with an atomic AND and OR on their word; structs, arrays and matrices member by member through generated `koi_ld_`/`koi_st_` functions.
- **One root signature** (Claude): 64 root constants at `b0` and directly indexed heaps. The arguments come first, then the printf buffer's address and the workgroup counts; past 256 bytes the arguments go in an argument buffer whose address is the first root constant. Every kernel shares it, and indirect launches take a command signature that sets the counts' root constants and dispatches.
- **Workgroup memory is zeroed** (Claude): as on the other backends, each kernel zeroes its `groupshared` variables and barriers before its body (`KOI_WG_ZERO`, which the link step generates).
- **DXC at the link step** (User: "Link step"): `koicc` loads `libdxcompiler.so` (and `libdxil.so` for validation and signing) when it links a program with `d3d12`, compiles each kernel for `cs_6_6` with HLSL 2021, and caches the DXIL in Koi's cache directory. `-enable-16bit-types` only for kernels with 16-bit types, whose DXIL then needs `Native16BitShaderOpsSupported`; kernels using doubles or 64-bit atomics need the device's support too, and report `KOI_ERROR_UNSUPPORTED` without it (no emulation).
- **One device per process** (Claude): `koid12_init` keeps the device it creates (one for the GPU, one for `KOI_ADAPTER=cpu`) and makes later contexts on it, as `D3D12CreateDevice` returns an adapter's live device on Windows. vkd3d-proton on NVIDIA's 620.x driver fails to create a device after about ten have been created and released (a loop of `D3D12CreateDevice` and `Release` without Koi fails at the twelfth), and Koi's feature-level fallback then took lavapipe. A device that was removed is replaced.
- **vkd3d-proton's pipeline cache in Koi's** (Claude): it writes `vkd3d-proton.cache` to the working directory by default, so Koi sets `VKD3D_SHADER_CACHE_PATH` to `~/.cache/koi/vkd3d-proton` (or `$XDG_CACHE_HOME/koi`), or off with `KOI_NO_PIPELINE_CACHE`, unless the program has set it.
- **`modff` without `modf`** (Claude): HLSL's `modf` came out one ulp off on lavapipe through vkd3d-proton, so Koi writes `trunc(x)` and `x - trunc(x)`, which are exact.

- **Descriptors as pointers** (Claude, third pull request): `koid12_texture2d`, `koid12_sampler` and the other resource types are `koid12_descriptor`, a `D3D12_CPU_DESCRIPTOR_HANDLE`'s `ptr` as a pointer (`struct koid12__descriptor *`), so that the host versions of the texture functions take them as they take `VkImageView`. They are descriptors in heaps that aren't shader visible, and each launch or draw copies them (`CopyDescriptorsSimple`) into rings after the slots: 65536 views at the end of the shader-visible CBV_SRV_UAV heap and a heap of 2048 samplers. A ring that would wrap waits for the work before it; the heap indices go in the root constants (4 bytes each).
- **Textures** (Claude): `koid12_texture` is a committed resource with the views its format allows (render target, depth stencil, unordered access when single-sampled, and a shader resource view), from Koi's heaps that aren't shader visible (4096 views, 1024 render target and depth stencil views, 1024 samplers). Depth formats are made typeless, so their shader resource views read depth. Koi tracks a texture's state and moves it when a use needs another: sampled, storage, render target, depth, copies, resolves. Textures don't decay to `COMMON` as buffers do, since Koi's transitions are explicit. Reads and writes copy through `GetCopyableFootprints`; clears record a render target or depth stencil view of each level and layer into entry 0 of its heap, which D3D12 reads when the clear is recorded.
- **Draws** (Claude): a pipeline state per shader pair, target formats, samples, blending, depth, stencil, topology type, cull mode and winding; the input layout from the vertex shader's attribute records (`KOIA<location>`, a buffer slot per record). The vertex shader's root constants are bytes 0 to 127, the fragment shader's 128 to 255. Vertex, index and indirect buffers leave `UNORDERED_ACCESS` for the draw (the read states) and go back after. Program resources as targets are moved from their `.state` and back, as Vulkan's `.layout`; Koi's textures stay in the state the draw left. Indirect draws take `D3D12_DRAW_ARGUMENTS` and `D3D12_DRAW_INDEXED_ARGUMENTS` records.
- **`koi_vertex_index` and `koi_instance_index`** (Claude, measured): through vkd3d-proton, `SV_VertexID` leaves out a draw's first vertex and an indexed draw's base vertex, and `SV_InstanceID` the first instance, as D3D12 defines them. Koi adds them back from the vertex shader's root constants, so the built-ins count as on the other backends; indirect draws' records don't reach the root constants, so there they count from 0.
- **Winding** (Claude): WebGPU's and Vulkan's counter-clockwise is in framebuffer coordinates, with y down, which D3D12 calls clockwise; so `FrontCounterClockwise` is `koid12_draw_config.clockwise`, and the default matches the other backends.
- **The generic `koi_draw` waits for the fourth pull request** (Claude): `koi_kernel_supported` reports `KOI_ERROR_UNSUPPORTED` for shaders on Direct3D 12 until then, so the generic examples and tests skip, while `koid12_draw` draws them. (Done in the fourth.)
- **The program's command list is the context's** (Claude): `koid12_set_command_list` sets it for the context, not the thread, as nothing else in Koi's D3D12 state is per thread; calls that need finished work fail while it is set.
- **Generic textures are `koid12_texture`s** (Claude, fourth pull request): `koi_texture_create` makes one of the format's DXGI format (`depth24plus` is `D32_FLOAT`, `stencil8` `D24_UNORM_S8_UINT`), in every dimension (1D, 2D and arrays, 3D, cubes and cube arrays: Direct3D 12 has them all, so the 2D-only restriction of Vulkan's and Metal's generic textures doesn't apply). A parameter of another view dimension than the texture's own views (a one-layer texture to a 2D array parameter, a cube to a 2D array) gets a view of that dimension, made once; draws into another level or layer get a render target or depth stencil view of it, made once. Copies with extents copy a box through a footprint of the box. Formats that can't be render targets are cleared by writes.
- **Wrapped textures** (Claude): `koi_texture_from_koid12` takes Koi's `koid12_texture`s and the program's (a resource and its views, no `koi_internal`). The program's resource stays in the state the program keeps it in; writes, reads and clears don't take it, and draws use only its level 0 view.
- **Write masks without blending** (Claude): `koid12_blend` with every factor and operation 0 sets only the write mask, and `KOID12_COLOR_WRITE_NONE` writes nothing, so `koi_draw`'s masks map onto it. D3D12 rejects color factors in the alpha blend, so `koi_draw`'s alpha factors take their alpha forms (source color is source alpha).
- **Hooks in HLSL** (Claude): a hook point's HLSL function sits in a slot (the `/*koi-hook ...*/` comments of OpenGL ES), after static globals for its uniforms and its slots' heap indices, which the kernel's prologue sets, and functions that sample the slots (implicit derivatives only in pixel shaders). The link step keeps the HLSL of each kernel with slots in the program's table, and a hook's variant splices the hook's HLSL (`koi__hemit_text`'s `'h'`: HLSL types, `mul` with Koi's columns as HLSL's rows, `lerp`, casts) into it and compiles it with DXC, which the runtime loads then (`libdxcompiler.so` and `libdxil.so` through an rpath `koicc` adds, or `KOI_DXC_LIBRARY`) and calls through its COM tables. The DXIL is cached in `~/.cache/koi/dxil` (off with `KOI_NO_PIPELINE_CACHE`).
- **Hull, domain and geometry shaders' arguments are in memory** (Claude, fifth pull request): the root constants are the vertex and pixel shaders', so each middle stage's arguments (and the printf buffer's address after them) go in an argument block, and a table of the three blocks' addresses goes in the vertex shader's root constants 120 to 127, which the vertex shader no longer uses for arguments (bytes 0 to 119 now; Vulkan's design puts these stages' arguments in storage buffers too).
- **The tessellation layout goes on the hull shader** (Claude): D3D12 takes the domain, partitioning and output topology on the hull shader, and the domain again on the domain shader, while Vulkan takes them on the evaluation shader, and the link step compiles each shader alone. So `koid12_tess_layout` (Vulkan's `koiv_tess_layout` under D3D12's name, with the same defaults) goes on the `__koid12_hull__` shader, and on the `__koid12_domain__` shader for its domain, which must be the hull shader's (D3D12 refuses the pipeline state otherwise).
- **The tessellation factors come from the hull shader's body** (Claude): D3D12 sets them in a patch constant function, which runs once per patch, while Vulkan's control shader sets them from any of its invocations. Koi's patch constant function runs the shader's body once per control point (with `koid12_invocation_id`) and takes the factors the last `koid12_set_tess_levels` set, so `if (koid12_invocation_id == 0u) koid12_set_tess_levels(...)` works as on Vulkan; the body's writes to memory and printf output happen twice. Triangles take `outer.xyz` and `inner.x`, quads `outer` and `inner`, isolines `outer.xy`.
- **Tessellation's winding is Koi's** (Claude, measured): `ccw`, in framebuffer coordinates as Koi's front faces are, is D3D12's `triangle_cw`. A tessellated front-facing triangle stays front facing under back-face culling with `ccw` on both Direct3D 12 and Vulkan, and is culled with `cw` on Direct3D 12.
- **A geometry shader's stream is its body's** (Claude): HLSL's output stream is a parameter of the shader's main, which Koi passes to the body, so `koid12_emit_vertex` and `koid12_end_primitive` are allowed in the shader's own body only, as Vulkan's `koiv_emit_vertex` is.
- **Mesh and amplification shaders are Vulkan's** (Claude, sixth pull request): `__koid12_mesh__` and `__koid12_amplification__` take Vulkan's mesh and task design under D3D12's names (`koid12_mesh_output`, `__koid12_payload__`, `koid12_set_mesh_outputs`, `koid12_dispatch_mesh`). The vertices and indices are groupshared arrays, which the shader's main copies to its outputs after the body, with `SetMeshOutputCounts` from the counts `koid12_set_mesh_outputs` gave; an amplification shader's payload is copied to the groupshared struct `DispatchMesh` takes, and `DispatchMesh` runs at the end with the grid `koid12_dispatch_mesh` gave (none if it wasn't called), as D3D12 needs it once per workgroup, in uniform control flow. D3D12's mesh shaders have no point output, so indices are `koi_u32_2` or `koi_u32_3`. The draw with amplification shaders is `koid12_draw_mesh_amplified` (Vulkan's `koiv_draw_mesh_tasks`).
- **Mesh pipelines through a stream** (Claude): mesh pipeline states need `ID3D12Device2::CreatePipelineState` with a pipeline state stream, which Koi lays out as `d3dx12.h` does (each subobject's type, then its value at its alignment, every subobject pointer aligned); draws call `DispatchMesh` through `ID3D12GraphicsCommandList6`, and indirect mesh draws take `D3D12_DISPATCH_MESH_ARGUMENTS`. A mesh shader's root constants are a vertex shader's (0 to 119, then printf and its grid); an amplification shader's arguments are the fourth block of the middle stages' table.

### Investigations

- **I31.1** (Finding): vkd3d-proton reports shader model 6.0 on lavapipe because lavapipe lacks the denormal float controls it needs for 6.2 (`VkPhysicalDeviceFloatControlsProperties`). SM 6.6's dynamic resources (`ResourceDescriptorHeap`, a byte offset, 16-bit stores) ran there in the spike. `KOI_D3D12_SHADER_MODEL=6.6` takes Koi past the check, and CI's lavapipe tests set it. With the runtime suite there (second pull request), everything runs but what needs 16-bit types or doubles, which vkd3d-proton doesn't offer at shader model 6.0; those tests are skipped on it.
- **I31.3** (Finding, compile time at the link step): DXC adds about 70 ms to linking a program with five kernels (about 14 ms a kernel, loading DXC included), and nothing once the DXIL is cached. Hooks at run time (fourth pull request): DXC compiles each hook variant in about 13 to 23 ms on first use (`test_hooks_language` 22.9 ms and `test_hooks_draw` 13.5 ms with `KOI_NO_PIPELINE_CACHE=1`, against 1.0 and 0.8 ms from the DXIL cache in `~/.cache/koi/dxil`). One full-suite run under `ctest -j16` failed `run.d3d12.gpu` once; it passed on every rerun, including eight copies at once, and the failure was not reproduced.
- **I31.1, mesh shaders** (Finding, sixth pull request): vkd3d-proton reports no mesh shader tier on lavapipe, so the mesh test is skipped there; it runs on the RTX 2080. Geometry and tessellation shaders run on both.

### Built (first pull request)

- `tools/fetch-deps.sh d3d12`, `tools/vkd3d-proton/CMakeLists.txt`; CMake's `KOI_D3D12` (on when vkd3d-proton and DXC are fetched, Linux only) and the install's `lib/koi/vkd3d-proton`.
- `driver/koicc.cpp`: the `d3d12` backend (opt-in), `KOI_NO_D3D12`, vkd3d-proton's headers and rpath.
- `koi.h`: `KOI_D3D12`, `KOI_BACKEND_D3D12`; the runtime (loading vkd3d-proton, the device checks, slots and descriptors, staging, copies, `koi_memset`, events, host access, arenas) and `koid12_init`, `koid12_context_create`, `koid12_get_buffer` and the `koid12_` memory functions.
- Tests: `tests/d3d12/d3d12_memory.c` (contexts, copies, 3M words, 200 allocations' pointers, host access, events, a kernel's launch) as `run.d3d12.gpu`, `run.d3d12.cpu` and `run.d3d12.cpu-copy`.

### Built (second pull request)

- `device/hlsl.cpp`: the HLSL emitter (compute): pointers, structs, arrays and matrices in memory, bytes and 16-bit types, 64-bit types, atomics, wave operations, workgroup memory, printf and asserts, the math library, and `koid12_hlsl`. `__koid12_compute__`, `__koid12_device__` (and the vertex and fragment keywords, whose shaders report that Direct3D 12 has none yet); the other emitters reject `koid12_hlsl` and the HLSL emitter rejects the others' inline code.
- `driver/devlink.cpp`: the HLSL prelude, each kernel's HLSL assembled, DXC (`koicc.cfg`'s `dxc`, installed under `lib/koi/dxc` with its licenses) and the DXIL cache; `KOI_DUMP_HLSL` writes the HLSL.
- `koi.h` (ABI 19): the kernels' HLSL and DXIL in the program's tables, the root signature, pipelines, root constants and argument buffers, printf, indirect launches, `koid12_launch` and `koid12_launch_indirect`; `KOI__NEED_GPU` covers Direct3D 12 contexts.
- Tests: `tests/d3d12/d3d12_compute.c` (structs, inline HLSL, workgroup memory, 64-bit atomics, 16-bit floats, a NULL pointer); the runtime suite and the threads test on the RTX 2080 and on lavapipe (`run.<i>of4.d3d12-gpu`, `run.<i>of4.d3d12-cpu`, `run.threads.d3d12-*`), without the tests that need textures, graphics or hooks; `tests/errors/d3d12.c` and `koid12_hlsl` in `tests/errors/backendapis_vulkan.c`.

### Built (third pull request)

- `device/hlsl.cpp`: vertex and fragment shaders (`vs_6_6`, `ps_6_6`): inputs and outputs as structs with semantics (interpolation qualifiers, `SV_Position`, `SV_Depth`, `SV_Coverage`), vertex attribute records, the built-ins, `koi_discard`; texture and sampler parameters from `ResourceDescriptorHeap` and `SamplerDescriptorHeap` with every `koi_` texture function (sampling, gathers, loads, stores, comparisons, sizes).
- `driver/devlink.cpp`: the prelude's texture helpers and built-ins; DXC's profile by stage.
- `koi.h`: the `koid12_` resource types; `koid12_texture` (create, destroy, write, read, clear) and `koid12_sampler_create` and `_destroy`; descriptor rings and Koi's heaps; texture states; graphics pipeline states; `koid12_draw`, `koid12_draw_prepare`, `koid12_draw_depth_only` with `koid12_draw_config` (targets, clears, resolves, blending and blend presets, depth, stencil, topology, culling, viewport, scissor, indices, indirect draws); `koid12_set_command_list` and `koid12_set_render_targets`.
- Tests: `tests/d3d12/d3d12_graphics.c` (draws and clears, vertex pulling, attributes with instancing and indices, the first vertex and instance, depth with two targets and a written depth, depth-only draws, comparison sampling, blending and blend constants, storage and sampled textures shared with kernels, host writes and reads, printf and argument blocks in shaders, stencil, indirect draws, a resolve, errors, the program's command list and render targets), on the RTX 2080 and lavapipe.

### Built (fourth pull request)

- `koi.h`: Direct3D 12 in the generic API: `koi_texture` (a DXGI column in the format table, every dimension, views per parameter dimension and per target level and layer, copies with extents, clears), `koi_sampler`, `koi_draw` (`koi__gdraw_d3d12`), `koi_texture_get_koid12`, `koi_texture_from_koid12`, `koi_sampler_get_koid12` and `koi_sampler_from_koid12`; `koi_kernel_supported` takes shaders; `KOID12_COLOR_WRITE_NONE`. Hooks: the `'h'` language, the variant's HLSL compiled by DXC at run time, the DXIL cache, `koi_hook_prepare`'s pipelines.
- `device/hlsl.cpp`: hook slots and the hook points' parameters. `driver/devlink.cpp`: the HLSL of kernels with slots in the table (`koi__linked.hlsl`). `driver/koicc.cpp`: an rpath to DXC.
- `examples/d3d12` (a list the host links, walked by a `__koid12_compute__` kernel; a generic kernel's texture sampled in a `koid12_draw`), run as `example.d3d12`.
- The done check: the runtime suite (generic textures, draws, hooks and the examples among it) on the RTX 2080 and lavapipe; `example.backends` builds the triangle for the defaults and Direct3D 12 and runs it on each, Vulkan and Direct3D 12 included; CI fetches `d3d12`, so these run there.

### Built (fifth pull request)

- `device/hlsl.cpp`: hull, domain and geometry shaders (`hs_6_6`, `ds_6_6`, `gs_6_6`): the input array from the input patch or primitive, the patch constant function, the tessellation layout, the geometry shader's output stream, `koid12_primitive_id`, `koid12_invocation_id` and `koid12_tess_coord` (and `SV_PrimitiveID` in pixel shaders); the stages' arguments in argument blocks. `driver/devlink.cpp`: their profiles.
- `koi.h`: `__koid12_hull__`, `__koid12_domain__`, `__koid12_geometry__`, `koid12_tess_layout`, `koid12_geometry_output`, `koid12_emit_vertex`, `koid12_end_primitive`, `koid12_set_tess_levels`; `koid12_draw_tess`, `koid12_draw_geometry`, `koid12_draw_tess_geometry` (patch topologies, the stages in the pipeline state, the argument blocks' table); hooks compile for the stages' profiles.
- Tests: `tests/d3d12/d3d12_stages.c` (points into squares with a pointer, a scalar and a texture in the geometry shader's block, the primitive index and printf; a triangle patch with its level from a pointer, a level of 0, the winding under culling, a geometry shader after tessellation; a quad patch) on the RTX 2080 and lavapipe; `tests/errors/d3d12_stages.c`.

### Built (sixth pull request)

- `device/hlsl.cpp`: mesh and amplification shaders (`ms_6_6`, `as_6_6`): their leading parameters (the payload, the mesh outputs as groupshared arrays), the copy to the outputs, `DispatchMesh` with the payload, the compute built-ins and `koi_num_workgroups`. `driver/devlink.cpp`: their profiles.
- `koi.h`: `__koid12_mesh__`, `__koid12_amplification__`, `koid12_mesh_output`, `__koid12_payload__`, `koid12_set_mesh_outputs`, `koid12_dispatch_mesh`; `koid12_draw_mesh` and `koid12_draw_mesh_amplified` (the mesh shader tier, the pipeline state stream, `DispatchMesh`, indirect mesh draws).
- Tests: `test_d3d12_stages_mesh` (two mesh workgroups, two amplification workgroups with payloads and printf, indirect draws of each, a record count past the buffer) on the RTX 2080 (skipped on lavapipe); the mesh and amplification cases of `tests/errors/d3d12_stages.c`.

### Done check

- The runtime and graphics suites pass on Direct3D 12 through vkd3d-proton on the RTX 2080 and on lavapipe (`run.<i>of4.d3d12-*`, `run.d3d12.*`, `run.threads.d3d12-*`), in CI.
- `koid12_` has its raw layer (the program's device, command list, render targets, descriptors) and high-level layer (textures, samplers, launches, draws); `__koid12_` code is compiled for `d3d12` only (`tests/errors/d3d12.c`, `tests/errors/backendapis_vulkan.c`).
- A program compiled for Vulkan and Direct3D 12 runs on either (`example.backends`); a host-built linked list is walked by a Direct3D 12 kernel (`examples/d3d12`); generic code runs on Direct3D 12 (the runtime suite's generic tests, hooks among them).
- Set 2's tests (geometry, tessellation, mesh and amplification) pass on the RTX 2080; geometry and tessellation also on lavapipe.
- The existing suites pass as before (the full `ctest`).

## Buffer slots in hooks

The user asked for hooks that read and write the program's buffers, for koivg: its filter effects (`kvg_create_effect`) run one hook for many layers, each with its own parameters, which uniforms (one set per launch) can't give. M29 had left buffers out (plan: "A hook reads its parameters, its uniforms, child hooks and textures, but not buffers"). The user approved buffer slots, read and write, with OpenGL ES emulating reads with a data texture (User). Other decisions are Claude's.

- **Buffer slots, like texture slots**: `koi_hook_buffers(a, b, ...)` on a hook point names up to 8 slots (their names and the texture slots' are one namespace). The program binds memory to a slot with `koi_hook_set_buffer(hook, "a", ptr, bytes)`: `ptr` is a device pointer (`koi_malloc`'s, or one inside it), `bytes` how much of it the hook may reach (NULL, 0: an empty slot). User code names slots, never memory.
- **Words**: a slot is an array of 32-bit words. `koi_hook_load(slot, i)` reads word `i` as a float, `koi_hook_load_i32` and `koi_hook_load_u32` as integers (their bits), `koi_hook_load_f32_4(slot, i)` words `4i` to `4i + 3`; `koi_hook_store`, `koi_hook_store_i32`, `koi_hook_store_u32` and `koi_hook_store_f32_4` write them; `koi_hook_length(slot)` is the slot's words. A load past the end gives 0 and a store past it does nothing, so hook code can't reach memory it wasn't given. No atomics and no ordering between invocations: two invocations storing to one word race, as in any shader.
- **How the code reaches them**: each entry point that reaches the hook point gets, per buffer slot, a hidden pointer parameter (`koi_hb_<point>_<slot>`, a `uint32_t *`) and its length in words (`koi_hn_<point>_<slot>`), like the texture slots' hidden handles. koicc keeps helpers that hook code calls: `koi_hkh_bl_<point>_<j>(i)` (a word), `koi_hkh_bs_<point>_<j>(i, v)` (a store) and `koi_hkh_bn_<point>_<j>()` (the length), each bounds-checked. On WebGPU the pointer is a `read_write` storage binding; on Metal a `device uint *` in the arguments; on Vulkan a buffer reference; on the CPU a pointer.
- **Where stores can't be**: vertex shaders don't store, on any backend (WebGPU's vertex shaders can't write storage buffers, and Vulkan's need `vertexPipelineStoresAndAtomics`): there the binding is read-only, and a hook that stores fails when its variant is built (`KOI_ERROR_UNSUPPORTED`, naming the stage). OpenGL ES 2.0 and 3.0 shaders can't write memory: a buffer slot is a data texture the runtime fills from the bound memory at each draw, as for a shader's pointers read at other indices; stores are `KOI_ERROR_UNSUPPORTED`. OpenGL ES 2.0 has no bit casts, so there `koi_hook_load_i32` and `koi_hook_load_u32` are unsupported too and `koi_hook_load` reads floats; 3.0's word data textures give all of them.
- **Direct3D 12** (M31, added after the branch moved onto M31's main): a slot is an 8-byte address in the root constants (or the argument block), which the prologue copies to a static `koi_hb_<point>_<slot>` that the hook point's item declares, beside the lengths `koi_hn_<point>`; the helpers (`koi_hkb<use>_l<slot>` and the rest, as WGSL's and MSL's) load and store through `koi_gload` and `koi_gstore`, as any pointer there.
- **Expressions don't store**: a store is a statement of the hook function or of a void helper, and a helper that returns a value can't store or call one that does. The interpreter evaluates both sides of `&&`, `||` and `?:`, and the emitters may too; an expression with no side effects leaves that unseen.
- **As built**: the hidden parameters are ordinary buffer parameters (`PBuffer`, no C signature, `koi__kernel.params`), so each backend binds them as it binds any pointer: WebGPU a storage binding (`$bK$`, element offset `oK`), Metal a `device uint *` in `KoiArgs`, Vulkan a `uint64_t` address in the push constants or argument block, OpenGL ES a data texture (a `D` record), the CPU a pointer. The runtime finds them by name (`koi_hb_<point>_<slot>`, `koi_hn_<point>`) when it fills a launch's or draw's pointers, so `koi__hookuse` is unchanged; `koi__hookpoint` gains `buffers` at its end. An empty slot is bound to 16 bytes the context makes once (WebGPU and OpenGL ES bind no NULL), with length 0. A slot's length is no more than its allocation holds from the pointer, on every backend. WGSL and MSL get per-slot helpers (`koi_hkb<use>_l<slot>`, `_v`, `_s`, `_w`, `_n`) written by the runtime ahead of the hook's code; OpenGL ES's are in the shader (koicc), and Vulkan's are `koi_hkh_bl_`, `_bs_` and `_bn_` in the module, which the SPIR-V calls. `koi__param_writes`, which only WebGPU's, Vulkan's and Metal's draws call) is `KOI__UNUSED`, so the header builds without them under `-Werror`.
- **Audit fixes** (after PR #110, Claude's): WebGPU binds no buffer both read-only and writable in one dispatch or render pass, and a non-storing slot no longer ends the pass. So on WebGPU (and the CPU runtime, which binds the same way) a slot binds read-only unless its variant stores, and a variant writes store helpers only when its hook stores. Empty slots have two placeholders, one read-only and one written. A slot shares an allocation with a kernel's or shader's 32-bit scalar pointers (`float`, `int`, `unsigned`): its helpers bitcast words through the binding's element type (`$eK$`, which the linker replaces as it does `$bK$`). Other element types (vectors, structs, atomics) still can't share an allocation with a slot in one launch or draw, and the error says so. On Direct3D 12 a slot's length is clamped to its allocation, as on the others (`koi__hook_reach` had no case for it).
- **More audit fixes** (Claude's, the user: "Fix all of them"): a slot bound to memory that isn't one of the context's allocations (freed, or another context's) fails the launch or draw (`KOI_ERROR_INVALID_VALUE`) instead of passing the address through unclamped; memory freed and then reused by another allocation can't be told apart. Tessellation and geometry shaders don't store either (`koi__stage_no_stores`): Vulkan needs `vertexPipelineStoresAndAtomics` there, which Koi doesn't enable, and the same rule on Direct3D 12 keeps hooks portable; their slots are read-only, as vertex shaders'. Slots cost bindings whether bound or not, so `koi_hook_buffers`' documentation says what each costs (WebGPU: a storage buffer per distinct allocation, empty slots sharing one; OpenGL ES: a texture unit per slot), and WebGPU's and OpenGL ES's limit errors say how many of the bindings are slots'. The Direct3D 12 test binary has hooks now (`KOI_HOOKS`).
- **Tests**: `test_hooks_buffers_kernel` (every load and store, the length, past the end, an empty slot), `test_hooks_buffers_reach` (bytes past the allocation), `test_hooks_buffers_shared` (a slot over a kernel's float arguments; a slot and a const pointer to one buffer in one pass; slots in a vertex and a fragment shader of one draw), `test_hooks_buffers_limits` (WebGPU at 8 storage buffers), `test_vkgraphics_geometry_hook` and `test_d3d12_stages_geometry_hook` (a geometry shader's hook reads its slot; storing is `KOI_ERROR_UNSUPPORTED`), `test_hooks_buffers_draw` (one hook, three draws, each reading its own parameters by an index; a fragment shader's stores, `KOI_ERROR_UNSUPPORTED` on OpenGL ES), `test_hooks_buffers_errors` (names, alignment, stores in a helper returning a value), and koicc's errors for `koi_hook_buffers` (`tests/errors/hooks.c`). They pass on Metal, Vulkan (MoltenVK), WebGPU (Dawn), OpenGL ES 2.0 and 3.0 (ANGLE) and the CPU runtime, and on Direct3D 12 (vkd3d-proton, the RTX 2080 and the CPU adapter) with the rest of the full `ctest` on Linux.

## Hook lists

koivg asked (the user approving: "Go ahead") for a hook point that runs one of many hooks, chosen per call, to lift its limit of 4 custom shaders: one paint and one coverage hook point, each frame binding the shaders it draws. Decisions are Claude's unless marked.

- **Declaring**: `koi_hook_many(sel)` on a hook point names one of its `int` or `unsigned` parameters as the selector. The selector stays in the signature: each hook defines the same function and may read it. koicc rejects texture slots and children on such a point, and such a point as a child (not yet supported), and a selector that isn't an `int` or `unsigned` parameter.
- **Binding**: a list hook (`koi_hook_list_create(point, hooks, n, &list)`) goes wherever a hook goes: `koi_hook_bind`, `koi_launch_hooks`' array, a draw's `.hooks`, `koi_hook_prepare`. `koi_hook_bind_many(point, hooks, n)` binds a list the context makes and keeps. A hook alone on such a point is a list of one; an empty list, and a selector out of range (an `int` below 0 included), run the default body. At most `KOI_HOOK_LIST_MAX` (256) hooks; a list is one of the 32 hook points a context binds. Making lists hooks kept the per-call forms (`koi_launch_hooks`, `.hooks`) unchanged.
- **Building**: a kernel's or shader's variant is keyed by the hooks' ids and generations in order, so binding the same hooks again (another list object included) builds nothing and another order builds anew. Each hook's code is renamed apart (`<fn>_k<i>`, helpers prefixed `koi_hk<use>m<i>_`), the default body becomes `<fn>_kd`, and the hook point's function chooses. In every language and in Vulkan's SPIR-V splice (N functions and `OpSwitch`es) the choice is a switch per 32 hooks under a binary tree of comparisons on the selector; GLSL ES 1.00, which has no switch, gets a tree of `if`s down to 4 cases. One switch of all the cases ran wrongly on Mesa's lavapipe (through Koi's SPIR-V and through wgpu-native's) from 128 cases on; the tree avoids it and costs 3 comparisons for 256 hooks. The CPU interpreter (and OpenGL ES's kernels) pick the hook's bytecode by the selector.
- **Uniforms per hook**: `koi_hook_uniforms(bytes)` is per hook. They aren't in the argument block (which push constants and the 1024-byte room cap) but in an implicit read-only buffer slot, `koi_hu`, the point's last (so a point with uniforms has at most 7 slots of its own); hook `i`'s are at `i * bytes`, and its code reads them as the slot's words. Koi keeps a buffer per context and point and copies a call's uniforms into it when they differ from the last copy (copies are ordered with launches and draws); an outgrown buffer stays until the context goes. A copy can't be made inside the program's own render pass, so a list's uniforms are set before one; on WebGPU the copy ends Koi's open render pass.
- **Buffer slots**: the list's hooks share each slot's binding: the first hook that binds a slot gives its memory, and the others bind the same or none, else the launch or draw fails with `KOI_ERROR_UNSUPPORTED`. Bindings per hook would need a binding per hook per slot, which WebGPU's per-stage limits don't allow; koivg's shaders share one parameter buffer.
- **Tests** (`tests/run/hook_lists.c`): lists of 0, 1, 3 and 256 hooks in a kernel (each thread choosing; selectors past the list and `0xffffffff`), lists of 0, 1, 3 and 40 in a fragment shader (each column of pixels choosing; selectors below 0 and past the list), uniforms per hook changing without a build, `koi__hook_variants` unchanged on rebinding and one more for another order and for `koi_hook_prepare`, a shared buffer slot, and the errors; koicc's errors in `tests/errors/hooks.c`.
- **Results**: the hook tests, these with them, pass on Metal, Vulkan (MoltenVK), WebGPU (Dawn), OpenGL ES 2.0 and 3.0 (ANGLE) and the CPU on the Mac, and on Linux on Vulkan (the RTX 2080 and lavapipe), WebGPU (Dawn, and wgpu-native on both adapters), OpenGL ES 2.0 and 3.0, Direct3D 12 (vkd3d-proton) and the CPU, with the rest of the full `ctest`. No SPIR-V validator for Vulkan 1.3 modules was at hand (Tint's targets Vulkan 1.1); the drivers ran the modules.

## Compressed textures

koivg asked (the user approving the full request) for block-compressed texture formats, so that an engine's BC, ETC2 and ASTC textures, its own or wrapped from Metal, Vulkan or Direct3D 12, are sampled by generic code. Decisions are Claude's.

- **Formats**: 52 `koi_format`s after the depth formats, named as WebGPU's: BC1 to BC7 (BC6H's two float forms included), ETC2 RGB8, RGB8A1 and RGBA8, EAC R11 and RG11, and ASTC LDR from 4x4 to 12x12, each with its sRGB or signed form. ASTC HDR, PVRTC and 3D ASTC are left out (WebGPU has none). `koi_format_block` gives a block's bytes and size; `koi_format_size` gives a block's bytes. `koi__gfmts` has each one's WebGPU, Vulkan, Metal, DXGI (BC only: DXGI has no ETC2 or ASTC) and GL internal formats; their texel size is 0, so they never go to host memory.
- **Sampled only**: no backend draws into, stores to or clears them. `koi_texture_create` takes usage `SAMPLED` (0 is `SAMPLED`), and anything else is `KOI_ERROR_INVALID_VALUE`; 3D and 1D are `KOI_ERROR_UNSUPPORTED`, as is multisampling. A compressed texture given as a draw target, to a storage texture parameter or to `koi_texture_clear` fails with the reason.
- **Support**: `koi_format_supported` asks the device. On WebGPU these are the `texture-compression-*` features, which Koi already requested whenever the adapter had them. On Vulkan it's `textureCompressionBC`, `ETC2` and `ASTC_LDR`, now enabled when the device has them, plus `SAMPLED_IMAGE_BIT`. On Metal it's `supportsBCTextureCompression` (macOS 11) and `MTLGPUFamilyApple2`. Direct3D 12 needs a DXGI format. On OpenGL ES the extensions come first, then the format must be in the context's `GL_COMPRESSED_TEXTURE_FORMATS`: ANGLE's ES 3.0 on Metal reports ES 3.0, whose core has ETC2, yet rejects ETC2 textures (`GL_INVALID_ENUM`). Desktop core contexts keep to the extensions, since core profiles needn't list formats. WebGL enables the `WEBGL_compressed_texture_*` extensions.
- **Copies**: copies move rows of blocks. A level's row is its width in blocks (rounded up) across, and an extent starts on a block corner and is whole blocks or ends at the level's edge. WebGPU copies an edge extent rounded up to whole blocks, as it requires. WebGPU and Direct3D 12 need level 0 in whole blocks (it's their rule), and `koi_texture_create` checks this. Each raw layer's copies (`koiv__texture_copy`, `koim__texture_write` and `_read`, `koid12__tex_copy`) now count rows in blocks. OpenGL ES uses `glCompressedTexImage2D`/`3D` for creation (zeroed blocks) and `glCompressedTexSubImage*` for writes, but can't read the textures back, so kernels there, which run on the host, can't use them (`KOI_ERROR_UNSUPPORTED`).
- **Wrapping**: `koi_texture_from_koiw`, `_koiv`, `_koim`, `_koid12`, `_koigles30` and `_koigles20` map the backend's format to the compressed `koi_format`. The DXGI lookup now skips formats without a DXGI value, so ETC2 and ASTC can't match 0.
- **Tests** (`tests/run/compressed.c`):
  - The test encodes blocks by hand: two-colour checkers for BC1 to BC5, BC7 mode 6, ETC2 individual mode, EAC with multiplier 0, and ASTC void-extent blocks.
  - `test_compressed_formats` checks the metadata, the CPU runtime's refusals and Direct3D 12's refusal of ETC2.
  - `test_compressed_sample` covers fifteen formats. It writes each one, draws it, reads it back (except on OpenGL ES), loads it in a kernel (except on OpenGL ES), wraps the backend's texture, and draws again.
  - `test_compressed_levels` checks mip levels with level-edge extents, a level-2 read, a level-3 kernel load and misaligned extents.
  - `test_compressed_errors` covers usages, 3D, clears, draw targets and storage parameters.
- **Results**: the tests pass, skipping formats where the device lacks them.
  - On the Mac: Metal (every format), Vulkan (MoltenVK), WebGPU (Dawn), OpenGL ES 2.0 and 3.0 (ANGLE) and the CPU.
  - On Linux: Vulkan (the RTX 2080: BC; lavapipe: all), WebGPU (Dawn and wgpu-native, both adapters), OpenGL ES 2.0 and 3.0 (Mesa), Direct3D 12 (vkd3d-proton: BC) and the CPU, with the rest of the full `ctest`.

## M32: Direct3D 11 backend

### Decisions

- **DXVK, SDL3 and vkd3d-shader are built with CMake** (User: "Linux/DXVK now, port later"): `tools/fetch-deps.sh d3d11` fetches DXVK 2.7.1, SDL3 3.2.28 and vkd3d 2.2.
  - `tools/dxvk/CMakeLists.txt` stands in for DXVK's Meson build. It reads each target's source list out of its `meson.build` and builds `libdxvk_dxgi.so` and `libdxvk_d3d11.so`.
  - SDL3 is a console build with only its offscreen video driver. DXVK's DXGI needs a window system to start, and finds `libSDL3.so.0` beside itself through an rpath of `$ORIGIN`.
  - `tools/vkd3d-shader/CMakeLists.txt` builds `libvkd3d-shader.so` alone, without vkd3d's autotools. It replaces the plan's `libvkd3d-utils`: `vkd3d_shader_compile` is the compiler, and the link step needs nothing more.
  - `koicc.cfg`'s `d3d11_dir` points at DXVK. Programs `koicc` links with `d3d11` find it through an rpath.
- **Quiet DXVK** (Claude): Koi sets `DXVK_LOG_LEVEL=none` before loading DXVK, unless `KOI_DEBUG` is set or the program has set it. It also sets `DXVK_WSI_DRIVER=SDL3` and `SDL_VIDEO_DRIVER=offscreen` unless the program has set them. `KOI_D3D11_LIBRARY` names another D3D11 library.
- **Device pointers are WebGPU's** (Claude): SM 5.0 has no dynamic resources, so pointers are not slots as on Direct3D 12.
  - Each allocation is an `ID3D11Buffer` at an address in the context's reserved range (`koi__alloc`), and a launch binds each allocation it uses once.
  - The 4 GiB host slots of M31 would buy nothing: a shader can't index buffers by address.
  - An allocation is at most 512 MiB, the reach of a typed view's 2^27 elements.
- **Memory is always staged** (Claude): D3D11 can't map `DEFAULT` buffers.
  - Writes use `UpdateSubresource`. Reads go through up to 4 cached `STAGING` buffers, at most 64 MiB each.
  - `koi_memset` uploads a pattern filled on the host. A copy within one allocation goes through the host.
  - `koi_host_acquire` always copies into the program's buffer.
- **Events are `D3D11_QUERY_EVENT` queries** (Claude): `koi_event_record` ends a query, and a wait polls `GetData`. `koi_memcpy_async` to the host copies into its own `STAGING` buffer, which is mapped when the event is waited on.
- **Koi flushes only its own device** (Claude): on the program's device (`koid11_context_create`), `koi_submit` and the command limit don't call `Flush`. A wait's `GetData` flushes only when the program asks for finished work.
- **`d3d12` and `d3d11` share a program** (Claude, found building; lifted in the second pull request):
  - The problem: vkd3d-proton's `vkd3d_windows.h` and DXVK's `windows_base.h` both define the Windows types (`WCHAR`, `INT8`, `GUID`), and differently, so `koi.h` can't include both.
  - The first pull request made the two exclusive.
  - The second instead has `koi.h` declare the D3D11 it uses itself: the vtable slots of the 26 methods it calls, six structs and the constants, all in `koid11__` names. It includes no D3D11 header.
  - `tests/abi/d3d11_abi.c` (`abi.d3d11`) checks every slot, struct layout and constant against DXVK's headers with static assertions.
  - DXVK's `<d3d11_1.h>` on the include path still turns the backend on, as koicc's `--koi-backends=…,d3d11` gives it.
- **The device pass left `d3d11` out until the SM 5.0 emitter** (Claude, as M31 did): in the first pull request, koicc took `d3d11` and built the runtime for it, and launches reported `KOI_ERROR_UNSUPPORTED`.
- **Feature levels** (User: "11.0, 64 UAVs at 11.1"): `koid11_init` asks for 11_1, then 11_0. DXVK gives 11_1 on both the RTX 2080 and lavapipe. `KOI_ADAPTER=cpu` points the Vulkan loader at lavapipe before DXVK makes its instance.

- **Pointers are (binding, byte offset) pairs, in two forms of each kernel** (Claude): the link step compiles both forms to DXBC, and a launch picks one.
  - The static form gives pointer parameter *n* binding *n*: an SRV `t<n>` if it's `const`, else UAV `u<n+1>`. The `switch` over bindings then folds away.
  - A launch uses the static form unless an allocation that a writable parameter takes is also taken by another parameter. In that case it uses the dynamic form: each pointer's binding is read from the constant buffer, and the launch's allocations are UAVs `u1`, `u2`, … in order of first use. This follows from the spike: an allocation is bound once, and never as an SRV and a UAV together.
  - NULL is binding `0xffffffff` in both forms. Unbound slots read 0 and drop writes.
  - Loads, stores and atomics go through per-kernel `switch` functions on the binding (`koi_ldw`, `koi_stw`, `koi_atomw`, `koi_casw`).
- **vkd3d-shader 2.2's gaps at SM 5.0** (Finding): it compiles no doubles (casts, arithmetic or `asdouble`), and has no `reversebits`, `isnan`, `isinf` or HLSL 2021 `select`. So on D3D11:
  - Doubles, 16-bit and 64-bit types, subgroups, pointers in arguments' structs and integer-to-pointer casts are device-pass errors (`tests/errors/d3d11.c`). Under a lenient `d3d11?` they only take the kernel off D3D11.
  - `reversebits`, `isinf` and `select` are in the prelude. NaN tests were already bit tests.
  - It allows no `continue` inside a `switch` (the emitter sets a flag and breaks), and no fall off the last case (the emitter ends it with `break`).
  - Its `&&`, `||` and `?:` evaluate both sides. The emitter lowers sides with side effects to `if` statements, as it already did for sides with pre-statements.
- **vkd3d-shader 2.2 merged casts of one value to different types** (Finding): its vectorizer (`is_same_vectorizable_expr`) took `uint(i)` and `float(i)` for the same expression, so `float(i)` gave `i`'s bits. `tools/vkd3d-shader/vectorize-cast-type.patch` compares the result types too; `fetch-deps.sh` builds the patched library as `vkd3d-shader-2.2-p1`. To report upstream.
- **Pointers in memory are 64-bit addresses** (Claude, the plan's "except arenas"): after the arguments, the constant buffer has a row per binding with its allocation's address and size.
  - A pointer stored is its binding's address plus its offset.
  - A pointer loaded is looked up: the binding it was read from first, then the launch's others. So arenas, lists built on the host, and arena pointers stored into other buffers all work.
  - printf's `%p` prints the same addresses as the other backends.
- **Arguments go in a `DEFAULT` constant buffer, updated with `UpdateSubresource`** (Claude, against the plan's `DYNAMIC` buffer): an indirect launch copies its counts into the buffer after the update, so `koi_num_workgroups` is right. Constant buffers are updated whole. With the program's context, the compute stage's views are unbound after each launch.
- **Indirect launches came in the second pull request** (Claude): `DispatchIndirect`, with `koid11_launch_indirect`. Indirect draws stay in the fourth.

### Investigations

- **I32.1** (Finding): vkd3d-shader's HLSL parser needs bison and flex, and their build needs m4. m4 1.4.19 doesn't build from source against glibc 2.42 (gnulib's `_Generic` macros). `fetch-deps.sh` therefore takes pinned prebuilt conda-forge packages of m4 1.4.21, bison 3.8.2 and flex 2.6.4, used only while building. The release tarball ships `spirv_grammar.h`, so perl isn't needed. The CMake build's DXBC is byte-identical to the autotools build's for the spike's kernel.
- **The spike** (Finding, before the plan): through DXVK, a `RWBuffer<uint>` kernel compiled by vkd3d-shader ran at 11_1 on the RTX 2080 and on lavapipe. Three things bound the emitter's design:
  - vkd3d-shader has no `RWByteAddressBuffer.InterlockedAdd`.
  - With one UAV bound to two slots, nothing ran.
  - A buffer's SRV and UAV can't be bound at once.

### Built (first pull request)

- `tools/fetch-deps.sh d3d11`, `tools/dxvk/CMakeLists.txt` and `tools/vkd3d-shader/CMakeLists.txt`.
- CMake's `KOI_D3D11`, on when DXVK and vkd3d-shader are fetched (Linux only), and the install's `lib/koi/dxvk` and `lib/koi/vkd3d-shader`.
- `driver/koicc.cpp`: the `d3d11` backend (opt-in), `KOI_NO_D3D11`, DXVK's headers and rpath.
- `koi.h`:
  - `KOI_D3D11` and `KOI_BACKEND_D3D11`.
  - The runtime: loading DXVK, buffers, staging, copies, `koi_memset`, events, host access and arenas.
  - `koid11_init`, `koid11_context_create`, `koid11_context_get_device`, `koid11_context_get_context`, `koid11_get_buffer` and the `koid11_` memory functions.
- Tests: `tests/d3d11/d3d11_memory.c` as `run.d3d11.gpu` and `run.d3d11.cpu`. It covers contexts (Koi's own, and on the program's device with and without its context), copies, 3M words, 200 allocations' pointers, the size limit, host access, events, and a launch's `KOI_ERROR_UNSUPPORTED`.

### Built (second pull request)

- `device/hlsl.cpp`'s Direct3D 11 mode (`emitHlsl11`):
  - `uint2` pointers, and word loads and stores.
  - Byte stores, as AND and OR on their word.
  - Atomics: signed min and max, and float atomics, as compare-and-swap loops.
  - Zeroed workgroup memory and printf.
  - `continue` in a `switch`, `&&`, `||` and `?:` with side effects, `%p`, stored pointers, `const` atomics (loads from an SRV), and pointer differences (an `int`).
  - Textures, samplers, non-compute shaders and hook points are reported "not supported on Direct3D 11 yet" (the third and fourth pull requests).
- `__koid11_compute__` and `__koid11_device__`, `koid11_hlsl`, `koid11_launch`, `koid11_launch_indirect`, and `d3d11` in the device pass.
- `driver/devlink.cpp`:
  - The SM 5.0 prelude (`D3D11Head`, sharing the libm part with Direct3D 12's).
  - Each kernel in both forms, with its bindings and their `switch` functions.
  - DXBC through `vkd3d_shader_compile`, `dlopen`ed from `koicc.cfg`'s `vkd3d_shader` and cached as `dxbc-<hash>.dxbc`.
- `koi.h`:
  - Koi's own D3D11 declarations.
  - `koid11__check` and launches: shaders cached per kernel and form, views made per allocation on first use, the constant buffer, printf at `u0` and its drain, the UAV limit, 65535 groups per dimension, and `DispatchIndirect`.
  - `KOI__ABI_VERSION` 20.
- Fixed: the first pull request's install of DXVK and vkd3d-shader sat in the build tree's configuration, not the install's.
- Tests:
  - `tests/d3d11/d3d11_compute.c`: structs, inline HLSL, both binding forms and offsets, NULL, bytes, atomics, workgroup memory, the grid and indirect launches, printf, and argument errors.
  - The memory test's kernel now runs.
  - `tests/errors/d3d11.c` and `abi.d3d11`.
  - The runtime binary built with `d3d11?`, run as `run.<i>of<n>.d3d11-{gpu,cpu}` and `run.threads.d3d11-{gpu,cpu}`. Tests of textures, draws and hooks are excluded until the third and fourth pull requests. 148 run on both adapters; 56 are ignored, mostly other backends' APIs.
- Gaps found, left out of the plan's scope: GPU timestamps (`D3D11_QUERY_TIMESTAMP` would give them), and 16-bit types (SM 5.0 has none; they could be emulated in 32-bit words).
- Found by the runtime suite: unguarded WebGPU paths (`koiw_get_command_encoder` and others) ran on a D3D11 context, and one hung. They now check for D3D11 too.
- Found by `run.threads.d3d11-gpu`: with four threads each making and destroying its own context, NVIDIA's driver (620.73) deadlocked inside DXVK's device destruction. D3D11 devices are now made and released under `koi__device_lock`, as Vulkan's are.
- Fixed: `koi__alloc`'s initializers missed the new view fields (`driver.header`'s `-Wextra`).

### Decisions (third pull request)

- **Texture and sampler parameters are registers** (Claude): SM 5.0 has no descriptor heaps. Textures are `t64` on (`t0`-`t63` are the static form's pointer views), samplers `s0` on, and storage textures unordered access views after the pointers'. A launch or draw binds the views it is given, in parameter order per kind.
- **Shaders' unordered access views start at `u8`** (Claude): a pixel shader's UAVs share `OMSetRenderTargetsAndUnorderedAccessViews` with the render targets, so printf's buffer is `u8` and pointers `u9` on. That needs feature level 11_1's 64 slots; at 11_0 a shader that writes memory or prints returns `KOI_ERROR_LIMIT_EXCEEDED`.
  - Vertex shaders' pointers are read-only views, and their storage textures are device-pass errors: at 11_1 a vertex shader's UAVs would share the pixel shader's slots. printf works in both, through the one buffer at `u8`.
  - A vertex shader has the static form only.
- **Each stage has its own constant buffer at `b0`** (Claude), so the pixel shader's arguments start at 0, not at Direct3D 12's root-constant offset 128.
- **`koid11_draw` reads its targets' formats, sample counts and extents from their views** (Claude), so the attachments take only views, unlike `koid12_draw`'s, which need a resource, format and state for targets that aren't `koid12_texture`s. Blend, depth-stencil and rasterizer states are cached by their descriptions, and input layouts per vertex shader.
- **After each draw Koi unbinds its targets and views, and before each draw the compute stage's outputs** (Claude): D3D11 drops an input binding of a resource that is bound as an output, so a texture drawn into and then sampled, or a buffer written by a kernel and then read by a draw, would otherwise read nothing.
- **Depth textures are written through a staging texture** (Claude): `UpdateSubresource` can't write depth-stencil resources.
- **Indirect draws and the program's device come with the fourth pull request**, as planned.

### Investigations (third pull request)

- **I32.4** (Finding): through DXVK, `SV_VertexID` leaves out the draw's first vertex and an indexed draw's base vertex, and `SV_InstanceID` the first instance. Koi adds all three, from the vertex shader's constant buffer. To check on Windows.
- **vkd3d-shader 2.2's gaps in graphics** (Finding):
  - No templates: the texture-size queries are `GetDimensions` into temporaries.
  - No macro with an empty parameter list: `koi_discard` is a function.
  - A store to a storage texture through a local copy or a function parameter fails an assertion (`copy_propagation_transform_resource_store`): it lowers stores only on the global resource. Kernels' and shaders' storage-texture parameters are `#define`s of their globals, and passing a storage texture to a device function is a device-pass error on Direct3D 11. To report upstream.

### Built (third pull request)

- `device/hlsl.cpp`: vertex and pixel shaders on Direct3D 11 (`vs_5_0`, `ps_5_0`), texture and sampler parameters as registers, and the errors above. `__koid11_vertex__` and `__koid11_fragment__`.
- `driver/devlink.cpp`: shaders' DXBC (a vertex shader's static form only), printf at `u8` and pointers at `u9` in shaders, and the shader builtins in the SM 5.0 prelude.
- `koi.h`:
  - `koid11_texture` (create, destroy, write, read, clear) and `koid11_sampler_create`, over 1D, 2D, 3D, array, cube and multisampled textures and depth formats.
  - `koid11_draw`, `koid11_draw_prepare` and `koid11_draw_depth_only`, with clears, resolves, blending and the blend constant, depth, stencil, culling, viewports and scissors, indices, instancing and vertex attributes.
  - Launches with textures and samplers. The launch's packing of arguments and views is shared with draws.
  - 42 more D3D11 methods, 15 structs and the constants they take, all checked by `abi.d3d11`.
- Tests: `tests/d3d11/d3d11_graphics.c` (M31's `d3d12_graphics.c` without the indirect draws and the program's command list) passes on the RTX 2080 and on lavapipe. `tests/errors/d3d11.c` has the vertex shaders' and storage textures' errors. The runtime suite leaves out `test_example_words` too, until generic textures come with the fourth pull request.

### Decisions (fourth pull request)

- **Koi's own pipeline state on the program's device** (Claude, the plan's): `koid11_context_create` makes an `ID3DDeviceContextState` (D3D11.1's `CreateDeviceContextState`), and each launch and draw swaps it in and the program's back (`SwapDeviceContextState`). Copies, clears and reads touch no pipeline state, so they don't swap. Without D3D11.1, Koi unbinds what it bound, as before.
- **`koi_texture_from_koid11` takes the program's resource and a `koi_format`** (Claude, the plan's), through `koid11_texture_wrap`. The wrapping is a full `koid11_texture`: Koi makes the views the format and bind flags allow (no sRGB unordered access views), holds a reference to the resource, and copies, clears and per-level targets work on it as on Koi's own. A render-target-only resource gets only its render target view.
- **Koi has its own DXGI format numbers** (`KOI__DXGI_*`, checked by `abi.d3d11`), so the generic format table has them with Direct3D 11 alone.
- **Indirect draws are a `DrawInstancedIndirect` or `DrawIndexedInstancedIndirect` per record**: D3D11 has no multi-draw.
- **Hooks compile with vkd3d-shader at run time** (Claude, the plan's `D3DCompile` on Linux): devlink keeps both forms' HLSL of a kernel with hook slots; the runtime splices the hooks in and compiles each form, loading `libvkd3d-shader.so.1` by name (`KOI_VKD3D_SHADER_LIBRARY`; koicc gives programs an rpath to Koi's), cached in `~/.cache/koi/dxbc`.
  - A hook point's textures and samplers are registers each kernel numbers: the hook point's item names `KOI_HTR_` and `KOI_HSR_` macros, which devlink moves above the items from the kernel's declarations.
  - Hooks' buffer slots are (binding, offset) pointers, through `koi_ldw` and `koi_stw`; a vertex shader's are read-only views.
  - `KOI__ABI_VERSION` 21 (`koi__linked`'s Direct3D 11 HLSL).
- Fixed: `koid11_texture_destroy` used the current context, not the texture's.
- **Contexts left at exit are destroyed then** (Finding, from the backends example): a program that exits with a Direct3D 11 context alive aborted on NVIDIA's driver, whose exit handler unloads part of it while DXVK's workers still compile pipelines. Koi registers an exit handler after the first device is made, so it runs before the driver's and DXVK's, and destroys the contexts still alive.

### Investigations (fourth pull request)

- **I32.3** (Finding): 2000 one-workgroup launches on the RTX 2080: 5.0 µs each on Koi's own device, 6.0 µs on the program's with the state swapped. The swap costs 0.9 µs a launch or draw. Saving and restoring what Koi binds instead wasn't measured; the swap needs no list of it, and keeps the program's state cache right.
- **I32.6** (Finding): the same launches on Vulkan: 4.6 µs each, so DXVK's D3D11 adds about 10%.
- **vkd3d-shader 2.2's gaps in hooks** (Finding): no store through a run-time index into a vector or matrix ("Non-constant vector addressing on store"); the hook compiler unrolls such stores on Direct3D 11 (a loop with a constant index).
- **Lavapipe through DXVK** (Finding): drawing more than one triangle with a pixel shader that reads none of its inputs crashes lavapipe (a stack overflow in its rasterizer's thread; one triangle draws). On Direct3D 11 such a shader's first color is multiplied by a factor of `SV_Position` that is always 1, which can't be folded away. To report to Mesa.

### Built (fourth pull request)

- The generic API on Direct3D 11: `koi_texture` and `koi_sampler` as `koid11_` ones (views of other dimensions and per-level targets made on demand, region copies, clears, format checks), `koi_draw` through `koid11_draw`, the limits, and `koi_texture_get_koid11`, `koi_texture_from_koid11`, `koi_sampler_get_koid11` and `koi_sampler_from_koid11`.
- `koid11_texture_wrap`, indirect draws (`.indirect`, `.draw_count`), `SwapDeviceContextState`, and hooks.
- `examples/d3d11` (an arena list a kernel walks, a generic kernel's texture, a draw), the backends example built for `default,d3d12,d3d11` and run on each (the done check), and the README.
- Tests: `tests/d3d11/d3d11_program.c` (the done check's draw on the program's device into a wrapped typeless `R8G8B8A8` texture, sampling a wrapped BC1 texture, its state checked after; indirect draws), and the runtime suite on Direct3D 11 with only WebGPU's own tests left out (as on Direct3D 12), on the RTX 2080 and on lavapipe.

### After M32: Direct3D 11's kernels compile at run time

koivg's link step hung compiling its kernels for Direct3D 11 (12 minutes and more on kvg__flatten, minutes on its larger segmented-sort kernels), all inside vkd3d-shader.

- **Decision** (User: "Switch D3D11 to run-time HLSL with per-alias-pattern variants"): koicc keeps each kernel's HLSL, its bindings left out; the runtime writes them for each launch's or draw's pattern of allocations (which pointers share one, which are NULL), each parameter's binding a literal so the switches on the binding fold, compiles it with vkd3d-shader on first use, and caches the DXBC in `~/.cache/koi/dxbc`. The static and dynamic forms are gone, and with them the link step's compiles; vkd3d-shader's errors now come at a kernel's first launch. Programs with `d3d11` load `libvkd3d-shader.so.1` at run time (koicc's rpath). `KOI__ABI_VERSION` 22.
- **`[loop]` on loops and `[branch]` on ifs** (Finding): vkd3d-shader 2.2's tries at unrolling took minutes on big kernels (Wine bug 58622), and it makes ifs selects whose simplification (`fold_conditional_identities`, `evaluate_conditionals_recurse`) walks a chain of them as a tree: 27 ifs in a row compiled in 0.6 s, 36 didn't finish in a minute; with `[branch]`, 0.04 s. To report upstream.
- **Atomics through a function per operation** (Claude): each a switch on the binding alone, not on the binding and the operation.
- **vkd3d-shader without trace messages** (Finding): its traces formatted their arguments even when off. `tools/vkd3d-shader/no-trace-channels.patch` fixes vkd3d 2.2's own no-trace build (its `TRACE_` took the wrong form), built as `vkd3d-shader-2.2-p2`.
- kvg__flatten still compiles in about 70 s, cached after: copy propagation over its size once inlined (2.3 MB of DXBC). koivg's whole D3D11 engine test runs in 94 s from an empty cache, and links in 3 s.

### After M32: the program's Vulkan queue

- **`koiv_context_options.queue`** (Claude, from koivg's request for Unity on Vulkan): Koi submits on the program's queue of the family it gives (an engine's graphics queue, which needn't be the family's first); `VK_NULL_HANDLE` keeps queue 0. `test_vkcontext_device_config` gives it the family's second queue where there are two.

### After M32: views of the program's images

- **Koi's own view of a wrapped image** (User: "Yes, fix it", from koivg's validation error): a `koi_texture_from_koiv` texture passed to a parameter of the other view type (a 1-layer image to a `koi_texture2d_array`, or a layered one to a `koi_texture2d`) gets a view Koi makes of the program's `VkImage`, once, freed by `koi_texture_destroy`; the program's own view is used where its type fits. Before, the program's 2D view went to a 2D-array binding (`VUID-vkCmdDispatch-viewType-07752`). `test_vkcontext_device_config` covers it.

### After M32: the web through another Emscripten

From koivg's requests for Unity's web player (User: "Both: fix, then answer").

- **BC1 on macOS's OpenGL, not Koi's upload** (Finding): on koivg's macOS GL 3.3 core test, a BC1 texture written with `koi_texture_write` sampled as zeros. On Mesa's desktop GL it samples right, both sampled and through texelFetch, from one Koi context or two. koivg read the blocks back with `glGetCompressedTexImage`, and they were the ones written. So the sampling goes wrong on macOS, and koivg is looking into it there (User).
- **Compressed textures through the other kind of parameter** (Finding, koivg): koivg's hybrid shader takes images as a `koi_texture2d_array`, so a 2D BC1 texture was copied into a 2D array by `koigles20__copy_layer0`'s blit. Compressed formats aren't color-renderable, so the blit did nothing, and the copy kept its zeroed blocks (opaque black). It wasn't macOS's driver: Mesa does the same through a 2D array parameter. koivg's fix copies compressed textures block for block, with `glCopyImageSubData` where the context has it (OpenGL 4.3, OpenGL ES 3.2, or a `copy_image` extension, checked by version and extension: `eglGetProcAddress` can give functions a context lacks). Without it, on desktop OpenGL (macOS's 4.1), it reads them back with `glGetCompressedTexImage` and writes them. WebGL 2 and OpenGL ES 3.0 without the extension have neither, and fail with `KOI_ERROR_UNSUPPORTED`. koivg is giving its hybrid shader a 2D slot, so engines' 2D textures need no copy. `test_compressed_sample` now draws every format through a 2D array parameter too.

### After M32: the program's GL state around a frame

- **`koigles20_state_save` and `koigles20_state_restore`** (User: "Yes, add it", from koivg's request for Unity's web player and other engines on GL): around a frame of Koi's work on the program's context, they put back `restore_state`'s list for every texture unit up to 32 (each unit's four bindings and its sampler), with the read framebuffer and renderbuffer bindings and the pack alignment. `koigles20_state` is opaque storage of 1 KiB; restoring one never kept fails. `koigles30_` names too. hostgl checks a frame of generic draws, uploads and reads leaves the program's state as it was.

### After M32: Metal on iOS

- **Koi's Metal runtime compiles for iOS 16** (User: "Apply, check on koi-mac", koivg's patch for its Unity plugin on iOS): `MTLCommandBufferErrorDeviceRemoved` and `MTLCopyAllDevices`/`isLowPower` are macOS's alone (`TARGET_OS_OSX`); the `@available` checks for relaxed math and MSL 3.2 name iOS and tvOS 18 (they read as always on iOS, which iOS 16 and 17 lack); the BC rows of the format table are out of `-Wunguarded-availability-new` (used only where the device has BC). The runtime compiles with no warnings for iOS 16 and 18 and for macOS on koi-mac (it had 2 errors for iOS), and the Metal suites pass there. Not run on an iOS device: none here, and the Simulator's GPU lacks the Metal 3 family.
- **Generated files built by another Emscripten** (Finding): `KOI_HOSTCC=emcc koicc --koi-emit --koi-backends=gles30,cpu` (koicc's Emscripten 7.0.4), built by Emscripten 4.0.20 with `-DKOI_NO_WEBGPU -DKOI_NO_GLES20`, runs in Chrome's WebGL 2 without JSPI: a kernel, a texture upload and a draw. `cpu` is needed, since OpenGL ES's kernels are its code. A kernel with barriers needs `-sASYNCIFY` or `-sJSPI`; without either it threw a JavaScript `ReferenceError`, and now fails with `KOI_ERROR_UNSUPPORTED` naming the flags. Documented in the reference ("Builds without koicc", "OpenGL ES 3.0 shaders").

### After M32: per-call hook params

- **`koi_hook_param` and `koi_hook_params(slot, at)`** (User: "Yes, build it", from koivg's request for ebnen's brushes and filters): hooks declare named float params, read-only, laid out in order as words of the point's buffer slot from the base in its `at` parameter, so each call reads its own. The hook compiler lowers a param read to `koi_hook_load`s of the slot (and `koi_f32_N_make` of them), so every backend and the CPU interpreter run it unchanged; helpers get the base as a hidden last parameter, passed at each call. `koi_hook_param_count`, `koi_hook_param_get` and `koi_hook_param_words` report them with their defaults, needing no context. `koi__hookpoint` gained `param_slot` and `param_at` at its end: generated files from before leave them 0 (no params), so `KOI__ABI_VERSION` stays. `tests/run/hook_params.c` (a kernel reading two blocks through helpers, a draw with two bases, a list mixing hooks with and without params, reflection, the compile errors) passes on the CPU, Vulkan, WebGPU, OpenGL ES 2.0 and 3.0, Direct3D 12 and 11; koicc's errors for a bad slot or base are in `tests/errors/hooks.c`.

### After M32: bitwise operators in hook code

- **`& | ^ ~ << >>` and `&= |= ^= <<= >>=`** (User: "Build; GLES 2.0 emulates", from koivg's request for its tessellation hooks): on `int` and `unsigned` scalars, with C's precedence (`(i & 1) == 0` as in C), `>>` arithmetic on `int` and logical on `unsigned`. The parser turns `~x` into `x ^` all ones and `x op= y` into `x = x op y`, so only the binary operators reach the backends: WGSL (shifting by a `u32`), MSL, GLSL, HLSL, SPIR-V and the CPU interpreter. GLSL ES 1.00 has none, so OpenGL ES 2.0 shaders get float arithmetic: `&`, `|` and `^` bit by bit over 24 bits with the sign as the bits above, shifts as multiplying and flooring by powers of two. That's exact for magnitudes below 2^24, where the shader has highp. `tests/run/hook_bits.c` checks every operator in a `koi_hook_many` list (kernel), in a fragment hook for positive and negative values (ES 2.0's emulation included), and the errors, against the same C. It passes on the CPU, Vulkan, WebGPU, OpenGL ES 2.0 and 3.0 and Direct3D 11 here, in wasm and Chrome, and on Metal on koi-mac. Direct3D 12 wasn't run locally: after a kernel update the NVIDIA driver isn't loaded, and every Direct3D 12 test crashes, hooks or not.

### Done

M32 is built: the runtime and graphics suites pass on Direct3D 11 through DXVK on the RTX 2080 and on lavapipe, in CI; `koid11_` has its raw and high-level layers; Koi draws on the program's device into its wrapped typeless texture, sampling its BC texture, and leaves its state as it was; the triangle built for Vulkan and Direct3D 11 runs on either; generic code and hooks run on Direct3D 11. The Windows port, for Direct3D 12 and 11 together, is a later milestone.
