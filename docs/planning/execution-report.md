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
