# Tests: `cmake --build` builds the test binaries, ctest runs them. Runtime
# tests run on the default adapter (label "gpu"), on the CPU adapter,
# lavapipe (labels "cpu" and "uniform"), and on the CPU runtime (koi_init_host,
# labels "host", "wasm-host", "browser-*-host").
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(RUNNER ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/runner.py)
if(APPLE)
  # The pinned Clang (the device pass and the tests that run it directly)
  # finds the macOS SDK through SDKROOT.
  # Emscripten needs a newer Python than macOS's: emsdk's own.
  execute_process(COMMAND xcrun --show-sdk-path OUTPUT_VARIABLE KOI_MACOS_SDK OUTPUT_STRIP_TRAILING_WHITESPACE)
  file(GLOB KOI_EMSDK_PYTHON "${KOI_EMSDK_DIR}/python/*/bin/python3")
  set(KOI_TEST_ENV SDKROOT=${KOI_MACOS_SDK})
  if(KOI_EMSDK_PYTHON)
    list(GET KOI_EMSDK_PYTHON -1 KOI_EMSDK_PYTHON)
    list(APPEND KOI_TEST_ENV EMSDK_PYTHON=${KOI_EMSDK_PYTHON})
  endif()
  set(RUNNER ${CMAKE_COMMAND} -E env ${KOI_TEST_ENV} ${RUNNER})
endif()
set(BIN ${CMAKE_BINARY_DIR}/bin)
set(WORK ${CMAKE_CURRENT_BINARY_DIR}/work)
set(TINT ${KOI_DAWN_DIR}/bin/tint)
# gpu: default adapter; cpu: lavapipe; uniform: lavapipe with the argument
# block in a uniform buffer instead of immediates. macOS has no lavapipe:
# gpu is Metal, and uniform runs there too.
if(APPLE)
  set(ADAPTERS gpu)
  set(RUN_ADAPTERS gpu uniform)
else()
  set(ADAPTERS gpu cpu)
  set(RUN_ADAPTERS gpu cpu uniform)
endif()

function(koi_adapter_arg var adapter)
  if(adapter STREQUAL "cpu")
    set(${var} --adapter cpu PARENT_SCOPE)
  elseif(adapter STREQUAL "uniform" AND APPLE)
    set(${var} --env KOI_NO_IMMEDIATES=1 PARENT_SCOPE)
  elseif(adapter STREQUAL "uniform")
    set(${var} --adapter cpu --env KOI_NO_IMMEDIATES=1 PARENT_SCOPE)
  else()
    set(${var} "" PARENT_SCOPE)
  endif()
endfunction()

# M27: the basic examples built without WebGPU (--koi-backends lists that
# leave it out: no Dawn headers or library), run on the backend koi_init
# starts. In a Koi built without WebGPU (-DKOI_WEBGPU=OFF) these are the
# suite: everything below needs WebGPU.
if(APPLE)
  set(NOWEBGPU_SETS cpu metal,cpu)
  if(EXISTS "${KOI_ANGLE_DIR}/libGLESv2.dylib")
    list(APPEND NOWEBGPU_SETS gles20,cpu)
    set(ANGLE_ENV --env KOI_ANGLE_DIR=${KOI_ANGLE_DIR})
  endif()
else()
  set(NOWEBGPU_SETS cpu gles20,cpu vulkan,cpu)
endif()
set(NOWEBGPU_EXAMPLES vecadd reduce matmul inplace scan triangle)
list(TRANSFORM NOWEBGPU_EXAMPLES PREPEND ${PROJECT_SOURCE_DIR}/examples/basics/)
list(TRANSFORM NOWEBGPU_EXAMPLES APPEND .c)
# Structs passed by value (stub signatures without WebGPU's).
list(APPEND NOWEBGPU_EXAMPLES ${CMAKE_CURRENT_SOURCE_DIR}/nowebgpu/structargs.c)
foreach(set ${NOWEBGPU_SETS})
  string(REPLACE "," "-" name ${set})
  add_test(NAME nowebgpu.${name}
    COMMAND ${RUNNER} nowebgpu --bin ${BIN} --work ${WORK}/nowebgpu.${name} --koi-backends=${set} ${ANGLE_ENV}
            ${NOWEBGPU_EXAMPLES})
  set_tests_properties(nowebgpu.${name} PROPERTIES LABELS nowebgpu)
endforeach()
if(NOT KOI_WEBGPU)
  return()
endif()

# --koi-webgpu-lib=none: the program links its own WebGPU library (here
# Dawn's, by hand).
if(NOT APPLE)
  add_test(NAME webgpulib.dawn
    COMMAND ${RUNNER} webgpulib --bin ${BIN} --work ${WORK}/webgpulib.dawn --adapter cpu
            --link=${KOI_DAWN_LIB} --link=-lstdc++ ${PROJECT_SOURCE_DIR}/examples/basics/vecadd.c)
  set_tests_properties(webgpulib.dawn PROPERTIES LABELS "example;cpu")
endif()

# Compile errors: the device pass in -verify mode checks each
# expected-error comment in errors/*.c.
file(GLOB ERROR_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/errors/*.c)
foreach(src ${ERROR_TESTS})
  get_filename_component(name ${src} NAME_WE)
  add_test(NAME errors.${name}
    COMMAND ${RUNNER} errors --bin ${BIN} --include ${CMAKE_BINARY_DIR}/include
            --webgpu-include ${KOI_DAWN_DIR}/include ${src})
  set_tests_properties(errors.${name} PROPERTIES LABELS errors)
endforeach()

# Runtime tests: Unity test files in run/ (see include/koitest.h), and the
# examples in examples/basics/ as one test each, built by `cmake --build` into
# a few test binaries per toolchain. A binary's tests share one context, so
# the device is set up once per process (about 0.2 s on a GPU, serialized by
# the driver): "runtime" holds most tests and runs as SHARDS ctest entries
# per adapter, each a slice of the tests; errors and threads make their own
# contexts. Native binaries link with lld; wasm ones (node-jspi,
# node-asyncify, web-jspi, web-asyncify) share their objects, since those
# settings are link-time, and use wasm exceptions for Unity's setjmp: the
# JS-based longjmp cannot cross a JSPI suspension.
set(KOI_UNITY_DIR "${KOI_DEPS_DIR}/unity-2.7.0" CACHE PATH "Unity test framework (tools/fetch-deps.sh unity)")
if(NOT EXISTS "${KOI_UNITY_DIR}/src/unity.c")
  message(FATAL_ERROR "Unity not found in ${KOI_UNITY_DIR}: run tools/fetch-deps.sh unity")
endif()
set(KOICC ${BIN}/koicc)
set(KOI_EMCC ${KOI_EMSDK_DIR}/upstream/emscripten/emcc)
set(TOBJ ${CMAKE_CURRENT_BINARY_DIR}/obj)
set(TBIN ${CMAKE_CURRENT_BINARY_DIR}/bin)
file(MAKE_DIRECTORY ${TOBJ}/native ${TOBJ}/wasm ${TOBJ}/wgpu)
set(SHARDS 4)
set(UNITY_INCLUDES -I${CMAKE_CURRENT_SOURCE_DIR}/include -I${CMAKE_CURRENT_SOURCE_DIR}/unity -I${KOI_UNITY_DIR}/src)
if(EXISTS "${KOI_LLVM_DIR}/bin/ld.lld" AND NOT APPLE) # macOS: Apple's linker
  set(NATIVE_LINK -B${KOI_LLVM_DIR}/bin -fuse-ld=lld)
endif()
set(WASM_FLAGS -sSUPPORT_LONGJMP=wasm -msimd128) # SIMD128: vec.h uses it (M15)
set(TEST_TOOLCHAINS native)
if(KOI_WASM_LIBDIR)
  list(APPEND TEST_TOOLCHAINS node-jspi node-asyncify)
endif()
# wgpu: native, with wgpu-native as the WebGPU library instead of Dawn
# (koicc --koi-webgpu-include, the program linking libwgpu_native.a).
set(KOI_WGPU_NATIVE_DIR "${KOI_DEPS_DIR}/wgpu-native-29.0.1.1" CACHE PATH "wgpu-native release (tools/fetch-deps.sh wgpu)")
set(WGPU_TOOLCHAINS)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND EXISTS "${KOI_WGPU_NATIVE_DIR}/lib/libwgpu_native.a")
  set(WGPU_TOOLCHAINS wgpu)
endif()
set(WGPU_INCLUDE --koi-webgpu-include=${KOI_WGPU_NATIVE_DIR}/include)
# The test binaries have koicc's default backends and OpenGL ES 2.0, which
# is opt-in (M30), so its suites run too.
set(TEST_BACKENDS --koi-backends=default,gles20?)
# Natively, Direct3D 12 too (Linux, M31), where Koi has it: its suites run
# the same binaries.
# And Direct3D 11 (Linux, M32), lenient the same way.
set(TEST_NATIVE_LIST default,gles20?)
if(KOI_D3D12)
  string(APPEND TEST_NATIVE_LIST ",d3d12?")
endif()
if(KOI_D3D11)
  string(APPEND TEST_NATIVE_LIST ",d3d11?")
endif()
set(TEST_BACKENDS_NATIVE --koi-backends=${TEST_NATIVE_LIST})

# koi_test_obj(<out var> <kind> <name> <src> [flags...]): compiles <src> with
# koicc for <kind> (native or wasm) into obj/<kind>/<name>.o.
function(koi_test_obj var kind name src)
  set(obj ${TOBJ}/${kind}/${name}.o)
  if(kind STREQUAL "wasm")
    set(cc ${CMAKE_COMMAND} -E env KOI_HOSTCC=${KOI_EMCC} ${KOICC} ${TEST_BACKENDS} ${WASM_FLAGS})
  elseif(kind STREQUAL "wgpu")
    set(cc ${KOICC} ${TEST_BACKENDS} ${WGPU_INCLUDE})
  else()
    set(cc ${KOICC} ${TEST_BACKENDS_NATIVE})
  endif()
  add_custom_command(OUTPUT ${obj}
    COMMAND ${cc} -std=c11 -O2 ${UNITY_INCLUDES} ${ARGN} -MD -MF ${obj}.d -c ${src} -o ${obj}
    DEPENDS ${src} koicc koi-device ${KOI_HEADER} DEPFILE ${obj}.d
    COMMENT "koicc (${kind}) ${name}" VERBATIM)
  set(${var} ${obj} PARENT_SCOPE)
endfunction()

# koi_test_binary(<name> [OWN_CONTEXT] [TOOLCHAINS tc...] [TESTS src...]
#                [EXAMPLES src...]): the test binary <name> for each toolchain,
# bin/<toolchain>/<name>[.mjs], running the Unity tests in TESTS and the
# programs in EXAMPLES. Its target is tests-<name>.
function(koi_test_binary name)
  cmake_parse_arguments(T "OWN_CONTEXT" "" "TOOLCHAINS;TESTS;EXAMPLES;LINK" ${ARGN})
  set(gen ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/unity/gen_cases.py -o ${TOBJ}/${name}.cases.c)
  if(T_OWN_CONTEXT)
    list(APPEND gen --own-context)
  endif()
  foreach(src ${T_EXAMPLES})
    get_filename_component(n ${src} NAME_WE)
    list(APPEND gen --example ${n}=${src})
  endforeach()
  add_custom_command(OUTPUT ${TOBJ}/${name}.cases.c
    COMMAND ${gen} ${T_TESTS}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/unity/gen_cases.py ${T_TESTS} ${T_EXAMPLES}
    COMMENT "test table for ${name}" VERBATIM)
  set(outputs)
  set(kinds)
  foreach(tc ${T_TOOLCHAINS})
    if(tc STREQUAL "native" OR tc STREQUAL "wgpu")
      list(APPEND kinds ${tc})
    else()
      list(APPEND kinds wasm)
    endif()
  endforeach()
  list(REMOVE_DUPLICATES kinds)
  foreach(kind ${kinds})
    set(objs_${kind})
    foreach(src ${T_TESTS})
      get_filename_component(n ${src} NAME_WE)
      koi_test_obj(obj ${kind} ${n} ${src} -Wall -Werror)
      list(APPEND objs_${kind} ${obj})
    endforeach()
    foreach(src ${T_EXAMPLES})
      get_filename_component(n ${src} NAME_WE)
      koi_test_obj(obj ${kind} example_${n} ${src} -Wall -Werror -Dmain=cwt_example_main_${n}
                  -include ${CMAKE_CURRENT_SOURCE_DIR}/unity/shared_context.h)
      list(APPEND objs_${kind} ${obj})
    endforeach()
    koi_test_obj(obj ${kind} ${name}.cases ${TOBJ}/${name}.cases.c)
    list(APPEND objs_${kind} ${obj} ${TOBJ}/${kind}/unity.o ${TOBJ}/${kind}/runner.o)
  endforeach()
  foreach(tc ${T_TOOLCHAINS})
    if(tc STREQUAL "native")
      set(out ${TBIN}/native/${name})
      set(link ${KOICC} ${TEST_BACKENDS_NATIVE} ${objs_native} ${NATIVE_LINK} ${T_LINK} -lm -o ${out})
      set(deps ${objs_native} ${KOI_HEADER})
    elseif(tc STREQUAL "wgpu")
      set(out ${TBIN}/wgpu/${name})
      set(link ${KOICC} ${TEST_BACKENDS} ${WGPU_INCLUDE} ${objs_wgpu} ${KOI_WGPU_NATIVE_DIR}/lib/libwgpu_native.a ${NATIVE_LINK} ${T_LINK}
               -lm -o ${out})
      set(deps ${objs_wgpu} ${KOI_HEADER})
    else()
      set(out ${TBIN}/${tc}/${name}.mjs)
      # node links at -O1: Binaryen's -O2 passes more than double the link
      # time. Browser builds keep them.
      set(link ${CMAKE_COMMAND} -E env KOI_HOSTCC=${KOI_EMCC} ${KOICC} ${TEST_BACKENDS} ${objs_wasm} ${WASM_FLAGS}
               ${T_LINK} -sEXIT_RUNTIME -sALLOW_MEMORY_GROWTH)
      if(tc MATCHES "^web-")
        list(APPEND link -O2 -sENVIRONMENT=web -sEXPORTED_RUNTIME_METHODS=ENV,FS)
      else()
        list(APPEND link -O1 -sENVIRONMENT=node -sEXPORTED_RUNTIME_METHODS=ENV)
      endif()
      if(tc MATCHES "asyncify$")
        list(APPEND link -sASYNCIFY)
      endif()
      list(APPEND link -o ${out})
      set(deps ${objs_wasm} ${KOI_HEADER} ${KOI_WASM_LIBDIR}/koi_jspi.js)
    endif()
    add_custom_command(OUTPUT ${out}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${TBIN}/${tc}
      COMMAND ${link}
      DEPENDS ${deps} koicc
      COMMENT "link ${tc}/${name}" VERBATIM)
    list(APPEND outputs ${out})
  endforeach()
  add_custom_target(tests-${name} ALL DEPENDS ${outputs})
  add_dependencies(tests-${name} tests-common)
endfunction()

# Unity and the runner main, in every binary: built by their own target, as
# Makefiles must not build one custom command output for two targets.
set(common_objs)
foreach(kind native wasm wgpu)
  if(kind STREQUAL "native" OR (kind STREQUAL "wasm" AND KOI_WASM_LIBDIR) OR (kind STREQUAL "wgpu" AND WGPU_TOOLCHAINS))
    # Unity prints through putchar; flushing after each test keeps the log
    # of a test that crashes.
    koi_test_obj(obj ${kind} unity ${KOI_UNITY_DIR}/src/unity.c -DUNITY_USE_FLUSH_STDOUT)
    list(APPEND common_objs ${obj})
    koi_test_obj(obj ${kind} runner ${CMAKE_CURRENT_SOURCE_DIR}/unity/runner.c -Wall -Werror)
    list(APPEND common_objs ${obj})
  endif()
endforeach()
add_custom_target(tests-common DEPENDS ${common_objs})

file(GLOB RUN_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/run/*.c)
file(GLOB BASIC_EXAMPLES CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/examples/basics/*.c)
list(FILTER RUN_TESTS EXCLUDE REGEX "/(errors|threads)\\.c$")
set(BROWSER_TOOLCHAINS)
option(KOI_BROWSER_TESTS "Run the runtime tests in headless Chrome and Firefox" OFF)
if(KOI_BROWSER_TESTS AND KOI_WASM_LIBDIR)
  set(BROWSER_TOOLCHAINS web-jspi web-asyncify)
endif()
# (The runtime and Direct3D 12 binaries have hooks, KOI_HOOKS; the others don't.)
koi_test_binary(runtime TOOLCHAINS ${TEST_TOOLCHAINS} ${BROWSER_TOOLCHAINS} ${WGPU_TOOLCHAINS} TESTS ${RUN_TESTS}
               EXAMPLES ${BASIC_EXAMPLES} LINK -DKOI_HOOKS)
koi_test_binary(errors OWN_CONTEXT TOOLCHAINS ${TEST_TOOLCHAINS} ${BROWSER_TOOLCHAINS} ${WGPU_TOOLCHAINS}
               TESTS ${CMAKE_CURRENT_SOURCE_DIR}/run/errors.c)
koi_test_binary(threads OWN_CONTEXT TOOLCHAINS native TESTS ${CMAKE_CURRENT_SOURCE_DIR}/run/threads.c)

# Direct3D 12 (Linux, through vkd3d-proton; M31): its own tests (the D3D12
# API), in a binary compiled for d3d12 and cpu only.
file(GLOB D3D12_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/d3d12/*.c)
if(KOI_D3D12 AND D3D12_TESTS)
  set(TEST_BACKENDS_NATIVE --koi-backends=d3d12,cpu)
  koi_test_binary(d3d12 TOOLCHAINS native TESTS ${D3D12_TESTS} LINK -DKOI_HOOKS)
  set(TEST_BACKENDS_NATIVE --koi-backends=${TEST_NATIVE_LIST})
endif()

# Direct3D 11 (Linux, through DXVK; M32): its own tests, in a binary
# compiled for d3d11 and cpu only.
file(GLOB D3D11_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/d3d11/*.c)
if(KOI_D3D11 AND D3D11_TESTS)
  set(TEST_BACKENDS_NATIVE --koi-backends=d3d11,cpu)
  koi_test_binary(d3d11 TOOLCHAINS native TESTS ${D3D11_TESTS} LINK -DKOI_HOOKS)
  set(TEST_BACKENDS_NATIVE --koi-backends=${TEST_NATIVE_LIST})
  # Koi's own D3D11 declarations against DXVK's headers (compiled only).
  add_test(NAME abi.d3d11 COMMAND ${CMAKE_C_COMPILER} -std=gnu11 -fsyntax-only -w -I${PROJECT_SOURCE_DIR}
           -I${KOI_DXVK_DIR}/include/dxvk -I${KOI_VKD3D_SHADER_DIR}/include/vkd3d -DKOI_HOOKS
           ${CMAKE_CURRENT_SOURCE_DIR}/abi/d3d11_abi.c)
endif()

# koi_unity_test(<test> <toolchain> <binary> <labels> <run args...>): runs a
# test binary through runner.py, which validates the WGSL it generated.
function(koi_unity_test test tc binary labels)
  if(tc STREQUAL "native" OR tc STREQUAL "wgpu")
    set(prog ${TBIN}/${tc}/${binary})
  else()
    set(prog ${TBIN}/${tc}/${binary}.mjs)
  endif()
  add_test(NAME ${test}
    COMMAND ${RUNNER} run --bin ${BIN} --tint ${TINT} --work ${WORK}/${test} --program ${prog} --toolchain ${tc} ${ARGN})
  set_tests_properties(${test} PROPERTIES LABELS "${labels}")
endfunction()

# koi_unity_suite(<variant> <toolchain> <shards> <labels> <run args...>):
# run.<i>of<n>.<variant>, the shards of the runtime binary, and
# run.errors.<variant>.
function(koi_unity_suite variant tc shards labels)
  foreach(i RANGE 1 ${shards})
    koi_unity_test(run.${i}of${shards}.${variant} ${tc} runtime "${labels}" ${ARGN} --args "--shard ${i}/${shards}")
  endforeach()
  koi_unity_test(run.errors.${variant} ${tc} errors "${labels}" ${ARGN})
endfunction()

foreach(adapter ${RUN_ADAPTERS})
  koi_adapter_arg(aarg ${adapter})
  koi_unity_suite(${adapter} native ${SHARDS} "run;${adapter}" ${aarg})
  koi_unity_test(run.threads.${adapter} native threads "run;${adapter}" ${aarg})
endforeach()
# The same suite on wgpu-native (GPU and lavapipe), with what it lacks
# excluded (see the execution report, M27).
if(WGPU_TOOLCHAINS)
  # wgpu-native lacks unorm8x4-bgra (test_vformats); on lavapipe it leaves
  # workgroup memory uninitialized (test_atomics; Dawn on lavapipe doesn't).
  foreach(adapter gpu cpu)
    set(exclude test_vformats)
    if(adapter STREQUAL "cpu")
      set(exclude test_vformats,test_atomics)
    endif()
    koi_adapter_arg(aarg ${adapter})
    koi_unity_suite(wgpu-${adapter} wgpu ${SHARDS} "run;wgpu" ${aarg} --env KOI_TEST_EXCLUDE=${exclude})
  endforeach()
endif()

# koi_host_suite(<variant> <toolchain> <shards> <labels> <run args...>): the
# runtime binary's shards on CPU-runtime contexts (KOI_ADAPTER=host),
# without the tests that need graphics or a WebGPU device.
set(HOST_ENV --env KOI_ADAPTER=host
    --env KOI_TEST_EXCLUDE=test_graphics,test_textures,test_example_triangle,test_example_cube,test_vformats)
function(koi_host_suite variant tc shards labels)
  foreach(i RANGE 1 ${shards})
    koi_unity_test(run.${i}of${shards}.${variant} ${tc} runtime "${labels}" ${ARGN} ${HOST_ENV}
                  --args "--shard ${i}/${shards}")
  endforeach()
endfunction()
koi_host_suite(host native ${SHARDS} "run;host")
koi_unity_test(run.threads.host native threads "run;host" --env KOI_ADAPTER=host)

# Vulkan (Linux): the runtime binary's shards and the threads test on each
# adapter with KOI_BACKEND=vulkan, without the koiw_ graphics and texture
# tests (Vulkan's own are tests/run/vkgraphics.c).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(VULKAN_ENV --env KOI_BACKEND=vulkan
      --env KOI_TEST_EXCLUDE=test_graphics,test_textures,test_example_triangle_raw,test_vformats)
  foreach(adapter ${RUN_ADAPTERS})
    if(NOT adapter MATCHES "^(gpu|cpu)$")
      continue()
    endif()
    koi_adapter_arg(aarg ${adapter})
    foreach(i RANGE 1 ${SHARDS})
      koi_unity_test(run.${i}of${SHARDS}.vulkan-${adapter} native runtime "run;vulkan" ${aarg} ${VULKAN_ENV}
                    --args "--shard ${i}/${SHARDS}")
    endforeach()
    koi_unity_test(run.threads.vulkan-${adapter} native threads "run;vulkan" ${aarg} --env KOI_BACKEND=vulkan)
  endforeach()
endif()

# OpenGL ES 2.0 (Linux, headless EGL): the runtime binary's shards and the
# threads test with KOI_BACKEND=gles20 (kernels on the CPU; the OpenGL ES
# 2.0 API's graphics are tests/run/glesgraphics.c), on the GPU's EGL device
# and on Mesa's software one (llvmpipe), without the koiw_ graphics and
# texture tests.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(GLES20_ENV --env KOI_BACKEND=gles20
      --env KOI_TEST_EXCLUDE=test_graphics,test_textures,test_example_triangle_raw,test_vformats)
  foreach(adapter ${RUN_ADAPTERS})
    if(NOT adapter MATCHES "^(gpu|cpu)$")
      continue()
    endif()
    koi_adapter_arg(aarg ${adapter})
    foreach(i RANGE 1 ${SHARDS})
      koi_unity_test(run.${i}of${SHARDS}.gles20-${adapter} native runtime "run;gles20" ${aarg} ${GLES20_ENV}
                    --args "--shard ${i}/${SHARDS}")
    endforeach()
    koi_unity_test(run.threads.gles20-${adapter} native threads "run;gles20" ${aarg} --env KOI_BACKEND=gles20)
  endforeach()
endif()

# Direct3D 12 on each adapter: the RTX 2080, lavapipe (which vkd3d-proton
# gives shader model 6.0: I31.1), and staged memory.
# Direct3D 11 on each adapter: the RTX 2080 and lavapipe, through DXVK.
if(KOI_D3D11 AND D3D11_TESTS)
  koi_unity_test(run.d3d11.gpu native d3d11 "run;d3d11" --env KOI_BACKEND=d3d11)
  koi_unity_test(run.d3d11.cpu native d3d11 "run;d3d11" --adapter cpu --env KOI_BACKEND=d3d11)
  # The runtime binary's shards and the threads test, without textures and
  # draws (M32's third pull request) and hooks (its fourth).
  set(D3D11_ENV --env KOI_BACKEND=d3d11
      --env KOI_TEST_EXCLUDE=test_graphics,test_textures,test_example_triangle_raw,test_vformats)
  foreach(adapter gpu cpu)
    set(aenv)
    if(adapter STREQUAL "cpu")
      set(aenv --adapter cpu)
    endif()
    foreach(i RANGE 1 ${SHARDS})
      koi_unity_test(run.${i}of${SHARDS}.d3d11-${adapter} native runtime "run;d3d11" ${aenv} ${D3D11_ENV}
                    --args "--shard ${i}/${SHARDS}")
    endforeach()
    koi_unity_test(run.threads.d3d11-${adapter} native threads "run;d3d11" ${aenv} --env KOI_BACKEND=d3d11)
  endforeach()
endif()

if(KOI_D3D12 AND D3D12_TESTS)
  koi_unity_test(run.d3d12.gpu native d3d12 "run;d3d12" --env KOI_BACKEND=d3d12)
  koi_unity_test(run.d3d12.cpu native d3d12 "run;d3d12" --adapter cpu --env KOI_BACKEND=d3d12
                 --env KOI_D3D12_SHADER_MODEL=6.6)
  koi_unity_test(run.d3d12.cpu-copy native d3d12 "run;d3d12" --adapter cpu --env KOI_BACKEND=d3d12
                 --env KOI_D3D12_SHADER_MODEL=6.6 --env KOI_MEMORY=copy)
  # The runtime binary's shards and the threads test, without WebGPU's own
  # graphics tests (as on Vulkan).
  set(D3D12_ENV --env KOI_BACKEND=d3d12
      --env KOI_TEST_EXCLUDE=test_graphics,test_textures,test_example_triangle_raw,test_vformats)
  foreach(adapter gpu cpu)
    set(aenv)
    if(adapter STREQUAL "cpu")
      set(aenv --adapter cpu --env KOI_D3D12_SHADER_MODEL=6.6)
    endif()
    foreach(i RANGE 1 ${SHARDS})
      koi_unity_test(run.${i}of${SHARDS}.d3d12-${adapter} native runtime "run;d3d12" ${aenv} ${D3D12_ENV}
                    --args "--shard ${i}/${SHARDS}")
    endforeach()
    koi_unity_test(run.threads.d3d12-${adapter} native threads "run;d3d12" ${aenv} --env KOI_BACKEND=d3d12)
  endforeach()
endif()

# OpenGL ES 3.0 (Linux, headless EGL): the same, with KOI_BACKEND=gles30
# (GLSL ES 3.00 shaders; the OpenGL ES 3.0 API's graphics are
# tests/run/glesgraphics.c too).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(GLES30_ENV --env KOI_BACKEND=gles30
      --env KOI_TEST_EXCLUDE=test_graphics,test_textures,test_example_triangle_raw,test_vformats)
  foreach(adapter ${RUN_ADAPTERS})
    if(NOT adapter MATCHES "^(gpu|cpu)$")
      continue()
    endif()
    koi_adapter_arg(aarg ${adapter})
    foreach(i RANGE 1 ${SHARDS})
      koi_unity_test(run.${i}of${SHARDS}.gles30-${adapter} native runtime "run;gles30" ${aarg} ${GLES30_ENV}
                    --args "--shard ${i}/${SHARDS}")
    endforeach()
    koi_unity_test(run.threads.gles30-${adapter} native threads "run;gles30" ${aarg} --env KOI_BACKEND=gles30)
  endforeach()
endif()

# Koi in a program's own desktop OpenGL 3.3 core context (M30): Mesa's EGL,
# surfaceless, llvmpipe.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_test(NAME driver.hostgl COMMAND ${RUNNER} hostgl --bin ${BIN} --work ${WORK}/hostgl
           ${PROJECT_SOURCE_DIR}/tests/hostgl/hostgl.c)
  set_tests_properties(driver.hostgl PROPERTIES LABELS "driver;gles30")
endif()

# Metal (macOS): the runtime binary's shards and the threads
# tests with KOI_BACKEND=metal, without the koiw_ graphics and texture tests
# and those for Vulkan's own features. Run by hand on a Mac (no Mac CI
# runner yet).
if(APPLE)
  set(METAL_ENV --env KOI_BACKEND=metal
      --env KOI_TEST_EXCLUDE=test_graphics,test_textures,test_example_triangle_raw,test_vformats)
  foreach(i RANGE 1 ${SHARDS})
    koi_unity_test(run.${i}of${SHARDS}.metal native runtime "run;metal" ${METAL_ENV} --args "--shard ${i}/${SHARDS}")
  endforeach()
  koi_unity_test(run.threads.metal native threads "run;metal" --env KOI_BACKEND=metal)
endif()

# Vulkan on macOS: MoltenVK, through the Vulkan loader where Homebrew or the
# Vulkan SDK installs it. The same shards and threads test as on Linux.
if(APPLE)
  find_file(KOI_MACOS_VULKAN_LOADER libvulkan.1.dylib PATHS /opt/homebrew/lib /usr/local/lib NO_DEFAULT_PATH)
endif()
if(APPLE AND KOI_MACOS_VULKAN_LOADER)
  set(MOLTENVK_ENV --env KOI_BACKEND=vulkan
      --env KOI_TEST_EXCLUDE=test_graphics,test_textures,test_example_triangle_raw,test_vformats)
  foreach(i RANGE 1 ${SHARDS})
    koi_unity_test(run.${i}of${SHARDS}.vulkan-moltenvk native runtime "run;vulkan" ${MOLTENVK_ENV}
                  --args "--shard ${i}/${SHARDS}")
  endforeach()
  koi_unity_test(run.threads.vulkan-moltenvk native threads "run;vulkan" --env KOI_BACKEND=vulkan)
  koi_unity_test(run.errors.vulkan-moltenvk native errors "run;vulkan" --env KOI_BACKEND=vulkan)
endif()

# OpenGL ES 2.0 on macOS: ANGLE (on Metal) from tools/fetch-deps.sh angle.
set(KOI_ANGLE_DIR "${KOI_DEPS_DIR}/angle-151.0.7922.138" CACHE PATH "ANGLE's libEGL and libGLESv2 (macOS)")
if(APPLE AND EXISTS "${KOI_ANGLE_DIR}/libGLESv2.dylib")
  set(ANGLE_ENV --env KOI_ANGLE_DIR=${KOI_ANGLE_DIR})
  foreach(i RANGE 1 ${SHARDS})
    koi_unity_test(run.${i}of${SHARDS}.gles20-angle native runtime "run;gles20" ${ANGLE_ENV} --env KOI_BACKEND=gles20
                  --env KOI_TEST_EXCLUDE=test_graphics,test_textures,test_example_triangle_raw,test_vformats
                  --args "--shard ${i}/${SHARDS}")
  endforeach()
  koi_unity_test(run.threads.gles20-angle native threads "run;gles20" --env KOI_BACKEND=gles20 ${ANGLE_ENV})
  foreach(i RANGE 1 ${SHARDS}) # (OpenGL ES 3.0 on ANGLE too)
    koi_unity_test(run.${i}of${SHARDS}.gles30-angle native runtime "run;gles30" ${ANGLE_ENV} --env KOI_BACKEND=gles30
                  --env KOI_TEST_EXCLUDE=test_graphics,test_textures,test_example_triangle_raw,test_vformats
                  --args "--shard ${i}/${SHARDS}")
  endforeach()
endif()

# Argument blocks in a storage buffer, as on devices without immediates or
# uniform_buffer_standard_layout (Firefox).
koi_adapter_arg(storage_adapter uniform) # lavapipe, or Metal on macOS
koi_unity_test(run.storage-args native runtime "run;uniform" ${storage_adapter}
              --env KOI_NO_STD_UNIFORM=1 --args "--filter test_structs,test_pointers,test_uniformity")

# The memory tiers other than each adapter's own: wrap on the RTX 2080
# (which has HostMappedPointer) and map on lavapipe; on the Mac, whose GPU
# chooses wrap, copy and map.
if(APPLE)
  koi_unity_suite(mem-copy native ${SHARDS} "run;memory" --env KOI_MEMORY=copy)
  koi_unity_suite(mem-map native ${SHARDS} "run;memory" --env KOI_MEMORY=map)
else()
  koi_unity_suite(mem-wrap native ${SHARDS} "run;memory" --env KOI_MEMORY=wrap)
  koi_unity_suite(mem-map native ${SHARDS} "run;memory" --adapter cpu --env KOI_MEMORY=map)
endif()
# KOI_VALIDATE reports a launch on memory acquired with koi_host_acquire.
koi_unity_test(run.host-access-validate native runtime "run;gpu" --env KOI_VALIDATE=1
              --args "--filter test_host_access")

# A device without subgroups: kernels that use them are reported unsupported.
koi_unity_test(run.no-subgroups native runtime "run;gpu" --env KOI_NO_SUBGROUPS=1 --args "--filter test_subgroups")

# KOI_DEBUG_LABELS=1: every command labelled, on each backend (tests/run/debug.c,
# and the draws and textures).
set(DEBUG_FILTER --env KOI_DEBUG_LABELS=1 --args "--filter test_debug,test_gdraw,test_saxpy")
foreach(adapter ${RUN_ADAPTERS})
  koi_adapter_arg(aarg ${adapter})
  koi_unity_test(run.debug-labels.${adapter} native runtime "run;${adapter}" ${aarg} ${DEBUG_FILTER})
endforeach()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  koi_unity_test(run.debug-labels.vulkan-cpu native runtime "run;vulkan" --adapter cpu --env KOI_BACKEND=vulkan
                ${DEBUG_FILTER})
  koi_unity_test(run.debug-labels.gles20-cpu native runtime "run;gles20" --adapter cpu --env KOI_BACKEND=gles20
                ${DEBUG_FILTER})
  koi_unity_test(run.debug-labels.gles30-cpu native runtime "run;gles30" --adapter cpu --env KOI_BACKEND=gles30
                ${DEBUG_FILTER})
endif()
if(APPLE)
  # (MallocScribble: allocations start as garbage, so the renamed MSL's
  # end shows if it isn't terminated)
  koi_unity_test(run.debug-labels.metal native runtime "run;metal" --env KOI_BACKEND=metal --env MallocScribble=1
                ${DEBUG_FILTER})
endif()

# wasm: the runtime tests in node with Dawn's `webgpu` package. wasm: JSPI
# on the default adapter; wasm-cpu: JSPI on lavapipe; wasm-asyncify:
# Asyncify on lavapipe. No threads on wasm.
set(KOI_NODE_MODULES "${KOI_DEPS_DIR}/node-webgpu/node_modules" CACHE PATH "node_modules with the webgpu package")
if(KOI_WASM_LIBDIR AND EXISTS "${KOI_NODE_MODULES}/webgpu")
  set(NODE_ARGS --emsdk ${KOI_EMSDK_DIR} --node-modules ${KOI_NODE_MODULES})
  koi_unity_suite(wasm node-jspi ${SHARDS} "run;wasm;wasm" ${NODE_ARGS})
  koi_unity_suite(wasm-cpu node-jspi ${SHARDS} "run;wasm;wasm-cpu" ${NODE_ARGS} --adapter cpu)
  koi_unity_suite(wasm-asyncify node-asyncify ${SHARDS} "run;wasm;wasm-asyncify" ${NODE_ARGS} --adapter cpu)
  koi_host_suite(wasm-host node-jspi ${SHARDS} "run;wasm;wasm-host" ${NODE_ARGS})
  koi_host_suite(wasm-host-asyncify node-asyncify ${SHARDS} "run;wasm;wasm-host" ${NODE_ARGS})
  # wasm-only programs: tests/wasm/*.c, JSPI only, each its own program.
  file(GLOB WASM_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/wasm/*.c)
  foreach(src ${WASM_TESTS})
    get_filename_component(name ${src} NAME_WE)
    set(out ${TBIN}/node-jspi/${name}.mjs)
    add_custom_command(OUTPUT ${out}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${TBIN}/node-jspi
      COMMAND ${CMAKE_COMMAND} -E env KOI_HOSTCC=${KOI_EMCC} ${KOICC} -std=c11 -O2 -Wall -Werror ${src}
              -O1 -sEXIT_RUNTIME -sALLOW_MEMORY_GROWTH -sENVIRONMENT=node -sEXPORTED_RUNTIME_METHODS=ENV -o ${out}
      DEPENDS ${src} koicc koi-device ${KOI_HEADER} ${KOI_WASM_LIBDIR}/koi_jspi.js
      COMMENT "koicc (node-jspi) ${name}" VERBATIM)
    add_custom_target(tests-wasm-${name} ALL DEPENDS ${out})
    koi_unity_test(wasm.${name}.cpu node-jspi ${name} "wasm;wasm-cpu" ${NODE_ARGS} --adapter cpu ${src})
    set_tests_properties(wasm.${name}.cpu PROPERTIES TIMEOUT 120)
  endforeach()
endif()

# browser: the runtime tests in real browsers on their WebGPU, through
# tests/browser/harness.html: label browser-chrome (JSPI), browser-firefox
# (JSPI) and browser-chrome-asyncify. Off by default; CI turns them on for
# pull requests labeled gfx. Browsers come from tools/fetch-deps.sh browsers.
set(KOI_CHROME "${KOI_DEPS_DIR}/chrome-stable/opt/google/chrome/chrome" CACHE FILEPATH "Chrome binary for browser tests")
set(KOI_FIREFOX "${KOI_DEPS_DIR}/firefox-stable/firefox" CACHE FILEPATH "Firefox binary for browser tests")
if(BROWSER_TOOLCHAINS)
  set(BROWSER_SHARDS 3)
  koi_unity_suite(browser-chrome web-jspi ${BROWSER_SHARDS} "run;browser;browser-chrome"
                 --browser chrome --browser-bin ${KOI_CHROME})
  # Firefox: more shards, since it reports finished GPU work 100 ms at a
  # time (about 70 s of the suite's waits); they start first (COST below).
  koi_unity_suite(browser-firefox web-jspi 4 "run;browser;browser-firefox"
                 --browser firefox --browser-bin ${KOI_FIREFOX})
  koi_unity_suite(browser-chrome-asyncify web-asyncify ${BROWSER_SHARDS} "run;browser;browser-chrome-asyncify"
                 --browser chrome --browser-bin ${KOI_CHROME})
  koi_host_suite(browser-chrome-host web-jspi 1 "run;browser;browser-chrome-host"
                --browser chrome --browser-bin ${KOI_CHROME})
  koi_host_suite(browser-firefox-host web-jspi 1 "run;browser;browser-firefox-host"
                --browser firefox --browser-bin ${KOI_FIREFOX})
  koi_host_suite(browser-chrome-asyncify-host web-asyncify 1 "run;browser;browser-chrome-asyncify-host"
                --browser chrome --browser-bin ${KOI_CHROME})
  # OpenGL ES 2.0 contexts are WebGL 1 in browsers: the one strict OpenGL
  # ES 2.0 (GLSL ES 1.00) implementation CI has. Chrome only: headless
  # Firefox on Linux has no WebGL without a display server (I25.1).
  koi_unity_test(run.gles20.browser-chrome web-jspi runtime "run;browser;browser-chrome;gles20"
                --browser chrome --browser-bin ${KOI_CHROME} --env KOI_BACKEND=gles20
                --args "--filter test_glesgraphics,test_gtextures,test_gdraw,test_saxpy,test_compressed")
  # OpenGL ES 3.0 contexts are WebGL 2 (Chrome only, likewise).
  koi_unity_test(run.gles30.browser-chrome web-jspi runtime "run;browser;browser-chrome;gles30"
                --browser chrome --browser-bin ${KOI_CHROME} --env KOI_BACKEND=gles30
                --args "--filter test_glesgraphics,test_gtextures,test_gdraw,test_saxpy,test_hooks,test_example_words,test_compressed")
endif()

# No pre-M19 project name or prefix is left outside the history documents.
add_test(NAME names COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/check-names.py ${PROJECT_SOURCE_DIR})
set_tests_properties(names PROPERTIES LABELS driver)

# Driver compatibility.
koi_adapter_arg(driver_adapter cpu) # lavapipe; macOS: the default adapter (Metal)
if(APPLE)
  set(driver_adapter "")
endif()
add_test(NAME driver.cc_compat COMMAND ${RUNNER} driver --bin ${BIN} --work ${WORK}/driver ${driver_adapter})
set_tests_properties(driver.cc_compat PROPERTIES LABELS driver)
# koi.h as a single header (M16): strict user code, a warning-free
# implementation (native and wasm), and a double include.
set(header_emsdk)
if(KOI_WASM_LIBDIR)
  set(header_emsdk --emsdk ${KOI_EMSDK_DIR})
endif()
add_test(NAME driver.header COMMAND ${RUNNER} header --work ${WORK}/header --include ${PROJECT_SOURCE_DIR}
         --webgpu-include ${KOI_DAWN_DIR}/include --llvm ${KOI_LLVM_DIR} ${header_emsdk})
set_tests_properties(driver.header PROPERTIES LABELS driver)
# Generated files hold every backend's code, Vulkan's SPIR-V included, on
# Linux and macOS alike.
set(emit_vk)
if(KOI_VULKAN_HEADERS_DIR)
  set(emit_vk --vulkan-include ${KOI_VULKAN_HEADERS_DIR}/include)
endif()
add_test(NAME driver.emit-backends COMMAND ${RUNNER} emit-backends --bin ${BIN} --work ${WORK}/emit-backends
         --include ${PROJECT_SOURCE_DIR} --llvm ${KOI_LLVM_DIR} ${emit_vk})
set_tests_properties(driver.emit-backends PROPERTIES LABELS driver)
# Generated files (M28): koicc --koi-emit's, built by gcc and Clang alone.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_test(NAME driver.emit COMMAND ${RUNNER} emit --bin ${BIN} --work ${WORK}/emit --include ${PROJECT_SOURCE_DIR}
           --vulkan-include ${KOI_VULKAN_HEADERS_DIR}/include --llvm ${KOI_LLVM_DIR} --adapter cpu ${header_emsdk})
  set_tests_properties(driver.emit PROPERTIES LABELS "driver;cpu")
  # Libraries generated separately, sharing one runtime and context.
  add_test(NAME driver.libs COMMAND ${RUNNER} libs --bin ${BIN} --work ${WORK}/libs --include ${PROJECT_SOURCE_DIR}
           --vulkan-include ${KOI_VULKAN_HEADERS_DIR}/include --llvm ${KOI_LLVM_DIR} --adapter cpu)
  set_tests_properties(driver.libs PROPERTIES LABELS "driver;cpu")
  # M28's done check: a CMake project that ships a library's generated files
  # (koi_generate), built by its author with koicc and by consumers without.
  set(ship_webgpu "")
  if(KOI_WEBGPU)
    set(ship_webgpu --webgpu-include ${KOI_DAWN_DIR}/include --link=${KOI_DAWN_LIB} --link=stdc++)
  endif()
  add_test(NAME driver.ship COMMAND ${RUNNER} ship --bin ${BIN} --work ${WORK}/ship --include ${PROJECT_SOURCE_DIR}
           --vulkan-include ${KOI_VULKAN_HEADERS_DIR}/include --adapter cpu ${ship_webgpu})
  set_tests_properties(driver.ship PROPERTIES LABELS "driver;cpu")
endif()
# Checks across files when koicc links (M13), native and wasm.
add_test(NAME driver.linkcheck COMMAND ${RUNNER} linkcheck --bin ${BIN} --work ${WORK}/linkcheck)
set_tests_properties(driver.linkcheck PROPERTIES LABELS driver)
if(KOI_WASM_LIBDIR)
  add_test(NAME driver.linkcheck.wasm COMMAND ${RUNNER} linkcheck --bin ${BIN} --work ${WORK}/linkcheck.wasm
           --emsdk ${KOI_EMSDK_DIR})
  set_tests_properties(driver.linkcheck.wasm PROPERTIES LABELS driver)
endif()

# vec.h with SIMD against plain C, bit for bit (M15): x86 (SSE2, SSE4.1,
# AVX2 builds; gcc), AArch64 under qemu-user (tools/fetch-deps.sh arm64) or
# natively on Apple Silicon, and wasm SIMD128 in node.
set(KOI_ARM64_DIR "${KOI_DEPS_DIR}/arm64-cross" CACHE PATH "qemu-user and AArch64 sysroot (tools/fetch-deps.sh arm64)")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
  set(SIMD_VARIANTS neon neon-fp16)
else()
  set(SIMD_VARIANTS sse2 sse41)
endif()
if(EXISTS /proc/cpuinfo)
  file(READ /proc/cpuinfo CPUINFO)
  if(CPUINFO MATCHES " avx2 ")
    list(APPEND SIMD_VARIANTS avx2)
  endif()
endif()
if(NOT APPLE) # macOS's gcc is Apple Clang
  find_program(KOI_GCC gcc)
endif()
if(KOI_GCC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
  list(APPEND SIMD_VARIANTS gcc)
endif()
if(KOI_GCC AND CPUINFO MATCHES " avx2 ")
  list(APPEND SIMD_VARIANTS gcc-v3) # F16C half vectors with gcc
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
elseif(EXISTS "${KOI_ARM64_DIR}/.complete")
  list(APPEND SIMD_VARIANTS neon neon-fp16)
else()
  message(STATUS "AArch64 SIMD test skipped: run tools/fetch-deps.sh arm64")
endif()
if(KOI_WASM_LIBDIR)
  list(APPEND SIMD_VARIANTS wasm)
endif()
foreach(v ${SIMD_VARIANTS})
  add_test(NAME simd.${v} COMMAND ${RUNNER} simd --variant ${v} --work ${WORK}/simd.${v}
           --include ${PROJECT_SOURCE_DIR} --webgpu-include ${KOI_DAWN_DIR}/include --llvm ${KOI_LLVM_DIR}
           --arm64 ${KOI_ARM64_DIR}
           --emsdk ${KOI_EMSDK_DIR})
  set_tests_properties(simd.${v} PROPERTIES LABELS simd)
endforeach()

# Examples built with `make CC=koicc`.
foreach(example multifile)
  foreach(adapter ${ADAPTERS})
    koi_adapter_arg(aarg ${adapter})
    add_test(NAME example.${example}.${adapter}
      COMMAND ${RUNNER} example --bin ${BIN} --work ${WORK}/example.${example}.${adapter} ${aarg}
              ${PROJECT_SOURCE_DIR}/examples/${example})
    set_tests_properties(example.${example}.${adapter} PROPERTIES LABELS "example;${adapter}")
  endforeach()
endforeach()
# M26's done check: the triangle example, built with koicc's defaults, on
# each backend by KOI_BACKEND alone (on macOS, with ANGLE for OpenGL ES 2.0).
if(APPLE AND EXISTS "${KOI_ANGLE_DIR}/libGLESv2.dylib")
  add_test(NAME example.backends.gpu
    COMMAND ${RUNNER} backends --bin ${BIN} --work ${WORK}/example.backends.gpu ${ANGLE_ENV}
            ${PROJECT_SOURCE_DIR}/examples/basics/triangle.c)
  set_tests_properties(example.backends.gpu PROPERTIES LABELS "example;gpu")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  foreach(adapter ${RUN_ADAPTERS})
    if(NOT adapter MATCHES "^(gpu|cpu)$")
      continue()
    endif()
    koi_adapter_arg(aarg ${adapter})
    # (and M31's and M32's: built for Vulkan and Direct3D 12 and 11 too, it
    # runs on each)
    set(d3d12arg)
    if(KOI_D3D12 AND KOI_D3D11)
      set(d3d12arg --koi-backends=default,d3d12,d3d11)
    elseif(KOI_D3D12)
      set(d3d12arg --koi-backends=default,d3d12)
    elseif(KOI_D3D11)
      set(d3d12arg --koi-backends=default,d3d11)
    endif()
    add_test(NAME example.backends.${adapter}
      COMMAND ${RUNNER} backends --bin ${BIN} --work ${WORK}/example.backends.${adapter} ${aarg} ${d3d12arg}
              ${PROJECT_SOURCE_DIR}/examples/basics/triangle.c)
    set_tests_properties(example.backends.${adapter} PROPERTIES LABELS "example;${adapter}")
    # M30's done check: words.c draws the same on Vulkan, WebGPU and OpenGL
    # ES 3.0, and OpenGL ES 2.0 says why it can't.
    add_test(NAME example.words.${adapter}
      COMMAND ${RUNNER} words --bin ${BIN} --work ${WORK}/example.words.${adapter} ${aarg}
              ${PROJECT_SOURCE_DIR}/examples/basics/words.c)
    set_tests_properties(example.words.${adapter} PROPERTIES LABELS "example;${adapter};gles30")
  endforeach()
endif()
# Each backend's own API: examples/<backend>, built with its Makefile and
# run headless (`make run`) on the platforms that have the backend. The
# OpenGL ES 2.0 one is offscreen.c everywhere and, on Linux, window.c drawn
# to a pbuffer; on macOS it needs ANGLE.
set(BACKEND_EXAMPLES cpu webgpu)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  list(APPEND BACKEND_EXAMPLES vulkan gles)
  if(KOI_D3D12)
    list(APPEND BACKEND_EXAMPLES d3d12)
  endif()
  if(KOI_D3D11)
    list(APPEND BACKEND_EXAMPLES d3d11)
  endif()
elseif(APPLE)
  list(APPEND BACKEND_EXAMPLES metal)
  if(EXISTS "${KOI_ANGLE_DIR}/libGLESv2.dylib")
    list(APPEND BACKEND_EXAMPLES gles)
  endif()
endif()
foreach(example ${BACKEND_EXAMPLES})
  set(label ${example})
  if(example STREQUAL "gles")
    set(label gles20)
  endif()
  add_test(NAME example.${example}
    COMMAND ${RUNNER} example --bin ${BIN} --work ${WORK}/example.${example} ${ANGLE_ENV} --env KOI_BACKEND=
            ${PROJECT_SOURCE_DIR}/examples/${example})
  set_tests_properties(example.${example} PROPERTIES LABELS "example;${label}")
endforeach()

# The plugin form of koi-device, loaded into a distribution Clang 21.
find_program(KOI_SYSTEM_CLANG21 NAMES clang-21)
if(KOI_BUILD_PLUGIN AND KOI_SYSTEM_CLANG21)
  add_test(NAME plugin.vecadd
    COMMAND ${RUNNER} run --bin ${BIN} --tint ${TINT} --work ${WORK}/plugin.vecadd --adapter cpu
            --plugin-clang ${KOI_SYSTEM_CLANG21} ${PROJECT_SOURCE_DIR}/examples/basics/vecadd.c)
  set_tests_properties(plugin.vecadd PROPERTIES LABELS plugin)
endif()

# Default per-test timeout so a hang fails CI instead of blocking it.
get_property(all_tests DIRECTORY PROPERTY TESTS)
# Rough run times (seconds, CI under load) of the longest tests: ctest
# starts the costliest first. Without them a fresh build directory (CI's)
# has no CTestCostData and starts tests in the order above, the long ones
# last, which decide when the suite ends.
foreach(t ${all_tests})
  if(t MATCHES "browser-firefox")
    set_tests_properties(${t} PROPERTIES COST 40)
  elseif(t MATCHES "^driver\\.ship$")
    set_tests_properties(${t} PROPERTIES COST 30)
  elseif(t MATCHES "^(simd|driver)\\.")
    set_tests_properties(${t} PROPERTIES COST 15)
  elseif(t MATCHES "^(nowebgpu|webgpulib|example)\\.|wasm-host|^run\\.threads\\.")
    set_tests_properties(${t} PROPERTIES COST 8)
  endif()
endforeach()
foreach(t ${all_tests})
  get_test_property(${t} TIMEOUT tmo)
  if(NOT tmo)
    set_tests_properties(${t} PROPERTIES TIMEOUT 300)
  endif()
endforeach()

# Editor support only, never built: gives the tests and examples entries in
# compile_commands.json (CMAKE_EXPORT_COMPILE_COMMANDS), with the include
# paths their real builds (through koicc) use, so clangd resolves them.
file(GLOB KOI_EDITOR_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/run/*.c
     ${CMAKE_CURRENT_SOURCE_DIR}/errors/*.c ${CMAKE_CURRENT_SOURCE_DIR}/simd/*.c ${CMAKE_CURRENT_SOURCE_DIR}/bench/*.c
     ${CMAKE_CURRENT_SOURCE_DIR}/stress/*.c ${PROJECT_SOURCE_DIR}/examples/*/*.c)
add_library(koi-editor OBJECT EXCLUDE_FROM_ALL ${KOI_EDITOR_SOURCES})
target_include_directories(koi-editor PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include
                           ${KOI_UNITY_DIR}/src ${KOI_DAWN_DIR}/include)
