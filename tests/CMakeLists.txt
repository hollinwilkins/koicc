# Tests, run with ctest. Runtime tests run twice: on the default adapter
# (label "gpu") and on the CPU adapter, lavapipe (label "cpu").
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(RUNNER ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/runner.py)
set(BIN ${CMAKE_BINARY_DIR}/bin)
set(WORK ${CMAKE_CURRENT_BINARY_DIR}/work)
set(TINT ${CWUA_DAWN_DIR}/bin/tint)
# gpu: default adapter; cpu: lavapipe; uniform: lavapipe with the argument
# block in a uniform buffer instead of immediates.
set(ADAPTERS gpu cpu)
set(RUN_ADAPTERS gpu cpu uniform)

function(cw_adapter_arg var adapter)
  if(adapter STREQUAL "cpu")
    set(${var} --adapter cpu PARENT_SCOPE)
  elseif(adapter STREQUAL "uniform")
    set(${var} --adapter cpu --env CWUA_NO_IMMEDIATES=1 PARENT_SCOPE)
  else()
    set(${var} "" PARENT_SCOPE)
  endif()
endfunction()

# Diagnostics: the device pass in -verify mode.
file(GLOB DIAG_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/diag/*.c)
foreach(src ${DIAG_TESTS})
  get_filename_component(name ${src} NAME_WE)
  add_test(NAME diag.${name}
    COMMAND ${RUNNER} diag --bin ${BIN} --include ${PROJECT_SOURCE_DIR}/include
            --webgpu-include ${CWUA_DAWN_DIR}/include ${src})
  set_tests_properties(diag.${name} PROPERTIES LABELS diag)
endforeach()

# Runtime programs: each file in run/ (and samples/basics/) is one program.
# It is built once per toolchain by a build.* test, a CTest fixture, and the
# run tests for each adapter reuse that build. Native programs link with lld.
if(EXISTS "${CWUA_LLVM_DIR}/bin/ld.lld")
  set(LLD_ARG --lld-dir ${CWUA_LLVM_DIR}/bin)
endif()

# cw_run_test(<kind> <src> <toolchain> <variant> <labels> <run args...>):
# test <kind>.<name>.<variant> running the <toolchain> build of <src>.
function(cw_run_test kind src tc variant labels)
  get_filename_component(name ${src} NAME_WE)
  set(bdir ${WORK}/build.${kind}.${name}.${tc})
  set(fixture bin.${kind}.${name}.${tc})
  if(NOT TEST build.${kind}.${name}.${tc})
    if(tc STREQUAL "native")
      set(targs ${LLD_ARG})
    else()
      set(targs --emsdk ${CWUA_EMSDK_DIR})
    endif()
    add_test(NAME build.${kind}.${name}.${tc}
      COMMAND ${RUNNER} build --bin ${BIN} --work ${bdir} --toolchain ${tc} ${targs} ${src})
    if(tc MATCHES "^web-")
      set(blabels "build;browser")
    else()
      set(blabels build)
    endif()
    set_tests_properties(build.${kind}.${name}.${tc} PROPERTIES FIXTURES_SETUP ${fixture} LABELS "${blabels}")
  endif()
  add_test(NAME ${kind}.${name}.${variant}
    COMMAND ${RUNNER} run --bin ${BIN} --tint ${TINT} --work ${WORK}/${kind}.${name}.${variant}
            --prebuilt ${bdir} --toolchain ${tc} ${ARGN} ${src})
  set_tests_properties(${kind}.${name}.${variant} PROPERTIES FIXTURES_REQUIRED ${fixture} LABELS "${labels}")
endfunction()

file(GLOB RUN_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/run/*.c)
file(GLOB BASIC_SAMPLES CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/samples/basics/*.c)
foreach(src ${RUN_TESTS})
  foreach(adapter ${RUN_ADAPTERS})
    cw_adapter_arg(aarg ${adapter})
    cw_run_test(run ${src} native ${adapter} "run;${adapter}" ${aarg})
  endforeach()
endforeach()
foreach(src ${BASIC_SAMPLES})
  foreach(adapter ${ADAPTERS})
    cw_adapter_arg(aarg ${adapter})
    cw_run_test(sample ${src} native ${adapter} "sample;${adapter}" ${aarg})
  endforeach()
endforeach()

# Argument blocks in a storage buffer, as on devices without immediates or
# uniform_buffer_standard_layout (Firefox).
foreach(name structs pointers)
  cw_run_test(run ${CMAKE_CURRENT_SOURCE_DIR}/run/${name}.c native storage-args "run;uniform"
              --adapter cpu --env CWUA_NO_IMMEDIATES=1 --env CWUA_NO_STD_UNIFORM=1)
endforeach()

# wasm: the runtime tests and samples built with emcc and run in node with
# Dawn's `webgpu` package. wasm: JSPI on the default adapter; wasm-cpu: JSPI
# on lavapipe; wasm-asyncify: Asyncify on lavapipe. No threads on wasm.
set(CWUA_NODE_MODULES "${CWUA_DEPS_DIR}/node-webgpu/node_modules" CACHE PATH "node_modules with the webgpu package")
if(CWUA_WASM_LIBDIR AND EXISTS "${CWUA_NODE_MODULES}/webgpu")
  set(NODE_ARGS --emsdk ${CWUA_EMSDK_DIR} --node-modules ${CWUA_NODE_MODULES})
  foreach(src ${RUN_TESTS} ${BASIC_SAMPLES})
    get_filename_component(name ${src} NAME_WE)
    if(name STREQUAL "threads")
      continue()
    endif()
    if(src MATCHES "/samples/")
      set(kind sample)
    else()
      set(kind run)
    endif()
    cw_run_test(${kind} ${src} node-jspi wasm "${kind};wasm;wasm" ${NODE_ARGS} --wasm jspi)
    cw_run_test(${kind} ${src} node-jspi wasm-cpu "${kind};wasm;wasm-cpu" ${NODE_ARGS} --wasm jspi --adapter cpu)
    cw_run_test(${kind} ${src} node-asyncify wasm-asyncify "${kind};wasm;wasm-asyncify" ${NODE_ARGS}
                --wasm asyncify --adapter cpu)
  endforeach()
  # wasm-only tests: tests/wasm/*.c, JSPI only.
  file(GLOB WASM_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/wasm/*.c)
  foreach(src ${WASM_TESTS})
    get_filename_component(name ${src} NAME_WE)
    cw_run_test(wasm ${src} node-jspi cpu "wasm;wasm-cpu" ${NODE_ARGS} --wasm jspi --adapter cpu)
    set_tests_properties(wasm.${name}.cpu PROPERTIES TIMEOUT 120)
  endforeach()
endif()

# browser: the same programs in real browsers on their WebGPU, through
# tests/browser/harness.html: label browser-chrome (JSPI), browser-firefox
# (JSPI) and browser-chrome-asyncify. Off by default; CI turns them on for
# pull requests labeled gfx. Browsers come from tools/fetch-deps.sh browsers.
option(CWUA_BROWSER_TESTS "Run the runtime tests in headless Chrome and Firefox" OFF)
set(CWUA_CHROME "${CWUA_DEPS_DIR}/chrome-stable/opt/google/chrome/chrome" CACHE FILEPATH "Chrome binary for browser tests")
set(CWUA_FIREFOX "${CWUA_DEPS_DIR}/firefox-stable/firefox" CACHE FILEPATH "Firefox binary for browser tests")
if(CWUA_BROWSER_TESTS AND CWUA_WASM_LIBDIR)
  foreach(src ${RUN_TESTS} ${BASIC_SAMPLES})
    get_filename_component(name ${src} NAME_WE)
    if(name STREQUAL "threads")
      continue()
    endif()
    if(src MATCHES "/samples/")
      set(kind sample)
    else()
      set(kind run)
    endif()
    cw_run_test(${kind} ${src} web-jspi browser-chrome "${kind};browser;browser-chrome"
                --wasm jspi --browser chrome --browser-bin ${CWUA_CHROME})
    cw_run_test(${kind} ${src} web-jspi browser-firefox "${kind};browser;browser-firefox"
                --wasm jspi --browser firefox --browser-bin ${CWUA_FIREFOX})
    cw_run_test(${kind} ${src} web-asyncify browser-chrome-asyncify "${kind};browser;browser-chrome-asyncify"
                --wasm asyncify --browser chrome --browser-bin ${CWUA_CHROME})
    set_tests_properties(${kind}.${name}.browser-chrome ${kind}.${name}.browser-firefox
                         ${kind}.${name}.browser-chrome-asyncify PROPERTIES TIMEOUT 300)
  endforeach()
endif()

# Driver compatibility.
add_test(NAME driver.cc_compat COMMAND ${RUNNER} driver --bin ${BIN} --work ${WORK}/driver --adapter cpu)
set_tests_properties(driver.cc_compat PROPERTIES LABELS driver)

# Samples built with `make CC=cwuacc`.
foreach(sample multifile)
  foreach(adapter ${ADAPTERS})
    cw_adapter_arg(aarg ${adapter})
    add_test(NAME sample.${sample}.${adapter}
      COMMAND ${RUNNER} sample --bin ${BIN} --work ${WORK}/sample.${sample}.${adapter} ${aarg}
              ${PROJECT_SOURCE_DIR}/samples/${sample})
    set_tests_properties(sample.${sample}.${adapter} PROPERTIES LABELS "sample;${adapter}")
  endforeach()
endforeach()

# The plugin form of cwua-device, loaded into a distribution Clang 21.
find_program(CWUA_SYSTEM_CLANG21 NAMES clang-21)
if(CWUA_BUILD_PLUGIN AND CWUA_SYSTEM_CLANG21)
  add_test(NAME plugin.saxpy
    COMMAND ${RUNNER} run --bin ${BIN} --tint ${TINT} --work ${WORK}/plugin.saxpy --adapter cpu
            --plugin-clang ${CWUA_SYSTEM_CLANG21} ${CMAKE_CURRENT_SOURCE_DIR}/run/saxpy.c)
  set_tests_properties(plugin.saxpy PROPERTIES LABELS plugin)
endif()

# Default per-test timeout so a hang fails CI instead of blocking it.
get_property(all_tests DIRECTORY PROPERTY TESTS)
foreach(t ${all_tests})
  get_test_property(${t} TIMEOUT tmo)
  if(NOT tmo)
    set_tests_properties(${t} PROPERTIES TIMEOUT 300)
  endif()
endforeach()
