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

function(cwua_adapter_arg var adapter)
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

# Runtime programs: each file in run/ is one program.
file(GLOB RUN_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/run/*.c)
foreach(src ${RUN_TESTS})
  get_filename_component(name ${src} NAME_WE)
  foreach(adapter ${RUN_ADAPTERS})
    cwua_adapter_arg(aarg ${adapter})
    add_test(NAME run.${name}.${adapter}
      COMMAND ${RUNNER} run --bin ${BIN} --tint ${TINT} --work ${WORK}/run.${name}.${adapter} ${aarg} ${src})
    set_tests_properties(run.${name}.${adapter} PROPERTIES LABELS "run;${adapter}")
  endforeach()
endforeach()

# Single-file samples, run like the runtime tests.
file(GLOB BASIC_SAMPLES CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/samples/basics/*.c)
foreach(src ${BASIC_SAMPLES})
  get_filename_component(name ${src} NAME_WE)
  foreach(adapter ${ADAPTERS})
    cwua_adapter_arg(aarg ${adapter})
    add_test(NAME sample.${name}.${adapter}
      COMMAND ${RUNNER} run --bin ${BIN} --tint ${TINT} --work ${WORK}/sample.${name}.${adapter} ${aarg} ${src})
    set_tests_properties(sample.${name}.${adapter} PROPERTIES LABELS "sample;${adapter}")
  endforeach()
endforeach()

# wasm: the runtime tests and samples built with emcc and run in node with
# Dawn's `webgpu` package. wasm: JSPI on the default adapter; wasm-cpu: JSPI
# on lavapipe; wasm-asyncify: Asyncify on lavapipe. No threads on wasm.
set(CWUA_NODE_MODULES "${CWUA_DEPS_DIR}/node-webgpu/node_modules" CACHE PATH "node_modules with the webgpu package")
if(CWUA_WASM_LIBDIR AND EXISTS "${CWUA_NODE_MODULES}/webgpu")
  set(WASM_ARGS --emsdk ${CWUA_EMSDK_DIR} --node-modules ${CWUA_NODE_MODULES})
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
    foreach(variant wasm wasm-cpu wasm-asyncify)
      if(variant STREQUAL "wasm")
        set(vargs --wasm jspi)
      elseif(variant STREQUAL "wasm-cpu")
        set(vargs --wasm jspi --adapter cpu)
      else()
        set(vargs --wasm asyncify --adapter cpu)
      endif()
      add_test(NAME ${kind}.${name}.${variant}
        COMMAND ${RUNNER} run --bin ${BIN} --tint ${TINT} --work ${WORK}/${kind}.${name}.${variant}
                ${WASM_ARGS} ${vargs} ${src})
      set_tests_properties(${kind}.${name}.${variant} PROPERTIES LABELS "${kind};wasm;${variant}")
    endforeach()
  endforeach()
  # wasm-only tests: tests/wasm/*.c, JSPI only.
  file(GLOB WASM_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/wasm/*.c)
  foreach(src ${WASM_TESTS})
    get_filename_component(name ${src} NAME_WE)
    add_test(NAME wasm.${name}
      COMMAND ${RUNNER} run --bin ${BIN} --tint ${TINT} --work ${WORK}/wasm.${name} ${WASM_ARGS}
              --wasm jspi --adapter cpu ${src})
    set_tests_properties(wasm.${name} PROPERTIES LABELS "wasm;wasm-cpu" TIMEOUT 120)
  endforeach()
endif()

# Driver compatibility.
add_test(NAME driver.cc_compat COMMAND ${RUNNER} driver --bin ${BIN} --work ${WORK}/driver --adapter cpu)
set_tests_properties(driver.cc_compat PROPERTIES LABELS driver)

# Samples built with `make CC=cwuacc`.
foreach(sample multifile)
  foreach(adapter ${ADAPTERS})
    cwua_adapter_arg(aarg ${adapter})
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
