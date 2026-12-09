# Tests, run with ctest. Runtime tests run twice: on the default adapter
# (label "gpu") and on the CPU adapter, lavapipe (label "cpu").
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(RUNNER ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/runner.py)
set(BIN ${CMAKE_BINARY_DIR}/bin)
set(WORK ${CMAKE_CURRENT_BINARY_DIR}/work)
set(TINT ${CWUA_DAWN_DIR}/bin/tint)
set(ADAPTERS gpu cpu)

function(cwua_adapter_arg var adapter)
  if(adapter STREQUAL "cpu")
    set(${var} --adapter cpu PARENT_SCOPE)
  else()
    set(${var} "" PARENT_SCOPE)
  endif()
endfunction()

# Diagnostics: the device pass in -verify mode.
file(GLOB DIAG_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/diag/*.c)
foreach(src ${DIAG_TESTS})
  get_filename_component(name ${src} NAME_WE)
  add_test(NAME diag.${name}
    COMMAND ${RUNNER} diag --bin ${BIN} --include ${PROJECT_SOURCE_DIR}/include ${src})
  set_tests_properties(diag.${name} PROPERTIES LABELS diag)
endforeach()

# Runtime programs: each file in run/ is one program.
file(GLOB RUN_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/run/*.c)
foreach(src ${RUN_TESTS})
  get_filename_component(name ${src} NAME_WE)
  foreach(adapter ${ADAPTERS})
    cwua_adapter_arg(aarg ${adapter})
    add_test(NAME run.${name}.${adapter}
      COMMAND ${RUNNER} run --bin ${BIN} --tint ${TINT} --work ${WORK}/run.${name}.${adapter} ${aarg} ${src})
    set_tests_properties(run.${name}.${adapter} PROPERTIES LABELS "run;${adapter}")
  endforeach()
endforeach()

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
