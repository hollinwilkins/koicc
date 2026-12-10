add_library(cwua STATIC cwua.c devlink.c memory.c launch.c event.c texture.c render.c arena.c cpu.c builtins.c print.c)
target_include_directories(cwua PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(cwua PRIVATE dawn::webgpu_dawn Threads::Threads)
target_compile_options(cwua PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_compile_definitions(cwua PRIVATE _GNU_SOURCE)
install(TARGETS cwua ARCHIVE DESTINATION lib)

# The same runtime for wasm32, compiled with Emscripten when available.
set(CWUA_EMSDK_DIR "${CWUA_DEPS_DIR}/emsdk-7.0.4" CACHE PATH "emsdk (tools/fetch-deps.sh emsdk)")
set(CWUA_EMCC "${CWUA_EMSDK_DIR}/upstream/emscripten/emcc")
if(EXISTS "${CWUA_EMCC}")
  set(CWUA_WASM_LIBDIR "${CMAKE_BINARY_DIR}/lib/wasm32" CACHE INTERNAL "")
  set(wasm_objs)
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/wasm32")
  foreach(src cwua.c devlink.c memory.c launch.c event.c texture.c render.c arena.c cpu.c builtins.c print.c)
    set(obj "${CMAKE_CURRENT_BINARY_DIR}/wasm32/${src}.o")
    add_custom_command(OUTPUT "${obj}"
      COMMAND "${CWUA_EMCC}" -std=c11 -O2 -D_GNU_SOURCE -Wall -Wextra -Wno-unused-parameter
              --use-port=emdawnwebgpu -I "${PROJECT_SOURCE_DIR}/include"
              -c "${CMAKE_CURRENT_SOURCE_DIR}/${src}" -o "${obj}"
      DEPENDS "${src}" rt.h "${PROJECT_SOURCE_DIR}/include/cwua.h" "${PROJECT_SOURCE_DIR}/include/cwua/internal.h"
              "${PROJECT_SOURCE_DIR}/include/cwua/vec.h" "${PROJECT_SOURCE_DIR}/include/cwua/graphics.h"
      COMMENT "emcc ${src}" VERBATIM)
    list(APPEND wasm_objs "${obj}")
  endforeach()
  add_custom_command(OUTPUT "${CWUA_WASM_LIBDIR}/libcwua.a" "${CWUA_WASM_LIBDIR}/cwua_jspi.js"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CWUA_WASM_LIBDIR}"
    COMMAND ${CMAKE_COMMAND} -E rm -f "${CWUA_WASM_LIBDIR}/libcwua.a"
    COMMAND "${CWUA_EMSDK_DIR}/upstream/emscripten/emar" rcs "${CWUA_WASM_LIBDIR}/libcwua.a" ${wasm_objs}
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/cwua_jspi.js" "${CWUA_WASM_LIBDIR}/cwua_jspi.js"
    DEPENDS ${wasm_objs} cwua_jspi.js VERBATIM)
  add_custom_target(cwua-wasm ALL DEPENDS "${CWUA_WASM_LIBDIR}/libcwua.a")
  install(FILES "${CWUA_WASM_LIBDIR}/libcwua.a" "${CWUA_WASM_LIBDIR}/cwua_jspi.js" DESTINATION lib/wasm32)
  message(STATUS "wasm32 runtime: ${CWUA_EMCC}")
else()
  set(CWUA_WASM_LIBDIR "" CACHE INTERNAL "")
  message(STATUS "wasm32 runtime: emsdk not found, skipped")
endif()
