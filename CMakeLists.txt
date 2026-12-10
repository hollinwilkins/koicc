cmake_minimum_required(VERSION 3.20)

# Pinned dependencies, downloaded by tools/fetch-deps.sh into a shared cache.
set(CWUA_DEPS_DIR "$ENV{HOME}/.cache/cwua-deps" CACHE PATH "Dependency cache (tools/fetch-deps.sh)")
set(CWUA_LLVM_DIR "${CWUA_DEPS_DIR}/llvm-21.1.8" CACHE PATH "LLVM 21.1.8 release")

# The LLVM release's static libraries are LTO bitcode, so cwua-device must be
# compiled and linked by the matching Clang and lld. Build everything with it
# unless a compiler was chosen explicitly.
if(NOT CMAKE_C_COMPILER AND NOT DEFINED ENV{CC} AND EXISTS "${CWUA_LLVM_DIR}/bin/clang")
  set(CMAKE_C_COMPILER "${CWUA_LLVM_DIR}/bin/clang")
endif()
if(NOT CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX} AND EXISTS "${CWUA_LLVM_DIR}/bin/clang++")
  set(CMAKE_CXX_COMPILER "${CWUA_LLVM_DIR}/bin/clang++")
endif()

project(cwua VERSION 0.1.0 LANGUAGES C CXX)
set(CWUA_DAWN_DIR "${CWUA_DEPS_DIR}/dawn-v20261105.214757" CACHE PATH "Dawn release")
option(CWUA_BUILD_DEVICE "Build cwua-device (needs LLVM)" ON)
option(CWUA_BUILD_PLUGIN "Also build cwua-device as a Clang plugin" ON)
option(CWUA_BUILD_TESTS "Build and register tests" ON)

# build/compile_commands.json, which .clangd points editors at.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Everything the driver needs lives in bin/, lib/ and include/ of the build
# tree, mirroring the install layout.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

find_package(Threads REQUIRED)
find_package(Dawn REQUIRED CONFIG PATHS "${CWUA_DAWN_DIR}/lib64/cmake/Dawn" NO_DEFAULT_PATH)

# cwua.h is the whole C side: API, definitions and (with CWUA_IMPLEMENTATION)
# the runtime, which cwuacc compiles itself. The build tree's include/ holds
# a copy, mirroring the install layout cwuacc expects.
set(CWUA_HEADER "${CMAKE_BINARY_DIR}/include/cwua.h")
add_custom_command(OUTPUT "${CWUA_HEADER}"
  COMMAND ${CMAKE_COMMAND} -E copy "${PROJECT_SOURCE_DIR}/cwua.h" "${CWUA_HEADER}"
  DEPENDS "${PROJECT_SOURCE_DIR}/cwua.h" VERBATIM)
add_custom_target(cwua-header ALL DEPENDS "${CWUA_HEADER}")

# wasm32: cwuacc links with Emscripten when it is available; the JSPI hook
# it adds lives in lib/wasm32.
set(CWUA_EMSDK_DIR "${CWUA_DEPS_DIR}/emsdk-7.0.4" CACHE PATH "emsdk (tools/fetch-deps.sh emsdk)")
set(CWUA_EMCC "${CWUA_EMSDK_DIR}/upstream/emscripten/emcc")
if(EXISTS "${CWUA_EMCC}")
  set(CWUA_WASM_LIBDIR "${CMAKE_BINARY_DIR}/lib/wasm32" CACHE INTERNAL "")
  add_custom_command(OUTPUT "${CWUA_WASM_LIBDIR}/cwua_jspi.js"
    COMMAND ${CMAKE_COMMAND} -E copy "${PROJECT_SOURCE_DIR}/driver/cwua_jspi.js" "${CWUA_WASM_LIBDIR}/cwua_jspi.js"
    DEPENDS "${PROJECT_SOURCE_DIR}/driver/cwua_jspi.js" VERBATIM)
  add_custom_target(cwua-wasm ALL DEPENDS "${CWUA_WASM_LIBDIR}/cwua_jspi.js")
  install(FILES "${PROJECT_SOURCE_DIR}/driver/cwua_jspi.js" DESTINATION lib/wasm32)
  message(STATUS "wasm32: ${CWUA_EMCC}")
else()
  set(CWUA_WASM_LIBDIR "" CACHE INTERNAL "")
  message(STATUS "wasm32: emsdk not found, skipped")
endif()

if(CWUA_BUILD_DEVICE)
  add_subdirectory(device)
endif()
add_subdirectory(driver)

if(CWUA_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

install(FILES cwua.h DESTINATION include)
install(FILES LICENSE THIRD_PARTY_NOTICES.md DESTINATION share/doc/cwua)
