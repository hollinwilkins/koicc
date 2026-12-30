cmake_minimum_required(VERSION 3.20)

# Pinned dependencies, downloaded by tools/fetch-deps.sh into a shared cache.
# Configuring runs it (KOI_FETCH_DEPS), so `cmake -S . -B build` is the
# whole setup: it fetches what's missing and skips what's there.
if(DEFINED ENV{KOI_DEPS})
  set(KOI_DEPS_DEFAULT "$ENV{KOI_DEPS}")
else()
  set(KOI_DEPS_DEFAULT "$ENV{HOME}/.cache/koi-deps")
endif()
set(KOI_DEPS_DIR "${KOI_DEPS_DEFAULT}" CACHE PATH "Dependency cache (tools/fetch-deps.sh)")
option(KOI_FETCH_DEPS "Run tools/fetch-deps.sh when configuring (only what's missing is downloaded)" ON)
# WebGPU (Dawn) is optional: OFF builds Koi without it (no Dawn fetched,
# koicc leaves webgpu out, and the tests that need it aren't registered).
option(KOI_WEBGPU "Build with the WebGPU backend (Dawn)" ON)
if(KOI_FETCH_DEPS)
  # The script's default set (LLVM, zstd, Dawn, emsdk, node, Unity; Vulkan
  # headers, glslang, DXC, vkd3d-proton, DXVK and vkd3d-shader on Linux; CMake and ANGLE on
  # macOS), and the
  # browsers for browser tests.
  set(KOI_FETCH_WHAT "")
  if(NOT KOI_WEBGPU)
    # The default set without Dawn and node (whose tests run WebGPU).
    if(APPLE)
      set(KOI_FETCH_WHAT llvm zstd emsdk unity cmake angle)
    else()
      set(KOI_FETCH_WHAT llvm zstd emsdk unity vulkan d3d12 d3d11)
    endif()
  elseif(KOI_BROWSER_TESTS)
    if(APPLE)
      set(KOI_FETCH_WHAT llvm zstd dawn emsdk node unity cmake angle)
    else()
      set(KOI_FETCH_WHAT llvm zstd dawn emsdk node unity vulkan d3d12 d3d11 wgpu)
      # (the browsers are the current stable ones: checked online, so only fetched once here)
      if(NOT EXISTS "${KOI_DEPS_DIR}/chrome-stable" OR NOT EXISTS "${KOI_DEPS_DIR}/firefox-stable")
        list(APPEND KOI_FETCH_WHAT browsers)
      endif()
    endif()
  endif()
  get_filename_component(KOI_CMAKE_BIN "${CMAKE_COMMAND}" DIRECTORY)
  message(STATUS "Fetching pinned dependencies into ${KOI_DEPS_DIR} (the first time takes a while: about 3 GB)")
  execute_process(
    COMMAND ${CMAKE_COMMAND} -E env "KOI_DEPS=${KOI_DEPS_DIR}" "PATH=${KOI_CMAKE_BIN}:$ENV{PATH}"
            bash "${CMAKE_CURRENT_SOURCE_DIR}/tools/fetch-deps.sh" ${KOI_FETCH_WHAT}
    RESULT_VARIABLE KOI_FETCH_RESULT)
  if(NOT KOI_FETCH_RESULT EQUAL 0)
    message(FATAL_ERROR "tools/fetch-deps.sh failed (${KOI_FETCH_RESULT}); configure with -DKOI_FETCH_DEPS=OFF to "
                        "use dependencies fetched by hand")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/fetch-deps.sh")
endif()
set(KOI_LLVM_DIR "${KOI_DEPS_DIR}/llvm-21.1.8" CACHE PATH "LLVM 21.1.8 release")

# The LLVM release's static libraries are LTO bitcode, so koi-device must be
# compiled and linked by the matching Clang and lld. Build everything with it
# unless a compiler was chosen explicitly.
if(NOT CMAKE_C_COMPILER AND NOT DEFINED ENV{CC} AND EXISTS "${KOI_LLVM_DIR}/bin/clang")
  set(CMAKE_C_COMPILER "${KOI_LLVM_DIR}/bin/clang")
endif()
if(NOT CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX} AND EXISTS "${KOI_LLVM_DIR}/bin/clang++")
  set(CMAKE_CXX_COMPILER "${KOI_LLVM_DIR}/bin/clang++")
endif()

project(koi VERSION 0.1.0 LANGUAGES C CXX)

# Build caches, on by default: ccache for the C and C++ compiles (when it is
# installed), and lld's ThinLTO cache for koi-device's link (device/), which
# otherwise optimizes all of LLVM's bitcode again, about a minute, on every
# link. Both live outside the build tree, so a fresh build directory (as in
# CI) reuses them. ccache's base_dir is the source tree, so checkouts in
# different directories share its entries.
find_program(KOI_CCACHE ccache)
if(KOI_CCACHE AND NOT CMAKE_C_COMPILER_LAUNCHER AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
  set(CMAKE_C_COMPILER_LAUNCHER ${KOI_CCACHE} base_dir=${CMAKE_SOURCE_DIR})
  set(CMAKE_CXX_COMPILER_LAUNCHER ${KOI_CCACHE} base_dir=${CMAKE_SOURCE_DIR})
endif()
if(DEFINED ENV{XDG_CACHE_HOME})
  set(koi_user_cache "$ENV{XDG_CACHE_HOME}")
else()
  set(koi_user_cache "$ENV{HOME}/.cache")
endif()
set(KOI_THINLTO_CACHE "${koi_user_cache}/koi/thinlto" CACHE PATH "lld's ThinLTO cache for koi-device (empty: none)")
set(KOI_DAWN_DIR "${KOI_DEPS_DIR}/dawn-v20261105.214757" CACHE PATH "Dawn release")
option(KOI_BUILD_DEVICE "Build koi-device (needs LLVM)" ON)
option(KOI_BUILD_PLUGIN "Also build koi-device as a Clang plugin" ON)
option(KOI_BUILD_TESTS "Build and register tests" ON)

# build/compile_commands.json, which .clangd (copied from .clangd.template) points editors at.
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
# What every program links (the runtime's threads and dlopen).
if(APPLE)
  set(KOI_SYSLIBS "")
else()
  set(KOI_SYSLIBS -lpthread -ldl -lrt -lm)
endif()
if(KOI_WEBGPU)
  find_package(Dawn REQUIRED CONFIG PATHS "${KOI_DAWN_DIR}/lib64/cmake/Dawn" "${KOI_DAWN_DIR}/lib/cmake/Dawn" NO_DEFAULT_PATH)
  get_target_property(KOI_DAWN_LIB dawn::webgpu_dawn IMPORTED_LOCATION_RELEASE)
  # What a program that links Dawn's static library also needs.
  if(APPLE)
    set(KOI_DAWN_SYSLIBS "-framework Metal" "-framework QuartzCore" "-framework Foundation" "-framework IOKit"
        "-framework IOSurface" "-framework CoreFoundation")
  else()
    set(KOI_DAWN_SYSLIBS "")
  endif()
  message(STATUS "WebGPU: ${KOI_DAWN_DIR}")
else()
  message(STATUS "WebGPU: off (KOI_WEBGPU=OFF)")
endif()

# Vulkan: the headers, and glslang, which koicc's link step uses to compile
# kernels' GLSL to SPIR-V (Linux, and macOS, where Vulkan is MoltenVK). The
# Vulkan loader is loaded at run time.
set(KOI_GLSLANG_DIR "${KOI_DEPS_DIR}/glslang-16.7.0" CACHE PATH "glslang release")
if(NOT EXISTS "${KOI_GLSLANG_DIR}/lib/libglslang.a")
  message(FATAL_ERROR "glslang missing: run tools/fetch-deps.sh vulkan")
endif()
set(KOI_VULKAN_HEADERS_DIR "${KOI_DEPS_DIR}/vulkan-headers-1.4.341" CACHE PATH "Vulkan headers")
if(NOT EXISTS "${KOI_VULKAN_HEADERS_DIR}/include/vulkan/vulkan_core.h")
  message(FATAL_ERROR "Vulkan headers missing: run tools/fetch-deps.sh vulkan")
endif()
set(KOI_GLSLANG_LIBS "${KOI_GLSLANG_DIR}/lib/libglslang.a"
    "${KOI_GLSLANG_DIR}/lib/libglslang-default-resource-limits.a")
set(KOI_SPIRV_TOOLS_LIBS "${KOI_GLSLANG_DIR}/lib/libSPIRV-Tools-opt.a" "${KOI_GLSLANG_DIR}/lib/libSPIRV-Tools.a")

# Direct3D 12 (Linux, M31): vkd3d-proton built as Linux libraries (D3D12 on
# Vulkan), whose C headers programs compile against and whose libraries
# they load at run time, and DXC, which koicc's link step compiles HLSL
# with. Optional: without them koicc has no d3d12 backend.
set(KOI_VKD3D_PROTON_DIR "${KOI_DEPS_DIR}/vkd3d-proton-3.2" CACHE PATH "vkd3d-proton (tools/fetch-deps.sh d3d12)")
set(KOI_DXC_DIR "${KOI_DEPS_DIR}/dxc-1.10.2611" CACHE PATH "DXC (tools/fetch-deps.sh d3d12)")
if(NOT APPLE AND EXISTS "${KOI_VKD3D_PROTON_DIR}/include/vkd3d_d3d12.h" AND EXISTS "${KOI_DXC_DIR}/lib/libdxcompiler.so")
  set(KOI_D3D12 ON)
  message(STATUS "D3D12: ${KOI_VKD3D_PROTON_DIR}")
else()
  set(KOI_D3D12 OFF)
  set(KOI_VKD3D_PROTON_DIR "")
  message(STATUS "D3D12: off (tools/fetch-deps.sh d3d12)")
endif()

# Direct3D 11 (Linux, M32): DXVK built as Linux libraries (D3D11 on Vulkan),
# whose headers programs compile against and whose libraries they load at
# run time, and vkd3d's libvkd3d-shader, which compiles HLSL to DXBC.
# Optional: without them koicc has no d3d11 backend.
set(KOI_DXVK_DIR "${KOI_DEPS_DIR}/dxvk-2.7.1" CACHE PATH "DXVK (tools/fetch-deps.sh d3d11)")
set(KOI_VKD3D_SHADER_DIR "${KOI_DEPS_DIR}/vkd3d-shader-2.2-p1" CACHE PATH "vkd3d-shader (tools/fetch-deps.sh d3d11)")
if(NOT APPLE AND EXISTS "${KOI_DXVK_DIR}/include/dxvk/d3d11.h" AND EXISTS "${KOI_VKD3D_SHADER_DIR}/lib/libvkd3d-shader.so")
  set(KOI_D3D11 ON)
  message(STATUS "D3D11: ${KOI_DXVK_DIR}")
else()
  set(KOI_D3D11 OFF)
  set(KOI_DXVK_DIR "")
  message(STATUS "D3D11: off (tools/fetch-deps.sh d3d11)")
endif()

# koi.h is the whole C side: API, definitions and (with KOI_IMPLEMENTATION)
# the runtime, which koicc compiles itself. The build tree's include/ holds
# a copy, mirroring the install layout koicc expects.
set(KOI_HEADER "${CMAKE_BINARY_DIR}/include/koi.h")
# Generated files check that they are built with a koi.h of the runtime ABI
# they were generated for: koi-device and koicc take it from koi.h.
file(STRINGS "${PROJECT_SOURCE_DIR}/koi.h" KOI_ABI_LINE REGEX "^#define KOI__ABI_VERSION [0-9]+$")
string(REGEX MATCH "[0-9]+$" KOI_ABI_VERSION "${KOI_ABI_LINE}")
if(NOT KOI_ABI_VERSION)
  message(FATAL_ERROR "no #define KOI__ABI_VERSION in koi.h")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/koi.h")
add_custom_command(OUTPUT "${KOI_HEADER}"
  COMMAND ${CMAKE_COMMAND} -E copy "${PROJECT_SOURCE_DIR}/koi.h" "${KOI_HEADER}"
  DEPENDS "${PROJECT_SOURCE_DIR}/koi.h" VERBATIM)
add_custom_target(koi-header ALL DEPENDS "${KOI_HEADER}")

# wasm32: koicc links with Emscripten when it is available; the JSPI hook
# it adds lives in lib/wasm32.
set(KOI_EMSDK_DIR "${KOI_DEPS_DIR}/emsdk-7.0.4" CACHE PATH "emsdk (tools/fetch-deps.sh emsdk)")
set(KOI_EMCC "${KOI_EMSDK_DIR}/upstream/emscripten/emcc")
if(EXISTS "${KOI_EMCC}")
  set(KOI_WASM_LIBDIR "${CMAKE_BINARY_DIR}/lib/wasm32" CACHE INTERNAL "")
  add_custom_command(OUTPUT "${KOI_WASM_LIBDIR}/koi_jspi.js"
    COMMAND ${CMAKE_COMMAND} -E copy "${PROJECT_SOURCE_DIR}/driver/koi_jspi.js" "${KOI_WASM_LIBDIR}/koi_jspi.js"
    DEPENDS "${PROJECT_SOURCE_DIR}/driver/koi_jspi.js" VERBATIM)
  add_custom_target(koi-wasm ALL DEPENDS "${KOI_WASM_LIBDIR}/koi_jspi.js")
  install(FILES "${PROJECT_SOURCE_DIR}/driver/koi_jspi.js" DESTINATION lib/wasm32)
  message(STATUS "wasm32: ${KOI_EMCC}")
else()
  set(KOI_WASM_LIBDIR "" CACHE INTERNAL "")
  message(STATUS "wasm32: emsdk not found, skipped")
endif()

if(KOI_BUILD_DEVICE)
  add_subdirectory(device)
endif()
add_subdirectory(driver)

if(KOI_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

install(FILES koi.h DESTINATION include)
# The runtime for builds without koicc (M28): one file that includes koi.h
# with KOI_IMPLEMENTATION, in C, and in Objective-C for Metal on macOS.
install(FILES runtime/koi.c runtime/koi.m DESTINATION share/koi)
# koi_generate, for CMake projects that ship Koi libraries.
install(FILES cmake/KoiGenerate.cmake DESTINATION share/koi/cmake)
install(FILES LICENSE THIRD_PARTY_NOTICES.md DESTINATION share/doc/koi)
