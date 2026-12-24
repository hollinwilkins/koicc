add_executable(koicc koicc.cpp linkcheck.cpp devlink.cpp)
target_compile_options(koicc PRIVATE -Wall -Wextra)
target_compile_definitions(koicc PRIVATE KOI_ABI_VERSION=${KOI_ABI_VERSION})
# The link step compiles Vulkan kernels' GLSL to SPIR-V with glslang (on
# macOS too, for generated files: --koi-emit).
if(KOI_GLSLANG_DIR)
  target_compile_definitions(koicc PRIVATE KOI_LINK_GLSLANG)
  target_include_directories(koicc PRIVATE "${KOI_GLSLANG_DIR}/include")
  find_package(Threads REQUIRED)
  target_link_libraries(koicc PRIVATE ${KOI_GLSLANG_LIBS} ${KOI_SPIRV_TOOLS_LIBS} Threads::Threads)
endif()

# Link libraries for programs (koicc adds the runtime, compiled from koi.h):
# system libraries always, Dawn and its system dependencies with WebGPU.
list(JOIN KOI_SYSLIBS " " KOI_SYSLIBS_LINK)
list(JOIN KOI_DAWN_SYSLIBS " " KOI_DAWN_SYSLIBS_LINK)
if(APPLE)
  set(KOI_PLUGIN_FILE koi-plugin.dylib)
else()
  set(KOI_PLUGIN_FILE koi-plugin.so)
endif()

# Build-tree configuration: absolute paths.
set(CFG_DEVICE "${CMAKE_BINARY_DIR}/bin/koi-device")
set(CFG_PLUGIN "${CMAKE_BINARY_DIR}/lib/${KOI_PLUGIN_FILE}")
set(CFG_RESOURCE_DIR "${KOI_CLANG_RESOURCE_DIR}")
set(CFG_INCLUDE "${CMAKE_BINARY_DIR}/include")
set(CFG_WEBGPU_INCLUDE "")
set(CFG_WEBGPU_LIBS "")
if(KOI_WEBGPU)
  set(CFG_WEBGPU_INCLUDE "${KOI_DAWN_DIR}/include")
  set(CFG_WEBGPU_LIBS "${KOI_DAWN_LIB} ${KOI_DAWN_SYSLIBS_LINK}")
endif()
set(CFG_EXTRA_INCLUDE "${KOI_VULKAN_HEADERS_DIR}/include")
set(CFG_LIBDIR "${CMAKE_BINARY_DIR}/lib")
set(CFG_WASM_LIBDIR "${KOI_WASM_LIBDIR}")
set(CFG_LINK_LIBS "${KOI_SYSLIBS_LINK}")
# ANGLE (macOS): programs find it through an rpath koicc adds.
set(KOI_ANGLE_DIR "${KOI_DEPS_DIR}/angle-151.0.7922.138" CACHE PATH "ANGLE's libEGL and libGLESv2 (macOS)")
set(CFG_ANGLE_DIR "")
if(APPLE AND EXISTS "${KOI_ANGLE_DIR}/libGLESv2.dylib")
  set(CFG_ANGLE_DIR "${KOI_ANGLE_DIR}")
endif()
# Direct3D 12 (Linux): vkd3d-proton's headers and libraries; programs that
# name d3d12 compile against the headers and find the libraries through an
# rpath koicc adds.
set(CFG_D3D12_DIR "${KOI_VKD3D_PROTON_DIR}")
configure_file(koicc.cfg.in "${CMAKE_BINARY_DIR}/bin/koicc.cfg" @ONLY)

# Install configuration: paths relative to the directory holding koicc.
set(CFG_DEVICE "koi-device")
set(CFG_PLUGIN "../lib/${KOI_PLUGIN_FILE}")
set(CFG_RESOURCE_DIR "../lib/koi/clang/21")
set(CFG_INCLUDE "../include")
set(CFG_EXTRA_INCLUDE "../include/koi/vulkan")
install(DIRECTORY "${KOI_VULKAN_HEADERS_DIR}/include/vulkan" "${KOI_VULKAN_HEADERS_DIR}/include/vk_video"
        DESTINATION include/koi/vulkan)
if(KOI_D3D12)
  set(CFG_D3D12_DIR "../lib/koi/vkd3d-proton")
  install(DIRECTORY "${KOI_VKD3D_PROTON_DIR}/include" "${KOI_VKD3D_PROTON_DIR}/lib"
          DESTINATION lib/koi/vkd3d-proton)
  install(FILES "${KOI_VKD3D_PROTON_DIR}/LICENSE" DESTINATION lib/koi/vkd3d-proton)
endif()
if(KOI_WEBGPU)
  set(CFG_WEBGPU_INCLUDE "../include/koi/webgpu")
  set(CFG_WEBGPU_LIBS "-lwebgpu_dawn ${KOI_DAWN_SYSLIBS_LINK}")
  install(DIRECTORY "${KOI_DAWN_DIR}/include/webgpu" "${KOI_DAWN_DIR}/include/dawn"
          DESTINATION include/koi/webgpu)
  install(FILES "${KOI_DAWN_LIB}" DESTINATION lib)
endif()
set(CFG_LIBDIR "../lib")
if(KOI_WASM_LIBDIR)
  set(CFG_WASM_LIBDIR "../lib/wasm32")
endif()
set(CFG_LINK_LIBS "${KOI_SYSLIBS_LINK}")
if(CFG_ANGLE_DIR)
  install(FILES "${KOI_ANGLE_DIR}/libEGL.dylib" "${KOI_ANGLE_DIR}/libGLESv2.dylib" DESTINATION lib/koi/angle)
  set(CFG_ANGLE_DIR "../lib/koi/angle")
endif()
configure_file(koicc.cfg.in "${CMAKE_BINARY_DIR}/install/koicc.cfg" @ONLY)
install(TARGETS koicc RUNTIME DESTINATION bin)
install(FILES "${CMAKE_BINARY_DIR}/install/koicc.cfg" DESTINATION bin)
