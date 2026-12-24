# Builds vkd3d-proton (D3D12 on Vulkan) as Linux libraries with CMake, for
# Koi's D3D12 backend (M31). vkd3d-proton's own build is Meson; this file
# follows its meson.build files for a release build on Linux, without the
# tests, demos and optional debugging features.
#   cmake -S tools/vkd3d-proton -B <build> -DVKD3D_SOURCE=<vkd3d-proton source>
#         -DWIDL=<widl> -DGLSLANG=<glslang>
# tools/fetch-deps.sh d3d12 runs it and installs into its cache.
cmake_minimum_required(VERSION 3.20)
project(koi-vkd3d-proton C CXX)

set(VKD3D_SOURCE "" CACHE PATH "vkd3d-proton's source tree, with its submodules")
set(VKD3D_VERSION "3.2.0" CACHE STRING "vkd3d-proton's version")
find_program(WIDL NAMES widl x86_64-w64-mingw32-widl widl-stable REQUIRED)
find_program(GLSLANG NAMES glslang glslangValidator REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)
if(NOT EXISTS "${VKD3D_SOURCE}/libs/vkd3d/meson.build")
  message(FATAL_ERROR "VKD3D_SOURCE (${VKD3D_SOURCE}) is not a vkd3d-proton source tree")
endif()
set(S "${VKD3D_SOURCE}")
set(G "${CMAKE_CURRENT_BINARY_DIR}/gen")
file(MAKE_DIRECTORY "${G}")

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# dxil-spirv (DXIL to SPIR-V) has its own CMake build.
set(DXIL_SPIRV_CLI OFF CACHE BOOL "" FORCE)
add_subdirectory("${S}/subprojects/dxil-spirv" dxil-spirv EXCLUDE_FROM_ALL)

# D3D12's C headers, from its IDL.
set(idl vkd3d_d3d12 vkd3d_d3d12sdklayers vkd3d_d3dcommon vkd3d_dxcapi vkd3d_dxgi
  vkd3d_dxgi1_2 vkd3d_dxgi1_3 vkd3d_dxgi1_4 vkd3d_dxgi1_5 vkd3d_dxgibase vkd3d_dxgiformat
  vkd3d_dxgitype vkd3d_swapchain_factory vkd3d_command_list_vkd3d_ext
  vkd3d_command_queue_vkd3d_ext vkd3d_device_vkd3d_ext vkd3d_core_interface)
set(idl_headers)
foreach(f ${idl})
  add_custom_command(OUTPUT "${G}/${f}.h"
    COMMAND "${WIDL}" -h -o "${G}/${f}.h" "${S}/include/${f}.idl"
    DEPENDS "${S}/include/${f}.idl" WORKING_DIRECTORY "${S}/include" VERBATIM)
  list(APPEND idl_headers "${G}/${f}.h")
endforeach()

# vkd3d-proton's internal shaders, as SPIR-V in C headers.
file(READ "${S}/libs/vkd3d/meson.build" vkd3d_meson)
string(REGEX MATCHALL "'shaders/[a-z0-9_]+\\.(comp|frag|vert|geom)'" shaders "${vkd3d_meson}")
set(shader_headers)
foreach(q ${shaders})
  string(REPLACE "'" "" sh "${q}")
  get_filename_component(base "${sh}" NAME_WE)
  add_custom_command(OUTPUT "${G}/${base}.h"
    COMMAND "${GLSLANG}" -V --target-env vulkan1.3 --vn ${base} "${S}/libs/vkd3d/${sh}" -o "${G}/${base}.h" --quiet
    DEPENDS "${S}/libs/vkd3d/${sh}" VERBATIM)
  list(APPEND shader_headers "${G}/${base}.h")
endforeach()

# The application databases, and the build and version headers.
add_custom_command(OUTPUT "${G}/vkd3d_proton_app_workarounds.h"
  COMMAND Python3::Interpreter "${S}/programs/generate_app_workarounds.py" --output "${G}/vkd3d_proton_app_workarounds.h" "${S}/libs/vkd3d/vkd3d_proton_app_workarounds.json"
  DEPENDS "${S}/libs/vkd3d/vkd3d_proton_app_workarounds.json" VERBATIM)
add_custom_command(OUTPUT "${G}/vkd3d_proton_app_db.h"
  COMMAND Python3::Interpreter "${S}/programs/generate_app_db.py" --output "${G}/vkd3d_proton_app_db.h" "${S}/libs/vkd3d/vkd3d_proton_app_db.txt"
  DEPENDS "${S}/libs/vkd3d/vkd3d_proton_app_db.txt" VERBATIM)
file(READ "${S}/vkd3d_build.h.in" t)
string(REPLACE "@VCS_TAG@" "12345678" t "${t}")
file(WRITE "${G}/vkd3d_build.h" "${t}")
file(READ "${S}/vkd3d_version.h.in" t)
string(REPLACE "@VCS_TAG@" "${VKD3D_VERSION}" t "${t}")
file(WRITE "${G}/vkd3d_version.h" "${t}")

set(incs "${G}" "${S}/include/private" "${S}/include"
  "${S}/khronos/Vulkan-Headers/include" "${S}/khronos/SPIRV-Headers/include")
set(defs _GNU_SOURCE "PACKAGE_VERSION=\"${VKD3D_VERSION}\"" VKD3D_NO_TRACE_MESSAGES)
set(copts -fvisibility=hidden -msse -msse2 -Wno-format-truncation
  -Wno-missing-field-initializers -Wno-unused-parameter)

function(vkd3d_lib name type dir)
  set(srcs)
  foreach(f ${ARGN})
    list(APPEND srcs "${S}/libs/${dir}/${f}")
  endforeach()
  add_library(${name} ${type} ${srcs})
  target_include_directories(${name} PRIVATE ${incs} "${S}/libs/vkd3d-shader")
  target_compile_definitions(${name} PRIVATE ${defs})
  target_compile_options(${name} PRIVATE ${copts})
endfunction()

vkd3d_lib(vkd3d_common STATIC vkd3d-common debug.c memory.c utf8.c profiling.c string.c file_utils.c platform.c)
target_sources(vkd3d_common PRIVATE ${idl_headers})
target_link_libraries(vkd3d_common PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

vkd3d_lib(vkd3d_shader STATIC vkd3d-shader checksum.c dxil.c dxbc.c vkd3d_shader_main.c 3rdparty/md5/md5.c)
target_sources(vkd3d_shader PRIVATE ${idl_headers})
target_include_directories(vkd3d_shader PRIVATE "${S}/subprojects/dxil-spirv")
target_link_libraries(vkd3d_shader PUBLIC vkd3d_common dxil-spirv-c-static)

vkd3d_lib(vkd3d STATIC vkd3d bundle.c cache.c command.c command_list_vkd3d_ext.c
  command_queue_vkd3d_ext.c d3dkmt.c device.c device_workarounds.c device_vkd3d_ext.c heap.c
  memory.c meta.c meta_commands.c resource.c state.c utils.c debug_ring.c va_map.c vkd3d_main.c
  raytracing_pipeline.c state_object_common.c acceleration_structure.c opacity_micromap.c
  swapchain.c queue_timeline.c address_binding_tracker.c workgraphs.c)
target_sources(vkd3d PRIVATE ${idl_headers} ${shader_headers}
  "${G}/vkd3d_proton_app_workarounds.h" "${G}/vkd3d_proton_app_db.h")
target_link_libraries(vkd3d PUBLIC vkd3d_shader vkd3d_common)

vkd3d_lib(vkd3d-proton-d3d12core SHARED d3d12core debug.c main.c)
target_link_libraries(vkd3d-proton-d3d12core PRIVATE vkd3d)
vkd3d_lib(vkd3d-proton-d3d12 SHARED d3d12 main.c)
target_link_libraries(vkd3d-proton-d3d12 PRIVATE vkd3d_common)
set_target_properties(vkd3d-proton-d3d12 vkd3d-proton-d3d12core PROPERTIES
  INSTALL_RPATH "$ORIGIN" BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}")

install(TARGETS vkd3d-proton-d3d12 vkd3d-proton-d3d12core LIBRARY DESTINATION lib)
install(FILES ${idl_headers} "${S}/include/vkd3d_vk_includes.h" "${S}/include/vkd3d_types.h"
  "${S}/include/vkd3d_win32.h" "${S}/include/vkd3d_windows.h" DESTINATION include)
install(FILES "${S}/LICENSE" DESTINATION .)
