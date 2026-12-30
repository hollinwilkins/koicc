# Builds vkd3d's libvkd3d-shader (Wine's shader compiler: HLSL to DXBC, as
# Windows' d3dcompiler does) as a Linux library with CMake, for Koi's
# Direct3D 11 backend (M32), whose link step and hooks compile HLSL with it.
# vkd3d's own build is autotools; this file follows its Makefile.am for
# libvkd3d-shader alone (not libvkd3d, vkd3d-utils or the tools).
#   cmake -S tools/vkd3d-shader -B <build> -DVKD3D_SOURCE=<vkd3d release source>
#         -DSPIRV_HEADERS=<SPIRV-Headers' include> -DVULKAN_HEADERS=<Vulkan headers' include>
#         -DBISON=<bison> -DFLEX=<flex>
# tools/fetch-deps.sh d3d11 runs it and installs into its cache.
cmake_minimum_required(VERSION 3.20)
project(koi-vkd3d-shader C)

set(VKD3D_SOURCE "" CACHE PATH "vkd3d's release source tree")
set(VKD3D_VERSION "2.2" CACHE STRING "vkd3d's version")
set(SPIRV_HEADERS "" CACHE PATH "SPIRV-Headers' include directory")
set(VULKAN_HEADERS "" CACHE PATH "the Vulkan headers' include directory (vkd3d.h includes vulkan.h)")
find_program(BISON NAMES bison REQUIRED)
find_program(FLEX NAMES flex REQUIRED)
find_package(Threads REQUIRED)
if(NOT EXISTS "${VKD3D_SOURCE}/libs/vkd3d-shader/hlsl.y")
  message(FATAL_ERROR "VKD3D_SOURCE (${VKD3D_SOURCE}) is not a vkd3d source tree")
endif()
if(NOT EXISTS "${SPIRV_HEADERS}/spirv/unified1/spirv.h")
  message(FATAL_ERROR "SPIRV_HEADERS (${SPIRV_HEADERS}) has no spirv/unified1/spirv.h")
endif()
set(S "${VKD3D_SOURCE}")
set(G "${CMAKE_CURRENT_BINARY_DIR}/gen")
file(MAKE_DIRECTORY "${G}/private")

set(CMAKE_C_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# What configure finds on Linux with gcc or clang.
file(WRITE "${G}/config.h" "#define HAVE_ATOMIC_EXCHANGE_N 1
#define HAVE_BUILTIN_ADD_OVERFLOW 1
#define HAVE_BUILTIN_CLZ 1
#define HAVE_BUILTIN_CTZ 1
#define HAVE_BUILTIN_POPCOUNT 1
#define HAVE_DECL_PROGRAM_INVOCATION_NAME 1
#define HAVE_DLFCN_H 1
#define HAVE_GETTID 1
#define HAVE_PTHREAD_H 1
#define HAVE_PTHREAD_SETNAME_NP_2 1
#define HAVE_SPIRV_UNIFIED1_GLSL_STD_450_H 1
#define HAVE_SPIRV_UNIFIED1_SPIRV_H 1
#define HAVE_STRTOF_L 1
#define HAVE_SYNC_ADD_AND_FETCH 1
#define HAVE_SYNC_BOOL_COMPARE_AND_SWAP 1
#define HAVE_UNISTD_H 1
#define PACKAGE_NAME \"vkd3d\"
#define PACKAGE_STRING \"vkd3d ${VKD3D_VERSION}\"
#define PACKAGE_VERSION \"${VKD3D_VERSION}\"
")
file(WRITE "${G}/private/vkd3d_version.h" "#define VKD3D_VCS_ID \"\"\n")

# The HLSL and preprocessor parsers.
set(parsers)
foreach(p hlsl preproc)
  add_custom_command(OUTPUT "${G}/${p}.tab.c" "${G}/${p}.tab.h"
    COMMAND "${BISON}" -d -o "${G}/${p}.tab.c" "${S}/libs/vkd3d-shader/${p}.y"
    DEPENDS "${S}/libs/vkd3d-shader/${p}.y" VERBATIM)
  add_custom_command(OUTPUT "${G}/${p}.yy.c"
    COMMAND "${FLEX}" -o "${G}/${p}.yy.c" "${S}/libs/vkd3d-shader/${p}.l"
    DEPENDS "${S}/libs/vkd3d-shader/${p}.l" VERBATIM)
  list(APPEND parsers "${G}/${p}.tab.c" "${G}/${p}.yy.c")
endforeach()

set(common blob debug error memory string)
list(TRANSFORM common PREPEND "${S}/libs/vkd3d-common/")
list(TRANSFORM common APPEND ".c")
# libvkd3d_shader_la_SOURCES in Makefile.am.
set(shader_src checksum d3d_asm d3dbc dxbc dxil fx glsl hlsl hlsl_codegen hlsl_constant_ops ir msl spirv tpf
  vkd3d_shader_main)
list(TRANSFORM shader_src PREPEND "${S}/libs/vkd3d-shader/")
list(TRANSFORM shader_src APPEND ".c")

add_library(vkd3d-shader SHARED ${common} ${shader_src} ${parsers})
target_include_directories(vkd3d-shader PRIVATE "${G}" "${G}/private" "${S}/include" "${S}/include/private"
  "${S}/libs/vkd3d-shader" "${SPIRV_HEADERS}" "${VULKAN_HEADERS}")
target_compile_definitions(vkd3d-shader PRIVATE HAVE_CONFIG_H LIBVKD3D_SHADER_SOURCE
  VKD3D_DEBUG_ENV=VKD3D_SHADER_DEBUG _WIN32_WINNT=0x0600 _GNU_SOURCE
  # (TRACE formats its arguments, debug strings included, even when nothing
  # traces: compiled out, as a release build does)
  VKD3D_NO_TRACE_MESSAGES)
target_compile_options(vkd3d-shader PRIVATE -w -fvisibility=hidden)
target_link_libraries(vkd3d-shader PRIVATE Threads::Threads m)
set_target_properties(vkd3d-shader PROPERTIES OUTPUT_NAME vkd3d-shader VERSION 1 SOVERSION 1)
include(GNUInstallDirs)
install(TARGETS vkd3d-shader LIBRARY DESTINATION lib)
install(FILES "${S}/include/vkd3d_shader.h" "${S}/include/vkd3d_types.h" DESTINATION include/vkd3d)
