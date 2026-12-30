# Builds DXVK (Direct3D 11 on Vulkan) as Linux libraries with CMake, for
# Koi's Direct3D 11 backend (M32): libdxvk_dxgi.so and libdxvk_d3d11.so.
# DXVK's own build is Meson; this file follows its meson.build files for a
# release build of DXGI and D3D11 on Linux (DXVK Native), with SDL3 as the
# window system (DXVK loads libSDL3.so.0 at run time, from beside it), and
# without D3D8, D3D9 and D3D10's own library. Source lists are read from the
# meson.build files, so a new DXVK release needs no edits here unless its
# layout changes.
#   cmake -S tools/dxvk -B <build> -DDXVK_SOURCE=<DXVK source, with submodules>
#         -DSDL3_INCLUDE=<SDL3's include directory> -DGLSLANG=<glslang>
# tools/fetch-deps.sh d3d11 runs it and installs into its cache.
cmake_minimum_required(VERSION 3.20)
project(koi-dxvk C CXX)

set(DXVK_SOURCE "" CACHE PATH "DXVK's source tree, with its submodules")
set(DXVK_VERSION "2.7.1" CACHE STRING "DXVK's version")
set(SDL3_INCLUDE "" CACHE PATH "SDL3's include directory (headers only: DXVK loads SDL3 at run time)")
find_program(GLSLANG NAMES glslang glslangValidator REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)
set(S "${DXVK_SOURCE}")
if(NOT EXISTS "${S}/src/d3d11/meson.build" OR NOT EXISTS "${S}/include/vulkan/include/vulkan/vulkan.h")
  message(FATAL_ERROR "DXVK_SOURCE (${S}) is not a DXVK source tree with its submodules")
endif()
if(NOT EXISTS "${SDL3_INCLUDE}/SDL3/SDL_vulkan.h")
  message(FATAL_ERROR "SDL3_INCLUDE (${SDL3_INCLUDE}) has no SDL3/SDL_vulkan.h")
endif()
set(G "${CMAKE_CURRENT_BINARY_DIR}/gen")
file(MAKE_DIRECTORY "${G}")

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The quoted file names a meson.build lists with the given extensions.
function(meson_files out dir regex)
  file(READ "${S}/${dir}/meson.build" m)
  string(REGEX MATCHALL "'[^']+\\.(${regex})'" q "${m}")
  set(r)
  foreach(f ${q})
    string(REPLACE "'" "" f "${f}")
    list(APPEND r "${S}/${dir}/${f}")
  endforeach()
  set(${out} ${r} PARENT_SCOPE)
endfunction()

# glslang's SPIR-V as C headers, named after each shader.
function(glsl_headers out)
  set(r)
  foreach(sh ${ARGN})
    get_filename_component(base "${sh}" NAME_WE)
    add_custom_command(OUTPUT "${G}/${base}.h"
      COMMAND "${GLSLANG}" --quiet --target-env vulkan1.3 --vn ${base} "${sh}" -o "${G}/${base}.h"
      DEPENDS "${sh}" VERBATIM)
    list(APPEND r "${G}/${base}.h")
  endforeach()
  set(${out} ${r} PARENT_SCOPE)
endfunction()

file(WRITE "${G}/version.h" "#pragma once\n#define DXVK_VERSION \"v${DXVK_VERSION}\"\n")
file(WRITE "${G}/buildenv.h" "#pragma once\n#define DXVK_TARGET \"x86_64\"\n#define DXVK_COMPILER \"${CMAKE_CXX_COMPILER_ID}\"\n#define DXVK_COMPILER_VERSION \"${CMAKE_CXX_COMPILER_VERSION}\"\n")

set(dxvk_includes "${G}" "${S}/include" "${S}/include/vulkan/include" "${S}/include/spirv/include"
  "${S}/include/native" "${S}/include/native/windows" "${S}/include/native/directx")
add_compile_options(-msse -msse2 -msse3 -mfpmath=sse -w)
add_compile_definitions(DXVK_WSI_SDL3)

# libdisplay-info (EDID parsing for DXVK's window system), a Meson subproject.
set(DI "${S}/subprojects/libdisplay-info")
add_custom_command(OUTPUT "${G}/pnp-id-table.c"
  COMMAND Python3::Interpreter "${DI}/tool/gen-search-table.py" "${DI}/pnp.ids" "${G}/pnp-id-table.c" pnp_id_table
  DEPENDS "${DI}/pnp.ids" VERBATIM)
add_library(display-info STATIC "${DI}/cta.c" "${DI}/displayid.c" "${DI}/dmt-table.c" "${DI}/edid.c"
  "${DI}/gtf.c" "${DI}/info.c" "${DI}/log.c" "${DI}/memory-stream.c" "${G}/pnp-id-table.c")
target_include_directories(display-info PUBLIC "${DI}/include")
target_compile_definitions(display-info PRIVATE _POSIX_C_SOURCE=200809L static_array=static)

meson_files(util_src src/util "cpp|c")
meson_files(spirv_src src/spirv "cpp")
meson_files(vkcommon_src src/vulkan "cpp")
meson_files(wsi_src src/wsi "cpp")
meson_files(dxbc_src src/dxbc "cpp")
meson_files(dxvk_src src/dxvk "cpp")
list(FILTER dxvk_src EXCLUDE REGEX "dxvk_open(vr|xr)\\.cpp$") # Windows only
meson_files(dxvk_shaders src/dxvk "frag|vert|comp|geom")
glsl_headers(dxvk_shader_headers ${dxvk_shaders})
meson_files(dxgi_src src/dxgi "cpp")
meson_files(d3d11_all src/d3d11 "cpp")
meson_files(d3d11_shaders src/d3d11 "frag|vert|comp|geom")
glsl_headers(d3d11_shader_headers ${d3d11_shaders})

# Meson puts each target's source directory on its include path, and DXVK's
# sources include "../util/..." from it.
add_library(util STATIC ${util_src})
target_include_directories(util PUBLIC ${dxvk_includes} PRIVATE "${S}/src/util")
add_library(spirv STATIC ${spirv_src})
target_include_directories(spirv PRIVATE ${dxvk_includes} "${S}/src/spirv")
add_library(vkcommon STATIC ${vkcommon_src})
target_include_directories(vkcommon PRIVATE ${dxvk_includes} "${S}/src/vulkan")
add_library(wsi STATIC ${wsi_src})
target_include_directories(wsi PRIVATE ${dxvk_includes} "${S}/src/wsi" "${SDL3_INCLUDE}")
target_link_libraries(wsi PRIVATE display-info)
add_library(dxvk-core STATIC ${dxvk_src} ${dxvk_shader_headers})
target_include_directories(dxvk-core PRIVATE "${S}/src/dxvk" PUBLIC ${dxvk_includes})
target_link_libraries(dxvk-core PUBLIC util spirv vkcommon wsi display-info Threads::Threads ${CMAKE_DL_LIBS})
target_link_libraries(dxvk-core PUBLIC display-info Threads::Threads ${CMAKE_DL_LIBS})
add_library(dxbc STATIC ${dxbc_src})
target_include_directories(dxbc PRIVATE ${dxvk_includes} "${S}/src/dxbc")

set(link_opts -static-libgcc -static-libstdc++)
add_library(dxvk_dxgi SHARED ${dxgi_src})
target_include_directories(dxvk_dxgi PRIVATE "${S}/src/dxgi")
target_link_libraries(dxvk_dxgi PRIVATE dxvk-core)
target_link_options(dxvk_dxgi PRIVATE ${link_opts} "-Wl,--version-script,${S}/src/dxgi/dxgi.sym")
add_library(dxvk_d3d11 SHARED ${d3d11_all} ${d3d11_shader_headers})
target_include_directories(dxvk_d3d11 PRIVATE "${S}/src/d3d11")
target_link_libraries(dxvk_d3d11 PRIVATE dxvk_dxgi dxbc dxvk-core)
target_link_options(dxvk_d3d11 PRIVATE ${link_opts} "-Wl,--version-script,${S}/src/d3d11/d3d11.sym")
# DXVK's soname (libdxvk_d3d11.so.0) and $ORIGIN, so each finds the other
# and libSDL3.so.0 beside it.
string(REPLACE "." ";" v "${DXVK_VERSION}")
list(GET v 0 v0)
list(GET v 1 v1)
list(GET v 2 v2)
foreach(n 1 2)
  if(v${n} LESS 10)
    set(v${n} "0${v${n}}")
  endif()
endforeach()
set_target_properties(dxvk_dxgi dxvk_d3d11 PROPERTIES VERSION "0.${v0}${v1}${v2}" SOVERSION 0
  BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")

include(GNUInstallDirs)
install(TARGETS dxvk_dxgi dxvk_d3d11 LIBRARY DESTINATION lib)
install(DIRECTORY "${S}/include/native/directx/" "${S}/include/native/windows/" DESTINATION include/dxvk
  PATTERN ".git" EXCLUDE)
install(FILES "${S}/include/native/wsi/native_wsi.h" "${S}/include/native/wsi/native_sdl3.h"
  "${S}/include/native/wsi/native_sdl2.h" "${S}/include/native/wsi/native_glfw.h" DESTINATION include/dxvk/wsi)
