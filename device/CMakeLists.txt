# LLVM's static libraries link a static zstd (tools/fetch-deps.sh zstd).
set(CWUA_ZSTD_DIR "${CWUA_DEPS_DIR}/zstd-1.5.7" CACHE PATH "Static zstd for LLVM")
set(zstd_INCLUDE_DIR "${CWUA_ZSTD_DIR}/include" CACHE PATH "")
set(zstd_LIBRARY "${CWUA_ZSTD_DIR}/lib/libzstd.a" CACHE FILEPATH "")
find_package(Clang REQUIRED CONFIG PATHS "${CWUA_LLVM_DIR}/lib/cmake/clang" NO_DEFAULT_PATH)
message(STATUS "cwua-device: LLVM ${LLVM_PACKAGE_VERSION} from ${LLVM_DIR}")
if(NOT LLVM_PACKAGE_VERSION VERSION_EQUAL 21.1.8)
  message(FATAL_ERROR "cwua-device needs LLVM 21.1.8 (found ${LLVM_PACKAGE_VERSION})")
endif()

set(CWUA_CLANG_RESOURCE_DIR "${CWUA_LLVM_DIR}/lib/clang/21" PARENT_SCOPE)

# The device compiler core: attributes, checks, WGSL emitter, stub writer.
set(CWUA_DEVICE_SOURCES attrs.cpp emitter.cpp stub.cpp)

function(cwua_device_flags tgt)
  target_include_directories(${tgt} SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS})
  target_compile_definitions(${tgt} PRIVATE ${LLVM_DEFINITIONS_LIST})
  # LLVM release builds have no RTTI.
  target_compile_options(${tgt} PRIVATE -fno-rtti -Wall -Wno-unused-parameter)
endfunction()

# Standalone binary with Clang statically linked (release form).
# Tint (from Dawn's libwebgpu_dawn.a) validates the generated WGSL at build time.
add_executable(cwua-device ${CWUA_DEVICE_SOURCES} main.cpp validate.cpp)
cwua_device_flags(cwua-device)
target_include_directories(cwua-device SYSTEM PRIVATE "${CWUA_DAWN_DIR}/include/src/tint" tint_shim)
target_compile_definitions(cwua-device PRIVATE TINT_BUILD_WGSL_READER=1)
target_compile_definitions(cwua-device PRIVATE CWUA_DEFAULT_RESOURCE_DIR="${CWUA_LLVM_DIR}/lib/clang/21")
if(EXISTS "${CWUA_LLVM_DIR}/cwua-ld/ld.lld")
  target_link_options(cwua-device PRIVATE "--ld-path=${CWUA_LLVM_DIR}/cwua-ld/ld.lld")
else()
  target_link_options(cwua-device PRIVATE -fuse-ld=lld)
endif()
target_link_libraries(cwua-device PRIVATE clangFrontend clangDriver clangSerialization
  clangParse clangSema clangAnalysis clangEdit clangAST clangLex clangBasic
  "${CWUA_DAWN_DIR}/lib64/libwebgpu_dawn.a" dl)
install(TARGETS cwua-device RUNTIME DESTINATION bin)
install(DIRECTORY "${CWUA_LLVM_DIR}/lib/clang/21/include/" DESTINATION lib/cwua/clang/21/include)

# Clang plugin (development form): loaded into a Clang 21 binary with -fplugin.
if(CWUA_BUILD_PLUGIN)
  add_library(cwua-plugin MODULE ${CWUA_DEVICE_SOURCES} plugin.cpp)
  cwua_device_flags(cwua-plugin)
  set_target_properties(cwua-plugin PROPERTIES PREFIX "" OUTPUT_NAME cwua-plugin)
  install(TARGETS cwua-plugin LIBRARY DESTINATION lib)
endif()
