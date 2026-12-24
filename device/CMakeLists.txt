# LLVM's static libraries link a static zstd (tools/fetch-deps.sh zstd).
set(KOI_ZSTD_DIR "${KOI_DEPS_DIR}/zstd-1.5.7" CACHE PATH "Static zstd for LLVM")
set(zstd_INCLUDE_DIR "${KOI_ZSTD_DIR}/include" CACHE PATH "")
set(zstd_LIBRARY "${KOI_ZSTD_DIR}/lib/libzstd.a" CACHE FILEPATH "")
find_package(Clang REQUIRED CONFIG PATHS "${KOI_LLVM_DIR}/lib/cmake/clang" NO_DEFAULT_PATH)
message(STATUS "koi-device: LLVM ${LLVM_PACKAGE_VERSION} from ${LLVM_DIR}")
if(NOT LLVM_PACKAGE_VERSION VERSION_EQUAL 21.1.8)
  message(FATAL_ERROR "koi-device needs LLVM 21.1.8 (found ${LLVM_PACKAGE_VERSION})")
endif()

set(KOI_CLANG_RESOURCE_DIR "${KOI_LLVM_DIR}/lib/clang/21" PARENT_SCOPE)

# The device compiler core: attributes, checks, WGSL emitter, stub writer.
set(KOI_DEVICE_SOURCES attrs.cpp emitter.cpp gles.cpp glsl.cpp hlsl.cpp hookc.c hooks.cpp msl.cpp stub.cpp)

function(koi_device_flags tgt)
  target_include_directories(${tgt} SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS})
  target_compile_definitions(${tgt} PRIVATE ${LLVM_DEFINITIONS_LIST} KOI_ABI_VERSION=${KOI_ABI_VERSION})
  # LLVM release builds have no RTTI.
  target_compile_options(${tgt} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti> -Wall -Wno-unused-parameter)
endfunction()

# Standalone binary with Clang statically linked (release form).
# Tint (from Dawn's libwebgpu_dawn.a) validates the generated WGSL at build
# time; a Koi built without WebGPU emits no WGSL and has no Tint.
add_executable(koi-device ${KOI_DEVICE_SOURCES} main.cpp)
koi_device_flags(koi-device)
if(KOI_WEBGPU)
  target_sources(koi-device PRIVATE validate.cpp)
  target_include_directories(koi-device SYSTEM PRIVATE "${KOI_DAWN_DIR}/include/src/tint" tint_shim)
  target_compile_definitions(koi-device PRIVATE TINT_BUILD_WGSL_READER=1)
  target_link_libraries(koi-device PRIVATE "${KOI_DAWN_LIB}" ${KOI_DAWN_SYSLIBS})
endif()
target_compile_definitions(koi-device PRIVATE KOI_DEFAULT_RESOURCE_DIR="${KOI_LLVM_DIR}/lib/clang/21")
# The LTO bitcode in LLVM's static libraries needs the matching lld.
if(APPLE)
  target_link_options(koi-device PRIVATE "--ld-path=${KOI_LLVM_DIR}/bin/ld64.lld")
else()
  target_link_options(koi-device PRIVATE "--ld-path=${KOI_LLVM_DIR}/bin/ld.lld")
  # The ThinLTO cache (see the top-level CMakeLists.txt): a link whose
  # bitcode is unchanged, LLVM's, takes seconds. Entries unused for a week
  # go, and it is kept under 2 GB.
  if(KOI_THINLTO_CACHE)
    target_link_options(koi-device PRIVATE "LINKER:--thinlto-cache-dir=${KOI_THINLTO_CACHE}"
                        "LINKER:--thinlto-cache-policy=prune_after=168h:cache_size_bytes=2g")
  endif()
endif()
target_link_libraries(koi-device PRIVATE clangFrontend clangDriver clangSerialization
  clangParse clangSema clangAnalysis clangEdit clangAST clangLex clangBasic Threads::Threads)
install(TARGETS koi-device RUNTIME DESTINATION bin)
install(DIRECTORY "${KOI_LLVM_DIR}/lib/clang/21/include/" DESTINATION lib/koi/clang/21/include)

# Clang plugin (development form): loaded into a Clang 21 binary with -fplugin.
if(KOI_BUILD_PLUGIN)
  add_library(koi-plugin MODULE ${KOI_DEVICE_SOURCES} plugin.cpp)
  koi_device_flags(koi-plugin)
  set_target_properties(koi-plugin PROPERTIES PREFIX "" OUTPUT_NAME koi-plugin)
  if(APPLE) # Clang's symbols come from the clang that loads it
    set_target_properties(koi-plugin PROPERTIES SUFFIX ".dylib")
    target_link_options(koi-plugin PRIVATE -undefined dynamic_lookup)
  endif()
  install(TARGETS koi-plugin LIBRARY DESTINATION lib)
endif()
