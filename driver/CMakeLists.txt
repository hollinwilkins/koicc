add_executable(koicc koicc.cpp linkcheck.cpp)
target_compile_options(koicc PRIVATE -Wall -Wextra)

# Link libraries for programs: Dawn and its system dependencies (koicc adds
# the runtime, compiled from koi.h).
list(JOIN KOI_DAWN_SYSLIBS " " KOI_SYSLIBS)
set(KOI_LINK_LIBS "${KOI_DAWN_LIB} ${KOI_SYSLIBS}")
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
set(CFG_WEBGPU_INCLUDE "${KOI_DAWN_DIR}/include")
set(CFG_LIBDIR "${CMAKE_BINARY_DIR}/lib")
set(CFG_WASM_LIBDIR "${KOI_WASM_LIBDIR}")
set(CFG_LINK_LIBS "${KOI_LINK_LIBS}")
configure_file(koicc.cfg.in "${CMAKE_BINARY_DIR}/bin/koicc.cfg" @ONLY)

# Install configuration: paths relative to the directory holding koicc.
set(CFG_DEVICE "koi-device")
set(CFG_PLUGIN "../lib/${KOI_PLUGIN_FILE}")
set(CFG_RESOURCE_DIR "../lib/koi/clang/21")
set(CFG_INCLUDE "../include")
set(CFG_WEBGPU_INCLUDE "../include/koi/webgpu")
install(DIRECTORY "${KOI_DAWN_DIR}/include/webgpu" "${KOI_DAWN_DIR}/include/dawn"
        DESTINATION include/koi/webgpu)
set(CFG_LIBDIR "../lib")
if(KOI_WASM_LIBDIR)
  set(CFG_WASM_LIBDIR "../lib/wasm32")
endif()
set(CFG_LINK_LIBS "-lwebgpu_dawn ${KOI_SYSLIBS}")
install(FILES "${KOI_DAWN_LIB}" DESTINATION lib)
configure_file(koicc.cfg.in "${CMAKE_BINARY_DIR}/install/koicc.cfg" @ONLY)
install(TARGETS koicc RUNTIME DESTINATION bin)
install(FILES "${CMAKE_BINARY_DIR}/install/koicc.cfg" DESTINATION bin)
