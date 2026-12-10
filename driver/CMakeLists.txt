add_executable(cwuacc cwuacc.cpp linkcheck.cpp)
target_compile_options(cwuacc PRIVATE -Wall -Wextra)

# Link libraries for programs: Dawn and its system dependencies (cwuacc adds
# the runtime, compiled from cwua.h).
get_target_property(CWUA_DAWN_LIB dawn::webgpu_dawn IMPORTED_LOCATION_RELEASE)
set(CWUA_LINK_LIBS "${CWUA_DAWN_LIB} -lpthread -ldl -lrt -lm")

# Build-tree configuration: absolute paths.
set(CFG_DEVICE "${CMAKE_BINARY_DIR}/bin/cwua-device")
set(CFG_PLUGIN "${CMAKE_BINARY_DIR}/lib/cwua-plugin.so")
set(CFG_RESOURCE_DIR "${CWUA_CLANG_RESOURCE_DIR}")
set(CFG_INCLUDE "${CMAKE_BINARY_DIR}/include")
set(CFG_WEBGPU_INCLUDE "${CWUA_DAWN_DIR}/include")
set(CFG_LIBDIR "${CMAKE_BINARY_DIR}/lib")
set(CFG_WASM_LIBDIR "${CWUA_WASM_LIBDIR}")
set(CFG_LINK_LIBS "${CWUA_LINK_LIBS}")
configure_file(cwuacc.cfg.in "${CMAKE_BINARY_DIR}/bin/cwuacc.cfg" @ONLY)

# Install configuration: paths relative to the directory holding cwuacc.
set(CFG_DEVICE "cwua-device")
set(CFG_PLUGIN "../lib/cwua-plugin.so")
set(CFG_RESOURCE_DIR "../lib/cwua/clang/21")
set(CFG_INCLUDE "../include")
set(CFG_WEBGPU_INCLUDE "../include/cwua/webgpu")
install(DIRECTORY "${CWUA_DAWN_DIR}/include/webgpu" "${CWUA_DAWN_DIR}/include/dawn"
        DESTINATION include/cwua/webgpu)
set(CFG_LIBDIR "../lib")
if(CWUA_WASM_LIBDIR)
  set(CFG_WASM_LIBDIR "../lib/wasm32")
endif()
set(CFG_LINK_LIBS "-lwebgpu_dawn -lpthread -ldl -lrt -lm")
install(FILES "${CWUA_DAWN_LIB}" DESTINATION lib)
configure_file(cwuacc.cfg.in "${CMAKE_BINARY_DIR}/install/cwuacc.cfg" @ONLY)
install(TARGETS cwuacc RUNTIME DESTINATION bin)
install(FILES "${CMAKE_BINARY_DIR}/install/cwuacc.cfg" DESTINATION bin)
