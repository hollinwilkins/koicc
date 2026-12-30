// devlink.h - links device code across files (see devlink.cpp).
#pragma once
#include <string>
#include <vector>

namespace koi {
struct DevLinkOptions {
  bool Spirv = false;  // compile each kernel's GLSL to SPIR-V (Vulkan is one of the backends)
  std::string Cache;   // directory for compiled SPIR-V, or empty
  std::string DumpGlsl; // KOI_DUMP_GLSL: save each kernel's assembled GLSL here
  std::string Dxc;      // DXC's libdxcompiler: compile each kernel's HLSL to DXIL (Direct3D 12 is one of the backends)
  std::string DumpHlsl; // KOI_DUMP_HLSL: save each kernel's assembled HLSL here
  std::string Vkd3d;    // vkd3d-shader's library: compile each kernel's HLSL to DXBC (Direct3D 11 is one of the backends)
  unsigned *Kernels = nullptr; // if set, gets the number of kernels and shaders linked
  bool Complete = false; // the inputs are a whole library (koicc --koi-emit): a missing device item is an error
  std::string Header;    // the file's opening comment, if not the default
};
// Reads the notes of Inputs (objects, archives, note files), resolves each
// kernel's device items within them and writes the link file Out, a C file
// that registers the result with the runtime. Prints errors; returns their
// number (Out is written only without errors).
int writeDeviceLink(const std::vector<std::string> &Inputs, const std::string &Out, const DevLinkOptions &O);
} // namespace koi
