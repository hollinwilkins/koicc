// cwua_device.h - shared declarations for the CWUA device compiler.
//
// The device compiler runs as a Clang frontend action over a whole C
// translation unit (with __CWUA_DEVICE__ defined). It
//   - checks the host/device rules,
//   - translates device functions and kernels to WGSL, and
//   - writes a C "stub" file holding the WGSL, a registration constructor,
//     kernel launch stubs and link anchors (see include/cwua/internal.h).
// It is built both as a Clang plugin (plugin.cpp) and as a standalone binary
// with Clang linked in (main.cpp).
#pragma once

#include "clang/AST/ASTConsumer.h"
#include "clang/Frontend/CompilerInstance.h"
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace cwua {

// Annotation names attached by the attribute handlers (attrs.cpp).
extern const char NDevice[], NHost[], NCompute[], NWorkgroupSize[];

enum Kind { KHost, KDevice, KHostDevice, KCompute };
Kind kindOf(const clang::FunctionDecl *FD);
bool hasAnnotation(const clang::FunctionDecl *FD, llvm::StringRef Prefix, std::string *Out = nullptr);
inline bool onDevice(Kind K) { return K != KHost; }
inline bool onHost(Kind K) { return K == KHost || K == KHostDevice; }

// One kernel parameter as described to the runtime (cwua__param).
struct ParamInfo {
  std::string Name;
  bool Buffer = false;
  std::string WgslType; // buffer: element type; scalar: value type
  std::string CType;    // C type used for the parameter in the launch stub
  unsigned Size = 0, Align = 0, Offset = 0;
};

struct KernelInfo {
  std::string Name, Deps, Body, ArgsDecl;
  unsigned Wg[3] = {1, 1, 1};
  std::vector<ParamInfo> Params;
  unsigned ArgsSize = 0;
};

// Everything the stub writer needs from one translation unit.
struct TuOutput {
  std::string Source, TuHash;
  std::map<std::string, std::string> Structs;            // wgsl name -> text
  std::vector<std::pair<std::string, std::string>> Fns;  // wgsl name -> text
  std::map<std::string, std::string> FnDeps;             // wgsl name -> comma deps
  std::set<std::string> DefinedExtern, UsedExtern;       // C names of external device fns
  std::vector<KernelInfo> Kernels;
};

bool writeStub(const TuOutput &T, const std::string &Path, std::string &Err);

std::unique_ptr<clang::ASTConsumer> createConsumer(clang::CompilerInstance &CI, std::string OutPath);

} // namespace cwua
