// cwua_device.h - shared declarations for the CWUA device compiler.
//
// The device compiler runs as a Clang frontend action over a whole C
// translation unit (with __CWUA_DEVICE__ defined). It
//   - checks the host/device rules,
//   - translates device functions and kernels to WGSL,
//   - validates each kernel whose call graph is complete in the file with
//     Tint (standalone binary only), mapping errors back to C lines, and
//   - writes a C "stub" file holding the WGSL, a registration constructor,
//     kernel launch stubs and link anchors (see include/cwua/internal.h).
// It is built both as a Clang plugin (plugin.cpp) and as a standalone binary
// with Clang linked in (main.cpp).
//
// Generated WGSL lines end in a "// file.c:LINE:COL" marker naming the C
// construct they came from, so WGSL errors (from Tint here, or from the
// browser or Dawn at run time) point back at C source.
#pragma once

#include "clang/AST/ASTConsumer.h"
#include "clang/Frontend/CompilerInstance.h"
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace cwua {

// Annotation names attached by the attribute handlers (attrs.cpp) and by the
// declarations in cwua.h / cwua/vec.h.
extern const char NDevice[], NHost[], NCompute[], NWorkgroupSize[], NWorkgroup[], NIntrinsic[];

enum Kind { KHost, KDevice, KHostDevice, KCompute };
Kind kindOf(const clang::FunctionDecl *FD);
bool hasAnnotation(const clang::Decl *D, llvm::StringRef Prefix, std::string *Out = nullptr);
inline bool onDevice(Kind K) { return K != KHost; }
inline bool onHost(Kind K) { return K == KHost || K == KHostDevice; }

// Must match enum cwua__flags in include/cwua/internal.h.
enum : unsigned { FlagF16 = 1, FlagNoImmediates = 2, FlagUniformStd = 4, FlagTemplate = 8 };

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
  unsigned ArgsSize = 0, Flags = 0;
  clang::SourceLocation Loc;
};

// A named piece of module-scope WGSL (cwua__item).
struct Item {
  std::string Name, Deps, Wgsl;
  unsigned Flags = 0;
};

// Everything the stub writer needs from one translation unit.
struct TuOutput {
  std::string Source, TuHash;
  std::map<std::string, Item> Structs;             // by WGSL name (merged across files)
  std::vector<Item> Items;                         // functions, constants, workgroup variables
  std::set<std::string> DefinedExtern, UsedExtern; // C names of external device functions
  std::vector<KernelInfo> Kernels;
  std::string StubTypes; // C definitions of struct types used by launch stubs
};

bool writeStub(const TuOutput &T, const std::string &Path, std::string &Err);

// WGSL validation (Tint). Set by validate.cpp when it is linked in.
struct WgslDiag {
  bool Error; // else a note
  unsigned Line, Col;
  std::string Msg;
};
using WgslValidator = bool (*)(const std::string &Src, std::vector<WgslDiag> &Diags);
extern WgslValidator Validator;

std::unique_ptr<clang::ASTConsumer> createConsumer(clang::CompilerInstance &CI, std::string OutPath);

} // namespace cwua
