// main.cpp - cwua-device as a standalone program (release form).
//
//   cwua-device [-cwua-out=foo.stub.c] [clang driver flags] foo.c
//
// Takes ordinary clang driver flags, always adds -fsyntax-only,
// -D__CWUA_DEVICE__ and native half-precision arithmetic, and runs the CWUA device pass in-process. Without
// -cwua-out only diagnostics are produced (useful with -Xclang -verify).
#include "cwua_device.h"
#include "clang/Basic/DiagnosticOptions.h"
#include "clang/Basic/Version.h"
#include "clang/Frontend/CompilerInvocation.h"
#include "clang/Frontend/FrontendAction.h"
#include "clang/Frontend/TextDiagnosticPrinter.h"
#include "clang/Frontend/Utils.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Support/raw_ostream.h"

using namespace clang;

namespace {
class Action : public ASTFrontendAction {
  std::string Out;

public:
  explicit Action(std::string Out) : Out(std::move(Out)) {}
  std::unique_ptr<ASTConsumer> CreateASTConsumer(CompilerInstance &CI, StringRef) override {
    return cwua::createConsumer(CI, Out);
  }
};
} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM X(argc, argv);
  std::string Out;
  bool HaveResourceDir = false;
  std::vector<const char *> Args = {"clang"};
  for (int i = 1; i < argc; ++i) {
    StringRef A = argv[i];
    if (A.starts_with("-resource-dir")) HaveResourceDir = true;
    if (A.consume_front("-cwua-out=")) Out = A.str();
    else if (A == "--version") {
      llvm::outs() << "cwua-device (CWUA) using Clang " << CLANG_VERSION_STRING << "\n";
      return 0;
    } else Args.push_back(argv[i]);
  }
  // Clang's own headers (stddef.h, ...): installed next to the binary, or the
  // LLVM tree this binary was built against.
  std::string ResourceDir;
  if (!HaveResourceDir) {
    llvm::SmallString<256> P(llvm::sys::path::parent_path(
        llvm::sys::fs::getMainExecutable(argv[0], (void *)&main)));
    llvm::sys::path::append(P, "..", "lib", "cwua");
    llvm::sys::path::append(P, "clang", "21");
    ResourceDir = llvm::sys::fs::is_directory(P + "/include") ? P.str().str() : CWUA_DEFAULT_RESOURCE_DIR;
    Args.push_back("-resource-dir");
    Args.push_back(ResourceDir.c_str());
  }
  Args.push_back("-fsyntax-only");
  Args.push_back("-D__CWUA_DEVICE__");
  // cwua_half is __fp16 on targets without _Float16 (wasm32); make it a real
  // arithmetic type there, like _Float16.
  for (const char *A : {"-Xclang", "-fnative-half-type", "-Xclang", "-fnative-half-arguments-and-returns"})
    Args.push_back(A);

  DiagnosticOptions DiagOpts;
  TextDiagnosticPrinter DriverDiags(llvm::errs(), DiagOpts);
  IntrusiveRefCntPtr<DiagnosticsEngine> DE =
      CompilerInstance::createDiagnostics(*llvm::vfs::getRealFileSystem(), DiagOpts, &DriverDiags, false);
  CreateInvocationOptions CIO;
  CIO.Diags = DE;
  std::shared_ptr<CompilerInvocation> Inv = createInvocation(Args, CIO);
  if (!Inv || DE->hasErrorOccurred()) return 1;

  CompilerInstance CI(std::move(Inv));
  CI.createDiagnostics(*llvm::vfs::getRealFileSystem());
  if (!CI.hasDiagnostics()) return 1;
  Action A(Out);
  bool Ok = CI.ExecuteAction(A);
  // Like cc1: with -verify, the client counts only verification failures.
  return Ok ? 0 : 1;
}
