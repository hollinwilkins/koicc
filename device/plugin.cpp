// plugin.cpp - koi-device as a Clang plugin (development form).
//
//   clang-21 -fsyntax-only -D__KOI_DEVICE__ -fplugin=koi-plugin.so
//     -Xclang -plugin-arg-koi -Xclang out=foo.stub.c foo.c
#include "koi_device.h"
#include "clang/Frontend/FrontendAction.h"
#include "clang/Frontend/FrontendPluginRegistry.h"

using namespace clang;

namespace {
class Action : public PluginASTAction {
  std::string Out;

protected:
  std::unique_ptr<ASTConsumer> CreateASTConsumer(CompilerInstance &CI, StringRef) override {
    return koi::createConsumer(CI, Out);
  }
  bool ParseArgs(const CompilerInstance &, const std::vector<std::string> &Args) override {
    for (auto &A : Args)
      if (StringRef(A).starts_with("out=")) Out = A.substr(4);
    return true;
  }
  ActionType getActionType() override { return ReplaceAction; }
};
FrontendPluginRegistry::Add<Action> P("koi", "Koi device pass");
} // namespace
