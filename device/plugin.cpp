// plugin.cpp - koi-device as a Clang plugin (development form).
//
//   clang-21 -fsyntax-only -D__KOI_DEVICE__ -fplugin=koi-plugin.so
//     -Xclang -plugin-arg-koi -Xclang out=foo.stub.c
//     [-Xclang -plugin-arg-koi -Xclang backends=webgpu,vulkan?,cpu] foo.c
#include "koi_device.h"
#include "clang/Frontend/FrontendAction.h"
#include "clang/Frontend/FrontendPluginRegistry.h"

using namespace clang;

namespace {
class Action : public PluginASTAction {
  std::string Out;
  std::vector<std::string> Backends = {"webgpu"};

protected:
  std::unique_ptr<ASTConsumer> CreateASTConsumer(CompilerInstance &CI, StringRef) override {
    return koi::createConsumer(CI, Out, Backends);
  }
  bool ParseArgs(const CompilerInstance &, const std::vector<std::string> &Args) override {
    for (auto &A : Args) {
      StringRef S(A);
      if (S.consume_front("out=")) Out = S.str();
      else if (S.consume_front("backends=")) {
        Backends.clear();
        SmallVector<StringRef, 4> Parts;
        S.split(Parts, ',', -1, false);
        for (auto P : Parts) Backends.push_back(P.str());
      }
    }
    return true;
  }
  ActionType getActionType() override { return ReplaceAction; }
};
FrontendPluginRegistry::Add<Action> P("koi", "Koi device pass");
} // namespace
