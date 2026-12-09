// attrs.cpp - registers the CWUA attributes with Clang.
//
// cwua.h maps __device__, __host__, __compute__ and cwua_workgroup_size(...)
// to these GNU attributes when __CWUA_DEVICE__ is defined. Each is recorded on
// the declaration as an AnnotateAttr ("cwua_device", "cwua_workgroup_size:64,1,1"),
// which the emitter reads back.
#include "cwua_device.h"
#include "clang/AST/Attr.h"
#include "clang/Basic/ParsedAttrInfo.h"
#include "clang/Sema/ParsedAttr.h"
#include "clang/Sema/Sema.h"

using namespace clang;

namespace cwua {
const char NDevice[] = "cwua_device", NHost[] = "cwua_host", NCompute[] = "cwua_compute",
           NWorkgroupSize[] = "cwua_workgroup_size", NWorkgroup[] = "cwua_workgroup",
           NIntrinsic[] = "cwua_intrinsic";

bool hasAnnotation(const Decl *D, StringRef Pfx, std::string *Out) {
  for (const Decl *R : D->redecls())
    for (auto *A : R->specific_attrs<AnnotateAttr>())
      if (A->getAnnotation() == Pfx || A->getAnnotation().starts_with((Pfx + ":").str())) {
        if (Out) *Out = A->getAnnotation().str();
        return true;
      }
  return false;
}

Kind kindOf(const FunctionDecl *FD) {
  if (hasAnnotation(FD, NCompute)) return KCompute;
  bool D = hasAnnotation(FD, NDevice), H = hasAnnotation(FD, NHost);
  if (D && H) return KHostDevice;
  if (D) return KDevice;
  return KHost;
}

namespace {
template <const char *Name, int NArgs, bool OnVars = false> struct CwuaAttr : public ParsedAttrInfo {
  Spelling S[1] = {{ParsedAttr::AS_GNU, Name}};
  CwuaAttr() {
    NumArgs = NArgs;
    Spellings = S;
  }
  bool diagAppertainsToDecl(Sema &Se, const ParsedAttr &A, const Decl *D) const override {
    if (OnVars ? !isa<VarDecl>(D) || isa<ParmVarDecl>(D) : !isa<FunctionDecl>(D)) {
      Se.Diag(A.getLoc(), Se.getDiagnostics().getCustomDiagID(DiagnosticsEngine::Error, "'%0' only applies to %1"))
          << Name << (OnVars ? "variables" : "functions");
      return false;
    }
    return true;
  }
  AttrHandling handleDeclAttribute(Sema &Se, Decl *D, const ParsedAttr &A) const override {
    std::string Ann = Name;
    if (NArgs) {
      Ann += ":";
      for (int i = 0; i < NArgs; ++i) {
        Expr *E = A.getArgAsExpr(i);
        auto V = E->getIntegerConstantExpr(Se.Context);
        if (!V || *V < 1) {
          Se.Diag(A.getLoc(), Se.getDiagnostics().getCustomDiagID(
                                  DiagnosticsEngine::Error,
                                  "cwua_workgroup_size arguments must be positive integer constants"));
          return AttributeNotApplied;
        }
        Ann += (i ? "," : "") + std::to_string(V->getExtValue());
      }
    }
    D->addAttr(AnnotateAttr::Create(Se.Context, Ann, nullptr, 0, A.getRange()));
    return AttributeApplied;
  }
};

ParsedAttrInfoRegistry::Add<CwuaAttr<NDevice, 0>> A1(NDevice, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NHost, 0>> A2(NHost, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NCompute, 0>> A3(NCompute, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NWorkgroupSize, 3>> A4(NWorkgroupSize, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NWorkgroup, 0, true>> A5(NWorkgroup, "");
} // namespace
} // namespace cwua
