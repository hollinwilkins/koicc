// attrs.cpp - registers the CWUA attributes with Clang.
//
// cwua.h maps the CWUA keywords (__device__, __compute__, __vertex__,
// __position__, cw_workgroup_size(...), ...) to these GNU attributes when
// __CW_DEVICE__ is defined. Each is recorded on the declaration as an
// AnnotateAttr ("cw_device", "cw_workgroup_size:64,1,1",
// "cw_texture_format:rgba8unorm", "cw_texture_type:cube,f32"), which the
// emitter reads back.
#include "cwua_device.h"
#include "clang/AST/Attr.h"
#include "clang/Basic/ParsedAttrInfo.h"
#include "clang/Sema/ParsedAttr.h"
#include "clang/Sema/Sema.h"

using namespace clang;

namespace cwua {
const char NDevice[] = "cw_device", NHost[] = "cw_host", NCompute[] = "cw_compute",
           NWorkgroupSize[] = "cw_workgroup_size", NWorkgroup[] = "cw_workgroup",
           NIntrinsic[] = "cw_intrinsic", NVertex[] = "cw_vertex", NFragment[] = "cw_fragment",
           NInstance[] = "cw_instance", NPosition[] = "cw_position", NFlat[] = "cw_flat",
           NLinear[] = "cw_linear", NPerspective[] = "cw_perspective", NCentroid[] = "cw_centroid",
           NSample[] = "cw_sample", NInvariant[] = "cw_invariant", NFragDepth[] = "cw_frag_depth",
           NSampleMask[] = "cw_sample_mask", NTextureFormat[] = "cw_texture_format",
           NVertexFormat[] = "cw_vertex_format", NArena[] = "cw_arena",
           NWgslFile[] = "cw_wgsl_file", NBinding[] = "cw_binding", NTextureType[] = "cw_texture_type",
           NStorageTextureType[] = "cw_storage_texture_type", NSamplerType[] = "cw_sampler_type";

bool hasAnnotation(const Decl *D, StringRef Pfx, std::string *Out) {
  for (const Decl *R : D->redecls())
    for (auto *A : R->specific_attrs<AnnotateAttr>())
      if (A->getAnnotation() == Pfx || A->getAnnotation().starts_with((Pfx + ":").str())) {
        if (Out) *Out = A->getAnnotation().str();
        return true;
      }
  return false;
}
bool hasOwnAnnotation(const Decl *D, StringRef Pfx, std::string *Out) {
  for (auto *A : D->specific_attrs<AnnotateAttr>())
    if (A->getAnnotation() == Pfx || A->getAnnotation().starts_with((Pfx + ":").str())) {
      if (Out) *Out = A->getAnnotation().substr(Pfx.size() + (A->getAnnotation().size() > Pfx.size() ? 1 : 0)).str();
      return true;
    }
  return false;
}

Kind kindOf(const FunctionDecl *FD) {
  if (hasAnnotation(FD, NCompute)) return KCompute;
  if (hasAnnotation(FD, NVertex)) return KVertex;
  if (hasAnnotation(FD, NFragment)) return KFragment;
  bool D = hasAnnotation(FD, NDevice), H = hasAnnotation(FD, NHost);
  if (D && H) return KHostDevice;
  if (D) return KDevice;
  return KHost;
}

namespace {
enum Target { TFn = 1, TVar = 2, TParam = 4, TField = 8 };
enum ArgKind { ANone, AInts3, AString, AInts2 };

template <const char *Name, unsigned Targets, ArgKind Args = ANone> struct CwuaAttr : public ParsedAttrInfo {
  Spelling S[1] = {{ParsedAttr::AS_GNU, Name}};
  CwuaAttr() {
    NumArgs = Args == AInts3 ? 3 : Args == AInts2 ? 2 : Args == AString ? 1 : 0;
    Spellings = S;
  }
  bool diagAppertainsToDecl(Sema &Se, const ParsedAttr &A, const Decl *D) const override {
    bool Ok = ((Targets & TFn) && isa<FunctionDecl>(D)) || ((Targets & TParam) && isa<ParmVarDecl>(D)) ||
              ((Targets & TVar) && isa<VarDecl>(D) && !isa<ParmVarDecl>(D)) || ((Targets & TField) && isa<FieldDecl>(D));
    if (!Ok) {
      std::string What;
      auto add = [&](const char *W) { What += (What.empty() ? "" : " and ") + std::string(W); };
      if (Targets & TFn) add("functions");
      if (Targets & TVar) add("variables");
      if (Targets & TParam) add("parameters");
      if (Targets & TField) add("struct fields");
      Se.Diag(A.getLoc(), Se.getDiagnostics().getCustomDiagID(DiagnosticsEngine::Error, "'%0' only applies to %1"))
          << Name << What;
      return false;
    }
    return true;
  }
  AttrHandling handleDeclAttribute(Sema &Se, Decl *D, const ParsedAttr &A) const override {
    std::string Ann = Name;
    if (Args == AInts3) {
      Ann += ":";
      for (int i = 0; i < 3; ++i) {
        Expr *E = A.getArgAsExpr(i);
        auto V = E->getIntegerConstantExpr(Se.Context);
        if (!V || *V < 1) {
          Se.Diag(A.getLoc(), Se.getDiagnostics().getCustomDiagID(
                                  DiagnosticsEngine::Error,
                                  "cw_workgroup_size arguments must be positive integer constants"));
          return AttributeNotApplied;
        }
        Ann += (i ? "," : "") + std::to_string(V->getExtValue());
      }
    } else if (Args == AInts2) { // cw_binding(group, binding)
      Ann += ":";
      for (int i = 0; i < 2; ++i) {
        Expr *E = A.getArgAsExpr(i);
        auto V = E->getIntegerConstantExpr(Se.Context);
        int64_t Max = i ? 1000 : 3;
        if (!V || *V < 0 || *V > Max) {
          Se.Diag(A.getLoc(), Se.getDiagnostics().getCustomDiagID(
                                  DiagnosticsEngine::Error,
                                  "cw_binding takes a group from 0 to 3 and a binding from 0 to 1000 (integer "
                                  "constants)"));
          return AttributeNotApplied;
        }
        Ann += (i ? "," : "") + std::to_string(V->getExtValue());
      }
    } else if (Args == AString) {
      auto *SL = A.isArgExpr(0) ? dyn_cast<StringLiteral>(A.getArgAsExpr(0)->IgnoreParenCasts()) : nullptr;
      if (!SL) {
        if (Name == std::string(NWgslFile))
          Se.Diag(A.getLoc(), Se.getDiagnostics().getCustomDiagID(DiagnosticsEngine::Error, "'%0' needs a file name"))
              << Name;
        else if (Name == std::string(NTextureFormat) || Name == std::string(NVertexFormat))
          Se.Diag(A.getLoc(), Se.getDiagnostics().getCustomDiagID(DiagnosticsEngine::Error, "'%0' needs a format name"))
              << Name;
        else
          Se.Diag(A.getLoc(), Se.getDiagnostics().getCustomDiagID(DiagnosticsEngine::Error, "'%0' needs its arguments"))
              << Name;
        return AttributeNotApplied;
      }
      Ann += ":" + SL->getString().str();
    }
    D->addAttr(AnnotateAttr::Create(Se.Context, Ann, nullptr, 0, A.getRange()));
    return AttributeApplied;
  }
};

ParsedAttrInfoRegistry::Add<CwuaAttr<NDevice, TFn>> A1(NDevice, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NHost, TFn>> A2(NHost, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NCompute, TFn>> A3(NCompute, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NWorkgroupSize, TFn, AInts3>> A4(NWorkgroupSize, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NWorkgroup, TVar>> A5(NWorkgroup, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NVertex, TFn | TParam>> A6(NVertex, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NFragment, TFn>> A7(NFragment, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NInstance, TParam>> A8(NInstance, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NPosition, TField>> A9(NPosition, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NFlat, TField>> A10(NFlat, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NLinear, TField>> A11(NLinear, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NPerspective, TField>> A12(NPerspective, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NCentroid, TField>> A13(NCentroid, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NSample, TField>> A14(NSample, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NInvariant, TField>> A15(NInvariant, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NFragDepth, TField>> A16(NFragDepth, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NSampleMask, TField>> A17(NSampleMask, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NTextureFormat, TParam, AString>> A18(NTextureFormat, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NVertexFormat, TField, AString>> A19(NVertexFormat, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NArena, TParam>> A20(NArena, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NWgslFile, TFn, AString>> A21(NWgslFile, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NBinding, TParam, AInts2>> A22(NBinding, "");
// cw_texture_type(dim, sample) and friends: cwua.h passes the arguments as one
// string ("2d,f32"), which the emitter checks.
ParsedAttrInfoRegistry::Add<CwuaAttr<NTextureType, TParam, AString>> A23(NTextureType, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NStorageTextureType, TParam, AString>> A24(NStorageTextureType, "");
ParsedAttrInfoRegistry::Add<CwuaAttr<NSamplerType, TParam, AString>> A25(NSamplerType, "");
} // namespace
} // namespace cwua
