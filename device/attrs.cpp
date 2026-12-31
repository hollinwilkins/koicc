// attrs.cpp - registers the Koi attributes with Clang.
//
// koi.h maps the Koi keywords (__device__, __compute__, __vertex__,
// __position__, koi_workgroup_size(...), ...) to these GNU attributes when
// __KOI_DEVICE__ is defined. Each is recorded on the declaration as an
// AnnotateAttr ("koi_device", "koi_workgroup_size:64,1,1",
// "koi_texture_format:rgba8unorm", "koi_texture_type:cube,f32"), which the
// emitter reads back.
#include "koi_device.h"
#include "clang/AST/Attr.h"
#include "clang/Basic/ParsedAttrInfo.h"
#include "clang/Sema/ParsedAttr.h"
#include "clang/Sema/Sema.h"

using namespace clang;

namespace koi {
const char NDevice[] = "koi_device", NHost[] = "koi_host", NCompute[] = "koi_compute",
           NWorkgroupSize[] = "koi_workgroup_size", NWorkgroup[] = "koi_workgroup",
           NIntrinsic[] = "koi_intrinsic", NVertex[] = "koi_vertex", NFragment[] = "koi_fragment",
           NInstance[] = "koi_instance", NPosition[] = "koi_position", NFlat[] = "koi_flat",
           NLinear[] = "koi_linear", NPerspective[] = "koi_perspective", NCentroid[] = "koi_centroid",
           NSample[] = "koi_sample", NInvariant[] = "koi_invariant", NFragDepth[] = "koi_frag_depth",
           NSampleMask[] = "koi_sample_mask", NTextureFormat[] = "koi_texture_format",
           NVertexFormat[] = "koi_vertex_format", NArena[] = "koi_arena",
           NWgslFile[] = "koiw_wgsl_file", NBinding[] = "koiw_binding", NTextureType[] = "koi_texture_type",
           NStorageTextureType[] = "koi_storage_texture_type", NSamplerType[] = "koi_sampler_type",
           NBackend[] = "koi_backend", NGeometry[] = "koi_geometry", NTessControl[] = "koi_tess_control",
           NTessEval[] = "koi_tess_eval", NGeometryOutput[] = "koiv_geometry_output",
           NTessLayout[] = "koiv_tess_layout", NTask[] = "koi_task", NMesh[] = "koi_mesh",
           NMeshOutput[] = "koiv_mesh_output", NPayload[] = "koiv_payload", NTile[] = "koi_tile",
           NPixelLocal[] = "koi_pixel_local", NPixelPrivate[] = "koi_pixel_private", NHook[] = "koi_hook",
           NHookTextures[] = "koi_hook_textures", NHookUniforms[] = "koi_hook_uniforms",
           NHookChildren[] = "koi_hook_children", NHookBuffers[] = "koi_hook_buffers", NHookMany[] = "koi_hook_many",
           NHookParams[] = "koi_hook_params",
           NUniform[] = "koi_uniform";

unsigned backendBit(llvm::StringRef Name) {
  return Name == "webgpu" ? BkWebgpu : Name == "vulkan" ? BkVulkan : Name == "metal" ? BkMetal
         : Name == "gles20" ? BkGles20 : Name == "gles30" ? BkGles30 : Name == "d3d12" ? BkD3d12 : Name == "d3d11" ? BkD3d11 : 0;
}
const char *backendName(unsigned Bit) {
  return Bit == BkWebgpu ? "WebGPU" : Bit == BkVulkan ? "Vulkan" : Bit == BkMetal ? "Metal"
         : Bit == BkGles20 ? "OpenGL ES 2.0" : Bit == BkGles30 ? "OpenGL ES 3.0" : Bit == BkD3d12 ? "Direct3D 12" : Bit == BkD3d11 ? "Direct3D 11"
         : Bit == BkCpu ? "CPU" : "?";
}
const char *backendPrefix(unsigned Bit) {
  return Bit == BkWebgpu ? "koiw" : Bit == BkVulkan ? "koiv" : Bit == BkMetal ? "koim" : Bit == BkGles20 ? "koigles20"
         : Bit == BkGles30 ? "koigles30" : Bit == BkD3d12 ? "koid12" : Bit == BkD3d11 ? "koid11" : "koi";
}
std::string backendList(unsigned M) {
  std::vector<std::string> N;
  for (unsigned B : {BkWebgpu, BkVulkan, BkMetal, BkGles20, BkGles30, BkD3d12, BkD3d11})
    if (M & B) N.push_back(backendName(B));
  std::string R;
  for (size_t i = 0; i < N.size(); ++i) R += (i ? (i + 1 == N.size() ? " and " : ", ") : "") + N[i];
  return R;
}
// "'f' is a Vulkan device function (__koiv_device__); WebGPU code can't call it", or "" if
// code for backend Bit may call FD.
std::string crossBackendCall(const FunctionDecl *FD, unsigned Bit) {
  unsigned M = entryBackends(FD);
  if (!M || (M & Bit)) return "";
  unsigned First = 0;
  for (unsigned B : {BkWebgpu, BkVulkan, BkMetal, BkGles20, BkGles30, BkD3d12, BkD3d11})
    if (!First && (M & B)) First = B;
  return "'" + FD->getName().str() + "' is a " + backendList(M) + " device function (__" + backendPrefix(First) +
         "_device__); " + backendName(Bit) + " code can't call it";
}
unsigned entryBackends(const FunctionDecl *FD) {
  unsigned M = 0;
  for (const Decl *R : FD->redecls())
    for (auto *A : R->specific_attrs<AnnotateAttr>()) {
      StringRef S = A->getAnnotation();
      if (S.consume_front("koi_backend:")) M |= backendBit(S);
    }
  return M;
}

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
  if (hasAnnotation(FD, NGeometry)) return KGeometry;
  if (hasAnnotation(FD, NTessControl)) return KTessControl;
  if (hasAnnotation(FD, NTessEval)) return KTessEval;
  if (hasAnnotation(FD, NTask)) return KTask;
  if (hasAnnotation(FD, NMesh)) return KMesh;
  if (hasAnnotation(FD, NTile)) return KTile;
  bool D = hasAnnotation(FD, NDevice), H = hasAnnotation(FD, NHost);
  if (D && H) return KHostDevice;
  if (D) return KDevice;
  return KHost;
}

namespace {
enum Target { TFn = 1, TVar = 2, TParam = 4, TField = 8 };
enum ArgKind { ANone, AInts3, AString, AInts2 };

template <const char *Name, unsigned Targets, ArgKind Args = ANone> struct KoiAttr : public ParsedAttrInfo {
  Spelling S[1] = {{ParsedAttr::AS_GNU, Name}};
  KoiAttr() {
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
                                  "koi_workgroup_size arguments must be positive integer constants"));
          return AttributeNotApplied;
        }
        Ann += (i ? "," : "") + std::to_string(V->getExtValue());
      }
    } else if (Args == AInts2) { // koiw_binding(group, binding)
      Ann += ":";
      for (int i = 0; i < 2; ++i) {
        Expr *E = A.getArgAsExpr(i);
        auto V = E->getIntegerConstantExpr(Se.Context);
        int64_t Max = i ? 1000 : 3;
        if (!V || *V < 0 || *V > Max) {
          Se.Diag(A.getLoc(), Se.getDiagnostics().getCustomDiagID(
                                  DiagnosticsEngine::Error,
                                  "koiw_binding takes a group from 0 to 3 and a binding from 0 to 1000 (integer "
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

ParsedAttrInfoRegistry::Add<KoiAttr<NDevice, TFn>> A1(NDevice, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NHost, TFn>> A2(NHost, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NCompute, TFn>> A3(NCompute, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NWorkgroupSize, TFn, AInts3>> A4(NWorkgroupSize, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NWorkgroup, TVar>> A5(NWorkgroup, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NVertex, TFn | TParam>> A6(NVertex, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NFragment, TFn>> A7(NFragment, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NInstance, TParam>> A8(NInstance, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NPosition, TField>> A9(NPosition, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NFlat, TField>> A10(NFlat, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NLinear, TField>> A11(NLinear, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NPerspective, TField>> A12(NPerspective, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NCentroid, TField>> A13(NCentroid, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NSample, TField>> A14(NSample, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NInvariant, TField>> A15(NInvariant, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NFragDepth, TField>> A16(NFragDepth, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NSampleMask, TField>> A17(NSampleMask, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NTextureFormat, TParam, AString>> A18(NTextureFormat, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NVertexFormat, TField, AString>> A19(NVertexFormat, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NArena, TParam>> A20(NArena, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NWgslFile, TFn, AString>> A21(NWgslFile, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NBinding, TParam, AInts2>> A22(NBinding, "");
// koi_texture_type(dim, sample) and friends: koi.h passes the arguments as one
// string ("2d,f32"), which the emitter checks.
ParsedAttrInfoRegistry::Add<KoiAttr<NTextureType, TParam, AString>> A23(NTextureType, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NStorageTextureType, TParam, AString>> A24(NStorageTextureType, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NSamplerType, TParam, AString>> A25(NSamplerType, "");
// koi_backend("vulkan"): __koiv_compute__ and the other namespaced keywords.
ParsedAttrInfoRegistry::Add<KoiAttr<NBackend, TFn, AString>> A26(NBackend, "");
// Vulkan's geometry and tessellation shaders (__koiv_geometry__, ...), and
// their layouts: koiv_geometry_output(triangle_strip, 4) and
// koiv_tess_layout(triangles, equal_spacing, ccw), as "a,b" strings.
ParsedAttrInfoRegistry::Add<KoiAttr<NGeometry, TFn>> A27(NGeometry, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NTessControl, TFn>> A28(NTessControl, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NTessEval, TFn>> A29(NTessEval, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NGeometryOutput, TFn, AString>> A30(NGeometryOutput, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NTessLayout, TFn, AString>> A31(NTessLayout, "");
// Vulkan's task and mesh shaders: koiv_mesh_output(max_vertices, max_primitives)
// as "v,p", and the payload parameter.
ParsedAttrInfoRegistry::Add<KoiAttr<NTask, TFn>> A32(NTask, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NMesh, TFn>> A33(NMesh, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NMeshOutput, TFn, AString>> A34(NMeshOutput, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NPayload, TParam>> A35(NPayload, "");
// Metal's tile shaders.
ParsedAttrInfoRegistry::Add<KoiAttr<NTile, TFn>> A36(NTile, "");
// A fragment shader's pixel-local storage parameter.
ParsedAttrInfoRegistry::Add<KoiAttr<NPixelLocal, TParam>> A37(NPixelLocal, "");
// A fragment shader's buffer whose writes only later draws' same-pixel fragments read.
ParsedAttrInfoRegistry::Add<KoiAttr<NPixelPrivate, TParam>> A38(NPixelPrivate, "");
// Hook points (__hook__) and their attributes, whose arguments koi.h passes
// as one string ("albedo, detail", "256").
ParsedAttrInfoRegistry::Add<KoiAttr<NHook, TFn>> A39(NHook, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NHookTextures, TFn, AString>> A40(NHookTextures, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NHookUniforms, TFn, AString>> A41(NHookUniforms, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NHookChildren, TFn, AString>> A42(NHookChildren, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NHookBuffers, TFn, AString>> A44(NHookBuffers, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NHookMany, TFn, AString>> A45(NHookMany, "");
ParsedAttrInfoRegistry::Add<KoiAttr<NHookParams, TFn, AString>> A45p(NHookParams, "");
// A pointer parameter bound as a uniform buffer (__uniform__ const T *p).
ParsedAttrInfoRegistry::Add<KoiAttr<NUniform, TParam>> A43(NUniform, "");
} // namespace
} // namespace koi
