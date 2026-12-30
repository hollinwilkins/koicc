// emitter.cpp - host/device checks and the C -> WGSL translation.
//
// The translation works directly on the Clang AST. Every construct that has
// no WGSL equivalent (yet) is reported as an error at its source location;
// nothing is silently dropped.
//
// Expressions are translated to WGSL expressions. Side effects inside them
// (assignments, ++/--, the comma operator, ?: and && / || whose operands have
// side effects) are linearized: they are emitted as "pre-statements" ahead of
// the statement that contains them, in C's evaluation order, and the
// expression refers to the result (a temporary or a re-read of the target).
#include "koi_device.h"
#include "common.h"
#include "clang/AST/AST.h"
#include "clang/AST/RecordLayout.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Basic/DiagnosticAST.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/FrontendAction.h"
#include "clang/Lex/HeaderSearchOptions.h"
#include "clang/Lex/PPCallbacks.h"
#include "clang/Lex/Preprocessor.h"
#include "clang/Lex/PreprocessorOptions.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/xxhash.h"
#include <array>
#include <functional>
#include <regex>

using namespace clang;

namespace koi {

WgslValidator Validator = nullptr;


std::string hex8(uint64_t h) {
  char b[17];
  snprintf(b, sizeof b, "%08x", (unsigned)(h & 0xffffffff));
  return b;
}
uint64_t roundUp(uint64_t A, uint64_t V) { return (V + A - 1) / A * A; }

// The C type naming T in a launch stub (compiled without the user's
// headers) for the GLSL, MSL, GLSL ES and HLSL emitters. A struct passed by
// value is reproduced member by member, never as an array of bytes of its
// size: the calling convention passes a struct by its members' types (a
// koi_f32_4's floats in vector registers, bytes in integer ones), so a byte
// array in the stub's signature would put every argument after it in the
// wrong place. Records with bit-fields fall back to bytes (device code has
// none in by-value arguments).
std::string stubCType(ASTContext &Ctx, TuOutput &Out, QualType QT) {
  QualType T = QT.getCanonicalType().getUnqualifiedType();
  if (auto *AT = T->getAs<AtomicType>()) T = AT->getValueType().getCanonicalType().getUnqualifiedType();
  if (auto *ET = T->getAs<EnumType>()) return stubCType(Ctx, Out, ET->getDecl()->getIntegerType());
  if (auto *BT = T->getAs<BuiltinType>()) {
    switch (BT->getKind()) {
    case BuiltinType::Int: return "int";
    case BuiltinType::UInt: return "unsigned";
    case BuiltinType::Long: return "long";
    case BuiltinType::ULong: return "unsigned long";
    case BuiltinType::LongLong: return "long long";
    case BuiltinType::ULongLong: return "unsigned long long";
    case BuiltinType::Float: return "float";
    case BuiltinType::Double: return "double";
    case BuiltinType::Float16: case BuiltinType::Half: return "koi_f16";
    case BuiltinType::Char_S: case BuiltinType::SChar: return "signed char";
    case BuiltinType::Char_U: case BuiltinType::UChar: return "unsigned char";
    case BuiltinType::Short: return "short";
    case BuiltinType::UShort: return "unsigned short";
    case BuiltinType::Bool: return "_Bool";
    default: return "int";
    }
  }
  if (T->isPointerType()) return "void *";
  auto *RT = T->getAs<RecordType>();
  if (!RT) return "int";
  RecordDecl *RD = RT->getDecl();
  if (vecInfo(RD)) return RD->getName().str();
  if (!RD->getDefinition()) return "int";
  RD = RD->getDefinition();
  const ASTRecordLayout &RL = Ctx.getASTRecordLayout(RD);
  uint64_t Size = RL.getSize().getQuantity(), Align = RL.getAlignment().getQuantity();
  const char *Tag = RD->isUnion() ? "union" : "struct";
  std::string Body;
  bool Bytes = false, First = true;
  for (FieldDecl *F : RD->fields()) {
    if (F->isBitField() || F->getType()->isIncompleteArrayType()) {
      Bytes = true;
      break;
    }
    QualType FT = F->getType();
    std::string Dims;
    while (auto *AT = Ctx.getAsConstantArrayType(FT)) {
      Dims += "[" + std::to_string(AT->getSize().getZExtValue()) + "]";
      FT = AT->getElementType();
    }
    uint64_t A = Ctx.getDeclAlign(F).getQuantity();
    if (First) A = std::max<uint64_t>(A, Align);
    First = false;
    std::string ET = stubCType(Ctx, Out, FT); // may define nested types first
    Body += " _Alignas(" + std::to_string(A) + ") " + ET + " " + F->getName().str() + Dims + ";";
  }
  if (Bytes || Body.empty()) {
    Tag = "struct";
    Body = " _Alignas(" + std::to_string(Align) + ") unsigned char b[" + std::to_string(Size) + "];";
  }
  uint64_t H = 1469598103934665603ull; // FNV-1a of the definition, so equal layouts share a name
  for (char ch : std::string(Tag) + Body) H = (H ^ (unsigned char)ch) * 1099511628211ull;
  std::string Name = RD->getName().empty() && RD->getTypedefNameForAnonDecl()
                         ? RD->getTypedefNameForAnonDecl()->getName().str()
                         : RD->getName().str();
  std::string N = "koi__c_" + Name + (Name.empty() ? "" : "_") + hex8(H);
  std::string Ref = std::string(Tag) + " " + N;
  if (Out.StubTypes.find(Ref + " {") == std::string::npos) {
    Out.StubTypes += Ref + " {" + Body + " };\n";
    std::string Sz = std::to_string(Size);
    std::string Named = RD->getName().empty() && RD->getTypedefNameForAnonDecl()
                            ? RD->getTypedefNameForAnonDecl()->getName().str()
                            : std::string(Tag) + " " + (RD->getName().empty() ? std::string("(anonymous)") : RD->getName().str());
    Out.Asserts["sizeof(" + Ref + ") == " + Sz] = Named + " is " + Sz + " bytes";
  }
  return Ref;
}

// Names of the device built-ins (see koi.h) and their WGSL private variables.
const std::map<std::string, std::string> &builtinVars() {
  static const std::map<std::string, std::string> M = {
      {"__koi_builtin_global_id", "koi_global_id"},
      {"__koi_builtin_local_id", "koi_local_id"},
      {"__koi_builtin_workgroup_id", "koi_workgroup_id"},
      {"__koi_builtin_num_workgroups", "koi_num_workgroups"},
      {"__koi_builtin_local_index", "koi_local_index"},
      {"__koi_builtin_vertex_index", "koi_vertex_index"},
      {"__koi_builtin_instance_index", "koi_instance_index"},
      {"__koi_builtin_frag_coord", "koi_frag_coord"},
      {"__koi_builtin_front_facing", "koi_front_facing"},
      {"__koi_builtin_sample_index", "koi_sample_index"},
      {"__koi_builtin_sample_mask", "koi_sample_mask"},
      {"__koi_builtin_subgroup_size", "koi_subgroup_size"},
      {"__koi_builtin_subgroup_invocation_id", "koi_subgroup_invocation_id"},
      {"__koi_builtin_invocation_id", "koiv_invocation_id"},
      {"__koi_builtin_primitive_id", "koiv_primitive_id"},
      {"__koi_builtin_tess_coord", "koiv_tess_coord"},
  };
  return M;
}
// The stage a built-in belongs to (compute, vertex or fragment) and its C name.
// Fragment-only intrinsics are recorded with the built-ins as "!<C name>".
unsigned builtinStage(const std::string &W) {
  if (W[0] == '!') return StageFragment;
  if (W == "koi_vertex_index" || W == "koi_instance_index") return StageVertex;
  if (W == "koi_frag_coord" || W == "koi_front_facing" || W == "koi_sample_index" || W == "koi_sample_mask")
    return StageFragment;
  return StageCompute;
}
std::string builtinCName(const std::string &W) { return W[0] == '!' ? W.substr(1) : W; }
// Intrinsics WGSL allows in fragment shaders only: discard, derivatives and
// sampling with implicit derivatives.
bool fragmentOnly(StringRef N) {
  return N == "koi_discard" || N.starts_with("koi_color_attachment_read") || N.contains("_dpdx") ||
         N.contains("_dpdy") || N.contains("_fwidth") || N.ends_with("_sample") || N.ends_with("_sample_bias") ||
         N.ends_with("_sample_compare");
}
std::string swizzleTemplate(StringRef Fn, std::string T, const CallExpr *C, ASTContext &Ctx, char Lang,
                            std::string &Err) {
  bool With = T == "$with";
  if (!With && T.find("$s") == std::string::npos) return T;
  size_t P = Fn.find(With ? "_with" : "_swizzle");
  unsigned N = P != StringRef::npos && P > 0 ? Fn[P - 1] - '0' : 4; // v's components
  unsigned First = With ? 2 : 1;
  std::vector<unsigned> Idx;
  for (unsigned i = First; i < C->getNumArgs(); ++i) {
    auto I = C->getArg(i)->getIntegerConstantExpr(Ctx);
    if (!I || *I < 0 || *I >= N) {
      Err = "'" + Fn.str() + "' needs constant component indices from 0 to " + std::to_string(N - 1);
      return With ? "$0" : "$0.x";
    }
    for (unsigned J : Idx)
      if (With && J == I->getExtValue()) {
        Err = "'" + Fn.str() + "' sets a component twice";
        return "$0";
      }
    Idx.push_back((unsigned)I->getExtValue());
  }
  if (!With) {
    std::string R;
    for (size_t i = 0; i < T.size(); ++i)
      if (T[i] == '$' && i + 2 < T.size() && T[i + 1] == 's' && isdigit((unsigned char)T[i + 2])) {
        unsigned K = T[i + 2] - '0';
        R += K >= First && K - First < Idx.size() ? "xyzw"[Idx[K - First]] : 'x';
        i += 2;
      } else R += T[i];
    return R;
  }
  // u's components spread to v's places, and which places take them.
  std::string Spread, Mask;
  for (unsigned c = 0; c < N; ++c) {
    char L = 'x';
    bool Set = false;
    for (size_t k = 0; k < Idx.size(); ++k)
      if (Idx[k] == c) L = "xyzw"[k], Set = true;
    Spread += L;
    Mask += std::string(c ? ", " : "") + (Set ? "true" : "false");
  }
  std::string Bv = Lang == 'w' ? "vec" + std::to_string(N) + "<bool>" : Lang == 'm' ? "bool" + std::to_string(N)
                                                                                    : "bvec" + std::to_string(N);
  std::string Sel = Lang == 'g' ? "mix" : Lang == 'e' ? "koi_select" : "select";
  if (Lang == 'h') return "select(bool" + std::to_string(N) + "(" + Mask + "), $1." + Spread + ", $0)";
  return Sel + "($0, $1." + Spread + ", " + Bv + "(" + Mask + "))";
}
const char *stageName(unsigned S) {
  return S == StageVertex ? "vertex shaders" : S == StageFragment ? "fragment shaders" : "kernels";
}

// Texture and sampler handle types. The shorthands in koi.h (koi_texture2d,
// koi_sampler, ...) are found through the typedef that names them; a raw
// WGPUTextureView or WGPUSampler parameter takes its type from an attribute
// (koi_texture_type, koi_storage_texture_type, koi_sampler_type; see declHandle).
// Dim is a WGPUTextureViewDimension.
extern const char *const RawTexture = "WGPUTextureView", *const RawSampler = "WGPUSampler",
                        *const VkRawTexture = "VkImageView", *const VkRawSampler = "VkSampler";
// Their C types in stubs: WGPUTextureView and WGPUSampler without
// <webgpu/webgpu.h>, which a Koi built without WebGPU doesn't have.
extern const char *const RawTextureC = "struct WGPUTextureViewImpl *", *const RawSamplerC = "struct WGPUSamplerImpl *";
const std::map<std::string, HandleInfo> &handleMap() {
  static const std::map<std::string, HandleInfo> M = [] {
    std::map<std::string, HandleInfo> R;
    struct K { const char *C, *W; unsigned Dim; bool MS; };
    const K Sampled[] = {{"texture1d", "texture_1d", 1, false},       {"texture2d", "texture_2d", 2, false},
                         {"texture2d_array", "texture_2d_array", 3, false}, {"texture3d", "texture_3d", 6, false},
                         {"texture_cube", "texture_cube", 4, false}, {"texture_cube_array", "texture_cube_array", 5, false},
                         {"texture2d_ms", "texture_multisampled_2d", 2, true}};
    const char *Pfx[] = {"", "i", "u"}, *Sc[] = {"f32", "i32", "u32"};
    for (int c = 0; c < 3; ++c)
      for (auto &k : Sampled)
        R[std::string("koi_") + Pfx[c] + k.C] = {PTexture, std::string(k.W) + "<" + Sc[c] + ">", k.Dim,
                                                  (unsigned)(c + 1), k.MS ? (unsigned)PFMultisampled : 0u};
    const K Depth[] = {{"depth_texture2d", "texture_depth_2d", 2, false},
                       {"depth_texture2d_array", "texture_depth_2d_array", 3, false},
                       {"depth_texture_cube", "texture_depth_cube", 4, false},
                       {"depth_texture_cube_array", "texture_depth_cube_array", 5, false},
                       {"depth_texture2d_ms", "texture_depth_multisampled_2d", 2, true}};
    for (auto &k : Depth) R[std::string("koi_") + k.C] = {PTexture, k.W, k.Dim, 4, k.MS ? (unsigned)PFMultisampled : 0u};
    const K Storage[] = {{"storage_texture1d", "texture_storage_1d", 1, false},
                         {"storage_texture2d", "texture_storage_2d", 2, false},
                         {"storage_texture2d_array", "texture_storage_2d_array", 3, false},
                         {"storage_texture3d", "texture_storage_3d", 6, false}};
    const char Ch[] = {'f', 'i', 'u'};
    for (int c = 0; c < 3; ++c)
      for (auto &k : Storage) {
        HandleInfo H{PStorageTexture, k.W, k.Dim, 0, 0};
        H.Chan = Ch[c];
        R[std::string("koi_") + Pfx[c] + k.C] = H;
      }
    R["koi_sampler"] = {PSampler, "sampler", 0, 0, 0};
    R["koi_sampler_comparison"] = {PSampler, "sampler_comparison", 0, 0, PFComparison};
    R["koi_sampler_nonfiltering"] = {PSampler, "sampler", 0, 0, PFNonFiltering};
    R[RawTexture] = {0, RawTexture, 0, 0, 0};             // needs koi_texture_type or koi_storage_texture_type
    R[RawSampler] = {PSampler, "sampler", 0, 0, 0};       // filtering unless koi_sampler_type says otherwise
    R[RawTexture].Api = R[RawSampler].Api = BkWebgpu;
    R[VkRawTexture] = {0, VkRawTexture, 0, 0, 0};         // likewise, on Vulkan
    R[VkRawSampler] = {PSampler, "sampler", 0, 0, 0};
    R[VkRawTexture].Api = R[VkRawSampler].Api = BkVulkan;
    // The WebGPU API's names for the same types (koiw_texture2d, koiw_sampler, ...).
    // The backend APIs' names for the same types (koiw_texture2d, koiv_sampler, ...).
    std::vector<std::pair<std::string, HandleInfo>> W;
    for (auto &[N, H] : R)
      if (StringRef(N).starts_with("koi_"))
        for (unsigned Bk : {BkWebgpu, BkVulkan, BkMetal, BkGles20, BkGles30, BkD3d12, BkD3d11}) {
          HandleInfo B = H;
          B.Api = Bk;
          W.push_back({std::string(backendPrefix(Bk)) + "_" + N.substr(4), B});
        }
    for (auto &P : W) R.insert(P);
    R["koiw_texture"] = {0, "koiw_texture", 0, 0, 0};         // the high-level struct: pass its .view
    return R;
  }();
  return M;
}
const HandleInfo *handleInfo(QualType T) {
  const auto &M = handleMap();
  while (!T.isNull()) {
    if (auto *TT = T->getAs<TypedefType>()) {
      auto It = M.find(TT->getDecl()->getName().str());
      if (It != M.end()) return &It->second;
      T = TT->getDecl()->getUnderlyingType();
      continue;
    }
    break;
  }
  // The raw handles spelled without their typedefs.
  if (auto *PT = T.isNull() ? nullptr : T.getCanonicalType()->getAs<PointerType>())
    if (auto *RT = PT->getPointeeType()->getAs<RecordType>()) {
      StringRef N = RT->getDecl()->getName();
      if (N == "WGPUTextureViewImpl") return &M.at(RawTexture);
      if (N == "WGPUSamplerImpl") return &M.at(RawSampler);
      if (N == "VkImageView_T") return &M.at(VkRawTexture);
      if (N == "VkSampler_T") return &M.at(VkRawSampler);
    }
  return nullptr;
}
bool isHandleType(QualType T) { return handleInfo(T) != nullptr; }
// T is a raw WGPUTextureView or WGPUSampler (not a koi.h shorthand).
bool isRawHandle(QualType T) {
  const HandleInfo *H = handleInfo(T);
  const auto &M = handleMap();
  return H && (H == &M.at(RawTexture) || H == &M.at(RawSampler) || H == &M.at(VkRawTexture) ||
               H == &M.at(VkRawSampler));
}

// Storage texel formats and their channel types.
char storageFormatChan(const std::string &F) {
  static const std::map<std::string, char> M = {
      {"r8unorm", 'f'},    {"r8snorm", 'f'},    {"r8uint", 'u'},     {"r8sint", 'i'},     {"r16unorm", 'f'},
      {"r16snorm", 'f'},   {"r16uint", 'u'},    {"r16sint", 'i'},    {"r16float", 'f'},   {"rg8unorm", 'f'},
      {"rg8snorm", 'f'},   {"rg8uint", 'u'},    {"rg8sint", 'i'},    {"rg16unorm", 'f'},  {"rg16snorm", 'f'},
      {"rg16uint", 'u'},   {"rg16sint", 'i'},   {"rg16float", 'f'},  {"rgba8unorm", 'f'}, {"rgba8snorm", 'f'},
      {"rgba8uint", 'u'},  {"rgba8sint", 'i'},  {"bgra8unorm", 'f'}, {"rgba16unorm", 'f'}, {"rgba16snorm", 'f'},
      {"rgba16uint", 'u'}, {"rgba16sint", 'i'}, {"rgba16float", 'f'}, {"r32uint", 'u'},   {"r32sint", 'i'},
      {"r32float", 'f'},   {"rg32uint", 'u'},   {"rg32sint", 'i'},   {"rg32float", 'f'},  {"rgba32uint", 'u'},
      {"rgba32sint", 'i'}, {"rgba32float", 'f'}, {"rgb10a2uint", 'u'}, {"rgb10a2unorm", 'f'}, {"rg11b10ufloat", 'f'},
  };
  auto It = M.find(F);
  return It == M.end() ? 0 : It->second;
}

// The handle type an attribute gives a raw parameter: koi_texture_type(dim,
// sample), koi_storage_texture_type(dim, format[, access]) or
// koi_sampler_type(kind), recorded as "koi_texture_type:cube,f32" and so on.
// Returns 0 without such an attribute, 1 with H filled in, -1 with Err set.
int parseHandleAttr(const Decl *D, HandleInfo &H, std::string &Err) {
  std::string V;
  const char *Which = hasOwnAnnotation(D, NTextureType, &V)          ? NTextureType
                      : hasOwnAnnotation(D, NStorageTextureType, &V) ? NStorageTextureType
                      : hasOwnAnnotation(D, NSamplerType, &V)        ? NSamplerType
                                                                     : nullptr;
  if (!Which) return 0;
  int N = (hasOwnAnnotation(D, NTextureType) ? 1 : 0) + (hasOwnAnnotation(D, NStorageTextureType) ? 1 : 0) +
          (hasOwnAnnotation(D, NSamplerType) ? 1 : 0);
  if (N > 1) {
    Err = "a parameter takes one of koi_texture_type, koi_storage_texture_type and koi_sampler_type";
    return -1;
  }
  std::vector<std::string> A;
  for (StringRef R = V; !R.empty() || A.empty();) {
    auto [L, Rest] = R.split(',');
    A.push_back(L.trim().str());
    if (!R.contains(',')) break;
    R = Rest;
  }
  if (Which == NSamplerType) {
    if (A.size() != 1 || (A[0] != "filtering" && A[0] != "nonfiltering" && A[0] != "comparison")) {
      Err = "koi_sampler_type takes filtering, nonfiltering or comparison";
      return -1;
    }
    H = {PSampler, A[0] == "comparison" ? "sampler_comparison" : "sampler", 0, 0,
         A[0] == "comparison" ? (unsigned)PFComparison : A[0] == "nonfiltering" ? (unsigned)PFNonFiltering : 0u};
    return 1;
  }
  struct Dm { const char *Name, *Wgsl, *Depth; unsigned Dim; bool MS, Storage; };
  static const Dm Dims[] = {{"1d", "texture_1d", nullptr, 1, false, true},
                            {"2d", "texture_2d", "texture_depth_2d", 2, false, true},
                            {"2d_array", "texture_2d_array", "texture_depth_2d_array", 3, false, true},
                            {"cube", "texture_cube", "texture_depth_cube", 4, false, false},
                            {"cube_array", "texture_cube_array", "texture_depth_cube_array", 5, false, false},
                            {"3d", "texture_3d", nullptr, 6, false, true},
                            {"2d_ms", "texture_multisampled_2d", "texture_depth_multisampled_2d", 2, true, false}};
  const Dm *Dim = nullptr;
  for (auto &d : Dims)
    if (!A.empty() && A[0] == d.Name) Dim = &d;
  if (Which == NTextureType) {
    if (A.size() != 2 || !Dim) {
      Err = "koi_texture_type takes a dimension (1d, 2d, 2d_array, cube, cube_array, 3d or 2d_ms) and a sample "
            "type (f32, i32, u32 or depth)";
      return -1;
    }
    unsigned MS = Dim->MS ? (unsigned)PFMultisampled : 0u;
    if (A[1] == "depth") {
      if (!Dim->Depth) {
        Err = std::string("depth textures cannot be ") + Dim->Name;
        return -1;
      }
      H = {PTexture, Dim->Depth, Dim->Dim, 4, MS};
      return 1;
    }
    unsigned S = A[1] == "f32" ? 1 : A[1] == "i32" ? 2 : A[1] == "u32" ? 3 : 0;
    if (!S) {
      Err = "'" + A[1] + "' is not a texture sample type (f32, i32, u32 or depth)";
      return -1;
    }
    H = {PTexture, std::string(Dim->Wgsl) + "<" + A[1] + ">", Dim->Dim, S, MS};
    return 1;
  }
  if ((A.size() != 2 && A.size() != 3) || !Dim || !Dim->Storage) {
    Err = "koi_storage_texture_type takes a dimension (1d, 2d, 2d_array or 3d), a texel format and optionally an "
          "access (read, write or read_write)";
    return -1;
  }
  char C = storageFormatChan(A[1]);
  if (!C) {
    Err = "'" + A[1] + "' is not a storage texture format";
    return -1;
  }
  unsigned Acc = 0;
  if (A.size() == 3) {
    Acc = A[2] == "read" ? (unsigned)PFRead : A[2] == "write" ? (unsigned)PFWrite
          : A[2] == "read_write"                             ? (unsigned)(PFRead | PFWrite)
                                                             : 0u;
    if (!Acc) {
      Err = "'" + A[2] + "' is not a storage texture access (read, write or read_write)";
      return -1;
    }
  }
  H = {PStorageTexture, std::string("texture_storage_") + Dim->Name, Dim->Dim, 0, 0};
  H.Chan = C;
  H.Format = A[1];
  H.Access = Acc;
  return 1;
}
// The handle type of a variable or parameter: from its attribute, else from
// its type. NULL if it is not a handle or its attribute is invalid.
const HandleInfo *declHandle(const ValueDecl *D) {
  if (!D) return nullptr;
  static std::map<std::string, HandleInfo> Cache;
  if (isRawHandle(D->getType())) {
    std::string Key;
    for (const char *N : {NTextureType, NStorageTextureType, NSamplerType})
      if (std::string V; hasOwnAnnotation(D, N, &V)) Key += std::string(N) + ":" + V + ";";
    if (!Key.empty()) {
      unsigned Api = handleInfo(D->getType())->Api;
      Key += std::to_string(Api);
      auto It = Cache.find(Key);
      if (It != Cache.end()) return It->second.Kind ? &It->second : nullptr;
      HandleInfo H{0, ""};
      std::string Err;
      if (parseHandleAttr(D, H, Err) != 1) H = HandleInfo{0, ""};
      H.Api = Api;
      return Cache.emplace(Key, H).first->second.Kind ? &Cache[Key] : nullptr;
    }
  }
  return handleInfo(D->getType());
}
std::string foreignHandle(const ValueDecl *D, unsigned Bit) {
  const HandleInfo *H = handleInfo(D->getType());
  const unsigned Gl = BkGles20 | BkGles30; // (the two GL APIs' types are the same ones)
  if (!H || !H->Api || H->Api == Bit || ((H->Api & Gl) && (Bit & Gl))) return "";
  std::string T = D->getType().getAsString();
  if (auto *TT = D->getType()->getAs<TypedefType>()) T = TT->getDecl()->getName().str();
  return "'" + T + "' is a " + backendName(H->Api) + " type; " + backendName(Bit) + " code can't use it (use the " +
         std::string(backendPrefix(Bit)) + "_ or generic koi_ types)";
}
// The texel format of a storage texture parameter ("" if none).
std::string handleFormat(const ValueDecl *D) {
  const HandleInfo *H = declHandle(D);
  if (H && !H->Format.empty()) return H->Format;
  std::string F;
  hasOwnAnnotation(D, NTextureFormat, &F);
  return F;
}

// Vertex formats for koi_vertex_field(fmt): host size and alignment of the
// storage type (koi.h).
bool vertexFormatHost(const std::string &F, unsigned &Size, unsigned &Align) {
  static const std::map<std::string, std::pair<unsigned, unsigned>> M = [] {
    std::map<std::string, std::pair<unsigned, unsigned>> R;
    for (const char *S : {"uint8", "sint8", "unorm8", "snorm8"}) {
      std::string B = S;
      R[B] = {1, 1}, R[B + "x2"] = {2, 2}, R[B + "x4"] = {4, 4};
    }
    for (const char *S : {"uint16", "sint16", "unorm16", "snorm16", "float16"}) {
      std::string B = S;
      R[B] = {2, 2}, R[B + "x2"] = {4, 4}, R[B + "x4"] = {8, 4};
    }
    for (const char *S : {"float32", "uint32", "sint32"}) {
      std::string B = S;
      R[B] = {4, 4}, R[B + "x2"] = {8, 4}, R[B + "x3"] = {12, 4}, R[B + "x4"] = {16, 4};
    }
    R["unorm10_10_10_2"] = {4, 4};
    R["unorm8x4_bgra"] = {4, 4};
    R["snorm10_10_10_2"] = {4, 4};
    return R;
  }();
  auto It = M.find(F);
  if (It == M.end()) return false;
  Size = It->second.first, Align = It->second.second;
  return true;
}

// The WGSL type a vertex format is read as in the shader ("" if unknown).
std::string vertexFormatRead(const std::string &F) {
  unsigned Sz, Al;
  if (!vertexFormatHost(F, Sz, Al)) return "";
  if (F == "unorm10_10_10_2" || F == "snorm10_10_10_2" || F == "unorm8x4_bgra") return "vec4<f32>";
  std::string S = F.substr(0, 4) == "uint" ? "u32" : F.substr(0, 4) == "sint" ? "i32" : "f32";
  size_t X = F.find('x');
  return X == std::string::npos ? S : "vec" + F.substr(X + 1) + "<" + S + ">";
}

// Must match the runtime's prelude (runtime/devlink.c).
const char Prelude[] = "// Generated by the Koi runtime.\n"
                       "var<private> koi_global_id: vec3<u32>;\n"
                       "var<private> koi_local_id: vec3<u32>;\n"
                       "var<private> koi_workgroup_id: vec3<u32>;\n"
                       "var<private> koi_num_workgroups: vec3<u32>;\n"
                       "var<private> koi_local_index: u32;\n"
                       "var<private> koi_vertex_index: u32;\n"
                       "var<private> koi_instance_index: u32;\n"
                       "var<private> koi_frag_coord: vec4<f32>;\n"
                       "var<private> koi_front_facing: bool;\n"
                       "var<private> koi_sample_index: u32;\n"
                       "var<private> koi_sample_mask: u32;\n\n";

// Subgroups (FlagSubgroups): the extension, the built-ins and how the compute
// entry point sets them. Must match the runtime (koi__subgroups_* in koi.h).
// Subgroup operations may be used in divergent control flow, as in CUDA, so
// WGSL's subgroup uniformity diagnostic is off.
const char SubgroupsEnable[] = "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n";
const char SubgroupsVars[] = "var<private> koi_subgroup_size: u32;\n"
                             "var<private> koi_subgroup_invocation_id: u32;\n";
const char SubgroupsParams[] = ",\n           @builtin(subgroup_size) sgsize: u32,\n"
                               "           @builtin(subgroup_invocation_id) sginv: u32";
const char SubgroupsSet[] = "  koi_subgroup_size = sgsize; koi_subgroup_invocation_id = sginv;\n"
                            "  let koi_subgroup_size = sgsize;\n";

// The print buffer and its reservation function, for modules that use
// printf or assert. Must match koi__print_decl (runtime/devlink.c).
std::string printDecl(const std::string &Group) {
  return "@group(" + Group + ") @binding(127) var<storage, read_write> koi_print: array<atomic<u32>>;\n"
         "fn koi_print_reserve(n: u32) -> u32 {\n"
         "  let o = atomicAdd(&koi_print[0], n);\n"
         "  if (o + n > arrayLength(&koi_print) - 4u || o + n < o) {\n"
         "    atomicAdd(&koi_print[1], 1u);\n"
         "    return 0xffffffffu;\n"
         "  }\n"
         "  return o + 4u;\n"
         "}\n";
}

// Koi's vector and matrix types (koi.h) and their WGSL equivalents.
// Packed types (koi_u8_4, ...) are one u32 word on the device; their
// components are bit fields of PackBits bits.
bool isPackedFormat(const RecordDecl *RD) {
  StringRef N = RD->getName();
  return N == "koi_unorm8x4" || N == "koi_snorm8x4" || N == "koi_unorm16x2" || N == "koi_snorm16x2" ||
         N == "koi_unorm16x4" || N == "koi_snorm16x4" || N == "koi_unorm10_10_10_2" || N == "koi_float16x2" ||
         N == "koi_float16x4";
}

std::string pixelLocalBad(QualType T) {
  T = T.getCanonicalType().getUnqualifiedType();
  if (auto *AT = dyn_cast<ConstantArrayType>(T.getTypePtr())) return pixelLocalBad(AT->getElementType());
  if (T->isArrayType()) return "arrays of unknown size";
  if (auto *BT = T->getAs<BuiltinType>()) {
    switch (BT->getKind()) {
    case BuiltinType::Float: case BuiltinType::Int: case BuiltinType::UInt: return "";
    default: return "'" + T.getAsString() + "' (pixel-local storage holds 32-bit scalars and vectors, packed formats, "
                    "and structs and arrays of them)";
    }
  }
  if (auto *ET = T->getAs<EnumType>()) return pixelLocalBad(ET->getDecl()->getIntegerType());
  if (auto *RT = T->getAs<RecordType>()) {
    const RecordDecl *RD = RT->getDecl();
    if (isPackedFormat(RD)) return "";
    if (const VecInfo *V = vecInfo(RD)) {
      if (V->F16 || V->Matrix || V->PackBits)
        return "'" + RD->getName().str() + "' (pixel-local storage holds 32-bit scalars and vectors, packed formats "
               "such as koi_float16x4, and structs and arrays of them)";
      return "";
    }
    if (RD->isUnion()) return "unions";
    if (RD->field_empty()) return "empty structs";
    for (const FieldDecl *F : RD->fields()) {
      if (F->isBitField()) return "bit-fields";
      std::string X = pixelLocalBad(F->getType());
      if (!X.empty()) return X;
    }
    return "";
  }
  return "'" + T.getAsString() + "' (pixel-local storage holds 32-bit scalars and vectors, packed formats, and "
         "structs and arrays of them)";
}

const VecInfo *vecInfo(const RecordDecl *RD) {
  static const std::map<std::string, VecInfo> M = {
      {"koi_f32_2", {"vec2<f32>", 8, 8, false, false}},    {"koi_f32_3", {"vec3<f32>", 12, 16, false, false}},
      {"koi_f32_4", {"vec4<f32>", 16, 16, false, false}},  {"koi_i32_2", {"vec2<i32>", 8, 8, false, false}},
      {"koi_i32_3", {"vec3<i32>", 12, 16, false, false}},    {"koi_i32_4", {"vec4<i32>", 16, 16, false, false}},
      {"koi_u32_2", {"vec2<u32>", 8, 8, false, false}},     {"koi_u32_3", {"vec3<u32>", 12, 16, false, false}},
      {"koi_u32_4", {"vec4<u32>", 16, 16, false, false}},   {"koi_f16_2", {"vec2<f16>", 4, 4, true, false}},
      {"koi_f16_3", {"vec3<f16>", 6, 8, true, false}},      {"koi_f16_4", {"vec4<f16>", 8, 8, true, false}},
      {"koi_f32_2x2", {"mat2x2<f32>", 16, 8, false, true}}, {"koi_f32_3x3", {"mat3x3<f32>", 48, 16, false, true}},
      {"koi_f32_4x4", {"mat4x4<f32>", 64, 16, false, true}},
      {"koi_u8_4", {"u32", 4, 4, false, false, 8, false}}, {"koi_i8_4", {"u32", 4, 4, false, false, 8, true}},
      {"koi_u16_2", {"u32", 4, 4, false, false, 16, false}}, {"koi_i16_2", {"u32", 4, 4, false, false, 16, true}},
      // Packed vertex formats (koi.h): opaque words.
      {"koi_unorm8x4", {"u32", 4, 4, false, false}},   {"koi_snorm8x4", {"u32", 4, 4, false, false}},
      {"koi_unorm16x2", {"u32", 4, 4, false, false}},  {"koi_snorm16x2", {"u32", 4, 4, false, false}},
      {"koi_unorm10_10_10_2", {"u32", 4, 4, false, false}},
      {"koi_unorm16x4", {"vec2<u32>", 8, 8, false, false}}, {"koi_snorm16x4", {"vec2<u32>", 8, 8, false, false}},
      {"koi_float16x2", {"u32", 4, 4, false, false}}, {"koi_float16x4", {"vec2<u32>", 8, 8, false, false}},
  };
  auto It = M.find(RD->getName().str());
  return It == M.end() ? nullptr : &It->second;
}

// char and short: not value types in device code, but loadable from byte
// and 16-bit buffers and packed types, where they are held in an i32/u32.
bool isSmall(QualType T) {
  if (T.isNull()) return false;
  if (auto *BT = T.getCanonicalType()->getAs<BuiltinType>()) switch (BT->getKind()) {
    case BuiltinType::Char_S: case BuiltinType::Char_U: case BuiltinType::SChar: case BuiltinType::UChar:
    case BuiltinType::Short: case BuiltinType::UShort: return true;
    default: break;
    }
  return false;
}

namespace {

// A pointer known at compile time: where it points (Store, an array
// expression indexed by the offset) and how to pass that to a function
// template (Arg). Offsets are u32 element offsets kept in variables.
//   kernel pointer parameter K:  Store = Arg = "$bK$" (the binding)
//   template pointer parameter K: Store = "$pK$", Arg = "$aK$"
//   __workgroup__ / constant array: Store = Arg = its module-scope name
//   function-local array:  Store = "v_a", Arg = "F:<WGSL type>:v_a"
struct Ptr {
  std::string Store, Arg;
  QualType Elem;       // pointee type (may be _Atomic)
  bool Scalar = false; // a module-scope scalar (&workgroup_var): not indexed
  bool Bad = false;    // its value was rejected (already reported)
  bool Attr = false;   // a vertex attribute parameter: the current record
  bool Arena = false;  // an arena pointer: Store is an array<u32>, offsets are bytes; Store "" is null
};

// WGSL size and alignment of a type, and whether it can be shared with the
// host (stored in buffers or passed as a kernel argument) unchanged.
struct Layout {
  uint64_t Size = 4, Align = 4;
  bool HasArray = false;
  std::string Bad; // why the type cannot be shared, or ""
};

using Lines = std::vector<std::string>;

class Emitter {
public:
  ASTContext &Ctx;
  DiagnosticsEngine &Diags;
  TuOutput &Out;
  SourceManager &SM;
  std::map<const FunctionDecl *, std::set<const FunctionDecl *>> CallGraph;
  std::map<std::string, SourceLocation> Marks; // "file.c:L:C" -> location
  std::map<const RecordDecl *, std::string> StructName;
  std::map<std::string, Layout> StructLayout;
  std::map<const VarDecl *, std::string> GlobalName;
  std::set<std::string> StubTypeDone;
  // static device functions called by emitted code; others are not emitted
  // (headers such as koi.h define many)
  std::set<const FunctionDecl *> NeededStatic;
  // texture and sampler parameters: their WGSL names
  std::map<const VarDecl *, std::string> HandleNames;
  // built-ins each function reads directly (WGSL names)
  std::map<const FunctionDecl *, std::set<std::string>> FnBuiltins;
  std::set<std::string> CurBuiltins;
  // functions calling a barrier directly
  std::set<const FunctionDecl *> FnBarrier;
  // texture and sampler parameters: PFRead / PFWrite (storage access),
  // PFFiltered and PFNonFiltering, from the pre-pass (HandlePass)
  std::map<const ParmVarDecl *, unsigned> HandleBits;

  // per-function state
  std::set<std::string> CurDeps;
  unsigned CurFlags = 0;
  const FunctionDecl *CurFn = nullptr;
  std::map<const VarDecl *, Ptr> PtrVars; // pointer variables and parameters
  std::set<const VarDecl *> AddrTaken;     // locals whose address is taken: array<T, 1>
  Lines Pre;           // pre-statements of the statement being translated
  std::string CurMark; // " // file.c:L:C" of that statement
  SourceLocation CurLoc; // and its location
  unsigned TmpN = 0;

  Emitter(ASTContext &C, DiagnosticsEngine &D, TuOutput &O)
      : Ctx(C), Diags(D), Out(O), SM(C.getSourceManager()) {}

  std::set<std::pair<unsigned, std::string>> Reported; // each error once (types are checked at every use)
  void err(SourceLocation L, const std::string &M) {
    if (!Reported.insert({L.getRawEncoding(), M}).second) return;
    Diags.Report(L, Diags.getCustomDiagID(DiagnosticsEngine::Error, "%0")) << M;
  }
  void note(SourceLocation L, const std::string &M) {
    Diags.Report(L, Diags.getCustomDiagID(DiagnosticsEngine::Note, "%0")) << M;
  }

  std::string locStr(SourceLocation L) {
    PresumedLoc P = SM.getPresumedLoc(SM.getExpansionLoc(L));
    if (!P.isValid()) return "?";
    std::string S = std::string(P.getFilename()) + ":" + std::to_string(P.getLine()) + ":" + std::to_string(P.getColumn());
    for (char &C : S)
      if (C == '\t' || C == '\n') C = ' ';
    return S;
  }
  // Calls between device functions and where they happen (for the note).
  std::map<std::pair<const FunctionDecl *, const FunctionDecl *>, SourceLocation> CallLocs;

  // The link-time note (see TuOutput::Note). Draws: (vertex, fragment, loc).
  void writeNote(const std::vector<std::array<std::string, 3>> &Draws) {
    auto H = [](const std::string &S) { return hex8(llvm::xxh3_64bits(S)); };
    for (auto &S : Out.Structs)
      if (!S.second.Loc.empty()) Out.Note.push_back("I\t" + S.first + "\t" + H(S.second.Wgsl) + "\t" + S.second.Loc);
    for (auto &I : Out.Items)
      if (!I.Loc.empty()) Out.Note.push_back("I\t" + I.Name + "\t" + H(I.Wgsl) + "\t" + I.Loc);
    for (auto &C : CallLocs) {
      const FunctionDecl *From = C.first.first, *To = C.first.second;
      std::string FN = isEntry(kindOf(From)) ? "k_" + From->getName().str() : fnName(From);
      Out.Note.push_back("C\t" + FN + "\t" + fnName(To) + "\t" + locStr(C.second) + "\t" + locStr(To->getLocation()));
    }
    for (auto &K : Out.Kernels)
      if (K.Stage != StageCompute && K.HasWgsl) // the varyings come from the WGSL entry
        Out.Note.push_back("S\t" + std::to_string(K.Stage) + "\t" + K.Name + "\t" + K.IoType + "\t" + K.IoSig + "\t" +
                           locStr(K.Loc));
    for (auto &D : Draws) Out.Note.push_back("W\t" + D[0] + "\t" + D[1] + "\t" + D[2]);
  }

  std::string fnName(const FunctionDecl *FD) {
    if (FD->getFormalLinkage() == Linkage::External) return "f_" + FD->getName().str();
    return "f_" + FD->getName().str() + "_t" + Out.TuHash;
  }

  // ---- source markers
  void mark(SourceLocation L) {
    if (L.isInvalid()) return;
    SourceLocation E = SM.getExpansionLoc(L);
    PresumedLoc P = SM.getPresumedLoc(E);
    if (P.isInvalid()) return;
    std::string M = llvm::sys::path::filename(P.getFilename()).str() + ":" + std::to_string(P.getLine()) + ":" +
                    std::to_string(P.getColumn());
    CurMark = " // " + M;
    CurLoc = L;
    Marks.emplace(M, E);
  }

  // ---- pre-statements
  void pre(const std::string &S) { Pre.push_back(S + CurMark); }
  template <class F> Lines capture(F Fn) {
    Lines Saved;
    Saved.swap(Pre);
    Fn();
    Saved.swap(Pre);
    return Saved; // what Fn emitted
  }
  void preBlock(const Lines &L) {
    for (auto &S : L) Pre.push_back("  " + S);
  }
  std::string tmp() { return "t_" + std::to_string(TmpN++); }
  std::string letTmp(const std::string &V) {
    std::string T = tmp();
    pre("let " + T + " = " + V + ";");
    return T;
  }

  // ---- types
  std::string type(QualType QT, SourceLocation L) {
    if (QT.isNull() || QT->isDependentType()) return "i32"; // an invalid expression Clang already reported
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    if (auto *BT = T->getAs<BuiltinType>()) {
      switch (BT->getKind()) {
      case BuiltinType::Int: return "i32";
      case BuiltinType::UInt: return "u32";
      case BuiltinType::Float: return "f32";
      case BuiltinType::Float16:
      case BuiltinType::Half: CurFlags |= FlagF16; return "f16";
      case BuiltinType::Bool: return "bool";
      case BuiltinType::Void: return "";
      case BuiltinType::Double:
      case BuiltinType::LongDouble:
        err(L, "'double' is not supported in device code (WebGPU has no 64-bit floats)");
        return "f32";
      case BuiltinType::Long:
      case BuiltinType::ULong:
        if (Ctx.getTypeSize(T) == 32) return BT->getKind() == BuiltinType::Long ? "i32" : "u32";
        [[fallthrough]];
      case BuiltinType::LongLong:
      case BuiltinType::ULongLong:
        if (auto *TT = QT->getAs<TypedefType>()) { // size_t, ptrdiff_t, ...: name the 32-bit replacement
          std::string TN = TT->getDecl()->getName().str();
          if (TN == "size_t" || TN == "ssize_t" || TN == "uintptr_t" || TN == "ptrdiff_t" || TN == "intptr_t") {
            bool U = TN == "size_t" || TN == "uintptr_t";
            err(L, "'" + TN + "' is 64-bit on this host, which device code does not support; use '" +
                       (U ? "koi_size" : "koi_ptrdiff") + "' (32-bit on the host and the device)");
            return U ? "u32" : "i32";
          }
        }
        err(L, "64-bit integer type '" + QT.getAsString() + "' is not supported in device code");
        return "i32";
      case BuiltinType::Char_S: case BuiltinType::Char_U: case BuiltinType::SChar: case BuiltinType::UChar:
      case BuiltinType::Short: case BuiltinType::UShort:
        err(L, "'" + QT.getAsString() + "' is only supported as a local variable, parameter or return value in device "
               "code (use int or unsigned here)");
        return "i32";
      default:
        err(L, "type '" + QT.getAsString() + "' is not supported in device code");
        return "i32";
      }
    }
    if (auto *ET = T->getAs<EnumType>()) return type(ET->getDecl()->getIntegerType(), L);
    if (auto *RT = T->getAs<RecordType>()) {
      RecordDecl *RD = RT->getDecl();
      if (const VecInfo *V = vecInfo(RD)) {
        if (V->F16) CurFlags |= FlagF16;
        return V->Wgsl;
      }
      return structType(RD, L);
    }
    if (auto *AT = dyn_cast<ConstantArrayType>(T.getTypePtr()))
      return "array<" + type(AT->getElementType(), L) + ", " + std::to_string(AT->getSize().getZExtValue()) + ">";
    if (T->isArrayType()) {
      err(L, "arrays without a constant size are not supported in device code");
      return "i32";
    }
    if (isHandleType(QT)) {
      err(L, "textures and samplers can only be parameters in device code (they cannot be stored, copied into "
             "variables or returned)");
      return "i32";
    }
    if (T->isPointerType()) return addrType(); // in memory: a device address (see arenas)
    if (auto *AT = T->getAs<AtomicType>()) {
      QualType V = AT->getValueType().getCanonicalType();
      if (V->isSpecificBuiltinType(BuiltinType::Int) || (V->isSpecificBuiltinType(BuiltinType::Long) && Ctx.getTypeSize(V) == 32))
        return "atomic<i32>";
      if (V->isSpecificBuiltinType(BuiltinType::UInt) || (V->isSpecificBuiltinType(BuiltinType::ULong) && Ctx.getTypeSize(V) == 32) ||
          isSmall(V))
        return "atomic<u32>";
      err(L, "only _Atomic int, unsigned, and 8/16-bit integer types are supported in device code");
      return "atomic<i32>";
    }
    if (T->isAtomicType()) {
      err(L, "atomic types are not supported in device code yet");
      return "i32";
    }
    err(L, "type '" + QT.getAsString() + "' is not supported in device code");
    return "i32";
  }

  static bool isScalarOrVector(const std::string &T) {
    return T == "i32" || T == "u32" || T == "f32" || T == "f16" || T == "bool" || T.rfind("vec", 0) == 0;
  }

  Layout layout(QualType QT, SourceLocation L) {
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    Layout R;
    if (auto *ET = T->getAs<EnumType>()) return layout(ET->getDecl()->getIntegerType(), L);
    if (T->isPointerType()) {
      R.Size = R.Align = ptr64() ? 8 : 4;
      return R;
    }
    if (auto *BT = T->getAs<BuiltinType>()) {
      if (BT->getKind() == BuiltinType::Float16 || BT->getKind() == BuiltinType::Half) R.Size = R.Align = 2;
      if (BT->getKind() == BuiltinType::Bool) R.Bad = "'_Bool' cannot be stored in GPU buffers (use int)";
      return R;
    }
    if (auto *RT = T->getAs<RecordType>()) {
      if (const VecInfo *V = vecInfo(RT->getDecl())) {
        R.Size = V->Size, R.Align = V->Align;
        return R;
      }
      std::string N = type(T, L);
      auto It = StructLayout.find(N);
      return It == StructLayout.end() ? R : It->second;
    }
    if (auto *AT = dyn_cast<ConstantArrayType>(T.getTypePtr())) {
      Layout E = layout(AT->getElementType(), L);
      R = E;
      R.Size = AT->getSize().getZExtValue() * roundUp(E.Align, E.Size);
      R.HasArray = true;
      return R;
    }
    return R;
  }

  // A C struct as a WGSL struct. The WGSL layout is made to match the host's
  // (for buffers and kernel arguments) with @size/@align where they differ;
  // the struct is marked unshareable if no attributes can make them match.
  std::string structType(RecordDecl *RD, SourceLocation L) {
    if (RD->getName().starts_with("koi_vertex_")) { // vertex format storage
      err(L, "'" + RD->getName().str() + "' values exist only in vertex attribute records in device code; read the "
                 "field with koi_vertex_unpack");
      return "u32";
    }
    if (auto It = StructName.find(RD); It != StructName.end()) {
      CurDeps.insert(It->second);
      if (Out.Structs[It->second].Flags & FlagF16) CurFlags |= FlagF16;
      return It->second;
    }
    std::string N = RD->getName().str();
    if (N.empty())
      if (auto *TD = RD->getTypedefNameForAnonDecl()) N = TD->getName().str();
    if (RD->isUnion()) {
      err(L, "unions are not supported in device code");
      return "i32";
    }
    if (!RD->isCompleteDefinition()) {
      err(L, "incomplete struct type '" + N + "' in device code");
      return "i32";
    }
    if (RD->hasAttr<PackedAttr>()) err(L, "packed structs are not supported in device code");
    std::vector<FieldDecl *> Fs; // not (field_begin(), field_end()): libc++ rejects the iterator
    for (FieldDecl *F : RD->fields()) Fs.push_back(F);
    if (Fs.empty()) {
      err(L, "empty structs are not supported in device code");
      return "i32";
    }

    unsigned SavedFlags = CurFlags;
    std::set<std::string> SavedDeps;
    SavedDeps.swap(CurDeps);
    CurFlags = 0;
    std::vector<std::string> FT;
    std::vector<Layout> FL;
    Layout SL;
    bool HasVertexField = false;
    for (FieldDecl *F : Fs) {
      std::string VFmt;
      if (hasOwnAnnotation(F, NVertexFormat, &VFmt)) { // read as its converted type
        HasVertexField = true;
        std::string RT = vertexFormatRead(VFmt);
        if (RT.empty()) err(F->getLocation(), "unknown vertex format '" + VFmt + "'");
        FT.push_back(RT.empty() ? "u32" : RT);
        Layout X;
        X.Size = Ctx.getTypeSizeInChars(F->getType()).getQuantity();
        X.Align = Ctx.getTypeAlignInChars(F->getType()).getQuantity();
        X.Bad = "vertex format field";
        FL.push_back(X);
        continue;
      }
      if (F->isBitField()) err(F->getLocation(), "bit-fields are not supported in device code");
      FT.push_back(type(F->getType(), F->getLocation()));
      FL.push_back(layout(F->getType(), F->getLocation()));
      if (SL.Bad.empty() && !FL.back().Bad.empty()) SL.Bad = "field '" + F->getName().str() + "': " + FL.back().Bad;
      SL.HasArray |= FL.back().HasArray;
    }
    unsigned Flags = CurFlags;
    std::set<std::string> Deps;
    Deps.swap(CurDeps);
    CurDeps.swap(SavedDeps);
    CurFlags = SavedFlags | Flags;

    // Match the host layout.
    const ASTRecordLayout &RL = Ctx.getASTRecordLayout(RD);
    uint64_t HostSize = RL.getSize().getQuantity(), HostAlign = RL.getAlignment().getQuantity();
    size_t NF = Fs.size();
    std::vector<uint64_t> SizeAttr(NF, 0), AlignAttr(NF, 0), Off(NF, 0);
    uint64_t End = 0, MaxA = 1;
    for (size_t i = 0; i < NF; ++i) {
      uint64_t HostOff = RL.getFieldOffset(i) / 8, Natural = roundUp(FL[i].Align, End);
      if (HostOff < Natural) {
        if (SL.Bad.empty())
          SL.Bad = "field '" + Fs[i]->getName().str() + "' is at offset " + std::to_string(HostOff) +
                   " on the host, but WGSL places it at " + std::to_string(Natural);
      } else if (HostOff > Natural) {
        SizeAttr[i - 1] = HostOff - Off[i - 1]; // i > 0: the first field is at offset 0
      }
      Off[i] = HostOff;
      End = HostOff + FL[i].Size;
      MaxA = std::max<uint64_t>(MaxA, FL[i].Align);
    }
    if (HostAlign > MaxA) AlignAttr[0] = MaxA = HostAlign;
    if (HostSize > roundUp(MaxA, End)) SizeAttr[NF - 1] = HostSize - Off[NF - 1];
    if (SL.Bad.empty() && (HostSize < roundUp(MaxA, End) || HostSize % MaxA))
      SL.Bad = "its size is " + std::to_string(HostSize) + " bytes on the host but " +
               std::to_string(roundUp(MaxA, End)) + " in WGSL";
    SL.Size = HostSize;
    SL.Align = MaxA;
    if (HasVertexField)
      SL.Bad = "it has koi_vertex_field members, which only vertex attribute records can have";

    std::string Body;
    for (size_t i = 0; i < NF; ++i) {
      Body += "  ";
      if (SL.Bad.empty()) { // layout attributes only matter for host-shared use
        if (AlignAttr[i]) Body += "@align(" + std::to_string(AlignAttr[i]) + ") ";
        if (SizeAttr[i]) Body += "@size(" + std::to_string(SizeAttr[i]) + ") ";
      }
      Body += "m_" + Fs[i]->getName().str() + ": " + FT[i] + ",\n";
    }
    // Structural name: identical definitions in different files get the same
    // name and are merged at device-link time.
    std::string WN = "S_" + (N.empty() ? std::string("anon") : N) + "_" + hex8(llvm::xxh3_64bits(N + "\n" + Body));
    std::string DepStr;
    for (auto &D : Deps) DepStr += (DepStr.empty() ? "" : ",") + D;
    Out.Structs[WN] = {WN, DepStr, "struct " + WN + " {\n" + Body + "}\n", Flags, locStr(RD->getLocation())};
    StructName[RD] = WN;
    StructLayout[WN] = SL;
    CurDeps.insert(WN);
    return WN;
  }

  // Whether T is or holds an _Atomic.
  static bool hasAtomic(QualType T) {
    T = T.getCanonicalType();
    if (T->isAtomicType()) return true;
    if (auto *AT = dyn_cast<ArrayType>(T.getTypePtr())) return hasAtomic(AT->getElementType());
    if (auto *RT = T->getAs<RecordType>())
      for (FieldDecl *F : RT->getDecl()->fields())
        if (hasAtomic(F->getType())) return true;
    return false;
  }

  // WGSL's uniform address space, without uniform_buffer_standard_layout:
  // the alignment a member of type T needs there (structs and arrays round
  // up to 16).
  uint64_t uniformAlign(QualType T, SourceLocation L) {
    T = T.getCanonicalType().getUnqualifiedType();
    if (auto *AT = dyn_cast<ConstantArrayType>(T.getTypePtr())) return roundUp(16, layout(AT->getElementType(), L).Align);
    uint64_t A = layout(T, L).Align;
    return isStruct(T) ? roundUp(16, A) : A;
  }
  static bool isStruct(QualType T) {
    auto *RT = T.getCanonicalType()->getAs<RecordType>();
    return RT && !vecInfo(RT->getDecl());
  }
  // Why a value of type T (named What) breaks the uniform layout rules
  // inside it, or "": array strides a multiple of 16, members at multiples
  // of their uniform alignment, and a member after a struct at least the
  // struct's size rounded up to 16 after its start.
  std::string uniformWhy(QualType T, const std::string &What, SourceLocation L) {
    T = T.getCanonicalType().getUnqualifiedType();
    if (auto *AT = dyn_cast<ConstantArrayType>(T.getTypePtr())) {
      Layout E = layout(AT->getElementType(), L);
      uint64_t Stride = roundUp(E.Align, E.Size);
      if (Stride % 16)
        return What + " is an array with a stride of " + std::to_string(Stride) + " bytes (uniform buffers need a "
               "multiple of 16)";
      return uniformWhy(AT->getElementType(), What + "[]", L);
    }
    if (!isStruct(T)) return "";
    RecordDecl *RD = T->getAs<RecordType>()->getDecl();
    const ASTRecordLayout &RL = Ctx.getASTRecordLayout(RD);
    std::vector<FieldDecl *> Fs;
    for (FieldDecl *F : RD->fields()) Fs.push_back(F);
    for (size_t i = 0; i < Fs.size(); ++i) {
      QualType FT = Fs[i]->getType();
      std::string N = What + "." + Fs[i]->getName().str();
      uint64_t Off = RL.getFieldOffset(i) / 8, A = uniformAlign(FT, L);
      if (Off % A)
        return N + " is at offset " + std::to_string(Off) + ", not a multiple of " + std::to_string(A);
      if (isStruct(FT) && i + 1 < Fs.size()) {
        uint64_t Need = roundUp(16, layout(FT, L).Size), Next = RL.getFieldOffset(i + 1) / 8;
        if (Next - Off < Need)
          return N + " is followed by a member " + std::to_string(Next - Off) + " bytes after its start (uniform "
                 "buffers need " + std::to_string(Need) + ")";
      }
      std::string W = uniformWhy(FT, N, L);
      if (!W.empty()) return W;
    }
    return "";
  }

  // Reports an error if T cannot be shared with the host as described.
  void requireShareable(QualType T, SourceLocation L, const std::string &What, bool InBuffer) {
    Layout Lay = layout(T, L);
    std::string Why = Lay.Bad;
    if (Why.empty() && InBuffer && roundUp(Lay.Align, Lay.Size) != (uint64_t)Ctx.getTypeSizeInChars(T).getQuantity())
      Why = "its array stride is " + std::to_string(roundUp(Lay.Align, Lay.Size)) + " bytes in WGSL but " +
            std::to_string(Ctx.getTypeSizeInChars(T).getQuantity()) + " on the host";
    if (!Why.empty()) err(L, What + " type '" + T.getAsString() + "' cannot be shared with the host: " + Why);
  }

  // ---- constants
  std::string intLit(const llvm::APSInt &V, QualType T, SourceLocation L) {
    std::string W = isSmall(T) ? carrier(T) : type(T, L);
    if (W == "bool") return V.getBoolValue() ? "true" : "false";
    if (W == "u32") return std::to_string((uint32_t)V.getExtValue()) + "u";
    int64_t S = V.isSigned() ? V.getExtValue() : (int64_t)(int32_t)(uint32_t)V.getZExtValue();
    if (S == INT32_MIN) return "i32(-2147483648)"; // 2147483648i is not a valid literal
    return std::to_string(S) + "i";
  }
  std::string floatLit(llvm::APFloat V, bool Half, SourceLocation L) {
    bool LosesInfo;
    V.convert(Half ? llvm::APFloat::IEEEhalf() : llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven,
              &LosesInfo);
    if (!V.isFinite()) {
      err(L, std::string("this constant is ") + (V.isNaN() ? "NaN" : "infinite") + " as a " +
                 (Half ? "half" : "float") + ", which WGSL cannot represent");
      return Half ? "0.0h" : "0.0f";
    }
    llvm::SmallString<32> S;
    V.toString(S, Half ? 5 : 9, 0);
    std::string R = S.str().str();
    if (R.find_first_of(".eE") == std::string::npos) R += ".0";
    return R + (Half ? "h" : "f");
  }
  // Constant-folds int, float and half expressions. WGSL rejects constant
  // expressions that overflow, so C's results are computed here.
  bool fold(const Expr *E, std::string &R) {
    if (!E->isPRValue() || E->isValueDependent()) return false;
    QualType T = E->getType().getCanonicalType();
    SourceLocation L = E->getExprLoc();
    if (T->isIntegralOrEnumerationType() && Ctx.getTypeSize(T) > 32) {
      // 64-bit constants (sizeof arithmetic) that fit in 32 bits
      Expr::EvalResult ER;
      if (!E->EvaluateAsInt(ER, Ctx)) return false;
      const llvm::APSInt &V = ER.Val.getInt();
      if (T->isUnsignedIntegerOrEnumerationType()) {
        if (V.getActiveBits() > 32) return false;
        R = std::to_string(V.getZExtValue()) + "u";
      } else {
        if (V.getSignificantBits() > 32) return false;
        int64_t S = V.getExtValue();
        R = S == INT32_MIN ? "i32(-2147483648)" : std::to_string(S) + "i";
      }
      return true;
    }
    if (T->isIntegralOrEnumerationType()) {
      SmallVector<PartialDiagnosticAt, 4> Notes;
      Expr::EvalResult ER;
      ER.Diag = &Notes;
      bool Ok = E->EvaluateAsInt(ER, Ctx);
      for (auto &N : Notes)
        if (N.second.getDiagID() == diag::note_constexpr_overflow) {
          err(L, "integer overflow in a constant expression");
          R = "0i";
          return true;
        }
      if (!Ok) return false;
      R = intLit(ER.Val.getInt(), T, L);
      return true;
    }
    bool Half = T->isSpecificBuiltinType(BuiltinType::Float16) || T->isSpecificBuiltinType(BuiltinType::Half);
    if (T->isSpecificBuiltinType(BuiltinType::Float) || Half) {
      llvm::APFloat V(0.0f);
      if (!E->EvaluateAsFloat(V, Ctx)) return false;
      if (Half) CurFlags |= FlagF16;
      R = floatLit(V, Half, L);
      return true;
    }
    return false;
  }
  bool constInt(const Expr *E, int64_t &V) {
    Expr::EvalResult ER;
    if (!E->EvaluateAsInt(ER, Ctx)) return false;
    V = ER.Val.getInt().getExtValue();
    return true;
  }
  // C undefined behavior that WGSL rejects at shader creation.
  void checkDivShift(BinaryOperatorKind Op, const Expr *LHS, const Expr *RHS, SourceLocation L) {
    int64_t V;
    if ((Op == BO_Div || Op == BO_Rem || Op == BO_DivAssign || Op == BO_RemAssign) &&
        LHS->getType()->isIntegerType() && constInt(RHS, V) && V == 0)
      err(L, "integer division by zero");
    if ((Op == BO_Shl || Op == BO_Shr || Op == BO_ShlAssign || Op == BO_ShrAssign) && constInt(RHS, V) &&
        (V < 0 || V >= 32))
      err(L, "shift count " + std::to_string(V) + " is out of range (0 to 31)");
  }

  // ---- expressions
  static const Expr *skipParens(const Expr *E) {
    while (true) {
      if (auto *P = dyn_cast<ParenExpr>(E)) E = P->getSubExpr();
      else if (auto *G = dyn_cast<GenericSelectionExpr>(E)) E = G->getResultExpr();
      else if (auto *F = dyn_cast<FullExpr>(E)) E = F->getSubExpr();
      else return E;
    }
  }
  static bool isBoolExpr(const Expr *E) {
    E = skipParens(E);
    if (auto *BO = dyn_cast<BinaryOperator>(E)) return BO->isComparisonOp() || BO->isLogicalOp();
    if (auto *UO = dyn_cast<UnaryOperator>(E)) return UO->getOpcode() == UO_LNot;
    if (auto *IC = dyn_cast<ImplicitCastExpr>(E))
      if (IC->getCastKind() == CK_IntegralToBoolean || IC->getCastKind() == CK_FloatingToBoolean) return true;
    return E->getType()->isBooleanType();
  }
  // Does translating E produce pre-statements?
  bool needsPre(const Expr *E) {
    if (!E || isa<UnaryExprOrTypeTraitExpr>(E)) return false;
    if (auto *BO = dyn_cast<BinaryOperator>(E))
      if (BO->isAssignmentOp() || BO->getOpcode() == BO_Comma) return true;
    if (auto *UO = dyn_cast<UnaryOperator>(E))
      if (UO->isIncrementDecrementOp()) return true;
    if (auto *CO = dyn_cast<ConditionalOperator>(E))
      if (CO->getTrueExpr()->HasSideEffects(Ctx) || CO->getFalseExpr()->HasSideEffects(Ctx)) return true;
    for (const Stmt *C : E->children())
      if (auto *CE = dyn_cast_or_null<Expr>(C); CE && needsPre(CE)) return true;
    return false;
  }

  std::string zeroOf(const Expr *E) {
    std::string T = isSmall(E->getType()) ? carrier(E->getType()) : type(E->getType(), E->getExprLoc());
    return T == "u32" ? "0u" : T == "f32" ? "0.0f" : T == "f16" ? "0.0h" : "0i";
  }
  std::string cond(const Expr *E) { // a WGSL bool
    std::string F;
    bool B;
    if (!E->HasSideEffects(Ctx) && E->EvaluateAsBooleanCondition(B, Ctx)) return B ? "true" : "false";
    if (E->getType()->isPointerType()) { // a pointer as a condition: not null
      Ptr P;
      std::string Off;
      if (!ptrExpr(E, P, Off)) return "false";
      if (!P.Arena) {
        err(E->getExprLoc(), "only arena pointers can be null; this pointer is never null in device code");
        return "true";
      }
      return "(" + Off + " != " + ArenaNull + ")";
    }
    if (isBoolExpr(E)) return boolExpr(E);
    return "(" + expr(E) + " != " + zeroOf(E) + ")";
  }
  std::string boolExpr(const Expr *E) {
    E = skipParens(E);
    if (auto *IC = dyn_cast<ImplicitCastExpr>(E))
      if (IC->getCastKind() == CK_IntegralToBoolean || IC->getCastKind() == CK_FloatingToBoolean ||
          IC->getCastKind() == CK_PointerToBoolean)
        return cond(IC->getSubExpr());
    if (auto *BO = dyn_cast<BinaryOperator>(E)) {
      if (BO->isLogicalOp()) return logical(BO);
      if (BO->getLHS()->getType()->isPointerType() || BO->getRHS()->getType()->isPointerType()) return ptrBinary(BO);
      std::string L, R;
      operands(BO->getLHS(), BO->getRHS(), L, R);
      return arith(L, BO->getOpcodeStr().str(), R, BO->getType(), BO->getExprLoc());
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E)) return "!" + cond(UO->getSubExpr());
    return expr(E);
  }
  // && and ||: WGSL short-circuits too, but pre-statements of the right
  // operand must only run when it is evaluated.
  std::string logical(const BinaryOperator *BO) {
    bool And = BO->getOpcode() == BO_LAnd;
    std::string L = cond(BO->getLHS());
    if (!needsPre(BO->getRHS())) return "(" + L + (And ? " && " : " || ") + cond(BO->getRHS()) + ")";
    std::string T = tmp(), R;
    pre("var " + T + " = " + L + ";");
    Lines RL = capture([&] { R = cond(BO->getRHS()); });
    pre("if " + std::string(And ? "" : "!") + T + " {");
    preBlock(RL);
    pre("  " + T + " = " + R + ";");
    pre("}");
    return T;
  }
  // Two operands in order. If the second has pre-statements, a first
  // operand with side effects is evaluated into a temporary before them.
  void operands(const Expr *A, const Expr *B, std::string &AS, std::string &BS) {
    AS = expr(A);
    if (needsPre(B) && A->HasSideEffects(Ctx)) AS = letTmp(AS);
    BS = expr(B);
  }

  // ---- pointers
  static std::string u32Of(const std::string &E, const std::string &T) { return T == "u32" ? E : "u32(" + E + ")"; }
  static std::string addOff(const std::string &Off, const std::string &I, bool Sub = false) {
    if (Off == "0u" && !Sub) return I;
    return "(" + Off + (Sub ? " - " : " + ") + I + ")";
  }
  std::string index(const Expr *Idx) {
    std::string F;
    if (fold(Idx, F)) return F.back() == 'u' ? F : "u32(" + F + ")";
    return u32Of(expr(Idx), type(Idx->getType(), Idx->getExprLoc()));
  }
  static bool isVecType(QualType T) { // vectors (not packed types or matrices)
    if (auto *RT = T.getCanonicalType()->getAs<RecordType>())
      if (const VecInfo *V = vecInfo(RT->getDecl())) return !V->Matrix && !V->PackBits && !isWrapType(T);
    return false;
  }
  static bool isMatType(QualType T) {
    if (auto *RT = T.getCanonicalType()->getAs<RecordType>())
      if (const VecInfo *V = vecInfo(RT->getDecl())) return V->Matrix;
    return false;
  }
  static bool sameElem(QualType A, QualType B) {
    return A.getCanonicalType().getUnqualifiedType() == B.getCanonicalType().getUnqualifiedType();
  }

  // Locals whose address is taken are emitted as array<T, 1>, so a pointer
  // to them is like a pointer into a one-element array.
  void collectAddrTaken(const Stmt *S) {
    if (!S) return;
    if (auto *UO = dyn_cast<UnaryOperator>(S); UO && UO->getOpcode() == UO_AddrOf)
      if (auto *DR = dyn_cast<DeclRefExpr>(UO->getSubExpr()->IgnoreParens()))
        if (auto *VD = dyn_cast<VarDecl>(DR->getDecl());
            VD && !VD->hasGlobalStorage() && !VD->getType()->isArrayType())
          AddrTaken.insert(VD);
    for (const Stmt *C : S->children()) collectAddrTaken(C);
  }

  // The storage a decayed array lvalue refers to.
  bool arrayBase(const Expr *A, Ptr &P) {
    A = skipParens(A);
    SourceLocation L = A->getExprLoc();
    if (auto *AT = Ctx.getAsArrayType(A->getType())) P.Elem = AT->getElementType();
    if (auto *DR = dyn_cast<DeclRefExpr>(A))
      if (auto *VD = dyn_cast<VarDecl>(DR->getDecl())) {
        if (VD->hasGlobalStorage()) {
          P.Store = P.Arg = globalVar(VD, L);
          return true;
        }
        std::string N = "v_" + VD->getName().str();
        P.Store = N;
        P.Arg = "F:" + type(VD->getType(), L) + ":" + N;
        return true;
      }
    if (isa<StringLiteral>(A)) err(L, "strings are not supported in device code");
    else err(L, "pointers into struct fields or nested arrays are not supported in device code");
    return false;
  }

  // Evaluates a pointer-typed expression: its storage and element offset.
  bool ptrExpr(const Expr *E, Ptr &P, std::string &Off) {
    E = skipParens(E);
    SourceLocation L = E->getExprLoc();
    if (auto *CE = dyn_cast<CastExpr>(E)) {
      const Expr *Sub = skipParens(CE->getSubExpr());
      switch (CE->getCastKind()) {
      case CK_LValueToRValue:
        if (!isa<DeclRefExpr>(Sub) && Sub->getType()->isPointerType()) return loadedPtr(Sub, P, Off);
        return ptrExpr(Sub, P, Off);
      case CK_NoOp: return ptrExpr(Sub, P, Off);
      case CK_BitCast:
        if (!ptrExpr(Sub, P, Off)) return false;
        if (!P.Arena) {
          err(L, "only arena pointers (void * and __arena__ parameters, and pointers derived from them) can be "
                 "converted in device code");
          return false;
        }
        P.Elem = CE->getType()->getPointeeType();
        return true;
      case CK_ArrayToPointerDecay:
        if (isArenaLvalue(Sub)) {
          if (!arenaAddr(Sub, P, Off)) return false;
          P.Elem = CE->getType()->getPointeeType();
          return true;
        }
        Off = "0u";
        return arrayBase(Sub, P);
      case CK_NullToPointer:
        P = Ptr();
        P.Arena = true; // only arena pointers can be null; Store is bound by use
        P.Elem = CE->getType()->getPointeeType();
        Off = ArenaNull;
        return true;
      default:
        err(L, "pointer conversions are not supported in device code");
        return false;
      }
    }
    if (auto *DR = dyn_cast<DeclRefExpr>(E)) {
      auto *VD = dyn_cast<VarDecl>(DR->getDecl());
      auto It = VD ? PtrVars.find(VD) : PtrVars.end();
      if (It == PtrVars.end()) {
        err(L, VD && VD->hasGlobalStorage() ? "global pointers are not supported in device code"
                                            : "pointer '" + DR->getDecl()->getName().str() +
                                                  "' is used before it is given a value");
        return false;
      }
      P = It->second;
      Off = P.Attr ? "0u" : "v_" + VD->getName().str();
      return !P.Bad;
    }
    if (auto *BO = dyn_cast<BinaryOperator>(E); BO && (BO->getOpcode() == BO_Add || BO->getOpcode() == BO_Sub)) {
      const Expr *PE = BO->getLHS(), *IE = BO->getRHS();
      if (!PE->getType()->isPointerType()) std::swap(PE, IE);
      if (!ptrExpr(PE, P, Off)) return false;
      if (needsPre(IE) && PE->HasSideEffects(Ctx)) Off = letTmp(Off);
      Off = addOff(Off, P.Arena ? scaled(index(IE), sizeOf(P.Elem)) : index(IE), BO->getOpcode() == BO_Sub);
      return true;
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E)) {
      if (UO->getOpcode() == UO_AddrOf) {
        const Expr *S = skipParens(UO->getSubExpr());
        if (isArenaLvalue(S)) {
          if (!arenaAddr(S, P, Off)) return false;
          P.Elem = S->getType();
          return true;
        }
        if (auto *AS = dyn_cast<ArraySubscriptExpr>(S)) {
          if (!ptrExpr(AS->getBase(), P, Off)) return false;
          Off = addOff(Off, index(AS->getIdx()));
          return true;
        }
        if (auto *D = dyn_cast<UnaryOperator>(S); D && D->getOpcode() == UO_Deref) return ptrExpr(D->getSubExpr(), P, Off);
        if (auto *DR = dyn_cast<DeclRefExpr>(S))
          if (auto *VD = dyn_cast<VarDecl>(DR->getDecl())) {
            P.Elem = VD->getType();
            Off = "0u";
            if (VD->hasGlobalStorage()) {
              P.Store = P.Arg = globalVar(VD, L);
              P.Scalar = true;
              return true;
            }
            if (AddrTaken.count(VD)) {
              std::string N = "v_" + VD->getName().str();
              P.Store = N;
              P.Arg = "F:array<" + type(VD->getType(), L) + ", 1>:" + N;
              return true;
            }
          }
        if (isa<MemberExpr>(S)) err(L, "pointers to struct fields are not supported in device code");
        else err(L, "taking the address of this expression is not supported in device code");
        return false;
      }
      if (UO->isIncrementDecrementOp()) { // p++ as a value
        auto *DR = dyn_cast<DeclRefExpr>(skipParens(UO->getSubExpr()));
        if (!DR || !ptrExpr(DR, P, Off)) {
          if (!DR) err(L, "this pointer expression is not supported in device code");
          return false;
        }
        std::string Old = UO->isPostfix() ? letTmp(Off) : "";
        std::string Step = P.Arena ? std::to_string(sizeOf(P.Elem)) + "u;" : "1u;";
        pre(Off + (UO->isIncrementOp() ? " += " : " -= ") + Step);
        if (UO->isPostfix()) Off = Old;
        return true;
      }
    }
    if (auto *CO = dyn_cast<ConditionalOperator>(E)) {
      Ptr PT, PF;
      std::string OT, OF;
      std::string C = cond(CO->getCond());
      Lines TL = capture([&] { ptrExpr(CO->getTrueExpr(), PT, OT); });
      Lines FL = capture([&] { ptrExpr(CO->getFalseExpr(), PF, OF); });
      if (PT.Bad || PF.Bad) return false;
      if (PT.Arena && PF.Arena && (PT.Store.empty() || PF.Store.empty())) { // one side is null
        P = PT.Store.empty() ? PF : PT;
      } else if (PT.Store != PF.Store || PT.Arena != PF.Arena) {
        err(L, "both pointers of '?:' must point into the same array or buffer in device code");
        return false;
      } else P = PT;
      if (TL.empty() && FL.empty()) {
        Off = "select(" + OF + ", " + OT + ", " + C + ")";
        return true;
      }
      Off = tmp();
      pre("var " + Off + ": u32;");
      pre("if " + C + " {");
      preBlock(TL);
      pre("  " + Off + " = " + OT + ";");
      pre("} else {");
      preBlock(FL);
      pre("  " + Off + " = " + OF + ";");
      pre("}");
      return true;
    }
    if (auto *C = dyn_cast<CallExpr>(E)) {
      const FunctionDecl *FD = C->getDirectCallee();
      if (FD && FD->getName() == "koi_arena_alloc") return arenaAlloc(C, P, Off);
      CallRet = Ptr();
      CallRet.Bad = true;
      std::string S = call(C);
      if (CallRet.Bad) {
        if (FD) err(L, "a device function returning a pointer needs an arena parameter (void * or __arena__): the "
                       "pointer it returns points into its first one");
        return false;
      }
      P = CallRet;
      P.Elem = C->getType()->getPointeeType();
      Off = letTmp(S);
      return true;
    }
    if (auto *BO = dyn_cast<BinaryOperator>(E); BO && BO->getOpcode() == BO_Comma) {
      effect(BO->getLHS());
      return ptrExpr(BO->getRHS(), P, Off);
    }
    err(L, "this pointer expression is not supported in device code");
    return false;
  }

  // An element access through a pointer (p[i], *p, p->f): storage and
  // absolute offset.
  bool ptrAccess(const Expr *LV, Ptr &P, std::string &Off) {
    LV = skipParens(LV);
    if (auto *AS = dyn_cast<ArraySubscriptExpr>(LV)) {
      const Expr *B = AS->getBase(), *I = AS->getIdx();
      if (!B->getType()->isPointerType()) std::swap(B, I); // i[p]
      if (!ptrExpr(B, P, Off)) return false;
      if (needsPre(I) && B->HasSideEffects(Ctx)) Off = letTmp(Off);
      Off = addOff(Off, index(I));
      return true;
    }
    if (auto *UO = dyn_cast<UnaryOperator>(LV); UO && UO->getOpcode() == UO_Deref)
      return ptrExpr(UO->getSubExpr(), P, Off);
    if (auto *ME = dyn_cast<MemberExpr>(LV); ME && ME->isArrow()) return ptrExpr(ME->getBase(), P, Off);
    return false;
  }
  static bool isPtrAccess(const Expr *E) {
    E = skipParens(E);
    if (auto *AS = dyn_cast<ArraySubscriptExpr>(E)) { // a[i] on an array is plain WGSL indexing
      const Expr *B = AS->getBase()->getType()->isPointerType() ? AS->getBase() : AS->getIdx();
      if (!B->getType()->isPointerType()) return false;
      auto *CE = dyn_cast<ImplicitCastExpr>(B->IgnoreParens());
      return !(CE && CE->getCastKind() == CK_ArrayToPointerDecay);
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E)) return UO->getOpcode() == UO_Deref;
    if (auto *ME = dyn_cast<MemberExpr>(E)) return ME->isArrow();
    return false;
  }
  std::string elemRef(const Ptr &P, const std::string &Off) {
    if (P.Scalar && Off != "0u")
      err(CurLoc, P.Attr ? "a vertex attribute parameter refers to the current record only (use *p or p->field, "
                           "without indexing or arithmetic)"
                         : "this pointer refers to a single variable and cannot be indexed or offset in device code");
    return P.Scalar ? P.Store : P.Store + "[" + Off + "]";
  }
  // A reference to the element (plus the field for p->f).
  std::string accessRef(const Expr *LV) {
    Ptr P;
    std::string Off;
    if (!ptrAccess(LV, P, Off)) return "v_error";
    if (isSmall(P.Elem) || isSmall(atomicValue(P.Elem)))
      err(LV->getExprLoc(), "this byte or 16-bit access is not supported in device code");
    std::string R = elemRef(P, Off);
    if (auto *ME = dyn_cast<MemberExpr>(skipParens(LV))) R += field(ME);
    return R;
  }
  static QualType atomicValue(QualType T) {
    if (auto *AT = T.getCanonicalType()->getAs<AtomicType>()) return AT->getValueType();
    return QualType();
  }

  // ---- arenas (see "arenas" in koi.h)
  // An arena pointer is a u32 byte offset into its arena's array<u32>
  // binding (Ptr.Store); null is ArenaNull. Pointers stored in memory are
  // device addresses (host pointer values): vec2<u32> when host pointers are
  // 64-bit, u32 on wasm32. Store + "_base" names the allocation's address
  // (koi_bJ_base, set by the kernel prologue), which converts between them.
  // (Called where pointers are stored in memory: the device code then fixes
  // their width, which the stub asserts.)
  bool ptr64() const {
    bool W = Ctx.getTargetInfo().getPointerWidth(LangAS::Default) == 64;
    Out.Asserts[W ? "sizeof(void *) == 8" : "sizeof(void *) == 4"] = W ? "pointers are 8 bytes" : "pointers are 4 bytes";
    return W;
  }
  std::string addrType() { return ptr64() ? "vec2<u32>" : "u32"; }
  static constexpr const char *ArenaNull = "0xffffffffu";
  std::vector<Ptr> CurArenas; // the current function's arenas (parameters and allocators)
  struct AllocInfo {
    Ptr Arena;
    std::string State, StateOff; // the state binding and its element offset
  };
  std::map<const VarDecl *, AllocInfo> Allocators;
  Ptr CallRet;        // set by call(): the storage of a returned arena pointer
  Ptr CurRet;         // the current function's returned arena pointers
  bool HasCurRet = false;

  static bool isAllocatorType(QualType T) {
    if (auto *RT = T.getCanonicalType()->getAs<RecordType>()) return RT->getDecl()->getName() == "koi_arena_allocator";
    return false;
  }
  bool isArenaParam(const ParmVarDecl *P) {
    if (!P->getType()->isPointerType()) return false;
    if (P->getType()->getPointeeType()->isVoidType()) return true;
    if (hasOwnAnnotation(P, NArena)) return true;
    // the attribute may be on another declaration of the function
    if (auto *FD = dyn_cast<FunctionDecl>(P->getDeclContext()))
      for (const FunctionDecl *R : FD->redecls())
        if (P->getFunctionScopeIndex() < R->getNumParams() &&
            hasOwnAnnotation(R->getParamDecl(P->getFunctionScopeIndex()), NArena))
          return true;
    return false;
  }
  uint64_t sizeOf(QualType T) {
    if (T->isVoidType() || T->isIncompleteType()) return 1;
    return (uint64_t)Ctx.getTypeSizeInChars(T).getQuantity();
  }
  static bool simple(const std::string &S) {
    return S.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789") == std::string::npos;
  }
  std::string stable(const std::string &S) { return simple(S) ? S : letTmp(S); }
  static std::string plus(const std::string &A, uint64_t N) {
    return N ? "(" + A + " + " + std::to_string(N) + "u)" : A;
  }
  std::string scaled(const std::string &I, uint64_t Size) {
    return Size == 1 ? I : "(" + I + " * " + std::to_string(Size) + "u)";
  }
  // L Op R in WGSL for a C operator whose operands have WGSL type WT. Signed
  // remainder is koi__srem_<type>: some Vulkan drivers (NVIDIA's) get
  // OpSRem wrong for negative operands, which Tint works around and Naga
  // (wgpu-native) doesn't, so the WGSL does it itself, as Tint does.
  std::string arith(const std::string &L, const std::string &Op, const std::string &R, const std::string &WT) {
    if (Op != "%" || (WT != "i32" && !(WT.size() > 5 && WT.compare(WT.size() - 5, 5, "<i32>") == 0)))
      return "(" + L + " " + Op + " " + R + ")";
    std::string Sfx = WT == "i32" ? "i32" : "v" + WT.substr(3, 1) + "i32";
    std::string N = "koi__srem_" + Sfx;
    bool Have = false;
    for (auto &I : Out.Items) Have |= I.Name == N;
    if (!Have) {
      std::string One = WT == "i32" ? "1i" : WT + "(1i)", Zero = WT == "i32" ? "0i" : WT + "(0i)";
      std::string Min = WT == "i32" ? "(-2147483647i - 1i)" : WT + "(-2147483647i - 1i)";
      std::string NegOne = WT == "i32" ? "-1i" : WT + "(-1i)";
      std::string Or = WT == "i32" ? " || " : " | ", And = WT == "i32" ? " && " : " & ";
      // WGSL's results where C's are undefined: 0 for a zero divisor and for
      // the most negative value by -1.
      Out.Items.push_back({N, "",
                           "fn " + N + "(a: " + WT + ", b: " + WT + ") -> " + WT + " {\n  let d = select(b, " + One +
                               ", (b == " + Zero + ")" + Or + "((a == " + Min + ")" + And + "(b == " + NegOne +
                               ")));\n  return a - (a / d) * d;\n}\n",
                           0});
    }
    CurDeps.insert(N);
    return N + "(" + L + ", " + R + ")";
  }
  std::string arith(const std::string &L, const std::string &Op, const std::string &R, QualType T, SourceLocation Loc) {
    return arith(L, Op, R, Op == "%" ? type(T, Loc) : std::string());
  }

  void useArenaHelpers() {
    std::string Off = "koi__arena_off", Addr = "koi__arena_addr";
    bool W = ptr64();
    for (auto &I : Out.Items)
      if (I.Name == Off) return (void)(CurDeps.insert(Off), CurDeps.insert(Addr));
    if (W) {
      Out.Items.push_back({Off, "",
                           "fn koi__arena_off(a: vec2<u32>, b: vec2<u32>) -> u32 {\n"
                           "  return select(a.x - b.x, 0xffffffffu, a.x == 0u && a.y == 0u);\n}\n",
                           0});
      Out.Items.push_back({Addr, "",
                           "fn koi__arena_addr(o: u32, b: vec2<u32>) -> vec2<u32> {\n"
                           "  let lo = b.x + o;\n"
                           "  return select(vec2<u32>(lo, b.y + select(0u, 1u, lo < b.x)), vec2<u32>(), o == "
                           "0xffffffffu);\n}\n",
                           0});
    } else {
      Out.Items.push_back({Off, "",
                           "fn koi__arena_off(a: u32, b: vec2<u32>) -> u32 {\n"
                           "  return select(a - b.x, 0xffffffffu, a == 0u);\n}\n",
                           0});
      Out.Items.push_back({Addr, "",
                           "fn koi__arena_addr(o: u32, b: vec2<u32>) -> u32 {\n"
                           "  return select(b.x + o, 0u, o == 0xffffffffu);\n}\n",
                           0});
    }
    CurDeps.insert(Off);
    CurDeps.insert(Addr);
  }
  // The function's only arena, for null pointers and for pointers read from
  // memory outside arenas.
  bool soleArena(Ptr &P, SourceLocation L) {
    if (CurArenas.size() == 1) {
      QualType E = P.Elem;
      P = CurArenas[0];
      P.Elem = E;
      return true;
    }
    err(L, CurArenas.empty()
               ? "this pointer must point into an arena, but the function has no arena parameter (void * or "
                 "__arena__)"
               : "this function has several arenas, and device code cannot tell which one this pointer points into "
                 "(it is null or was read from memory outside an arena); give it a value from one arena first");
    P.Bad = true;
    return false;
  }
  // A null arena pointer (Store "") gets the function's only arena.
  bool bindNull(Ptr &P, SourceLocation L) { return !P.Store.empty() || soleArena(P, L); }
  // An arena pointer as a device address.
  std::string addrOf(const Ptr &P, const std::string &Off) {
    if (P.Store.empty()) return addrType() + "()";
    useArenaHelpers();
    return "koi__arena_addr(" + Off + ", " + P.Store + "_base)";
  }

  // Whether E (a pointer) is an arena pointer, without translating it.
  bool isArenaPtrExpr(const Expr *E) {
    E = skipParens(E);
    if (auto *CE = dyn_cast<CastExpr>(E)) {
      const Expr *S = skipParens(CE->getSubExpr());
      switch (CE->getCastKind()) {
      case CK_LValueToRValue:
        if (!isa<DeclRefExpr>(S)) return true; // read from memory: pointers in memory are arena pointers
        return isArenaPtrExpr(S);
      case CK_NoOp: case CK_BitCast: return isArenaPtrExpr(S);
      case CK_NullToPointer: return true;
      case CK_ArrayToPointerDecay: return isArenaLvalue(S);
      default: return false;
      }
    }
    if (auto *DR = dyn_cast<DeclRefExpr>(E)) {
      auto *VD = dyn_cast<VarDecl>(DR->getDecl());
      if (!VD) return false;
      auto It = PtrVars.find(VD);
      if (It != PtrVars.end()) return It->second.Arena;
      if (auto *P = dyn_cast<ParmVarDecl>(VD)) return isArenaParam(P);
      return false;
    }
    if (auto *BO = dyn_cast<BinaryOperator>(E)) {
      if (BO->getOpcode() == BO_Comma) return isArenaPtrExpr(BO->getRHS());
      return isArenaPtrExpr(BO->getLHS()->getType()->isPointerType() ? BO->getLHS() : BO->getRHS());
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E)) {
      if (UO->getOpcode() == UO_AddrOf) return isArenaLvalue(UO->getSubExpr());
      return isArenaPtrExpr(UO->getSubExpr());
    }
    if (auto *CO = dyn_cast<ConditionalOperator>(E))
      return isArenaPtrExpr(CO->getTrueExpr()) || isArenaPtrExpr(CO->getFalseExpr());
    if (auto *C = dyn_cast<CallExpr>(E)) return C->getType()->isPointerType();
    return false;
  }
  // Whether E is an object in arena memory.
  bool isArenaLvalue(const Expr *E) {
    E = skipParens(E);
    if (auto *IC = dyn_cast<ImplicitCastExpr>(E); IC && IC->getCastKind() == CK_NoOp) return isArenaLvalue(IC->getSubExpr());
    if (auto *AS = dyn_cast<ArraySubscriptExpr>(E)) {
      const Expr *B = AS->getBase()->getType()->isPointerType() ? AS->getBase() : AS->getIdx();
      auto *CE = dyn_cast<ImplicitCastExpr>(B->IgnoreParens());
      if (CE && CE->getCastKind() == CK_ArrayToPointerDecay) return isArenaLvalue(CE->getSubExpr());
      return isArenaPtrExpr(B);
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E); UO && UO->getOpcode() == UO_Deref) return isArenaPtrExpr(UO->getSubExpr());
    if (auto *ME = dyn_cast<MemberExpr>(E)) return ME->isArrow() ? isArenaPtrExpr(ME->getBase()) : isArenaLvalue(ME->getBase());
    return false;
  }
  uint64_t fieldOffset(const MemberExpr *ME) {
    if (auto *FD = dyn_cast<FieldDecl>(ME->getMemberDecl())) return Ctx.getFieldOffset(FD) / 8;
    return 0;
  }
  // The arena and byte address of an object in arena memory.
  bool arenaAddr(const Expr *E, Ptr &P, std::string &A) {
    E = skipParens(E);
    SourceLocation L = E->getExprLoc();
    if (auto *IC = dyn_cast<ImplicitCastExpr>(E); IC && IC->getCastKind() == CK_NoOp) return arenaAddr(IC->getSubExpr(), P, A);
    if (auto *AS = dyn_cast<ArraySubscriptExpr>(E)) {
      const Expr *B = AS->getBase(), *I = AS->getIdx();
      if (!B->getType()->isPointerType()) std::swap(B, I);
      uint64_t Size = sizeOf(E->getType());
      auto *CE = dyn_cast<ImplicitCastExpr>(B->IgnoreParens());
      bool Ok = CE && CE->getCastKind() == CK_ArrayToPointerDecay ? arenaAddr(CE->getSubExpr(), P, A) : ptrExpr(B, P, A);
      if (!Ok) return false;
      if (needsPre(I) && B->HasSideEffects(Ctx)) A = letTmp(A);
      A = addOff(A, scaled(index(I), Size));
    } else if (auto *UO = dyn_cast<UnaryOperator>(E); UO && UO->getOpcode() == UO_Deref) {
      if (!ptrExpr(UO->getSubExpr(), P, A)) return false;
    } else if (auto *ME = dyn_cast<MemberExpr>(E)) {
      if (!(ME->isArrow() ? ptrExpr(ME->getBase(), P, A) : arenaAddr(ME->getBase(), P, A))) return false;
      A = plus(A, fieldOffset(ME));
    } else {
      err(L, "this arena access is not supported in device code");
      return false;
    }
    if (!P.Arena) {
      err(L, "internal: arena access through a non-arena pointer");
      return false;
    }
    if (!bindNull(P, L)) return false;
    return true;
  }

  // One 32-bit word of arena S at byte address A (+ Add).
  static std::string word(const std::string &S, const std::string &A, uint64_t Add = 0) {
    return S + "[" + plus(A, Add) + " >> 2u]";
  }
  // The value of type T at byte address A (a simple expression) of arena S.
  std::string arenaLoad(QualType QT, const std::string &S, const std::string &A, SourceLocation L) {
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    if (auto *ET = T->getAs<EnumType>()) return arenaLoad(ET->getDecl()->getIntegerType(), S, A, L);
    if (T->isPointerType()) return ptr64() ? "vec2<u32>(" + word(S, A) + ", " + word(S, A, 4) + ")" : word(S, A);
    if (T->isAtomicType()) {
      err(L, "atomics are not supported in arenas (use a typed buffer of _Atomic values)");
      return "0i";
    }
    if (isSmall(T)) {
      unsigned Bits = Ctx.getTypeSize(T);
      std::string W = word(S, A);
      if (T->isSignedIntegerType()) W = "bitcast<i32>(" + W + ")";
      return "extractBits(" + W + ", (" + A + (Bits == 8 ? " & 3u" : " & 2u") + ") * 8u, " + std::to_string(Bits) + "u)";
    }
    std::string WT = type(T, L);
    if (WT == "u32") return word(S, A);
    if (WT == "i32" || WT == "f32") return "bitcast<" + WT + ">(" + word(S, A) + ")";
    if (WT == "f16") return "f16(unpack2x16float(" + word(S, A) + ")[(" + A + " >> 1u) & 1u])";
    if (WT == "bool") {
      err(L, "'_Bool' cannot be stored in GPU memory (use int)");
      return "false";
    }
    if (auto *RT = T->getAs<RecordType>()) {
      RecordDecl *RD = RT->getDecl();
      if (const VecInfo *V = vecInfo(RD)) {
        if (V->Matrix) {
          err(L, "matrices cannot be read from arenas (read the columns)");
          return WT + "()";
        }
        // vecN<E>: components at E's size apart
        unsigned N = WT[3] - '0';
        std::string E = WT.substr(5, WT.size() - 6);
        uint64_t CS = E == "f16" ? 2 : 4;
        std::string R = WT + "(";
        for (unsigned i = 0; i < N; ++i) {
          std::string Ai = plus(A, i * CS);
          R += (i ? ", " : "") + (E == "u32"   ? word(S, Ai)
                                  : E == "f16" ? "f16(unpack2x16float(" + word(S, Ai) + ")[(" + Ai + " >> 1u) & 1u])"
                                               : "bitcast<" + E + ">(" + word(S, Ai) + ")");
        }
        return R + ")";
      }
      std::string R = WT + "(";
      bool First = true;
      for (FieldDecl *F : RD->fields()) {
        R += (First ? "" : ", ") + arenaLoad(F->getType(), S, plus(A, Ctx.getFieldOffset(F) / 8), F->getLocation());
        First = false;
      }
      return R + ")";
    }
    if (auto *AT = dyn_cast<ConstantArrayType>(T.getTypePtr())) {
      uint64_t N = AT->getSize().getZExtValue(), ES = sizeOf(AT->getElementType());
      if (N > 64) {
        err(L, "arrays of more than 64 elements cannot be copied out of an arena at once (index them)");
        return WT + "()";
      }
      std::string R = WT + "(";
      for (uint64_t i = 0; i < N; ++i) R += (i ? ", " : "") + arenaLoad(AT->getElementType(), S, plus(A, i * ES), L);
      return R + ")";
    }
    err(L, "type '" + QT.getAsString() + "' cannot be read from an arena");
    return WT + "()";
  }
  // Stores V (a simple expression of T's WGSL type) at byte address A.
  void arenaStore(QualType QT, const std::string &S, const std::string &A, const std::string &V, SourceLocation L) {
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    if (auto *ET = T->getAs<EnumType>()) return arenaStore(ET->getDecl()->getIntegerType(), S, A, V, L);
    if (T->isPointerType()) {
      if (ptr64()) {
        pre(word(S, A) + " = " + V + ".x;");
        pre(word(S, A, 4) + " = " + V + ".y;");
      } else pre(word(S, A) + " = " + V + ";");
      return;
    }
    if (T->isAtomicType()) {
      err(L, "atomics are not supported in arenas (use a typed buffer of _Atomic values)");
      return;
    }
    if (isSmall(T)) {
      err(L, SmallStoreMsg());
      return;
    }
    std::string WT = type(T, L);
    if (WT == "u32") return pre(word(S, A) + " = " + V + ";");
    if (WT == "i32" || WT == "f32") return pre(word(S, A) + " = bitcast<u32>(" + V + ");");
    if (WT == "f16") return err(L, "storing a single koi_f16 in an arena is not supported (store a koi_f16_2)");
    if (WT == "bool") return err(L, "'_Bool' cannot be stored in GPU memory (use int)");
    if (auto *RT = T->getAs<RecordType>()) {
      RecordDecl *RD = RT->getDecl();
      if (const VecInfo *V2 = vecInfo(RD)) {
        if (V2->Matrix) return err(L, "matrices cannot be stored in arenas (store the columns)");
        unsigned N = WT[3] - '0';
        std::string E = WT.substr(5, WT.size() - 6);
        static const char *C = "xyzw";
        if (E == "f16") {
          if (N == 3) return err(L, "koi_f16_3 cannot be stored in an arena (it is not whole 32-bit words)");
          for (unsigned i = 0; i < N; i += 2)
            pre(word(S, A, i * 2) + " = pack2x16float(vec2<f32>(" + V + "." + C[i] + C[i + 1] + "));");
          return;
        }
        for (unsigned i = 0; i < N; ++i)
          pre(word(S, A, i * 4) + " = " + (E == "u32" ? V + "." + C[i] : "bitcast<u32>(" + V + "." + C[i] + ")") + ";");
        return;
      }
      for (FieldDecl *F : RD->fields())
        arenaStore(F->getType(), S, plus(A, Ctx.getFieldOffset(F) / 8), V + ".m_" + F->getName().str(), L);
      return;
    }
    if (auto *AT = dyn_cast<ConstantArrayType>(T.getTypePtr())) {
      uint64_t N = AT->getSize().getZExtValue(), ES = sizeOf(AT->getElementType());
      for (uint64_t i = 0; i < N; ++i)
        arenaStore(AT->getElementType(), S, plus(A, i * ES), V + "[" + std::to_string(i) + "]", L);
      return;
    }
    err(L, "type '" + QT.getAsString() + "' cannot be stored in an arena");
  }
  // The value of an object in arena memory (char/short: in its carrier).
  std::string arenaRValue(const Expr *LV) {
    Ptr P;
    std::string A;
    if (!arenaAddr(LV, P, A)) return zeroOf(LV);
    return arenaLoad(LV->getType(), P.Store, stable(A), LV->getExprLoc());
  }
  // A pointer read from memory (an arena, a typed buffer, a local array or struct).
  bool loadedPtr(const Expr *LV, Ptr &P, std::string &Off) {
    SourceLocation L = LV->getExprLoc();
    std::string Addr;
    QualType E = LV->getType()->getPointeeType();
    if (isArenaLvalue(LV)) {
      std::string A;
      if (!arenaAddr(LV, P, A)) return false;
      Addr = arenaLoad(LV->getType(), P.Store, stable(A), L);
    } else {
      Addr = expr(LV);
      if (!soleArena(P, L)) return false;
    }
    P.Elem = E;
    P.Arena = true;
    P.Scalar = false;
    useArenaHelpers();
    Off = letTmp("koi__arena_off(" + Addr + ", " + P.Store + "_base)");
    return true;
  }
  // koi_arena_alloc(allocator, size).
  bool arenaAlloc(const CallExpr *C, Ptr &P, std::string &Off) {
    SourceLocation L = C->getExprLoc();
    auto *DR = C->getNumArgs() == 2 ? dyn_cast<DeclRefExpr>(skipParens(C->getArg(0)->IgnoreImpCasts())) : nullptr;
    auto It = DR ? Allocators.find(dyn_cast<VarDecl>(DR->getDecl())) : Allocators.end();
    if (It == Allocators.end()) {
      err(L, "koi_arena_alloc takes a koi_arena_allocator parameter of the kernel");
      return false;
    }
    const AllocInfo &AI = It->second;
    std::string N = u32Of(expr(C->getArg(1)), type(C->getArg(1)->getType(), L));
    std::string Sz = letTmp("(" + N + " + 15u) & ~15u");
    std::string O = letTmp("atomicAdd(&" + AI.State + "[" + AI.StateOff + "], " + Sz + ")");
    std::string End = letTmp("atomicLoad(&" + AI.State + "[" + AI.StateOff + " + 1u])");
    P = AI.Arena;
    P.Elem = Ctx.VoidTy;
    Off = letTmp("select(" + std::string(ArenaNull) + ", " + O + ", " + O + " <= " + End + " && " + Sz + " <= " + End +
                 " - " + O + ")");
    return true;
  }
  // Assignment to an object in arena memory.
  std::string arenaAssign(const BinaryOperator *BO, bool WantValue) {
    SourceLocation L = BO->getExprLoc();
    const Expr *LHS = BO->getLHS(), *RHS = BO->getRHS();
    auto *CA = dyn_cast<CompoundAssignOperator>(BO);
    QualType T = LHS->getType();
    Ptr C;
    std::string A;
    if (!arenaAddr(LHS, C, A)) return "0i";
    A = stable(A);
    if (T->isPointerType()) {
      if (CA || WantValue) {
        err(L, "this pointer operation is not supported in device code");
        return "0i";
      }
      Ptr P;
      std::string Off;
      if (!ptrExpr(RHS, P, Off)) return "0i";
      if (!P.Arena) {
        err(L, "only arena pointers can be stored in memory in device code");
        return "0i";
      }
      if (!P.Store.empty() && P.Store != C.Store) {
        err(L, "a pointer stored in an arena must point into the same arena in device code");
        return "0i";
      }
      arenaStore(T, C.Store, A, stable(addrOf(C, Off)), L);
      return "0i";
    }
    if (isSmall(T)) {
      err(L, SmallStoreMsg());
      return "0i";
    }
    std::string V;
    if (CA) {
      std::string LT = type(T, L), CT = type(CA->getComputationLHSType(), L), R = expr(RHS);
      if (BO->isShiftAssignOp()) R = "u32(" + R + ")";
      std::string Op = BinaryOperator::getOpcodeStr(BinaryOperator::getOpForCompoundAssignment(CA->getOpcode())).str();
      std::string Cur = arenaLoad(T, C.Store, A, L);
      V = LT != CT ? LT + "(" + arith(CT + "(" + Cur + ")", Op, R, CT) + ")" : arith(Cur, Op, R, CT);
    } else {
      V = expr(RHS);
    }
    V = stable(V);
    arenaStore(T, C.Store, A, V, L);
    return V;
  }
  std::string arenaIncDec(const UnaryOperator *UO, bool WantValue) {
    SourceLocation L = UO->getExprLoc();
    QualType T = UO->getSubExpr()->getType();
    if (T->isPointerType() || isSmall(T)) {
      err(L, T->isPointerType() ? "this pointer operation is not supported in device code" : SmallStoreMsg());
      return "0i";
    }
    Ptr C;
    std::string A;
    if (!arenaAddr(UO->getSubExpr(), C, A)) return "0i";
    A = stable(A);
    std::string WT = type(T, L);
    if (WT == "bool") err(L, "'++' and '--' on _Bool are not supported in device code");
    std::string Old = letTmp(arenaLoad(T, C.Store, A, L));
    std::string New = letTmp(Old + (UO->isIncrementOp() ? " + " : " - ") + one(WT));
    arenaStore(T, C.Store, A, New, L);
    return UO->isPostfix() ? Old : New;
  }

  // Byte and 16-bit loads: extracted from the containing 32-bit word.
  std::string smallLoad(const Ptr &P, std::string Off, QualType T, bool Atomic) {
    unsigned Bits = Ctx.getTypeSize(T);
    bool Signed = T->isSignedIntegerType();
    if (Off.find_first_not_of("abcdefghijklmnopqrstuvwxyz_0123456789") != std::string::npos) Off = letTmp(Off);
    std::string W = P.Store + "[" + Off + (Bits == 8 ? " >> 2u]" : " >> 1u]");
    if (Atomic) W = "atomicLoad(&" + W + ")";
    std::string Sh = Bits == 8 ? "((" + Off + " & 3u) * 8u)" : "((" + Off + " & 1u) * 16u)";
    if (Signed) W = "bitcast<i32>(" + W + ")";
    return "extractBits(" + W + ", " + Sh + ", " + std::to_string(Bits) + "u)";
  }
  static const VecInfo *packedInfo(QualType T) {
    if (auto *RT = T.getCanonicalType()->getAs<RecordType>())
      if (const VecInfo *V = vecInfo(RT->getDecl()); V && V->PackBits) return V;
    return nullptr;
  }
  static unsigned compIndex(const MemberExpr *ME) {
    std::string F = ME->getMemberDecl()->getName().str();
    return F == "y" ? 1 : F == "z" ? 2 : F == "w" ? 3 : 0;
  }
  std::string carrier(QualType T) { return T->isSignedIntegerType() ? "i32" : "u32"; }
  // V (WGSL type VT) converted to char/short type T, wrapping like C
  // (implementation-defined for signed, two's complement here).
  std::string wrapSmall(const std::string &V, const std::string &VT, QualType T) {
    unsigned Bits = Ctx.getTypeSize(T);
    if (T->isSignedIntegerType()) {
      std::string Sh = std::to_string(32 - Bits) + "u";
      return "((" + (VT == "i32" ? V : "i32(" + V + ")") + " << " + Sh + ") >> " + Sh + ")";
    }
    return "(" + u32Of(V, VT) + (Bits == 8 ? " & 0xffu)" : " & 0xffffu)");
  }
  // A char/short local variable or parameter: held wrapped in its carrier.
  static bool isSmallLocal(const Expr *E) {
    E = skipParens(E);
    if (auto *IC = dyn_cast<ImplicitCastExpr>(E); IC && IC->getCastKind() == CK_NoOp) E = skipParens(IC->getSubExpr());
    auto *DR = dyn_cast<DeclRefExpr>(E);
    auto *VD = DR ? dyn_cast<VarDecl>(DR->getDecl()) : nullptr;
    return VD && VD->hasLocalStorage() && isSmall(VD->getType()) && !VD->getType()->isAtomicType();
  }
  // The value of a char/short-typed rvalue, held in its i32/u32 carrier.
  std::string smallRValue(const Expr *E) {
    E = skipParens(E);
    SourceLocation L = E->getExprLoc();
    QualType T = E->getType();
    std::string F;
    if (fold(E, F)) return F;
    if (auto *A = dyn_cast<AtomicExpr>(E)) return atomic(A);
    if (auto *CE = dyn_cast<CastExpr>(E)) {
      const Expr *S = CE->getSubExpr();
      if (CE->getCastKind() == CK_LValueToRValue || CE->getCastKind() == CK_NoOp) {
        const Expr *LV = skipParens(S);
        if (LV->isGLValue() && isArenaLvalue(LV)) return arenaRValue(LV);
        if (auto *ME = dyn_cast<MemberExpr>(LV))
          if (const VecInfo *V = packedInfo(ME->isArrow() ? ME->getBase()->getType()->getPointeeType()
                                                          : ME->getBase()->getType())) {
            std::string B;
            if (ME->isArrow()) {
              Ptr P;
              std::string Off;
              if (!ptrExpr(ME->getBase(), P, Off)) return "0u";
              B = elemRef(P, Off);
            } else B = expr(ME->getBase());
            if (V->PackSigned) B = "bitcast<i32>(" + B + ")";
            return "extractBits(" + B + ", " + std::to_string(compIndex(ME) * V->PackBits) + "u, " +
                   std::to_string(V->PackBits) + "u)";
          }
        if (isPtrAccess(LV)) {
          Ptr P;
          std::string Off;
          if (!ptrAccess(LV, P, Off)) return "0u";
          if (!isSmall(P.Elem)) {
            err(L, "_Atomic objects can only be accessed with atomic_*_explicit functions in device code");
            return "0u";
          }
          return smallLoad(P, Off, T, false);
        }
        if (CE->getCastKind() == CK_NoOp) return smallRValue(S);
      }
      if ((CE->getCastKind() == CK_LValueToRValue || CE->getCastKind() == CK_NoOp) && isSmallLocal(S))
        return lvalue(S);
      if (CE->getCastKind() == CK_IntegralCast || CE->getCastKind() == CK_FloatingToIntegral) {
        std::string V = isSmall(S->getType()) ? smallRValue(S) : expr(S);
        std::string ST = isSmall(S->getType()) ? carrier(S->getType()) : type(S->getType(), L);
        return wrapSmall(V, ST, T);
      }
    }
    if (auto *C = dyn_cast<CallExpr>(E)) return call(C); // returns a wrapped carrier
    if (auto *BO = dyn_cast<BinaryOperator>(E); BO && BO->isAssignmentOp() && isSmallLocal(BO->getLHS()))
      return assignment(BO, true);
    if (auto *UO = dyn_cast<UnaryOperator>(E); UO && UO->isIncrementDecrementOp() && isSmallLocal(UO->getSubExpr()))
      return incDec(UO, true);
    err(L, "'" + T.getAsString() + "' values are not supported here in device code (use int or unsigned)");
    return carrier(T) == "u32" ? "0u" : "0i";
  }

  // A global variable used from device code: a __workgroup__ variable or a
  // constant. Emitted once as a module-scope item.
  std::string globalVar(const VarDecl *VD, SourceLocation L) {
    std::string N = VD->getName().str();
    auto It = GlobalName.find(VD);
    if (It == GlobalName.end()) {
      std::string Scope;
      if (auto *FD = dyn_cast<FunctionDecl>(VD->getDeclContext())) Scope = FD->getName().str() + "_";
      std::set<std::string> SavedDeps;
      SavedDeps.swap(CurDeps);
      unsigned SavedFlags = CurFlags;
      CurFlags = 0;
      std::string Name, Text;
      bool Ok = true;
      if (hasAnnotation(VD, NWorkgroup)) {
        Name = "w_" + Scope + N + "_t" + Out.TuHash;
        if (VD->hasInit()) {
          if (VD->isStaticLocal())
            err(VD->getLocation(), "__workgroup__ variables cannot have an initializer (they start as zero)");
          Ok = false;
        }
        Text = "var<workgroup> " + Name + ": " + type(VD->getType(), VD->getLocation()) + ";\n";
      } else if (VD->getType().isConstQualified() || Ctx.getBaseElementType(VD->getType()).isConstQualified()) {
        Name = "c_" + Scope + N + "_t" + Out.TuHash;
        const Expr *Init = VD->getAnyInitializer();
        if (!Init) {
          err(L, "constant '" + N + "' must be defined (with its value) in this file to be used in device code");
          Ok = false;
        } else if (!Init->isConstantInitializer(Ctx, false)) {
          err(Init->getExprLoc(), "constant '" + N + "' used in device code needs a constant initializer");
          Ok = false;
        } else {
          std::string T = type(VD->getType(), VD->getLocation());
          std::string SavedMark = CurMark;
          CurMark.clear();
          Lines P = capture([&] { Text = "const " + Name + ": " + T + " = " + expr(Init) + ";\n"; });
          CurMark = SavedMark;
          if (!P.empty()) err(Init->getExprLoc(), "constant initializer has side effects");
        }
      } else {
        err(L, "global variable '" + N +
                   "' cannot be used in device code (only constants and __workgroup__ variables can)");
        Ok = false;
      }
      std::string DepStr;
      for (auto &D : CurDeps) DepStr += (DepStr.empty() ? "" : ",") + D;
      unsigned Flags = CurFlags;
      CurDeps.swap(SavedDeps);
      CurFlags = SavedFlags;
      if (!Ok) Name = "";
      else Out.Items.push_back({Name, DepStr, Text, Flags, locStr(VD->getLocation())});
      It = GlobalName.emplace(VD, Name).first;
    }
    if (It->second.empty()) return "0i";
    if (hasAnnotation(VD, NWorkgroup) && CurFn && kindOf(CurFn) == KHostDevice)
      err(L, "__workgroup__ variable '" + N + "' cannot be used in a __host__ __device__ function");
    CurDeps.insert(It->second);
    for (auto &I : Out.Items)
      if (I.Name == It->second) CurFlags |= I.Flags;
    return It->second;
  }

  std::string declRef(const DeclRefExpr *DR) {
    SourceLocation L = DR->getExprLoc();
    const ValueDecl *D = DR->getDecl();
    std::string N = D->getName().str();
    if (auto It = builtinVars().find(N); It != builtinVars().end()) {
      CurBuiltins.insert(It->second);
      return It->second;
    }
    if (auto *VD = dyn_cast<VarDecl>(D)) {
      if (VD->hasGlobalStorage()) return globalVar(VD, L);
      if (isAllocatorType(VD->getType()) && Allocators.count(VD)) {
        err(L, "a koi_arena_allocator parameter can only be used with koi_arena_alloc in device code");
        return "0i";
      }
      if (isHandleType(VD->getType())) {
        auto It = HandleNames.find(VD);
        if (It != HandleNames.end()) return It->second;
        err(L, "unsupported use of texture or sampler '" + N + "' in device code");
        return "0i";
      }
      if (VD->getType()->isPointerType()) {
        err(L, "pointers can only be used to access memory, be stored in pointer variables, or be passed to "
               "functions in device code");
        return "0i";
      }
      if (AddrTaken.count(VD)) return "v_" + N + "[0]";
      return "v_" + N;
    }
    err(L, "unsupported reference to '" + N + "' in device code");
    return "0i";
  }

  bool AllowVertexField = false; // inside koi_vertex_unpack
  std::string field(const MemberExpr *ME) {
    if (auto *FD = dyn_cast<FieldDecl>(ME->getMemberDecl()); FD && !AllowVertexField &&
                                                               hasOwnAnnotation(FD, NVertexFormat))
      err(ME->getExprLoc(), "read koi_vertex_field members with koi_vertex_unpack(" +
                                std::string(ME->isArrow() ? "p->" : "r.") + FD->getName().str() + ")");
    QualType BT = ME->getBase()->getType();
    if (ME->isArrow()) BT = BT->getPointeeType();
    std::string F = ME->getMemberDecl()->getName().str();
    if (isWrapType(BT)) return ""; // p.bits is the word(s) itself
    return isVecType(BT) ? "." + F : ".m_" + F;
  }
  // The packed vertex-format types (koi_unorm8x4, ...): one or two opaque words.
  static bool isWrapType(QualType T) {
    if (auto *RT = T.getCanonicalType()->getAs<RecordType>()) return isPackedFormat(RT->getDecl());
    return false;
  }
  // A pointer element that can be named several times.
  std::string stableElem(const Ptr &P, const std::string &Off) {
    if (Off.find_first_not_of("abcdefghijklmnopqrstuvwxyz_0123456789") == std::string::npos || P.Scalar)
      return elemRef(P, Off);
    std::string T = tmp();
    pre("let " + T + " = &" + elemRef(P, Off) + ";");
    return "(*" + T + ")";
  }

  // A WGSL reference for an assignable C expression.
  std::string lvalue(const Expr *E) {
    E = skipParens(E);
    SourceLocation L = E->getExprLoc();
    if (auto *IC = dyn_cast<ImplicitCastExpr>(E); IC && IC->getCastKind() == CK_NoOp) return lvalue(IC->getSubExpr());
    if (auto *DR = dyn_cast<DeclRefExpr>(E)) return declRef(DR);
    if (isPtrAccess(E)) return accessRef(E);
    if (auto *ME = dyn_cast<MemberExpr>(E)) {
      QualType BT = ME->getBase()->getType();
      if (isMatType(BT)) return lvalue(ME->getBase()); // m.c[i] is m[i]
      return lvalue(ME->getBase()) + field(ME);
    }
    if (auto *AS = dyn_cast<ArraySubscriptExpr>(E)) {
      std::string BS = lvalue(AS->getBase()->IgnoreParenImpCasts());
      return BS + "[" + expr(AS->getIdx()) + "]";
    }
    err(L, std::string("this expression cannot be assigned to in device code ('") + E->getStmtClassName() + "')");
    return "v_error";
  }
  // A reference that can be used several times: if computing it has side
  // effects (a[i++], a[f()]), they run once and a pointer is kept.
  std::string stableLvalue(const Expr *E) {
    const Expr *S = skipParens(E);
    if (isPtrAccess(S)) {
      Ptr P;
      std::string Off;
      if (!ptrAccess(S, P, Off)) return "v_error";
      std::string R = stableElem(P, Off);
      if (auto *ME = dyn_cast<MemberExpr>(S)) R += field(ME);
      return R;
    }
    if (!S->HasSideEffects(Ctx)) return lvalue(S);
    if (auto *ME = dyn_cast<MemberExpr>(S); ME && !ME->isArrow() && isVecType(ME->getBase()->getType()))
      return stableLvalue(ME->getBase()) + "." + ME->getMemberDecl()->getName().str(); // no &v.x in WGSL
    std::string T = tmp();
    pre("let " + T + " = &" + lvalue(S) + ";");
    return "(*" + T + ")";
  }

  std::string one(const std::string &T) { return T == "f32" ? "1.0f" : T == "f16" ? "1.0h" : T == "u32" ? "1u" : "1i"; }

  const VarDecl *ptrVarOf(const Expr *E) {
    if (auto *DR = dyn_cast<DeclRefExpr>(skipParens(E)))
      if (auto *VD = dyn_cast<VarDecl>(DR->getDecl()); VD && !VD->hasGlobalStorage()) return VD;
    err(E->getExprLoc(), "only pointer variables can be assigned in device code");
    return nullptr;
  }
  void bindPtr(const VarDecl *VD, const Ptr &P, SourceLocation L) {
    auto It = PtrVars.find(VD);
    if (It == PtrVars.end() || It->second.Bad) PtrVars[VD] = P;
    else if (It->second.Arena && P.Arena && P.Store.empty()) return; // null keeps the arena
    else if (It->second.Arena && P.Arena && It->second.Store.empty()) It->second = P;
    else if (It->second.Arena != P.Arena)
      err(L, "pointer '" + VD->getName().str() + "' is given both arena and non-arena pointers in device code");
    else if (It->second.Store != P.Store)
      err(L, "pointer '" + VD->getName().str() +
                 "' is given pointers into different arrays or buffers; in device code each pointer variable "
                 "must always point into the same one");
  }

  static const char *SmallStoreMsg() {
    return "storing a single byte or 16-bit value is not supported in device code: GPU memory is written in "
           "32-bit words, so stores by neighboring invocations would overwrite each other. Store whole words "
           "through a packed type (koi_u8_4, koi_u16_2, ...), or use _Atomic unsigned char/short with "
           "atomic_store_explicit";
  }

  // Assignment as a pre-statement; returns the assigned value if wanted.
  std::string assignment(const BinaryOperator *BO, bool WantValue) {
    SourceLocation L = BO->getExprLoc();
    const Expr *LHS = BO->getLHS(), *RHS = BO->getRHS();
    checkDivShift(BO->getOpcode(), LHS, RHS, L);
    auto *CA = dyn_cast<CompoundAssignOperator>(BO);
    QualType LQ = LHS->getType();
    if (LQ->isAtomicType()) {
      err(L, "plain assignment to an _Atomic object implies seq_cst ordering; use atomic_store_explicit(..., "
             "memory_order_relaxed) in device code");
      return "0i";
    }
    if (isHandleType(LQ)) {
      err(L, "textures and samplers cannot be assigned in device code");
      return "0i";
    }
    if (isArenaLvalue(LHS)) return arenaAssign(BO, WantValue);
    if (LQ->isPointerType() && !isa<DeclRefExpr>(skipParens(LHS))) { // a pointer stored in memory: its address
      if (CA || WantValue) {
        err(L, "this pointer operation is not supported in device code");
        return "0i";
      }
      std::string Ref = needsPre(RHS) ? stableLvalue(LHS) : lvalue(LHS);
      Ptr P;
      std::string Off;
      if (!ptrExpr(RHS, P, Off)) return "0i";
      if (!P.Arena) {
        err(L, "only arena pointers can be stored in memory in device code");
        return "0i";
      }
      pre(Ref + " = " + addrOf(P, Off) + ";");
      return "0i";
    }
    if (LQ->isPointerType()) { // pointer variable: only its offset changes
      if (WantValue) err(L, "pointer assignments cannot be used as values in device code");
      const VarDecl *VD = ptrVarOf(LHS);
      if (!VD) return "";
      std::string V = "v_" + VD->getName().str();
      if (CA) {
        if (CA->getOpcode() != BO_AddAssign && CA->getOpcode() != BO_SubAssign)
          err(L, "this pointer operation is not supported in device code");
        auto PIt = PtrVars.find(VD);
        std::string I = index(RHS);
        if (PIt != PtrVars.end() && PIt->second.Arena) I = scaled(I, sizeOf(PIt->second.Elem));
        pre(V + (CA->getOpcode() == BO_SubAssign ? " -= " : " += ") + I + ";");
        return "";
      }
      Ptr P;
      std::string Off;
      if (!ptrExpr(RHS, P, Off)) {
        if (!PtrVars.count(VD)) PtrVars[VD].Bad = true;
        return "";
      }
      bindPtr(VD, P, L);
      pre(V + " = " + Off + ";");
      return "";
    }
    if (isSmall(LQ) && isSmallLocal(LHS)) { // a char/short local: wrap on assignment
      std::string Ref = lvalue(LHS), NewV;
      if (CA) {
        std::string CT = type(CA->getComputationLHSType(), L), R = expr(RHS);
        if (BO->isShiftAssignOp()) R = "u32(" + R + ")";
        std::string Op =
            BinaryOperator::getOpcodeStr(BinaryOperator::getOpForCompoundAssignment(CA->getOpcode())).str();
        NewV = wrapSmall(arith(CT + "(" + Ref + ")", Op, R, CT), CT, LQ);
      } else {
        NewV = isSmall(RHS->getType()) ? smallRValue(RHS) : wrapSmall(expr(RHS), type(RHS->getType(), L), LQ);
      }
      pre(Ref + " = " + NewV + ";");
      return Ref;
    }
    if (isSmall(LQ)) { // packed component or a byte store
      const MemberExpr *ME = dyn_cast<MemberExpr>(skipParens(LHS));
      const VecInfo *V = nullptr;
      if (ME) V = packedInfo(ME->isArrow() ? ME->getBase()->getType()->getPointeeType() : ME->getBase()->getType());
      if (!V) {
        err(L, SmallStoreMsg());
        return "0i";
      }
      if (WantValue) err(L, "assignments to packed components cannot be used as values in device code");
      std::string Ref;
      if (ME->isArrow()) {
        Ptr P;
        std::string Off;
        if (!ptrExpr(ME->getBase(), P, Off)) return "0i";
        Ref = stableElem(P, Off);
      } else Ref = stableLvalue(ME->getBase());
      unsigned Sh = compIndex(ME) * V->PackBits;
      std::string NewV;
      if (CA) {
        std::string Cur = "extractBits(" + (V->PackSigned ? "bitcast<i32>(" + Ref + ")" : Ref) + ", " +
                          std::to_string(Sh) + "u, " + std::to_string(V->PackBits) + "u)";
        std::string CT = type(CA->getComputationLHSType(), L), R = expr(RHS);
        if (BO->isShiftAssignOp()) R = "u32(" + R + ")";
        std::string Op =
            BinaryOperator::getOpcodeStr(BinaryOperator::getOpForCompoundAssignment(CA->getOpcode())).str();
        NewV = arith(CT + "(" + Cur + ")", Op, R, CT);
      } else {
        NewV = isSmall(RHS->getType()) ? smallRValue(RHS) : expr(RHS);
      }
      pre(Ref + " = insertBits(" + Ref + ", u32(" + NewV + "), " + std::to_string(Sh) + "u, " +
          std::to_string(V->PackBits) + "u);");
      return "0u";
    }
    std::string LT = type(LQ, L);
    std::string CT = CA ? type(CA->getComputationLHSType(), L) : LT;
    // (Signed %= reads the lvalue twice too: Ref = koi__srem(Ref, R).)
    bool Twice = WantValue || LT != CT || (CA && CA->getOpcode() == BO_RemAssign && arith("a", "%", "b", CT) != "(a % b)");
    std::string Ref = Twice ? stableLvalue(LHS) : lvalue(LHS);
    if (needsPre(RHS) && !Twice && LHS->HasSideEffects(Ctx)) Ref = stableLvalue(LHS);
    std::string R = expr(RHS);
    if (!CA) {
      pre(Ref + " = " + R + ";");
    } else {
      if (BO->isShiftAssignOp()) R = "u32(" + R + ")";
      std::string Op =
          BinaryOperator::getOpcodeStr(BinaryOperator::getOpForCompoundAssignment(CA->getOpcode())).str();
      if (LT != CT) // e.g. int += float: computed in float, converted back
        pre(Ref + " = " + LT + "(" + arith(CT + "(" + Ref + ")", Op, R, CT) + ");");
      else if (Op == "%" && arith("a", Op, "b", CT) != "(a % b)")
        pre(Ref + " = " + arith(Ref, Op, R, CT) + ";");
      else
        pre(Ref + " " + Op + "= " + R + ";");
    }
    return Ref;
  }
  std::string incDec(const UnaryOperator *UO, bool WantValue) {
    SourceLocation L = UO->getExprLoc();
    QualType Q = UO->getSubExpr()->getType();
    if (Q->isAtomicType()) {
      err(L, "'++' and '--' on _Atomic objects imply seq_cst ordering; use atomic_fetch_add_explicit(..., "
             "memory_order_relaxed) in device code");
      return "0i";
    }
    if (isArenaLvalue(UO->getSubExpr())) return arenaIncDec(UO, WantValue);
    if (isSmall(Q) && isSmallLocal(UO->getSubExpr())) {
      std::string Ref = lvalue(UO->getSubExpr()), C = carrier(Q);
      std::string Old = UO->isPostfix() && WantValue ? letTmp(Ref) : "";
      pre(Ref + " = " + wrapSmall("(" + Ref + (UO->isIncrementOp() ? " + 1" : " - 1") + (C == "u32" ? "u)" : "i)"), C, Q) +
          ";");
      return Old.empty() ? Ref : Old;
    }
    if (isSmall(Q)) {
      err(L, SmallStoreMsg());
      return "0i";
    }
    if (Q->isPointerType()) {
      if (WantValue) err(L, "this pointer expression is not supported in device code");
      if (const VarDecl *VD = ptrVarOf(UO->getSubExpr())) {
        auto PIt = PtrVars.find(VD);
        std::string Step = PIt != PtrVars.end() && PIt->second.Arena ? std::to_string(sizeOf(PIt->second.Elem)) + "u;" : "1u;";
        pre("v_" + VD->getName().str() + (UO->isIncrementOp() ? " += " : " -= ") + Step);
      }
      return "";
    }
    std::string T = type(Q, L);
    if (T == "bool") err(L, "'++' and '--' on _Bool are not supported in device code");
    bool Post = UO->isPostfix() && WantValue;
    std::string Ref = WantValue ? stableLvalue(UO->getSubExpr()) : lvalue(UO->getSubExpr());
    std::string Old = Post ? letTmp(Ref) : "";
    if (T == "i32" || T == "u32") pre(Ref + (UO->isIncrementOp() ? "++;" : "--;"));
    else pre(Ref + " = " + Ref + (UO->isIncrementOp() ? " + " : " - ") + one(T) + ";");
    return Post ? Old : Ref;
  }

  // <stdatomic.h> operations, relaxed only.
  std::string atomic(const AtomicExpr *A) {
    SourceLocation L = A->getExprLoc();
    int64_t Ord = -1;
    auto relaxed = [&](const Expr *O) { return O && constInt(O, Ord) && Ord == 0; };
    if (!relaxed(A->getOrder()) ||
        ((A->getOp() == AtomicExpr::AO__c11_atomic_compare_exchange_strong ||
          A->getOp() == AtomicExpr::AO__c11_atomic_compare_exchange_weak) &&
         !relaxed(A->getOrderFail()))) {
      err(L, "only memory_order_relaxed is supported in device code (WGSL atomics are relaxed); use the "
             "atomic_*_explicit functions");
      return "0i";
    }
    Ptr P;
    std::string Off;
    if (!ptrExpr(A->getPtr(), P, Off)) return "0i";
    if (P.Arena) {
      err(L, "atomics are not supported in arenas (use a typed buffer of _Atomic values)");
      return "0i";
    }
    QualType VT = atomicValue(P.Elem);
    if (VT.isNull()) {
      err(L, "atomic operations need a pointer to an _Atomic type in device code");
      return "0i";
    }
    if (isSmall(VT)) { // sub-word: loads and stores only, on the containing word
      unsigned Bits = Ctx.getTypeSize(VT);
      std::string M = Bits == 8 ? "0xffu" : "0xffffu";
      if (A->getOp() == AtomicExpr::AO__c11_atomic_load) return smallLoad(P, Off, VT, true);
      if (A->getOp() != AtomicExpr::AO__c11_atomic_store) {
        err(L, "only atomic loads and stores are supported on _Atomic char and short in device code");
        return "0u";
      }
      Off = letTmp(Off);
      std::string W = "&" + P.Store + "[" + Off + (Bits == 8 ? " >> 2u]" : " >> 1u]");
      std::string Sh = Bits == 8 ? "((" + Off + " & 3u) * 8u)" : "((" + Off + " & 1u) * 16u)";
      std::string V = isSmall(A->getVal1()->getType()) ? smallRValue(A->getVal1()) : expr(A->getVal1());
      // A compare-exchange loop on the containing word, so that no reader
      // sees a partly updated byte (atomicAnd + atomicOr would).
      std::string Sht = letTmp(Sh);
      V = letTmp("(u32(" + V + ") & " + M + ") << " + Sht);
      std::string Old = tmp(), Res = tmp();
      pre("loop {");
      pre("  let " + Old + " = atomicLoad(" + W + ");");
      pre("  let " + Res + " = atomicCompareExchangeWeak(" + W + ", " + Old + ", (" + Old + " & ~(" + M + " << " + Sht +
          ")) | " + V + ");");
      pre("  if " + Res + ".exchanged { break; }");
      pre("}");
      return "";
    }
    std::string R = "&" + elemRef(P, Off);
    switch (A->getOp()) {
    case AtomicExpr::AO__c11_atomic_load: return "atomicLoad(" + R + ")";
    case AtomicExpr::AO__c11_atomic_store:
      pre("atomicStore(" + R + ", " + expr(A->getVal1()) + ");");
      return "";
    case AtomicExpr::AO__c11_atomic_exchange: return "atomicExchange(" + R + ", " + expr(A->getVal1()) + ")";
    case AtomicExpr::AO__c11_atomic_fetch_add: return "atomicAdd(" + R + ", " + expr(A->getVal1()) + ")";
    case AtomicExpr::AO__c11_atomic_fetch_sub: return "atomicSub(" + R + ", " + expr(A->getVal1()) + ")";
    case AtomicExpr::AO__c11_atomic_fetch_and: return "atomicAnd(" + R + ", " + expr(A->getVal1()) + ")";
    case AtomicExpr::AO__c11_atomic_fetch_or: return "atomicOr(" + R + ", " + expr(A->getVal1()) + ")";
    case AtomicExpr::AO__c11_atomic_fetch_xor: return "atomicXor(" + R + ", " + expr(A->getVal1()) + ")";
    case AtomicExpr::AO__c11_atomic_fetch_min: return "atomicMin(" + R + ", " + expr(A->getVal1()) + ")";
    case AtomicExpr::AO__c11_atomic_fetch_max: return "atomicMax(" + R + ", " + expr(A->getVal1()) + ")";
    case AtomicExpr::AO__c11_atomic_compare_exchange_strong:
    case AtomicExpr::AO__c11_atomic_compare_exchange_weak: {
      // *expected is updated with the old value on failure; strong retries
      // spurious failures.
      Ptr EP;
      std::string EO;
      if (!ptrExpr(A->getVal1(), EP, EO)) return "false";
      std::string Exp = stableElem(EP, EO), D = letTmp(expr(A->getVal2()));
      std::string Ok = tmp(), Old = tmp(), T = type(VT, L);
      pre("var " + Ok + ": bool;");
      pre("var " + Old + ": " + T + ";");
      bool Strong = A->getOp() == AtomicExpr::AO__c11_atomic_compare_exchange_strong;
      std::string In = Strong ? "  " : "";
      if (Strong) pre("loop {");
      std::string Rs = tmp();
      pre(In + "let " + Rs + " = atomicCompareExchangeWeak(" + R + ", " + Exp + ", " + D + ");");
      pre(In + Ok + " = " + Rs + ".exchanged;");
      pre(In + Old + " = " + Rs + ".old_value;");
      if (Strong) {
        pre("  if " + Ok + " || " + Old + " != " + Exp + " { break; }");
        pre("}");
      }
      pre("if !" + Ok + " { " + Exp + " = " + Old + "; }");
      return Ok;
    }
    default:
      err(L, "this atomic operation is not supported in device code");
      return "0i";
    }
  }

  // Comparison (a WGSL bool) or subtraction (i32) of pointers into the same
  // storage: their offsets.
  std::string ptrBinary(const BinaryOperator *BO) {
    SourceLocation L = BO->getExprLoc();
    BinaryOperatorKind Op = BO->getOpcode();
    if (!(BO->isComparisonOp() || Op == BO_Sub) || !BO->getLHS()->getType()->isPointerType() ||
        !BO->getRHS()->getType()->isPointerType()) {
      err(L, "this pointer operation is not supported in device code");
      return "false";
    }
    Ptr PA, PB;
    std::string OA, OB;
    if (!ptrExpr(BO->getLHS(), PA, OA)) return "false";
    if (needsPre(BO->getRHS()) && BO->getLHS()->HasSideEffects(Ctx)) OA = letTmp(OA);
    if (!ptrExpr(BO->getRHS(), PB, OB)) return "false";
    if ((PA.Arena && PA.Store.empty() && !PB.Arena) || (PB.Arena && PB.Store.empty() && !PA.Arena)) {
      err(L, "only arena pointers (void * and __arena__ parameters, and pointers derived from them) can be null in "
             "device code");
      return "false";
    }
    bool Null = PA.Arena && PB.Arena && (PA.Store.empty() || PB.Store.empty());
    if (!Null && (PA.Store != PB.Store || PA.Arena != PB.Arena)) {
      err(L, "pointers compared or subtracted in device code must point into the same array or buffer");
      return "false";
    }
    if (Op == BO_Sub && PA.Arena) {
      uint64_t Sz = sizeOf(PA.Elem);
      std::string D = "(i32(" + OA + ") - i32(" + OB + "))";
      return Sz == 1 ? D : "(" + D + " / " + std::to_string(Sz) + "i)";
    }
    if (Op == BO_Sub) return "(i32(" + OA + ") - i32(" + OB + "))";
    return "(" + OA + " " + BinaryOperator::getOpcodeStr(Op).str() + " " + OB + ")";
  }

  std::string expr(const Expr *E) {
    if (E->containsErrors()) return "0i"; // Clang has reported it; don't translate a broken tree
    SourceLocation L = E->getExprLoc();
    std::string F;
    if (fold(E, F)) return F;
    if (E->isPRValue() && isSmall(E->getType())) return smallRValue(E);
    if (auto *P = dyn_cast<ParenExpr>(E)) return "(" + expr(P->getSubExpr()) + ")";
    if (auto *G = dyn_cast<GenericSelectionExpr>(E)) return expr(G->getResultExpr());
    if (auto *FE = dyn_cast<FullExpr>(E)) return expr(FE->getSubExpr());
    if (auto *MT = dyn_cast<MaterializeTemporaryExpr>(E)) return expr(MT->getSubExpr()); // f().x
    if (auto *CL = dyn_cast<CompoundLiteralExpr>(E)) return expr(CL->getInitializer());
    if (auto *A = dyn_cast<AtomicExpr>(E)) return atomic(A);
    if (E->isPRValue() && E->getType()->isPointerType() && isArenaPtrExpr(E)) { // a pointer as a value: its address
      Ptr P;
      std::string Off;
      if (!ptrExpr(E, P, Off)) return addrType() + "()";
      if (!bindNull(P, L)) return addrType() + "()";
      return addrOf(P, Off);
    }
    if (E->isGLValue() && isArenaLvalue(E)) return arenaRValue(E);
    if (auto *BO = dyn_cast<BinaryOperator>(E);
        BO && !BO->isAssignmentOp() && BO->getOpcode() != BO_Comma &&
        (BO->getLHS()->getType()->isPointerType() || BO->getRHS()->getType()->isPointerType())) {
      std::string R = ptrBinary(BO);
      return BO->isComparisonOp() ? "select(0i, 1i, " + R + ")" : R;
    }
    if (isBoolExpr(E) && !E->getType()->isBooleanType()) // C comparisons are int-valued
      return "select(0i, 1i, " + boolExpr(E) + ")";
    if (auto *FL = dyn_cast<FloatingLiteral>(E)) {
      if (!E->getType()->isSpecificBuiltinType(BuiltinType::Float))
        err(L, "unsuffixed floating constant has type 'double', which makes this a double "
               "operation; add an 'f' suffix");
      return floatLit(FL->getValue(), false, L);
    }
    if (auto *DR = dyn_cast<DeclRefExpr>(E)) return declRef(DR);
    if (isPtrAccess(E)) return accessRef(E);
    if (auto *ME = dyn_cast<MemberExpr>(E)) {
      QualType BT = ME->getBase()->getType();
      std::string Base = expr(ME->getBase());
      if (isMatType(BT)) return Base;
      return Base + field(ME);
    }
    if (auto *AS = dyn_cast<ArraySubscriptExpr>(E)) {
      const Expr *B = AS->getBase()->IgnoreParenImpCasts();
      std::string BS, IS;
      operands(B, AS->getIdx(), BS, IS);
      return BS + "[" + IS + "]";
    }
    if (auto *CE = dyn_cast<CastExpr>(E)) return cast(CE);
    if (auto *BO = dyn_cast<BinaryOperator>(E)) {
      if (BO->isAssignmentOp()) return assignment(BO, true);
      if (BO->getOpcode() == BO_Comma) {
        // koi_workgroup_uniform_load(p): (__koi_workgroup_uniform_barrier(), *(p)).
        auto *UC = dyn_cast<CallExpr>(BO->getLHS()->IgnoreParenImpCasts());
        auto *UF = UC ? UC->getDirectCallee() : nullptr;
        if (UF && UF->getName() == "__koi_workgroup_uniform_barrier") {
          const Expr *LV = BO->getRHS()->IgnoreParenImpCasts();
          if (isSmall(LV->getType())) {
            err(L, "koi_workgroup_uniform_load needs a type of 32 bits or more");
            return "0u";
          }
          FnBarrier.insert(CurFn);
          return "workgroupUniformLoad(&" + accessRef(LV) + ")";
        }
        effect(BO->getLHS());
        return expr(BO->getRHS());
      }
      if (BO->isLogicalOp() || BO->isComparisonOp()) return boolExpr(BO);
      checkDivShift(BO->getOpcode(), BO->getLHS(), BO->getRHS(), L);
      std::string LS, RS;
      operands(BO->getLHS(), BO->getRHS(), LS, RS);
      if (BO->isShiftOp()) RS = "u32(" + RS + ")";
      return arith(LS, BO->getOpcodeStr().str(), RS, BO->getType(), L);
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E)) {
      switch (UO->getOpcode()) {
      case UO_Minus: {
        std::string S = expr(UO->getSubExpr());
        if (type(E->getType(), L) == "u32") return "(0u - " + S + ")"; // no unary minus on u32
        return "-" + S;
      }
      case UO_Plus: case UO_Extension: return expr(UO->getSubExpr());
      case UO_Not: return "~" + expr(UO->getSubExpr());
      case UO_PreInc: case UO_PreDec: case UO_PostInc: case UO_PostDec: return incDec(UO, true);
      case UO_AddrOf:
        err(L, "pointers can only be used to access memory, be stored in pointer variables, or be passed to "
               "functions in device code");
        return "0i";
      default:
        err(L, "'" + UnaryOperator::getOpcodeStr(UO->getOpcode()).str() + "' is not supported in device code");
        return "0i";
      }
    }
    if (auto *C = dyn_cast<CallExpr>(E)) return call(C);
    if (auto *IL = dyn_cast<InitListExpr>(E)) return initList(IL);
    if (isa<ImplicitValueInitExpr>(E)) return type(E->getType(), L) + "()"; // zero value
    if (auto *CO = dyn_cast<ConditionalOperator>(E)) return conditional(CO);
    if (isa<StringLiteral>(E) || isa<PredefinedExpr>(E)) {
      err(L, "strings are not supported in device code");
      return "0i";
    }
    if (isa<StmtExpr>(E)) {
      err(L, "statement expressions are not supported in device code");
      return "0i";
    }
    err(L, std::string("expression '") + E->getStmtClassName() + "' is not supported in device code");
    return "0i";
  }

  std::string initList(const InitListExpr *IL) {
    SourceLocation L = IL->getExprLoc();
    QualType QT = IL->getType();
    std::string T = type(QT, L);
    if (IL->isStringLiteralInit()) {
      err(L, "strings are not supported in device code");
      return T + "()";
    }
    if (const VecInfo *PV = packedInfo(QT)) { // components packed into one word
      std::string R, M = PV->PackBits == 8 ? "0xffu" : "0xffffu";
      for (unsigned i = 0; i < IL->getNumInits(); ++i) {
        const Expr *I = IL->getInit(i);
        if (isa<ImplicitValueInitExpr>(I)) continue;
        std::string X = isSmall(I->getType()) ? smallRValue(I) : expr(I);
        if (PV->PackSigned) X = "bitcast<u32>(" + X + ")";
        R += std::string(R.empty() ? "" : " | ") + "((" + X + " & " + M + ") << " +
             std::to_string(i * PV->PackBits) + "u)";
      }
      return R.empty() ? "0u" : "(" + R + ")";
    }
    std::vector<const Expr *> Inits;
    if (isMatType(QT)) { // {{c0, c1, ...}}: one array field holding the columns
      auto *Cols = IL->getNumInits() == 1 ? dyn_cast<InitListExpr>(IL->getInit(0)) : nullptr;
      if (!Cols) {
        if (IL->getNumInits() == 0) return T + "()";
        err(L, "initialize matrices with columns: {{c0, c1, ...}}");
        return T + "()";
      }
      IL = Cols;
    } else if (isWrapType(QT) && IL->getNumInits() == 1) { // {{w0, w1}}: a two-word packed format's words
      if (auto *Words = dyn_cast<InitListExpr>(IL->getInit(0))) {
        if (Words->getNumInits() == 0) return T + "()";
        std::string W0 = expr(Words->getInit(0));
        std::string W1 = Words->getNumInits() > 1 ? expr(Words->getInit(1)) : "0u";
        if (Words->getNumInits() > 1 && needsPre(Words->getInit(1)) && Words->getInit(0)->HasSideEffects(Ctx))
          W0 = letTmp(W0);
        return T + "(" + W0 + ", " + W1 + ")";
      }
    }
    for (unsigned i = 0; i < IL->getNumInits(); ++i) Inits.push_back(IL->getInit(i));
    if (auto *AT = Ctx.getAsConstantArrayType(IL->getType())) {
      if (Inits.empty()) return T + "()";
      uint64_t N = AT->getSize().getZExtValue();
      while (Inits.size() < N) Inits.push_back(IL->getArrayFiller());
    }
    if (Inits.empty()) return T + "()";
    std::vector<std::string> V;
    size_t LastPre = 0;
    for (size_t i = 0; i < Inits.size(); ++i)
      if (needsPre(Inits[i])) LastPre = i;
    for (size_t i = 0; i < Inits.size(); ++i) {
      std::string S = expr(Inits[i]);
      if (i < LastPre && Inits[i]->HasSideEffects(Ctx)) S = letTmp(S);
      V.push_back(S);
    }
    std::string A;
    for (size_t i = 0; i < V.size(); ++i) A += (i ? ", " : "") + V[i];
    return T + "(" + A + ")";
  }

  std::string conditional(const ConditionalOperator *CO) {
    SourceLocation L = CO->getExprLoc();
    const Expr *TE = CO->getTrueExpr(), *FE = CO->getFalseExpr();
    std::string Ty = type(CO->getType(), L);
    bool Lower = needsPre(TE) || needsPre(FE) || TE->HasSideEffects(Ctx) || FE->HasSideEffects(Ctx) ||
                 !isScalarOrVector(Ty);
    if (!Lower) {
      std::string C = cond(CO->getCond()), TS, FS;
      operands(FE, TE, FS, TS);
      return "select(" + FS + ", " + TS + ", " + C + ")";
    }
    std::string C = cond(CO->getCond()), T = tmp(), TS, FS;
    if (Ty.empty()) { // void: only the side effects
      Lines TL = capture([&] { effect(TE); }), FL = capture([&] { effect(FE); });
      pre("if " + C + " {");
      preBlock(TL);
      pre("} else {");
      preBlock(FL);
      pre("}");
      return "";
    }
    Lines TL = capture([&] { TS = expr(TE); }), FL = capture([&] { FS = expr(FE); });
    pre("var " + T + ": " + Ty + ";");
    pre("if " + C + " {");
    preBlock(TL);
    pre("  " + T + " = " + TS + ";");
    pre("} else {");
    preBlock(FL);
    pre("  " + T + " = " + FS + ";");
    pre("}");
    return T;
  }

  static bool hasDoubleLiteral(const Stmt *S) {
    if (auto *FL = dyn_cast<FloatingLiteral>(S)) return !FL->getType()->isSpecificBuiltinType(BuiltinType::Float);
    for (const Stmt *C : S->children())
      if (C && hasDoubleLiteral(C)) return true;
    return false;
  }

  std::string cast(const CastExpr *CE) {
    const Expr *S = CE->getSubExpr();
    SourceLocation L = CE->getExprLoc();
    CastKind CK = CE->getCastKind();
    if (auto *BO = dyn_cast<BinaryOperator>(skipParens(S));
        BO && BO->getOpcode() == BO_Sub && BO->getLHS()->getType()->isPointerType() &&
        (CK == CK_IntegralCast || CK == CK_IntegralToFloating || CK == CK_IntegralToBoolean)) {
      std::string V = ptrBinary(BO); // ptrdiff_t is 64-bit on the host; i32 here
      if (CK == CK_IntegralToBoolean) return "(" + V + " != 0i)";
      std::string T = type(CE->getType(), L);
      return T == "i32" ? V : T + "(" + V + ")";
    }
    if (isSmall(S->getType()) && (CK == CK_IntegralCast || CK == CK_IntegralToFloating || CK == CK_IntegralToBoolean)) {
      std::string V = smallRValue(S), ST = carrier(S->getType());
      if (CK == CK_IntegralToBoolean) return "(" + V + (ST == "u32" ? " != 0u)" : " != 0i)");
      std::string T = type(CE->getType(), L);
      return T == ST ? V : T + "(" + V + ")";
    }
    if (CK == CK_AtomicToNonAtomic || CK == CK_NonAtomicToAtomic) {
      err(L, "plain access to an _Atomic object implies seq_cst ordering; use atomic_load_explicit / "
             "atomic_store_explicit with memory_order_relaxed in device code");
      return "0i";
    }
    if (CK == CK_PointerToBoolean) return cond(S);
    if (CE->getType()->isPointerType() && CK != CK_LValueToRValue && CK != CK_NoOp &&
        CK != CK_ArrayToPointerDecay && CK != CK_FunctionToPointerDecay && CK != CK_BuiltinFnToFnPtr) {
      err(L, "pointer conversions are not supported in device code");
      return "0i";
    }
    switch (CK) {
    case CK_LValueToRValue: case CK_NoOp: case CK_ArrayToPointerDecay:
    case CK_FunctionToPointerDecay: case CK_BuiltinFnToFnPtr:
      return expr(S);
    case CK_ToVoid:
      effect(S);
      return "";
    case CK_IntegralToBoolean: case CK_FloatingToBoolean: case CK_PointerToBoolean:
      return cond(S);
    case CK_IntegralCast: case CK_IntegralToFloating: case CK_FloatingToIntegral:
    case CK_BooleanToSignedIntegral: {
      std::string T = type(CE->getType(), L), ST = type(S->getType(), L);
      if (T == ST) return expr(S);
      if (isBoolExpr(S)) {
        std::string Z = T == "f32" ? "0.0f, 1.0f" : T == "f16" ? "0.0h, 1.0h" : T == "u32" ? "0u, 1u" : "0i, 1i";
        if (CE->getCastKind() == CK_BooleanToSignedIntegral) Z = "0i, -1i";
        return "select(" + Z + ", " + boolExpr(S) + ")";
      }
      return T + "(" + expr(S) + ")";
    }
    case CK_FloatingCast: {
      bool ToDouble = CE->getType()->isRealFloatingType() && Ctx.getTypeSize(CE->getType()) == 64,
           FromDouble = S->getType()->isRealFloatingType() && Ctx.getTypeSize(S->getType()) == 64;
      if (!ToDouble && !FromDouble) return type(CE->getType(), L) + "(" + expr(S) + ")"; // float <-> half
      // double -> float is allowed only for compile-time constants (folded
      // before we get here). float -> double happens around a double operand
      // that is reported itself; a double operation caused by an unsuffixed
      // constant is reported once, at the constant.
      auto *SC = dyn_cast<CallExpr>(skipParens(S));
      bool LibmResult = SC && SC->getDirectCallee() && !onDevice(kindOf(SC->getDirectCallee())); // reported at the call
      if (!ToDouble && !hasDoubleLiteral(S) && !LibmResult)
        err(L, "'double' is not supported in device code (WebGPU has no 64-bit floats)");
      return expr(S);
    }
    default:
      err(L, std::string("conversion '") + CE->getCastKindName() + "' is not supported in device code");
      return expr(S);
    }
  }

  std::string call(const CallExpr *C) {
    SourceLocation L = C->getExprLoc();
    const FunctionDecl *FD = C->getDirectCallee();
    if (!FD) {
      err(L, "calls through function pointers are not supported in device code");
      return "0i";
    }
    Kind K = kindOf(FD);
    if (K == KCompute) {
      err(L, "kernels cannot be called directly; use koi_launch");
      return "0i";
    }
    if (isShader(K)) {
      err(L, "shaders cannot be called; draw them with koiw_draw");
      return "0i";
    }
    if (std::string X = crossBackendCall(FD, BkWebgpu); !X.empty()) {
      err(L, X);
      return "0i";
    }
    if (FD->getName() == "__koi_wgsl") {
      err(L, "koiw_wgsl is a statement");
      return "0i";
    }
    if (FD->getName() == "__koi_glsl") {
      err(L, "koiv_glsl is Vulkan-only: use it in __koiv_ code or under #ifdef __KOI_BACKEND_VULKAN__");
      return "0i";
    }
    if (FD->getName() == "__koi_msl") {
      err(L, "koim_msl is Metal-only: use it in __koim_ code or under #ifdef __KOI_BACKEND_METAL__");
      return "0i";
    }
    if (FD->getName() == "__koi_hlsl") {
      err(L, "koid12_hlsl is Direct3D 12-only: use it in __koid12_ code or under #ifdef __KOI_BACKEND_D3D12__");
      return "0i";
    }
    if (FD->getName() == "__koi_hlsl11") {
      err(L, "koid11_hlsl is Direct3D 11-only: use it in __koid11_ code or under #ifdef __KOI_BACKEND_D3D11__");
      return "0i";
    }
    if (FD->getName() == "printf" || FD->getName() == "__assert_fail" || FD->getName() == "__assert_rtn") {
      err(L, FD->getName() == "printf" ? "printf's result is not available in device code; call it as a statement"
                                       : "assert must be used as a statement in device code");
      return "0i";
    }
    if (FD->getName() == "koi_arena_alloc") { // used as a value or statement, not as a pointer
      Ptr P;
      std::string Off;
      if (arenaAlloc(C, P, Off)) return addrOf(P, Off);
      return addrType() + "()";
    }
    std::string Intr;
    bool IsIntr = hasAnnotation(FD, NIntrinsic, &Intr);
    if (IsIntr && FD->getName().starts_with("koi_vertex_") && FD->getName().ends_with("_unpack") &&
        C->getNumArgs() == 1) { // the attribute already holds the converted value
      const Expr *AE = skipParens(C->getArg(0)->IgnoreImpCasts());
      auto *ME = dyn_cast<MemberExpr>(AE);
      auto *VF = ME ? dyn_cast<FieldDecl>(ME->getMemberDecl()) : nullptr;
      if (!VF || !hasOwnAnnotation(VF, NVertexFormat)) {
        err(L, "koi_vertex_unpack takes a koi_vertex_field member of a vertex attribute record (v->field)");
        return "0i";
      }
      AllowVertexField = true;
      std::string S = expr(AE);
      AllowVertexField = false;
      type(C->getType(), L);
      return S;
    }
    if (!onDevice(K) && !IsIntr) {
      std::string R;
      if (libmCall(C, FD, R)) return R;
      if (FD->getBuiltinID())
        err(L, "'" + FD->getName().str() + "' is not supported in device code");
      else
        err(L, "cannot call host function '" + FD->getName().str() + "' from device code");
      return "0i";
    }
    if (FD->isVariadic()) {
      err(L, "variadic functions are not supported in device code");
      return "0i";
    }
    std::vector<std::string> A, PtrArgs;
    Ptr RetArg;
    bool HasRetArg = false;
    unsigned LastPre = 0;
    for (unsigned i = 0; i < C->getNumArgs(); ++i)
      if (needsPre(C->getArg(i))) LastPre = i;
    for (unsigned i = 0; i < C->getNumArgs(); ++i) {
      const Expr *Arg = C->getArg(i);
      QualType PT = i < FD->getNumParams() ? FD->getParamDecl(i)->getType() : Arg->getType();
      if (isHandleType(PT)) { // textures and samplers are passed by name
        const Expr *AE = skipParens(Arg->IgnoreImpCasts());
        auto *DR = dyn_cast<DeclRefExpr>(AE);
        auto *VD = DR ? dyn_cast<VarDecl>(DR->getDecl()) : nullptr;
        if (!VD || !HandleNames.count(VD)) {
          err(Arg->getExprLoc(), "texture and sampler arguments must be texture or sampler parameters in device code");
          return "0i";
        }
        const ParmVarDecl *Q = i < FD->getNumParams() ? FD->getParamDecl(i) : nullptr;
        const HandleInfo *HA = declHandle(VD), *HP = Q ? declHandle(Q) : handleInfo(PT);
        if (HA && HP && HA->Kind && HP->Kind) {
          // The types must match: WGSL needs it, and the shorthands and raw
          // types are all one C type, so C can't check.
          auto Desc = [](const HandleInfo *H) {
            if (H->Kind == PStorageTexture)
              return std::string(H->Chan == 'i' ? "signed integer " : H->Chan == 'u' ? "unsigned integer " : "") +
                     H->Wgsl;
            if (H->Kind == PSampler)
              return std::string(H->Flags & PFComparison     ? "comparison sampler"
                                 : H->Flags & PFNonFiltering ? "non-filtering sampler"
                                                             : "filtering sampler");
            return H->Wgsl;
          };
          bool Same = HA->Kind == HP->Kind && HA->Wgsl == HP->Wgsl && HA->Chan == HP->Chan &&
                      (HA->Flags & PFComparison) == (HP->Flags & PFComparison) &&
                      (IsIntr || (HA->Flags & PFNonFiltering) == (HP->Flags & PFNonFiltering));
          if (!Same)
            err(Arg->getExprLoc(), "'" + VD->getName().str() + "' is a " + Desc(HA) + ", but " +
                                       (IsIntr ? FD->getName().str() + " takes a " + Desc(HP)
                                               : "parameter '" + (Q ? Q->getName().str() : "") + "' of " +
                                                     FD->getName().str() + " is a " + Desc(HP)));
        }
        if (HA && HP && HA->Kind == PStorageTexture && HP->Kind == PStorageTexture && !IsIntr) {
          if (!FD->getDefinition())
            err(Arg->getExprLoc(), "storage textures can only be passed to device functions defined in the same file "
                                   "(their access is inferred from the uses)");
          std::string FA = handleFormat(VD), FP = Q ? handleFormat(Q) : "";
          if (FA != FP)
            err(Arg->getExprLoc(), "storage texture argument has format '" + FA + "' but the parameter '" + FP + "'");
        }
        A.push_back(HandleNames[VD]);
        continue;
      }
      if (PT->isPointerType()) { // template argument: storage token plus offset
        Ptr P;
        std::string Off;
        if (!ptrExpr(Arg, P, Off)) return "0i";
        const ParmVarDecl *PD = i < FD->getNumParams() ? FD->getParamDecl(i) : nullptr;
        bool PArena = PD && !IsIntr && isArenaParam(PD);
        if (P.Arena || PArena) {
          if (P.Arena != PArena) {
            err(Arg->getExprLoc(), P.Arena ? "an arena pointer can only be passed to a void * or __arena__ parameter"
                                           : "this parameter is an arena (void * or __arena__); pass an arena pointer");
            return "0i";
          }
          if (!bindNull(P, Arg->getExprLoc())) return "0i";
          if (!HasRetArg) RetArg = P, HasRetArg = true; // a returned pointer points into the first arena
          PtrArgs.push_back(P.Arg);
          if (i < LastPre && Arg->HasSideEffects(Ctx)) Off = letTmp(Off);
          A.push_back(Off);
          continue;
        }
        if (P.Scalar) {
          err(Arg->getExprLoc(), "pointers to scalar global variables cannot be passed to functions in device code "
                                 "(use an array)");
          return "0i";
        }
        if (!sameElem(P.Elem, PT->getPointeeType())) {
          err(Arg->getExprLoc(), "pointer argument points to '" + P.Elem.getAsString() + "' but the parameter to '" +
                                     PT->getPointeeType().getAsString() + "'; device code needs them to match");
          return "0i";
        }
        PtrArgs.push_back(P.Arg);
        if (i < LastPre && Arg->HasSideEffects(Ctx)) Off = letTmp(Off);
        A.push_back(Off);
        continue;
      }
      std::string S = expr(Arg);
      if (i < LastPre && Arg->HasSideEffects(Ctx)) S = letTmp(S);
      A.push_back(S);
      if (!isSmall(Arg->getType())) type(Arg->getType(), L); // records f16 use
    }
    if (!isSmall(C->getType())) type(C->getType(), L);
    if (IsIntr && fragmentOnly(FD->getName())) CurBuiltins.insert("!" + FD->getName().str());
    if (IsIntr && (FD->getName() == "koi_workgroup_barrier" || FD->getName() == "koi_storage_barrier" ||
                   FD->getName() == "__koi_workgroup_uniform_barrier"))
      FnBarrier.insert(CurFn);
    if (IsIntr && FD->getName().starts_with("koi_color_attachment_read")) {
      // WebGPU can't read attachments: a placeholder, and the flag makes
      // the runtime refuse the shader (koi_limits.color_attachment_read).
      auto I = C->getNumArgs() ? C->getArg(0)->getIntegerConstantExpr(Ctx) : std::nullopt;
      if (!I || *I < 0 || *I >= 8) err(L, FD->getName().str() + "'s attachment is a constant from 0 to 7");
      CurFlags |= FlagAttachmentRead;
      return FD->getName().ends_with("_u") ? "vec4<u32>()" : FD->getName().ends_with("_i") ? "vec4<i32>()" : "vec4<f32>()";
    }
    if (IsIntr) { // "koi_intrinsic:<template>" with $0, $1, ...
      std::string SwErr, T = swizzleTemplate(FD->getName(), Intr.substr(strlen(NIntrinsic) + 1), C, Ctx, 'w', SwErr), R;
      if (!SwErr.empty()) err(L, SwErr);
      if (T.compare(0, 8, "subgroup") == 0) CurFlags |= FlagSubgroups;
      for (size_t N = 0; N < A.size(); ++N) { // an argument used twice is evaluated once
        std::string Tok = "$" + std::to_string(N);
        size_t First = T.find(Tok);
        if (First != std::string::npos && T.find(Tok, First + 1) != std::string::npos &&
            A[N].find_first_not_of("abcdefghijklmnopqrstuvwxyz_0123456789") != std::string::npos)
          A[N] = letTmp(A[N]);
      }
      for (size_t i = 0; i < T.size(); ++i) {
        if (T[i] == '$' && i + 1 < T.size() && isdigit((unsigned char)T[i + 1])) {
          unsigned N = T[++i] - '0';
          R += N < A.size() ? A[N] : "0";
        } else R += T[i];
      }
      return R;
    }
    CallRet = RetArg;
    CallRet.Bad = !HasRetArg || !FD->getReturnType()->isPointerType();
    std::string Args;
    for (size_t i = 0; i < A.size(); ++i) Args += (i ? ", " : "") + A[i];
    CallGraph[CurFn].insert(FD->getCanonicalDecl());
    CallLocs.emplace(std::make_pair(CurFn, FD->getCanonicalDecl()), L);
    if (FD->getFormalLinkage() != Linkage::External) NeededStatic.insert(FD->getCanonicalDecl());
    std::string N = fnName(FD);
    CurDeps.insert(N);
    if (FD->getFormalLinkage() == Linkage::External) Out.UsedExtern.insert(FD->getName().str());
    if (isTemplate(FD)) { // instantiated per argument storage at device link
      std::string Tok = "$call{" + N + "|" + (A.empty() ? "0" : "1");
      for (auto &P : PtrArgs) Tok += "|" + P;
      return Tok + "}$" + Args + ")";
    }
    return N + "(" + Args + ")";
  }
  // <math.h> in device code, float versions only. Exact functions and the
  // functions with a WGSL built-in map to WGSL (with WGSL's accuracy); the
  // others call their koi.h implementation, which koi.h includes. Returns false if FD is not a math function.
  bool libmCall(const CallExpr *C, const FunctionDecl *FD, std::string &R) {
    SourceLocation L = C->getExprLoc();
    std::string N = FD->getName().str();
    if (N.compare(0, 10, "__builtin_") == 0) N = N.substr(10);
    if (N == "__sincosf") N = "sincosf"; // macOS (koi.h maps sincosf to it there)
    static const std::map<std::string, std::string> Builtin = {
        {"fabsf", "abs"},   {"floorf", "floor"}, {"ceilf", "ceil"},   {"truncf", "trunc"},  {"rintf", "round"},
        {"nearbyintf", "round"}, {"fminf", "min"}, {"fmaxf", "max"},  {"ldexpf", "ldexp"},  {"abs", "abs"},
        {"sqrtf", "sqrt"},  {"sinf", "sin"},     {"cosf", "cos"},     {"tanf", "tan"},      {"asinf", "asin"},
        {"acosf", "acos"},  {"atanf", "atan"},   {"atan2f", "atan2"}, {"sinhf", "sinh"},    {"coshf", "cosh"},
        {"tanhf", "tanh"},  {"asinhf", "asinh"}, {"acoshf", "acosh"}, {"atanhf", "atanh"},  {"expf", "exp"},
        {"exp2f", "exp2"},  {"logf", "log"},     {"log2f", "log2"},   {"powf", "pow"},
        {"frexpf", ""},     {"modff", ""},       {"copysignf", ""},   {"sincosf", ""},
    };
    // No WGSL built-in: the koi.h implementation (a formula or an exact function).
    static const std::map<std::string, std::string> Impl = {
        {"expm1f", "koi__expm1f"},     {"log10f", "koi__log10f"},     {"log1pf", "koi__log1pf"},
        {"cbrtf", "koi__cbrtf"},       {"hypotf", "koi__hypotf"},     {"roundf", "koi__roundf"},
        {"fmodf", "koi__fmodf"},       {"remainderf", "koi__remainderf"}, {"nextafterf", "koi__nextafterf"},
        {"fdimf", "koi__fdimf"},
    };
    // Neither a WGSL built-in nor a short formula.
    static const std::set<std::string> Unsupported = {"erff", "erfcf", "tgammaf", "lgammaf"};
    static const std::set<std::string> Classify = {"isnan", "isinf", "isinf_sign", "isfinite", "isnormal",
                                                   "signbit", "signbitf"};
    std::vector<std::string> A;
    auto args = [&] {
      for (unsigned i = 0; i < C->getNumArgs(); ++i) {
        const Expr *Arg = C->getArg(i);
        if (Arg->getType()->isPointerType()) continue;
        std::string V = expr(Arg);
        if (C->getNumArgs() > 1 && Arg->HasSideEffects(Ctx)) V = letTmp(V);
        A.push_back(V);
      }
    };
    if (Classify.count(N)) { // bit tests: WebGPU may assume NaN and infinity never occur
      const Expr *Arg = C->getArg(0);
      if (!Arg->getType()->isSpecificBuiltinType(BuiltinType::Float)) {
        err(L, "'" + N + "' in device code needs a float argument");
        R = "0i";
        return true;
      }
      std::string X = expr(Arg), Bits = "bitcast<u32>(" + X + ")", Abs = "(" + Bits + " & 0x7fffffffu)";
      if (N == "isinf_sign") {
        std::string T = letTmp(Bits);
        R = "select(0i, select(1i, -1i, " + T + " >= 0x80000000u), (" + T + " & 0x7fffffffu) == 0x7f800000u)";
      } else if (N == "signbit" || N == "signbitf") {
        R = "i32(" + Bits + " >> 31u)";
      } else {
        std::string Cond = N == "isnan"      ? Abs + " > 0x7f800000u"
                           : N == "isinf"    ? Abs + " == 0x7f800000u"
                           : N == "isfinite" ? Abs + " < 0x7f800000u"
                                             : "(" + Abs + " - 0x00800000u) < 0x7f000000u"; // isnormal
        R = "select(0i, 1i, " + Cond + ")";
      }
      return true;
    }
    if (auto It = Builtin.find(N); It != Builtin.end()) {
      args();
      if (N == "copysignf") { // bit operations: exact, unlike any built-in
        R = "bitcast<f32>((bitcast<u32>(" + A[0] + ") & 0x7fffffffu) | (bitcast<u32>(" + A[1] +
            ") & 0x80000000u))";
        return true;
      }
      if (N == "frexpf" || N == "modff" || N == "sincosf") { // a value and out-parameters
        unsigned First = 1, Last = N == "sincosf" ? 2 : 1;
        std::vector<std::string> Refs;
        for (unsigned i = First; i <= Last; ++i) {
          Ptr P;
          std::string Off;
          if (!ptrExpr(C->getArg(i), P, Off)) {
            R = N == "sincosf" ? "0i" : "0.0f";
            return true;
          }
          Refs.push_back(elemRef(P, Off));
        }
        if (N == "sincosf") {
          std::string T = letTmp(A[0]);
          pre(Refs[0] + " = sin(" + T + ");");
          pre(Refs[1] + " = cos(" + T + ");");
          R = "0i";
          return true;
        }
        std::string T = tmp();
        pre("let " + T + " = " + (N == "frexpf" ? "frexp(" : "modf(") + A[0] + ");");
        pre(Refs[0] + " = " + T + (N == "frexpf" ? ".exp;" : ".whole;"));
        R = T + ".fract";
        return true;
      }
      R = It->second + "(";
      for (size_t i = 0; i < A.size(); ++i) R += (i ? ", " : "") + A[i];
      R += ")";
      return true;
    }
    if (auto It = Impl.find(N); It != Impl.end()) {
      const FunctionDecl *Fn = nullptr;
      for (auto *D : Ctx.getTranslationUnitDecl()->lookup(&Ctx.Idents.get(It->second)))
        if (auto *F = dyn_cast<FunctionDecl>(D)) Fn = F->getDefinition() ? F->getDefinition() : F;
      if (!Fn || !Fn->hasBody()) {
        err(L, "'" + N + "' in device code needs Koi's implementation of it from <koi.h>");
        R = "0.0f";
        return true;
      }
      args();
      std::string Args;
      for (size_t i = 0; i < A.size(); ++i) Args += (i ? ", " : "") + A[i];
      CallGraph[CurFn].insert(Fn->getCanonicalDecl());
      CallLocs.emplace(std::make_pair(CurFn, Fn->getCanonicalDecl()), C->getExprLoc());
      NeededStatic.insert(Fn->getCanonicalDecl());
      std::string Name = fnName(Fn);
      CurDeps.insert(Name);
      R = Name + "(" + Args + ")";
      return true;
    }
    if (Unsupported.count(N)) {
      err(L, "'" + N + "' is not supported in device code: WGSL has no built-in for it");
      R = "0.0f";
      return true;
    }
    std::string Base = N;
    if (Base == "fma" || Base == "fmaf") {
      err(L, "'" + N + "' is not supported in device code: WebGPU has no guaranteed fused multiply-add");
      R = "0.0f";
      return true;
    }
    if (Builtin.count(Base + "f") || Impl.count(Base + "f") || Unsupported.count(Base + "f")) {
      err(L, "'" + N + "' operates on double, which is not supported in device code; use '" + Base + "f'");
      R = "0.0f";
      return true;
    }
    return false;
  }

  static bool isTemplate(const FunctionDecl *FD) {
    for (auto *P : FD->parameters())
      if (P->getType()->isPointerType() && !isHandleType(P->getType())) return true;
    return false;
  }

  // ---- printf and assert (see "printf and assert" in koi.h, KOI__PRINT in
  // koi.h)
  std::set<const FunctionDecl *> FnPrint; // functions that print or assert

  static unsigned fnv(const std::string &S) {
    uint32_t H = 2166136261u;
    for (unsigned char C : S) H = (H ^ C) * 16777619u;
    return H;
  }
  unsigned addFmt(unsigned Kind, const std::string &Text, const std::string &File, unsigned Line,
                  const std::string &Func) {
    FmtInfo F;
    F.Kind = Kind, F.Text = Text, F.File = File, F.Line = Line, F.Func = Func;
    F.Id = fnv(std::to_string(Kind) + "\n" + File + "\n" + std::to_string(Line) + "\n" + Text);
    for (auto &G : Out.Fmts)
      if (G.Id == F.Id) return F.Id;
    Out.Fmts.push_back(F);
    return F.Id;
  }
  // Pre-statements writing one record (id, then the words) to koi_print.
  void printRecord(unsigned Id, const std::vector<std::string> &Words) {
    CurFlags |= FlagPrint;
    FnPrint.insert(CurFn);
    std::string R = letTmp("koi_print_reserve(" + std::to_string(Words.size() + 1) + "u)");
    pre("if " + R + " != 0xffffffffu {");
    pre("  atomicStore(&koi_print[" + R + "], " + std::to_string(Id) + "u);");
    for (size_t i = 0; i < Words.size(); ++i)
      pre("  atomicStore(&koi_print[" + R + " + " + std::to_string(i + 1) + "u], " + Words[i] + ");");
    pre("}");
  }
  static const StringLiteral *strLit(const Expr *E) {
    return dyn_cast<StringLiteral>(E->IgnoreParenImpCasts());
  }

  void devicePrintf(const CallExpr *C) {
    SourceLocation L = C->getExprLoc();
    const StringLiteral *FS = C->getNumArgs() ? strLit(C->getArg(0)) : nullptr;
    if (!FS || !FS->isOrdinary()) {
      err(L, "printf in device code needs a string literal format");
      return;
    }
    std::string In = FS->getString().str(), Fmt;
    std::vector<std::string> Words;
    unsigned Arg = 1;
    bool Bad = false;
    auto bad = [&](const std::string &M) {
      err(L, M);
      Bad = true;
    };
    for (size_t i = 0; i < In.size() && !Bad;) {
      if (In[i] != '%') {
        Fmt += In[i++];
        continue;
      }
      if (i + 1 < In.size() && In[i + 1] == '%') {
        Fmt += "%%";
        i += 2;
        continue;
      }
      size_t S = i++;
      while (i < In.size() && strchr("-+ #0", In[i])) ++i;
      while (i < In.size() && isdigit((unsigned char)In[i])) ++i;
      if (i < In.size() && In[i] == '.') {
        ++i;
        while (i < In.size() && isdigit((unsigned char)In[i])) ++i;
      }
      if (i < In.size() && In[i] == '*') {
        bad("'*' widths and precisions are not supported in device printf");
        break;
      }
      std::string Len;
      while (i < In.size() && strchr("hlLjztq", In[i])) Len += In[i++];
      if (!Len.empty() && Len != "h" && Len != "hh") {
        bad("length modifier '" + Len + "' is not supported in device printf (device values are 32-bit at most)");
        break;
      }
      if (i >= In.size()) {
        bad("incomplete conversion at the end of the printf format");
        break;
      }
      char Conv = In[i++];
      std::string Spec = In.substr(S, i - S);
      if (!strchr("diuoxXcfFeEgGaAps", Conv)) {
        bad(std::string("conversion '%") + Conv + "' is not supported in device printf");
        break;
      }
      if (Arg >= C->getNumArgs()) {
        bad("printf format '" + Spec + "' has no argument");
        break;
      }
      const Expr *A = C->getArg(Arg++);
      SourceLocation AL = A->getExprLoc();
      if (Conv == 's') { // the literal goes into the format
        const StringLiteral *SL = strLit(A);
        if (!SL || !SL->isOrdinary() || !Len.empty()) {
          err(AL, "%s in device printf takes only string literals");
          Bad = true;
          break;
        }
        std::string Lit = SL->getString().str();
        int N = snprintf(nullptr, 0, Spec.c_str(), Lit.c_str());
        std::string Txt(N > 0 ? N : 0, '\0');
        if (N > 0) snprintf(&Txt[0], N + 1, Spec.c_str(), Lit.c_str());
        for (char Ch : Txt) Fmt += Ch == '%' ? std::string("%%") : std::string(1, Ch);
        continue;
      }
      Fmt += Spec;
      if (Conv == 'p') {
        if (!A->getType()->isPointerType() || !isArenaPtrExpr(A)) {
          err(AL, "%p in device printf takes arena pointers (void * or __arena__) only");
          Bad = true;
          break;
        }
        Ptr P;
        std::string Off;
        if (!ptrExpr(A, P, Off)) {
          Bad = true;
          break;
        }
        std::string Ad = letTmp(addrOf(P, Off));
        if (ptr64()) Words.push_back(Ad + ".x"), Words.push_back(Ad + ".y");
        else Words.push_back(Ad);
        continue;
      }
      if (strchr("fFeEgGaA", Conv)) {
        const Expr *V = A;
        if (auto *IC = dyn_cast<ImplicitCastExpr>(skipParens(V)); IC && IC->getCastKind() == CK_FloatingCast)
          V = IC->getSubExpr(); // the promotion to double
        if (!V->getType()->isRealFloatingType()) {
          err(AL, std::string("%") + Conv + " in device printf takes a float");
          Bad = true;
          break;
        }
        if (V->getType()->isSpecificBuiltinType(BuiltinType::Double)) {
          Expr::EvalResult ER;
          if (!V->EvaluateAsRValue(ER, Ctx) || !ER.Val.isFloat()) {
            err(AL, "double values are not supported in device code; printf takes float values");
            Bad = true;
            break;
          }
          llvm::APFloat F = ER.Val.getFloat();
          bool Lost;
          F.convert(llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven, &Lost);
          Words.push_back("bitcast<u32>(" + floatLit(F, false, AL) + ")");
          continue;
        }
        Words.push_back(letTmp("bitcast<u32>(f32(" + expr(V) + "))"));
        continue;
      }
      if (!A->getType()->isIntegerType()) {
        err(AL, std::string("%") + Conv + " in device printf takes an integer");
        Bad = true;
        break;
      }
      Words.push_back(letTmp("bitcast<u32>(" + expr(A) + ")"));
    }
    if (Bad) return;
    if (Arg < C->getNumArgs()) {
      err(C->getArg(Arg)->getExprLoc(), "more printf arguments than the format uses");
      return;
    }
    PresumedLoc PL = Ctx.getSourceManager().getPresumedLoc(Ctx.getSourceManager().getExpansionLoc(L));
    printRecord(addFmt(0, Fmt, PL.isValid() ? PL.getFilename() : "", PL.isValid() ? PL.getLine() : 0, ""), Words);
  }

  static const CallExpr *findCall(const Stmt *S, StringRef Name) {
    if (!S) return nullptr;
    if (auto *C = dyn_cast<CallExpr>(S))
      if (auto *FD = C->getDirectCallee(); FD && FD->getName() == Name) return C;
    for (auto *Ch : S->children())
      if (auto *R = findCall(Ch, Name)) return R;
    return nullptr;
  }
  static bool isVoidSizeof(const Expr *E) {
    auto *CE = dyn_cast<CastExpr>(skipParens(E));
    return CE && CE->getCastKind() == CK_ToVoid && isa<UnaryExprOrTypeTraitExpr>(skipParens(CE->getSubExpr()));
  }
  // If E is an expansion of assert(cond) (glibc's, musl's or macOS's),
  // emits the check and returns true.
  bool deviceAssert(const Expr *E) {
    const CallExpr *Fail = findCall(E, "__assert_fail");
    bool Apple = !Fail && (Fail = findCall(E, "__assert_rtn"));
    if (!Fail) return false;
    const Expr *Cond = nullptr, *X = skipParens(E);
    if (Apple) { // __builtin_expect(!(cond), 0) ? __assert_rtn(func, file, line, "cond") : (void)0
      auto *CO = dyn_cast<ConditionalOperator>(X);
      auto *BE = CO ? dyn_cast<CallExpr>(CO->getCond()->IgnoreParenImpCasts()) : nullptr;
      if (BE && BE->getBuiltinCallee() == Builtin::BI__builtin_expect && BE->getNumArgs() == 2)
        if (auto *Not = dyn_cast<UnaryOperator>(BE->getArg(0)->IgnoreParenImpCasts()); Not && Not->getOpcode() == UO_LNot)
          Cond = Not->getSubExpr();
    } else if (auto *BO = dyn_cast<BinaryOperator>(X); BO && BO->getOpcode() == BO_Comma && isVoidSizeof(BO->getLHS())) {
      const Expr *R = skipParens(BO->getRHS());
      if (auto *UO = dyn_cast<UnaryOperator>(R); UO && UO->getOpcode() == UO_Extension) R = skipParens(UO->getSubExpr());
      auto *SE = dyn_cast<StmtExpr>(R); // glibc (GNU C)
      auto *CS = SE ? SE->getSubStmt() : nullptr;
      auto *If = CS && CS->size() == 1 ? dyn_cast<IfStmt>(CS->body_front()) : nullptr;
      if (If) Cond = If->getCond();
    } else if (auto *CO = dyn_cast<ConditionalOperator>(X)) { // glibc (strict C)
      Cond = CO->getCond();
      if (auto *BO = dyn_cast<BinaryOperator>(skipParens(Cond)); BO && BO->getOpcode() == BO_Comma && isVoidSizeof(BO->getLHS()))
        Cond = BO->getRHS();
    } else if (auto *CE = dyn_cast<CastExpr>(X); CE && CE->getCastKind() == CK_ToVoid) { // musl
      if (auto *BO = dyn_cast<BinaryOperator>(skipParens(CE->getSubExpr())); BO && BO->getOpcode() == BO_LOr)
        Cond = BO->getLHS();
    }
    if (!Cond) return false; // not an assert itself: one may be inside (a comma's left side)
    if (Fail->getNumArgs() != 4) {
      err(E->getExprLoc(), "this form of assert is not supported in device code");
      return true;
    }
    // glibc: (text, file, line, func); macOS: (func, file, line, text).
    const StringLiteral *Text = strLit(Fail->getArg(Apple ? 3 : 0)), *File = strLit(Fail->getArg(1));
    Expr::EvalResult LineV;
    unsigned Line = Fail->getArg(2)->EvaluateAsInt(LineV, Ctx) ? (unsigned)LineV.Val.getInt().getZExtValue() : 0;
    std::string Func;
    const Expr *FE = Fail->getArg(Apple ? 0 : 3)->IgnoreParenImpCasts();
    if (auto *UO = dyn_cast<UnaryOperator>(FE); UO && UO->getOpcode() == UO_Extension) FE = UO->getSubExpr()->IgnoreParenImpCasts();
    if (auto *PE = dyn_cast<PredefinedExpr>(FE); PE && PE->getFunctionName()) Func = PE->getFunctionName()->getString().str();
    else if (auto *SL = strLit(FE)) Func = SL->getString().str();
    unsigned Id = addFmt(1, Text ? Text->getString().str() : "", File ? File->getString().str() : "", Line, Func);
    std::string CS = cond(Cond);
    Lines RL = capture([&] {
      printRecord(Id, {"koi_num_workgroups.x", "koi_workgroup_id.x", "koi_workgroup_id.y", "koi_workgroup_id.z",
                       "koi_local_id.x", "koi_local_id.y", "koi_local_id.z", "bitcast<u32>(koi_frag_coord.x)",
                       "bitcast<u32>(koi_frag_coord.y)"});
    });
    pre("if !(" + CS + ") {");
    preBlock(RL);
    pre("}");
    return true;
  }

  // E evaluated only for its side effects, as pre-statements.
  void effect(const Expr *E) {
    if (E->containsErrors()) return;
    E = skipParens(E);
    if (deviceAssert(E)) return;
    if (auto *C = dyn_cast<CallExpr>(E)) {
      if (auto *FD = C->getDirectCallee(); FD && FD->getName() == "printf") {
        devicePrintf(C);
        return;
      } else if (FD && FD->getName() == "__koi_wgsl") {
        inlineWgsl(C);
        return;
      }
    }
    if (auto *BO = dyn_cast<BinaryOperator>(E)) {
      if (BO->isAssignmentOp()) {
        assignment(BO, false);
        return;
      }
      if (BO->getOpcode() == BO_Comma) {
        effect(BO->getLHS());
        effect(BO->getRHS());
        return;
      }
      if (BO->isLogicalOp() && BO->getRHS()->HasSideEffects(Ctx)) {
        std::string C = cond(BO->getLHS());
        Lines RL = capture([&] { effect(BO->getRHS()); });
        pre("if " + std::string(BO->getOpcode() == BO_LAnd ? "" : "!") + C + " {");
        preBlock(RL);
        pre("}");
        return;
      }
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E); UO && UO->isIncrementDecrementOp()) {
      incDec(UO, false);
      return;
    }
    if (auto *CO = dyn_cast<ConditionalOperator>(E)) {
      if (CO->getTrueExpr()->HasSideEffects(Ctx) || CO->getFalseExpr()->HasSideEffects(Ctx)) {
        std::string C = cond(CO->getCond());
        Lines TL = capture([&] { effect(CO->getTrueExpr()); }), FL = capture([&] { effect(CO->getFalseExpr()); });
        pre("if " + C + " {");
        preBlock(TL);
        pre("} else {");
        preBlock(FL);
        pre("}");
        return;
      }
    }
    if (auto *CE = dyn_cast<CastExpr>(E); CE && CE->getCastKind() == CK_ToVoid) {
      effect(CE->getSubExpr());
      return;
    }
    if (auto *C = dyn_cast<CallExpr>(E)) {
      std::string S = call(C);
      // A void call done in pre-statements (sincosf) leaves only a placeholder.
      if (C->getCallReturnType(Ctx)->isVoidType()) {
        if (!S.empty() && S != "0i") pre(S + ";");
      } else pre("_ = " + S + ";");
      return;
    }
    if (E->HasSideEffects(Ctx)) {
      std::string S = expr(E);
      if (!S.empty()) pre("_ = " + S + ";");
    }
  }

  // ---- inline WGSL (koiw_wgsl statements and koiw_wgsl_file bodies)
  std::map<std::string, const VarDecl *> CurLocals; // parameters and locals seen so far, by name ($name)
  std::map<const VarDecl *, std::string> BoundNames; // parameters with koiw_binding: b_x, u_x or h_x
  std::vector<std::string> IncludeDirs;              // -I directories, where .wgsl files are found

  // The WGSL meaning of $N.
  std::string dollarName(const std::string &N, SourceLocation L) {
    if (auto It = CurLocals.find(N); It != CurLocals.end()) {
      const VarDecl *VD = It->second;
      QualType T = VD->getType();
      if (auto B = BoundNames.find(VD); B != BoundNames.end()) return B->second;
      if (VD->hasGlobalStorage()) return globalVar(VD, L);
      if (isHandleType(T)) {
        if (auto H = HandleNames.find(VD); H != HandleNames.end()) return H->second;
      } else if (T->isPointerType() || isAllocatorType(T)) {
        err(L, "'$" + N + "' is a pointer: inline WGSL reads and writes its memory as $" + N + "[i]");
        return "0i";
      } else if (isSmall(T) || T->isAtomicType()) {
        err(L, "'$" + N + "' has type '" + T.getAsString() + "', which inline WGSL cannot use (use int or unsigned)");
        return "0i";
      } else {
        type(T, L);
        return AddrTaken.count(VD) ? "v_" + N + "[0]" : "v_" + N;
      }
    }
    for (auto &B : builtinVars())
      if (builtinCName(B.second) == N) {
        CurBuiltins.insert(B.second);
        if (B.second.find("subgroup") != std::string::npos) CurFlags |= FlagSubgroups;
        return B.second;
      }
    for (NamedDecl *D : Ctx.getTranslationUnitDecl()->lookup(&Ctx.Idents.get(N))) {
      if (auto *VD = dyn_cast<VarDecl>(D); VD && VD->hasGlobalStorage()) return globalVar(VD, L);
      if (auto *TD = dyn_cast<TypedefNameDecl>(D)) return type(Ctx.getTypedefType(TD), L);
      if (auto *RD = dyn_cast<RecordDecl>(D); RD && RD->getDefinition())
        return type(Ctx.getRecordType(RD->getDefinition()), L);
      if (auto *FD = dyn_cast<FunctionDecl>(D)) {
        Kind K = kindOf(FD);
        if (K != KDevice && K != KHostDevice) {
          err(L, "'$" + N + "' is not a device function");
          return "0i";
        }
        if (isTemplate(FD) || hasAnnotation(FD, NIntrinsic)) {
          err(L, "'$" + N + "' cannot be called from inline WGSL (" +
                     (isTemplate(FD) ? "it has pointer parameters" : "it is a Koi built-in; use the WGSL one") + ")");
          return "0i";
        }
        CallGraph[CurFn].insert(FD->getCanonicalDecl());
        CallLocs.emplace(std::make_pair(CurFn, FD->getCanonicalDecl()), L);
        if (FD->getFormalLinkage() != Linkage::External) NeededStatic.insert(FD->getCanonicalDecl());
        else Out.UsedExtern.insert(FD->getName().str());
        std::string FN = fnName(FD);
        CurDeps.insert(FN);
        return FN;
      }
    }
    err(L, "'$" + N + "' does not name a parameter, local variable, built-in, constant, type or device function here");
    return "0i";
  }

  // $p[i] for a pointer parameter or variable p that the compiler binds: the
  // element p[i], then any member access after it. Appends to R and returns
  // the offset after it, or npos if $N is not such a pointer.
  size_t dollarIndex(const std::string &N, const std::string &T, size_t K, std::string &R,
                     const std::function<SourceLocation(size_t)> &At) {
    auto It = CurLocals.find(N);
    if (It == CurLocals.end() || !It->second->getType()->isPointerType() || isHandleType(It->second->getType()) ||
        BoundNames.count(It->second))
      return std::string::npos;
    const VarDecl *VD = It->second;
    SourceLocation L = At(K - N.size() - 1);
    auto P = PtrVars.find(VD);
    if (K >= T.size() || T[K] != '[') {
      err(L, "'$" + N + "' is a pointer: inline WGSL reads and writes its memory as $" + N + "[i]");
      R += "0i";
      return K;
    }
    int Depth = 0;
    size_t E = K;
    for (; E < T.size(); ++E)
      if (T[E] == '[') ++Depth;
      else if (T[E] == ']' && --Depth == 0) break;
    if (E == T.size()) return std::string::npos; // unbalanced: checkBrackets reports it
    std::string Why;
    if (P == PtrVars.end() || P->second.Bad) Why = "it has no value here";
    else if (P->second.Arena) Why = "it is an arena pointer";
    else if (P->second.Attr) Why = "it is a vertex attribute";
    else if (P->second.Scalar) Why = "it points to a single variable";
    else if (isSmall(P->second.Elem)) Why = "its elements are smaller than 32 bits";
    if (!Why.empty()) {
      err(L, "inline WGSL cannot index '$" + N + "': " + Why);
      R += "0i";
      return E + 1;
    }
    std::string I = substWgsl(T.substr(K + 1, E - K - 1), [&](size_t Off) { return At(K + 1 + Off); });
    R += P->second.Store + "[v_" + N + " + u32(" + I + ")]";
    return dollarAccess(T, E + 1, P->second.Elem, false, R, At);
  }

  // The C type of what $N names: a variable's type, or (Call set) the type
  // a call $N(...) gives for a type or function; null for anything else.
  QualType dollarType(const std::string &N, bool &Call) {
    Call = false;
    if (auto It = CurLocals.find(N); It != CurLocals.end()) return It->second->getType();
    for (auto &B : builtinVars())
      if (builtinCName(B.second) == N) return {};
    for (NamedDecl *D : Ctx.getTranslationUnitDecl()->lookup(&Ctx.Idents.get(N))) {
      if (auto *VD = dyn_cast<VarDecl>(D); VD && VD->hasGlobalStorage()) return VD->getType();
      Call = true;
      if (auto *TD = dyn_cast<TypedefNameDecl>(D)) return Ctx.getTypedefType(TD);
      if (auto *RD = dyn_cast<RecordDecl>(D); RD && RD->getDefinition())
        return Ctx.getRecordType(RD->getDefinition());
      if (auto *FD = dyn_cast<FunctionDecl>(D)) return FD->getReturnType();
      Call = false;
    }
    return {};
  }

  // Struct members, indexing and a call's arguments after $name, as C
  // spells them: .count becomes .m_count (struct fields are m_<name> in
  // WGSL), m.c[i] of a matrix becomes m[i], and [...] and (...) are
  // substituted in turn, following the C type. Vector swizzles and anything
  // else are left as written. Appends to R and returns the offset after what
  // it consumed.
  size_t dollarAccess(const std::string &T, size_t K, QualType Ty, bool Call, std::string &R,
                      const std::function<SourceLocation(size_t)> &At) {
    // [...] or (...) starting at K, substituted: the offset after it, or npos
    auto group = [&](char Open, char Close) {
      int Depth = 0;
      size_t E = K;
      for (; E < T.size(); ++E)
        if (T[E] == Open) ++Depth;
        else if (T[E] == Close && --Depth == 0) break;
      if (E == T.size()) return std::string::npos; // unbalanced: checkBrackets reports it
      R += Open + substWgsl(T.substr(K + 1, E - K - 1), [&](size_t Off) { return At(K + 1 + Off); }) + Close;
      return E + 1;
    };
    if (Call) {
      if (K >= T.size() || T[K] != '(' || Ty.isNull()) return K;
      size_t E = group('(', ')');
      if (E == std::string::npos) return K;
      K = E;
    }
    while (!Ty.isNull() && K < T.size()) {
      QualType C = Ty.getCanonicalType();
      if (T[K] == '[' && (C->isPointerType() || C->isArrayType())) {
        size_t E = group('[', ']');
        if (E == std::string::npos) break;
        Ty = C->isPointerType() ? C->getPointeeType() : QualType(C->getArrayElementTypeNoTypeQual(), 0);
        K = E;
        continue;
      }
      if (T[K] != '.') break;
      size_t E = K + 1;
      while (E < T.size() && (isalnum((unsigned char)T[E]) || T[E] == '_')) ++E;
      auto *RT = C->getAs<RecordType>();
      if (E == K + 1 || !RT || isVecType(C) || isWrapType(C) || isHandleType(C)) break;
      const RecordDecl *RD = RT->getDecl()->getDefinition();
      if (const VecInfo *V = vecInfo(RD); !RD || (V && !V->Matrix)) break; // packed types are a u32
      std::string F = T.substr(K + 1, E - K - 1);
      const FieldDecl *FD = nullptr;
      for (const FieldDecl *X : RD->fields())
        if (X->getName() == F) FD = X;
      if (!FD) {
        err(At(K + 1), "'" + F + "' is not a field of '" + Ty.getUnqualifiedType().getAsString() + "'");
        R += T.substr(K, E - K);
        K = E;
        break;
      }
      if (!isMatType(C)) R += ".m_" + F; // m.c[i] is m[i]
      Ty = FD->getType();
      K = E;
    }
    return K;
  }

  // Replaces $name and $$ in user WGSL. At(i) is the location of offset i.
  std::string substWgsl(const std::string &T, const std::function<SourceLocation(size_t)> &At) {
    std::string R;
    for (size_t i = 0; i < T.size(); ++i) {
      if (T[i] != '$') {
        R += T[i];
        continue;
      }
      if (i + 1 < T.size() && T[i + 1] == '$') {
        R += '$';
        ++i;
        continue;
      }
      size_t j = i + 1;
      while (j < T.size() && (isalnum((unsigned char)T[j]) || T[j] == '_')) ++j;
      if (j == i + 1 || isdigit((unsigned char)T[i + 1])) {
        err(At(i), "'$' in inline WGSL must be followed by a C name (write $$ for a literal $)");
        R += "0i";
        continue;
      }
      std::string N = T.substr(i + 1, j - i - 1);
      if (size_t E = dollarIndex(N, T, j, R, At); E != std::string::npos) {
        i = E - 1;
        continue;
      }
      R += dollarName(N, At(i));
      bool Call;
      QualType Ty = dollarType(N, Call);
      i = dollarAccess(T, j, Ty, Call, R, At) - 1;
    }
    if (T.find("f16") != std::string::npos) CurFlags |= FlagF16;
    return R;
  }

  // Unbalanced brackets in user WGSL (ignoring comments): the offset of the
  // first problem and a message, or npos.
  static size_t checkBrackets(const std::string &T, std::string &Msg) {
    std::vector<std::pair<char, size_t>> St;
    for (size_t i = 0; i < T.size(); ++i) {
      char C = T[i];
      if (C == '/' && i + 1 < T.size() && T[i + 1] == '/') {
        while (i < T.size() && T[i] != '\n') ++i;
        continue;
      }
      if (C == '/' && i + 1 < T.size() && T[i + 1] == '*') {
        size_t E = T.find("*/", i + 2);
        if (E == std::string::npos) {
          Msg = "unterminated comment in inline WGSL";
          return i;
        }
        i = E + 1;
        continue;
      }
      if (C == '(' || C == '[' || C == '{') St.push_back({C, i});
      else if (C == ')' || C == ']' || C == '}') {
        char Want = C == ')' ? '(' : C == ']' ? '[' : '{';
        if (St.empty() || St.back().first != Want) {
          Msg = std::string("unmatched '") + C + "' in inline WGSL";
          return i;
        }
        St.pop_back();
      }
    }
    if (!St.empty()) {
      Msg = std::string("unclosed '") + St.back().first + "' in inline WGSL";
      return St.back().second;
    }
    return std::string::npos;
  }

  // koiw_wgsl("..."): the text, substituted, as statements here.
  void inlineWgsl(const CallExpr *C) {
    SourceLocation L = C->getExprLoc();
    const StringLiteral *SL = C->getNumArgs() == 1 ? strLit(C->getArg(0)) : nullptr;
    if (!SL) {
      err(L, "koiw_wgsl takes a string literal");
      return;
    }
    std::string T = SL->getString().str(), Msg;
    auto At = [&](size_t) { return L; };
    if (size_t Bad = checkBrackets(T, Msg); Bad != std::string::npos) {
      err(L, Msg);
      return;
    }
    std::string R = substWgsl(T, At);
    size_t B = 0;
    while (B <= R.size()) {
      size_t E = R.find('\n', B);
      if (E == std::string::npos) E = R.size();
      std::string Line = R.substr(B, E - B);
      if (Line.find_first_not_of(" \t\r") != std::string::npos) pre(Line);
      B = E + 1;
    }
  }

  // A koiw_wgsl_file body: finds and reads the file, and splits it into the
  // module-scope helpers and the body of `fn main`. Lines carry markers
  // into the file. Returns false after an error.
  bool wgslFile(const FunctionDecl *FD, std::string &Helpers, Lines &Body) {
    std::string Name;
    hasAnnotation(FD, NWgslFile, &Name);
    Name = Name.substr(strlen(NWgslFile) + 1);
    SourceLocation L = FD->getLocation();
    for (const FunctionDecl *R : FD->redecls()) {
      std::string A;
      if (hasOwnAnnotation(R, NWgslFile, &A)) {
        Name = A;
        for (auto *At : R->specific_attrs<AnnotateAttr>())
          if (StringRef(At->getAnnotation()).starts_with(NWgslFile)) L = At->getLocation();
      }
    }
    auto &FM = SM.getFileManager();
    std::vector<std::string> Dirs;
    if (!llvm::sys::path::is_absolute(Name)) {
      PresumedLoc P = SM.getPresumedLoc(SM.getExpansionLoc(L));
      if (P.isValid()) Dirs.push_back(llvm::sys::path::parent_path(P.getFilename()).str());
      for (auto &D : IncludeDirs) Dirs.push_back(D);
    } else Dirs.push_back("");
    OptionalFileEntryRef FE;
    std::string Path;
    for (auto &D : Dirs) {
      llvm::SmallString<256> Pth(D);
      llvm::sys::path::append(Pth, Name);
      if ((FE = FM.getOptionalFileRef(Pth))) {
        Path = Pth.str().str();
        break;
      }
    }
    if (!FE) {
      err(L, "koiw_wgsl_file: '" + Name + "' not found (searched next to the source file and in the -I directories)");
      return false;
    }
    llvm::SmallString<256> Abs(Path);
    llvm::sys::fs::make_absolute(Abs);
    llvm::sys::path::remove_dots(Abs, true);
    Out.WgslDeps.insert(Abs.str().str());
    FileID FID = SM.createFileID(*FE, SM.getExpansionLoc(L), SrcMgr::C_User);
    std::string T = SM.getBufferData(FID).str();
    SourceLocation Start = SM.getLocForStartOfFile(FID);
    auto At = [&](size_t Off) { return Start.getLocWithOffset((int)Off); };
    std::string Msg;
    if (size_t Bad = checkBrackets(T, Msg); Bad != std::string::npos) {
      err(At(Bad), Msg);
      return false;
    }
    // Find "fn main(" outside comments.
    size_t Fn = std::string::npos;
    for (size_t i = 0; i < T.size(); ++i) {
      if (T.compare(i, 2, "//") == 0) {
        while (i < T.size() && T[i] != '\n') ++i;
        continue;
      }
      if (T.compare(i, 2, "/*") == 0) {
        i = T.find("*/", i + 2);
        if (i == std::string::npos) break;
        ++i;
        continue;
      }
      if (T.compare(i, 2, "fn") == 0 && (i == 0 || !(isalnum((unsigned char)T[i - 1]) || T[i - 1] == '_'))) {
        size_t j = i + 2;
        while (j < T.size() && isspace((unsigned char)T[j])) ++j;
        if (j > i + 2 && T.compare(j, 4, "main") == 0) {
          size_t k = j + 4;
          while (k < T.size() && isspace((unsigned char)T[k])) ++k;
          if (k < T.size() && T[k] == '(') {
            Fn = i;
            break;
          }
        }
      }
    }
    if (Fn == std::string::npos) {
      err(Start, "'" + Name + "' has no 'fn main()': the kernel's or shader's body");
      return false;
    }
    size_t Open = T.find('{', Fn), Close = Open;
    if (Open == std::string::npos) {
      err(At(Fn), "'fn main' has no body");
      return false;
    }
    for (int Depth = 0; Close < T.size(); ++Close) { // brackets are balanced (checked above)
      if (T.compare(Close, 2, "//") == 0) Close = T.find('\n', Close);
      else if (T.compare(Close, 2, "/*") == 0) Close = T.find("*/", Close) + 1;
      if (Close == std::string::npos) break;
      if (T[Close] == '{') ++Depth;
      else if (T[Close] == '}' && --Depth == 0) break;
    }
    std::string Base = llvm::sys::path::filename(Path).str();
    // Each line, substituted, with its marker.
    auto emit = [&](size_t From, size_t To, const std::string &Ind, std::vector<std::string> &O) {
      for (size_t B = From; B < To;) {
        size_t E = std::min(T.find('\n', B), To);
        std::string Line = T.substr(B, E - B);
        if (Line.find_first_not_of(" \t\r") != std::string::npos) {
          std::string Sub = substWgsl(Line, [&](size_t Off) { return At(B + Off); });
          unsigned LN = SM.getLineNumber(FID, B);
          std::string M = Base + ":" + std::to_string(LN) + ":1";
          Marks.emplace(M, At(B));
          O.push_back(Ind + Sub + " // " + M);
        }
        B = E + 1;
      }
    };
    Lines HL;
    emit(0, Fn, "", HL);
    emit(Close + 1, T.size(), "", HL);
    for (auto &S : HL) Helpers += S + "\n";
    emit(Open + 1, Close, "  ", Body);
    return true;
  }

  // ---- statements
  static std::string ind(int D) { return std::string(D * 2, ' '); }
  void line(Lines &O, int D, const std::string &S, bool WithMark = true) {
    O.push_back(ind(D) + S + (WithMark ? CurMark : ""));
  }
  void flush(Lines &O, int D) {
    for (auto &S : Pre) O.push_back(ind(D) + S);
    Pre.clear();
  }

  // Can control leave S other than through its end? (return/break/continue,
  // or an infinite loop without break). Used for case fallthrough and for
  // missing returns.
  bool terminates(const Stmt *S) {
    if (!S) return false;
    if (isa<ReturnStmt>(S) || isa<BreakStmt>(S) || isa<ContinueStmt>(S)) return true;
    if (auto *CS = dyn_cast<CompoundStmt>(S)) {
      for (auto *C : CS->body())
        if (terminates(C)) return true;
      return false;
    }
    if (auto *I = dyn_cast<IfStmt>(S)) return I->getElse() && terminates(I->getThen()) && terminates(I->getElse());
    if (auto *A = dyn_cast<AttributedStmt>(S)) return terminates(A->getSubStmt());
    const Expr *Cond = nullptr;
    const Stmt *Body = nullptr;
    if (auto *F = dyn_cast<ForStmt>(S)) Cond = F->getCond(), Body = F->getBody();
    else if (auto *W = dyn_cast<WhileStmt>(S)) Cond = W->getCond(), Body = W->getBody();
    else if (auto *D = dyn_cast<DoStmt>(S)) Cond = D->getCond(), Body = D->getBody();
    else return false;
    if (Cond && !alwaysTrue(Cond)) return false;
    return !hasBreak(Body);
  }
  // Does S end in a return on every path, by Naga's rule (Firefox): only
  // return statements, blocks and if/else count, not infinite loops, which
  // WGSL's behavior analysis accepts. Functions get a trailing zero return
  // unless this holds.
  static bool endsInReturn(const Stmt *S) {
    if (isa_and_nonnull<ReturnStmt>(S)) return true;
    if (auto *CS = dyn_cast_or_null<CompoundStmt>(S)) return !CS->body_empty() && endsInReturn(CS->body_back());
    if (auto *I = dyn_cast_or_null<IfStmt>(S)) return I->getElse() && endsInReturn(I->getThen()) && endsInReturn(I->getElse());
    if (auto *A = dyn_cast_or_null<AttributedStmt>(S)) return endsInReturn(A->getSubStmt());
    return false;
  }
  bool alwaysTrue(const Expr *E) {
    bool B;
    return !E->HasSideEffects(Ctx) && E->EvaluateAsBooleanCondition(B, Ctx) && B;
  }
  // A break that leaves the loop whose body is S.
  static bool hasBreak(const Stmt *S) {
    if (!S) return false;
    if (isa<BreakStmt>(S)) return true;
    if (isa<ForStmt>(S) || isa<WhileStmt>(S) || isa<DoStmt>(S) || isa<SwitchStmt>(S)) return false;
    for (const Stmt *C : S->children())
      if (hasBreak(C)) return true;
    return false;
  }

  void body(const Stmt *S, int D, Lines &O) { // a loop body's statements, unwrapped
    if (auto *CS = dyn_cast_or_null<CompoundStmt>(S))
      for (auto *C : CS->body()) stmt(C, D, O);
    else stmt(S, D, O);
  }

  void stmt(const Stmt *S, int D, Lines &O) {
    if (!S) return;
    mark(S->getBeginLoc());
    if (auto *CS = dyn_cast<CompoundStmt>(S)) {
      line(O, D, "{", false);
      for (auto *C : CS->body()) stmt(C, D + 1, O);
      line(O, D, "}", false);
      return;
    }
    if (auto *DS = dyn_cast<DeclStmt>(S)) {
      for (auto *Dc : DS->decls()) {
        auto *VD = dyn_cast<VarDecl>(Dc);
        if (!VD) continue;
        CurLocals[VD->getName().str()] = VD;
        mark(VD->getLocation());
        if (VD->hasGlobalStorage() || VD->hasExternalStorage()) {
          if (VD->isStaticLocal() && (hasAnnotation(VD, NWorkgroup) || VD->getType().isConstQualified() ||
                                      Ctx.getBaseElementType(VD->getType()).isConstQualified()))
            globalVar(VD, VD->getLocation());
          else
            err(VD->getLocation(), "static local variables are not supported in device code (except constants "
                                   "and __workgroup__ variables)");
          continue;
        }
        if (isHandleType(VD->getType())) {
          err(VD->getLocation(), "texture and sampler variables are not supported in device code (pass them as "
                                 "parameters)");
          continue;
        }
        if (VD->getType()->isPointerType()) { // offset variable; storage is compile-time
          std::string N = "v_" + VD->getName().str();
          if (!VD->hasInit()) {
            line(O, D, "var " + N + ": u32;");
            continue;
          }
          Ptr P;
          std::string Off;
          if (ptrExpr(VD->getInit(), P, Off)) bindPtr(VD, P, VD->getLocation());
          else if (!PtrVars.count(VD)) {
            P = Ptr();
            P.Bad = true;
            PtrVars[VD] = P;
            Off = "0u";
          }
          flush(O, D);
          line(O, D, "var " + N + ": u32 = " + Off + ";");
          continue;
        }
        if (isSmall(VD->getType()) && !VD->getType()->isAtomicType()) { // held wrapped in an i32/u32
          if (AddrTaken.count(VD)) {
            err(VD->getLocation(), "the address of a '" + VD->getType().getAsString() +
                                       "' variable cannot be taken in device code (use int or unsigned)");
            continue;
          }
          std::string C = carrier(VD->getType()), I = C == "u32" ? "0u" : "0i";
          if (VD->hasInit()) {
            const Expr *In = VD->getInit();
            I = isSmall(In->getType()) ? smallRValue(In)
                                       : wrapSmall(expr(In), type(In->getType(), VD->getLocation()), VD->getType());
          }
          flush(O, D);
          line(O, D, "var v_" + VD->getName().str() + ": " + C + " = " + I + ";");
          continue;
        }
        if (VD->getType()->isAtomicType()) {
          err(VD->getLocation(), "local variables of type '" + VD->getType().getAsString() +
                                     "' are not supported in device code (use int or unsigned)");
          continue;
        }
        std::string T = type(VD->getType(), VD->getLocation());
        if (AddrTaken.count(VD)) { // a pointer may refer to it: one-element array
          std::string I = VD->hasInit() ? expr(VD->getInit()) : "";
          flush(O, D);
          line(O, D, "var v_" + VD->getName().str() + ": array<" + T + ", 1>" +
                         (VD->hasInit() ? " = array<" + T + ", 1>(" + I + ")" : "") + ";");
          continue;
        }
        if (VD->hasInit()) {
          std::string I = expr(VD->getInit());
          flush(O, D);
          line(O, D, "var v_" + VD->getName().str() + ": " + T + " = " + I + ";");
        } else {
          line(O, D, "var v_" + VD->getName().str() + ": " + T + ";");
        }
      }
      return;
    }
    if (auto *E = dyn_cast<Expr>(S)) {
      effect(E);
      flush(O, D);
      return;
    }
    if (auto *R = dyn_cast<ReturnStmt>(S)) {
      const Expr *V = R->getRetValue();
      if (V && V->getType()->isVoidType()) {
        effect(V);
        V = nullptr;
      }
      if (V && V->getType()->isPointerType()) { // an arena pointer: into the first arena parameter
        Ptr P;
        std::string Off;
        if (!HasCurRet) { // reported at the function
          line(O, D, "return 0u;");
          return;
        }
        if (ptrExpr(V, P, Off)) {
          if (!P.Arena || (!P.Store.empty() && P.Store != CurRet.Store))
            err(V->getExprLoc(), "a device function returning a pointer must return a pointer into its first arena "
                                 "parameter (or null)");
        } else Off = "0u";
        flush(O, D);
        line(O, D, "return " + Off + ";");
        return;
      }
      std::string VS = V ? expr(V) : "";
      flush(O, D);
      line(O, D, "return" + (V ? " " + VS : "") + ";");
      return;
    }
    if (auto *I = dyn_cast<IfStmt>(S)) {
      std::string C = cond(I->getCond());
      flush(O, D);
      line(O, D, "if " + C + " {");
      body(I->getThen(), D + 1, O);
      if (I->getElse()) {
        line(O, D, "} else {", false);
        body(I->getElse(), D + 1, O);
      }
      line(O, D, "}", false);
      return;
    }
    if (auto *W = dyn_cast<WhileStmt>(S)) {
      line(O, D, "loop {");
      loopCond(W->getCond(), D + 1, O);
      body(W->getBody(), D + 1, O);
      line(O, D, "}", false);
      return;
    }
    if (auto *F = dyn_cast<ForStmt>(S)) {
      line(O, D, "{", false);
      stmt(F->getInit(), D + 1, O);
      mark(S->getBeginLoc());
      line(O, D + 1, "loop {");
      if (F->getCond()) loopCond(F->getCond(), D + 2, O);
      if (F->getInc()) {
        // The body is its own block so that its declarations are not
        // visible in the continuing block (C scoping).
        stmt(F->getBody(), D + 2, O);
        mark(F->getInc()->getBeginLoc());
        line(O, D + 2, "continuing {", false);
        effect(F->getInc());
        flush(O, D + 3);
        line(O, D + 2, "}", false);
      } else {
        body(F->getBody(), D + 2, O);
      }
      line(O, D + 1, "}", false);
      line(O, D, "}", false);
      return;
    }
    if (auto *DW = dyn_cast<DoStmt>(S)) {
      line(O, D, "loop {");
      if (isa<CompoundStmt>(DW->getBody())) stmt(DW->getBody(), D + 1, O);
      else {
        line(O, D + 1, "{", false);
        stmt(DW->getBody(), D + 2, O);
        line(O, D + 1, "}", false);
      }
      mark(DW->getCond()->getBeginLoc());
      line(O, D + 1, "continuing {", false);
      std::string C = cond(DW->getCond());
      flush(O, D + 2);
      line(O, D + 2, "break if !" + paren(C) + ";");
      line(O, D + 1, "}", false);
      line(O, D, "}", false);
      return;
    }
    if (auto *SW = dyn_cast<SwitchStmt>(S)) {
      switchStmt(SW, D, O);
      return;
    }
    if (isa<BreakStmt>(S)) return line(O, D, "break;");
    if (isa<ContinueStmt>(S)) return line(O, D, "continue;");
    if (isa<NullStmt>(S)) return;
    if (auto *A = dyn_cast<AttributedStmt>(S)) return stmt(A->getSubStmt(), D, O);
    if (isa<GotoStmt>(S) || isa<LabelStmt>(S) || isa<IndirectGotoStmt>(S)) {
      err(S->getBeginLoc(), "goto and labels are not supported in device code (WGSL needs structured control flow)");
      return;
    }
    if (isa<SwitchCase>(S)) {
      err(S->getBeginLoc(), "case labels must be directly inside the switch body in device code");
      return;
    }
    err(S->getBeginLoc(), std::string("statement '") + S->getStmtClassName() + "' is not supported in device code");
  }
  static std::string paren(const std::string &C) {
    return !C.empty() && C[0] == '(' ? C : "(" + C + ")";
  }
  void loopCond(const Expr *C, int D, Lines &O) {
    if (alwaysTrue(C)) return; // no break: lets WGSL see that the loop does not exit
    mark(C->getBeginLoc());
    std::string CS = cond(C);
    flush(O, D);
    line(O, D, "if !" + paren(CS) + " { break; }");
  }

  // switch: consecutive labels are merged into one WGSL case. Falling
  // through into the next case after statements has no WGSL equivalent.
  void switchStmt(const SwitchStmt *SW, int D, Lines &O) {
    SourceLocation L = SW->getBeginLoc();
    if (SW->getInit() || SW->getConditionVariable()) {
      err(L, "this form of switch is not supported in device code");
      return;
    }
    const Expr *Sel = SW->getCond();
    std::string ST = type(Sel->getType(), L);
    std::string SS = expr(Sel);
    flush(O, D);
    struct Group {
      std::vector<std::string> Labels;
      std::vector<const Stmt *> Body;
      SourceLocation Loc;
    };
    std::vector<Group> Gs;
    bool HasDefault = false;
    auto addStmts = [&](const Stmt *S) {
      while (auto *SC = dyn_cast<SwitchCase>(S)) {
        if (Gs.empty() || !Gs.back().Body.empty()) {
          Gs.push_back({});
          Gs.back().Loc = SC->getBeginLoc();
        }
        if (auto *CS = dyn_cast<CaseStmt>(SC)) {
          if (CS->caseStmtIsGNURange()) err(CS->getBeginLoc(), "case ranges are not supported in device code");
          llvm::APSInt V = CS->getLHS()->EvaluateKnownConstInt(Ctx);
          Gs.back().Labels.push_back(intLit(V, Sel->getType(), CS->getBeginLoc()));
        } else {
          Gs.back().Labels.push_back("default");
          HasDefault = true;
        }
        S = SC->getSubStmt();
      }
      if (isa<NullStmt>(S)) return;
      if (Gs.empty()) {
        err(S->getBeginLoc(), "statements before the first case label are not supported in device code");
        return;
      }
      Gs.back().Body.push_back(S);
    };
    if (auto *CS = dyn_cast<CompoundStmt>(SW->getBody()))
      for (auto *C : CS->body()) addStmts(C);
    else addStmts(SW->getBody());
    mark(L);
    line(O, D, "switch " + paren(SS) + " {");
    for (size_t i = 0; i < Gs.size(); ++i) {
      Group &G = Gs[i];
      bool Last = i + 1 == Gs.size();
      if (!Last && !G.Body.empty() && !terminates(G.Body.back()))
        err(Gs[i + 1].Loc, "falling through into this case from the statements of the previous case is not "
                           "supported in device code; end the previous case with 'break'");
      std::string Ls;
      for (auto &Lb : G.Labels) Ls += (Ls.empty() ? "" : ", ") + Lb;
      line(O, D + 1, (Ls == "default" ? "default" : "case " + Ls) + ": {", false);
      for (auto *S : G.Body) stmt(S, D + 2, O);
      line(O, D + 1, "}", false);
    }
    if (!HasDefault) line(O, D + 1, "default: {}", false);
    line(O, D, "}", false);
    (void)ST;
  }

  std::string joinDeps() {
    std::string O;
    for (auto &D : CurDeps) O += (O.empty() ? "" : ",") + D;
    return O;
  }
  static std::string join(const Lines &L) {
    std::string O;
    for (auto &S : L) O += S + "\n";
    return O;
  }

  // ---- functions
  void beginFn(const FunctionDecl *FD) {
    for (const ParmVarDecl *P : FD->parameters())
      if (!isHandleType(P->getType()))
        for (const char *N : {NTextureType, NStorageTextureType, NSamplerType})
          if (hasOwnAnnotation(P, N))
            err(P->getLocation(), std::string(N) + " applies to " + (N == NSamplerType ? RawSampler : RawTexture) +
                                      " parameters");
    CurFn = FD->getCanonicalDecl();
    CurBuiltins.clear();
    CurDeps.clear();
    CurFlags = 0;
    PtrVars.clear();
    AddrTaken.clear();
    CurArenas.clear();
    Allocators.clear();
    HasCurRet = false;
    collectAddrTaken(FD->getBody());
    CurLocals.clear();
    BoundNames.clear();
    for (auto *P : FD->parameters())
      if (!P->getName().empty()) CurLocals[P->getName().str()] = P;
    Pre.clear();
    TmpN = 0;
    CurMark.clear();
  }

  // The WGSL type of a texture or sampler parameter. Storage textures need
  // their texel format (__texture_format__) and take the access the
  // pre-pass inferred.
  std::string handleType(const ParmVarDecl *P) {
    SourceLocation L = P->getLocation();
    std::string PN = P->getName().str();
    HandleInfo Attr{0, ""};
    std::string Err;
    int HasAttr = parseHandleAttr(P, Attr, Err);
    if (HasAttr < 0) {
      err(L, Err);
      return "sampler";
    }
    const HandleInfo *T = handleInfo(P->getType());
    if (HasAttr) {
      bool WantSampler = Attr.Kind == PSampler;
      const char *AN = WantSampler ? "koi_sampler_type" : Attr.Kind == PTexture ? "koi_texture_type" : "koi_storage_texture_type";
      if (!isRawHandle(P->getType()) || (T->Kind == PSampler) != WantSampler) {
        err(L, std::string(AN) + " applies to " + (WantSampler ? RawSampler : RawTexture) + " parameters" +
                   (T && T->Kind ? " ('" + PN + "' already has a texture or sampler type)" : ""));
        return "sampler";
      }
    }
    const HandleInfo *H = declHandle(P);
    if (!H || !H->Kind) {
      if (H && H->Wgsl == "koiw_texture")
        err(L, "a koiw_texture cannot be a device parameter: declare a texture type, such as koi_texture2d, and pass the "
               "texture's .view");
      else if (H && H->Wgsl == RawTexture)
        err(L, "texture parameter '" + PN + "' needs its type, for example koi_texture_type(2d, f32) WGPUTextureView " +
                   PN + ", koi_storage_texture_type(2d, rgba8unorm) WGPUTextureView " + PN +
                   " or a shorthand such as koi_texture2d");
      else err(L, "texture and sampler parameters need a specific type, such as koi_texture2d or koi_sampler");
      return "sampler";
    }
    std::string Fmt;
    bool HasFmt = hasOwnAnnotation(P, NTextureFormat, &Fmt);
    if (H->Kind != PStorageTexture) {
      if (HasFmt) err(L, "__texture_format__ only applies to storage textures");
      return H->Wgsl;
    }
    if (HasFmt && !H->Format.empty()) {
      err(L, "koi_storage_texture_type already gives the texel format (remove __texture_format__)");
      return H->Wgsl + "<" + H->Format + ", write>";
    }
    if (!H->Format.empty()) Fmt = H->Format;
    else if (!HasFmt) {
      err(L, "storage texture parameter '" + PN + "' needs its texel format, for example __texture_format__(rgba8unorm)");
      return H->Wgsl + "<rgba8unorm, write>";
    }
    char C = storageFormatChan(Fmt);
    if (!C) err(L, "'" + Fmt + "' is not a storage texture format");
    else if (C != H->Chan)
      err(L, "format '" + Fmt + "' holds " + (C == 'f' ? "float" : C == 'i' ? "signed integer" : "unsigned integer") +
                 " texels; use koi_" + (C == 'f' ? "" : C == 'i' ? "i" : "u") + "storage_texture" +
                 H->Wgsl.substr(strlen("texture_storage_")));
    unsigned Used = inferredAccess(P);
    if (H->Access && (Used & ~H->Access))
      err(L, "storage texture '" + PN + "' is declared " + (H->Access == PFRead ? "read" : "write") +
                 "-only but the code also " + (Used & ~H->Access & PFRead ? "loads from" : "stores to") + " it");
    unsigned A = storageAccess(P);
    return H->Wgsl + "<" + Fmt + ", " + (A == (PFRead | PFWrite) ? "read_write" : A == PFRead ? "read" : "write") + ">";
  }
  // Access the uses of a storage texture parameter need (PFRead | PFWrite).
  unsigned inferredAccess(const ParmVarDecl *P) {
    auto It = HandleBits.find(P);
    return It == HandleBits.end() ? 0u : It->second & (PFRead | PFWrite);
  }
  // Its access: as declared, else as inferred (write if unused).
  unsigned storageAccess(const ParmVarDecl *P) {
    if (const HandleInfo *H = declHandle(P); H && H->Access) return H->Access;
    unsigned A = inferredAccess(P);
    return A ? A : (unsigned)PFWrite;
  }
  // PFFiltered (float textures sampled with a filtering sampler) and
  // PFNonFiltering (samplers used with depth textures), from the pre-pass.
  unsigned filterBits(const ParmVarDecl *P) {
    auto It = HandleBits.find(P);
    return It == HandleBits.end() ? 0u : It->second & (PFFiltered | PFNonFiltering);
  }

  void deviceFn(const FunctionDecl *FD) {
    beginFn(FD);
    if (hasAnnotation(FD, NWgslFile))
      err(FD->getLocation(), "koiw_wgsl_file applies to kernels and shaders; device functions can use koiw_wgsl statements");
    for (auto *P : FD->parameters())
      if (hasOwnAnnotation(P, NBinding)) err(P->getLocation(), "koiw_binding applies to kernel and shader parameters");
    std::string N = fnName(FD), Params, Prologue;
    if (FD->isVariadic()) err(FD->getLocation(), "variadic functions are not supported in device code");
    unsigned NPtr = 0;
    for (auto *P : FD->parameters()) {
      std::string PN = P->getName().str();
      if (PN.empty()) PN = "_" + std::to_string(P->getFunctionScopeIndex());
      if (hasOwnAnnotation(P, NVertex) || hasOwnAnnotation(P, NInstance))
        err(P->getLocation(), "__vertex__ and __instance__ parameters are vertex attributes, for vertex shaders only");
      if (isHandleType(P->getType())) { // passed by name; never copied
        std::string T = handleType(P);
        Params += (Params.empty() ? "" : ", ") + ("p_" + PN) + ": " + T;
        HandleNames[P] = "p_" + PN;
        continue;
      }
      if (isAllocatorType(P->getType())) {
        err(P->getLocation(), "koi_arena_allocator can only be a kernel parameter");
        continue;
      }
      if (P->getType()->isPointerType()) { // template parameter: storage at instantiation, offset here
        QualType E = P->getType()->getPointeeType();
        bool Arena = isArenaParam(P);
        if ((!Arena && (E->isVoidType() || E->isIncompleteType())) || E->isFunctionType()) {
          err(P->getLocation(), "pointer parameters must point to a complete type in device code (void * and "
                                "__arena__ parameters are arenas)");
          continue;
        }
        std::string K = std::to_string(NPtr++);
        PtrVars[P] = {"$p" + K + "$", "$a" + K + "$", E};
        if (Arena) {
          PtrVars[P].Arena = true;
          CurArenas.push_back(PtrVars[P]);
        }
        Params += (Params.empty() ? "" : ", ") + ("p_" + PN) + ": u32";
        Prologue += "  var v_" + PN + " = p_" + PN + ";\n";
        continue;
      }
      if (isSmall(P->getType()) && !P->getType()->isAtomicType()) { // callers pass a wrapped carrier
        if (AddrTaken.count(P))
          err(P->getLocation(), "the address of a '" + P->getType().getAsString() +
                                    "' parameter cannot be taken in device code (use int or unsigned)");
        Params += (Params.empty() ? "" : ", ") + ("p_" + PN) + ": " + carrier(P->getType());
        Prologue += "  var v_" + PN + " = p_" + PN + ";\n";
        continue;
      }
      if (P->getType()->isAtomicType()) {
        err(P->getLocation(), "parameters of type '" + P->getType().getAsString() +
                                  "' are not supported in device code (use int or unsigned)");
        continue;
      }
      std::string T = type(P->getType(), P->getLocation());
      Params += (Params.empty() ? "" : ", ") + ("p_" + PN) + ": " + T;
      if (AddrTaken.count(P))
        Prologue += "  var v_" + PN + " = array<" + T + ", 1>(p_" + PN + ");\n";
      else
        Prologue += "  var v_" + PN + " = p_" + PN + ";\n"; // C parameters are mutable
    }
    QualType RQ = FD->getReturnType();
    std::string RT;
    if (RQ->isPointerType()) { // an arena pointer into the first arena parameter
      RT = "u32";
      if (CurArenas.empty())
        err(FD->getLocation(), "a device function returning a pointer needs an arena parameter (void * or __arena__): "
                               "the pointer it returns points into its first one");
      else CurRet = CurArenas[0], HasCurRet = true;
    } else RT = isSmall(RQ) ? carrier(RQ) : type(RQ, FD->getLocation()); // char/short: wrapped carrier
    mark(FD->getLocation());
    if (NPtr) CurFlags |= FlagTemplate;
    std::string Head = (NPtr ? "fn $fn{" + std::string(Params.empty() ? "0" : "1") + "}$" : "fn " + N + "(") + Params +
                       ")" + (RT.empty() ? "" : " -> " + RT) + " {" + CurMark + "\n";
    Lines B;
    body(FD->getBody(), 1, B);
    if (!RT.empty() && !endsInReturn(FD->getBody())) B.push_back("  return " + RT + "();");
    Out.Items.push_back({N, joinDeps(), Head + Prologue + join(B) + "}\n", CurFlags, locStr(FD->getLocation())});
    if (FD->getFormalLinkage() == Linkage::External) Out.DefinedExtern.insert(FD->getName().str());
    FnBuiltins[CurFn] = CurBuiltins;
  }

  // The C type naming T in the launch stub, which is compiled without the
  // user's headers: user structs are reproduced field by field.
  std::string stubType(QualType QT, SourceLocation L) {
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    if (auto *ET = T->getAs<EnumType>()) return stubType(ET->getDecl()->getIntegerType(), L);
    if (auto *BT = T->getAs<BuiltinType>()) {
      switch (BT->getKind()) {
      case BuiltinType::Int: return "int";
      case BuiltinType::UInt: return "unsigned";
      case BuiltinType::Long: return "long";
      case BuiltinType::ULong: return "unsigned long";
      case BuiltinType::Float: return "float";
      case BuiltinType::Float16: case BuiltinType::Half: return "koi_f16";
      default: return "int";
      }
    }
    if (T->isPointerType()) return "void *";
    auto *RT = T->getAs<RecordType>();
    if (!RT) return "int";
    RecordDecl *RD = RT->getDecl();
    if (vecInfo(RD)) return RD->getName().str();
    std::string N = "koi__s_" + type(T, L);
    if (StubTypeDone.insert(N).second) {
      const ASTRecordLayout &RL = Ctx.getASTRecordLayout(RD);
      std::string Def = "struct " + N + " {";
      bool First = true;
      for (FieldDecl *F : RD->fields()) {
        QualType FT = F->getType();
        std::string Dims;
        while (auto *AT = Ctx.getAsConstantArrayType(FT)) {
          Dims += "[" + std::to_string(AT->getSize().getZExtValue()) + "]";
          FT = AT->getElementType();
        }
        uint64_t A = Ctx.getDeclAlign(F).getQuantity();
        if (First) A = std::max<uint64_t>(A, RL.getAlignment().getQuantity());
        First = false;
        std::string ET = stubType(FT, L); // may define nested types first
        Def += " _Alignas(" + std::to_string(A) + ") " + ET + " " + F->getName().str() + Dims + ";";
      }
      Out.StubTypes += Def + " };\n";
      std::string Sz = std::to_string(RL.getSize().getQuantity());
      std::string Named = RD->getName().empty() && RD->getTypedefNameForAnonDecl()
                              ? RD->getTypedefNameForAnonDecl()->getName().str()
                              : "struct " + (RD->getName().empty() ? std::string("(anonymous)") : RD->getName().str());
      Out.Asserts["sizeof(struct " + N + ") == " + Sz] = Named + " is " + Sz + " bytes";
    }
    return "struct " + N;
  }

  // ---- entry points: kernels and shaders

  // Field offsets and stride of a vertex attribute record (the host layout:
  // koi_vertex_field members have their storage types in both passes).
  bool recordLayout(const RecordDecl *RD, std::vector<uint64_t> &Off, uint64_t &Stride) {
    const ASTRecordLayout &RL = Ctx.getASTRecordLayout(RD);
    for (unsigned i = 0; i < RL.getFieldCount(); ++i) Off.push_back(RL.getFieldOffset(i) / 8);
    Stride = RL.getSize().getQuantity();
    return true;
  }

  struct IoAttr {
    std::string Format, IoType;
    unsigned Delta; // byte offset within the field
  };
  // The vertex attributes of a field of type T (matrices: one per column).
  bool fieldAttrs(QualType T, const FieldDecl *F, SourceLocation L, std::vector<IoAttr> &A) {
    std::string Fmt;
    if (F && hasOwnAnnotation(F, NVertexFormat, &Fmt)) {
      std::string RT = vertexFormatRead(Fmt);
      if (RT.empty()) {
        err(L, "unknown vertex format '" + Fmt + "'");
        return false;
      }
      A.push_back({Fmt, RT, 0});
      return true;
    }
    QualType C = T.getCanonicalType().getUnqualifiedType();
    if (auto *ET = C->getAs<EnumType>()) C = ET->getDecl()->getIntegerType().getCanonicalType();
    std::string W = isSmall(C) ? "" : type(C, L);
    static const std::map<std::string, std::string> Plain = {
        {"f32", "float32"},       {"vec2<f32>", "float32x2"}, {"vec3<f32>", "float32x3"}, {"vec4<f32>", "float32x4"},
        {"i32", "sint32"},        {"vec2<i32>", "sint32x2"},  {"vec3<i32>", "sint32x3"},  {"vec4<i32>", "sint32x4"},
        {"u32", "uint32"},        {"vec2<u32>", "uint32x2"},  {"vec3<u32>", "uint32x3"},  {"vec4<u32>", "uint32x4"},
        {"f16", "float16"},       {"vec2<f16>", "float16x2"}, {"vec4<f16>", "float16x4"},
    };
    if (auto It = Plain.find(W); It != Plain.end()) {
      A.push_back({It->second, W, 0});
      return true;
    }
    if (W == "mat2x2<f32>" || W == "mat3x3<f32>" || W == "mat4x4<f32>") {
      unsigned N = W[3] - '0', Stride = N == 2 ? 8 : 16;
      for (unsigned i = 0; i < N; ++i)
        A.push_back({"float32x" + std::to_string(N), "vec" + std::to_string(N) + "<f32>", i * Stride});
      return true;
    }
    err(L, "type '" + T.getAsString() + "' has no vertex format; use a 32-bit scalar, vector or matrix, koi_f16_2/4, "
           "a packed type, or koi_vertex_field(format)");
    return false;
  }

  // A vertex attribute parameter: a buffer slot, its attributes, the private
  // variable holding the current record and the entry point inputs filling it.
  void attrParam(const ParmVarDecl *P, unsigned Slot, unsigned &NLoc, ParamInfo &PI, std::string &Privates,
                 std::string &IO, std::string &Assign) {
    SourceLocation L = P->getLocation();
    QualType T = P->getType();
    if (!T->isPointerType() || isHandleType(T)) {
      err(L, "__vertex__ and __instance__ parameters must be pointers to a vertex attribute record");
      return;
    }
    QualType E = T->getPointeeType();
    if (!E.isConstQualified())
      err(L, "vertex attribute parameters must point to const (the shader cannot write vertex buffers)");
    PI.Kind = hasOwnAnnotation(P, NInstance) ? PInstance : PVertex;
    PI.CType = "void *";
    PI.Offset = Slot;
    std::string WT = type(E, L), V = "koi_a" + std::to_string(Slot);
    PI.WgslType = WT;
    Privates += "var<private> " + V + ": " + WT + ";\n";
    std::vector<std::string> Parts;
    auto addAttrs = [&](QualType FT, const FieldDecl *F, uint64_t Off, SourceLocation FL) {
      std::vector<IoAttr> A;
      if (!fieldAttrs(FT, F, FL, A)) return;
      std::vector<std::string> Cols;
      for (auto &X : A) {
        std::string N = V + "_" + std::to_string(NLoc);
        PI.Attrs.push_back({X.Format, (unsigned)(Off + X.Delta), NLoc});
        IO += ", @location(" + std::to_string(NLoc) + ") " + N + ": " + X.IoType;
        ++NLoc;
        Cols.push_back(N);
      }
      if (Cols.size() == 1) Parts.push_back(Cols[0]);
      else {
        std::string M = type(FT, FL) + "(";
        for (size_t i = 0; i < Cols.size(); ++i) M += (i ? ", " : "") + Cols[i];
        Parts.push_back(M + ")");
      }
    };
    auto *RT = E->getAs<RecordType>();
    if (RT && !vecInfo(RT->getDecl())) {
      const RecordDecl *RD = RT->getDecl();
      std::vector<uint64_t> Off;
      uint64_t Stride = 0;
      if (!recordLayout(RD, Off, Stride)) return;
      unsigned i = 0;
      for (FieldDecl *F : RD->fields()) {
        QualType FT = F->getType();
        if (!hasOwnAnnotation(F, NVertexFormat) &&
            (FT->isArrayType() || (FT->getAs<RecordType>() && !vecInfo(FT->getAs<RecordType>()->getDecl()))))
          err(F->getLocation(), "fields of vertex attribute records must be scalars, vectors, matrices or packed "
                                "types (no arrays or nested structs)");
        else addAttrs(FT, F, Off[i], F->getLocation());
        ++i;
      }
      PI.Size = (unsigned)Stride;
      PI.Align = (unsigned)Ctx.getTypeAlignInChars(E).getQuantity();
      std::string C = WT + "(";
      for (size_t k = 0; k < Parts.size(); ++k) C += (k ? ", " : "") + Parts[k];
      Assign += "  " + V + " = " + C + ");\n";
    } else {
      addAttrs(E, nullptr, 0, L);
      PI.Size = (unsigned)Ctx.getTypeSizeInChars(E).getQuantity();
      PI.Align = (unsigned)Ctx.getTypeAlignInChars(E).getQuantity();
      if (!Parts.empty()) Assign += "  " + V + " = " + Parts[0] + ";\n";
    }
  }

  // Inputs and outputs of shaders: the fields of a varyings struct (vertex
  // output and fragment input) or of a fragment output struct.
  struct IoField {
    std::string Member, Type, Attr;
    bool Position = false;
  };
  // The varyings of a vertex output or fragment input type, as text.
  std::string ioSig(QualType T, bool Float4, SourceLocation L) {
    if (Float4) return "position";
    std::string S;
    for (auto &F : ioFields(T, false, L)) S += (S.empty() ? "" : "; ") + F.Attr + " " + F.Type;
    return S;
  }
  std::vector<IoField> ioFields(QualType T, bool FragOut, SourceLocation L) {
    std::vector<IoField> R;
    auto *RT = T->getAs<RecordType>();
    if (!RT) return R;
    unsigned Loc = 0, NPos = 0;
    for (FieldDecl *F : RT->getDecl()->fields()) {
      SourceLocation FL = F->getLocation();
      IoField X;
      X.Member = "m_" + F->getName().str();
      X.Type = type(F->getType(), FL);
      if (!isScalarOrVector(X.Type) || X.Type == "bool") {
        err(FL, std::string("fields of shader ") + (FragOut ? "output" : "input and output") +
                    " structs must be numeric scalars or vectors");
        continue;
      }
      bool Flat = hasOwnAnnotation(F, NFlat), Lin = hasOwnAnnotation(F, NLinear),
           Persp = hasOwnAnnotation(F, NPerspective), Cent = hasOwnAnnotation(F, NCentroid),
           Samp = hasOwnAnnotation(F, NSample), Inv = hasOwnAnnotation(F, NInvariant),
           Depth = hasOwnAnnotation(F, NFragDepth), Mask = hasOwnAnnotation(F, NSampleMask),
           Pos = hasOwnAnnotation(F, NPosition);
      bool Interp = Flat || Lin || Persp || Cent || Samp;
      if (FragOut) {
        if (Interp || Pos || Inv) err(FL, "interpolation and position attributes do not apply to fragment outputs");
        if (Depth && Mask) err(FL, "a field cannot be both __frag_depth__ and __sample_mask__");
        if (Depth) {
          if (X.Type != "f32") err(FL, "__frag_depth__ fields must be float");
          X.Attr = "@builtin(frag_depth)";
        } else if (Mask) {
          if (X.Type != "u32") err(FL, "__sample_mask__ fields must be unsigned");
          X.Attr = "@builtin(sample_mask)";
        } else X.Attr = "@location(" + std::to_string(Loc++) + ")";
        R.push_back(X);
        continue;
      }
      if (Depth || Mask) err(FL, "__frag_depth__ and __sample_mask__ apply to fragment shader outputs");
      if (Pos) {
        ++NPos;
        if (X.Type != "vec4<f32>") err(FL, "the __position__ field must be a koi_f32_4");
        if (Interp) err(FL, "the __position__ field is not interpolated like other fields");
        X.Attr = std::string("@builtin(position)") + (Inv ? " @invariant" : "");
        X.Position = true;
        R.push_back(X);
        continue;
      }
      if (Inv) err(FL, "__invariant__ applies to the __position__ field only");
      if (Flat + Lin + Persp > 1) err(FL, "choose one of __flat__, __linear__ and __perspective__");
      if (Cent && Samp) err(FL, "choose one of __centroid__ and __sample__");
      bool Int = X.Type.find("i32") != std::string::npos || X.Type.find("u32") != std::string::npos;
      if (Int && (Lin || Persp)) err(FL, "integer fields cannot be interpolated; they are always __flat__");
      if ((Flat || Int) && (Cent || Samp)) err(FL, "__centroid__ and __sample__ do not apply to __flat__ fields");
      X.Attr = "@location(" + std::to_string(Loc++) + ")";
      std::string S = Cent ? "centroid" : Samp ? "sample" : "";
      if (Flat || Int) X.Attr += " @interpolate(flat)";
      else if (Lin) X.Attr += " @interpolate(linear" + (S.empty() ? "" : ", " + S) + ")";
      else if (!S.empty()) X.Attr += " @interpolate(perspective, " + S + ")";
      R.push_back(X);
    }
    if (!FragOut && NPos != 1)
      err(L, NPos ? "a shader input/output struct has one __position__ field"
                  : "the vertex shader's output struct needs a koi_f32_4 field marked __position__ (the clip-space "
                    "position)");
    return R;
  }

  // Pieces of a shader's module, assembled by finishShader once every
  // function's built-in use is known.
  struct ShaderParts {
    std::string Privates, EntryFn, AttrIO, AttrAssign;
    QualType Ret, In;
  };
  std::map<std::string, ShaderParts> Shaders;

  void entry(const FunctionDecl *FD, unsigned Stage) {
    beginFn(FD);
    KernelInfo K;
    K.Name = FD->getName().str();
    K.Stage = Stage;
    K.FD = FD;
    K.Only = entryBackends(FD);
    SourceLocation L = FD->getLocation();
    K.Loc = L;
    std::string What = Stage == StageCompute ? "kernels" : "shaders";
    if (FD->getFormalLinkage() != Linkage::External) err(L, What + " must have external linkage (remove 'static')");
    if (FD->isVariadic()) err(L, What + " cannot be variadic");
    if (Stage == StageCompute) {
      if (!FD->getReturnType()->isVoidType()) err(L, "kernels must return void");
      std::string Wg;
      if (hasAnnotation(FD, NWorkgroupSize, &Wg))
        sscanf(Wg.c_str(), "koi_workgroup_size:%u,%u,%u", &K.Wg[0], &K.Wg[1], &K.Wg[2]);
      else
        err(L, "kernel '" + K.Name + "' needs a koi_workgroup_size(x, y, z) attribute");
    } else if (hasAnnotation(FD, NWorkgroupSize)) {
      err(L, "koi_workgroup_size applies to kernels only");
    }
    ShaderParts SP;
    bool FromFile = hasAnnotation(FD, NWgslFile);
    K.NoCBody = !FD->doesThisDeclarationHaveABody();
    struct BoundRec {
      unsigned G, B;
      SourceLocation L;
    };
    std::vector<BoundRec> BoundParams;
    std::vector<size_t> BoundScalars; // indexes in K.Params: their argument-block offsets come last

    // Argument block (struct CwArgs, WGSL layout): pointer parameters hold
    // their element offset (u32), by-value parameters their value.
    std::string Fields, Prologue, InParam;
    // The argument block's members in order: offset, and the parameter's
    // type for struct parameters (else null), for the uniform layout rules.
    std::vector<std::pair<uint64_t, QualType>> Members;
    std::vector<std::string> MemberNames;
    std::string UniformParamWhy; // "// koi uniform param NAME: why" lines
    unsigned NBuf = 0, NHandle = 0, NSlot = 0, NLoc = 0, First = 0;
    unsigned HGroup = Stage == StageFragment ? 3 : 1;
    uint64_t End = 0, MaxA = 4;
    if (Stage == StageFragment) {
      const char *Msg = "the first parameter of a fragment shader is its input, the vertex shader's return type (a "
                        "koi_f32_4 position or a struct with a __position__ field)";
      if (FD->getNumParams() == 0) err(L, Msg);
      else {
        const ParmVarDecl *P = FD->getParamDecl(0);
        First = 1;
        QualType T = P->getType();
        auto *RT = T->getAs<RecordType>();
        bool Float4 = RT && RT->getDecl()->getName() == "koi_f32_4";
        if (!RT || (vecInfo(RT->getDecl()) && !Float4) || hasOwnAnnotation(P, NVertex) || hasOwnAnnotation(P, NInstance))
          err(P->getLocation(), Msg);
        else {
          std::string PN = P->getName().empty() ? "_0" : P->getName().str(), WT = type(T, P->getLocation());
          K.IoType = WT;
          K.InputCType = stubType(T, P->getLocation());
          SP.In = T;
          K.IoSig = ioSig(T, Float4, P->getLocation());
          InParam = "p_" + PN + ": " + WT;
          if (AddrTaken.count(P)) Prologue += "  var v_" + PN + " = array<" + WT + ", 1>(p_" + PN + ");\n";
          else Prologue += "  var v_" + PN + " = p_" + PN + ";\n";
        }
      }
      // Pixel-local storage: the second parameter, a pointer to a struct.
      // WebGPU has none (the runtime refuses the shader): a private copy
      // keeps the WGSL valid.
      if (FD->getNumParams() > 1 && hasOwnAnnotation(FD->getParamDecl(1), NPixelLocal)) {
        const ParmVarDecl *P = FD->getParamDecl(1);
        QualType T = P->getType();
        QualType E = T->isPointerType() ? T->getPointeeType() : QualType();
        First = 2;
        ++K.NLead;
        if (E.isNull() || E.isConstQualified() || !E->getAs<RecordType>() || vecInfo(E->getAs<RecordType>()->getDecl())) {
          err(P->getLocation(), "a __pixel_local__ parameter is a pointer to a struct (__pixel_local__ State *state)");
        } else if (std::string Bad = pixelLocalBad(E); !Bad.empty()) {
          err(P->getLocation(), "a __pixel_local__ struct can't hold " + Bad);
        } else {
          uint64_t Words = (Ctx.getTypeSizeInChars(E).getQuantity() + 3) / 4;
          if (Words > 255) err(P->getLocation(), "a __pixel_local__ struct has at most 1020 bytes");
          CurFlags |= FlagPixelLocal | (unsigned)(std::min<uint64_t>(Words, 255) << 16);
          std::string PN = P->getName().str(); // (as ptrExpr names its offset)
          SP.Privates += "var<private> koi_pls: array<" + type(E.getUnqualifiedType(), P->getLocation()) + ", 1>;\n";
          PtrVars[P] = {"koi_pls", "koi_pls", E};
          Prologue += "  var v_" + PN + ": u32 = 0u;\n";
        }
      }
    }
    for (unsigned i = First; i < FD->getNumParams(); ++i) {
      const ParmVarDecl *P = FD->getParamDecl(i);
      SourceLocation PL = P->getLocation();
      ParamInfo PI;
      PI.Name = P->getName().empty() ? "_" + std::to_string(i) : P->getName().str();
      QualType T = P->getType();
      if (hasOwnAnnotation(P, NPixelLocal)) {
        err(PL, "a __pixel_local__ parameter is a fragment shader's second, after its input");
        continue;
      }
      bool PixPriv = hasOwnAnnotation(P, NPixelPrivate);
      if (PixPriv && (Stage != StageFragment || !T->isPointerType() || T->getPointeeType().isConstQualified() ||
                      T->getPointeeType()->isVoidType() || isArenaParam(P))) {
        err(PL, "__pixel_private__ marks a fragment shader's pointer to memory it writes (not const, void or an arena)");
        PixPriv = false;
      }
      bool IsAttr = hasOwnAnnotation(P, NVertex) || hasOwnAnnotation(P, NInstance);
      if (IsAttr && Stage != StageVertex) {
        err(PL, "__vertex__ and __instance__ parameters are vertex attributes, for vertex shaders only");
        continue;
      }
      std::string BindS;
      bool Bound = hasOwnAnnotation(P, NBinding, &BindS);
      if (Bound && IsAttr) {
        err(PL, "vertex attribute parameters have no binding (remove koiw_binding)");
        Bound = false;
      }
      if (Bound && !FromFile) {
        err(PL, "koiw_binding is for kernels and shaders with a koiw_wgsl_file body; elsewhere the compiler binds "
                "parameters (inline WGSL indexes a pointer parameter as $p[i])");
        Bound = false;
      }
      if (Bound) {
        sscanf(BindS.c_str(), "%u,%u", &PI.Group, &PI.Binding);
        PI.Flags |= PFExplicit;
        BoundParams.push_back({PI.Group, PI.Binding, PL});
      } else if (!IsAttr && FromFile) {
        err(PL, "parameter '" + PI.Name + "' needs koiw_binding(group, binding): every parameter of a " +
                    What.substr(0, What.size() - 1) + " with a koiw_wgsl_file body is bound by hand");
      }
      std::string GB = "@group(" + std::to_string(PI.Group) + ") @binding(" + std::to_string(PI.Binding) + ") ";
      if (IsAttr) {
        attrParam(P, NSlot++, NLoc, PI, SP.Privates, SP.AttrIO, SP.AttrAssign);
        PtrVars[P] = {"koi_a" + std::to_string(PI.Offset), "koi_a" + std::to_string(PI.Offset),
                      T->isPointerType() ? T->getPointeeType() : T, true, false, true};
      } else if (isHandleType(T)) {
        if (std::string X = foreignHandle(P, BkWebgpu); !X.empty()) err(PL, X);
        PI.WgslType = handleType(P);
        const HandleInfo *H = declHandle(P);
        if (!H || !H->Kind) continue;
        PI.Kind = H->Kind;
        PI.CType = H->Kind == PSampler ? RawSamplerC : RawTextureC;
        PI.Offset = NHandle;
        PI.Dim = H->Dim;
        PI.Sample = H->Sample;
        PI.Flags = H->Flags;
        if (H->Kind == PStorageTexture) {
          PI.Flags |= storageAccess(P);
          PI.Format = handleFormat(P);
        } else if (FromFile) {
          // A .wgsl body can't be inspected: a float texture is filterable
          // when the function has a filtering sampler.
          if (H->Kind == PTexture && H->Sample == 1)
            for (const ParmVarDecl *Q : FD->parameters())
              if (const HandleInfo *S = declHandle(Q); S && S->Kind == PSampler && !S->Flags) PI.Flags |= PFFiltered;
        } else
          PI.Flags |= filterBits(P);
        std::string N = "koi_h" + std::to_string(NHandle++);
        if (Bound) {
          N = "h_" + PI.Name;
          K.HandlesDecl += GB + "var " + N + ": " + PI.WgslType + ";\n";
          BoundNames[P] = N;
        } else
          K.HandlesDecl += "@group(" + std::to_string(HGroup) + ") @binding(" + std::to_string(PI.Offset) + ") var " +
                           N + ": " + PI.WgslType + ";\n";
        HandleNames[P] = N;
      } else if (isAllocatorType(T) || (T->isPointerType() && isArenaParam(P))) {
        // An arena: array<u32>, its byte offset and the allocation's address
        // (low, high) in the argument block. An allocator adds its state.
        bool Alloc = isAllocatorType(T);
        if (Bound) {
          err(PL, "arenas and arena allocators cannot have explicit bindings (remove koiw_binding)");
          continue;
        }
        if (hasOwnAnnotation(P, NUniform)) {
          err(PL, "arenas cannot be __uniform__ (point to a struct)");
          continue;
        }
        if (Stage != StageCompute) {
          err(PL, "arenas and arena allocators are supported in kernels only");
          continue;
        }
        QualType E = Alloc ? Ctx.VoidTy : T->getPointeeType();
        PI.Kind = PBuffer;
        PI.Flags = PFArena | (E.isConstQualified() ? PFConst : 0);
        PI.WgslType = "u32";
        PI.CType = Alloc ? "koi_arena_allocator" : "void *";
        PI.Size = PI.Align = 1;
        PI.Offset = (unsigned)roundUp(4, End);
        End = PI.Offset + 12;
        if (Alloc) PI.PtrExpr = PI.Name + ".arena";
        std::string Kn = std::to_string(NBuf++);
        Fields += "  o" + Kn + ": u32,\n  l" + Kn + ": u32,\n  h" + Kn + ": u32,\n";
        Members.push_back({PI.Offset, QualType()}), MemberNames.push_back(PI.Name);
        Ptr AP{"$b" + Kn + "$", "$b" + Kn + "$", E};
        AP.Arena = true;
        CurArenas.push_back(AP);
        Prologue += "  $b" + Kn + "$_base = vec2<u32>(koi_args.l" + Kn + ", koi_args.h" + Kn + ");\n";
        K.Params.push_back(PI);
        if (!Alloc) {
          PtrVars[P] = AP;
          Prologue += "  var v_" + PI.Name + ": u32 = koi_args.o" + Kn + ";\n";
          continue;
        }
        ParamInfo SI;
        SI.Name = PI.Name + ".state";
        SI.Kind = PBuffer;
        SI.WgslType = "atomic<u32>";
        SI.CType = "unsigned *";
        SI.Size = SI.Align = 4;
        SI.Offset = (unsigned)roundUp(4, End);
        End = SI.Offset + 4;
        SI.PtrExpr = PI.Name + ".state";
        SI.NoSig = true;
        std::string Ks = std::to_string(NBuf++);
        Fields += "  o" + Ks + ": u32,\n";
        Members.push_back({SI.Offset, QualType()}), MemberNames.push_back(SI.Name);
        Allocators[P] = {AP, "$b" + Ks + "$", "koi_args.o" + Ks};
        K.Params.push_back(SI);
        continue;
      } else if (T->isPointerType()) {
        QualType E = T->getPointeeType();
        if (E->isVoidType() || E->isIncompleteType() || E->isFunctionType()) {
          err(PL, What.substr(0, What.size() - 1) + " pointer parameters must point to a complete type (void * and "
                  "__arena__ parameters are arenas)");
          continue;
        }
        if (Stage == StageVertex && !E.isConstQualified())
          err(PL, "vertex shaders cannot write memory: declare the parameter as a pointer to const");
        PI.Kind = PBuffer;
        // Const binds read-only (var<storage, read>): an _Atomic element as
        // its plain type there, its loads plain loads (the runtime). Structs
        // holding atomics stay read_write, as WGSL has atomics only there.
        if (E.isConstQualified() && (E->isAtomicType() || !hasAtomic(E))) PI.Flags |= PFConst;
        if (PixPriv) PI.Flags |= PFPixelPrivate;
        PI.WgslType = isSmall(E) ? "u32" : type(E, PL); // bytes and halfwords live in 32-bit words
        if (!isSmall(E) && !isSmall(atomicValue(E))) requireShareable(E, PL, "buffer element", true);
        PI.CType = "void *";
        PI.Size = (unsigned)Ctx.getTypeSizeInChars(E).getQuantity();
        PI.Align = (unsigned)Ctx.getTypeAlignInChars(E).getQuantity();
        if (hasOwnAnnotation(P, NUniform)) {
          // A uniform buffer on WebGPU (var<uniform>, array<T, 1>): *p or
          // p[0]. Without uniform_buffer_standard_layout T must meet the
          // uniform rules; why it doesn't is recorded for the runtime.
          if (!E.isConstQualified()) err(PL, "__uniform__ parameters point to const (uniform buffers are read-only)");
          else if (isSmall(E)) err(PL, "__uniform__ parameters point to types of 4 bytes or more");
          else if (hasAtomic(E)) err(PL, "__uniform__ parameters cannot point to atomics");
          else if (Bound) err(PL, "__uniform__ parameters cannot have koiw_binding");
          PI.Flags |= PFUniform | PFConst;
          Layout Lay = layout(E, PL);
          std::string Why = uniformWhy(E, "'" + PI.Name + "'", PL);
          if (Why.empty() && roundUp(Lay.Align, Lay.Size) % 16)
            Why = "its type is " + std::to_string(roundUp(Lay.Align, Lay.Size)) + " bytes, not a multiple of 16";
          if (!Why.empty()) UniformParamWhy += "// koi uniform param " + PI.Name + ": " + Why + "\n";
        }
        if (Bound) { // its own binding, from the pointer to the end of the allocation
          std::string N = "b_" + PI.Name;
          bool RO = E.isConstQualified() || Stage == StageVertex;
          K.HandlesDecl += GB + "var<storage, " + (RO ? "read" : "read_write") + "> " + N + ": array<" + PI.WgslType +
                           ">;\n";
          PtrVars[P] = {N, N, E};
          BoundNames[P] = N;
          Prologue += "  var v_" + PI.Name + ": u32 = 0u;\n";
          K.Params.push_back(PI);
          continue;
        }
        PI.Offset = (unsigned)roundUp(4, End);
        End = PI.Offset + 4;
        std::string Kn = std::to_string(NBuf++);
        Fields += "  o" + Kn + ": u32,\n";
        Members.push_back({PI.Offset, QualType()}), MemberNames.push_back(PI.Name);
        PtrVars[P] = {"$b" + Kn + "$", "$b" + Kn + "$", E};
        Prologue += "  var v_" + PI.Name + ": u32 = koi_args.o" + Kn + ";\n";
      } else {
        PI.WgslType = type(T, PL);
        if (PI.WgslType == "bool") {
          err(PL, "_Bool parameters of kernels and shaders are not supported (use int)");
          continue;
        }
        requireShareable(T, PL, What.substr(0, What.size() - 1) + " parameter", false);
        Layout Lay = layout(T, PL);
        PI.CType = stubType(T, PL);
        PI.Size = (unsigned)Lay.Size;
        PI.Align = (unsigned)Lay.Align;
        if (Bound) { // var<uniform>; its bytes follow the argument block's
          std::string N = "u_" + PI.Name;
          K.HandlesDecl += GB + "var<uniform> " + N + ": " + PI.WgslType + ";\n";
          BoundNames[P] = N;
          if (AddrTaken.count(P))
            Prologue += "  var v_" + PI.Name + " = array<" + PI.WgslType + ", 1>(" + N + ");\n";
          else
            Prologue += "  var v_" + PI.Name + " = " + N + ";\n";
          BoundScalars.push_back(K.Params.size());
          K.Params.push_back(PI);
          continue;
        }
        PI.Offset = (unsigned)roundUp(Lay.Align, End);
        End = PI.Offset + Lay.Size;
        MaxA = std::max<uint64_t>(MaxA, Lay.Align);
        if (Lay.HasArray) K.Flags |= FlagNoImmediates;
        Fields += "  s_" + PI.Name + ": " + PI.WgslType + ",\n";
        Members.push_back({PI.Offset, isStruct(T) ? T : QualType()}), MemberNames.push_back(PI.Name);
        if (AddrTaken.count(P))
          Prologue += "  var v_" + PI.Name + " = array<" + PI.WgslType + ", 1>(koi_args.s_" + PI.Name + ");\n";
        else
          Prologue += "  var v_" + PI.Name + " = koi_args.s_" + PI.Name + ";\n";
      }
      K.Params.push_back(PI);
    }
    // Hidden parameters for the hook points it reaches (hooks.cpp).
    if (!FromFile) {
      std::vector<ParamInfo> HP;
      hookParams(Out, FD, End, NHandle, HP, K.Hooks);
      for (auto &P : HP) {
        if (P.Kind == PBuffer) { // a buffer slot: its words' element offset, its storage $bK$
          Fields += "  o" + std::to_string(NBuf++) + ": u32,\n";
          Members.push_back({P.Offset, QualType()}), MemberNames.push_back(P.Name);
        } else if (P.Kind == PScalar) {
          Fields += "  s_" + P.Name + ": " + P.WgslType + ",\n";
          Members.push_back({P.Offset, QualType()}), MemberNames.push_back(P.Name);
          MaxA = std::max<uint64_t>(MaxA, 16);
          K.Flags |= FlagNoImmediates;
        } else
          K.HandlesDecl += "@group(" + std::to_string(HGroup) + ") @binding(" + std::to_string(P.Offset) + ") var koi_h" +
                           std::to_string(P.Offset) + ": " + P.WgslType + ";\n";
        K.Params.push_back(P);
      }
    }
    // Struct parameters need a uniform buffer with storage layout (immediates,
    // uniform_buffer_standard_layout or a read-only storage buffer) only if
    // they break the uniform rules. The first reason is a comment in the
    // declaration, which KOI_DEBUG prints when the fallback is taken.
    std::string UniformWhy;
    for (size_t i = 0; i < Members.size() && UniformWhy.empty(); ++i) {
      QualType ST = Members[i].second;
      if (ST.isNull()) continue;
      std::string N = "argument '" + MemberNames[i] + "'";
      uint64_t Off = Members[i].first, A = uniformAlign(ST, L);
      UniformWhy = uniformWhy(ST, N, L);
      if (!UniformWhy.empty()) break;
      if (Off % A)
        UniformWhy = N + " is at offset " + std::to_string(Off) + " of the block, not a multiple of " + std::to_string(A);
      else if (i + 1 < Members.size() && Members[i + 1].first - Off < roundUp(16, layout(ST, L).Size))
        UniformWhy = N + " is followed by '" + MemberNames[i + 1] + "' " + std::to_string(Members[i + 1].first - Off) +
                     " bytes after its start (uniform buffers need " + std::to_string(roundUp(16, layout(ST, L).Size)) +
                     ")";
    }
    if (!UniformWhy.empty()) K.Flags |= FlagUniformStd;
    if (End)
      K.ArgsDecl = (UniformWhy.empty() ? "" : "// koi uniform: " + UniformWhy + "\n") + UniformParamWhy +
                   "struct CwArgs {\n" + Fields + "}\n";
    for (size_t I : BoundScalars) {
      ParamInfo &Q = K.Params[I];
      Q.Offset = (unsigned)roundUp(Q.Align, End);
      End = Q.Offset + Q.Size;
      MaxA = std::max<uint64_t>(MaxA, Q.Align);
    }
    if (End) K.ArgsSize = (unsigned)roundUp(16, roundUp(MaxA, End));
    // Explicit bindings (koiw_wgsl_file bodies, where every parameter has one)
    // are distinct. The body has no printf, so there is no print buffer.
    std::set<std::pair<unsigned, unsigned>> SeenB;
    for (auto &R : BoundParams)
      if (!SeenB.insert({R.G, R.B}).second)
        err(R.L, "binding " + std::to_string(R.B) + " of group " + std::to_string(R.G) +
                     " is used by another parameter");
    Lines B;
    if (FromFile) {
      std::string Helpers;
      if (wgslFile(FD, Helpers, B) && !Helpers.empty()) {
        std::string HN = "koi_wgsl_" + K.Name;
        Out.Items.push_back({HN, joinDeps(), Helpers, CurFlags, locStr(L)});
        CurDeps.insert(HN);
      }
    } else body(FD->getBody(), 1, B);
    if (Stage == StageCompute) {
      K.Body = Prologue + join(B);
    } else {
      QualType RQ = FD->getReturnType();
      std::string RT = RQ->isVoidType() ? "" : type(RQ, L);
      SP.Ret = RQ;
      if (Stage == StageVertex) {
        auto *RRT = RQ->getAs<RecordType>();
        bool Float4 = RRT && RRT->getDecl()->getName() == "koi_f32_4";
        if (!RRT || (vecInfo(RRT->getDecl()) && !Float4))
          err(L, "a vertex shader returns its output: a koi_f32_4 clip-space position, or a struct with a "
                 "koi_f32_4 field marked __position__");
        else K.IoSig = ioSig(RQ, Float4, L);
        K.IoType = RT;
      } else if (!RT.empty()) {
        auto *RRT = RQ->getAs<RecordType>();
        if (RRT && !vecInfo(RRT->getDecl())) {
          for (auto &X : ioFields(RQ, true, L))
            if (X.Attr.compare(0, 9, "@location") == 0) ++K.NTargets;
        } else if (!isScalarOrVector(RT) || RT == "bool" || isMatType(RQ)) {
          err(L, "a fragment shader returns a scalar or vector for color target 0, a struct with one field per "
                 "target, or void");
        } else K.NTargets = 1;
      }
      if (!RT.empty()) K.RetCType = stubType(RQ, L);
      SP.EntryFn = "fn koi_entry(" + InParam + ")" + (RT.empty() ? "" : " -> " + RT) + " {\n" + Prologue + join(B);
      if (!RT.empty() && !FromFile && !endsInReturn(FD->getBody())) SP.EntryFn += "  return " + RT + "();\n";
      SP.EntryFn += "}\n";
      Shaders[K.Name] = SP;
    }
    K.Deps = joinDeps();
    K.Flags |= CurFlags;
    if (K.NoCBody) K.Flags |= FlagWgslBody;
    FnBuiltins[CurFn] = CurBuiltins;
    K.HasWgsl = true;
    Out.Kernels.push_back(K);
  }

  // Built-ins used by FD and everything it calls.
  std::set<std::string> builtinsOf(const FunctionDecl *FD) {
    std::set<std::string> R;
    std::set<const FunctionDecl *> Seen;
    std::function<void(const FunctionDecl *)> Walk = [&](const FunctionDecl *F) {
      if (!Seen.insert(F).second) return;
      auto It = FnBuiltins.find(F);
      if (It != FnBuiltins.end()) R.insert(It->second.begin(), It->second.end());
      for (auto *C : CallGraph[F]) Walk(C);
    };
    Walk(FD->getCanonicalDecl());
    return R;
  }

  // Checks each entry point's built-ins against its stage and assembles the
  // shaders' entry points.
  // Whether FD may reach a barrier: it or a function it calls does, or it
  // calls a device function defined in another file.
  bool mayBarrier(const FunctionDecl *FD) {
    std::set<const FunctionDecl *> Seen;
    std::function<bool(const FunctionDecl *)> Walk = [&](const FunctionDecl *F) {
      if (!Seen.insert(F).second) return false;
      if (FnBarrier.count(F) || (F != FD->getCanonicalDecl() && !F->getDefinition())) return true;
      for (auto *C : CallGraph[F])
        if (Walk(C)) return true;
      return false;
    };
    return Walk(FD->getCanonicalDecl());
  }

  void finishEntries() {
    for (auto &K : Out.Kernels) {
      if (K.Stage == StageCompute && mayBarrier(K.FD)) K.Flags |= FlagBarrier;
      if (K.Stage == StageVertex) {
        std::set<const FunctionDecl *> Seen;
        std::function<bool(const FunctionDecl *)> Prints = [&](const FunctionDecl *F) {
          if (!Seen.insert(F).second) return false;
          if (FnPrint.count(F)) return true;
          for (auto *C : CallGraph[F])
            if (Prints(C)) return true;
          return false;
        };
        if (Prints(K.FD->getCanonicalDecl()))
          err(K.Loc, "vertex shader '" + K.Name + "' uses printf or assert, which vertex shaders cannot (WebGPU vertex "
                     "shaders cannot write to memory)");
      }
      std::set<std::string> Used = builtinsOf(K.FD);
      for (auto &B : Used)
        if (builtinStage(B) != K.Stage)
          err(K.Loc, "'" + builtinCName(B) + "' is only available in " + stageName(builtinStage(B)) + ", but " +
                         (K.Stage == StageCompute ? "kernel '" : "shader '") + K.Name + "' uses it");
      if (K.Stage == StageCompute) continue;
      ShaderParts &SP = Shaders[K.Name];
      std::string M;
      if (K.Stage == StageVertex) {
        bool Struct = !SP.Ret.isNull() && SP.Ret->getAs<RecordType>() &&
                      !vecInfo(SP.Ret->getAs<RecordType>()->getDecl());
        std::string Ret = "@builtin(position) vec4<f32>", Make = "  return koi_entry();\n";
        if (Struct) {
          std::vector<IoField> F = ioFields(SP.Ret, false, K.Loc);
          M += "struct CwOut {\n";
          for (size_t i = 0; i < F.size(); ++i) M += "  " + F[i].Attr + " o" + std::to_string(i) + ": " + F[i].Type + ",\n";
          M += "}\n";
          Ret = "CwOut";
          Make = "  let r = koi_entry();\n  return CwOut(";
          for (size_t i = 0; i < F.size(); ++i) Make += (i ? ", r." : "r.") + F[i].Member;
          Make += ");\n";
        }
        M += "@vertex\nfn koi_main(@builtin(vertex_index) koi_vi: u32, @builtin(instance_index) koi_ii: u32" +
             SP.AttrIO + ") -> " + Ret + " {\n" +
             "  koi_vertex_index = koi_vi; koi_instance_index = koi_ii;\n"
             "  koi_num_workgroups = vec3<u32>(koi_vi >> 31u);\n" + // opaque zero (koi__opaque)
             SP.AttrAssign + Make + "}\n";
      } else {
        bool InStruct = !SP.In.isNull() && SP.In->getAs<RecordType>() && !vecInfo(SP.In->getAs<RecordType>()->getDecl());
        std::string Params, Pre, Arg;
        if (InStruct) {
          std::vector<IoField> F = ioFields(SP.In, false, K.Loc);
          M += "struct CwIn {\n";
          for (size_t i = 0; i < F.size(); ++i) M += "  " + F[i].Attr + " i" + std::to_string(i) + ": " + F[i].Type + ",\n";
          M += "}\n";
          Params = "koi_in: CwIn";
          Arg = type(SP.In, K.Loc) + "(";
          for (size_t i = 0; i < F.size(); ++i) {
            Arg += (i ? ", koi_in.i" : "koi_in.i") + std::to_string(i);
            if (F[i].Position) Pre += "  koi_frag_coord = koi_in.i" + std::to_string(i) + ";\n";
          }
          Arg += ")";
        } else if (!SP.In.isNull()) {
          Params = "@builtin(position) koi_in: vec4<f32>";
          Pre = "  koi_frag_coord = koi_in;\n";
          Arg = "koi_in";
        } else {
          Params = "@builtin(position) koi_fc: vec4<f32>";
          Pre = "  koi_frag_coord = koi_fc;\n";
        }
        Params += ", @builtin(front_facing) koi_ff: bool";
        Pre += "  koi_front_facing = koi_ff;\n";
        if (Used.count("koi_sample_index")) {
          Params += ", @builtin(sample_index) koi_si: u32";
          Pre += "  koi_sample_index = koi_si;\n";
        }
        if (Used.count("koi_sample_mask")) {
          Params += ", @builtin(sample_mask) koi_sm: u32";
          Pre += "  koi_sample_mask = koi_sm;\n";
        }
        Pre += "  koi_num_workgroups = vec3<u32>(select(0u, 1u, koi_frag_coord.x < 0.0f));\n"; // opaque zero
        std::string Ret, Make = "  koi_entry(" + Arg + ");\n";
        auto *RRT = SP.Ret.isNull() ? nullptr : SP.Ret->getAs<RecordType>();
        if (RRT && !vecInfo(RRT->getDecl())) {
          std::vector<IoField> F = ioFields(SP.Ret, true, K.Loc);
          M += "struct CwOut {\n";
          for (size_t i = 0; i < F.size(); ++i) M += "  " + F[i].Attr + " o" + std::to_string(i) + ": " + F[i].Type + ",\n";
          M += "}\n";
          Ret = " -> CwOut";
          Make = "  let r = koi_entry(" + Arg + ");\n  return CwOut(";
          for (size_t i = 0; i < F.size(); ++i) Make += (i ? ", r." : "r.") + F[i].Member;
          Make += ");\n";
        } else if (!SP.Ret.isNull() && !SP.Ret->isVoidType()) {
          Ret = " -> @location(0) " + type(SP.Ret, K.Loc);
          Make = "  return koi_entry(" + Arg + ");\n";
        }
        M += "@fragment\nfn koi_main(" + Params + ")" + Ret + " {\n" + Pre + Make + "}\n";
      }
      K.Body = SP.Privates + SP.EntryFn + M;
    }
  }

  // WGSL forbids recursion; find cycles in this file's device call graph.
  void checkRecursion() {
    std::map<const FunctionDecl *, int> State;
    std::function<void(const FunctionDecl *)> Dfs = [&](const FunctionDecl *F) {
      State[F] = 1;
      for (auto *C : CallGraph[F]) {
        if (State[C] == 1) // each cycle is reported once, at the function closing it
          err(C->getLocation(), "recursion is not supported in device code ('" + C->getName().str() + "')");
        else if (State[C] == 0)
          Dfs(C);
      }
      State[F] = 2;
    };
    for (auto &Entry : CallGraph)
      if (State[Entry.first] == 0) Dfs(Entry.first);
  }

  // ---- validation
  // Builds the module the runtime would build for kernel K (each pointer
  // parameter in its own binding, arguments in a uniform buffer). Returns ""
  // if K uses device functions from other files.
  std::string kernelModule(const KernelInfo &K) {
    std::map<std::string, const Item *> ByName;
    for (auto &S : Out.Structs) ByName[S.first] = &S.second;
    for (auto &I : Out.Items) ByName[I.Name] = &I;
    std::vector<const Item *> Set;
    std::set<std::string> Seen;
    bool Complete = true;
    unsigned Flags = K.Flags;
    std::function<void(const std::string &)> Add = [&](const std::string &Deps) {
      size_t P = 0;
      while (P < Deps.size()) {
        size_t E = Deps.find(',', P);
        if (E == std::string::npos) E = Deps.size();
        std::string N = Deps.substr(P, E - P);
        P = E + 1;
        if (N.empty() || !Seen.insert(N).second) continue;
        auto It = ByName.find(N);
        if (It == ByName.end()) {
          Complete = false;
          continue;
        }
        Set.push_back(It->second);
        Flags |= It->second->Flags;
        Add(It->second->Deps);
      }
    };
    Add(K.Deps);
    if (!Complete) return "";
    std::string M = (Flags & FlagF16) ? "enable f16;\n" : "";
    if (Flags & FlagSubgroups) M += SubgroupsEnable;
    M += Prelude;
    if (Flags & FlagSubgroups) M += SubgroupsVars;
    for (auto *I : Set)
      if (!(I->Flags & FlagTemplate)) M += I->Wgsl + "\n";
    // As the runtime binds them: const pointers read-only (atomics there as
    // their plain type, loaded plainly), __uniform__ ones as uniforms.
    unsigned NB = 0;
    std::string G = K.Stage == StageFragment ? "2" : "0";
    std::set<unsigned> Plain;
    for (auto &P : K.Params)
      if (P.Kind == PBuffer) {
        std::string B = "@group(" + G + ") @binding(" + std::to_string(NB) + ") ", N = "koi_b" + std::to_string(NB);
        bool RO = K.Stage == StageVertex || (P.Flags & PFConst);
        if (P.Flags & PFUniform) M += B + "var<uniform> " + N + ": array<" + P.WgslType + ", 1>;\n";
        else if (RO && P.WgslType.compare(0, 7, "atomic<") == 0) {
          M += B + "var<storage, read> " + N + ": array<" + P.WgslType.substr(7, P.WgslType.size() - 8) + ">;\n";
          Plain.insert(NB);
        } else
          M += B + "var<storage, " + (RO ? "read" : "read_write") + "> " + N + ": array<" + P.WgslType + ">;\n";
        if (P.Flags & PFArena) M += "var<private> " + N + "_base: vec2<u32>;\n";
        ++NB;
      }
    if (!K.ArgsDecl.empty())
      M += K.ArgsDecl + "@group(" + G + ") @binding(" + std::to_string(NB) + ") var<uniform> koi_args: CwArgs;\n";
    M += K.HandlesDecl;
    if (Flags & FlagPrint) M += printDecl(G);
    if (K.Stage != StageCompute) {
      M += "\n" + K.Body;
    } else {
      M += "\n@compute @workgroup_size(" + std::to_string(K.Wg[0]) + ", " + std::to_string(K.Wg[1]) + ", " +
           std::to_string(K.Wg[2]) +
           ")\n"
           "fn koi_main(@builtin(global_invocation_id) gid: vec3<u32>,\n"
           "           @builtin(local_invocation_id) lid: vec3<u32>,\n"
           "           @builtin(workgroup_id) wid: vec3<u32>,\n"
           "           @builtin(num_workgroups) nwg: vec3<u32>,\n"
           "           @builtin(local_invocation_index) lidx: u32" +
           std::string((Flags & FlagSubgroups) ? SubgroupsParams : "") +
           ") {\n"
           "  koi_global_id = gid; koi_local_id = lid; koi_workgroup_id = wid;\n"
           "  koi_num_workgroups = nwg; koi_local_index = lidx;\n"
           "  let koi_workgroup_id = wid; let koi_num_workgroups = nwg;\n" + // uniform, as privates are not
           std::string((Flags & FlagSubgroups) ? SubgroupsSet : "");
      M += K.Body + "}\n";
    }
    std::set<std::string> Done;
    std::string Insts, B = expandTemplates(M, ByName, Done, Insts, 0) + Insts;
    M.clear();
    for (size_t i = 0; i < B.size(); ++i) {
      if (B.compare(i, 2, "$b") == 0) {
        size_t E = B.find('$', i + 2);
        if (E != std::string::npos) {
          std::string Idx = B.substr(i + 2, E - i - 2);
          if (!Idx.empty() && Idx.find_first_not_of("0123456789") == std::string::npos &&
              Plain.count((unsigned)std::stoul(Idx)) && M.size() >= 12 && M.compare(M.size() - 12, 12, "atomicLoad(&") == 0)
            M.replace(M.size() - 12, 12, "(");
          M += "koi_b" + Idx;
          i = E;
          continue;
        }
      }
      M += B[i];
    }
    return M;
  }

  // Template instantiation, as the runtime does it (see KOI__TEMPLATE in
  // koi.h).
  static bool targLocal(const std::string &A, std::string &Ty, std::string &Ex) {
    if (A.compare(0, 2, "F:") != 0) return false;
    size_t C = A.find(':', 2);
    if (C == std::string::npos) return false;
    Ty = A.substr(2, C - 2);
    Ex = A.substr(C + 1);
    return true;
  }
  static std::string instanceName(const std::string &N, const std::vector<std::string> &A) {
    uint32_t H = 2166136261u;
    for (size_t i = 0; i < A.size(); ++i) {
      std::string Ty, Ex, Kind = targLocal(A[i], Ty, Ex) ? "F:" + Ty : A[i];
      if (i) H = (H ^ '|') * 16777619u;
      for (unsigned char C : Kind) H = (H ^ C) * 16777619u;
    }
    char Buf[16];
    snprintf(Buf, sizeof Buf, "_%08x", H);
    return N + Buf;
  }
  std::string expandTemplates(const std::string &T, const std::map<std::string, const Item *> &ByName,
                              std::set<std::string> &Done, std::string &Insts, int Depth) {
    std::string R, Pend;
    size_t P = 0;
    while (Depth < 64) {
      size_t D = T.find("$call{", P);
      if (D == std::string::npos) break;
      size_t E = T.find("}$", D);
      if (E == std::string::npos) break;
      R += T.substr(P, D - P);
      std::vector<std::string> F;
      for (size_t Q = D + 6;;) {
        size_t Bar = T.find('|', Q);
        if (Bar == std::string::npos || Bar > E) Bar = E;
        F.push_back(T.substr(Q, Bar - Q));
        if (Bar == E) break;
        Q = Bar + 1;
      }
      P = E + 2;
      if (F.size() < 2) continue;
      std::vector<std::string> A(F.begin() + 2, F.end());
      std::string IN = instanceName(F[0], A), Locals;
      R += IN + "(";
      for (auto &X : A) {
        std::string Ty, Ex;
        if (targLocal(X, Ty, Ex)) Locals += (Locals.empty() ? "&(" : ", &(") + Ex + ")";
      }
      R += Locals + (!Locals.empty() && F[1] == "1" ? ", " : "");
      auto It = ByName.find(F[0]);
      if (It == ByName.end() || !Done.insert(IN).second) continue;
      // Instantiate.
      const std::string &W = It->second->Wgsl;
      std::string I;
      for (size_t i = 0; i < W.size(); ++i) {
        if (W.compare(i, 4, "$fn{") == 0 && i + 7 <= W.size() && W.compare(i + 5, 2, "}$") == 0) {
          std::string Ps;
          for (size_t k = 0; k < A.size(); ++k) {
            std::string Ty, Ex;
            if (targLocal(A[k], Ty, Ex))
              Ps += (Ps.empty() ? "" : ", ") + ("pk_" + std::to_string(k)) + ": ptr<function, " + Ty + ">";
          }
          I += IN + "(" + Ps + (!Ps.empty() && W[i + 4] == '1' ? ", " : "");
          i += 6;
          continue;
        }
        if (W[i] == '$' && i + 2 < W.size() && (W[i + 1] == 'p' || W[i + 1] == 'a') && isdigit(W[i + 2])) {
          size_t End = W.find('$', i + 1);
          unsigned k = std::stoul(W.substr(i + 2));
          if (End != std::string::npos && k < A.size()) {
            std::string Ty, Ex;
            if (!targLocal(A[k], Ty, Ex)) I += A[k];
            else if (W[i + 1] == 'p') I += "(*pk_" + std::to_string(k) + ")";
            else I += "F:" + Ty + ":(*pk_" + std::to_string(k) + ")";
            i = End;
            continue;
          }
        }
        I += W[i];
      }
      Pend += expandTemplates(I, ByName, Done, Pend, Depth + 1) + "\n";
    }
    Insts += Pend;
    return R + T.substr(P);
  }

  // Tint names WGSL identifiers; show the C names instead.
  static std::string demangle(const std::string &M, const KernelInfo &K) {
    static const std::regex Fn("'f_(\\w+?)(_t[0-9a-f]{8})?'"), Var("'[pvwc]_(\\w+?)(_t[0-9a-f]{8})?'"),
        St("'S_(\\w+)_[0-9a-f]{8}'"),
        Bi("'koi_(global_id|local_id|workgroup_id|num_workgroups|local_index|vertex_index|instance_index|frag_coord|"
           "front_facing|sample_index|sample_mask)'"),
        Buf("'koi_b([0-9]+)'"), HA("'koi_([ha])([0-9]+)'");
    std::string R = std::regex_replace(M, Fn, "'$1'");
    R = std::regex_replace(R, Var, "'$1'");
    R = std::regex_replace(R, St, "'$1'");
    R = std::regex_replace(R, Bi, "'koi_$1'");
    std::smatch Mt;
    std::string Out;
    while (std::regex_search(R, Mt, Buf)) {
      unsigned N = std::stoul(Mt[1]), I = 0;
      std::string Name = Mt[0];
      for (auto &P : K.Params)
        if (P.Kind == PBuffer && I++ == N) Name = "'" + P.Name + "'";
      Out += Mt.prefix().str() + Name;
      R = Mt.suffix();
    }
    R = Out + R;
    Out.clear();
    while (std::regex_search(R, Mt, HA)) {
      bool H = Mt[1] == "h";
      unsigned N = std::stoul(Mt[2]);
      std::string Name = Mt[0];
      for (auto &P : K.Params)
        if ((H ? P.isHandle() : (P.Kind == PVertex || P.Kind == PInstance)) && P.Offset == N) Name = "'" + P.Name + "'";
      Out += Mt.prefix().str() + Name;
      R = Mt.suffix();
    }
    return Out + R;
  }

  void validateKernels() {
    if (!Validator) return;
    std::set<std::pair<unsigned, std::string>> Reported;
    for (auto &K : Out.Kernels) {
      std::string M = kernelModule(K);
      if (M.empty()) continue;
      std::vector<WgslDiag> Ds;
      if (Validator(M, Ds)) continue;
      std::vector<std::string> Ls;
      for (size_t P = 0; P <= M.size();) {
        size_t E = M.find('\n', P);
        if (E == std::string::npos) E = M.size();
        Ls.push_back(M.substr(P, E - P));
        P = E + 1;
      }
      bool LastShown = false;
      for (auto &D : Ds) {
        SourceLocation Loc = K.Loc;
        std::string Msg = "WGSL: " + demangle(D.Msg, K);
        if (D.Line >= 1 && D.Line <= Ls.size()) {
          const std::string &Text = Ls[D.Line - 1];
          size_t C = Text.rfind(" // ");
          auto It = C == std::string::npos ? Marks.end() : Marks.find(Text.substr(C + 4));
          if (It != Marks.end()) Loc = It->second;
          else {
            size_t B = Text.find_first_not_of(' ');
            Msg += " (in generated code: " + (B == std::string::npos ? Text : Text.substr(B)) + ")";
          }
        }
        if (D.Error) {
          LastShown = Reported.insert({Loc.getRawEncoding(), Msg}).second;
          if (LastShown) err(Loc, Msg);
        } else if (LastShown) {
          note(Loc, Msg);
        }
      }
    }
  }
};

} // namespace

// T is a device pointer: koi_dptr(U), which the device pass spells
// U __attribute__((noderef)) *.
bool isDptr(QualType T) {
  if (T.isNull()) return false;
  auto *PT = T->getAs<PointerType>();
  return PT && PT->getPointeeType()->hasAttr(attr::NoDeref);
}

namespace {

// Host code must not call device-only functions or kernels, or use built-ins.
// In host-only functions (Dptr), it must not dereference device pointers or
// convert them to host pointers implicitly, and must pass device pointers to
// kernels' and shaders' pointer parameters (M20).
class HostChecker : public RecursiveASTVisitor<HostChecker> {
public:
  Emitter &E;
  bool Dptr = false;
  std::set<const Expr *> Exempt; // &d[i] and &d->f compute addresses; stub arguments
  explicit HostChecker(Emitter &E) : E(E) {}
  static std::string typeStr(QualType T) {
    if (isDptr(T)) return "koi_dptr(" + T.getCanonicalType()->getPointeeType().getAsString() + ")";
    return T.getAsString();
  }
  void derefErr(SourceLocation L, QualType T) {
    E.err(L, "cannot dereference device pointer of type '" + typeStr(T) +
                 "' in host code; copy the data with koi_memcpy");
  }
  // sizeof, _Alignof and __typeof__ don't evaluate their operand.
  bool TraverseUnaryExprOrTypeTraitExpr(UnaryExprOrTypeTraitExpr *) { return true; }
  bool VisitUnaryOperator(UnaryOperator *U) {
    if (!Dptr) return true;
    if (U->getOpcode() == UO_AddrOf) Exempt.insert(U->getSubExpr()->IgnoreParens());
    else if (U->getOpcode() == UO_Deref && isDptr(U->getSubExpr()->getType()) && !Exempt.count(U))
      derefErr(U->getOperatorLoc(), U->getSubExpr()->getType());
    return true;
  }
  bool VisitArraySubscriptExpr(ArraySubscriptExpr *A) {
    if (Dptr && isDptr(A->getBase()->getType()) && !Exempt.count(A))
      derefErr(A->getExprLoc(), A->getBase()->getType());
    return true;
  }
  bool VisitMemberExpr(MemberExpr *M) {
    if (Dptr && M->isArrow() && isDptr(M->getBase()->getType()) && !Exempt.count(M))
      derefErr(M->getOperatorLoc(), M->getBase()->getType());
    return true;
  }
  // A device pointer stored where a host pointer goes: an initializer,
  // assignment, return value, argument or initializer-list element. The
  // noderef attribute is type sugar, so pointers to the same type convert
  // without a cast node: check the destination type instead.
  const FunctionDecl *Fn = nullptr;
  void checkStore(const Expr *Src, QualType To) {
    if (!Dptr || !Src || Exempt.count(Src)) return;
    const Expr *In = Src->IgnoreParenImpCasts();
    if (isDptr(In->getType()) && To->isPointerType() && !isDptr(To))
      E.err(Src->getExprLoc(), "device pointer of type '" + typeStr(In->getType()) + "' stored as host pointer type '" +
                                   typeStr(To) + "'; host code cannot use it (cast explicitly if this is intended)");
  }
  bool TraverseFunctionDecl(FunctionDecl *FD) {
    const FunctionDecl *Saved = Fn;
    Fn = FD;
    bool R = RecursiveASTVisitor::TraverseFunctionDecl(FD);
    Fn = Saved;
    return R;
  }
  bool VisitVarDecl(VarDecl *VD) {
    if (const Expr *I = VD->getInit(); I && !isa<InitListExpr>(I)) checkStore(I, VD->getType());
    return true;
  }
  bool VisitBinaryOperator(BinaryOperator *B) {
    if (B->getOpcode() == BO_Assign) checkStore(B->getRHS(), B->getLHS()->getType());
    return true;
  }
  bool VisitReturnStmt(ReturnStmt *R) {
    if (Fn && R->getRetValue()) checkStore(R->getRetValue(), Fn->getReturnType());
    return true;
  }
  std::set<const InitListExpr *> SeenLists;
  bool VisitInitListExpr(InitListExpr *L) {
    if (!L->isSemanticForm() && L->getSemanticForm()) L = L->getSemanticForm();
    if (!SeenLists.insert(L).second) return true;
    QualType T = L->getType();
    if (auto *RT = T->getAs<RecordType>()) {
      unsigned i = 0;
      for (const FieldDecl *F : RT->getDecl()->fields()) {
        if (i >= L->getNumInits()) break;
        if (RT->getDecl()->isUnion() && L->getInitializedFieldInUnion() != F) continue;
        checkStore(L->getInit(i++), F->getType());
      }
    } else if (const ArrayType *AT = E.Ctx.getAsArrayType(T)) {
      for (unsigned i = 0; i < L->getNumInits(); ++i) checkStore(L->getInit(i), AT->getElementType());
    }
    return true;
  }
  void checkArgs(CallExpr *C) {
    QualType CT = C->getCallee()->getType();
    if (auto *PT = CT->getAs<PointerType>()) CT = PT->getPointeeType();
    auto *FP = CT->getAs<FunctionProtoType>();
    if (!FP) return;
    for (unsigned i = 0; i < C->getNumArgs() && i < FP->getNumParams(); ++i) checkStore(C->getArg(i), FP->getParamType(i));
  }
  void checkStubCall(CallExpr *C, const FunctionDecl *FD) {
    StringRef Name = FD->getName().drop_front(sizeof "__koi_stub_" - 1);
    for (unsigned i = 0; i < C->getNumArgs() && i < FD->getNumParams(); ++i) {
      const Expr *A = C->getArg(i);
      Exempt.insert(A);
      QualType PT = FD->getParamDecl(i)->getType();
      if (!PT->isPointerType() || isHandleType(PT)) continue;
      if (auto *DR = dyn_cast<DeclRefExpr>(A->IgnoreParenImpCasts()); DR && DR->getDecl()->getName() == "koi_vout_")
        continue; // koiw_draw's vertex output
      const Expr *In = A->IgnoreParenImpCasts();
      if (isDptr(In->getType()) || A->isNullPointerConstant(E.Ctx, Expr::NPC_ValueDependentIsNotNull)) continue;
      E.err(A->getExprLoc(), "argument " + std::to_string(i + 1) + " of '" + Name.str() + "' is a host pointer ('" +
                                 typeStr(In->getType()) + "'); kernels and shaders take device pointers (koi_dptr)");
    }
  }
  void checkMalloc(CallExpr *C) {
    if (C->getNumArgs() < 1) return;
    const Expr *A = C->getArg(0)->IgnoreParenCasts();
    auto *PT = A->getType()->getAs<PointerType>();
    if (!PT || !isDptr(PT->getPointeeType()))
      E.err(C->getArg(0)->getExprLoc(), "koi_malloc stores a device pointer: pass the address of a koi_dptr, not '" +
                                            typeStr(A->getType()) + "'");
  }
  bool VisitCallExpr(CallExpr *C) {
    if (Dptr) {
      auto *FD = C->getDirectCallee();
      if (FD && FD->getName().starts_with("__koi_stub_")) checkStubCall(C, FD);
      else {
        if (FD && FD->getName() == "koi_malloc") checkMalloc(C);
        checkArgs(C);
      }
    }
    if (auto *FD = C->getDirectCallee()) {
      Kind K = kindOf(FD);
      if (K == KCompute)
        E.err(C->getExprLoc(), "kernels cannot be called directly; use koi_launch(kernel, groups, ...)");
      else if (isShader(K))
        E.err(C->getExprLoc(), "shaders cannot be called directly; draw them with koiw_draw");
      else if (!onHost(K))
        E.err(C->getExprLoc(), "cannot call __device__ function '" + FD->getName().str() + "' from host code");
    }
    return true;
  }
  // __typeof__(vs (args)) in koiw_draw names the vertex shader's output type
  // without calling it.
  bool TraverseTypeOfExprTypeLoc(TypeOfExprTypeLoc) { return true; }
  bool TraverseTypeOfExprType(TypeOfExprType *) { return true; }
  bool VisitDeclRefExpr(DeclRefExpr *D) {
    if (builtinVars().count(D->getDecl()->getName().str()))
      E.err(D->getLocation(), "device built-ins (koi_global_id etc.) cannot be used in host code");
    if (auto *VD = dyn_cast<VarDecl>(D->getDecl()); VD && hasAnnotation(VD, NWorkgroup))
      E.err(D->getLocation(), "__workgroup__ variables cannot be used in host code");
    return true;
  }
};

// Infers facts about texture and sampler parameters from the texture
// functions applied to them:
//   - storage textures: their access (PFRead, PFWrite) from loads and stores;
//   - samplers used with a depth texture: PFNonFiltering, since WebGPU
//     doesn't let a depth texture pair with a filtering sampler;
//   - float textures sampled with another (filtering) sampler: PFFiltered,
//     so they bind as filterable float. Other float textures bind as
//     unfilterable float, which also takes formats such as r32float.
// A parameter passed to another device function's parameter shares its
// facts, since WGSL needs the types to match.
class HandlePass : public RecursiveASTVisitor<HandlePass> {
public:
  std::map<const ParmVarDecl *, const ParmVarDecl *> Parent;
  std::map<const ParmVarDecl *, unsigned> Bits;
  std::vector<std::pair<const ParmVarDecl *, const ParmVarDecl *>> Pairs; // (texture, sampler) sampled together
  const ParmVarDecl *find(const ParmVarDecl *P) {
    while (true) {
      auto It = Parent.find(P);
      if (It == Parent.end() || It->second == P) return P;
      P = It->second;
    }
  }
  static const ParmVarDecl *handleParam(const Expr *E, const HandleInfo **H = nullptr) {
    auto *DR = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
    auto *P = DR ? dyn_cast<ParmVarDecl>(DR->getDecl()) : nullptr;
    const HandleInfo *I = P ? declHandle(P) : nullptr;
    if (H) *H = I;
    return I && I->Kind ? P : nullptr;
  }
  bool VisitCallExpr(CallExpr *C) {
    const FunctionDecl *FD = C->getDirectCallee();
    if (!FD) return true;
    StringRef N = FD->getName();
    if (N.starts_with("koi_") && N.contains("texture") && C->getNumArgs() > 0) {
      const HandleInfo *H = nullptr;
      if (const ParmVarDecl *P = handleParam(C->getArg(0), &H)) {
        Parent.emplace(P, P);
        if (H->Kind == PStorageTexture) {
          if (N.ends_with("_load")) Bits[P] |= PFRead;
          if (N.ends_with("_store")) Bits[P] |= PFWrite;
        }
        const HandleInfo *HS = nullptr;
        if (C->getNumArgs() > 1)
          if (const ParmVarDecl *S = handleParam(C->getArg(1), &HS); S && HS->Kind == PSampler) {
            Parent.emplace(S, S);
            Pairs.push_back({P, S});
          }
      }
      return true;
    }
    const FunctionDecl *Def = FD->getDefinition() ? FD->getDefinition() : FD;
    for (unsigned i = 0; i < C->getNumArgs() && i < Def->getNumParams(); ++i)
      if (const ParmVarDecl *A = handleParam(C->getArg(i))) {
        const ParmVarDecl *Q = Def->getParamDecl(i);
        Parent.emplace(A, A);
        Parent.emplace(Q, Q);
        const ParmVarDecl *RA = find(A), *RQ = find(Q);
        if (RA != RQ) Parent[RA] = RQ;
      }
    return true;
  }
  std::map<const ParmVarDecl *, unsigned> result() {
    std::map<const ParmVarDecl *, unsigned> G, R;
    for (auto &B : Bits) G[find(B.first)] |= B.second;
    for (auto &[T, S] : Pairs)
      if (const HandleInfo *H = declHandle(T); H && H->Kind == PTexture && H->Sample == 4) G[find(S)] |= PFNonFiltering;
    for (auto &[T, S] : Pairs) {
      const HandleInfo *H = declHandle(T), *HS = declHandle(S);
      bool Filtering = !(HS->Flags & (PFComparison | PFNonFiltering)) && !(G[find(S)] & PFNonFiltering);
      if (H && H->Kind == PTexture && H->Sample == 1 && Filtering) G[find(T)] |= PFFiltered;
    }
    for (auto &P : Parent) R[P.first] = G[find(P.first)];
    return R;
  }
};

// Finds koiw_draw expansions (KOI__DRAW in koi.h): a statement expression
// calling __koi_stub_<vertex> and then __koi_stub_<fragment>(koi_vout_, ...).
// What device code's types fix about the target, beyond pointers stored in
// memory (Emitter::ptr64): the width of long and the sign of char, in
// declarations and casts, and pointers in structs (TuOutput::Asserts).
class TargetFacts : public RecursiveASTVisitor<TargetFacts> {
  ASTContext &Ctx;
  TuOutput &T;
  std::set<const RecordDecl *> Done;

public:
  TargetFacts(ASTContext &C, TuOutput &T) : Ctx(C), T(T) {}
  void type(QualType QT) {
    if (QT.isNull() || QT->isDependentType()) return;
    QualType C = QT.getCanonicalType();
    while (const ArrayType *AT = Ctx.getAsArrayType(C)) C = AT->getElementType().getCanonicalType();
    if (auto *BT = C->getAs<BuiltinType>()) {
      std::string N = std::to_string(Ctx.getTypeSizeInChars(C).getQuantity());
      switch (BT->getKind()) {
      case BuiltinType::Long: case BuiltinType::ULong:
        T.Asserts["sizeof(long) == " + N] = "long is " + N + " bytes";
        break;
      case BuiltinType::Char_S: T.Asserts["(char)-1 < 0"] = "char is signed"; break;
      case BuiltinType::Char_U: T.Asserts["(char)-1 > 0"] = "char is unsigned"; break;
      default: break;
      }
    } else if (auto *RT = C->getAs<RecordType>()) {
      const RecordDecl *RD = RT->getDecl()->getDefinition();
      if (!RD || !Done.insert(RD).second) return;
      for (const FieldDecl *F : RD->fields()) {
        QualType FT = F->getType().getCanonicalType();
        while (const ArrayType *AT = Ctx.getAsArrayType(FT)) FT = AT->getElementType().getCanonicalType();
        if (FT->isPointerType()) {
          bool W = Ctx.getTypeSize(FT) == 64;
          T.Asserts[W ? "sizeof(void *) == 8" : "sizeof(void *) == 4"] = W ? "pointers are 8 bytes" : "pointers are 4 bytes";
        } else type(FT);
      }
    }
  }
  bool VisitValueDecl(ValueDecl *D) {
    if (auto *FD = dyn_cast<FunctionDecl>(D)) type(FD->getReturnType());
    else type(D->getType());
    return true;
  }
  bool VisitExplicitCastExpr(ExplicitCastExpr *E) {
    type(E->getTypeAsWritten());
    return true;
  }
};

class DrawFinder : public RecursiveASTVisitor<DrawFinder> {
  Emitter &Em;

public:
  std::vector<std::array<std::string, 3>> Draws;
  explicit DrawFinder(Emitter &E) : Em(E) {}
  bool VisitStmtExpr(StmtExpr *SE) {
    std::string Vs;
    for (Stmt *S : SE->getSubStmt()->body()) {
      auto *C = dyn_cast<CallExpr>(S);
      auto *FD = C ? C->getDirectCallee() : nullptr;
      if (!FD || !FD->getName().starts_with("__koi_stub_")) continue;
      std::string N = FD->getName().drop_front(sizeof "__koi_stub_" - 1).str();
      auto *A0 = C->getNumArgs() ? dyn_cast<DeclRefExpr>(C->getArg(0)->IgnoreParenImpCasts()) : nullptr;
      if (A0 && A0->getDecl()->getName() == "koi_vout_" && !Vs.empty())
        Draws.push_back({Vs, N, Em.locStr(SE->getBeginLoc())});
      else Vs = N;
    }
    return true;
  }
};

// Notes whether the source tests a __KOI_BACKEND_*__ macro: if it doesn't,
// every backend sees the same code and one parse serves them all.
class BackendTests : public PPCallbacks {
  bool &Seen;
  void check(const Token &T) {
    if (auto *II = T.getIdentifierInfo(); II && II->getName().starts_with("__KOI_BACKEND_")) Seen = true;
  }

public:
  explicit BackendTests(bool &S) : Seen(S) {}
  void Ifdef(SourceLocation, const Token &T, const MacroDefinition &) override { check(T); }
  void Ifndef(SourceLocation, const Token &T, const MacroDefinition &) override { check(T); }
  void Elifdef(SourceLocation, const Token &T, const MacroDefinition &) override { check(T); }
  void Elifdef(SourceLocation, SourceRange, SourceLocation) override {}
  void Elifndef(SourceLocation, const Token &T, const MacroDefinition &) override { check(T); }
  void Elifndef(SourceLocation, SourceRange, SourceLocation) override {}
  void Defined(const Token &T, const MacroDefinition &, SourceRange) override { check(T); }
  void MacroExpands(const Token &T, const MacroDefinition &, SourceRange, const MacroArgs *) override { check(T); }
};

// An emitter for an address-model backend (emitGlsl, emitMsl).
using BackendEmitter = void (*)(ASTContext &, DiagnosticsEngine &, TuOutput &, bool Strict, bool Generic);

// Runs a backend's emitter over a fresh parse of the file (with
// __KOI_BACKEND_VULKAN__ or __KOI_BACKEND_METAL__ defined in place of the
// first backend's macro).
class BackendAction : public ASTFrontendAction {
  TuOutput &T;
  bool Strict, Generic;
  BackendEmitter Emit;
  struct C : ASTConsumer {
    CompilerInstance &CI;
    TuOutput &T;
    bool Strict, Generic;
    BackendEmitter Emit;
    C(CompilerInstance &CI, TuOutput &T, bool S, bool G, BackendEmitter E)
        : CI(CI), T(T), Strict(S), Generic(G), Emit(E) {}
    void HandleTranslationUnit(ASTContext &Ctx) override {
      if (!CI.getDiagnostics().hasErrorOccurred()) Emit(Ctx, CI.getDiagnostics(), T, Strict, Generic);
    }
  };

public:
  BackendAction(TuOutput &T, bool S, bool G, BackendEmitter E) : T(T), Strict(S), Generic(G), Emit(E) {}
  std::unique_ptr<ASTConsumer> CreateASTConsumer(CompilerInstance &CI, StringRef) override {
    return std::make_unique<C>(CI, T, Strict, Generic, Emit);
  }
};

class Consumer : public ASTConsumer {
  CompilerInstance &CI;
  std::string OutPath;
  // Device backends, the parsed one first: "name" asked for, "name?" a default (lenient for generic code),
  // "name-" the target's but not selected (only namespaced code is compiled for it).
  std::vector<std::string> Backends;
  bool Cpu;
  bool Tested = false; // the file tests a backend macro

  static StringRef bare(StringRef B) { return B.rtrim("?-"); }
  static std::string macroFor(StringRef B) { return "__KOI_BACKEND_" + bare(B).upper() + "__"; }

  // GLSL for Vulkan or MSL for Metal (backend B), from this AST or a new
  // parse; false on errors.
  bool backendPass(ASTContext &Ctx, TuOutput &T, StringRef B, BackendEmitter Emit) {
    bool Strict = strict(B);
    if (!Tested) {
      Emit(Ctx, CI.getDiagnostics(), T, Strict, has(B));
      return !CI.getDiagnostics().hasErrorOccurred();
    }
    auto Inv = std::make_shared<CompilerInvocation>(CI.getInvocation());
    auto &M = Inv->getPreprocessorOpts().Macros;
    M.erase(std::remove_if(M.begin(), M.end(),
                           [](auto &D) { return StringRef(D.first).starts_with("__KOI_BACKEND_"); }),
            M.end());
    M.push_back({macroFor(B), false});
    Inv->getFrontendOpts().AddPluginActions.clear();
    Inv->getDiagnosticOpts().VerifyDiagnostics = false;
    CompilerInstance C2(std::move(Inv));
    C2.createDiagnostics(CI.getVirtualFileSystem(), CI.getDiagnostics().getClient(), false);
    BackendAction A(T, Strict, has(B), Emit);
    C2.ExecuteAction(A);
    if (C2.getDiagnostics().hasErrorOccurred()) {
      // Make the error count on the main diagnostics too.
      CI.getDiagnostics().Report(CI.getDiagnostics().getCustomDiagID(DiagnosticsEngine::Error, "%0"))
          << "koi: the " + std::string(backendName(backendBit(B))) + " pass failed";
      return false;
    }
    return true;
  }

public:
  Consumer(CompilerInstance &CI, std::string OutPath, std::vector<std::string> B)
      : CI(CI), OutPath(std::move(OutPath)) {
    Cpu = false;
    for (auto &X : B) {
      if (bare(X) == "cpu") Cpu = true;
      else Backends.push_back(X);
    }
    if (Backends.empty() && !Cpu) Backends.push_back("webgpu");
    if (Backends.size() > 1) CI.getPreprocessor().addPPCallbacks(std::make_unique<BackendTests>(Tested));
  }
  // Generic code is compiled for B.
  bool has(StringRef B) const {
    for (auto &X : Backends)
      if (bare(X) == B) return !StringRef(X).ends_with("-");
    return false;
  }
  // The target has B: namespaced code for it is compiled.
  bool avail(StringRef B) const {
    for (auto &X : Backends)
      if (bare(X) == B) return true;
    return false;
  }
  bool strict(StringRef B) const {
    for (auto &X : Backends)
      if (bare(X) == B) return !StringRef(X).ends_with("?") && !StringRef(X).ends_with("-");
    return false;
  }
  // FD (an entry or device function) is compiled for backend B.
  bool forBackend(const FunctionDecl *FD, StringRef B) const {
    unsigned M = entryBackends(FD);
    return M ? (M & backendBit(B)) && avail(B) : has(B);
  }
  // Namespaced functions: checked once; returns the backends any of them use.
  unsigned checkNamespaced(ASTContext &Ctx) {
    unsigned Used = 0;
    auto &D = CI.getDiagnostics();
    for (Decl *Dl : Ctx.getTranslationUnitDecl()->decls()) {
      auto *FD = dyn_cast<FunctionDecl>(Dl);
      if (!FD || (!FD->isThisDeclarationADefinition() && !hasOwnAnnotation(FD, NWgslFile))) continue;
      unsigned M = entryBackends(FD);
      if (!M) continue;
      Used |= M;
      // Code for several backends is compiled for those the target has; code
      // for none of them is an error.
      unsigned Have = (avail("webgpu") ? BkWebgpu : 0) | (avail("vulkan") ? BkVulkan : 0) |
                      (avail("metal") ? BkMetal : 0) | (avail("gles20") ? BkGles20 : 0) |
                      (avail("gles30") ? BkGles30 : 0) | (avail("d3d12") ? BkD3d12 : 0) |
                      (avail("d3d11") ? BkD3d11 : 0);
      if (!(M & Have))
        D.Report(FD->getLocation(), D.getCustomDiagID(DiagnosticsEngine::Error, "%0"))
            << "this is " + backendList(M) + " code (__" +
                   backendPrefix(M & BkWebgpu ? BkWebgpu : M & BkVulkan ? BkVulkan : M & BkMetal ? BkMetal
                                 : M & BkGles30 ? BkGles30 : M & BkGles20 ? BkGles20 : M & BkD3d12 ? BkD3d12 : BkD3d11) +
                   "_), but this target has no " + backendList(M) + " backend";
    }
    return Used;
  }

  void HandleTranslationUnit(ASTContext &Ctx) override {
    auto &SM = Ctx.getSourceManager();
    TuOutput T;
    T.Source = SM.getFileEntryRefForID(SM.getMainFileID())->getName().str();
    // The file's hash, which suffixes its static names and finds a kernel's
    // linked code: of its text and its name as given, not its path, so a
    // generated file is the same wherever it was generated, and two
    // libraries generated in the same place (/src in a container) differ.
    T.TuHash = hex8(llvm::xxh3_64bits(SM.getBufferData(SM.getMainFileID()).str() + '\0' + T.Source));
    unsigned Ns = checkNamespaced(Ctx); // (code for a missing backend is skipped below)
    bool Wgsl = has("webgpu") || ((Ns & BkWebgpu) && avail("webgpu"));
    bool Glsl = has("vulkan") || ((Ns & BkVulkan) && avail("vulkan"));
    bool Msl = has("metal") || ((Ns & BkMetal) && avail("metal"));
    bool Gles = has("gles20") || ((Ns & BkGles20) && avail("gles20"));
    bool Gles3 = has("gles30") || ((Ns & BkGles30) && avail("gles30"));
    bool Hlsl = has("d3d12") || ((Ns & BkD3d12) && avail("d3d12"));
    bool Hlsl11 = has("d3d11") || ((Ns & BkD3d11) && avail("d3d11"));
    T.Backends = (Wgsl ? BkWebgpu : 0) | (Cpu ? BkCpu : 0);
    // With no WebGPU, Vulkan or Metal pass to describe the kernels (cpu,
    // gles20,cpu: compute on a GLES 2.0 context runs on the CPU), the WGSL
    // emitter still does, with the checks a default build has; its WGSL is
    // dropped below.
    bool Describe = Wgsl || (Cpu && !Glsl && !Msl && !Hlsl && !Hlsl11);
    Emitter Em(Ctx, CI.getDiagnostics(), T);
    HostChecker HC(Em);
    HandlePass AP;
    for (Decl *D : Ctx.getTranslationUnitDecl()->decls())
      if (auto *FD = dyn_cast<FunctionDecl>(D); FD && FD->doesThisDeclarationHaveABody() && onDevice(kindOf(FD)))
        AP.TraverseDecl(FD);
    Em.HandleBits = AP.result();
    collectHooks(Ctx, CI.getDiagnostics(), T);
    std::vector<const FunctionDecl *> Deferred; // static device functions, emitted if called
    std::set<const FunctionDecl *> WgslDecls;
    for (auto &E : CI.getHeaderSearchOpts().UserEntries) Em.IncludeDirs.push_back(E.Path);
    for (Decl *D : Ctx.getTranslationUnitDecl()->decls()) {
      if (auto *VD = dyn_cast<VarDecl>(D); VD && hasAnnotation(VD, NWorkgroup) && VD->hasInit())
        Em.err(VD->getLocation(), "__workgroup__ variables cannot have an initializer (they start as zero)");
      auto *FD = dyn_cast<FunctionDecl>(D);
      if (Wgsl && FD && forBackend(FD, "webgpu") && !FD->doesThisDeclarationHaveABody() &&
          hasOwnAnnotation(FD, NWgslFile) && !FD->getDefinition() &&
          WgslDecls.insert(FD->getCanonicalDecl()).second) { // a kernel or shader whose body is a .wgsl file
        Kind K = kindOf(FD);
        if (K == KCompute) Em.entry(FD, StageCompute);
        else if (K == KVertex) Em.entry(FD, StageVertex);
        else if (K == KFragment) Em.entry(FD, StageFragment);
        else Em.err(FD->getLocation(), "koiw_wgsl_file applies to kernels and shaders");
      }
      if (!FD || !FD->doesThisDeclarationHaveABody()) continue;
      Kind K = kindOf(FD);
      if (onHost(K)) {
        HC.Dptr = K == KHost;
        HC.TraverseDecl(FD);
      }
      if (!Describe || (Wgsl && !forBackend(FD, "webgpu"))) continue;
      if (!Wgsl && entryBackends(FD)) continue; // namespaced code for another backend
      if (K == KCompute) Em.entry(FD, StageCompute);
      else if (K == KVertex) Em.entry(FD, StageVertex);
      else if (K == KFragment) Em.entry(FD, StageFragment);
      else if (onDevice(K) && FD->getFormalLinkage() != Linkage::External) Deferred.push_back(FD);
      else if (onDevice(K)) Em.deviceFn(FD);
    }
    std::set<const FunctionDecl *> Done;
    for (bool More = true; More;) {
      More = false;
      for (auto *FD : Deferred)
        if (!Done.count(FD) && Em.NeededStatic.count(FD->getCanonicalDecl())) {
          Done.insert(FD);
          Em.deviceFn(FD);
          More = true;
        }
    }
    Em.checkRecursion();
    { // (koi.h's own device code is the same everywhere)
      TargetFacts TF(Ctx, T);
      for (Decl *D : Ctx.getTranslationUnitDecl()->decls())
        if (auto *FD = dyn_cast<FunctionDecl>(D); FD && FD->doesThisDeclarationHaveABody() && onDevice(kindOf(FD)) &&
                                                   !SM.isInSystemHeader(FD->getLocation()) &&
                                                   !SM.getFilename(SM.getSpellingLoc(FD->getLocation())).ends_with("koi.h"))
          TF.TraverseDecl(FD);
    }
    if (Describe) Em.finishEntries();
    if (CI.getDiagnostics().hasErrorOccurred()) return;
    if (Wgsl) Em.validateKernels();
    if (Describe && !Wgsl) { // descriptors only
      T.Items.clear();
      T.Structs.clear();
      for (auto &K : T.Kernels) {
        K.HasWgsl = false;
        K.Body.clear();
        K.Deps.clear();
      }
    }
    if (CI.getDiagnostics().hasErrorOccurred()) return;
    if (Glsl && !backendPass(Ctx, T, "vulkan", emitGlsl)) return;
    if (Msl && !backendPass(Ctx, T, "metal", emitMsl)) return;
    if (Gles && !backendPass(Ctx, T, "gles20", emitGles20)) return;
    if (Gles3 && !backendPass(Ctx, T, "gles30", emitGles30)) return;
    if (Hlsl && !backendPass(Ctx, T, "d3d12", emitHlsl)) return;
    if (Hlsl11 && !backendPass(Ctx, T, "d3d11", emitHlsl11)) return;
    if (OutPath.empty()) return;
    if (Wgsl) {
      DrawFinder DF(Em);
      DF.TraverseDecl(Ctx.getTranslationUnitDecl());
      Em.writeNote(DF.Draws);
    }
    std::string Err;
    if (!writeStub(T, OutPath, Err)) {
      auto &D = CI.getDiagnostics();
      D.Report(D.getCustomDiagID(DiagnosticsEngine::Error, "koi: %0")) << Err;
    }
  }
};

} // namespace

std::unique_ptr<ASTConsumer> createConsumer(CompilerInstance &CI, std::string OutPath,
                                            std::vector<std::string> Backends) {
  return std::make_unique<Consumer>(CI, std::move(OutPath), std::move(Backends));
}

} // namespace koi
