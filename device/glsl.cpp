// glsl.cpp - the C -> GLSL translation, for Vulkan.
//
// Unlike WGSL, GLSL with GL_EXT_buffer_reference has real pointers into
// device memory: a pointer to global memory is the 64-bit GPU address, and
// every access goes through a buffer_reference block type, KP_<type>, holding
// one value of that type at the address:
//
//   p[i]   ->  KP_float(p + uint64_t(i) * 4ul).v
//
// Pointers to local arrays and to workgroup (shared) arrays can't be
// addresses. Like the WGSL emitter, the GLSL emitter tracks them at compile
// time: each such pointer always points into one array, and is an int element
// offset into it. A device function taking pointer parameters is emitted once
// per combination of storage its callers pass (an "instance"): global
// pointers are uint64_t parameters; local arrays are inout array parameters
// plus an offset; workgroup arrays are named directly.
//
// Structs use std430 layout with explicit padding members, so every struct
// has exactly its C layout in memory and in push constants.
//
// GLSL expressions can have side effects (assignments, ++, the comma
// operator), so most C expressions translate directly. Statements that need
// several GLSL statements (printf, assert, compare-exchange) emit
// pre-statements ahead of the statement containing them.
#include "common.h"
#include "koi_device.h"
#include "clang/AST/AST.h"
#include "clang/AST/RecordLayout.h"
#include "clang/Basic/SourceManager.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/xxhash.h"
#include <functional>

using namespace clang;

namespace koi {
namespace {

// A pointer known at compile time.
struct GPtr {
  enum Space { None, Global, Local, Shared } S = None;
  std::string Base; // Local / Shared: the array (a GLSL lvalue of array type)
  std::string Off;  // Local / Shared: int element offset; Global: uint64_t address
  QualType Elem;
  std::string ArrType; // Local: GLSL element type and size of the array, "int[4]" (for instance keys)
  bool Bad = false;
};

using Lines = std::vector<std::string>;

class GlslEmitter {
public:
  ASTContext &Ctx;
  DiagnosticsEngine &Diags;
  TuOutput &Out;
  SourceManager &SM;
  bool Strict; // the user asked for Vulkan: errors are errors

  GlslEmitter(ASTContext &C, DiagnosticsEngine &D, TuOutput &O, bool Strict)
      : Ctx(C), Diags(D), Out(O), SM(C.getSourceManager()), Strict(Strict) {}

  // Vulkan is a default backend: code it can't translate isn't an error, the
  // kernels using it just aren't available on Vulkan. The first error of each
  // item (function instance, struct, constant, kernel) becomes the reason
  // the runtime gives (FlagBroken).
  std::set<std::pair<unsigned, std::string>> Reported;
  std::string CurErr;
  void err(SourceLocation L, const std::string &M) {
    std::string Msg = M + " (Vulkan)";
    if (!Strict) {
      if (CurErr.empty()) CurErr = locStr(L) + ": " + Msg;
      return;
    }
    if (!Reported.insert({L.getRawEncoding(), Msg}).second) return;
    Diags.Report(L, Diags.getCustomDiagID(DiagnosticsEngine::Error, "%0")) << Msg;
  }
  // Adds an item, broken if an error was recorded since Saved was swapped in.
  void addItem(std::vector<Item> *V, const std::string &Name, const std::string &Deps, const std::string &Text,
               unsigned Flags, const std::string &Loc) {
    Item I{Name, Deps, Text, Flags, Loc};
    if (!CurErr.empty()) I.Flags |= FlagBroken, I.Wgsl = CurErr;
    if (V) V->push_back(I);
    else Out.GlslStructs[Name] = I;
  }

  // ---- per-function state
  std::set<std::string> CurDeps;
  unsigned CurFlags = 0;
  const FunctionDecl *CurFn = nullptr;
  std::string CurKernel;                   // the kernel being emitted (shared variable names)
  unsigned CurStage = StageCompute;        // the entry being emitted (built-ins that differ per stage)
  const FunctionDecl *CurEntry = nullptr;  // its declaration (koiv_emit_vertex is only allowed in its body)
  QualType EmitType;                       // geometry: the type koiv_emit_vertex emits
  std::map<const VarDecl *, GPtr> PtrVars; // pointer variables and parameters
  std::map<const VarDecl *, std::string> Names;
  std::set<const VarDecl *> AddrTaken;
  Lines Pre;
  unsigned TmpN = 0;
  QualType CurRet;

  // ---- whole-TU state
  std::map<const RecordDecl *, std::string> StructNames;
  std::set<std::string> KpDone;
  std::map<std::string, std::string> SharedDecls; // kernel: its shared variables
  struct Request {
    const FunctionDecl *FD;
    std::vector<GPtr> Args; // per parameter (pointer parameters only)
    std::string Name;
  };
  std::vector<Request> Queue;
  std::set<std::string> InstDone;
  std::set<const FunctionDecl *> Emitted; // functions with a base (all-global) instance

  std::string tmp() { return "t_" + std::to_string(TmpN++); }
  void pre(const std::string &S) { Pre.push_back(S); }

  // GLSL reserves identifiers containing "__": "_" + "_" becomes "_Z".
  static std::string ident(std::string S) {
    for (size_t i = 0; (i = S.find("__", i)) != std::string::npos;) S[i + 1] = 'Z';
    return S;
  }
  std::string fnName(const FunctionDecl *FD) {
    if (FD->getFormalLinkage() == Linkage::External) return ident("f_" + FD->getName().str());
    return ident("f_" + FD->getName().str() + "_t" + Out.TuHash);
  }
  std::string locStr(SourceLocation L) {
    PresumedLoc P = SM.getPresumedLoc(SM.getExpansionLoc(L));
    if (!P.isValid()) return "?";
    return std::string(P.getFilename()) + ":" + std::to_string(P.getLine()) + ":" + std::to_string(P.getColumn());
  }

  static const Expr *skipParens(const Expr *E) {
    while (true) {
      if (auto *P = dyn_cast<ParenExpr>(E)) E = P->getSubExpr();
      else if (auto *W = dyn_cast<ExprWithCleanups>(E)) E = W->getSubExpr();
      else if (auto *C = dyn_cast<ConstantExpr>(E)) E = C->getSubExpr();
      else if (auto *C = dyn_cast<ImplicitCastExpr>(E); C && C->getCastKind() == CK_NoOp) E = C->getSubExpr();
      else return E;
    }
  }

  // ---- types
  bool isMatrix(QualType T) {
    auto *RT = T.getCanonicalType()->getAs<RecordType>();
    const VecInfo *V = RT ? vecInfo(RT->getDecl()) : nullptr;
    return V && V->Matrix;
  }
  std::string vecName(const RecordDecl *RD) {
    static const std::map<std::string, std::string> M = {
        {"koi_f32_2", "vec2"},     {"koi_f32_3", "vec3"},       {"koi_f32_4", "vec4"},     {"koi_i32_2", "ivec2"},
        {"koi_i32_3", "ivec3"},    {"koi_i32_4", "ivec4"},      {"koi_u32_2", "uvec2"},    {"koi_u32_3", "uvec3"},
        {"koi_u32_4", "uvec4"},    {"koi_f16_2", "f16vec2"},    {"koi_f16_3", "f16vec3"},  {"koi_f16_4", "f16vec4"},
        {"koi_f32_2x2", "mat2"},   {"koi_f32_3x3", "mat3"},     {"koi_f32_4x4", "mat4"},   {"koi_u8_4", "u8vec4"},
        {"koi_i8_4", "i8vec4"},    {"koi_u16_2", "u16vec2"},    {"koi_i16_2", "i16vec2"},  {"koi_unorm8x4", "uint"},
        {"koi_snorm8x4", "uint"},  {"koi_unorm16x2", "uint"},   {"koi_snorm16x2", "uint"}, {"koi_unorm10_10_10_2", "uint"},
        {"koi_unorm16x4", "uvec2"}, {"koi_snorm16x4", "uvec2"}, {"koi_float16x2", "uint"}, {"koi_float16x4", "uvec2"},
    };
    auto It = M.find(RD->getName().str());
    return It == M.end() ? "" : It->second;
  }

  // The GLSL type; arrays as T[N].
  std::string type(QualType QT, SourceLocation L) {
    if (QT.isNull() || QT->isDependentType()) return "int";
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    if (auto *BT = T->getAs<BuiltinType>()) {
      switch (BT->getKind()) {
      case BuiltinType::Int: return "int";
      case BuiltinType::UInt: return "uint";
      case BuiltinType::Float: return "float";
      case BuiltinType::Double: return "double";
      case BuiltinType::Float16:
      case BuiltinType::Half: CurFlags |= FlagF16; return "float16_t";
      case BuiltinType::Bool: return "bool";
      case BuiltinType::Void: return "void";
      case BuiltinType::Long: case BuiltinType::LongLong:
        return Ctx.getTypeSize(T) == 32 ? "int" : "int64_t";
      case BuiltinType::ULong: case BuiltinType::ULongLong:
        return Ctx.getTypeSize(T) == 32 ? "uint" : "uint64_t";
      case BuiltinType::Char_S: case BuiltinType::SChar: return "int8_t";
      case BuiltinType::Char_U: case BuiltinType::UChar: return "uint8_t";
      case BuiltinType::Short: return "int16_t";
      case BuiltinType::UShort: return "uint16_t";
      case BuiltinType::LongDouble: err(L, "'long double' is not supported in device code"); return "double";
      default: err(L, "type '" + QT.getAsString() + "' is not supported in device code"); return "int";
      }
    }
    if (auto *ET = T->getAs<EnumType>()) return type(ET->getDecl()->getIntegerType(), L);
    if (auto *RT = T->getAs<RecordType>()) {
      std::string V = vecName(RT->getDecl());
      if (!V.empty()) {
        if (V[0] == 'f' && V[1] == '1') CurFlags |= FlagF16;
        return V;
      }
      // koi_vertex_<format>: only in vertex attribute records, where the
      // field holds the attribute as the GPU converts it.
      StringRef RN = RT->getDecl()->getName();
      if (RN.starts_with("koiv_coopmat_")) {
        Coopmat C;
        if (!coopmat(RN, C)) {
          err(L, "'" + RN.str() + "' is not a cooperative matrix type");
          return "int";
        }
        CurFlags |= FlagCoopmat;
        if (C.Elem == "f16") CurFlags |= FlagF16;
        return "coopmat<" + C.Glsl + ", gl_ScopeSubgroup, " + std::to_string(C.Rows) + ", " + std::to_string(C.Cols) +
               ", " + (C.Use == "a" ? "gl_MatrixUseA" : C.Use == "b" ? "gl_MatrixUseB" : "gl_MatrixUseAccumulator") +
               ">";
      }
      if (RN.starts_with("koi_vertex_")) {
        std::string R = vertexFormatRead(RN.substr(11).str());
        if (R == "u32" || R == "i32" || R == "f32") // (scalars: the template has vectors' names)
          return R == "u32" ? "uint" : R == "i32" ? "int" : "float";
        if (!R.empty()) return translateTemplate("", R);
      }
      return structType(RT->getDecl(), L);
    }
    if (auto *AT = dyn_cast<ConstantArrayType>(T.getTypePtr()))
      return type(AT->getElementType(), L) + "[" + std::to_string(AT->getSize().getZExtValue()) + "]";
    if (T->isArrayType()) {
      err(L, "arrays without a constant size are not supported in device code");
      return "int";
    }
    if (isHandleType(QT)) {
      err(L, "textures and samplers can't be stored or copied in device code");
      return "int";
    }
    if (T->isPointerType()) return "uint64_t";
    if (auto *AT = T->getAs<AtomicType>()) return type(AT->getValueType(), L);
    err(L, "type '" + QT.getAsString() + "' is not supported in device code");
    return "int";
  }
  // "T name" with array dimensions after the name.
  std::string decl(QualType QT, const std::string &Name, SourceLocation L) {
    std::string T = type(QT, L);
    size_t B = T.find('[');
    if (B == std::string::npos) return T + " " + Name;
    return T.substr(0, B) + " " + Name + T.substr(B);
  }
  static std::string mangle(const std::string &T) {
    std::string R;
    for (char C : T) R += isalnum((unsigned char)C) ? C : '_';
    return R;
  }
  uint64_t sizeOf(QualType T) { return T->isIncompleteType() ? 1 : Ctx.getTypeSizeInChars(T).getQuantity(); }
  uint64_t alignOf(QualType T) { return T->isIncompleteType() ? 1 : Ctx.getTypeAlignInChars(T).getQuantity(); }

  // std430 size and alignment of a GLSL type as Koi declares it (padded
  // structs have their C size).
  void std430(QualType QT, uint64_t &Size, uint64_t &Align) {
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    if (auto *AT = T->getAs<AtomicType>()) return std430(AT->getValueType(), Size, Align);
    if (auto *ET = T->getAs<EnumType>()) return std430(ET->getDecl()->getIntegerType(), Size, Align);
    if (auto *CA = dyn_cast<ConstantArrayType>(T.getTypePtr())) {
      uint64_t S, A;
      std430(CA->getElementType(), S, A);
      Size = roundUp(A, S) * CA->getSize().getZExtValue();
      Align = A;
      return;
    }
    if (auto *RT = T->getAs<RecordType>()) {
      if (const VecInfo *V = vecInfo(RT->getDecl())) {
        Size = V->Size;
        Align = V->Align;
        return;
      }
      Size = sizeOf(T); // padded to its C layout
      Align = 1;
      for (FieldDecl *F : RT->getDecl()->fields()) {
        uint64_t S, A;
        std430(F->getType(), S, A);
        Align = std::max(Align, A);
      }
      return;
    }
    Size = Align = T->isPointerType() ? 8 : sizeOf(T);
    if (T->isBooleanType()) Size = Align = 4;
  }

  // T holds a _Bool (a field, or an element): GLSL's bool has no C layout,
  // so such structs are for local values only, not GPU memory.
  bool hasBool(QualType T) {
    T = T.getCanonicalType();
    if (T->isBooleanType()) return true;
    if (auto *AT = dyn_cast<ArrayType>(T.getTypePtr())) return hasBool(AT->getElementType());
    if (auto *RT = T->getAs<RecordType>())
      if (const RecordDecl *D = RT->getDecl()->getDefinition(); D && !D->isUnion())
        for (FieldDecl *F : D->fields())
          if (hasBool(F->getType())) return true;
    return false;
  }
  static constexpr const char *BoolMemMsg = "'_Bool' fields cannot be stored in GPU memory (use int)";

  std::string structType(const RecordDecl *RD, SourceLocation L) {
    auto It = StructNames.find(RD);
    if (It != StructNames.end()) {
      CurDeps.insert(It->second);
      return It->second;
    }
    std::string N;
    if (!RD->getName().empty()) N = ident("s_" + RD->getName().str());
    else if (auto *TD = RD->getTypedefNameForAnonDecl()) N = ident("s_" + TD->getName().str());
    else N = "s_anon_" + hex8(llvm::xxh3_64bits(locStr(RD->getLocation())));
    if (RD->isUnion()) {
      err(L, "unions are not supported in device code");
      return "int";
    }
    StructNames[RD] = N;
    const RecordDecl *Def = RD->getDefinition();
    if (!Def) {
      err(L, "incomplete struct type in device code");
      return N;
    }
    const ASTRecordLayout &RL = Ctx.getASTRecordLayout(Def);
    std::set<std::string> Saved;
    Saved.swap(CurDeps);
    std::string SavedErr;
    SavedErr.swap(CurErr);
    std::string Body = " {\n"; // "struct NAME" is added once the name is known
    // With a _Bool, the struct is for locals only (kp and parameters reject
    // it): its fields, without C's layout.
    bool Local = hasBool(Ctx.getRecordType(Def));
    uint64_t At = 0;
    unsigned Pad = 0, I = 0;
    for (FieldDecl *F : Def->fields()) {
      if (F->isBitField()) err(F->getLocation(), "bit fields are not supported in device code");
      QualType FT = F->getType();
      if (Local) {
        Body += "  " + decl(FT, ident("m_" + F->getName().str()), F->getLocation()) + ";\n";
        ++I;
        continue;
      }
      uint64_t Off = RL.getFieldOffset(I++) / 8, S, A;
      std430(FT, S, A);
      uint64_t Next = roundUp(A, At);
      if (Off < Next) err(F->getLocation(), "field '" + F->getName().str() + "' has no GLSL layout matching C");
      if (Off > Next) {
        if ((Off - At) == 0) {}
        Body += "  uint8_t _p" + std::to_string(Pad++) + "[" + std::to_string(Off - At) + "];\n";
      }
      std::string FN = ident("m_" + F->getName().str());
      Body += "  " + decl(FT, FN, F->getLocation()) + ";\n";
      At = Off + S;
    }
    uint64_t Size = RL.getSize().getQuantity();
    // std430 rounds a struct's size up to its alignment; pad to the C size
    // only when that still leaves it short.
    uint64_t SA = 1;
    for (FieldDecl *F : Def->fields()) {
      uint64_t S, A;
      std430(F->getType(), S, A);
      SA = std::max(SA, A);
    }
    if (!Local && roundUp(SA, At) < Size) Body += "  uint8_t _p" + std::to_string(Pad++) + "[" + std::to_string(Size - At) + "];\n";
    if (I == 0) Body += "  uint _empty;\n";
    Body += "};\n";
    // Files may define different structs of the same name: the name has a
    // hash of the definition, as in WGSL.
    N += "_" + hex8(llvm::xxh3_64bits(N + Body));
    StructNames[RD] = N;
    Body = "struct " + N + Body;
    std::string Deps;
    for (auto &D : CurDeps) Deps += (Deps.empty() ? "" : ",") + D;
    Saved.swap(CurDeps);
    addItem(nullptr, N, Deps, Body, 0, locStr(RD->getLocation()));
    SavedErr.swap(CurErr);
    CurDeps.insert(N);
    return N;
  }

  // The buffer reference type for values of type T in global memory.
  std::string kp(QualType T, SourceLocation L) {
    QualType U = T.getCanonicalType().getUnqualifiedType();
    if (U->isVoidType() || U->isIncompleteType()) U = Ctx.UnsignedCharTy;
    if (hasBool(U) && !U->isBooleanType()) err(L, BoolMemMsg);
    std::string GT = type(U, L);
    std::string N = "KP_" + mangle(GT);
    CurDeps.insert(N);
    if (KpDone.insert(N).second) {
      uint64_t A = alignOf(U);
      std::string Dep;
      if (auto *RT = U->getAs<RecordType>(); RT && vecName(RT->getDecl()).empty()) Dep = StructNames[RT->getDecl()];
      std::string Fld = decl(U, "v", L);
      Out.GlslItems.push_back({N, Dep, "layout(buffer_reference, std430, buffer_reference_align = " +
                                           std::to_string(A) + ") KOI_NONPRIVATE buffer " + N + " { " + Fld + "; };\n",
                               0, ""});
    }
    return N;
  }

  // ---- literals
  std::string intLit(const llvm::APSInt &V, QualType T) {
    std::string TY = type(T, SourceLocation());
    llvm::SmallString<32> S;
    V.toString(S, 10);
    if (TY == "int") {
      if (V.isSigned() && V.getSExtValue() == INT32_MIN) return "(-2147483647 - 1)";
      return std::string(S);
    }
    if (TY == "uint") return std::string(S) + "u";
    if (TY == "int64_t") {
      if (V.isSigned() && V.getSExtValue() == INT64_MIN) return "(-9223372036854775807l - 1l)";
      return std::string(S) + "l";
    }
    if (TY == "uint64_t") return std::string(S) + "ul";
    if (TY == "bool") return V.getBoolValue() ? "true" : "false";
    return TY + "(" + std::string(S) + ")";
  }
  std::string floatLit(const llvm::APFloat &V0, QualType T) {
    llvm::APFloat V = V0;
    std::string TY = type(T, SourceLocation());
    bool Lost;
    if (V.isInfinity()) return TY == "double" ? (V.isNegative() ? "(-1.0lf/0.0lf)" : "(1.0lf/0.0lf)")
                                              : (V.isNegative() ? TY + "(-1.0/0.0)" : TY + "(1.0/0.0)");
    if (V.isNaN()) return TY + "(0.0/0.0)";
    if (TY != "double") V.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven, &Lost);
    char B[64];
    snprintf(B, sizeof B, "%.17g", V.convertToDouble());
    std::string S = B;
    if (S.find_first_of(".eE") == std::string::npos) S += ".0";
    if (TY == "double") return S + "lf";
    if (TY == "float16_t") return "float16_t(" + S + ")";
    return S;
  }
  std::string zero(QualType QT, SourceLocation L) {
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    std::string TY = type(T, L);
    if (TY.compare(0, 8, "coopmat<") == 0) return TY + "(0)";
    if (auto *CA = dyn_cast<ConstantArrayType>(T.getTypePtr())) {
      std::string Z = zero(CA->getElementType(), L), R = TY + "(";
      for (uint64_t i = 0, n = CA->getSize().getZExtValue(); i < n; ++i) R += (i ? ", " : "") + Z;
      return R + ")";
    }
    if (auto *RT = T->getAs<RecordType>(); RT && vecName(RT->getDecl()).empty()) {
      std::string R = TY + "(";
      bool First = true;
      const RecordDecl *Def = RT->getDecl()->getDefinition();
      // padding members first are uint8_t arrays: rebuild in declaration order
      const ASTRecordLayout &RL = Ctx.getASTRecordLayout(Def);
      uint64_t At = 0;
      unsigned I = 0, NF = 0;
      for (FieldDecl *F : Def->fields()) {
        uint64_t Off = RL.getFieldOffset(I++) / 8, S, A;
        std430(F->getType(), S, A);
        if (Off > roundUp(A, At)) R += std::string(First ? "" : ", ") + "uint8_t[" + std::to_string(Off - At) + "](" +
                                       zeros("uint8_t(0)", Off - At) + ")", First = false;
        R += std::string(First ? "" : ", ") + zero(F->getType(), L);
        First = false;
        At = Off + S;
        ++NF;
      }
      uint64_t Size = RL.getSize().getQuantity(), SA = 1;
      for (FieldDecl *F : Def->fields()) {
        uint64_t S, A;
        std430(F->getType(), S, A);
        SA = std::max(SA, A);
      }
      if (roundUp(SA, At) < Size)
        R += std::string(First ? "" : ", ") + "uint8_t[" + std::to_string(Size - At) + "](" + zeros("uint8_t(0)", Size - At) + ")",
            First = false;
      if (!NF) R += "0u";
      return R + ")";
    }
    if (T->isPointerType()) return "0ul";
    if (TY == "bool") return "false";
    return TY + "(0)";
  }
  static std::string zeros(const std::string &Z, uint64_t N) {
    std::string R;
    for (uint64_t i = 0; i < N; ++i) R += (i ? ", " : "") + Z;
    return R;
  }

  // A struct value built from field values in declaration order (padding added).
  std::string structCtor(const RecordDecl *RD, const std::vector<std::string> &Vals, SourceLocation L) {
    const RecordDecl *Def = RD->getDefinition();
    std::string R = structType(RD, L) + "(";
    const ASTRecordLayout &RL = Ctx.getASTRecordLayout(Def);
    uint64_t At = 0, SA = 1;
    unsigned I = 0;
    bool First = true;
    for (FieldDecl *F : Def->fields()) {
      uint64_t Off = RL.getFieldOffset(I) / 8, S, A;
      std430(F->getType(), S, A);
      SA = std::max(SA, A);
      if (Off > roundUp(A, At))
        R += std::string(First ? "" : ", ") + "uint8_t[" + std::to_string(Off - At) + "](" + zeros("uint8_t(0)", Off - At) + ")",
            First = false;
      R += std::string(First ? "" : ", ") + (I < Vals.size() ? Vals[I] : zero(F->getType(), L));
      First = false;
      At = Off + S;
      ++I;
    }
    uint64_t Size = RL.getSize().getQuantity();
    if (roundUp(SA, At) < Size)
      R += std::string(First ? "" : ", ") + "uint8_t[" + std::to_string(Size - At) + "](" + zeros("uint8_t(0)", Size - At) + ")",
          First = false;
    if (!I) R += "0u";
    return R + ")";
  }

  // ---- constant folding
  bool fold(const Expr *E, std::string &R) {
    if (E->isValueDependent() || !E->getType()->isIntegralOrEnumerationType() || E->HasSideEffects(Ctx)) return false;
    const Expr *S = skipParens(E);
    if (isa<IntegerLiteral>(S) || isa<DeclRefExpr>(S)) {
      if (auto *DR = dyn_cast<DeclRefExpr>(S); !DR || !isa<EnumConstantDecl>(DR->getDecl())) return false;
    }
    Expr::EvalResult ER;
    if (!E->EvaluateAsInt(ER, Ctx)) return false;
    R = intLit(ER.Val.getInt(), E->getType());
    return true;
  }

  // ---- conversions
  std::string castTo(QualType To, const Expr *From) {
    std::string TY = type(To, From->getExprLoc()), S = expr(From);
    if (type(From->getType(), From->getExprLoc()) == TY) return S;
    return TY + "(" + S + ")";
  }
  // E as a GLSL bool.
  std::string cond(const Expr *E) {
    E = skipParens(E);
    if (auto *IC = dyn_cast<ImplicitCastExpr>(E)) {
      switch (IC->getCastKind()) {
      case CK_IntegralToBoolean: case CK_FloatingToBoolean: case CK_PointerToBoolean: return cond(IC->getSubExpr());
      case CK_LValueToRValue: break;
      default: break;
      }
    }
    if (auto *BO = dyn_cast<BinaryOperator>(E)) {
      if (BO->isComparisonOp() && !BO->getLHS()->getType()->isPointerType()) return "(" + expr(BO->getLHS()) + " " +
                                                                                      BO->getOpcodeStr().str() + " " +
                                                                                      expr(BO->getRHS()) + ")";
      if (BO->isComparisonOp()) return "(" + expr(BO) + " != 0)";
      if (BO->getOpcode() == BO_LAnd) return "(" + cond(BO->getLHS()) + " && " + cond(BO->getRHS()) + ")";
      if (BO->getOpcode() == BO_LOr) return "(" + cond(BO->getLHS()) + " || " + cond(BO->getRHS()) + ")";
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E); UO && UO->getOpcode() == UO_LNot) return "!" + cond(UO->getSubExpr());
    QualType T = E->getType().getCanonicalType();
    if (T->isBooleanType()) return expr(E);
    if (T->isPointerType()) {
      GPtr P = ptr(E);
      if (P.S == GPtr::Global) return "(" + P.Off + " != 0ul)";
      return "true";
    }
    std::string TY = type(T, E->getExprLoc());
    return "(" + expr(E) + " != " + TY + "(0))";
  }

  // ---- pointers
  GPtr bad() {
    GPtr P;
    P.Bad = true;
    return P;
  }
  // Byte offset of a member.
  uint64_t fieldOffset(const FieldDecl *F) {
    const ASTRecordLayout &RL = Ctx.getASTRecordLayout(F->getParent());
    return RL.getFieldOffset(F->getFieldIndex()) / 8;
  }
  static std::string scaled(const std::string &I, QualType IT, uint64_t Size) {
    std::string W = IT->isSignedIntegerType() ? "uint64_t(int64_t(" + I + "))" : "uint64_t(" + I + ")";
    return Size == 1 ? W : W + " * " + std::to_string(Size) + "ul";
  }
  std::string idx(const Expr *I) {
    std::string S = expr(I);
    std::string T = type(I->getType(), I->getExprLoc());
    if (T == "int" || T == "uint") return S;
    return "int(" + S + ")";
  }
  // The address of a global-memory lvalue, or "" if it isn't one.
  bool globalAddr(const Expr *E, std::string &A) {
    E = skipParens(E);
    if (auto *UO = dyn_cast<UnaryOperator>(E); UO && UO->getOpcode() == UO_Deref) {
      GPtr P = ptr(UO->getSubExpr());
      if (P.S != GPtr::Global) return false;
      A = P.Off;
      return true;
    }
    if (auto *AS = dyn_cast<ArraySubscriptExpr>(E)) {
      const Expr *B = AS->getBase(), *I = AS->getIdx();
      if (!B->getType()->isPointerType()) std::swap(B, I);
      if (auto *IC = dyn_cast<ImplicitCastExpr>(skipParens(B)); IC && IC->getCastKind() == CK_ArrayToPointerDecay) {
        std::string BA;
        if (!globalAddr(IC->getSubExpr(), BA)) return false;
        A = "(" + BA + " + " + scaled(expr(I), I->getType(), sizeOf(AS->getType())) + ")";
        return true;
      }
      GPtr P = ptr(B);
      if (P.S != GPtr::Global) return false;
      A = "(" + P.Off + " + " + scaled(expr(I), I->getType(), sizeOf(AS->getType())) + ")";
      return true;
    }
    if (auto *ME = dyn_cast<MemberExpr>(E)) {
      auto *F = dyn_cast<FieldDecl>(ME->getMemberDecl());
      if (!F) return false;
      if (F->isBitField()) {
        err(ME->getMemberLoc(), "bit fields are not supported in device code");
        A = "0ul";
        return true;
      }
      std::string BA;
      if (ME->isArrow()) {
        GPtr P = ptr(ME->getBase());
        if (P.S != GPtr::Global) return false;
        BA = P.Off;
      } else if (!globalAddr(ME->getBase(), BA))
        return false;
      if (isMatrix(ME->getBase()->getType().getNonReferenceType()) ||
          (ME->isArrow() && isMatrix(ME->getBase()->getType()->getPointeeType()))) {
        A = BA;
        return true;
      }
      if (auto *RT = ME->getBase()->getType()->getAs<RecordType>(); RT && !vecName(RT->getDecl()).empty() && !ME->isArrow()) {
        A = "(" + BA + " + " + std::to_string(fieldOffset(F)) + "ul)";
        return true;
      }
      uint64_t O = fieldOffset(F);
      A = O ? "(" + BA + " + " + std::to_string(O) + "ul)" : BA;
      return true;
    }
    return false;
  }

  // A local or workgroup array lvalue: its base and element offset.
  bool arrayElem(const Expr *E, GPtr &P) {
    E = skipParens(E);
    if (auto *DR = dyn_cast<DeclRefExpr>(E)) {
      auto *VD = dyn_cast<VarDecl>(DR->getDecl());
      if (!VD) return false;
      if (hasAnnotation(VD, NWorkgroup)) {
        P.S = GPtr::Shared;
        P.Base = sharedName(VD);
        P.Off = "0";
        return true;
      }
      if (VD->hasGlobalStorage()) {
        P.S = GPtr::Shared; // a constant array: read-only, named directly
        P.Base = constName(VD);
        P.Off = "0";
        return true;
      }
      P.S = GPtr::Local;
      P.Base = name(VD);
      P.Off = "0";
      P.ArrType = type(VD->getType(), VD->getLocation());
      return true;
    }
    if (auto *ME = dyn_cast<MemberExpr>(E); ME && !ME->isArrow()) {
      GPtr B;
      if (!arrayElem(ME->getBase(), B) || B.Off != "0") return false;
      // a member array of a local struct
      P = B;
      P.Base = lvalue(E);
      P.Off = "0";
      P.ArrType = type(E->getType(), E->getExprLoc());
      return true;
    }
    return false;
  }

  // The storage and offset of a pointer-valued expression.
  GPtr ptr(const Expr *E) {
    E = skipParens(E);
    QualType ET = E->getType()->isPointerType() ? E->getType()->getPointeeType() : QualType();
    GPtr R;
    R.Elem = ET;
    if (auto *IC = dyn_cast<ImplicitCastExpr>(E)) {
      switch (IC->getCastKind()) {
      case CK_ArrayToPointerDecay: {
        const Expr *A = IC->getSubExpr();
        std::string GA;
        if (globalAddr(A, GA)) {
          R.S = GPtr::Global;
          R.Off = GA;
          return R;
        }
        if (arrayElem(A, R)) {
          R.Elem = ET;
          return R;
        }
        err(E->getExprLoc(), "this array can't be used as a pointer in device code");
        return bad();
      }
      case CK_NullToPointer:
        R.S = GPtr::Global;
        R.Off = "0ul";
        return R;
      case CK_BitCast: case CK_NoOp: {
        GPtr P = ptr(IC->getSubExpr());
        if (P.S == GPtr::Local || P.S == GPtr::Shared) {
          if (!sameElem(P.Elem, ET)) {
            err(E->getExprLoc(), "pointers to local or workgroup memory can't change type in device code");
            return bad();
          }
        }
        P.Elem = ET;
        return P;
      }
      case CK_LValueToRValue: break;
      case CK_IntegralToPointer:
        R.S = GPtr::Global;
        R.Off = "uint64_t(" + expr(IC->getSubExpr()) + ")";
        return R;
      default: break;
      }
    }
    if (auto *CE = dyn_cast<CStyleCastExpr>(E)) {
      if (CE->getCastKind() == CK_IntegralToPointer) {
        R.S = GPtr::Global;
        R.Off = "uint64_t(" + expr(CE->getSubExpr()) + ")";
        return R;
      }
      if (CE->getCastKind() == CK_NullToPointer) {
        R.S = GPtr::Global;
        R.Off = "0ul";
        return R;
      }
      GPtr P = ptr(CE->getSubExpr());
      if ((P.S == GPtr::Local || P.S == GPtr::Shared) && !sameElem(P.Elem, ET)) {
        err(E->getExprLoc(), "pointers to local or workgroup memory can't change type in device code");
        return bad();
      }
      P.Elem = ET;
      return P;
    }
    if (auto *IC = dyn_cast<ImplicitCastExpr>(E); IC && IC->getCastKind() == CK_LValueToRValue) {
      const Expr *S = skipParens(IC->getSubExpr());
      if (auto *DR = dyn_cast<DeclRefExpr>(S))
        if (auto *VD = dyn_cast<VarDecl>(DR->getDecl())) {
          auto It = PtrVars.find(VD);
          if (It != PtrVars.end()) {
            GPtr P = It->second;
            P.Elem = ET;
            return P;
          }
          if (VD->getType()->isPointerType() && !VD->hasLocalStorage()) {
            err(S->getExprLoc(), "global pointer variables are not supported in device code");
            return bad();
          }
          if (VD->getType()->isPointerType()) { // declared without a known storage yet: global
            err(S->getExprLoc(), "pointer '" + VD->getName().str() + "' is used before it points anywhere");
            return bad();
          }
        }
      // a pointer loaded from memory (a struct field, an array element): an address
      R.S = GPtr::Global;
      R.Off = lvalue(S);
      return R;
    }
    if (auto *DR = dyn_cast<DeclRefExpr>(E)) { // a pointer parameter used directly (rare)
      if (auto *VD = dyn_cast<VarDecl>(DR->getDecl()); VD && PtrVars.count(VD)) return PtrVars[VD];
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E)) {
      if (UO->getOpcode() == UO_AddrOf) {
        const Expr *LV = skipParens(UO->getSubExpr());
        std::string GA;
        if (globalAddr(LV, GA)) {
          R.S = GPtr::Global;
          R.Off = GA;
          return R;
        }
        if (auto *DR = dyn_cast<DeclRefExpr>(LV)) {
          auto *VD = dyn_cast<VarDecl>(DR->getDecl());
          if (VD && hasAnnotation(VD, NWorkgroup) && !VD->getType()->isArrayType()) {
            R.S = GPtr::Shared; // declared as a one-element array (SharedAddr)
            R.Base = sharedName(VD);
            R.Off = "0";
            return R;
          }
          if (VD && VD->hasLocalStorage() && !VD->getType()->isArrayType()) {
            R.S = GPtr::Local;
            R.Base = name(VD);
            R.Off = "0";
            R.ArrType = type(VD->getType(), VD->getLocation()) + "[1]";
            return R;
          }
        }
        if (auto *AS = dyn_cast<ArraySubscriptExpr>(LV)) {
          const Expr *B = AS->getBase(), *I = AS->getIdx();
          if (!B->getType()->isPointerType()) std::swap(B, I);
          GPtr P = ptr(B);
          if (P.Bad) return P;
          if (P.S == GPtr::Global) {
            R.S = GPtr::Global;
            R.Off = "(" + P.Off + " + " + scaled(expr(I), I->getType(), sizeOf(AS->getType())) + ")";
            return R;
          }
          P.Off = addOff(P.Off, idx(I));
          P.Elem = ET;
          return P;
        }
        if (auto *D = dyn_cast<UnaryOperator>(LV); D && D->getOpcode() == UO_Deref) return ptr(D->getSubExpr());
        err(E->getExprLoc(), "taking this address is not supported in device code");
        return bad();
      }
      if (UO->isIncrementDecrementOp()) {
        auto *DR = dyn_cast<DeclRefExpr>(skipParens(UO->getSubExpr()));
        auto *VD = DR ? dyn_cast<VarDecl>(DR->getDecl()) : nullptr;
        if (!VD || !PtrVars.count(VD)) {
          err(E->getExprLoc(), "only pointer variables can be incremented in device code");
          return bad();
        }
        GPtr P = PtrVars[VD];
        P.Off = ptrIncDec(UO);
        P.Elem = ET;
        return P;
      }
    }
    if (auto *BO = dyn_cast<BinaryOperator>(E)) {
      if (BO->getOpcode() == BO_Add || BO->getOpcode() == BO_Sub) {
        const Expr *P = BO->getLHS(), *I = BO->getRHS();
        if (!P->getType()->isPointerType()) std::swap(P, I);
        GPtr B = ptr(P);
        if (B.Bad) return B;
        bool Sub = BO->getOpcode() == BO_Sub;
        if (B.S == GPtr::Global) {
          uint64_t Sz = sizeOf(ET);
          B.Off = "(" + B.Off + (Sub ? " - " : " + ") + scaled(expr(I), I->getType(), Sz) + ")";
        } else
          B.Off = addOff(B.Off, idx(I), Sub);
        B.Elem = ET;
        return B;
      }
      if (BO->getOpcode() == BO_Comma) {
        effect(BO->getLHS());
        return ptr(BO->getRHS());
      }
      if (BO->getOpcode() == BO_Assign) {
        std::string S = assign(BO);
        GPtr P = ptr(BO->getLHS());
        (void)S;
        return P;
      }
    }
    if (auto *CO = dyn_cast<ConditionalOperator>(E)) {
      GPtr A = ptr(CO->getTrueExpr()), B = ptr(CO->getFalseExpr());
      if (A.Bad || B.Bad) return bad();
      if (A.S != B.S || (A.S != GPtr::Global && A.Base != B.Base)) {
        err(E->getExprLoc(), "both sides of ?: must point into the same array in device code (or both to global memory)");
        return bad();
      }
      A.Off = "(" + cond(CO->getCond()) + " ? " + A.Off + " : " + B.Off + ")";
      A.Elem = ET;
      return A;
    }
    if (auto *C = dyn_cast<CallExpr>(E)) {
      R.S = GPtr::Global;
      R.Off = call(C);
      return R;
    }
    if (isa<IntegerLiteral>(E)) {
      R.S = GPtr::Global;
      R.Off = "0ul";
      return R;
    }
    err(E->getExprLoc(), "unsupported pointer expression in device code");
    return bad();
  }
  static std::string addOff(const std::string &O, const std::string &I, bool Sub = false) {
    if (O == "0" && !Sub) return I;
    return "(" + O + (Sub ? " - " : " + ") + I + ")";
  }
  static bool sameElem(QualType A, QualType B) {
    if (A.isNull() || B.isNull()) return true;
    return A.getCanonicalType().getUnqualifiedType() == B.getCanonicalType().getUnqualifiedType();
  }
  // The lvalue a pointer points at, plus an element index.
  std::string deref(const GPtr &P, const std::string &Index, QualType IdxT, QualType Elem, SourceLocation L) {
    if (P.S == GPtr::Global) {
      std::string A = Index.empty() ? P.Off : "(" + P.Off + " + " + scaled(Index, IdxT, sizeOf(Elem)) + ")";
      return kp(Elem, L) + "(koi_addr(" + A + ")).v";
    }
    std::string O = Index.empty() ? P.Off : addOff(P.Off, IdxT->isSignedIntegerType() || type(IdxT, L) == "int" ? Index : "int(" + Index + ")");
    if (O.empty()) return P.Base;
    return P.Base + "[" + O + "]";
  }

  // ---- names
  std::string name(const VarDecl *VD) {
    auto It = Names.find(VD);
    if (It != Names.end()) return It->second;
    std::string N = ident("v_" + VD->getName().str());
    if (VD->getName().empty()) N = "v_Z" + std::to_string(Names.size());
    Names[VD] = N;
    return N;
  }
  std::set<const VarDecl *> SharedAddr; // workgroup scalars whose address is taken: T name[1]
  // Workgroup variables start as zero (GL_EXT_null_initializer, with
  // Vulkan 1.3's shaderZeroInitializeWorkgroupMemory).
  std::string sharedDecl(const VarDecl *VD, const std::string &N) {
    if (SharedAddr.count(VD->getCanonicalDecl()))
      return "KOI_NONPRIVATE shared " + type(VD->getType(), VD->getLocation()) + " " + N + "[1] = {};\n";
    return "KOI_NONPRIVATE shared " + decl(VD->getType(), N, VD->getLocation()) + " = {};\n";
  }
  // Pixel-local storage (Vulkan): a fragment shader's __pixel_local__
  // struct lives in a private global, an item named per type (so helpers
  // reach it as they reach workgroup arrays); main loads it from 16-byte
  // input attachments before the body and stores it to the same color
  // attachments after.
  std::string plsVar(QualType E, SourceLocation L) {
    std::set<std::string> Saved;
    Saved.swap(CurDeps);
    std::string T = type(E, L), N = ident("koi_pls_" + T);
    std::string Deps;
    for (auto &X : CurDeps) Deps += (Deps.empty() ? "" : ",") + X;
    Saved.swap(CurDeps);
    bool Have = false;
    for (auto &I : Out.GlslItems) Have |= I.Name == N;
    if (!Have) addItem(&Out.GlslItems, N, Deps, T + " " + N + "[1];\n", 0, "");
    CurDeps.insert(N);
    return N;
  }
  // The 32-bit words of T at lvalue V, with their kinds ('f', 'i', 'u'), in
  // order (pixelLocalBad has checked T).
  void plsWords(QualType T, const std::string &V, SourceLocation L, std::vector<std::pair<std::string, char>> &W) {
    T = T.getCanonicalType().getUnqualifiedType();
    if (auto *AT = Ctx.getAsConstantArrayType(T)) {
      for (uint64_t i = 0; i < AT->getSize().getZExtValue(); ++i)
        plsWords(AT->getElementType(), V + "[" + std::to_string(i) + "]", L, W);
      return;
    }
    if (auto *ET = T->getAs<EnumType>()) T = ET->getDecl()->getIntegerType();
    auto *RT = T->getAs<RecordType>();
    if (RT && !vecInfo(RT->getDecl())) {
      for (const FieldDecl *F : RT->getDecl()->fields()) plsWords(F->getType(), member(V, T, F), F->getLocation(), W);
      return;
    }
    std::string G = type(T, L);
    char K = G[0] == 'u' ? 'u' : G[0] == 'i' ? 'i' : 'f';
    unsigned N = isdigit((unsigned char)G.back()) ? (unsigned)(G.back() - '0') : 1;
    if (N == 1) W.push_back({V, K});
    else
      for (unsigned c = 0; c < N; ++c) W.push_back({V + "." + "xyzw"[c], K});
  }

  std::string sharedName(const VarDecl *VD) {
    const FunctionDecl *F = dyn_cast_or_null<FunctionDecl>(VD->getDeclContext());
    std::string N = "w_" + (F ? F->getName().str() + "_" : std::string()) + VD->getName().str();
    if (!F || VD->hasGlobalStorage()) {
      if (!F) N = "w_" + VD->getName().str() + "_t" + Out.TuHash;
    }
    N = ident(N);
    // a workgroup variable of a device function or of the file: an item
    bool Have = false;
    for (auto &I : Out.GlslItems) Have |= I.Name == N;
    std::set<std::string> Saved;
    Saved.swap(CurDeps);
    std::string SavedErr;
    SavedErr.swap(CurErr);
    std::string D = sharedDecl(VD, N);
    std::string Deps;
    for (auto &X : CurDeps) Deps += (Deps.empty() ? "" : ",") + X;
    Saved.swap(CurDeps);
    if (!Have) addItem(&Out.GlslItems, N, Deps, D, 0, "");
    SavedErr.swap(CurErr);
    CurDeps.insert(N);
    return N;
  }
  std::string constName(const VarDecl *VD) {
    std::string N = ident("c_" + VD->getName().str() + (VD->getFormalLinkage() == Linkage::External ? "" : "_t" + Out.TuHash));
    bool Have = false;
    for (auto &I : Out.GlslItems) Have |= I.Name == N;
    if (!Have) {
      if (!VD->getType().isConstQualified() || !VD->hasInit()) {
        err(VD->getLocation(), "global variables in device code must be const and initialized (or __workgroup__)");
        return N;
      }
      std::set<std::string> Saved;
      Saved.swap(CurDeps);
      std::string SavedErr;
      SavedErr.swap(CurErr);
      Lines SavedPre;
      SavedPre.swap(Pre);
      std::string Init = initExpr(VD->getInit(), VD->getType());
      std::string D = "const " + decl(VD->getType(), N, VD->getLocation()) + " = " + Init + ";\n";
      SavedPre.swap(Pre);
      std::string Deps;
      for (auto &X : CurDeps) Deps += (Deps.empty() ? "" : ",") + X;
      Saved.swap(CurDeps);
      addItem(&Out.GlslItems, N, Deps, D, 0, locStr(VD->getLocation()));
      SavedErr.swap(CurErr);
    }
    CurDeps.insert(N);
    return N;
  }
  // ---- cooperative matrices: koiv_coopmat_<elem>_<rows>x<cols>_<use>
  struct Coopmat {
    std::string Elem, Glsl, Use; // "f16", "float16_t", "a" / "b" / "acc"
    unsigned Rows = 0, Cols = 0;
  };
  static bool coopmat(StringRef N, Coopmat &C) {
    static const std::map<std::string, std::string> E = {{"f16", "float16_t"}, {"f32", "float"}, {"i8", "int8_t"},
                                                         {"u8", "uint8_t"},    {"i32", "int"},   {"u32", "uint"}};
    char El[8], Use[8];
    if (sscanf(N.str().c_str(), "koiv_coopmat_%7[a-z0-9]_%ux%u_%7s", El, &C.Rows, &C.Cols, Use) != 4) return false;
    auto It = E.find(El);
    if (It == E.end()) return false;
    C.Elem = El, C.Glsl = It->second, C.Use = Use;
    return C.Use == "a" || C.Use == "b" || C.Use == "acc";
  }
  bool coopmatOf(QualType T, Coopmat &C) {
    auto *RT = T.getCanonicalType()->getAs<RecordType>();
    return RT && coopmat(RT->getDecl()->getName(), C);
  }
  // A buffer_reference block over an array of T, for coopMatLoad and
  // coopMatStore at a device address.
  std::string arrBlock(const std::string &T) {
    std::string Name = "KoiArr_" + T;
    if (KpDone.insert(Name).second)
      Out.GlslItems.push_back({Name, "", "layout(buffer_reference, std430, buffer_reference_align = 16) buffer " +
                                             Name + " { " + T + " v[]; };\n", 0, ""});
    CurDeps.insert(Name);
    return Name;
  }
  // koiv_coopmat_fill(m, x), _load(m, p, stride, layout), _store(m, p,
  // stride, layout), _mul_add(d, a, b, c): the destination (or the matrix
  // stored) first. Calls are __koiv_coopmat_<op>(0, ...).
  std::string coopmatCall(const CallExpr *Call, const std::string &Op, SourceLocation L) {
    auto arg = [&](unsigned i) { return Call->getArg(i + 1)->IgnoreImpCasts(); };
    unsigned NA = Call->getNumArgs() - 1;
    Coopmat M;
    if (NA < 2 || !coopmatOf(arg(0)->getType(), M)) {
      err(L, "koiv_coopmat_" + Op + "'s first argument is a cooperative matrix (koiv_coopmat_f16_16x16_a, ...)");
      return "0";
    }
    CurFlags |= FlagCoopmat;
    std::string MT = type(arg(0)->getType(), L);
    if (Op == "fill" && NA == 2) return lvalue(arg(0)) + " = " + MT + "(" + expr(arg(1)) + ")";
    if ((Op == "load" || Op == "store") && NA == 4) {
      const Expr *P = Call->getArg(2); // (arrays decayed: no IgnoreImpCasts)
      if (!P->getType()->isPointerType()) {
        err(L, "koiv_coopmat_" + Op + " takes a pointer to the matrix's elements");
        return "0";
      }
      std::string ET = type(P->getType()->getPointeeType(), L);
      if (ET != M.Glsl) {
        err(L, "koiv_coopmat_" + Op + ": the pointer's elements are " + P->getType()->getPointeeType().getAsString() +
                   " but the matrix's are " + M.Elem);
        return "0";
      }
      auto Lay = arg(3)->getIntegerConstantExpr(Ctx);
      if (!Lay || (*Lay != 0 && *Lay != 1)) {
        err(L, "koiv_coopmat_" + Op + "'s layout is KOIV_COOPMAT_ROW_MAJOR or KOIV_COOPMAT_COL_MAJOR");
        return "0";
      }
      GPtr G = ptr(P);
      if (G.Bad) return "0";
      std::string Arr, Off;
      if (G.S == GPtr::Global) Arr = arrBlock(ET) + "(koi_addr(" + G.Off + ")).v", Off = "0u";
      else Arr = G.Base, Off = "uint(" + G.Off + ")";
      std::string Layout = *Lay != 0 ? "gl_CooperativeMatrixLayoutColumnMajor" : "gl_CooperativeMatrixLayoutRowMajor";
      std::string Rest = Arr + ", " + Off + ", uint(" + expr(arg(2)) + "), " + Layout + ")";
      return Op == "load" ? "coopMatLoad(" + lvalue(arg(0)) + ", " + Rest : "coopMatStore(" + expr(arg(0)) + ", " + Rest;
    }
    if (Op == "mul_add" && NA == 4) {
      Coopmat A, B, C;
      if (!coopmatOf(arg(1)->getType(), A) || !coopmatOf(arg(2)->getType(), B) || !coopmatOf(arg(3)->getType(), C) ||
          A.Use != "a" || B.Use != "b" || C.Use != "acc" || M.Use != "acc") {
        err(L, "koiv_coopmat_mul_add(d, a, b, c) takes accumulators d and c and matrices a and b (uses a and b)");
        return "0";
      }
      if (A.Cols != B.Rows || A.Rows != C.Rows || B.Cols != C.Cols || M.Rows != C.Rows || M.Cols != C.Cols) {
        err(L, "koiv_coopmat_mul_add: shapes don't match (a is MxK, b KxN, c and d MxN)");
        return "0";
      }
      // The runtime checks each multiply's shape and types against the device's.
      Pre.push_back("// koi-coopmat: " + std::to_string(A.Rows) + "," + std::to_string(B.Cols) + "," +
                    std::to_string(A.Cols) + "," + A.Elem + "," + B.Elem + "," + C.Elem + "," + M.Elem);
      return lvalue(arg(0)) + " = coopMatMulAdd(" + expr(arg(1)) + ", " + expr(arg(2)) + ", " + expr(arg(3)) + ")";
    }
    err(L, "koiv_coopmat_" + Op + ": wrong arguments");
    return "0";
  }

  std::string builtin(const std::string &N) {
    // Vulkan's: tessellation and geometry
    if (N == "__koi_builtin_invocation_id") return "uint(gl_InvocationID)";
    if (N == "__koi_builtin_primitive_id")
      return CurStage == StageGeometry && CurFn == CurEntry ? "uint(gl_PrimitiveIDIn)" : "uint(gl_PrimitiveID)";
    if (N == "__koi_builtin_tess_coord") return "gl_TessCoord";
    static const std::map<std::string, std::string> M = {
        {"__koi_builtin_global_id", "gl_GlobalInvocationID"},
        {"__koi_builtin_local_id", "gl_LocalInvocationID"},
        {"__koi_builtin_workgroup_id", "gl_WorkGroupID"},
        {"__koi_builtin_num_workgroups", "gl_NumWorkGroups"},
        {"__koi_builtin_local_index", "gl_LocalInvocationIndex"},
        {"__koi_builtin_vertex_index", "uint(gl_VertexIndex)"},
        {"__koi_builtin_instance_index", "uint(gl_InstanceIndex)"},
        {"__koi_builtin_frag_coord", "gl_FragCoord"},
        {"__koi_builtin_front_facing", "gl_FrontFacing"},
        {"__koi_builtin_sample_index", "uint(gl_SampleID)"},
        {"__koi_builtin_sample_mask", "uint(gl_SampleMaskIn[0])"},
        {"__koi_builtin_subgroup_size", "gl_SubgroupSize"},
        {"__koi_builtin_subgroup_invocation_id", "gl_SubgroupInvocationID"},
    };
    auto It = M.find(N);
    if (It == M.end()) return "";
    if (N.find("subgroup") != std::string::npos) CurFlags |= FlagSubgroups;
    return It->second;
  }

  // ---- lvalues
  std::string lvalue(const Expr *E) {
    E = skipParens(E);
    std::string GA;
    if (globalAddr(E, GA)) return kp(E->getType(), E->getExprLoc()) + "(koi_addr(" + GA + ")).v";
    if (auto *DR = dyn_cast<DeclRefExpr>(E)) {
      auto *VD = dyn_cast<VarDecl>(DR->getDecl());
      if (!VD) {
        err(E->getExprLoc(), "not an lvalue in device code");
        return "v_bad";
      }
      std::string B = builtin(VD->getName().str());
      if (!B.empty()) return B;
      if (hasAnnotation(VD, NWorkgroup))
        return sharedName(VD) + (SharedAddr.count(VD->getCanonicalDecl()) ? "[0]" : "");
      if (VD->hasGlobalStorage()) return constName(VD);
      if (AddrTaken.count(VD) && !VD->getType()->isArrayType()) return name(VD) + "[0]";
      return name(VD);
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E); UO && UO->getOpcode() == UO_Deref) {
      GPtr P = ptr(UO->getSubExpr());
      if (P.Bad) return "v_bad";
      return deref(P, "", QualType(), E->getType(), E->getExprLoc());
    }
    if (auto *AS = dyn_cast<ArraySubscriptExpr>(E)) {
      const Expr *B = AS->getBase(), *I = AS->getIdx();
      if (!B->getType()->isPointerType()) std::swap(B, I);
      if (auto *IC = dyn_cast<ImplicitCastExpr>(skipParens(B)); IC && IC->getCastKind() == CK_ArrayToPointerDecay)
        return lvalue(IC->getSubExpr()) + "[" + idx(I) + "]";
      GPtr P = ptr(B);
      if (P.Bad) return "v_bad";
      return deref(P, expr(I), I->getType(), E->getType(), E->getExprLoc());
    }
    if (auto *ME = dyn_cast<MemberExpr>(E)) {
      auto *F = dyn_cast<FieldDecl>(ME->getMemberDecl());
      QualType BT = ME->isArrow() ? ME->getBase()->getType()->getPointeeType() : ME->getBase()->getType();
      std::string B;
      if (ME->isArrow()) {
        GPtr P = ptr(ME->getBase());
        if (P.Bad) return "v_bad";
        B = deref(P, "", QualType(), BT, E->getExprLoc());
      } else
        B = lvalue(ME->getBase());
      return member(B, BT, F);
    }
    if (auto *CL = dyn_cast<CompoundLiteralExpr>(E)) return expr(CL->getInitializer());
    // a member of a value: f(x).y
    if (auto *MT = dyn_cast<MaterializeTemporaryExpr>(E)) return "(" + expr(MT->getSubExpr()) + ")";
    if (E->isPRValue()) return "(" + expr(E) + ")";
    err(E->getExprLoc(), "unsupported lvalue in device code");
    return "v_bad";
  }
  std::string member(const std::string &B, QualType BT, const FieldDecl *F) {
    if (!F) return B;
    auto *RT = BT.getCanonicalType()->getAs<RecordType>();
    if (RT && !vecName(RT->getDecl()).empty()) {
      if (isMatrix(BT)) return B; // .c: the matrix's columns
      if (isPackedFormat(RT->getDecl())) return B; // .bits: the word(s)
      return B + "." + F->getName().str();
    }
    return B + "." + ident("m_" + F->getName().str());
  }

  // ---- expressions
  std::string expr(const Expr *E) {
    if (!E) return "0";
    E = skipParens(E);
    std::string F;
    if (fold(E, F)) return F;
    if (auto *IL = dyn_cast<IntegerLiteral>(E)) return intLit(llvm::APSInt(IL->getValue(), !E->getType()->isSignedIntegerType()), E->getType());
    if (auto *CL = dyn_cast<CharacterLiteral>(E)) return intLit(llvm::APSInt::get(CL->getValue()), E->getType());
    if (auto *FL = dyn_cast<FloatingLiteral>(E)) return floatLit(FL->getValue(), E->getType());
    if (isa<CXXBoolLiteralExpr>(E)) return cast<CXXBoolLiteralExpr>(E)->getValue() ? "true" : "false";
    if (isa<StringLiteral>(E)) {
      err(E->getExprLoc(), "strings are not supported in device code");
      return "0";
    }
    if (auto *DR = dyn_cast<DeclRefExpr>(E)) {
      if (auto *EC = dyn_cast<EnumConstantDecl>(DR->getDecl())) return intLit(EC->getInitVal(), E->getType());
      return lvalue(E);
    }
    if (auto *P = dyn_cast<ParenExpr>(E)) return "(" + expr(P->getSubExpr()) + ")";
    if (auto *UO = dyn_cast<UnaryOperator>(E)) return unary(UO);
    if (auto *CAO = dyn_cast<CompoundAssignOperator>(E)) return compoundAssign(CAO);
    if (auto *BO = dyn_cast<BinaryOperator>(E)) return binary(BO);
    if (auto *CO = dyn_cast<ConditionalOperator>(E)) {
      if (E->getType()->isPointerType()) return ptrValue(E);
      return "(" + cond(CO->getCond()) + " ? " + expr(CO->getTrueExpr()) + " : " + expr(CO->getFalseExpr()) + ")";
    }
    if (auto *CE = dyn_cast<CastExpr>(E)) return castExpr(CE);
    if (auto *C = dyn_cast<CallExpr>(E)) return call(C);
    if (auto *ME = dyn_cast<MemberExpr>(E)) return lvalue(ME);
    if (auto *AS = dyn_cast<ArraySubscriptExpr>(E)) return lvalue(AS);
    if (auto *IL = dyn_cast<InitListExpr>(E)) return initExpr(IL, E->getType());
    if (auto *CL = dyn_cast<CompoundLiteralExpr>(E)) return initExpr(CL->getInitializer(), E->getType());
    if (auto *UE = dyn_cast<UnaryExprOrTypeTraitExpr>(E)) {
      Expr::EvalResult ER;
      if (UE->EvaluateAsInt(ER, Ctx)) return intLit(ER.Val.getInt(), E->getType());
    }
    if (isa<ImplicitValueInitExpr>(E)) return zero(E->getType(), E->getExprLoc());
    if (auto *AE = dyn_cast<AtomicExpr>(E)) return atomic(AE);
    if (auto *SE = dyn_cast<StmtExpr>(E)) {
      err(SE->getExprLoc(), "statement expressions are not supported in device code");
      return "0";
    }
    if (auto *CE = dyn_cast<ConstantExpr>(E)) return expr(CE->getSubExpr());
    err(E->getExprLoc(), std::string("unsupported expression in device code (") + E->getStmtClassName() + ")");
    return "0";
  }

  // A pointer as a value: global pointers only.
  std::string ptrValue(const Expr *E) {
    GPtr P = ptr(E);
    if (P.Bad) return "0ul";
    if (P.S != GPtr::Global) {
      err(E->getExprLoc(), "pointers to local or workgroup memory can only be used directly in device code (not "
                           "stored, returned or converted)");
      return "0ul";
    }
    return P.Off;
  }

  std::string unary(const UnaryOperator *UO) {
    const Expr *S = UO->getSubExpr();
    switch (UO->getOpcode()) {
    case UO_Minus: return "(-" + expr(S) + ")";
    case UO_Plus: return expr(S);
    case UO_Not: return "(~" + expr(S) + ")";
    case UO_LNot: return "int(!" + cond(S) + ")";
    case UO_Deref: case UO_Real: case UO_Imag: return lvalue(UO);
    case UO_AddrOf: return ptrValue(UO);
    case UO_Extension: return expr(S);
    case UO_PreInc: case UO_PreDec: case UO_PostInc: case UO_PostDec: {
      bool Inc = UO->isIncrementOp(), Prefix = UO->isPrefix();
      if (S->getType()->isPointerType()) return ptrIncDec(UO);
      std::string L = lvalue(S), T = type(S->getType(), UO->getExprLoc());
      if (isSmall(S->getType()) || T == "float16_t") { // no ++ on 8-bit values in GLSL: spell it out
        std::string Op = Inc ? " + " : " - ";
        if (Prefix) return "(" + L + " = " + T + "(" + L + Op + T + "(1)))";
        std::string Tm = tmp();
        pre(T + " " + Tm + " = " + L + ";");
        pre(L + " = " + T + "(" + Tm + Op + T + "(1));");
        return Tm;
      }
      return Prefix ? (Inc ? "++" : "--") + L : L + (Inc ? "++" : "--");
    }
    default: break;
    }
    err(UO->getExprLoc(), "unsupported operator in device code");
    return "0";
  }
  std::string ptrIncDec(const UnaryOperator *UO) {
    const Expr *S = skipParens(UO->getSubExpr());
    auto *DR = dyn_cast<DeclRefExpr>(S);
    auto *VD = DR ? dyn_cast<VarDecl>(DR->getDecl()) : nullptr;
    if (!VD || !PtrVars.count(VD)) {
      err(UO->getExprLoc(), "only pointer variables can be incremented in device code");
      return "0";
    }
    GPtr &P = PtrVars[VD];
    std::string V = name(VD), Op = UO->isIncrementOp() ? "+" : "-";
    std::string Step = P.S == GPtr::Global ? std::to_string(sizeOf(VD->getType()->getPointeeType())) + "ul" : "1";
    if (UO->isPrefix()) return "(" + V + " " + Op + "= " + Step + ")";
    return "((" + V + " " + Op + "= " + Step + ") " + (Op == "+" ? "-" : "+") + " " + Step + ")";
  }

  std::string binary(const BinaryOperator *BO) {
    const Expr *A = BO->getLHS(), *B = BO->getRHS();
    BinaryOperatorKind Op = BO->getOpcode();
    if (Op == BO_Assign) return assign(BO);
    if (Op == BO_Comma) return "(" + expr(A) + ", " + expr(B) + ")";
    if (Op == BO_LAnd || Op == BO_LOr) return "int(" + cond(BO) + ")";
    if (BO->getType()->isPointerType()) return ptrValue(BO);
    if (A->getType()->isPointerType() && B->getType()->isPointerType()) {
      GPtr P = ptr(A), Q = ptr(B);
      if (P.Bad || Q.Bad) return "0";
      if (P.S != Q.S || (P.S != GPtr::Global && P.Base != Q.Base)) {
        err(BO->getExprLoc(), "these pointers point into different arrays in device code");
        return "0";
      }
      if (Op == BO_Sub) {
        std::string RT = type(BO->getType(), BO->getExprLoc());
        if (P.S == GPtr::Global)
          return RT + "(int64_t(" + P.Off + " - " + Q.Off + ") / " + std::to_string(sizeOf(A->getType()->getPointeeType())) + "l)";
        return RT + "(" + P.Off + " - " + Q.Off + ")";
      }
      return "int(" + P.Off + " " + BO->getOpcodeStr().str() + " " + Q.Off + ")";
    }
    if (BO->isComparisonOp()) {
      if (A->getType()->isPointerType() || B->getType()->isPointerType()) {
        std::string X = A->getType()->isPointerType() ? ptrValue(A) : expr(A);
        std::string Y = B->getType()->isPointerType() ? ptrValue(B) : expr(B);
        return "int(" + X + " " + BO->getOpcodeStr().str() + " " + Y + ")";
      }
      return "int(" + expr(A) + " " + BO->getOpcodeStr().str() + " " + expr(B) + ")";
    }
    std::string X = expr(A), Y = expr(B);
    QualType T = BO->getType();
    if (Op == BO_Rem && T->isSignedIntegerType()) return "koi_rem(" + X + ", " + Y + ")";
    if (Op == BO_Rem && T->isFloatingType()) return "koi_fmod(" + X + ", " + Y + ")";
    if (Op == BO_Shl || Op == BO_Shr) { // GLSL wants matching widths for 64-bit shifts
      std::string LT = type(A->getType(), A->getExprLoc());
      std::string RT = type(B->getType(), B->getExprLoc());
      if (LT != RT) Y = (LT.find("64") != std::string::npos ? "uint(" : "uint(") + Y + ")";
    }
    return "(" + X + " " + BO->getOpcodeStr().str() + " " + Y + ")";
  }

  std::string assign(const BinaryOperator *BO) {
    const Expr *L = BO->getLHS(), *R = BO->getRHS();
    if (L->getType()->isPointerType()) {
      auto *DR = dyn_cast<DeclRefExpr>(skipParens(L));
      auto *VD = DR ? dyn_cast<VarDecl>(DR->getDecl()) : nullptr;
      if (VD && VD->hasLocalStorage() && !AddrTaken.count(VD)) { // a pointer variable
        GPtr P = ptr(R);
        if (P.Bad) return "0";
        auto It = PtrVars.find(VD);
        if (It == PtrVars.end()) {
          err(BO->getExprLoc(), "pointer '" + VD->getName().str() + "' must be initialized where it is declared in device code");
          return "0";
        }
        if (It->second.S != P.S || (P.S != GPtr::Global && It->second.Base != P.Base)) {
          err(BO->getExprLoc(), "pointer '" + VD->getName().str() + "' must always point into the same array in device code "
                                "(or always to global memory)");
          return "0";
        }
        return "(" + name(VD) + " = " + P.Off + ")";
      }
      return "(" + lvalue(L) + " = " + ptrValue(R) + ")";
    }
    std::string LV = lvalue(L);
    return "(" + LV + " = " + expr(R) + ")";
  }

  std::string compoundAssign(const CompoundAssignOperator *CA) {
    const Expr *L = CA->getLHS(), *R = CA->getRHS();
    if (L->getType()->isPointerType()) { // p += n
      auto *DR = dyn_cast<DeclRefExpr>(skipParens(L));
      auto *VD = DR ? dyn_cast<VarDecl>(DR->getDecl()) : nullptr;
      if (!VD || !PtrVars.count(VD)) {
        err(CA->getExprLoc(), "only pointer variables can be advanced in device code");
        return "0";
      }
      GPtr &P = PtrVars[VD];
      bool Sub = CA->getOpcode() == BO_SubAssign;
      if (P.S == GPtr::Global)
        return "(" + name(VD) + (Sub ? " -= " : " += ") + scaled(expr(R), R->getType(), sizeOf(VD->getType()->getPointeeType())) + ")";
      return "(" + name(VD) + (Sub ? " -= " : " += ") + idx(R) + ")";
    }
    std::string LV = lvalue(L), RV = expr(R);
    QualType LT = L->getType(), CT = CA->getComputationLHSType(), RT = CA->getComputationResultType();
    std::string LTy = type(LT, CA->getExprLoc()), CTy = type(CT, CA->getExprLoc());
    BinaryOperatorKind Op = CA->getOpcode();
    std::string OpS = BinaryOperator::getOpcodeStr(BinaryOperator::getOpForCompoundAssignment(Op)).str();
    std::string X = CTy == LTy ? LV : CTy + "(" + LV + ")";
    std::string V;
    BinaryOperatorKind BOp = BinaryOperator::getOpForCompoundAssignment(Op);
    if (BOp == BO_Rem && RT->isSignedIntegerType()) V = "koi_rem(" + X + ", " + RV + ")";
    else if (BOp == BO_Rem && RT->isFloatingType()) V = "koi_fmod(" + X + ", " + RV + ")";
    else {
      if ((BOp == BO_Shl || BOp == BO_Shr) && type(R->getType(), R->getExprLoc()) != CTy) RV = "uint(" + RV + ")";
      V = "(" + X + " " + OpS + " " + RV + ")";
    }
    if (type(RT, CA->getExprLoc()) != LTy) V = LTy + "(" + V + ")";
    if (V == "(" + LV + " " + OpS + " " + RV + ")" && BOp != BO_Rem) return "(" + LV + " " + OpS + "= " + RV + ")";
    return "(" + LV + " = " + V + ")";
  }

  std::string castExpr(const CastExpr *CE) {
    const Expr *S = CE->getSubExpr();
    QualType To = CE->getType();
    switch (CE->getCastKind()) {
    case CK_LValueToRValue:
      if (To->isPointerType()) return ptrValue(CE);
      return expr(S);
    case CK_NoOp: case CK_ToVoid: return expr(S);
    case CK_ArrayToPointerDecay: case CK_NullToPointer: case CK_BitCast: case CK_IntegralToPointer:
      return ptrValue(CE);
    case CK_IntegralCast: case CK_IntegralToFloating: case CK_FloatingToIntegral: case CK_FloatingCast:
    case CK_BooleanToSignedIntegral: {
      if (S->getType()->isBooleanType()) return type(To, CE->getExprLoc()) + "(" + cond(S) + ")";
      return castTo(To, S);
    }
    case CK_IntegralToBoolean: case CK_FloatingToBoolean: case CK_PointerToBoolean: return cond(S);
    case CK_PointerToIntegral: return type(To, CE->getExprLoc()) + "(" + ptrValue(S) + ")";
    case CK_FunctionToPointerDecay: case CK_BuiltinFnToFnPtr: return expr(S);
    default: break;
    }
    err(CE->getExprLoc(), std::string("unsupported conversion in device code (") + CE->getCastKindName() + ")");
    return "0";
  }

  std::string initExpr(const Expr *E, QualType T) {
    E = skipParens(E);
    if (auto *EWC = dyn_cast<ExprWithCleanups>(E)) E = EWC->getSubExpr();
    auto *IL = dyn_cast<InitListExpr>(E);
    if (!IL) {
      if (T->isPointerType()) return ptrValue(E);
      return expr(E);
    }
    if (IL->isStringLiteralInit()) {
      err(E->getExprLoc(), "strings are not supported in device code");
      return "0";
    }
    QualType C = T.getCanonicalType();
    SourceLocation L = E->getExprLoc();
    if (auto *CA = dyn_cast<ConstantArrayType>(C.getTypePtr())) {
      std::string R = type(C, L) + "(";
      uint64_t N = CA->getSize().getZExtValue();
      for (uint64_t i = 0; i < N; ++i) {
        std::string V = i < IL->getNumInits() ? initExpr(IL->getInit(i), CA->getElementType())
                                              : (IL->hasArrayFiller() ? initExpr(IL->getArrayFiller(), CA->getElementType())
                                                                      : zero(CA->getElementType(), L));
        R += (i ? ", " : "") + V;
      }
      return R + ")";
    }
    if (auto *RT = C->getAs<RecordType>()) {
      const RecordDecl *RD = RT->getDecl();
      std::string V = vecName(RD);
      if (!V.empty()) {
        // { { c0, c1, ... } }: a matrix's columns, or a two-word packed format's words
        if (isMatrix(C) || (isPackedFormat(RD) && RD->field_begin()->getType()->isArrayType())) {
          std::string R = V + "(";
          const InitListExpr *In = IL->getNumInits() == 1 ? dyn_cast<InitListExpr>(skipParens(IL->getInit(0))) : nullptr;
          QualType Col = RD->field_begin()->getType()->getAsArrayTypeUnsafe()->getElementType();
          unsigned NC = cast<ConstantArrayType>(RD->field_begin()->getType().getCanonicalType().getTypePtr())->getSize().getZExtValue();
          for (unsigned i = 0; i < NC; ++i)
            R += (i ? ", " : "") + (In && i < In->getNumInits() ? initExpr(In->getInit(i), Col) : zero(Col, L));
          return R + ")";
        }
        std::string R = V + "(";
        unsigned i = 0;
        for (FieldDecl *F : RD->fields()) {
          R += (i ? ", " : "") + (i < IL->getNumInits() ? initExpr(IL->getInit(i), F->getType()) : zero(F->getType(), L));
          ++i;
        }
        return R + ")";
      }
      std::vector<std::string> Vals;
      unsigned i = 0;
      for (FieldDecl *F : RD->getDefinition()->fields()) {
        Vals.push_back(i < IL->getNumInits() ? initExpr(IL->getInit(i), F->getType()) : zero(F->getType(), L));
        ++i;
      }
      return structCtor(RD, Vals, L);
    }
    if (IL->getNumInits() == 1) return initExpr(IL->getInit(0), T);
    if (IL->getNumInits() == 0) return zero(T, L);
    err(L, "unsupported initializer in device code");
    return "0";
  }

  // ---- atomics (C11 builtins)
  // Memory orders other than relaxed are fences around the atomic, under
  // the Vulkan memory model (GL_KHR_memory_scope_semantics), where pointer
  // blocks and shared variables are nonprivate so the fences order them.
  // seq_cst is acquire-release (Vulkan's model has no total order).
  std::string fence(bool Acq, bool Rel) {
    CurFlags |= FlagMemoryModel;
    std::string Sem = Acq && Rel ? "gl_SemanticsAcquireRelease | gl_SemanticsMakeAvailable | gl_SemanticsMakeVisible"
                      : Rel      ? "gl_SemanticsRelease | gl_SemanticsMakeAvailable"
                                 : "gl_SemanticsAcquire | gl_SemanticsMakeVisible";
    return "memoryBarrier(gl_ScopeQueueFamily, gl_StorageSemanticsBuffer | gl_StorageSemanticsShared, " + Sem + ")";
  }
  bool memoryOrder(const Expr *O, int64_t &R) {
    R = 0;
    if (!O) return true;
    Expr::EvalResult ER;
    if (!O->EvaluateAsInt(ER, Ctx)) return false;
    R = ER.Val.getInt().getExtValue();
    return true;
  }
  std::string atomic(const AtomicExpr *A) {
    SourceLocation L = A->getExprLoc();
    int64_t Ord = 0, OrdF = 0;
    if (!memoryOrder(A->getOrder(), Ord) || !memoryOrder(A->isCmpXChg() ? A->getOrderFail() : nullptr, OrdF)) {
      err(L, "an atomic's memory order must be a constant in device code");
      return "0";
    }
    AtomicExpr::AtomicOp Op0 = A->getOp();
    bool IsLoad = Op0 == AtomicExpr::AO__c11_atomic_load || Op0 == AtomicExpr::AO__atomic_load_n;
    bool IsStore = Op0 == AtomicExpr::AO__c11_atomic_store || Op0 == AtomicExpr::AO__atomic_store_n ||
                   Op0 == AtomicExpr::AO__c11_atomic_init;
    auto acq = [](int64_t O) { return O == 1 || O == 2 || O == 4 || O == 5; };
    bool Acq = !IsStore && (acq(Ord) || acq(OrdF)), Rel = !IsLoad && (Ord == 3 || Ord == 4 || Ord == 5);
    if (Rel) pre(fence(false, true) + ";");
    std::string R = atomicOp(A);
    if (!Acq || R == "0") return R;
    std::string T = tmp();
    pre(type(A->getType(), L) + " " + T + " = " + R + ";");
    pre(fence(true, false) + ";");
    return T;
  }
  std::string atomicOp(const AtomicExpr *A) {
    SourceLocation L = A->getExprLoc();
    GPtr P = ptr(A->getPtr());
    if (P.Bad) return "0";
    QualType VT = A->getPtr()->getType()->getPointeeType();
    if (auto *AT = VT->getAs<AtomicType>()) VT = AT->getValueType();
    std::string TY = type(VT, L);
    if (TY == "float") CurFlags |= 0;
    auto val = [&]() { return expr(A->getVal1()); };
    uint64_t Sz = sizeOf(VT);
    if (Sz < 4) { // GLSL has no 8- or 16-bit atomics: compare-and-swap on the word holding it
      if (P.S != GPtr::Global) {
        err(L, "8- and 16-bit atomics on workgroup or local memory are not supported in device code");
        return "0";
      }
      bool Signed = VT->isSignedIntegerType();
      unsigned Op;
      switch (A->getOp()) {
      case AtomicExpr::AO__c11_atomic_load: case AtomicExpr::AO__atomic_load_n: Op = 9; break;
      case AtomicExpr::AO__c11_atomic_init: case AtomicExpr::AO__c11_atomic_store: case AtomicExpr::AO__atomic_store_n:
      case AtomicExpr::AO__c11_atomic_exchange: case AtomicExpr::AO__atomic_exchange_n: Op = 5; break;
      case AtomicExpr::AO__c11_atomic_fetch_add: case AtomicExpr::AO__atomic_fetch_add: Op = 0; break;
      case AtomicExpr::AO__c11_atomic_fetch_sub: case AtomicExpr::AO__atomic_fetch_sub: Op = 1; break;
      case AtomicExpr::AO__c11_atomic_fetch_and: case AtomicExpr::AO__atomic_fetch_and: Op = 2; break;
      case AtomicExpr::AO__c11_atomic_fetch_or: case AtomicExpr::AO__atomic_fetch_or: Op = 3; break;
      case AtomicExpr::AO__c11_atomic_fetch_xor: case AtomicExpr::AO__atomic_fetch_xor: Op = 4; break;
      case AtomicExpr::AO__c11_atomic_fetch_min: case AtomicExpr::AO__atomic_fetch_min: Op = Signed ? 10 : 6; break;
      case AtomicExpr::AO__c11_atomic_fetch_max: case AtomicExpr::AO__atomic_fetch_max: Op = Signed ? 11 : 7; break;
      case AtomicExpr::AO__c11_atomic_compare_exchange_strong: case AtomicExpr::AO__c11_atomic_compare_exchange_weak:
      case AtomicExpr::AO__atomic_compare_exchange_n: Op = 8; break;
      default: err(L, "unsupported atomic operation in device code"); return "0";
      }
      std::string Bits = std::to_string(Sz * 8) + "u";
      std::string Addr = tmp();
      pre("uint64_t " + Addr + " = " + P.Off + ";");
      if (Op == 8) {
        GPtr EP = ptr(A->getVal1());
        if (EP.Bad) return "0";
        std::string ELV = deref(EP, "", QualType(), VT, L), Old = tmp(), Exp = tmp();
        pre("uint " + Exp + " = uint(" + ELV + ") & ((1u << " + Bits + ") - 1u);");
        pre("uint " + Old + " = koi_atomic_sub(" + Addr + ", 8u, uint(" + expr(A->getVal2()) + "), " + Exp + ", " +
            Bits + ");");
        pre("if (" + Old + " != " + Exp + ") " + ELV + " = " + TY + "(" + Old + ");");
        return "(" + Old + " == " + Exp + ")";
      }
      std::string V = Op == 9 ? std::string("0u") : "uint(" + val() + ")";
      return TY + "(koi_atomic_sub(" + Addr + ", " + std::to_string(Op) + "u, " + V + ", 0u, " + Bits + "))";
    }
    std::string LV = deref(P, "", QualType(), VT, L);
    switch (A->getOp()) {
    case AtomicExpr::AO__c11_atomic_init: return "(" + LV + " = " + val() + ")";
    case AtomicExpr::AO__c11_atomic_load: case AtomicExpr::AO__atomic_load_n:
      return TY == "float" ? "atomicAdd(" + LV + ", 0.0)" : "atomicAdd(" + LV + ", " + TY + "(0))";
    case AtomicExpr::AO__c11_atomic_store: case AtomicExpr::AO__atomic_store_n:
      return "atomicExchange(" + LV + ", " + val() + ")";
    case AtomicExpr::AO__c11_atomic_exchange: case AtomicExpr::AO__atomic_exchange_n:
      return "atomicExchange(" + LV + ", " + val() + ")";
    case AtomicExpr::AO__c11_atomic_fetch_add: case AtomicExpr::AO__atomic_fetch_add:
      return "atomicAdd(" + LV + ", " + val() + ")";
    case AtomicExpr::AO__c11_atomic_fetch_sub: case AtomicExpr::AO__atomic_fetch_sub:
      return "atomicAdd(" + LV + ", -" + val() + ")";
    case AtomicExpr::AO__c11_atomic_fetch_and: case AtomicExpr::AO__atomic_fetch_and:
      return "atomicAnd(" + LV + ", " + val() + ")";
    case AtomicExpr::AO__c11_atomic_fetch_or: case AtomicExpr::AO__atomic_fetch_or:
      return "atomicOr(" + LV + ", " + val() + ")";
    case AtomicExpr::AO__c11_atomic_fetch_xor: case AtomicExpr::AO__atomic_fetch_xor:
      return "atomicXor(" + LV + ", " + val() + ")";
    case AtomicExpr::AO__c11_atomic_fetch_min: case AtomicExpr::AO__atomic_fetch_min:
      return "atomicMin(" + LV + ", " + val() + ")";
    case AtomicExpr::AO__c11_atomic_fetch_max: case AtomicExpr::AO__atomic_fetch_max:
      return "atomicMax(" + LV + ", " + val() + ")";
    case AtomicExpr::AO__c11_atomic_compare_exchange_strong: case AtomicExpr::AO__c11_atomic_compare_exchange_weak:
    case AtomicExpr::AO__atomic_compare_exchange_n: {
      GPtr EP = ptr(A->getVal1());
      if (EP.Bad) return "0";
      std::string ELV = deref(EP, "", QualType(), VT, L);
      std::string Old = tmp(), Exp = tmp();
      pre(TY + " " + Exp + " = " + ELV + ";");
      pre(TY + " " + Old + " = atomicCompSwap(" + LV + ", " + Exp + ", " + expr(A->getVal2()) + ");");
      pre("if (" + Old + " != " + Exp + ") " + ELV + " = " + Old + ";");
      return "(" + Old + " == " + Exp + ")";
    }
    default: break;
    }
    err(L, "unsupported atomic operation in device code");
    return "0";
  }

  // ---- textures and samplers
  // The GLSL opaque type of a texture or sampler parameter (separate
  // textures and samplers, combined where they're used).
  std::string handleGlsl(const ValueDecl *P) {
    const HandleInfo *H = declHandle(P);
    if (!H || !H->Kind) {
      err(P->getLocation(), "texture and sampler parameters need a specific type, such as koi_texture2d or koi_sampler");
      return "sampler";
    }
    const std::string &W = H->Wgsl;
    if (H->Kind == PSampler) return W.find("comparison") != std::string::npos ? "samplerShadow" : "sampler";
    static const std::pair<const char *, const char *> Dims[] = {
        {"cube_array", "CubeArray"}, {"2d_array", "2DArray"}, {"multisampled_2d", "2DMS"}, {"cube", "Cube"},
        {"1d", "1D"}, {"2d", "2D"}, {"3d", "3D"}};
    std::string D = "2D";
    for (auto &X : Dims)
      if (W.find(X.first) != std::string::npos) {
        D = X.second;
        break;
      }
    if (H->Kind == PStorageTexture) {
      std::string F = H->Format.empty() ? handleFormat(P) : H->Format;
      char C = H->Chan ? H->Chan : F.find("uint") != std::string::npos ? 'u' : F.find("sint") != std::string::npos ? 'i' : 'f';
      return std::string(C == 'u' ? "u" : C == 'i' ? "i" : "") + "image" + D;
    }
    std::string Pre = W.find("<i32>") != std::string::npos ? "i" : W.find("<u32>") != std::string::npos ? "u" : "";
    return Pre + "texture" + D;
  }
  // A texture or sampler argument: a parameter, named directly.
  std::string handleArg(const Expr *E) {
    E = E->IgnoreParenImpCasts();
    if (auto *DR = dyn_cast<DeclRefExpr>(E))
      if (auto *VD = dyn_cast<VarDecl>(DR->getDecl()); VD && isa<ParmVarDecl>(VD)) return name(VD);
    err(E->getExprLoc(), "textures and samplers can only be passed on as parameters in device code");
    return "v_bad";
  }
  // The GLSL image format qualifier of a WebGPU storage texel format.
  static std::string imageFormat(const std::string &F) {
    if (F == "rgb10a2unorm") return "rgb10_a2";
    if (F == "rgb10a2uint") return "rgb10_a2ui";
    if (F == "rg11b10ufloat") return "r11f_g11f_b10f";
    size_t i = 0;
    while (i < F.size() && (F[i] == 'r' || F[i] == 'g' || F[i] == 'b' || F[i] == 'a')) ++i;
    size_t j = i;
    while (j < F.size() && isdigit((unsigned char)F[j])) ++j;
    std::string Ch = F.substr(0, i), Bits = F.substr(i, j - i), Ty = F.substr(j);
    if (Ch == "bgra" || Ch.empty() || Bits.empty()) return "";
    std::string Suf = Ty == "unorm" ? "" : Ty == "snorm" ? "_snorm" : Ty == "uint" ? "ui" : Ty == "sint" ? "i" : Ty == "float" ? "f" : "?";
    if (Suf == "?") return "";
    return Ch + Bits + Suf;
  }
  // koi_<texture type>_<op>(...) as GLSL; false if N isn't a texture function.
  bool textureCall(const std::string &N, const std::vector<std::string> &A, SourceLocation L, std::string &R) {
    struct TInfo { const char *Name, *Glsl; unsigned Coords; bool Arrayed; };
    static const TInfo Types[] = {
        {"texture2d_array", "2DArray", 2, true}, {"texture_cube_array", "CubeArray", 3, true},
        {"texture_cube", "Cube", 3, false},      {"texture2d_ms", "2DMS", 2, false},
        {"texture1d", "1D", 1, false},           {"texture2d", "2D", 2, false},
        {"texture3d", "3D", 3, false},
    };
    if (N.compare(0, 4, "koi_") != 0) return false;
    std::string Rest = N.substr(4);
    bool Depth = false, Storage = false;
    if (Rest.compare(0, 6, "depth_") == 0) Depth = true, Rest = Rest.substr(6);
    else if (Rest.compare(0, 8, "storage_") == 0 || Rest.compare(0, 9, "istorage_") == 0 || Rest.compare(0, 9, "ustorage_") == 0)
      Storage = true, Rest = Rest.substr(Rest.find('_') + 1);
    else if (Rest.compare(0, 8, "itexture") == 0 || Rest.compare(0, 8, "utexture") == 0)
      Rest = Rest.substr(1);
    const TInfo *T = nullptr;
    for (auto &X : Types)
      if (Rest.compare(0, strlen(X.Name), X.Name) == 0 && Rest.size() > strlen(X.Name) && Rest[strlen(X.Name)] == '_') {
        T = &X;
        break;
      }
    if (!T) return false;
    std::string Op = Rest.substr(strlen(T->Name) + 1), D = T->Glsl;
    auto a = [&](size_t i) { return i < A.size() ? A[i] : std::string("0"); };
    std::string Pre = N.find("koi_i") == 0 ? "i" : N.find("koi_u") == 0 ? "u" : "";
    std::string S = Pre + "sampler" + D + "(" + a(0) + ", " + a(1) + ")";
    std::string SS = "sampler" + D + "Shadow(" + a(0) + ", " + a(1) + ")";
    std::string Fc = T->Coords == 1 ? "float" : "vec" + std::to_string(T->Coords);
    // coordinates for sampling (a(2), with the layer a(3) for arrays) and the
    // index of the first argument after them
    std::string C = T->Arrayed ? "vec" + std::to_string(T->Coords + 1) + "(" + a(2) + ", float(" + a(3) + "))" : a(2);
    size_t K = T->Arrayed ? 4 : 3;
    std::string Ic = T->Arrayed ? "ivec3(" + a(1) + ", " + a(2) + ")" : a(1);
    size_t KL = T->Arrayed ? 3 : 2; // after load/store coordinates
    std::string Sfx = Depth ? ".x" : "";
    auto size = [&](const std::string &Q) {
      if (T->Coords == 1) return "uint(" + Q + ")";
      if (D == "3D") return "uvec3(" + Q + ")";
      if (T->Arrayed) return "uvec2((" + Q + ").xy)";
      return "uvec2(" + Q + ")";
    };
    if (Storage) {
      if (Op == "load") R = "imageLoad(" + a(0) + ", " + Ic + ")";
      else if (Op == "store") R = "imageStore(" + a(0) + ", " + Ic + ", " + a(KL) + ")";
      else if (Op == "dimensions") R = size("imageSize(" + a(0) + ")");
      else if (Op == "num_layers") R = "uint(imageSize(" + a(0) + ").z)";
      else return false;
      return true;
    }
    if (D == "2DMS") {
      if (Op == "load") R = "texelFetch(" + a(0) + ", " + a(1) + ", " + a(2) + ")" + Sfx;
      else if (Op == "dimensions") R = "uvec2(textureSize(" + a(0) + "))";
      else if (Op == "num_samples") R = "uint(textureSamples(" + a(0) + "))";
      else return false;
      return true;
    }
    if (Op == "sample") R = "texture(" + S + ", " + C + ")" + Sfx;
    else if (Op == "sample_bias") R = "texture(" + S + ", " + C + ", " + a(K) + ")";
    else if (Op == "sample_level") R = "textureLod(" + S + ", " + C + ", float(" + a(K) + "))" + Sfx;
    else if (Op == "sample_grad") R = "textureGrad(" + S + ", " + C + ", " + a(K) + ", " + a(K + 1) + ")";
    else if (Op == "gather") R = Depth ? "textureGather(" + S + ", " + C + ")" : "textureGather(" + S + ", " + C + ", int(" + a(K) + "))";
    else if (Op == "load") R = "texelFetch(" + a(0) + ", " + Ic + ", " + a(KL) + ")" + Sfx;
    else if (Op == "dimensions") R = size("textureSize(" + a(0) + ", 0)");
    else if (Op == "dimensions_level") R = size("textureSize(" + a(0) + ", " + a(1) + ")");
    else if (Op == "num_levels") R = "uint(textureQueryLevels(" + a(0) + "))";
    else if (Op == "num_layers") R = "uint(textureSize(" + a(0) + ", 0).z)";
    else if (Depth && (Op == "sample_compare" || Op == "sample_compare_level" || Op == "gather_compare")) {
      std::string Ref = a(K);
      std::string Sc;
      if (D == "2D") Sc = "vec3(" + a(2) + ", " + Ref + ")";
      else if (D == "Cube") Sc = "vec4(" + a(2) + ", " + Ref + ")";
      else Sc = C; // arrays: the reference goes separately or in .w
      if (D == "2DArray") Sc = "vec4(" + a(2) + ", float(" + a(3) + "), " + Ref + ")";
      bool Sep = D == "CubeArray";
      if (Op == "gather_compare") R = "textureGather(" + SS + ", " + (Sep ? C : Fc == "vec2" && D == "2D" ? a(2) : C) + ", " + Ref + ")";
      else if (Sep) R = "texture(" + SS + ", " + C + ", " + Ref + ")";
      else if (Op == "sample_compare_level") {
        std::string Z = D == "Cube" ? "vec3(0.0)" : "vec2(0.0)";
        R = "textureGrad(" + SS + ", " + Sc + ", " + Z + ", " + Z + ")";
      } else R = "texture(" + SS + ", " + Sc + ")";
      if (Op == "gather_compare" && D == "Cube") R = "textureGather(" + SS + ", " + a(2) + ", " + Ref + ")";
      if (Op == "gather_compare" && D == "2DArray") R = "textureGather(" + SS + ", " + C + ", " + Ref + ")";
    } else {
      err(L, "'" + N + "' is not supported on Vulkan yet");
      R = "vec4(0.0)";
    }
    return true;
  }

  // ---- calls
  std::string translateTemplate(const std::string &FnName, std::string T) {
    // A few built-ins have no direct WGSL spelling in GLSL.
    static const std::map<std::string, std::string> Over = {
        {"koi_workgroup_barrier", "memoryBarrierShared(), barrier()"},
        {"__koi_workgroup_uniform_barrier", "memoryBarrierShared(), barrier()"},
        {"koi_storage_barrier", "memoryBarrier(), barrier()"},
        {"koi_f32_as_u32", "floatBitsToUint($0)"}, {"koi_f32_as_i32", "floatBitsToInt($0)"},
        {"koi_u32_as_f32", "uintBitsToFloat($0)"}, {"koi_i32_as_f32", "intBitsToFloat($0)"},
        // byte and 16-bit vectors are real vectors in GLSL (packed u32s in WGSL)
        {"koi_u8_4_make", "u8vec4(uvec4($0, $1, $2, $3))"}, {"koi_u8_4_pack", "u8vec4($0)"},
        {"koi_u8_4_unpack", "uvec4($0)"}, {"koi_i8_4_make", "i8vec4(ivec4($0, $1, $2, $3))"},
        {"koi_i8_4_pack", "i8vec4($0)"}, {"koi_i8_4_unpack", "ivec4($0)"},
        {"koi_u16_2_make", "u16vec2(uvec2($0, $1))"}, {"koi_u16_2_pack", "u16vec2($0)"},
        {"koi_u16_2_unpack", "uvec2($0)"}, {"koi_i16_2_make", "i16vec2(ivec2($0, $1))"},
        {"koi_i16_2_pack", "i16vec2($0)"}, {"koi_i16_2_unpack", "ivec2($0)"},
        {"koi__frexp_e", "koi_frexp_e($0)"},
    };
    auto It = Over.find(FnName);
    if (It != Over.end()) return It->second;
    struct R { const char *From, *To; };
    static const R Reps[] = {
        {"vec2<f32>", "vec2"}, {"vec3<f32>", "vec3"}, {"vec4<f32>", "vec4"},
        {"vec2<i32>", "ivec2"}, {"vec3<i32>", "ivec3"}, {"vec4<i32>", "ivec4"},
        {"vec2<u32>", "uvec2"}, {"vec3<u32>", "uvec3"}, {"vec4<u32>", "uvec4"},
        {"vec2<f16>", "f16vec2"}, {"vec3<f16>", "f16vec3"}, {"vec4<f16>", "f16vec4"},
        {"vec2<bool>", "bvec2"}, {"vec3<bool>", "bvec3"}, {"vec4<bool>", "bvec4"},
        {"mat2x2<f32>", "mat2"}, {"mat3x3<f32>", "mat3"}, {"mat4x4<f32>", "mat4"},
        {"countOneBits(", "koi_count_one_bits("}, {"firstLeadingBit(", "koi_first_leading_bit("},
        {"firstTrailingBit(", "koi_first_trailing_bit("},
        {"reverseBits(", "bitfieldReverse("}, {"extractBits(", "koi_extract_bits("}, {"insertBits(", "koi_insert_bits("},
        {"inverseSqrt(", "inversesqrt("}, {"atan2(", "atan("}, {"round(", "roundEven("},
        {"pack4x8unorm(", "packUnorm4x8("}, {"pack4x8snorm(", "packSnorm4x8("},
        {"unpack4x8unorm(", "unpackUnorm4x8("}, {"unpack4x8snorm(", "unpackSnorm4x8("},
        {"pack2x16unorm(", "packUnorm2x16("}, {"pack2x16snorm(", "packSnorm2x16("},
        {"unpack2x16unorm(", "unpackUnorm2x16("}, {"unpack2x16snorm(", "unpackSnorm2x16("},
        {"pack2x16float(", "packHalf2x16("}, {"unpack2x16float(", "unpackHalf2x16("},
        {"dpdxFine(", "dFdxFine("}, {"dpdyFine(", "dFdyFine("}, {"dpdxCoarse(", "dFdxCoarse("},
        {"dpdyCoarse(", "dFdyCoarse("}, {"dpdx(", "dFdx("}, {"dpdy(", "dFdy("},
        {"bitcast<u32>(", "koi_bits_u32("}, {"bitcast<i32>(", "koi_bits_i32("}, {"bitcast<f32>(", "koi_bits_f32("},
        {"select(", "koi_select("}, {"saturate(", "koi_saturate("}, {"dot(", "koi_dot("},
    };
    for (auto &Rp : Reps) {
      size_t P = 0;
      std::string F = Rp.From;
      while ((P = T.find(F, P)) != std::string::npos) {
        bool WordStart = P == 0 || !(isalnum((unsigned char)T[P - 1]) || T[P - 1] == '_');
        if (!WordStart) {
          P += F.size();
          continue;
        }
        T.replace(P, F.size(), Rp.To);
        P += strlen(Rp.To);
      }
    }
    // scalar conversions written as WGSL type constructors
    static const R Conv[] = {{"f32(", "float("}, {"f16(", "float16_t("}, {"i32(", "int("}, {"u32(", "uint("}};
    for (auto &Rp : Conv) {
      size_t P = 0;
      std::string F = Rp.From;
      while ((P = T.find(F, P)) != std::string::npos) {
        bool WordStart = P == 0 || !(isalnum((unsigned char)T[P - 1]) || T[P - 1] == '_' || T[P - 1] == '<');
        if (!WordStart) {
          P += F.size();
          continue;
        }
        T.replace(P, F.size(), Rp.To);
        P += strlen(Rp.To);
      }
    }
    return T;
  }

  std::string call(const CallExpr *C) {
    SourceLocation L = C->getExprLoc();
    const FunctionDecl *FD = C->getDirectCallee();
    if (!FD) {
      err(L, "calls through function pointers are not supported in device code");
      return "0";
    }
    Kind K = kindOf(FD);
    if (isEntry(K)) {
      err(L, "kernels and shaders cannot be called from device code");
      return "0";
    }
    if (std::string X = crossBackendCall(FD, BkVulkan); !X.empty()) {
      err(L, X);
      return "0";
    }
    std::string N = FD->getName().str();
    if (N == "__koi_wgsl") {
      err(L, "koiw_wgsl is WebGPU-only: use it in __koiw_ code or under #ifdef __KOI_BACKEND_WEBGPU__");
      return "0";
    }
    if (N == "__koi_glsl") {
      err(L, "koiv_glsl is a statement");
      return "0";
    }
    if (N == "__koi_msl") {
      err(L, "koim_msl is Metal-only: use it in __koim_ code or under #ifdef __KOI_BACKEND_METAL__");
      return "0";
    }
    if (N == "__koi_hlsl") {
      err(L, "koid12_hlsl is Direct3D 12-only: use it in __koid12_ code or under #ifdef __KOI_BACKEND_D3D12__");
      return "0";
    }
    if (N.compare(0, 15, "__koiv_coopmat_") == 0) return coopmatCall(C, N.substr(15), L);
    if (N == "__koiv_emit_vertex") {
      if (CurStage != StageGeometry || CurFn != CurEntry || C->getNumArgs() != 2) {
        err(L, "koiv_emit_vertex is for the body of a __koiv_geometry__ shader");
        return "0";
      }
      const Expr *A = C->getArg(1)->IgnoreImpCasts();
      QualType T = A->getType().getUnqualifiedType();
      if (EmitType.isNull()) EmitType = T;
      else if (!Ctx.hasSameType(EmitType, T)) {
        err(L, "koiv_emit_vertex emits '" + T.getAsString() + "' here but '" + EmitType.getAsString() +
                   "' elsewhere: a geometry shader has one output type");
        return "0";
      }
      return "koi_emit(" + expr(A) + ")";
    }
    if (N == "__c11_atomic_thread_fence" || N == "atomic_thread_fence") {
      int64_t O = 0;
      if (C->getNumArgs() != 1 || !memoryOrder(C->getArg(0), O)) {
        err(L, "atomic_thread_fence's memory order must be a constant in device code");
        return "0";
      }
      if (O == 0) return "0";
      bool Acq = O == 1 || O == 2 || O == 4 || O == 5, Rel = O == 3 || O == 4 || O == 5;
      return fence(Acq, Rel);
    }
    if (N == "printf" || N == "__assert_fail" || N == "__assert_rtn") {
      err(L, N == "printf" ? "printf's result is not available in device code; call it as a statement"
                           : "assert must be used as a statement in device code");
      return "0";
    }
    if (N == "__builtin_expect" && C->getNumArgs() == 2) return expr(C->getArg(0));
    if (N == "koi_arena_alloc" && C->getNumArgs() == 2) {
      // The host's koi_arena_alloc, on 64-bit addresses (state: next, end, start).
      std::string AT = type(C->getArg(0)->getType(), L);
      std::string Name = "koi_arena_alloc_" + AT;
      if (KpDone.insert(Name).second) {
        std::set<std::string> Saved;
        Saved.swap(CurDeps);
        std::string K = kp(Ctx.UnsignedIntTy, L);
        std::string D = joinDeps();
        Saved.swap(CurDeps);
        D += (D.empty() ? "" : ",") + AT;
        Out.GlslItems.push_back(
            {Name, D,
             "uint64_t " + Name + "(" + AT + " a, uint size) {\n"
             "  if (a.m_state == 0ul) return 0ul;\n"
             "  uint sz = (size + 15u) & ~15u;\n"
             "  uint o = atomicAdd(" + K + "(koi_addr(a.m_state)).v, sz);\n"
             "  uint e = atomicAdd(" + K + "(koi_addr(a.m_state + 4ul)).v, 0u);\n"
             "  if (o > e || sz > e - o) return 0ul;\n"
             "  return a.m_arena - uint64_t(" + K + "(koi_addr(a.m_state + 8ul)).v) + uint64_t(o);\n"
             "}\n",
             0, ""});
      }
      CurDeps.insert(Name);
      return Name + "(" + expr(C->getArg(0)) + ", " + expr(C->getArg(1)) + ")";
    }
    std::string Intr;
    bool IsIntr = hasAnnotation(FD, NIntrinsic, &Intr);
    if (!onDevice(K) && !IsIntr) {
      std::string R;
      if (libm(C, FD, R)) return R;
      err(L, FD->getBuiltinID() ? "'" + N + "' is not supported in device code"
                                : "cannot call host function '" + N + "' from device code");
      return "0";
    }
    if (FD->isVariadic()) {
      err(L, "variadic functions are not supported in device code");
      return "0";
    }
    if (IsIntr) {
      std::vector<std::string> A;
      for (unsigned i = 0; i < C->getNumArgs(); ++i) {
        const Expr *Arg = C->getArg(i);
        if (isHandleType(Arg->getType())) {
          A.push_back(handleArg(Arg));
          continue;
        }
        A.push_back(Arg->getType()->isPointerType() ? ptrValue(Arg) : expr(Arg));
      }
      {
        std::string TR;
        if (textureCall(N, A, L, TR)) return TR;
      }
      if (N == "koi_discard") return "koi_discard()";
      if (N.rfind("koi_color_attachment_read", 0) == 0) { // an input attachment (attachmentReads)
        auto I = C->getNumArgs() ? C->getArg(0)->getIntegerConstantExpr(Ctx) : std::nullopt;
        if (!I || *I < 0 || *I >= 8) {
          err(L, N + "'s attachment is a constant from 0 to 7");
          return "vec4(0.0)";
        }
        CurFlags |= FlagAttachmentRead;
        return "subpassLoad(koi_ca" + std::to_string(I->getExtValue()) + ")";
      }
      std::string T = translateTemplate(N, Intr.substr(strlen(NIntrinsic) + 1)), R;
      {
        std::string SwErr;
        T = swizzleTemplate(N, T, C, Ctx, 'g', SwErr);
        if (!SwErr.empty()) err(L, SwErr);
      }
      if (T.compare(0, 8, "subgroup") == 0) CurFlags |= FlagSubgroups;
      if (T.find("texture") != std::string::npos) {
        err(L, "'" + N + "' is not supported on Vulkan yet");
        return "0";
      }
      for (size_t i = 0; i < T.size(); ++i) {
        if (T[i] == '$' && i + 1 < T.size() && isdigit((unsigned char)T[i + 1])) {
          unsigned K2 = T[++i] - '0';
          R += K2 < A.size() ? "(" + A[K2] + ")" : "0";
        } else R += T[i];
      }
      return R;
    }
    // A device function: an instance for the storage of its pointer arguments.
    std::vector<GPtr> PA;
    std::vector<std::string> A;
    bool Bad = false;
    for (unsigned i = 0; i < C->getNumArgs(); ++i) {
      const Expr *Arg = C->getArg(i);
      QualType PT = i < FD->getNumParams() ? FD->getParamDecl(i)->getType() : Arg->getType();
      if (isHandleType(PT)) {
        A.push_back(handleArg(Arg));
        continue;
      }
      if (PT->isPointerType()) {
        GPtr P = ptr(Arg);
        if (P.Bad) Bad = true;
        if ((P.S == GPtr::Local || P.S == GPtr::Shared) && !sameElem(P.Elem, PT->getPointeeType())) {
          err(Arg->getExprLoc(), "pointer argument points to '" + P.Elem.getAsString() + "' but the parameter to '" +
                                     PT->getPointeeType().getAsString() + "'");
          Bad = true;
        }
        PA.push_back(P);
        if (P.S == GPtr::Local) {
          A.push_back(P.Base);
          A.push_back("int(" + P.Off + ")");
        } else
          A.push_back(P.S == GPtr::Global ? P.Off : "int(" + P.Off + ")");
        continue;
      }
      A.push_back(expr(Arg));
    }
    if (Bad) return "0";
    const FunctionDecl *Def = FD->getDefinition();
    std::string Key, Name = fnName(FD);
    bool AllGlobal = true;
    for (auto &P : PA) {
      if (P.S != GPtr::Global) AllGlobal = false;
      Key += P.S == GPtr::Global ? "G|" : P.S == GPtr::Local ? "L:" + P.ArrType + "|" : "S:" + P.Base + "|";
    }
    if (!AllGlobal) {
      if (!Def) {
        err(L, "pointers to local or workgroup memory can't be passed to '" + N +
                   "', which is defined in another file (only global pointers can)");
        return "0";
      }
      Name += "_i" + hex8(llvm::xxh3_64bits(Key)) + (FD->getFormalLinkage() == Linkage::External ? "_t" + Out.TuHash : "");
    }
    if (Def && InstDone.insert(Name).second) Queue.push_back({Def, PA, Name});
    if (FD->getFormalLinkage() == Linkage::External && !Def) Out.UsedExtern.insert(N);
    if (FD->getFormalLinkage() == Linkage::External && AllGlobal) Out.UsedExtern.insert(N);
    CurDeps.insert(Name);
    std::string Args;
    for (size_t i = 0; i < A.size(); ++i) Args += (i ? ", " : "") + A[i];
    return Name + "(" + Args + ")";
  }

  bool libm(const CallExpr *C, const FunctionDecl *FD, std::string &R) {
    std::string N = FD->getName().str();
    if (N.compare(0, 10, "__builtin_") == 0) N = N.substr(10);
    if (N == "__sincosf") N = "sincosf";
    static const std::map<std::string, std::string> M = {
        {"fabsf", "abs"},   {"floorf", "floor"}, {"ceilf", "ceil"},   {"truncf", "trunc"},  {"rintf", "roundEven"},
        {"nearbyintf", "roundEven"}, {"fminf", "min"}, {"fmaxf", "max"}, {"abs", "abs"},
        {"sqrtf", "sqrt"},  {"sinf", "sin"},     {"cosf", "cos"},     {"tanf", "tan"},      {"asinf", "asin"},
        {"acosf", "acos"},  {"atanf", "atan"},   {"atan2f", "atan"},  {"sinhf", "sinh"},    {"coshf", "cosh"},
        {"tanhf", "tanh"},  {"asinhf", "asinh"}, {"acoshf", "acosh"}, {"atanhf", "atanh"},  {"expf", "exp"},
        {"exp2f", "exp2"},  {"logf", "log"},     {"log2f", "log2"},   {"powf", "pow"},
        {"fabs", "abs"},    {"floor", "floor"},  {"ceil", "ceil"},    {"trunc", "trunc"},   {"sqrt", "sqrt"},
        {"fmin", "min"},    {"fmax", "max"},     {"fmaf", "fma"},     {"fma", "fma"},
        {"ldexpf", "ldexp"}, {"copysignf", "koi_copysign"},
        {"labs", "abs"},    {"llabs", "abs"},
    };
    auto arg = [&](unsigned i) { return i < C->getNumArgs() ? expr(C->getArg(i)) : std::string("0"); };
    // pointer arguments (frexp, modf, sincos): the lvalue they point at
    auto out = [&](unsigned i) -> std::string {
      if (i >= C->getNumArgs()) return "v_bad";
      GPtr P = ptr(C->getArg(i));
      if (P.Bad) return "v_bad";
      return deref(P, "", QualType(), C->getArg(i)->getType()->getPointeeType(), C->getExprLoc());
    };
    // No GLSL built-in: the koi.h implementation (a formula or an exact
    // function), as for WGSL.
    static const std::map<std::string, std::string> Impl = {
        {"expm1f", "koi__expm1f"},     {"log10f", "koi__log10f"},     {"log1pf", "koi__log1pf"},
        {"cbrtf", "koi__cbrtf"},       {"hypotf", "koi__hypotf"},     {"roundf", "koi__roundf"},
        {"fmodf", "koi__fmodf"},       {"remainderf", "koi__remainderf"}, {"nextafterf", "koi__nextafterf"},
        {"fdimf", "koi__fdimf"},
    };
    if (auto I = Impl.find(N); I != Impl.end()) {
      const FunctionDecl *F = nullptr;
      for (auto *D : Ctx.getTranslationUnitDecl()->lookup(&Ctx.Idents.get(I->second)))
        if (auto *FD2 = dyn_cast<FunctionDecl>(D); FD2 && FD2->getDefinition()) F = FD2->getDefinition();
      if (!F) return false;
      std::string Name = fnName(F);
      if (InstDone.insert(Name).second) Queue.push_back({F, {}, Name});
      CurDeps.insert(Name);
      std::string A;
      for (unsigned i = 0; i < C->getNumArgs(); ++i) A += (i ? ", " : "") + expr(C->getArg(i));
      R = Name + "(" + A + ")";
      return true;
    }
    // bit tests: exact whatever the compiler assumes about NaN and infinity
    static const std::map<std::string, std::string> Pred = {
        {"isnan", "int((floatBitsToUint($0) & 0x7fffffffu) > 0x7f800000u)"},
        {"isinf", "int((floatBitsToUint($0) & 0x7fffffffu) == 0x7f800000u)"},
        {"isfinite", "int((floatBitsToUint($0) & 0x7fffffffu) < 0x7f800000u)"},
        {"isnormal", "int(((floatBitsToUint($0) & 0x7fffffffu) - 0x00800000u) < 0x7f000000u)"},
        {"signbit", "int(floatBitsToUint($0) >> 31u)"}, {"signbitf", "int(floatBitsToUint($0) >> 31u)"},
    };
    auto subst = [&](const std::string &T) {
      std::string O;
      for (size_t i = 0; i < T.size(); ++i)
        if (T[i] == '$' && i + 1 < T.size() && isdigit((unsigned char)T[i + 1])) O += "(" + arg(T[++i] - '0') + ")";
        else O += T[i];
      return O;
    };
    if (auto P = Pred.find(N); P != Pred.end()) {
      R = subst(P->second);
      return true;
    }
    if (N == "frexpf") {
      R = "frexp(" + arg(0) + ", " + out(1) + ")";
      return true;
    }
    if (N == "modff") {
      R = "modf(" + arg(0) + ", " + out(1) + ")";
      return true;
    }
    if (N == "sincosf") {
      std::string X = tmp();
      pre("float " + X + " = " + arg(0) + ";");
      R = "(" + out(1) + " = sin(" + X + "), " + out(2) + " = cos(" + X + "))";
      return true;
    }
    auto It = M.find(N);
    if (It == M.end()) return false;
    std::string A;
    for (unsigned i = 0; i < C->getNumArgs(); ++i) A += (i ? ", " : "") + expr(C->getArg(i));
    R = It->second + "(" + A + ")";
    return true;
  }

  // ---- printf and assert
  static unsigned fnv(const std::string &S) {
    uint32_t H = 2166136261u;
    for (unsigned char C : S) H = (H ^ C) * 16777619u;
    return H;
  }
  unsigned addFmt(unsigned Kind, const std::string &Text, const std::string &File, unsigned Line, const std::string &Func) {
    FmtInfo F;
    F.Kind = Kind, F.Text = Text, F.File = File, F.Line = Line, F.Func = Func;
    F.Id = fnv(std::to_string(Kind) + "\n" + File + "\n" + std::to_string(Line) + "\n" + Text);
    for (auto &G : Out.Fmts)
      if (G.Id == F.Id) return F.Id;
    Out.Fmts.push_back(F);
    return F.Id;
  }
  void printRecord(unsigned Id, const std::vector<std::string> &Words) {
    CurFlags |= FlagPrint;
    kp(Ctx.UnsignedIntTy, SourceLocation());
    std::string R = tmp();
    pre("uint " + R + " = koi_print_reserve(" + std::to_string(Words.size() + 1) + "u);");
    pre("if (" + R + " != 0xffffffffu) {");
    pre("  koi_print_word(" + R + ", " + std::to_string(Id) + "u);");
    for (size_t i = 0; i < Words.size(); ++i)
      pre("  koi_print_word(" + R + " + " + std::to_string(i + 1) + "u, " + Words[i] + ");");
    pre("}");
  }
  void devicePrintf(const CallExpr *C) {
    SourceLocation L = C->getExprLoc();
    auto *FS = C->getNumArgs() ? dyn_cast<StringLiteral>(C->getArg(0)->IgnoreParenImpCasts()) : nullptr;
    if (!FS || !FS->isOrdinary()) {
      err(L, "printf in device code needs a string literal format");
      return;
    }
    std::string In = FS->getString().str(), Fmt;
    std::vector<std::string> Words;
    unsigned Arg = 1;
    for (size_t i = 0; i < In.size();) {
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
      std::string Len;
      while (i < In.size() && strchr("hlLjztq", In[i])) Len += In[i++];
      if (i >= In.size() || (!Len.empty() && Len != "h" && Len != "hh")) {
        err(L, "unsupported conversion in device printf");
        return;
      }
      char Conv = In[i++];
      std::string Spec = In.substr(S, i - S);
      if (Arg >= C->getNumArgs()) {
        err(L, "printf format '" + Spec + "' has no argument");
        return;
      }
      const Expr *A = C->getArg(Arg++);
      if (Conv == 's') {
        auto *SL = dyn_cast<StringLiteral>(A->IgnoreParenImpCasts());
        if (!SL) {
          err(A->getExprLoc(), "%s in device printf takes only string literals");
          return;
        }
        std::string Lit = SL->getString().str();
        int NN = snprintf(nullptr, 0, Spec.c_str(), Lit.c_str());
        std::string Txt(NN > 0 ? NN : 0, '\0');
        if (NN > 0) snprintf(&Txt[0], NN + 1, Spec.c_str(), Lit.c_str());
        for (char Ch : Txt) Fmt += Ch == '%' ? std::string("%%") : std::string(1, Ch);
        continue;
      }
      Fmt += Spec;
      if (Conv == 'p') {
        std::string V = tmp();
        pre("uint64_t " + V + " = " + ptrValue(A) + ";");
        Words.push_back("uint(" + V + ")");
        Words.push_back("uint(" + V + " >> 32)");
        continue;
      }
      if (strchr("fFeEgGaA", Conv)) {
        const Expr *V = A;
        if (auto *IC = dyn_cast<ImplicitCastExpr>(skipParens(V)); IC && IC->getCastKind() == CK_FloatingCast)
          V = IC->getSubExpr();
        std::string T = tmp();
        pre("uint " + T + " = floatBitsToUint(float(" + expr(V) + "));");
        Words.push_back(T);
        continue;
      }
      std::string T = tmp();
      pre("uint " + T + " = uint(" + expr(A) + ");");
      Words.push_back(T);
    }
    PresumedLoc PL = SM.getPresumedLoc(SM.getExpansionLoc(L));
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
  bool deviceAssert(const Expr *E) {
    const CallExpr *Fail = findCall(E, "__assert_fail");
    bool Apple = !Fail && (Fail = findCall(E, "__assert_rtn"));
    if (!Fail) return false;
    const Expr *Cond = nullptr, *X = skipParens(E);
    if (Apple) {
      auto *CO = dyn_cast<ConditionalOperator>(X);
      auto *BE = CO ? dyn_cast<CallExpr>(CO->getCond()->IgnoreParenImpCasts()) : nullptr;
      if (BE && BE->getBuiltinCallee() == Builtin::BI__builtin_expect && BE->getNumArgs() == 2)
        if (auto *Not = dyn_cast<UnaryOperator>(BE->getArg(0)->IgnoreParenImpCasts()); Not && Not->getOpcode() == UO_LNot)
          Cond = Not->getSubExpr();
    } else if (auto *BO = dyn_cast<BinaryOperator>(X); BO && BO->getOpcode() == BO_Comma && isVoidSizeof(BO->getLHS())) {
      const Expr *R = skipParens(BO->getRHS());
      if (auto *UO = dyn_cast<UnaryOperator>(R); UO && UO->getOpcode() == UO_Extension) R = skipParens(UO->getSubExpr());
      auto *SE = dyn_cast<StmtExpr>(R);
      auto *CS = SE ? SE->getSubStmt() : nullptr;
      auto *If = CS && CS->size() == 1 ? dyn_cast<IfStmt>(CS->body_front()) : nullptr;
      if (If) Cond = If->getCond();
    } else if (auto *CO = dyn_cast<ConditionalOperator>(X)) {
      Cond = CO->getCond();
      if (auto *BO = dyn_cast<BinaryOperator>(skipParens(Cond)); BO && BO->getOpcode() == BO_Comma && isVoidSizeof(BO->getLHS()))
        Cond = BO->getRHS();
    } else if (auto *CE = dyn_cast<CastExpr>(X); CE && CE->getCastKind() == CK_ToVoid) {
      if (auto *BO = dyn_cast<BinaryOperator>(skipParens(CE->getSubExpr())); BO && BO->getOpcode() == BO_LOr)
        Cond = BO->getLHS();
    }
    if (!Cond) return false;
    if (Fail->getNumArgs() != 4) {
      err(E->getExprLoc(), "this form of assert is not supported in device code");
      return true;
    }
    auto *Text = dyn_cast<StringLiteral>(Fail->getArg(Apple ? 3 : 0)->IgnoreParenImpCasts());
    auto *File = dyn_cast<StringLiteral>(Fail->getArg(1)->IgnoreParenImpCasts());
    Expr::EvalResult LineV;
    unsigned Line = Fail->getArg(2)->EvaluateAsInt(LineV, Ctx) ? (unsigned)LineV.Val.getInt().getZExtValue() : 0;
    std::string Func;
    const Expr *FE = Fail->getArg(Apple ? 0 : 3)->IgnoreParenImpCasts();
    if (auto *UO = dyn_cast<UnaryOperator>(FE); UO && UO->getOpcode() == UO_Extension) FE = UO->getSubExpr()->IgnoreParenImpCasts();
    if (auto *PE = dyn_cast<PredefinedExpr>(FE); PE && PE->getFunctionName()) Func = PE->getFunctionName()->getString().str();
    else if (auto *SL = dyn_cast<StringLiteral>(FE)) Func = SL->getString().str();
    unsigned Id = addFmt(1, Text ? Text->getString().str() : "", File ? File->getString().str() : "", Line, Func);
    std::string CS = cond(Cond);
    Lines Saved;
    Saved.swap(Pre);
    printRecord(Id, {"KOI_A0", "KOI_A1", "KOI_A2", "KOI_A3", "KOI_A4", "KOI_A5", "KOI_A6", "KOI_A7", "KOI_A8"});
    Saved.swap(Pre);
    pre("if (!" + CS + ") {");
    for (auto &S : Saved) pre("  " + S);
    pre("}");
    return true;
  }

  // E for its side effects only.
  void effect(const Expr *E) {
    if (E->containsErrors()) return;
    E = skipParens(E);
    if (deviceAssert(E)) return;
    if (auto *C = dyn_cast<CallExpr>(E)) {
      if (auto *FD = C->getDirectCallee(); FD && FD->getName() == "printf") {
        devicePrintf(C);
        return;
      }
      if (auto *FD = C->getDirectCallee(); FD && FD->getName() == "__koi_glsl") {
        inlineGlsl(C);
        return;
      }
    }
    if (auto *CE = dyn_cast<CastExpr>(E); CE && CE->getCastKind() == CK_ToVoid) return effect(CE->getSubExpr());
    if (auto *BO = dyn_cast<BinaryOperator>(E); BO && BO->getOpcode() == BO_Comma) {
      effect(BO->getLHS());
      effect(BO->getRHS());
      return;
    }
    if (!E->HasSideEffects(Ctx) && !isa<CallExpr>(E)) return;
    if (auto *UO = dyn_cast<UnaryOperator>(E); UO && UO->isIncrementDecrementOp() && UO->getSubExpr()->getType()->isPointerType()) {
      pre(ptrIncDec(UO) + ";");
      return;
    }
    if (auto *BO = dyn_cast<BinaryOperator>(E); BO && BO->getOpcode() == BO_Assign && BO->getLHS()->getType()->isPointerType()) {
      pre(assign(BO) + ";");
      return;
    }
    pre(expr(E) + ";");
  }

  // ---- inline GLSL (koiv_glsl statements)
  // The variable named N in scope at the statement At: parameters, then the
  // locals declared before it in the scopes that enclose it.
  const VarDecl *varInScope(const std::string &N, const Stmt *At) {
    std::vector<std::map<std::string, const VarDecl *>> Scopes(1);
    if (auto *FD = dyn_cast_or_null<FunctionDecl>(CurFn))
      for (auto *P : FD->parameters()) Scopes[0][P->getName().str()] = P;
    const VarDecl *Found = nullptr;
    std::function<bool(const Stmt *)> Walk = [&](const Stmt *S) -> bool {
      if (!S) return false;
      if (S == At) {
        for (auto It = Scopes.rbegin(); It != Scopes.rend(); ++It)
          if (auto F = It->find(N); F != It->end()) {
            Found = F->second;
            break;
          }
        return true;
      }
      bool Scope = isa<CompoundStmt>(S) || isa<ForStmt>(S) || isa<IfStmt>(S) || isa<WhileStmt>(S);
      if (Scope) Scopes.emplace_back();
      if (auto *DS = dyn_cast<DeclStmt>(S))
        for (auto *D : DS->decls())
          if (auto *VD = dyn_cast<VarDecl>(D)) Scopes.back()[VD->getName().str()] = VD;
      for (const Stmt *C : S->children())
        if (Walk(C)) return true;
      if (Scope) Scopes.pop_back();
      return false;
    };
    if (auto *FD = dyn_cast_or_null<FunctionDecl>(CurFn)) Walk(FD->getBody());
    return Found;
  }

  // The GLSL meaning of $N (not followed by '[', or a value's [).
  std::string glslName(const std::string &N, const CallExpr *C, SourceLocation L) {
    if (const VarDecl *VD = varInScope(N, C)) {
      QualType T = VD->getType();
      if (isHandleType(T)) {
        err(L, "'$" + N + "' is a texture or sampler, which inline GLSL can't name");
        return "0";
      }
      if (T->isPointerType()) {
        err(L, "'$" + N + "' is a pointer: inline GLSL reads and writes its memory as $" + N + "[i]");
        return "0";
      }
      if (hasAnnotation(VD, NWorkgroup)) return sharedName(VD) + (SharedAddr.count(VD->getCanonicalDecl()) ? "[0]" : "");
      if (VD->hasGlobalStorage()) return constName(VD);
      return AddrTaken.count(VD) && !T->isArrayType() ? name(VD) + "[0]" : name(VD);
    }
    if (N.compare(0, 4, "koi_") == 0)
      if (std::string B = builtin("__koi_builtin_" + N.substr(4)); !B.empty()) return B;
    for (NamedDecl *D : Ctx.getTranslationUnitDecl()->lookup(&Ctx.Idents.get(N))) {
      if (auto *VD = dyn_cast<VarDecl>(D); VD && VD->hasGlobalStorage())
        return hasAnnotation(VD, NWorkgroup) ? sharedName(VD) : constName(VD);
      if (auto *TD = dyn_cast<TypedefNameDecl>(D)) return type(Ctx.getTypedefType(TD), L);
      if (auto *RD = dyn_cast<RecordDecl>(D); RD && RD->getDefinition())
        return type(Ctx.getRecordType(RD->getDefinition()), L);
      if (auto *FD = dyn_cast<FunctionDecl>(D)) {
        Kind K = kindOf(FD);
        if (K != KDevice && K != KHostDevice) {
          err(L, "'$" + N + "' is not a device function");
          return "0";
        }
        if (std::string X = crossBackendCall(FD, BkVulkan); !X.empty()) {
          err(L, X);
          return "0";
        }
        for (auto *P : FD->parameters())
          if (P->getType()->isPointerType() || hasAnnotation(FD, NIntrinsic)) {
            err(L, "'$" + N + "' cannot be called from inline GLSL (" +
                       (hasAnnotation(FD, NIntrinsic) ? "it is a Koi built-in; use the GLSL one" : "it has pointer parameters") + ")");
            return "0";
          }
        return callName(FD, L);
      }
    }
    err(L, "'$" + N + "' does not name a parameter, local variable, built-in, constant, type or device function here");
    return "0";
  }

  // A device function without pointer parameters, named in inline GLSL.
  std::string callName(const FunctionDecl *FD, SourceLocation) {
    const FunctionDecl *Def = FD->getDefinition();
    std::string Name = fnName(FD);
    if (Def && InstDone.insert(Name).second) Queue.push_back({Def, {}, Name});
    if (FD->getFormalLinkage() == Linkage::External) Out.UsedExtern.insert(FD->getName().str());
    CurDeps.insert(Name);
    return Name;
  }

  // koiv_glsl("..."): the text, substituted, as statements here.
  void inlineGlsl(const CallExpr *C) {
    SourceLocation L = C->getExprLoc();
    const Expr *A = C->getNumArgs() == 1 ? C->getArg(0)->IgnoreParenImpCasts() : nullptr;
    auto *SL = dyn_cast_or_null<StringLiteral>(A);
    if (!SL) {
      err(L, "koiv_glsl takes a string literal");
      return;
    }
    std::string T = SL->getString().str();
    std::function<std::string(const std::string &)> Subst = [&](const std::string &T) {
      std::string R;
      for (size_t K = 0; K < T.size();) {
        if (T[K] != '$') {
          R += T[K++];
          continue;
        }
        if (K + 1 < T.size() && T[K + 1] == '$') {
          R += '$';
          K += 2;
          continue;
        }
        size_t E = K + 1;
        while (E < T.size() && (isalnum((unsigned char)T[E]) || T[E] == '_')) ++E;
        std::string N = T.substr(K + 1, E - K - 1);
        if (N.empty()) {
          err(L, "'$' in inline GLSL must name something ($$ is a literal $)");
          return R;
        }
        const VarDecl *VD = varInScope(N, C);
        if (VD && VD->getType()->isPointerType() && !isHandleType(VD->getType())) {
          auto P = PtrVars.find(VD);
          if (E >= T.size() || T[E] != '[' || P == PtrVars.end() || P->second.Bad) {
            err(L, P == PtrVars.end() || P->second.Bad ? "inline GLSL cannot index '$" + N + "': it has no value here"
                                                       : "'$" + N + "' is a pointer: inline GLSL reads and writes its memory as $" + N + "[i]");
            R += "0";
            K = E;
            continue;
          }
          int Depth = 0;
          size_t B = E;
          for (; B < T.size(); ++B)
            if (T[B] == '[') ++Depth;
            else if (T[B] == ']' && --Depth == 0) break;
          if (B == T.size()) {
            err(L, "unclosed '[' in inline GLSL");
            return R;
          }
          std::string Idx = "int(" + Subst(T.substr(E + 1, B - E - 1)) + ")";
          R += deref(P->second, Idx, Ctx.IntTy, VD->getType()->getPointeeType(), L);
          K = B + 1;
          continue;
        }
        R += glslName(N, C, L);
        K = E;
      }
      return R;
    };
    std::string R = Subst(T);
    size_t B = 0;
    while (B <= R.size()) {
      size_t E = R.find('\n', B);
      if (E == std::string::npos) E = R.size();
      std::string Ln = R.substr(B, E - B);
      if (Ln.find_first_not_of(" \t\r") != std::string::npos) pre(Ln);
      B = E + 1;
    }
  }

  // ---- statements
  void flushPre(Lines &O, int D) {
    for (auto &S : Pre) O.push_back(std::string(2 * D, ' ') + S);
    Pre.clear();
  }
  void line(Lines &O, int D, const std::string &S) { O.push_back(std::string(2 * D, ' ') + S); }

  void stmt(const Stmt *S, int D, Lines &O) {
    if (!S) return;
    if (auto *CS = dyn_cast<CompoundStmt>(S)) {
      line(O, D, "{");
      for (auto *B : CS->body()) stmt(B, D + 1, O);
      line(O, D, "}");
      return;
    }
    if (auto *E = dyn_cast<Expr>(S)) {
      effect(E);
      flushPre(O, D);
      return;
    }
    if (auto *DS = dyn_cast<DeclStmt>(S)) {
      for (auto *Dl : DS->decls()) {
        auto *VD = dyn_cast<VarDecl>(Dl);
        if (!VD) continue;
        if (isHandleType(VD->getType())) {
          err(VD->getLocation(), "texture and sampler variables are not supported in device code (pass them as "
                                 "parameters)");
          continue;
        }
        localVar(VD, D, O);
      }
      return;
    }
    if (auto *If = dyn_cast<IfStmt>(S)) {
      std::string C = cond(If->getCond());
      flushPre(O, D);
      line(O, D, "if (" + C + ")");
      block(If->getThen(), D, O);
      if (If->getElse()) {
        line(O, D, "else");
        block(If->getElse(), D, O);
      }
      return;
    }
    if (auto *W = dyn_cast<WhileStmt>(S)) {
      Lines CP;
      std::string C;
      { Lines Saved; Saved.swap(Pre); C = cond(W->getCond()); Saved.swap(Pre); CP = Saved; }
      if (CP.empty()) {
        line(O, D, "while (" + C + ")");
        block(W->getBody(), D, O);
      } else {
        line(O, D, "while (true) {");
        for (auto &L : CP) line(O, D + 1, L);
        line(O, D + 1, "if (!" + C + ") break;");
        block(W->getBody(), D + 1, O);
        line(O, D, "}");
      }
      return;
    }
    if (auto *DW = dyn_cast<DoStmt>(S)) {
      Lines CP;
      std::string C;
      { Lines Saved; Saved.swap(Pre); C = cond(DW->getCond()); Saved.swap(Pre); CP = Saved; }
      if (CP.empty()) {
        line(O, D, "do");
        block(DW->getBody(), D, O);
        line(O, D, "while (" + C + ");");
      } else {
        line(O, D, "while (true) {");
        block(DW->getBody(), D + 1, O);
        for (auto &L : CP) line(O, D + 1, L);
        line(O, D + 1, "if (!" + C + ") break;");
        line(O, D, "}");
      }
      return;
    }
    if (auto *F = dyn_cast<ForStmt>(S)) {
      line(O, D, "{");
      if (F->getInit()) stmt(F->getInit(), D + 1, O);
      std::string C = "true";
      Lines CP, IP;
      if (F->getCond()) { Lines Saved; Saved.swap(Pre); C = cond(F->getCond()); Saved.swap(Pre); CP = Saved; }
      std::string Inc;
      if (F->getInc()) {
        Lines Saved;
        Saved.swap(Pre);
        effect(F->getInc());
        Saved.swap(Pre);
        IP = Saved;
      }
      // the increment as statements run at the end of each iteration and on continue
      if (CP.empty() && IP.size() <= 1 && (IP.empty() || IP[0].find('\n') == std::string::npos)) {
        Inc = IP.empty() ? "" : IP[0].substr(0, IP[0].size() - 1);
        bool Simple = Inc.find(';') == std::string::npos;
        if (Simple) {
          line(O, D + 1, "for (; " + C + "; " + Inc + ")");
          block(F->getBody(), D + 1, O);
          line(O, D, "}");
          return;
        }
      }
      // general form: a loop whose continue goes through the increment
      line(O, D + 1, "bool t_first" + std::to_string(TmpN) + " = true;");
      std::string First = "t_first" + std::to_string(TmpN++);
      line(O, D + 1, "while (true) {");
      line(O, D + 2, "if (!" + First + ") {");
      for (auto &L : IP) line(O, D + 3, L);
      line(O, D + 2, "}");
      line(O, D + 2, First + " = false;");
      for (auto &L : CP) line(O, D + 2, L);
      line(O, D + 2, "if (!" + C + ") break;");
      block(F->getBody(), D + 2, O);
      line(O, D + 1, "}");
      line(O, D, "}");
      return;
    }
    if (auto *R = dyn_cast<ReturnStmt>(S)) {
      if (!R->getRetValue()) {
        line(O, D, "return;");
        return;
      }
      std::string V = CurRet->isPointerType() ? ptrValue(R->getRetValue()) : expr(R->getRetValue());
      flushPre(O, D);
      line(O, D, "return " + V + ";");
      return;
    }
    if (isa<BreakStmt>(S)) return line(O, D, "break;");
    if (isa<ContinueStmt>(S)) return line(O, D, "continue;");
    if (isa<NullStmt>(S)) return;
    if (auto *SW = dyn_cast<SwitchStmt>(S)) {
      std::string C = expr(SW->getCond());
      flushPre(O, D);
      line(O, D, "switch (" + C + ") {");
      if (auto *CS = dyn_cast<CompoundStmt>(SW->getBody()))
        for (auto *B : CS->body()) switchItem(B, D + 1, O);
      else
        switchItem(SW->getBody(), D + 1, O);
      line(O, D, "}");
      return;
    }
    if (auto *CS = dyn_cast<CaseStmt>(S)) return switchItem(CS, D, O);
    if (auto *DS = dyn_cast<DefaultStmt>(S)) return switchItem(DS, D, O);
    if (isa<GotoStmt>(S) || isa<LabelStmt>(S)) {
      err(S->getBeginLoc(), "goto and labels are not supported in device code");
      return;
    }
    err(S->getBeginLoc(), std::string("unsupported statement in device code (") + S->getStmtClassName() + ")");
  }
  void switchItem(const Stmt *S, int D, Lines &O) {
    if (auto *CS = dyn_cast<CaseStmt>(S)) {
      Expr::EvalResult ER;
      std::string V = CS->getLHS()->EvaluateAsInt(ER, Ctx) ? intLit(ER.Val.getInt(), CS->getLHS()->getType()) : expr(CS->getLHS());
      line(O, D, "case " + V + ":");
      switchItem(CS->getSubStmt(), D, O);
      return;
    }
    if (auto *DS = dyn_cast<DefaultStmt>(S)) {
      line(O, D, "default:");
      switchItem(DS->getSubStmt(), D, O);
      return;
    }
    stmt(S, D + 1, O);
  }
  void block(const Stmt *S, int D, Lines &O) {
    if (isa<CompoundStmt>(S)) return stmt(S, D, O);
    line(O, D, "{");
    stmt(S, D + 1, O);
    line(O, D, "}");
  }

  void localVar(const VarDecl *VD, int D, Lines &O) {
    SourceLocation L = VD->getLocation();
    if (hasAnnotation(VD, NWorkgroup)) {
      sharedName(VD);
      return;
    }
    if (VD->isStaticLocal() || VD->hasGlobalStorage()) {
      if (VD->getType().isConstQualified()) {
        constName(VD);
        return;
      }
      err(L, "static local variables are not supported in device code");
      return;
    }
    QualType T = VD->getType();
    std::string N = name(VD);
    if (T->isPointerType()) {
      if (!VD->getInit()) {
        err(L, "pointer variables must be initialized where they are declared in device code");
        return;
      }
      GPtr P = ptr(VD->getInit());
      if (P.Bad) return;
      flushPre(O, D);
      PtrVars[VD] = P;
      PtrVars[VD].Elem = T->getPointeeType();
      if (P.S == GPtr::Global) line(O, D, "uint64_t " + N + " = " + P.Off + ";");
      else {
        line(O, D, "int " + N + " = " + P.Off + ";");
        PtrVars[VD].Off = N;
      }
      if (P.S == GPtr::Global) PtrVars[VD].Off = N;
      return;
    }
    std::string Init = VD->getInit() ? initExpr(VD->getInit(), T) : zero(T, L);
    flushPre(O, D);
    if (AddrTaken.count(VD) && !T->isArrayType()) {
      line(O, D, type(T, L) + " " + N + "[1] = " + type(T, L) + "[1](" + Init + ");");
      return;
    }
    line(O, D, decl(T, N, L) + " = " + Init + ";");
  }

  // The color attachments a shader and the functions it calls read with
  // koi_color_attachment_read: index -> 'f', 'u' or 'i'.
  void attachmentReads(const Stmt *S, std::map<unsigned, char> &R, std::set<const FunctionDecl *> &Seen) {
    if (!S) return;
    if (auto *C = dyn_cast<CallExpr>(S))
      if (const FunctionDecl *FD = C->getDirectCallee()) {
        std::string N = FD->getName().str();
        if (N.rfind("koi_color_attachment_read", 0) == 0 && C->getNumArgs() == 1)
          if (auto I = C->getArg(0)->getIntegerConstantExpr(Ctx); I && *I >= 0 && *I < 8) {
            char T = N.size() > 2 && N[N.size() - 2] == '_' ? N.back() : 'f';
            auto [It, New] = R.emplace((unsigned)I->getExtValue(), T);
            if (!New && It->second != T)
              err(C->getExprLoc(), "color attachment " + std::to_string(It->first) + " is read as two types");
          }
        if (const FunctionDecl *Def = FD->getDefinition(); Def && Seen.insert(Def).second)
          attachmentReads(Def->getBody(), R, Seen);
      }
    for (const Stmt *Ch : S->children()) attachmentReads(Ch, R, Seen);
  }
  void collectSharedAddr(const Stmt *S) {
    if (!S) return;
    if (auto *UO = dyn_cast<UnaryOperator>(S); UO && UO->getOpcode() == UO_AddrOf)
      if (auto *DR = dyn_cast<DeclRefExpr>(skipParens(UO->getSubExpr())))
        if (auto *VD = dyn_cast<VarDecl>(DR->getDecl());
            VD && hasAnnotation(VD, NWorkgroup) && !VD->getType()->isArrayType())
          SharedAddr.insert(VD->getCanonicalDecl());
    for (auto *C : S->children()) collectSharedAddr(C);
  }
  void collectAddrTaken(const Stmt *S) {
    if (!S) return;
    if (auto *UO = dyn_cast<UnaryOperator>(S); UO && UO->getOpcode() == UO_AddrOf)
      if (auto *DR = dyn_cast<DeclRefExpr>(skipParens(UO->getSubExpr())))
        if (auto *VD = dyn_cast<VarDecl>(DR->getDecl()); VD && VD->hasLocalStorage()) AddrTaken.insert(VD);
    for (auto *C : S->children()) collectAddrTaken(C);
  }

  static bool endsInReturn(const Stmt *S) {
    if (auto *CS = dyn_cast_or_null<CompoundStmt>(S)) return CS->size() && isa<ReturnStmt>(CS->body_back());
    return false;
  }

  void beginFn(const FunctionDecl *FD) {
    CurFn = FD->getCanonicalDecl();
    CurDeps.clear();
    CurFlags = 0;
    PtrVars.clear();
    Names.clear();
    AddrTaken.clear();
    Pre.clear();
    TmpN = 0;
    collectAddrTaken(FD->getBody());
    CurRet = FD->getReturnType();
    CurErr.clear();
  }
  static std::string join(const Lines &L) {
    std::string O;
    for (auto &S : L) O += S + "\n";
    return O;
  }
  std::string joinDeps() {
    std::string O;
    for (auto &D : CurDeps) O += (O.empty() ? "" : ",") + D;
    return O;
  }

  // ---- device functions: one instance per combination of argument storage
  void deviceFn(const FunctionDecl *FD) {
    if (FD->getFormalLinkage() != Linkage::External) return; // static: emitted when called
    std::vector<GPtr> PA;
    for (auto *P : FD->parameters())
      if (P->getType()->isPointerType()) {
        GPtr G;
        G.S = GPtr::Global;
        PA.push_back(G);
      }
    std::string N = fnName(FD);
    if (InstDone.insert(N).second) Queue.push_back({FD, PA, N});
    Out.DefinedExtern.insert(FD->getName().str());
  }

  void instance(const Request &Rq) {
    const FunctionDecl *FD = Rq.FD;
    beginFn(FD);
    std::string Params, Prologue;
    unsigned K = 0;
    for (auto *P : FD->parameters()) {
      std::string PN = name(P);
      QualType T = P->getType();
      if (isHandleType(T)) {
        Params += (Params.empty() ? "" : ", ") + handleGlsl(P) + " " + PN;
        continue;
      }
      if (T->isPointerType()) {
        GPtr A = K < Rq.Args.size() ? Rq.Args[K] : GPtr();
        ++K;
        GPtr V;
        V.Elem = T->getPointeeType();
        V.S = A.S;
        if (A.S == GPtr::Global) {
          Params += (Params.empty() ? "" : ", ") + std::string("uint64_t ") + PN;
          V.Off = PN;
        } else if (A.S == GPtr::Local) {
          std::string AT = A.ArrType, Base = ident("a_" + P->getName().str());
          size_t B = AT.find('[');
          Params += (Params.empty() ? "" : ", ") + ("inout " + AT.substr(0, B) + " " + Base + AT.substr(B)) + ", int " + PN;
          // The local's element type, when a struct, is declared before
          // this function (its parameter names it).
          for (auto &SN : StructNames)
            if (SN.second == AT.substr(0, B)) CurDeps.insert(SN.second);
          V.Base = Base;
          V.Off = PN;
          V.ArrType = AT;
        } else {
          Params += (Params.empty() ? "" : ", ") + std::string("int ") + PN;
          V.Base = A.Base;
          V.Off = PN;
          CurDeps.insert(A.Base); // the workgroup variable or constant (an item)
        }
        PtrVars[P] = V;
        continue;
      }
      std::string TY = type(T, P->getLocation());
      if (AddrTaken.count(P)) {
        Params += (Params.empty() ? "" : ", ") + decl(T, ident("p_" + P->getName().str()), P->getLocation());
        Prologue += "  " + TY + " " + PN + "[1] = " + TY + "[1](" + ident("p_" + P->getName().str()) + ");\n";
      } else
        Params += (Params.empty() ? "" : ", ") + decl(T, PN, P->getLocation());
    }
    QualType RQ = FD->getReturnType();
    std::string RT = RQ->isPointerType() ? "uint64_t" : type(RQ, FD->getLocation());
    if (RQ->isArrayType()) err(FD->getLocation(), "functions cannot return arrays");
    Lines B;
    if (auto *CS = dyn_cast_or_null<CompoundStmt>(FD->getBody()))
      for (auto *S : CS->body()) stmt(S, 1, B);
    std::string Tail;
    if (RT != "void" && !endsInReturn(FD->getBody())) Tail = "  return " + (RQ->isPointerType() ? std::string("0ul") : zero(RQ, FD->getLocation())) + ";\n";
    std::string Text = RT + " " + Rq.Name + "(" + Params + ") {\n" + Prologue + join(B) + Tail + "}\n";
    CurDeps.erase(Rq.Name);
    addItem(&Out.GlslItems, Rq.Name, joinDeps(), Text, CurFlags, locStr(FD->getLocation()));
  }

  void drain() {
    while (!Queue.empty()) {
      Request R = Queue.front();
      Queue.erase(Queue.begin());
      instance(R);
    }
  }

  // ---- kernels
  // A kernel or shader Vulkan can't run at all.
  void unsupported(const FunctionDecl *FD, const std::string &Why) {
    CurErr.clear();
    err(FD->getLocation(), Why);
    if (Strict) return;
    for (auto &E : Out.Kernels)
      if (E.Name == FD->getName()) {
        E.HasGlsl = true;
        E.Glsl.Flags = FlagBroken;
        E.Glsl.Body = CurErr;
      }
    CurErr.clear();
  }

  // Shader inputs and outputs: one varying (or fragment output) per field.
  struct IoVar {
    const FieldDecl *F = nullptr; // null: the whole value (a koi_f32_4)
    std::string Type, Qual;      // GLSL type; interpolation qualifiers
    int Loc = -1;                // -1: a built-in
    std::string Builtin;         // gl_Position, gl_FragCoord, gl_FragDepth, gl_SampleMask[0]
  };
  bool isF32x4(QualType T) {
    auto *RT = T.getCanonicalType()->getAs<RecordType>();
    return RT && RT->getDecl()->getName() == "koi_f32_4";
  }
  // Varyings (FragOut: fragment outputs) of a shader's input or output type.
  std::vector<IoVar> ioVars(QualType T, bool FragOut, bool FragIn, SourceLocation L) {
    std::vector<IoVar> R;
    if (isF32x4(T)) {
      IoVar V;
      V.Type = "vec4";
      if (FragOut) V.Loc = 0;
      else V.Builtin = FragIn ? "gl_FragCoord" : "gl_Position";
      R.push_back(V);
      return R;
    }
    auto *RT = T.getCanonicalType()->getAs<RecordType>();
    if (!RT) {
      if (!T->isVoidType()) err(L, "shader inputs and outputs must be koi_f32_4 or structs");
      return R;
    }
    int Loc = 0;
    for (FieldDecl *F : RT->getDecl()->fields()) {
      IoVar V;
      V.F = F;
      V.Type = type(F->getType(), F->getLocation());
      bool Int = V.Type.find("int") != std::string::npos || V.Type[0] == 'i' || V.Type[0] == 'u';
      if (FragOut) {
        if (hasOwnAnnotation(F, NFragDepth)) V.Builtin = "gl_FragDepth";
        else if (hasOwnAnnotation(F, NSampleMask)) V.Builtin = "gl_SampleMask[0]";
        else V.Loc = Loc++;
      } else if (hasOwnAnnotation(F, NPosition)) {
        V.Builtin = FragIn ? "gl_FragCoord" : "gl_Position";
      } else {
        V.Loc = Loc++;
        if (hasOwnAnnotation(F, NFlat) || Int) V.Qual = "flat ";
        else if (hasOwnAnnotation(F, NLinear)) V.Qual = "noperspective ";
        if (hasOwnAnnotation(F, NCentroid) && V.Qual != "flat ") V.Qual += "centroid ";
        if (hasOwnAnnotation(F, NSample) && V.Qual != "flat ") V.Qual += "sample ";
      }
      R.push_back(V);
    }
    return R;
  }

  // The argument of annotation Name on any declaration of D ("a,b" of
  // "Name:a,b"), into *Out.
  static bool annotationArg(const Decl *D, const char *Name, std::string *Out) {
    std::string S;
    if (!hasAnnotation(D, Name, &S)) return false;
    *Out = S.size() > strlen(Name) ? S.substr(strlen(Name) + 1) : "";
    return true;
  }
  void entry(const FunctionDecl *FD, unsigned Stage) {
    if (hasAnnotation(FD, NWgslFile))
      return unsupported(FD, "kernels with a koiw_wgsl_file body are WebGPU-only: declare them under #ifdef "
                             "__KOI_BACKEND_WEBGPU__");
    beginFn(FD);
    CurKernel = FD->getName().str();
    KernelInfo K;
    K.Name = FD->getName().str();
    K.Stage = Stage;
    K.FD = FD;
    K.Only = entryBackends(FD);
    K.Loc = FD->getLocation();
    CurStage = Stage;
    CurEntry = FD->getCanonicalDecl();
    EmitType = QualType();
    // Tessellation and geometry shaders sit between the vertex and fragment
    // shaders. Their arguments are in a storage buffer (binding 120 + the
    // stage's index), since the push constants are the vertex and fragment
    // shaders'; their textures and samplers from binding 32, 48 or 64.
    // A task shader's are in a storage buffer too (binding 123, textures from
    // 80); a mesh shader's are push constants, as a vertex shader's.
    const bool Arr = Stage == StageTessControl || Stage == StageTessEval || Stage == StageGeometry;
    const bool Mid = Arr || Stage == StageTask;
    std::string Wg;
    if (hasAnnotation(FD, NWorkgroupSize, &Wg)) sscanf(Wg.c_str(), "koi_workgroup_size:%u,%u,%u", &K.Wg[0], &K.Wg[1], &K.Wg[2]);
    // Push constants: each parameter at its C alignment; pointers are
    // uint64_t. A fragment shader's start at 128, after its vertex shader's.
    // Textures and samplers: set 0, a fragment shader's from binding 16.
    const unsigned PushBase = Stage == StageFragment ? 128 : 0,
                   BindBase = Stage == StageFragment ? 16 : Mid ? 32 + 16 * (Stage - StageTessControl) : 0;
    std::string Members, Prologue, Globals;
    uint64_t End = PushBase, ArgsEnd = 0, MaxA = 4;
    unsigned NSlot = 0, NLoc = 0, NHandle = 0, First = 0;
    KernelCode KC;
    std::string PlsIn, PlsOut; // fragment: pixel-local storage loaded before the body and stored after
    if (Stage == StageFragment && FD->getNumParams() > 0) {
      // the input: the vertex shader's output, field by field
      const ParmVarDecl *P = FD->getParamDecl(0);
      First = 1;
      QualType T = P->getType();
      std::string GT = type(T, P->getLocation()), PN = name(P), V = AddrTaken.count(P) ? PN + "[0]" : PN;
      K.InputCType = cType(T);
      Prologue += "  " + GT + " " + PN + (AddrTaken.count(P) ? "[1]" : "") + ";\n";
      for (auto &X : ioVars(T, false, true, P->getLocation())) {
        std::string Src = X.Builtin.empty() ? "koi_in" + std::to_string(X.Loc) : X.Builtin;
        if (X.Builtin.empty())
          Globals += "layout(location = " + std::to_string(X.Loc) + ") " + X.Qual + "in " + X.Type + " " + Src + ";\n";
        Prologue += "  " + (X.F ? member(V, T, X.F) : V) + " = " + Src + ";\n";
      }
      if (FD->getNumParams() > 1 && hasOwnAnnotation(FD->getParamDecl(1), NPixelLocal)) {
        // Pixel-local storage: words in rgba32ui attachments at the top
        // of the eight (locations 8 - chunks to 7).
        const ParmVarDecl *Q = FD->getParamDecl(1);
        QualType E = Q->getType()->isPointerType() ? Q->getType()->getPointeeType() : QualType();
        First = 2;
        ++K.NLead;
        std::string Bad = E.isNull() ? "x" : pixelLocalBad(E);
        if (!E.isNull() && E->getAs<RecordType>() && !E.isConstQualified() && Bad.empty()) {
          std::string N = plsVar(E.getUnqualifiedType(), Q->getLocation());
          GPtr G;
          G.S = GPtr::Shared;
          G.Base = N;
          G.Off = "0";
          G.Elem = E;
          PtrVars[Q] = G;
          std::vector<std::pair<std::string, char>> W;
          plsWords(E, N + "[0]", Q->getLocation(), W);
          unsigned Chunks = (unsigned)(W.size() + 3) / 4;
          if (Chunks > 7) err(Q->getLocation(), "a __pixel_local__ struct has at most 112 bytes on Vulkan");
          else {
            CurFlags |= FlagPixelLocal | (unsigned)W.size() << 16;
            for (unsigned c = 0; c < Chunks; ++c) {
              std::string Lc = std::to_string(8 - Chunks + c);
              Globals = "layout(input_attachment_index = " + Lc + ", set = 0, binding = " +
                        std::to_string(100 + 8 - Chunks + c) + ") uniform usubpassInput koi_pli" + Lc + ";\n" + Globals;
              Globals += "layout(location = " + Lc + ") out uvec4 koi_plo" + Lc + ";\n";
              PlsIn += "  uvec4 koi_plw" + std::to_string(c) + " = subpassLoad(koi_pli" + Lc + ");\n";
              std::string Ws;
              for (unsigned j = 0; j < 4; ++j) {
                size_t i = c * 4 + j;
                std::string Word = "0u";
                if (i < W.size()) {
                  std::string Src = "koi_plw" + std::to_string(c) + "." + "xyzw"[j];
                  char Kd = W[i].second;
                  PlsIn += "  " + W[i].first + " = " + (Kd == 'f' ? "uintBitsToFloat(" + Src + ")" : Kd == 'i' ? "int(" + Src + ")" : Src) + ";\n";
                  Word = Kd == 'f' ? "floatBitsToUint(" + W[i].first + ")" : Kd == 'i' ? "uint(" + W[i].first + ")" : W[i].first;
                }
                Ws += (j ? ", " : "") + Word;
              }
              PlsOut += "  koi_plo" + Lc + " = uvec4(" + Ws + ");\n";
            }
          }
        }
        // (the WGSL pass reports bad __pixel_local__ parameters)
      }
    }
    std::string Layout; // the stage's input and output layout declarations
    if (Arr) {
      // The input: an array of the previous stage's output (const vout
      // in[3]), copied from the per-vertex inputs into a local array.
      const ParmVarDecl *P = FD->getNumParams() ? FD->getParamDecl(0) : nullptr;
      const ConstantArrayType *AT = P ? Ctx.getAsConstantArrayType(P->getOriginalType()) : nullptr;
      if (!AT) {
        err(FD->getLocation(), "a geometry or tessellation shader's first parameter is its input, an array of the "
                               "previous stage's output type (const vout in[3])");
        First = FD->getNumParams();
      } else {
        First = 1;
        unsigned N = (unsigned)AT->getSize().getZExtValue();
        QualType E = AT->getElementType().getUnqualifiedType();
        SourceLocation PL = P->getLocation();
        K.InputCType = "const void *";
        K.Wg[0] = N; // the vertices per input primitive or patch, for the runtime
        std::string ET = type(E, PL), PN = name(P);
        Prologue += "  " + ET + " " + PN + "[" + std::to_string(N) + "];\n";
        for (auto &X : ioVars(E, false, false, PL)) {
          std::string Src = X.Builtin.empty() ? "koi_in" + std::to_string(X.Loc) : "";
          if (X.Builtin.empty())
            Globals += "layout(location = " + std::to_string(X.Loc) + ") in " + X.Type + " " + Src + "[];\n";
          for (unsigned v = 0; v < N; ++v) {
            std::string Dst = PN + "[" + std::to_string(v) + "]";
            Prologue += "  " + (X.F ? member(Dst, E, X.F) : Dst) + " = " +
                        (Src.empty() ? "gl_in[" + std::to_string(v) + "].gl_Position" : Src + "[" + std::to_string(v) + "]") +
                        ";\n";
          }
        }
        GPtr G;
        G.S = GPtr::Local;
        G.Base = PN;
        G.Off = "0";
        G.Elem = E;
        G.ArrType = ET + "[" + std::to_string(N) + "]";
        PtrVars[P] = G;
        if (Stage == StageGeometry) {
          const char *In = N == 1 ? "points" : N == 2 ? "lines" : N == 3 ? "triangles" : N == 4 ? "lines_adjacency"
                           : N == 6 ? "triangles_adjacency" : nullptr;
          if (!In) err(PL, "a geometry shader's input has 1 (points), 2 (lines), 3 (triangles), 4 (lines with "
                           "adjacency) or 6 vertices (triangles with adjacency)");
          std::string O, Prim;
          unsigned Max = 0;
          if (!annotationArg(FD, NGeometryOutput, &O)) {
            err(FD->getLocation(), "a geometry shader needs koiv_geometry_output(primitive, max_vertices), such as "
                                   "koiv_geometry_output(triangle_strip, 4)");
          } else {
            size_t Comma = O.find(',');
            Prim = O.substr(0, Comma);
            if (Comma != std::string::npos) Max = (unsigned)atoi(O.c_str() + Comma + 1);
            if (Prim != "points" && Prim != "line_strip" && Prim != "triangle_strip")
              err(FD->getLocation(), "koiv_geometry_output's primitive is points, line_strip or triangle_strip");
            if (!Max) err(FD->getLocation(), "koiv_geometry_output's max_vertices must be a positive integer literal");
          }
          if (In) Layout = std::string("layout(") + In + ") in;\nlayout(" + Prim + ", max_vertices = " +
                           std::to_string(Max) + ") out;\n";
        } else if (Stage == StageTessControl) {
          Layout = "layout(vertices = " + std::to_string(N) + ") out;\n"
                   "void koi_set_tess_levels(vec4 o, vec2 i) {\n"
                   "  gl_TessLevelOuter[0] = o.x;\n  gl_TessLevelOuter[1] = o.y;\n"
                   "  gl_TessLevelOuter[2] = o.z;\n  gl_TessLevelOuter[3] = o.w;\n"
                   "  gl_TessLevelInner[0] = i.x;\n  gl_TessLevelInner[1] = i.y;\n}\n";
        } else {
          std::string O = "triangles,equal_spacing,ccw";
          annotationArg(FD, NTessLayout, &O);
          std::string Dom, Sp, Wi;
          size_t A1 = O.find(','), A2 = A1 == std::string::npos ? A1 : O.find(',', A1 + 1);
          Dom = O.substr(0, A1);
          if (A1 != std::string::npos) Sp = O.substr(A1 + 1, A2 == std::string::npos ? A2 : A2 - A1 - 1);
          if (A2 != std::string::npos) Wi = O.substr(A2 + 1);
          if ((Dom != "triangles" && Dom != "quads" && Dom != "isolines") ||
              (Sp != "equal_spacing" && Sp != "fractional_even_spacing" && Sp != "fractional_odd_spacing") ||
              (Wi != "cw" && Wi != "ccw"))
            err(FD->getLocation(), "koiv_tess_layout takes a domain (triangles, quads, isolines), a spacing "
                                   "(equal_spacing, fractional_even_spacing, fractional_odd_spacing) and a winding "
                                   "(cw, ccw)");
          Layout = "layout(" + Dom + ", " + Sp + ", " + Wi + ") in;\n";
        }
      }
    }
    std::string MeshCopy; // mesh: main's copy of the staged outputs
    if (Stage == StageTask || Stage == StageMesh) {
      // Leading parameters: the payload (a task shader's first; a mesh
      // shader's when marked __koiv_payload__), then a mesh shader's vertex
      // and index arrays. The stub ignores them; in GLSL they are the task
      // payload and workgroup arrays, copied to the mesh outputs at the end.
      Layout = "#extension GL_EXT_mesh_shader : require\n";
      auto lead = [&](unsigned i, const char *What) -> QualType {
        const ParmVarDecl *P = i < FD->getNumParams() ? FD->getParamDecl(i) : nullptr;
        if (!P || !P->getType()->isPointerType()) {
          err(P ? P->getLocation() : FD->getLocation(), std::string(What));
          return QualType();
        }
        return P->getType()->getPointeeType().getUnqualifiedType();
      };
      auto bind = [&](unsigned i, const std::string &Base, QualType E) {
        GPtr G;
        G.S = GPtr::Shared;
        G.Base = Base;
        G.Off = "0";
        G.Elem = E;
        PtrVars[FD->getParamDecl(i)] = G;
        ++K.NLead;
      };
      unsigned i0 = 0;
      bool Payload = Stage == StageTask || (FD->getNumParams() && hasOwnAnnotation(FD->getParamDecl(0), NPayload));
      if (Payload) {
        QualType E = lead(0, "a task shader's first parameter is its payload, a pointer to a struct the mesh shaders "
                             "read (__koiv_payload__ const Payload *)");
        if (!E.isNull()) {
          Globals += "taskPayloadSharedEXT " + type(E, FD->getLocation()) + " koi_payload[1];\n";
          bind(0, "koi_payload", E);
        }
        i0 = 1;
      }
      if (Stage == StageMesh) {
        const char *Need = "a mesh shader's parameters start with its outputs: a pointer to its vertex type and one "
                           "to its indices (unsigned, koi_u32_2 or koi_u32_3), after the payload if any";
        QualType VT = lead(i0, Need), IT = lead(i0 + 1, Need);
        std::string MO, IG = IT.isNull() ? "" : type(IT, FD->getLocation());
        unsigned MaxV = 0, MaxP = 0;
        if (!annotationArg(FD, NMeshOutput, &MO))
          err(FD->getLocation(), "a mesh shader needs koiv_mesh_output(max_vertices, max_primitives)");
        else if (sscanf(MO.c_str(), "%u,%u", &MaxV, &MaxP) != 2 || !MaxV || !MaxP)
          err(FD->getLocation(), "koiv_mesh_output takes positive integer literals");
        const char *Prim = IG == "uint" ? "points" : IG == "uvec2" ? "lines" : IG == "uvec3" ? "triangles" : nullptr;
        const char *Idx = IG == "uint" ? "gl_PrimitivePointIndicesEXT" : IG == "uvec2" ? "gl_PrimitiveLineIndicesEXT"
                                                                         : "gl_PrimitiveTriangleIndicesEXT";
        if (!IT.isNull() && !Prim)
          err(FD->getParamDecl(i0 + 1)->getLocation(), "a mesh shader's indices are unsigned (points), koi_u32_2 "
                                                         "(lines) or koi_u32_3 (triangles)");
        if (!VT.isNull() && Prim && MaxV && MaxP) {
          Layout += std::string("layout(") + Prim + ", max_vertices = " + std::to_string(MaxV) +
                    ", max_primitives = " + std::to_string(MaxP) + ") out;\n";
          Globals += "shared " + type(VT, FD->getLocation()) + " koi_verts[" + std::to_string(MaxV) + "];\nshared " +
                     IG + " koi_prims[" + std::to_string(MaxP) + "];\nshared uint koi_nv, koi_np;\n"
                     "void koi_set_mesh_outputs(uint v, uint p) {\n  SetMeshOutputsEXT(v, p);\n  koi_nv = v;\n"
                     "  koi_np = p;\n}\n";
          unsigned WG = K.Wg[0] * K.Wg[1] * K.Wg[2];
          std::string Loop = "  for (uint i = gl_LocalInvocationIndex; i < ";
          std::string Step = "; i += " + std::to_string(WG) + "u) {\n";
          MeshCopy += Loop + "koi_nv" + Step;
          for (auto &X : ioVars(VT, false, false, FD->getLocation())) {
            std::string Src = X.F ? member("koi_verts[i]", VT, X.F) : "koi_verts[i]";
            if (X.Builtin.empty()) {
              std::string N = "koi_out" + std::to_string(X.Loc);
              Globals += "layout(location = " + std::to_string(X.Loc) + ") " + X.Qual + "out " + X.Type + " " + N +
                         "[];\n";
              MeshCopy += "    " + N + "[i] = " + Src + ";\n";
            } else {
              MeshCopy += "    gl_MeshVerticesEXT[i].gl_Position = " + Src + ";\n";
            }
          }
          MeshCopy += "  }\n" + Loop + "koi_np" + Step + "    " + Idx + "[i] = koi_prims[i];\n  }\n";
          bind(i0, "koi_verts", VT);
          bind(i0 + 1, "koi_prims", IT);
        }
        i0 += 2;
      }
      First = std::min<unsigned>(i0, FD->getNumParams());
    }
    for (unsigned i = First; i < FD->getNumParams(); ++i) {
      const ParmVarDecl *P = FD->getParamDecl(i);
      SourceLocation PL = P->getLocation();
      QualType T = P->getType();
      ParamInfo PI;
      PI.Name = P->getName().empty() ? "_" + std::to_string(i) : P->getName().str();
      std::string PN = name(P);
      if (hasOwnAnnotation(P, NVertex) || hasOwnAnnotation(P, NInstance)) {
        // A vertex attribute record: attributes in, copied into a local.
        if (Stage != StageVertex || !T->isPointerType()) {
          err(PL, "__vertex__ and __instance__ parameters must be pointers to a vertex attribute record, in vertex "
                  "shaders");
          continue;
        }
        QualType E = T->getPointeeType().getUnqualifiedType();
        PI.Kind = hasOwnAnnotation(P, NInstance) ? PInstance : PVertex;
        PI.CType = "void *";
        PI.Offset = NSlot++;
        PI.Size = (unsigned)sizeOf(E);
        PI.Align = (unsigned)alignOf(E);
        std::string RTy = type(E, PL), V = "koi_a" + std::to_string(PI.Offset);
        Prologue += "  " + RTy + " " + V + "[1];\n";
        auto addField = [&](QualType FT, const FieldDecl *F, uint64_t Off) {
          std::string Fmt, Dst = F ? member(V + "[0]", E, F) : V + "[0]";
          SourceLocation FL = F ? F->getLocation() : PL;
          QualType C = FT.getCanonicalType().getUnqualifiedType();
          std::string GT = type(FT, FL);
          auto In = [&](const std::string &Ty) {
            std::string N = "koi_a" + std::to_string(PI.Offset) + "_" + std::to_string(NLoc);
            Globals += "layout(location = " + std::to_string(NLoc) + ") in " + Ty + " " + N + ";\n";
            ++NLoc;
            return N;
          };
          if (F && hasOwnAnnotation(F, NVertexFormat, &Fmt)) {
            std::string RT = vertexFormatRead(Fmt);
            if (RT.empty()) {
              err(FL, "unknown vertex format '" + Fmt + "'");
              return;
            }
            PI.Attrs.push_back({Fmt, (unsigned)Off, NLoc});
            Prologue += "  " + Dst + " = " + In(RT == "u32" ? "uint" : RT == "i32" ? "int" : RT == "f32" ? "float" : translateTemplate("", RT)) + ";\n";
            return;
          }
          static const std::map<std::string, std::string> Plain = {
              {"float", "float32"}, {"vec2", "float32x2"}, {"vec3", "float32x3"}, {"vec4", "float32x4"},
              {"int", "sint32"},    {"ivec2", "sint32x2"}, {"ivec3", "sint32x3"}, {"ivec4", "sint32x4"},
              {"uint", "uint32"},   {"uvec2", "uint32x2"}, {"uvec3", "uint32x3"}, {"uvec4", "uint32x4"},
              {"f16vec2", "float16x2"}, {"f16vec4", "float16x4"}};
          if (auto It = Plain.find(GT); It != Plain.end()) {
            PI.Attrs.push_back({It->second, (unsigned)Off, NLoc});
            std::string In32 = GT[0] == 'f' && GT[1] == '1' ? "vec" + GT.substr(7) : GT;
            Prologue += "  " + Dst + " = " + GT + "(" + In(In32) + ");\n";
            return;
          }
          if (GT == "mat2" || GT == "mat3" || GT == "mat4") {
            unsigned M = GT[3] - '0', Stride = M == 2 ? 8 : 16;
            std::string Cols;
            for (unsigned c = 0; c < M; ++c) {
              PI.Attrs.push_back({"float32x" + std::to_string(M), (unsigned)(Off + c * Stride), NLoc});
              Cols += (c ? ", " : "") + In("vec" + std::to_string(M));
            }
            Prologue += "  " + Dst + " = " + GT + "(" + Cols + ");\n";
            return;
          }
          (void)C;
          err(FL, "type '" + FT.getAsString() + "' has no vertex format; use a 32-bit scalar, vector or matrix, "
                  "koi_f16_2/4, or koi_vertex_field(format)");
        };
        auto *RT = E->getAs<RecordType>();
        if (RT && vecName(RT->getDecl()).empty() && !RT->getDecl()->getName().starts_with("koi_vertex_")) {
          const ASTRecordLayout &Lay = Ctx.getASTRecordLayout(RT->getDecl());
          unsigned Idx = 0;
          for (FieldDecl *F : RT->getDecl()->fields())
            addField(F->getType(), F, Lay.getFieldOffset(Idx++) / 8);
        } else
          addField(E, nullptr, 0);
        GPtr G;
        G.S = GPtr::Local;
        G.Base = V;
        G.Off = "0";
        G.Elem = T->getPointeeType();
        G.ArrType = RTy + "[1]";
        PtrVars[P] = G;
        K.Params.push_back(PI);
        continue;
      }
      if (isHandleType(T)) {
        if (std::string X = foreignHandle(P, BkVulkan); !X.empty()) err(PL, X);
        const HandleInfo *H = declHandle(P);
        std::string GT = handleGlsl(P);
        if (!H || !H->Kind) continue;
        PI.Kind = H->Kind;
        PI.CType = H->Api == BkVulkan ? "void *" : H->Kind == PSampler ? RawSamplerC : RawTextureC;
        PI.Offset = NHandle++;
        PI.Dim = H->Dim;
        PI.Sample = H->Sample;
        PI.Flags = H->Flags;
        std::string Lay = "set = 0, binding = " + std::to_string(BindBase + PI.Offset);
        if (H->Kind == PStorageTexture) {
          PI.Format = H->Format.empty() ? handleFormat(P) : H->Format;
          std::string F = imageFormat(PI.Format);
          if (F.empty()) err(PL, "storage texel format '" + PI.Format + "' is not supported on Vulkan");
          else Lay += ", " + F;
        }
        Globals += "layout(" + Lay + ") uniform " + GT + " " + PN + ";\n";
        K.Params.push_back(PI);
        continue;
      }
      bool Alloc = T->getAs<RecordType>() && T->getAs<RecordType>()->getDecl()->getName() == "koi_arena_allocator";
      if (Alloc) { // two pointers, as the WGSL emitter describes it: the arena and its state
        uint64_t O = roundUp(8, End);
        PI.Kind = PBuffer;
        PI.Flags = PFArena;
        PI.WgslType = "u32";
        PI.CType = "koi_arena_allocator";
        PI.Size = PI.Align = 1;
        PI.PtrExpr = PI.Name + ".arena";
        PI.Offset = (unsigned)roundUp(4, ArgsEnd);
        ArgsEnd = PI.Offset + 12;
        ParamInfo SI;
        SI.Name = PI.Name + ".state";
        SI.Kind = PBuffer;
        SI.WgslType = "atomic<u32>";
        SI.CType = "unsigned *";
        SI.Size = SI.Align = 4;
        SI.PtrExpr = PI.Name + ".state";
        SI.NoSig = true;
        SI.Offset = (unsigned)roundUp(4, ArgsEnd);
        ArgsEnd = SI.Offset + 4;
        Members += "  layout(offset = " + std::to_string(O) + ") uint64_t a" + std::to_string(i) + "_arena;\n";
        Members += "  layout(offset = " + std::to_string(O + 8) + ") uint64_t a" + std::to_string(i) + "_state;\n";
        KC.Push.push_back({PI.Name, (unsigned)O});
        KC.Push.push_back({SI.Name, (unsigned)O + 8});
        End = O + 16;
        std::string AT = type(T, PL);
        Prologue += "  " + AT + " " + PN + " = " + AT + "(koi_pc.a" + std::to_string(i) + "_arena, koi_pc.a" +
                    std::to_string(i) + "_state);\n";
        K.Params.push_back(PI);
        K.Params.push_back(SI);
        MaxA = std::max<uint64_t>(MaxA, 8);
        continue;
      }
      if (T->isPointerType()) {
        QualType E = T->getPointeeType();
        uint64_t O = roundUp(8, End);
        PI.Kind = PBuffer;
        if (E.isConstQualified()) PI.Flags |= PFConst;
        bool Arena = E->isVoidType() || hasOwnAnnotation(P, NArena);
        if (Arena) PI.Flags |= PFArena;
        PI.CType = "void *";
        PI.Size = E->isIncompleteType() || E->isVoidType() ? 1 : (unsigned)sizeOf(E);
        PI.Align = E->isIncompleteType() || E->isVoidType() ? 1 : (unsigned)alignOf(E);
        PI.WgslType = "u32";
        PI.Offset = (unsigned)roundUp(4, ArgsEnd);
        ArgsEnd = PI.Offset + (Arena ? 12 : 4);
        Members += "  layout(offset = " + std::to_string(O) + ") uint64_t a" + std::to_string(i) + ";\n";
        KC.Push.push_back({PI.Name, (unsigned)O});
        End = O + 8;
        MaxA = std::max<uint64_t>(MaxA, 8);
        GPtr G;
        G.S = GPtr::Global;
        G.Elem = E;
        G.Off = PN;
        PtrVars[P] = G;
        Prologue += "  uint64_t " + PN + " = koi_pc.a" + std::to_string(i) + ";\n";
        K.Params.push_back(PI);
        continue;
      }
      if (T->isBooleanType()) {
        err(PL, "_Bool parameters of kernels are not supported (use int)");
        continue;
      }
      if (hasBool(T)) {
        err(PL, BoolMemMsg);
        continue;
      }
      uint64_t S, A;
      std430(T, S, A);
      uint64_t CA = alignOf(T), CS = sizeOf(T);
      uint64_t O = roundUp(std::max(CA, A), End);
      PI.Kind = PScalar;
      PI.CType = cType(T);
      PI.Size = (unsigned)CS;
      PI.Align = (unsigned)CA;
      PI.WgslType = type(T, PL);
      PI.Offset = (unsigned)roundUp(CA, ArgsEnd);
      ArgsEnd = PI.Offset + CS;
      MaxA = std::max<uint64_t>(MaxA, CA);
      Members += "  layout(offset = " + std::to_string(O) + ") " + decl(T, "a" + std::to_string(i), PL) + ";\n";
      KC.Push.push_back({PI.Name, (unsigned)O});
      End = O + CS;
      if (AddrTaken.count(P)) Prologue += "  " + type(T, PL) + " " + PN + "[1] = " + type(T, PL) + "[1](koi_pc.a" + std::to_string(i) + ");\n";
      else Prologue += "  " + decl(T, PN, PL) + " = koi_pc.a" + std::to_string(i) + ";\n";
      K.Params.push_back(PI);
    }
    // Hidden parameters for the hook points it reaches (hooks.cpp): an
    // array of vec4s of uniforms per hook, a texture and a sampler per slot.
    std::vector<ParamInfo> HookP;
    hookParams(Out, FD, ArgsEnd, NHandle, HookP, K.Hooks);
    for (auto &P : HookP) {
      if (P.Kind == PBuffer) { // a buffer slot's address
        uint64_t O = roundUp(8, End);
        Members += "  layout(offset = " + std::to_string(O) + ") uint64_t " + P.Name + ";\n";
        KC.Push.push_back({P.Name, (unsigned)O});
        End = O + 8;
        MaxA = std::max<uint64_t>(MaxA, 8);
      } else if (P.Kind == PScalar) {
        uint64_t O = roundUp(16, End);
        bool Len = P.Name.compare(0, 7, "koi_hn_") == 0; // the buffer slots' lengths
        Members += "  layout(offset = " + std::to_string(O) + ") " + (Len ? "uvec4 " : "vec4 ") + P.Name + "[" +
                   std::to_string(P.Size / 16) + "];\n";
        KC.Push.push_back({P.Name, (unsigned)O});
        End = O + P.Size;
        MaxA = std::max<uint64_t>(MaxA, 16);
      } else
        Globals += "layout(set = 0, binding = " + std::to_string(BindBase + P.Offset) + ") uniform " +
                   (P.Kind == PSampler ? "sampler " : "texture2D ") + P.Name + ";\n";
      K.Params.push_back(P);
    }
    // Arguments that don't fit the stage's push-constant range (with the
    // print buffer's address: bytes 0-127 for kernels and vertex shaders,
    // 128-255 for fragment shaders) go in an argument block in memory; the
    // push constants hold its address.
    std::string ArgsDecl;
    if (!Mid && roundUp(8, End) + 8 > PushBase + 128) {
      KC.ArgsBlock = (unsigned)roundUp(16, End);
      ArgsDecl = "layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer KoiArgs {\n" + Members +
                 "};\n";
      Members = "  layout(offset = " + std::to_string(PushBase) + ") KoiArgs koi_args;\n";
      End = PushBase + 8;
      for (size_t At = 0; (At = Prologue.find("koi_pc.a", At)) != std::string::npos; At += 17)
        Prologue.replace(At, 8, "koi_pc.koi_args.a");
    }
    // The hooks' helpers, which hook code (SPIR-V the runtime writes) calls:
    // koi_hkh_u_<point>(i), uniform vector i; koi_hkh_l_<point>_<slot>(uv,
    // level) and, in fragment shaders, koi_hkh_i_<point>_<slot>(uv): samples.
    // (devlink keeps them though nothing calls them.)
    for (auto &U : K.Hooks) {
      const HookPoint &H = Out.Hooks.at(U.Point);
      if (H.UBytes)
        Globals += "vec4 koi_hkh_u_" + U.Point + "(int i) { return koi_pc." + (KC.ArgsBlock ? "koi_args." : "") +
                   "koi_hu_" + U.Point + "[i]; }\n";
      for (size_t j = 0; j < H.Slots.size(); ++j) {
        std::string S = "sampler2D(koi_ht_" + U.Point + "_" + H.Slots[j] + ", koi_hs_" + U.Point + "_" + H.Slots[j] + ")",
                    N = U.Point + "_" + std::to_string(j);
        Globals += "vec4 koi_hkh_l_" + N + "(vec2 uv, float l) { return textureLod(" + S + ", uv, l); }\n";
        if (Stage == StageFragment) Globals += "vec4 koi_hkh_i_" + N + "(vec2 uv) { return texture(" + S + ", uv); }\n";
      }
      // koi_hkh_bn_<point>_<slot>(), a buffer slot's words; koi_hkh_bl_ and
      // koi_hkh_bs_, a word loaded and stored (nothing past the end).
      if (!H.Buffers.empty() && Globals.find("KoiHookWord") == std::string::npos)
        Globals += "layout(buffer_reference, std430, buffer_reference_align = 4) buffer KoiHookWord { uint v; };\n";
      std::string PC = std::string("koi_pc.") + (KC.ArgsBlock ? "koi_args." : "");
      for (size_t j = 0; j < H.Buffers.size(); ++j) {
        std::string N = U.Point + "_" + std::to_string(j);
        std::string At = "KoiHookWord(" + PC + "koi_hb_" + U.Point + "_" + H.Buffers[j] + " + uint64_t(uint(i)) * 4ul).v";
        Globals += "uint koi_hkh_bn_" + N + "() { return " + PC + "koi_hn_" + U.Point + "[" + std::to_string(j / 4) + "][" +
                   std::to_string(j % 4) + "]; }\n";
        Globals += "uint koi_hkh_bl_" + N + "(int i) { if (uint(i) >= koi_hkh_bn_" + N + "()) return 0u; return " + At +
                   "; }\n";
        if (Stage != StageVertex && Stage != StageTessControl && Stage != StageTessEval && Stage != StageGeometry)
          // (no stores there: vertexPipelineStoresAndAtomics, as koi__stage_no_stores)
          Globals += "void koi_hkh_bs_" + N + "(int i, uint x) { if (uint(i) < koi_hkh_bn_" + N + "()) " + At + " = x; }\n";
      }
    }
    // the print buffer's address, after the arguments
    uint64_t PrintOff = roundUp(8, End);
    Members += "  layout(offset = " + std::to_string(PrintOff) + ") uint64_t koi_print;\n";
    End = PrintOff + 8;
    KC.PushSize = (unsigned)roundUp(8, End);
    KC.PrintOffset = (unsigned)PrintOff;
    SharedDecls.clear();
    Lines B;
    if (auto *CS = dyn_cast_or_null<CompoundStmt>(FD->getBody()))
      for (auto *S : CS->body()) stmt(S, 1, B);
    std::string Shared;
    for (auto &S : SharedDecls) Shared += S.second;
    std::string Push = ArgsDecl +
                       (Mid ? "layout(set = 0, binding = " + std::to_string(120 + Stage - StageTessControl) +
                                  ", std430) readonly buffer KoiPush {\n"
                            : std::string("layout(push_constant, std430) uniform KoiPush {\n")) +
                       Members + "} koi_pc;\n" + "#define KOI_PRINT_ADDR koi_pc.koi_print\n";
    // Color attachments read: input attachments i at binding 100 + i,
    // mapped to color attachment i (VK_KHR_dynamic_rendering_local_read).
    // devlink puts these declarations before the items that read them.
    std::map<unsigned, char> Ca;
    std::set<const FunctionDecl *> Seen;
    attachmentReads(FD->getBody(), Ca, Seen);
    if (!Ca.empty() && Stage != StageFragment)
      err(FD->getLocation(), "koi_color_attachment_read is for fragment shaders");
    for (auto &[I, T] : Ca)
      Globals = "layout(input_attachment_index = " + std::to_string(I) + ", set = 0, binding = " +
                std::to_string(100 + I) + ") uniform " + (T == 'u' ? "u" : T == 'i' ? "i" : "") + "subpassInput koi_ca" +
                std::to_string(I) + ";\n" + Globals;
    if (Stage == StageCompute || Stage == StageTask || Stage == StageMesh) {
      KC.Decls = Layout + "layout(local_size_x = " + std::to_string(K.Wg[0]) + ", local_size_y = " + std::to_string(K.Wg[1]) +
                 ", local_size_z = " + std::to_string(K.Wg[2]) + ") in;\n" + Push + Globals + Shared;
      if (Stage == StageMesh)
        KC.Body = "void koi_entry() {\n" + Prologue + join(B) + "}\nvoid main() {\n  koi_entry();\n"
                  "  memoryBarrierShared();\n  barrier();\n" + MeshCopy + "}\n";
      else
        KC.Body = "void main() {\n" + Prologue + join(B) + "}\n";
    } else {
      // The body becomes koi_entry, which main calls before writing the
      // outputs.
      QualType RT = FD->getReturnType();
      std::string GT = RT->isVoidType() ? "void" : type(RT, FD->getLocation()), Writes, Emit;
      K.RetCType = RT->isVoidType() ? "" : cType(RT);
      if (Stage == StageGeometry && !RT->isVoidType())
        err(FD->getLocation(), "a geometry shader returns void; it emits vertices with koiv_emit_vertex");
      if ((Stage == StageTessControl || Stage == StageTessEval) && RT->isVoidType())
        err(FD->getLocation(), "a tessellation shader returns its output vertex");
      // A tessellation control shader writes its own control point; a
      // geometry shader writes each vertex it emits (koi_emit).
      bool Tcs = Stage == StageTessControl;
      QualType OT = Stage == StageGeometry ? EmitType : RT;
      if (Stage == StageGeometry && EmitType.isNull())
        err(FD->getLocation(), "a geometry shader emits vertices with koiv_emit_vertex(v)");
      unsigned NT = 0;
      for (auto &X : OT.isNull() ? std::vector<IoVar>() : ioVars(OT, Stage == StageFragment, false, FD->getLocation())) {
        std::string Src = X.F ? member("r", OT, X.F) : "r";
        std::string &W = Stage == StageGeometry ? Emit : Writes;
        if (X.Builtin.empty()) {
          std::string N = "koi_out" + std::to_string(X.Loc);
          Globals += "layout(location = " + std::to_string(X.Loc) + ") " + (Tcs ? "" : X.Qual) + "out " + X.Type + " " +
                     N + (Tcs ? "[]" : "") + ";\n";
          W += "  " + N + (Tcs ? "[gl_InvocationID]" : "") + " = " + Src + ";\n";
          ++NT;
        } else if (X.Builtin == "gl_SampleMask[0]")
          W += "  gl_SampleMask[0] = int(" + Src + ");\n";
        else if (Tcs && X.Builtin == "gl_Position")
          W += "  gl_out[gl_InvocationID].gl_Position = " + Src + ";\n";
        else
          W += "  " + X.Builtin + " = " + Src + ";\n";
      }
      if (Stage == StageGeometry && !OT.isNull())
        Globals += "void koi_emit(" + type(OT, FD->getLocation()) + " r) {\n" + Emit + "  EmitVertex();\n}\n";
      if (Stage == StageFragment) K.NTargets = NT;
      std::string Tail;
      if (GT != "void" && !endsInReturn(FD->getBody())) Tail = "  return " + zero(RT, FD->getLocation()) + ";\n";
      KC.Decls = Layout + Push + Globals + (Stage == StageFragment ? "#define koi_discard() discard\n" : "") + Shared;
      KC.Body = GT + " koi_entry() {\n" + Prologue + join(B) + Tail + "}\nvoid main() {\n" + PlsIn +
                (GT == "void" ? "  koi_entry();\n" : "  " + GT + " r = koi_entry();\n" + Writes) + PlsOut + "}\n";
    }
    KC.Deps = joinDeps();
    KC.Flags = CurFlags;
    if (!CurErr.empty()) KC.Flags |= FlagBroken, KC.Body = CurErr;
    K.ArgsSize = ArgsEnd ? (unsigned)roundUp(16, roundUp(MaxA, ArgsEnd)) : 0;
    K.Flags = CurFlags;
    // Attach to the kernel the first backend described, or describe it.
    for (auto &E : Out.Kernels)
      if (E.Name == K.Name) {
        E.Glsl = KC;
        E.HasGlsl = true;
        return;
      }
    K.Glsl = KC;
    K.HasGlsl = true;
    K.Deps.clear();
    K.Body.clear();
    Out.Kernels.push_back(K);
  }

  // The C type of a by-value kernel parameter in the launch stub (compiled
  // without the user's headers): Koi's vector types and the basic types; user
  // structs as an opaque byte array of the right size and alignment.
  std::string cType(QualType QT) {
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    if (auto *ET = T->getAs<EnumType>()) return cType(ET->getDecl()->getIntegerType());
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
      default: return "int";
      }
    }
    if (auto *RT = T->getAs<RecordType>()) {
      if (vecInfo(RT->getDecl())) return RT->getDecl()->getName().str();
      std::string N = "koi__v_" + mangle(type(T, SourceLocation()));
      if (Out.StubTypes.find("struct " + N + " ") == std::string::npos)
        Out.StubTypes += "struct " + N + " { _Alignas(" + std::to_string(alignOf(T)) + ") unsigned char b[" +
                         std::to_string(sizeOf(T)) + "]; };\n";
      return "struct " + N;
    }
    return "int";
  }
};

} // namespace

// Runs the GLSL emitter over a translation unit (Consumer, emitter.cpp).
// Generic: generic code (__compute__, __device__) is compiled for Vulkan, not
// just namespaced __koiv_ code, which is always strict.
void emitGlsl(ASTContext &Ctx, DiagnosticsEngine &Diags, TuOutput &T, bool Strict, bool Generic) {
  GlslEmitter Em(Ctx, Diags, T, Strict);
  for (Decl *D : Ctx.getTranslationUnitDecl()->decls())
    if (auto *FD = dyn_cast<FunctionDecl>(D); FD && FD->doesThisDeclarationHaveABody() && onDevice(kindOf(FD)))
      Em.collectSharedAddr(FD->getBody());
  for (Decl *D : Ctx.getTranslationUnitDecl()->decls()) {
    auto *FD = dyn_cast<FunctionDecl>(D);
    if (!FD) continue;
    unsigned M = entryBackends(FD);
    if (M ? !(M & BkVulkan) : !Generic) continue;
    Em.Strict = Strict || M;
    if (!FD->doesThisDeclarationHaveABody() && hasOwnAnnotation(FD, NWgslFile)) {
      Kind K = kindOf(FD);
      if (isEntry(K))
        Em.unsupported(FD, std::string(K == KCompute ? "kernels" : "shaders") +
                               " with a koiw_wgsl_file body are WebGPU-only: declare them under #ifdef "
                               "__KOI_BACKEND_WEBGPU__");
      continue;
    }
    if (!FD->doesThisDeclarationHaveABody()) continue;
    Kind K = kindOf(FD);
    if (K == KCompute) Em.entry(FD, StageCompute);
    else if (K == KVertex) Em.entry(FD, StageVertex);
    else if (K == KFragment) Em.entry(FD, StageFragment);
    else if (K == KGeometry) Em.entry(FD, StageGeometry);
    else if (K == KTessControl) Em.entry(FD, StageTessControl);
    else if (K == KTessEval) Em.entry(FD, StageTessEval);
    else if (K == KTask) Em.entry(FD, StageTask);
    else if (K == KMesh) Em.entry(FD, StageMesh);
    else if (onDevice(K)) Em.deviceFn(FD);
    Em.drain();
  }
  Em.Strict = Strict;
  Em.drain();
  T.Backends |= BkVulkan;
}

} // namespace koi
