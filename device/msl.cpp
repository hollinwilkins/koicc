// msl.cpp - the C -> MSL translation, for Metal.
//
// MSL is C++, so most of C carries over as it is: pointers are real
// pointers, structs have C's layout (Koi's vector types match MSL's float3,
// half4, ...), and expressions keep their meaning. What differs is address
// spaces. A pointer in MSL points into device, threadgroup, thread or
// constant memory, and the space is part of its type. The emitter leaves it
// to the Metal compiler to work them out:
//
//   - every device function is a template, over the context (below) and over
//     each pointer parameter's type, so `float *p` takes whatever pointer a
//     caller passes;
//   - pointer variables are `auto`, from their initializer (Koi already
//     requires one), and pointer-returning functions return `auto`;
//   - pointer casts go through koi_pcast<T>(p), which keeps p's space;
//   - pointers stored in memory (struct fields, kernel arguments) are device
//     pointers, the GPU addresses of Metal 3.
//
// Each kernel is its own Metal library, with its entry point koi_main. MSL
// declares threadgroup variables only in the kernel itself, so a kernel
// declares every workgroup variable it reaches, and device functions reach
// them, and the built-in variables, through a context struct (KoiC) passed
// to every device function as koi_c. A workgroup variable is an item
// "KOI_WGVAR(type, name, dims)", which the runtime expands twice: as a
// pointer member of KoiC and as the declaration in the kernel.
#include "common.h"
#include "koi_device.h"
#include "clang/AST/AST.h"
#include "clang/AST/RecordLayout.h"
#include "clang/Basic/SourceManager.h"
#include "llvm/Support/xxhash.h"
#include <functional>

using namespace clang;

namespace koi {
namespace {

using Lines = std::vector<std::string>;

class MslEmitter {
public:
  ASTContext &Ctx;
  DiagnosticsEngine &Diags;
  TuOutput &Out;
  SourceManager &SM;
  bool Strict;

  MslEmitter(ASTContext &C, DiagnosticsEngine &D, TuOutput &O, bool Strict)
      : Ctx(C), Diags(D), Out(O), SM(C.getSourceManager()), Strict(Strict) {}

  // As in the GLSL emitter: on a default backend, code that can't be
  // translated only makes the items using it unavailable (FlagBroken).
  std::set<std::pair<unsigned, std::string>> Reported;
  std::string CurErr;
  void err(SourceLocation L, const std::string &M) {
    std::string Msg = M + " (Metal)";
    if (!Strict) {
      if (CurErr.empty()) CurErr = locStr(L) + ": " + Msg;
      return;
    }
    if (!Reported.insert({L.getRawEncoding(), Msg}).second) return;
    Diags.Report(L, Diags.getCustomDiagID(DiagnosticsEngine::Error, "%0")) << Msg;
  }
  void addItem(const std::string &Name, const std::string &Deps, const std::string &Text, unsigned Flags,
               const std::string &Loc, bool Struct = false) {
    Item I{Name, Deps, Text, Flags, Loc};
    if (!CurErr.empty()) I.Flags |= FlagBroken, I.Wgsl = CurErr;
    if (Struct) Out.MslStructs[Name] = I;
    else Out.MslItems.push_back(I);
  }
  bool haveItem(const std::string &N) {
    for (auto &I : Out.MslItems)
      if (I.Name == N) return true;
    return false;
  }

  // ---- per-function state
  std::set<std::string> CurDeps;
  unsigned CurFlags = 0;
  const FunctionDecl *CurFn = nullptr;
  std::map<const VarDecl *, std::string> Names;
  Lines Pre;
  unsigned TmpN = 0;

  // ---- whole-TU state
  std::map<const RecordDecl *, std::string> StructNames;
  std::set<std::string> Done;              // items emitted (functions, helpers)
  std::vector<const FunctionDecl *> Queue; // functions to emit

  std::string tmp() { return "t_" + std::to_string(TmpN++); }
  void pre(const std::string &S) { Pre.push_back(S); }

  // C++ reserves identifiers containing "__".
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
  uint64_t sizeOf(QualType T) { return T->isIncompleteType() ? 1 : Ctx.getTypeSizeInChars(T).getQuantity(); }
  uint64_t alignOf(QualType T) { return T->isIncompleteType() ? 1 : Ctx.getTypeAlignInChars(T).getQuantity(); }

  // ---- types
  bool isMatrix(QualType T) {
    auto *RT = T.getCanonicalType()->getAs<RecordType>();
    const VecInfo *V = RT ? vecInfo(RT->getDecl()) : nullptr;
    return V && V->Matrix;
  }
  std::string vecName(const RecordDecl *RD) {
    static const std::map<std::string, std::string> M = {
        {"koi_f32_2", "float2"},    {"koi_f32_3", "float3"},     {"koi_f32_4", "float4"},   {"koi_i32_2", "int2"},
        {"koi_i32_3", "int3"},      {"koi_i32_4", "int4"},       {"koi_u32_2", "uint2"},    {"koi_u32_3", "uint3"},
        {"koi_u32_4", "uint4"},     {"koi_f16_2", "half2"},      {"koi_f16_3", "half3"},    {"koi_f16_4", "half4"},
        {"koi_f32_2x2", "float2x2"}, {"koi_f32_3x3", "float3x3"}, {"koi_f32_4x4", "float4x4"}, {"koi_u8_4", "uchar4"},
        {"koi_i8_4", "char4"},      {"koi_u16_2", "ushort2"},    {"koi_i16_2", "short2"},     {"koi_unorm8x4", "uint"},
        {"koi_snorm8x4", "uint"},   {"koi_unorm16x2", "uint"},   {"koi_snorm16x2", "uint"}, {"koi_unorm10_10_10_2", "uint"},
        {"koi_unorm16x4", "uint2"}, {"koi_snorm16x4", "uint2"},
    };
    auto It = M.find(RD->getName().str());
    return It == M.end() ? "" : It->second;
  }
  // Packed types: one or two words in MSL (as in WGSL), not structs.
  bool isPacked(const RecordDecl *RD) {
    std::string V = vecName(RD);
    return V == "uint" || V == "uint2";
  }

  // The MSL type; arrays as T[N]. Pointers are device pointers (the space of
  // pointers stored in memory).
  std::string type(QualType QT, SourceLocation L) {
    if (QT.isNull() || QT->isDependentType()) return "int";
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    if (auto *BT = T->getAs<BuiltinType>()) {
      switch (BT->getKind()) {
      case BuiltinType::Int: return "int";
      case BuiltinType::UInt: return "uint";
      case BuiltinType::Float: return "float";
      case BuiltinType::Double: err(L, "'double' is not supported in device code (Metal has no 64-bit floats)"); return "float";
      case BuiltinType::Float16: case BuiltinType::Half: CurFlags |= FlagF16; return "half";
      case BuiltinType::Bool: return "bool";
      case BuiltinType::Void: return "void";
      case BuiltinType::Long: case BuiltinType::LongLong: return Ctx.getTypeSize(T) == 32 ? "int" : "long";
      case BuiltinType::ULong: case BuiltinType::ULongLong: return Ctx.getTypeSize(T) == 32 ? "uint" : "ulong";
      case BuiltinType::Char_S: case BuiltinType::SChar: return "char";
      case BuiltinType::Char_U: case BuiltinType::UChar: return "uchar";
      case BuiltinType::Short: return "short";
      case BuiltinType::UShort: return "ushort";
      case BuiltinType::LongDouble: err(L, "'long double' is not supported in device code"); return "float";
      default: err(L, "type '" + QT.getAsString() + "' is not supported in device code"); return "int";
      }
    }
    if (auto *ET = T->getAs<EnumType>()) return type(ET->getDecl()->getIntegerType(), L);
    if (auto *RT = T->getAs<RecordType>()) {
      std::string V = vecName(RT->getDecl());
      if (!V.empty()) {
        if (V[0] == 'h') CurFlags |= FlagF16;
        return V;
      }
      StringRef RN = RT->getDecl()->getName();
      if (RN.starts_with("koiv_coopmat_")) {
        err(L, "'" + RN.str() + "' is a Vulkan type (Metal has koim_simdgroup_matrix types)");
        return "int";
      }
      return structType(RT->getDecl(), L);
    }
    if (auto *AT = dyn_cast<ConstantArrayType>(T.getTypePtr())) {
      // int[4][8]: the outer dimension first
      std::string E = type(AT->getElementType(), L), D = "[" + std::to_string(AT->getSize().getZExtValue()) + "]";
      size_t B = E.find('[');
      return B == std::string::npos ? E + D : E.substr(0, B) + D + E.substr(B);
    }
    if (T->isArrayType()) {
      err(L, "arrays without a constant size are not supported in device code");
      return "int";
    }
    if (isHandleType(QT)) {
      err(L, "textures and samplers can't be stored or copied in device code");
      return "int";
    }
    if (T->isPointerType()) return ptrType(T->getPointeeType(), L);
    if (auto *AT = T->getAs<AtomicType>()) return type(AT->getValueType(), L);
    err(L, "type '" + QT.getAsString() + "' is not supported in device code");
    return "int";
  }
  // A device pointer to P.
  std::string ptrType(QualType P, SourceLocation L) {
    QualType U = P.getUnqualifiedType();
    if (auto *AT = U->getAs<AtomicType>()) U = AT->getValueType();
    std::string S;
    auto *RT = U.getCanonicalType()->getAs<RecordType>();
    if (InFields && RT && vecName(RT->getDecl()).empty() && !RT->getDecl()->isUnion()) {
      // A struct's pointer field: the pointee is declared ahead, so structs
      // may point at each other.
      std::set<std::string> Keep = CurDeps;
      int Saved = InFields;
      InFields = 0;
      S = type(U, L);
      InFields = Saved;
      CurDeps.swap(Keep);
      FwdDecls.insert(S);
    } else
      S = U->isVoidType() ? "void" : type(U, L);
    if (U->isPointerType()) return S + " device" + (P.isConstQualified() ? " const" : "") + " *";
    return std::string("device ") + (P.isConstQualified() ? "const " : "") + S + " *";
  }
  // The pointee type of a cast: P with its const, no space (koi_pcast adds the source's).
  std::string pointee(QualType P, SourceLocation L) {
    QualType U = P.getUnqualifiedType();
    if (auto *AT = U->getAs<AtomicType>()) U = AT->getValueType();
    std::string S = U->isVoidType() ? "void" : type(U, L);
    return (P.isConstQualified() ? "const " : "") + S;
  }
  std::string decl(QualType QT, const std::string &Name, SourceLocation L) {
    std::string T = type(QT, L);
    size_t B = T.find('[');
    if (B == std::string::npos) return T + " " + Name;
    return T.substr(0, B) + " " + Name + T.substr(B);
  }

  // A description of struct RD's C layout, for its MSL name's hash: the
  // name is known before its fields are emitted (which may point back at it).
  std::string fieldDesc(QualType T) {
    T = T.getCanonicalType().getUnqualifiedType();
    if (auto *AT = dyn_cast<ConstantArrayType>(T.getTypePtr()))
      return fieldDesc(AT->getElementType()) + "[" + std::to_string(AT->getSize().getZExtValue()) + "]";
    if (auto *RT = T->getAs<RecordType>())
      if (const RecordDecl *D = RT->getDecl()->getDefinition()) return recordDesc(D);
    return T.getAsString();
  }
  std::string recordDesc(const RecordDecl *Def) {
    const ASTRecordLayout &RL = Ctx.getASTRecordLayout(Def);
    std::string D = Def->getName().str() + "(" + std::to_string(RL.getSize().getQuantity()) + "){";
    unsigned I = 0;
    for (FieldDecl *F : Def->fields())
      D += F->getName().str() + ":" + fieldDesc(F->getType()) + "@" + std::to_string(RL.getFieldOffset(I++) / 8) + ";";
    return D + "}";
  }
  // Size and alignment of T in MSL (without explicit padding).
  void mslLayout(QualType QT, uint64_t &S, uint64_t &A) {
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    if (auto *AT = T->getAs<AtomicType>()) T = AT->getValueType().getCanonicalType();
    if (auto *AT = dyn_cast<ConstantArrayType>(T.getTypePtr())) {
      mslLayout(AT->getElementType(), S, A);
      S *= AT->getSize().getZExtValue();
      return;
    }
    if (T->isPointerType()) {
      S = A = 8;
      return;
    }
    if (auto *RT = T->getAs<RecordType>()) {
      static const std::map<std::string, std::pair<int, int>> V = {
          {"float2", {8, 8}},   {"float3", {16, 16}},   {"float4", {16, 16}},   {"int2", {8, 8}},     {"int3", {16, 16}},
          {"int4", {16, 16}},   {"uint2", {8, 8}},      {"uint3", {16, 16}},    {"uint4", {16, 16}},  {"half2", {4, 4}},
          {"half3", {8, 8}},    {"half4", {8, 8}},      {"float2x2", {16, 8}},  {"float3x3", {48, 16}},
          {"float4x4", {64, 16}}, {"uint", {4, 4}},
          {"uchar4", {4, 4}},   {"char4", {4, 4}},      {"ushort2", {4, 4}},    {"short2", {4, 4}}};
      auto It = V.find(vecName(RT->getDecl()));
      if (It != V.end()) {
        S = It->second.first;
        A = It->second.second;
        return;
      }
      const RecordDecl *Def = RT->getDecl()->getDefinition();
      S = Def ? Ctx.getASTRecordLayout(Def).getSize().getQuantity() : 4; // (padded to the C size)
      A = 1;
      if (Def)
        for (FieldDecl *F : Def->fields()) {
          uint64_t FS, FA;
          mslLayout(F->getType(), FS, FA);
          A = std::max(A, FA);
        }
      return;
    }
    S = A = std::max<uint64_t>(1, Ctx.getTypeSizeInChars(T).getQuantity());
  }

  int InFields = 0;                // > 0 while emitting a struct's fields
  std::set<std::string> FwdDecls;  // structs those fields point to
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
    const RecordDecl *Def = RD->getDefinition();
    if (!Def) {
      StructNames[RD] = N;
      err(L, "incomplete struct type in device code");
      return N;
    }
    // Files may define different structs of the same name: the name has a
    // hash of the definition.
    N += "_" + hex8(llvm::xxh3_64bits(N + recordDesc(Def)));
    StructNames[RD] = N;
    const ASTRecordLayout &RL = Ctx.getASTRecordLayout(Def);
    std::set<std::string> Saved, SavedFwd;
    Saved.swap(CurDeps);
    SavedFwd.swap(FwdDecls);
    std::string SavedErr;
    SavedErr.swap(CurErr);
    std::string Body = " {\n";
    // Fields at their C offsets: explicit padding where C's alignment
    // (_Alignas) is more than MSL's.
    uint64_t At = 0, MaxA = 1;
    unsigned NF = 0, Pad = 0;
    ++InFields;
    for (FieldDecl *F : Def->fields()) {
      if (F->isBitField()) err(F->getLocation(), "bit fields are not supported in device code");
      uint64_t Off = RL.getFieldOffset(NF++) / 8, S, A;
      mslLayout(F->getType(), S, A);
      MaxA = std::max(MaxA, A);
      if (Off < roundUp(A, At) || Off % A)
        err(F->getLocation(), "field '" + F->getName().str() + "' has no MSL layout matching C");
      else if (Off > roundUp(A, At))
        Body += "  uchar _p" + std::to_string(Pad++) + "[" + std::to_string(Off - At) + "];\n";
      Body += "  " + decl(F->getType(), ident("m_" + F->getName().str()), F->getLocation()) + ";\n";
      At = Off + S;
    }
    --InFields;
    uint64_t Size = RL.getSize().getQuantity();
    if (NF && roundUp(MaxA, At) < Size)
      Body += "  uchar _p" + std::to_string(Pad++) + "[" + std::to_string(Size - At) + "];\n";
    if (!NF) Body += "  uint _empty;\n";
    Body += "};\n";
    if (NF)
      Body += "static_assert(sizeof(" + N + ") == " + std::to_string(Size) + ", \"" + N +
              " has a different layout in MSL than in C (a Koi bug)\");\n";
    std::string Fwd;
    for (auto &D : FwdDecls) Fwd += "struct " + D + ";\n";
    Body = Fwd + "struct " + N + Body;
    std::string Deps;
    for (auto &D : CurDeps) Deps += (Deps.empty() ? "" : ",") + D;
    Saved.swap(CurDeps);
    SavedFwd.swap(FwdDecls);
    addItem(N, Deps, Body, 0, locStr(RD->getLocation()), true);
    SavedErr.swap(CurErr);
    CurDeps.insert(N);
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
    if (TY == "long") {
      if (V.isSigned() && V.getSExtValue() == INT64_MIN) return "(-9223372036854775807l - 1l)";
      return std::string(S) + "l";
    }
    if (TY == "ulong") return std::string(S) + "ul";
    if (TY == "bool") return V.getBoolValue() ? "true" : "false";
    return TY + "(" + std::string(S) + ")";
  }
  std::string floatLit(const llvm::APFloat &V0, QualType T) {
    llvm::APFloat V = V0;
    std::string TY = type(T, SourceLocation());
    bool Lost;
    if (V.isInfinity()) return V.isNegative() ? "(-INFINITY)" : "INFINITY";
    if (V.isNaN()) return "NAN";
    V.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven, &Lost);
    char B[64];
    snprintf(B, sizeof B, "%.9g", V.convertToDouble());
    std::string S = B;
    if (S.find_first_of(".eE") == std::string::npos) S += ".0";
    return S + (TY == "half" ? "h" : "f");
  }
  std::string zero(QualType QT, SourceLocation L) {
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    if (T->isPointerType()) return "(" + type(T, L) + ")nullptr";
    std::string TY = type(T, L);
    if (TY == "bool") return "false";
    if (T->isArrayType()) return "{}";
    return TY + "{}";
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
  std::string cond(const Expr *E) { return "bool(" + expr(E) + ")"; }

  // ---- names
  std::string name(const VarDecl *VD) {
    auto It = Names.find(VD);
    if (It != Names.end()) return It->second;
    std::string N = ident("v_" + VD->getName().str());
    if (VD->getName().empty()) N = "v_Z" + std::to_string(Names.size());
    Names[VD] = N;
    return N;
  }
  // A workgroup variable: an item the runtime declares in the kernel, reached
  // through koi_c.
  std::string sharedName(const VarDecl *VD) {
    const FunctionDecl *F = dyn_cast_or_null<FunctionDecl>(VD->getDeclContext());
    std::string N = F ? "w_" + F->getName().str() + "_" + VD->getName().str()
                      : "w_" + VD->getName().str() + "_t" + Out.TuHash;
    N = ident(N);
    if (!haveItem(N)) {
      std::set<std::string> Saved;
      Saved.swap(CurDeps);
      std::string SavedErr;
      SavedErr.swap(CurErr);
      std::string T = type(VD->getType(), VD->getLocation()), Dims;
      size_t B = T.find('[');
      if (B != std::string::npos) Dims = T.substr(B), T = T.substr(0, B);
      std::string Deps;
      for (auto &X : CurDeps) Deps += (Deps.empty() ? "" : ",") + X;
      Saved.swap(CurDeps);
      addItem(N, Deps, "KOI_WGVAR(" + T + ", " + N + ", " + Dims + ")\n", FlagWorkgroupVar, "");
      SavedErr.swap(CurErr);
    }
    CurDeps.insert(N);
    return "(*koi_c." + N + ")";
  }
  std::string constName(const VarDecl *VD) {
    std::string N = ident("c_" + VD->getName().str() +
                          (VD->getFormalLinkage() == Linkage::External ? "" : "_t" + Out.TuHash));
    if (!haveItem(N)) {
      if (!VD->getType().isConstQualified() || !VD->hasInit()) {
        err(VD->getLocation(), "global variables in device code must be const and initialized (or __workgroup__)");
        return N;
      }
      std::set<std::string> Saved;
      Saved.swap(CurDeps);
      std::string SavedErr;
      SavedErr.swap(CurErr);
      std::string Init = initExpr(VD->getInit(), VD->getType());
      std::string D = "constant " + decl(VD->getType(), N, VD->getLocation()) + " = " + Init + ";\n";
      std::string Deps;
      for (auto &X : CurDeps) Deps += (Deps.empty() ? "" : ",") + X;
      Saved.swap(CurDeps);
      addItem(N, Deps, D, 0, locStr(VD->getLocation()));
      SavedErr.swap(CurErr);
    }
    CurDeps.insert(N);
    return N;
  }

  std::string builtin(const std::string &N) {
    static const std::map<std::string, std::string> M = {
        {"__koi_builtin_global_id", "koi_c.gid"},
        {"__koi_builtin_local_id", "koi_c.lid"},
        {"__koi_builtin_workgroup_id", "koi_c.wgid"},
        {"__koi_builtin_num_workgroups", "koi_c.nwg"},
        {"__koi_builtin_local_index", "koi_c.lidx"},
        {"__koi_builtin_subgroup_size", "koi_c.sgsize"},
        {"__koi_builtin_subgroup_invocation_id", "koi_c.sglane"},
    };
    auto It = M.find(N);
    if (It == M.end()) {
      if (N.compare(0, 14, "__koi_builtin_") == 0) return "!";
      return "";
    }
    if (N.find("subgroup") != std::string::npos) CurFlags |= FlagSubgroups;
    return It->second;
  }

  // ---- expressions
  std::string member(const std::string &B, QualType BT, const FieldDecl *F) {
    if (!F) return B;
    auto *RT = BT.getCanonicalType()->getAs<RecordType>();
    if (RT && !vecName(RT->getDecl()).empty()) {
      if (isMatrix(BT)) return B; // .c: the matrix's columns
      if (isPacked(RT->getDecl())) return B; // .bits
      return B + "." + F->getName().str();
    }
    return B + "." + ident("m_" + F->getName().str());
  }

  std::string expr(const Expr *E) {
    if (!E) return "0";
    E = skipParens(E);
    std::string F;
    if (fold(E, F)) return F;
    if (auto *IL = dyn_cast<IntegerLiteral>(E))
      return intLit(llvm::APSInt(IL->getValue(), !E->getType()->isSignedIntegerType()), E->getType());
    if (auto *CL = dyn_cast<CharacterLiteral>(E)) return intLit(llvm::APSInt::get(CL->getValue()), E->getType());
    if (auto *FL = dyn_cast<FloatingLiteral>(E)) return floatLit(FL->getValue(), E->getType());
    if (isa<StringLiteral>(E)) {
      err(E->getExprLoc(), "strings are not supported in device code");
      return "0";
    }
    if (auto *DR = dyn_cast<DeclRefExpr>(E)) {
      if (auto *EC = dyn_cast<EnumConstantDecl>(DR->getDecl())) return intLit(EC->getInitVal(), E->getType());
      auto *VD = dyn_cast<VarDecl>(DR->getDecl());
      if (!VD) {
        err(E->getExprLoc(), "unsupported name in device code");
        return "0";
      }
      std::string B = builtin(VD->getName().str());
      if (B == "!") {
        err(E->getExprLoc(), "'" + builtinCName(builtinVars().at(VD->getName().str())) +
                                 "' is not supported on Metal yet");
        return "0";
      }
      if (!B.empty()) return B;
      if (hasAnnotation(VD, NWorkgroup)) return sharedName(VD);
      if (VD->hasGlobalStorage()) return constName(VD);
      return name(VD);
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E)) return unary(UO);
    if (auto *CAO = dyn_cast<CompoundAssignOperator>(E))
      return "(" + expr(CAO->getLHS()) + " " + BinaryOperator::getOpcodeStr(CAO->getOpcode()).str() + " " +
             expr(CAO->getRHS()) + ")";
    if (auto *BO = dyn_cast<BinaryOperator>(E)) return binary(BO);
    if (auto *CO = dyn_cast<ConditionalOperator>(E))
      return "(" + cond(CO->getCond()) + " ? " + expr(CO->getTrueExpr()) + " : " + expr(CO->getFalseExpr()) + ")";
    if (auto *CE = dyn_cast<CastExpr>(E)) return castExpr(CE);
    if (auto *C = dyn_cast<CallExpr>(E)) return call(C);
    if (auto *ME = dyn_cast<MemberExpr>(E)) {
      auto *Fd = dyn_cast<FieldDecl>(ME->getMemberDecl());
      if (ME->isArrow()) return member("(*" + expr(ME->getBase()) + ")", ME->getBase()->getType()->getPointeeType(), Fd);
      return member(expr(ME->getBase()), ME->getBase()->getType(), Fd);
    }
    if (auto *AS = dyn_cast<ArraySubscriptExpr>(E)) {
      const Expr *B = AS->getBase(), *I = AS->getIdx();
      return expr(B) + "[" + expr(I) + "]";
    }
    if (auto *IL = dyn_cast<InitListExpr>(E)) return initExpr(IL, E->getType());
    if (auto *CL = dyn_cast<CompoundLiteralExpr>(E)) {
      QualType T = E->getType();
      std::string I = initExpr(CL->getInitializer(), T);
      if (T->isArrayType() || I.empty() || I[0] != '{') return I;
      return type(T, E->getExprLoc()) + I;
    }
    if (auto *UE = dyn_cast<UnaryExprOrTypeTraitExpr>(E)) {
      Expr::EvalResult ER;
      if (UE->EvaluateAsInt(ER, Ctx)) return intLit(ER.Val.getInt(), E->getType());
    }
    if (isa<ImplicitValueInitExpr>(E)) return zero(E->getType(), E->getExprLoc());
    if (auto *AE = dyn_cast<AtomicExpr>(E)) return atomic(AE);
    if (auto *GS = dyn_cast<GenericSelectionExpr>(E)) return expr(GS->getResultExpr());
    if (isa<StmtExpr>(E)) {
      err(E->getExprLoc(), "statement expressions are not supported in device code");
      return "0";
    }
    err(E->getExprLoc(), std::string("unsupported expression in device code (") + E->getStmtClassName() + ")");
    return "0";
  }

  std::string unary(const UnaryOperator *UO) {
    const Expr *S = UO->getSubExpr();
    switch (UO->getOpcode()) {
    case UO_Minus: return "(-" + expr(S) + ")";
    case UO_Plus: return "(+" + expr(S) + ")";
    case UO_Not: return "(~" + expr(S) + ")";
    case UO_LNot: return "(!" + cond(S) + ")";
    case UO_Deref: return "(*" + expr(S) + ")";
    case UO_AddrOf: return "(&" + expr(S) + ")";
    case UO_Extension: return expr(S);
    case UO_PreInc: return "(++" + expr(S) + ")";
    case UO_PreDec: return "(--" + expr(S) + ")";
    case UO_PostInc: return "(" + expr(S) + "++)";
    case UO_PostDec: return "(" + expr(S) + "--)";
    default: break;
    }
    err(UO->getExprLoc(), "unsupported operator in device code");
    return "0";
  }

  std::string binary(const BinaryOperator *BO) {
    const Expr *A = BO->getLHS(), *B = BO->getRHS();
    BinaryOperatorKind Op = BO->getOpcode();
    if (Op == BO_Comma) return "(" + expr(A) + ", " + expr(B) + ")";
    if (Op == BO_LAnd || Op == BO_LOr)
      return "(" + cond(A) + " " + BO->getOpcodeStr().str() + " " + cond(B) + ")";
    return "(" + expr(A) + " " + BO->getOpcodeStr().str() + " " + expr(B) + ")";
  }

  std::string castExpr(const CastExpr *CE) {
    const Expr *S = CE->getSubExpr();
    QualType To = CE->getType();
    SourceLocation L = CE->getExprLoc();
    switch (CE->getCastKind()) {
    case CK_LValueToRValue: case CK_NoOp: case CK_ArrayToPointerDecay: case CK_FunctionToPointerDecay:
    case CK_BuiltinFnToFnPtr: case CK_AtomicToNonAtomic: case CK_NonAtomicToAtomic:
      return expr(S);
    case CK_ToVoid: return "(void)" + expr(S);
    case CK_NullToPointer: return zero(To, L);
    case CK_BitCast: {
      if (S->getType()->isPointerType() && To->isPointerType())
        return "koi_pcast<" + pointee(To->getPointeeType(), L) + ">(" + expr(S) + ")";
      break;
    }
    case CK_IntegralToPointer:
      return "reinterpret_cast<" + type(To, L) + ">(ulong(" + expr(S) + "))";
    case CK_PointerToIntegral: return type(To, L) + "(koi_paddr(" + expr(S) + "))";
    case CK_PointerToBoolean: return "(" + expr(S) + " != nullptr)";
    case CK_FloatingCast: {
      // a double constant converted to float: the float literal
      if (auto *FL = dyn_cast<FloatingLiteral>(skipParens(S))) return floatLit(FL->getValue(), To);
      return type(To, L) + "(" + expr(S) + ")";
    }
    case CK_IntegralCast: case CK_IntegralToFloating: case CK_FloatingToIntegral: case CK_IntegralToBoolean:
    case CK_FloatingToBoolean: case CK_BooleanToSignedIntegral: {
      std::string T = type(To, L), V = expr(S);
      if (CE->getCastKind() == CK_BooleanToSignedIntegral) return "(-" + T + "(" + V + "))";
      if (type(S->getType(), L) == T) return V;
      return T + "(" + V + ")";
    }
    default: break;
    }
    err(L, std::string("unsupported conversion in device code (") + CE->getCastKindName() + ")");
    return "0";
  }

  // An initializer: braces for arrays and structs, constructors for vectors.
  std::string initExpr(const Expr *E, QualType T) {
    E = skipParens(E);
    auto *IL = dyn_cast<InitListExpr>(E);
    if (!IL) return expr(E);
    if (IL->isStringLiteralInit()) {
      err(E->getExprLoc(), "strings are not supported in device code");
      return "0";
    }
    QualType C = T.getCanonicalType();
    SourceLocation L = E->getExprLoc();
    if (auto *CA = dyn_cast<ConstantArrayType>(C.getTypePtr())) {
      std::string R = "{";
      uint64_t N = CA->getSize().getZExtValue();
      for (uint64_t i = 0; i < N; ++i) {
        std::string V = i < IL->getNumInits() ? initExpr(IL->getInit(i), CA->getElementType())
                        : IL->hasArrayFiller() ? initExpr(IL->getArrayFiller(), CA->getElementType())
                                               : zero(CA->getElementType(), L);
        R += (i ? ", " : "") + V;
      }
      return R + "}";
    }
    if (auto *RT = C->getAs<RecordType>()) {
      const RecordDecl *RD = RT->getDecl();
      std::string V = vecName(RD);
      if (!V.empty()) {
        if (isPacked(RD)) return IL->getNumInits() ? initExpr(IL->getInit(0), RD->field_begin()->getType()) : V + "(0)";
        if (isMatrix(C)) { // { { c0, c1, ... } }
          std::string R = V + "(";
          const InitListExpr *In = IL->getNumInits() == 1 ? dyn_cast<InitListExpr>(skipParens(IL->getInit(0))) : nullptr;
          QualType Col = RD->field_begin()->getType()->getAsArrayTypeUnsafe()->getElementType();
          unsigned NC = cast<ConstantArrayType>(RD->field_begin()->getType().getCanonicalType().getTypePtr())
                            ->getSize().getZExtValue();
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
      structType(RD, L);
      std::string R = "{";
      unsigned i = 0;
      for (FieldDecl *F : RD->getDefinition()->fields()) {
        R += (i ? ", " : "") + (i < IL->getNumInits() ? initExpr(IL->getInit(i), F->getType()) : zero(F->getType(), L));
        ++i;
      }
      return R + "}";
    }
    if (IL->getNumInits() == 1) return initExpr(IL->getInit(0), T);
    if (IL->getNumInits() == 0) return zero(T, L);
    err(L, "unsupported initializer in device code");
    return "0";
  }

  // ---- atomics (C11 builtins)
  // MSL's atomics are relaxed; acquire and release are fences around them
  // (atomic_thread_fence, MSL 3.2).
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
    if (!memoryOrder(A->getOrder(), Ord) || !memoryOrder(A->getOrderFail(), OrdF)) {
      err(L, "an atomic's memory order must be a constant in device code");
      return "0";
    }
    AtomicExpr::AtomicOp Op0 = A->getOp();
    bool IsLoad = Op0 == AtomicExpr::AO__c11_atomic_load || Op0 == AtomicExpr::AO__atomic_load_n;
    bool IsStore = Op0 == AtomicExpr::AO__c11_atomic_store || Op0 == AtomicExpr::AO__atomic_store_n ||
                   Op0 == AtomicExpr::AO__c11_atomic_init;
    auto acq = [](int64_t O) { return O == 1 || O == 2 || O == 4 || O == 5; };
    bool Acq = !IsStore && (acq(Ord) || acq(OrdF)), Rel = !IsLoad && (Ord == 3 || Ord == 4 || Ord == 5);
    std::string R = atomicOp(A);
    if (Acq || Rel) CurFlags |= FlagMemoryModel;
    if (Rel) R = "(koi_release(), " + R + ")";
    if (Acq) R = IsStore || type(A->getType(), L) == "void" ? "(" + R + ", koi_acquire())" : "koi_acquired(" + R + ")";
    return R;
  }
  std::string atomicOp(const AtomicExpr *A) {
    SourceLocation L = A->getExprLoc();
    QualType VT = A->getPtr()->getType()->getPointeeType();
    if (auto *AT = VT->getAs<AtomicType>()) VT = AT->getValueType();
    std::string TY = type(VT, L), P = expr(A->getPtr());
    uint64_t Sz = sizeOf(VT);
    auto val = [&]() { return TY + "(" + expr(A->getVal1()) + ")"; };
    std::string Op;
    switch (A->getOp()) {
    case AtomicExpr::AO__c11_atomic_init: return "(*" + P + " = " + val() + ")";
    case AtomicExpr::AO__c11_atomic_load: case AtomicExpr::AO__atomic_load_n: Op = "load"; break;
    case AtomicExpr::AO__c11_atomic_store: case AtomicExpr::AO__atomic_store_n: Op = "store"; break;
    case AtomicExpr::AO__c11_atomic_exchange: case AtomicExpr::AO__atomic_exchange_n: Op = "exchange"; break;
    case AtomicExpr::AO__c11_atomic_fetch_add: case AtomicExpr::AO__atomic_fetch_add: Op = "add"; break;
    case AtomicExpr::AO__c11_atomic_fetch_sub: case AtomicExpr::AO__atomic_fetch_sub: Op = "sub"; break;
    case AtomicExpr::AO__c11_atomic_fetch_and: case AtomicExpr::AO__atomic_fetch_and: Op = "and"; break;
    case AtomicExpr::AO__c11_atomic_fetch_or: case AtomicExpr::AO__atomic_fetch_or: Op = "or"; break;
    case AtomicExpr::AO__c11_atomic_fetch_xor: case AtomicExpr::AO__atomic_fetch_xor: Op = "xor"; break;
    case AtomicExpr::AO__c11_atomic_fetch_min: case AtomicExpr::AO__atomic_fetch_min: Op = "min"; break;
    case AtomicExpr::AO__c11_atomic_fetch_max: case AtomicExpr::AO__atomic_fetch_max: Op = "max"; break;
    case AtomicExpr::AO__c11_atomic_compare_exchange_strong: case AtomicExpr::AO__c11_atomic_compare_exchange_weak:
    case AtomicExpr::AO__atomic_compare_exchange_n: Op = "cas"; break;
    default: err(L, "unsupported atomic operation in device code"); return "0";
    }
    if (Sz == 8 && TY != "ulong" && TY != "long") {
      err(L, "unsupported atomic type in device code");
      return "0";
    }
    if (Sz == 8 && Op != "min" && Op != "max" && Op != "load" && Op != "store") {
      // Metal has 64-bit atomic min and max only (Apple8 GPUs and later).
      err(L, "64-bit atomics other than min, max, load and store are not supported");
      return "0";
    }
    if (Sz == 8) CurFlags |= FlagAtomic64;
    if (TY == "float" && Op != "load" && Op != "store" && Op != "exchange" && Op != "add" && Op != "sub") {
      err(L, "float atomics are load, store, exchange, add and sub on Metal");
      return "0";
    }
    // 8- and 16-bit values: compare-and-swap on the word holding them
    // (koi_atomic_sub), as on Vulkan; device memory only.
    std::string Fn = Sz < 4 ? "koi_atomic_small_" : "koi_atomic_";
    if (Op == "cas") return Fn + "cas(" + P + ", " + expr(A->getVal1()) + ", " + TY + "(" + expr(A->getVal2()) + "))";
    if (Op == "load") return Fn + "load(" + P + ")";
    return Fn + Op + "(" + P + ", " + val() + ")";
  }

  // ---- calls
  // Koi's intrinsics are WGSL templates; most WGSL built-ins have the same
  // name in MSL. These don't.
  std::string translateTemplate(const std::string &FnName, std::string T) {
    static const std::map<std::string, std::string> Over = {
        {"koi_workgroup_barrier", "threadgroup_barrier(mem_flags::mem_threadgroup)"},
        {"koi_storage_barrier", "threadgroup_barrier(mem_flags::mem_device)"},
        {"koi_f32_as_u32", "as_type<uint>($0)"}, {"koi_f32_as_i32", "as_type<int>($0)"},
        {"koi_u32_as_f32", "as_type<float>($0)"}, {"koi_i32_as_f32", "as_type<float>($0)"},
        {"koi__frexp_e", "koi_frexp_e($0)"},
        {"koi_subgroup_ballot", "koi_ballot($0)"}, {"koi_subgroup_all", "simd_all($0)"},
        {"koi_subgroup_any", "simd_any($0)"}, {"koi_subgroup_elect", "simd_is_first()"},
        {"koi_unorm16x4_unpack", "float4(unpack_unorm2x16_to_float($0.x), unpack_unorm2x16_to_float($0.y))"},
        {"koi_unorm16x4_pack", "uint2(pack_float_to_unorm2x16($0.xy), pack_float_to_unorm2x16($0.zw))"},
        {"koi_snorm16x4_unpack", "float4(unpack_snorm2x16_to_float($0.x), unpack_snorm2x16_to_float($0.y))"},
        {"koi_snorm16x4_pack", "uint2(pack_float_to_snorm2x16($0.xy), pack_float_to_snorm2x16($0.zw))"},
        {"koi_f32_2x2_identity", "float2x2(1.0f)"}, {"koi_f32_3x3_identity", "float3x3(1.0f)"},
        {"koi_f32_4x4_identity", "float4x4(1.0f)"},
        // byte and 16-bit vectors are real vectors in MSL (packed u32s in WGSL)
        {"koi_u8_4_make", "uchar4(uint4($0, $1, $2, $3))"}, {"koi_u8_4_pack", "uchar4($0)"},
        {"koi_u8_4_unpack", "uint4($0)"}, {"koi_i8_4_make", "char4(int4($0, $1, $2, $3))"},
        {"koi_i8_4_pack", "char4($0)"}, {"koi_i8_4_unpack", "int4($0)"},
        {"koi_u16_2_make", "ushort2(uint2($0, $1))"}, {"koi_u16_2_pack", "ushort2($0)"},
        {"koi_u16_2_unpack", "uint2($0)"}, {"koi_i16_2_make", "short2(int2($0, $1))"},
        {"koi_i16_2_pack", "short2($0)"}, {"koi_i16_2_unpack", "int2($0)"},
    };
    auto It = Over.find(FnName);
    if (It != Over.end()) return It->second;
    struct R { const char *From, *To; };
    static const R Reps[] = {
        {"vec2<f32>", "float2"}, {"vec3<f32>", "float3"}, {"vec4<f32>", "float4"},
        {"vec2<i32>", "int2"}, {"vec3<i32>", "int3"}, {"vec4<i32>", "int4"},
        {"vec2<u32>", "uint2"}, {"vec3<u32>", "uint3"}, {"vec4<u32>", "uint4"},
        {"vec2<f16>", "half2"}, {"vec3<f16>", "half3"}, {"vec4<f16>", "half4"},
        {"vec2<bool>", "bool2"}, {"vec3<bool>", "bool3"}, {"vec4<bool>", "bool4"},
        {"mat2x2<f32>", "float2x2"}, {"mat3x3<f32>", "float3x3"}, {"mat4x4<f32>", "float4x4"},
        {"countOneBits(", "popcount("}, {"firstLeadingBit(", "koi_first_leading_bit("},
        {"firstTrailingBit(", "koi_first_trailing_bit("}, {"reverseBits(", "reverse_bits("},
        {"extractBits(", "koi_extract_bits("}, {"insertBits(", "koi_insert_bits("},
        {"inverseSqrt(", "rsqrt("}, {"round(", "rint("},
        {"pack4x8unorm(", "pack_float_to_unorm4x8("}, {"pack4x8snorm(", "pack_float_to_snorm4x8("},
        {"unpack4x8unorm(", "unpack_unorm4x8_to_float("}, {"unpack4x8snorm(", "unpack_snorm4x8_to_float("},
        {"pack2x16unorm(", "pack_float_to_unorm2x16("}, {"pack2x16snorm(", "pack_float_to_snorm2x16("},
        {"unpack2x16unorm(", "unpack_unorm2x16_to_float("}, {"unpack2x16snorm(", "unpack_snorm2x16_to_float("},
        {"pack2x16float(", "koi_pack_half2("}, {"unpack2x16float(", "koi_unpack_half2("},
        {"dpdxFine(", "dfdx("}, {"dpdyFine(", "dfdy("}, {"dpdxCoarse(", "dfdx("}, {"dpdyCoarse(", "dfdy("},
        {"dpdx(", "dfdx("}, {"dpdy(", "dfdy("}, {"fwidthFine(", "fwidth("}, {"fwidthCoarse(", "fwidth("},
        {"bitcast<u32>(", "koi_bits_u32("}, {"bitcast<i32>(", "koi_bits_i32("}, {"bitcast<f32>(", "koi_bits_f32("},
        {"select(", "koi_select("}, {"dot(", "koi_dot("},
        {"subgroupAdd(", "simd_sum("}, {"subgroupMul(", "simd_product("}, {"subgroupMin(", "simd_min("},
        {"subgroupMax(", "simd_max("}, {"subgroupAnd(", "simd_and("}, {"subgroupOr(", "simd_or("},
        {"subgroupXor(", "simd_xor("}, {"subgroupInclusiveAdd(", "simd_prefix_inclusive_sum("},
        {"subgroupExclusiveAdd(", "simd_prefix_exclusive_sum("}, {"subgroupBroadcastFirst(", "simd_broadcast_first("},
        {"subgroupShuffleXor(", "simd_shuffle_xor("}, {"subgroupShuffleUp(", "simd_shuffle_up("},
        {"subgroupShuffleDown(", "simd_shuffle_down("}, {"subgroupShuffle(", "simd_shuffle("},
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
    static const R Conv[] = {{"f32(", "float("}, {"f16(", "half("}, {"i32(", "int("}, {"u32(", "uint("}};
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
    if (std::string X = crossBackendCall(FD, BkMetal); !X.empty()) {
      err(L, X);
      return "0";
    }
    std::string N = FD->getName().str();
    if (N == "__koi_wgsl") {
      err(L, "koiw_wgsl is WebGPU-only: use it in __koiw_ code or under #ifdef __KOI_BACKEND_WEBGPU__");
      return "0";
    }
    if (N == "__koi_glsl" || N.compare(0, 7, "__koiv_") == 0) {
      err(L, "'" + N + "' is Vulkan-only: use it in __koiv_ code or under #ifdef __KOI_BACKEND_VULKAN__");
      return "0";
    }
    if (N == "__c11_atomic_thread_fence" || N == "atomic_thread_fence") {
      int64_t O = 0;
      if (C->getNumArgs() != 1 || !memoryOrder(C->getArg(0), O)) {
        err(L, "atomic_thread_fence's memory order must be a constant in device code");
        return "0";
      }
      if (O == 0) return "(void)0";
      CurFlags |= FlagMemoryModel;
      return "koi_fence()";
    }
    if (N == "printf" || N == "__assert_fail" || N == "__assert_rtn") {
      err(L, N == "printf" ? "printf's result is not available in device code; call it as a statement"
                           : "assert must be used as a statement in device code");
      return "0";
    }
    if (N == "__builtin_expect" && C->getNumArgs() == 2) return expr(C->getArg(0));
    if (N == "koi_arena_alloc" && C->getNumArgs() == 2)
      return "koi_arena_alloc(" + expr(C->getArg(0)) + ", uint(" + expr(C->getArg(1)) + "))";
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
      for (unsigned i = 0; i < C->getNumArgs(); ++i) A.push_back(expr(C->getArg(i)));
      if (N.find("texture") != std::string::npos || N == "koi_discard" || N.find("dpdx") != std::string::npos ||
          N.find("dpdy") != std::string::npos || N.find("fwidth") != std::string::npos) {
        err(L, "'" + N + "' is not supported on Metal yet");
        return "0";
      }
      std::string T = translateTemplate(N, Intr.substr(strlen(NIntrinsic) + 1)), R;
      if (T.compare(0, 4, "simd") == 0 || T.compare(0, 9, "koi_ballo") == 0) CurFlags |= FlagSubgroups;
      for (size_t i = 0; i < T.size(); ++i) {
        if (T[i] == '$' && i + 1 < T.size() && isdigit((unsigned char)T[i + 1])) {
          unsigned K2 = T[++i] - '0';
          R += K2 < A.size() ? "(" + A[K2] + ")" : "0";
        } else R += T[i];
      }
      return R;
    }
    // A device function (a template; the Metal compiler instantiates it for
    // the arguments' address spaces).
    std::string Args = "koi_c";
    for (unsigned i = 0; i < C->getNumArgs(); ++i) {
      const Expr *Arg = C->getArg(i);
      if (isHandleType(Arg->getType())) {
        err(L, "texture and sampler arguments are not supported on Metal yet");
        return "0";
      }
      Args += ", " + expr(Arg);
    }
    return use(FD) + "(" + Args + ")";
  }
  // FD's name, queued for emission if it is defined here.
  std::string use(const FunctionDecl *FD) {
    const FunctionDecl *Def = FD->getDefinition();
    std::string Name = fnName(FD);
    if (Def && Done.insert(Name).second) Queue.push_back(Def);
    if (FD->getFormalLinkage() == Linkage::External) Out.UsedExtern.insert(FD->getName().str());
    CurDeps.insert(Name);
    return Name;
  }

  bool libm(const CallExpr *C, const FunctionDecl *FD, std::string &R) {
    std::string N = FD->getName().str();
    if (N.compare(0, 10, "__builtin_") == 0) N = N.substr(10);
    if (N == "__sincosf") N = "sincosf";
    static const std::map<std::string, std::string> M = {
        {"fabsf", "fabs"},  {"floorf", "floor"}, {"ceilf", "ceil"},   {"truncf", "trunc"},  {"rintf", "rint"},
        {"nearbyintf", "rint"}, {"fminf", "fmin"}, {"fmaxf", "fmax"}, {"abs", "abs"},
        {"sqrtf", "sqrt"},  {"sinf", "sin"},     {"cosf", "cos"},     {"tanf", "tan"},      {"asinf", "asin"},
        {"acosf", "acos"},  {"atanf", "atan"},   {"atan2f", "atan2"}, {"sinhf", "sinh"},    {"coshf", "cosh"},
        {"tanhf", "tanh"},  {"asinhf", "asinh"}, {"acoshf", "acosh"}, {"atanhf", "atanh"},  {"expf", "exp"},
        {"exp2f", "exp2"},  {"logf", "log"},     {"log2f", "log2"},   {"powf", "pow"},      {"log10f", "log10"},
        {"fmaf", "fma"},    {"ldexpf", "ldexp"}, {"copysignf", "copysign"}, {"roundf", "round"},
        {"fdimf", "fdim"},  {"labs", "abs"},     {"llabs", "abs"},
    };
    auto arg = [&](unsigned i) { return i < C->getNumArgs() ? expr(C->getArg(i)) : std::string("0"); };
    static const std::map<std::string, std::string> Impl = {
        {"expm1f", "koi__expm1f"},   {"log1pf", "koi__log1pf"},       {"cbrtf", "koi__cbrtf"},
        {"hypotf", "koi__hypotf"},   {"fmodf", "koi__fmodf"},         {"remainderf", "koi__remainderf"},
        {"nextafterf", "koi__nextafterf"},
    };
    if (auto I = Impl.find(N); I != Impl.end()) {
      const FunctionDecl *F = nullptr;
      for (auto *D : Ctx.getTranslationUnitDecl()->lookup(&Ctx.Idents.get(I->second)))
        if (auto *FD2 = dyn_cast<FunctionDecl>(D); FD2 && FD2->getDefinition()) F = FD2->getDefinition();
      if (!F) return false;
      std::string A = "koi_c";
      for (unsigned i = 0; i < C->getNumArgs(); ++i) A += ", " + expr(C->getArg(i));
      R = use(F) + "(" + A + ")";
      return true;
    }
    // bit tests: exact whatever the compiler assumes about NaN and infinity
    static const std::map<std::string, std::string> Pred = {
        {"isnan", "int((as_type<uint>(float($0)) & 0x7fffffffu) > 0x7f800000u)"},
        {"isinf", "int((as_type<uint>(float($0)) & 0x7fffffffu) == 0x7f800000u)"},
        {"isfinite", "int((as_type<uint>(float($0)) & 0x7fffffffu) < 0x7f800000u)"},
        {"isnormal", "int(((as_type<uint>(float($0)) & 0x7fffffffu) - 0x00800000u) < 0x7f000000u)"},
        {"signbit", "int(as_type<uint>(float($0)) >> 31u)"}, {"signbitf", "int(as_type<uint>(float($0)) >> 31u)"},
    };
    if (auto P = Pred.find(N); P != Pred.end()) {
      std::string O, T = P->second;
      for (size_t i = 0; i < T.size(); ++i)
        if (T[i] == '$' && i + 1 < T.size() && isdigit((unsigned char)T[i + 1])) O += "(" + arg(T[++i] - '0') + ")";
        else O += T[i];
      R = O;
      return true;
    }
    if (N == "frexpf") return R = "koi_frexp(" + arg(0) + ", " + arg(1) + ")", true;
    if (N == "modff") return R = "koi_modf(" + arg(0) + ", " + arg(1) + ")", true;
    if (N == "sincosf") return R = "koi_sincos(" + arg(0) + ", " + arg(1) + ", " + arg(2) + ")", true;
    auto It = M.find(N);
    if (It == M.end()) return false;
    std::string A;
    for (unsigned i = 0; i < C->getNumArgs(); ++i) A += (i ? ", " : "") + expr(C->getArg(i));
    R = It->second + "(" + A + ")";
    return true;
  }

  // ---- printf and assert (as in the GLSL emitter)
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
    std::string R = tmp();
    pre("uint " + R + " = koi_print_reserve(koi_c.print, " + std::to_string(Words.size() + 1) + "u);");
    pre("if (" + R + " != 0xffffffffu) {");
    pre("  koi_c.print[" + R + "] = " + std::to_string(Id) + "u;");
    for (size_t i = 0; i < Words.size(); ++i)
      pre("  koi_c.print[" + R + " + " + std::to_string(i + 1) + "u] = " + Words[i] + ";");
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
        pre("ulong " + V + " = koi_paddr(" + expr(A) + ");");
        Words.push_back("uint(" + V + ")");
        Words.push_back("uint(" + V + " >> 32)");
        continue;
      }
      if (strchr("fFeEgGaA", Conv)) {
        const Expr *V = A;
        if (auto *IC = dyn_cast<ImplicitCastExpr>(skipParens(V)); IC && IC->getCastKind() == CK_FloatingCast)
          V = IC->getSubExpr();
        std::string T = tmp();
        pre("uint " + T + " = as_type<uint>(float(" + expr(V) + "));");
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
    printRecord(Id, {"koi_c.nwg.x", "koi_c.wgid.x", "koi_c.wgid.y", "koi_c.wgid.z", "koi_c.lid.x", "koi_c.lid.y",
                     "koi_c.lid.z", "0u", "0u"});
    Saved.swap(Pre);
    pre("if (!" + CS + ") {");
    for (auto &S : Saved) pre("  " + S);
    pre("}");
    return true;
  }

  void effect(const Expr *E) {
    if (E->containsErrors()) return;
    E = skipParens(E);
    if (deviceAssert(E)) return;
    if (auto *C = dyn_cast<CallExpr>(E))
      if (auto *FD = C->getDirectCallee()) {
        if (FD->getName() == "printf") return devicePrintf(C);
        if (FD->getName() == "__koi_glsl") {
          err(E->getExprLoc(), "koiv_glsl is Vulkan-only: use it in __koiv_ code or under #ifdef __KOI_BACKEND_VULKAN__");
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
    pre(expr(E) + ";");
  }

  // ---- statements
  void flushPre(Lines &O, int D) {
    for (auto &S : Pre) O.push_back(std::string(2 * D, ' ') + S);
    Pre.clear();
  }
  void line(Lines &O, int D, const std::string &S) { O.push_back(std::string(2 * D, ' ') + S); }
  // E, which must not need statements before it (printf and assert are
  // statements; nothing else does in MSL).
  std::string pure(const Expr *E) {
    std::string R = expr(E);
    if (!Pre.empty()) {
      err(E->getExprLoc(), "unsupported expression here in device code");
      Pre.clear();
    }
    return R;
  }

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
      line(O, D, "if (" + pure(If->getCond()) + ")");
      block(If->getThen(), D, O);
      if (If->getElse()) {
        line(O, D, "else");
        block(If->getElse(), D, O);
      }
      return;
    }
    if (auto *W = dyn_cast<WhileStmt>(S)) {
      line(O, D, "while (" + pure(W->getCond()) + ")");
      block(W->getBody(), D, O);
      return;
    }
    if (auto *DW = dyn_cast<DoStmt>(S)) {
      line(O, D, "do");
      block(DW->getBody(), D, O);
      line(O, D, "while (" + pure(DW->getCond()) + ");");
      return;
    }
    if (auto *F = dyn_cast<ForStmt>(S)) {
      line(O, D, "{");
      if (F->getInit()) stmt(F->getInit(), D + 1, O);
      std::string C = F->getCond() ? pure(F->getCond()) : "", Inc = F->getInc() ? pure(F->getInc()) : "";
      line(O, D + 1, "for (; " + C + "; " + Inc + ")");
      block(F->getBody(), D + 1, O);
      line(O, D, "}");
      return;
    }
    if (auto *R = dyn_cast<ReturnStmt>(S)) {
      if (!R->getRetValue()) return line(O, D, "return;");
      std::string V = expr(R->getRetValue());
      flushPre(O, D);
      line(O, D, "return " + V + ";");
      return;
    }
    if (isa<BreakStmt>(S)) return line(O, D, "break;");
    if (isa<ContinueStmt>(S)) return line(O, D, "continue;");
    if (isa<NullStmt>(S)) return;
    if (auto *SW = dyn_cast<SwitchStmt>(S)) {
      line(O, D, "switch (" + pure(SW->getCond()) + ") {");
      if (auto *CS = dyn_cast<CompoundStmt>(SW->getBody()))
        for (auto *B : CS->body()) stmt(B, D + 1, O);
      else
        stmt(SW->getBody(), D + 1, O);
      line(O, D, "}");
      return;
    }
    if (auto *CS = dyn_cast<CaseStmt>(S)) {
      Expr::EvalResult ER;
      std::string V = CS->getLHS()->EvaluateAsInt(ER, Ctx) ? intLit(ER.Val.getInt(), CS->getLHS()->getType())
                                                          : expr(CS->getLHS());
      line(O, D - 1, "case " + V + ":");
      stmt(CS->getSubStmt(), D, O);
      return;
    }
    if (auto *DS = dyn_cast<DefaultStmt>(S)) {
      line(O, D - 1, "default:");
      stmt(DS->getSubStmt(), D, O);
      return;
    }
    if (isa<GotoStmt>(S) || isa<LabelStmt>(S)) {
      err(S->getBeginLoc(), "goto and labels are not supported in device code");
      return;
    }
    err(S->getBeginLoc(), std::string("unsupported statement in device code (") + S->getStmtClassName() + ")");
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
      // Its space is its initializer's.
      if (!VD->getInit()) {
        err(L, "pointer variables must be initialized where they are declared in device code");
        return;
      }
      std::string I = expr(VD->getInit());
      flushPre(O, D);
      line(O, D, "auto " + N + " = " + I + ";");
      return;
    }
    if (T->isArrayType() && T->getPointeeOrArrayElementType()->isPointerType()) {
      err(L, "arrays of pointers are not supported in device code on Metal");
      return;
    }
    std::string Init = VD->getInit() ? initExpr(VD->getInit(), T) : (T->isArrayType() ? "{}" : zero(T, L));
    flushPre(O, D);
    line(O, D, decl(T, N, L) + " = " + Init + ";");
  }

  static bool endsInReturn(const Stmt *S) {
    if (auto *CS = dyn_cast_or_null<CompoundStmt>(S)) return CS->size() && isa<ReturnStmt>(CS->body_back());
    return false;
  }
  void beginFn(const FunctionDecl *FD) {
    CurFn = FD->getCanonicalDecl();
    CurDeps.clear();
    CurFlags = 0;
    Names.clear();
    Pre.clear();
    TmpN = 0;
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

  // ---- device functions: templates over the context and pointer parameters
  void deviceFn(const FunctionDecl *FD) {
    if (FD->getFormalLinkage() != Linkage::External) return; // static: emitted when called
    std::string N = fnName(FD);
    if (Done.insert(N).second) Queue.push_back(FD);
    Out.DefinedExtern.insert(FD->getName().str());
  }
  void function(const FunctionDecl *FD) {
    beginFn(FD);
    std::string Name = fnName(FD), Tmpl = "template <class KoiC", Params = "thread KoiC &koi_c";
    unsigned K = 0;
    for (auto *P : FD->parameters()) {
      QualType T = P->getType();
      if (isHandleType(T)) {
        err(P->getLocation(), "texture and sampler parameters are not supported on Metal yet");
        continue;
      }
      if (T->isPointerType()) {
        std::string TP = "KoiP" + std::to_string(K++);
        Tmpl += ", class " + TP;
        Params += ", " + TP + " " + name(P);
        continue;
      }
      Params += ", " + decl(T, name(P), P->getLocation());
    }
    QualType RQ = FD->getReturnType();
    if (RQ->isArrayType()) err(FD->getLocation(), "functions cannot return arrays");
    std::string RT = RQ->isPointerType() ? "auto" : type(RQ, FD->getLocation());
    Lines B;
    if (auto *CS = dyn_cast_or_null<CompoundStmt>(FD->getBody()))
      for (auto *S : CS->body()) stmt(S, 1, B);
    std::string Tail;
    if (RT != "void" && RT != "auto" && !endsInReturn(FD->getBody()))
      Tail = "  return " + zero(RQ, FD->getLocation()) + ";\n";
    std::string Text = Tmpl + ">\n" + RT + " " + Name + "(" + Params + ") {\n" + join(B) + Tail + "}\n";
    CurDeps.erase(Name);
    addItem(Name, joinDeps(), Text, CurFlags, locStr(FD->getLocation()));
  }
  void drain() {
    while (!Queue.empty()) {
      const FunctionDecl *FD = Queue.front();
      Queue.erase(Queue.begin());
      function(FD);
    }
  }

  // ---- kernels
  void unsupported(const FunctionDecl *FD, const std::string &Why) {
    CurErr.clear();
    err(FD->getLocation(), Why);
    if (Strict) return;
    KernelCode KC;
    KC.Flags = FlagBroken;
    KC.Body = CurErr;
    attach(FD, KC, nullptr);
    CurErr.clear();
  }
  // Attaches the MSL code to the kernel's description (made by the first
  // backend that described it, or made here).
  void attach(const FunctionDecl *FD, const KernelCode &KC, KernelInfo *Desc) {
    for (auto &E : Out.Kernels)
      if (E.Name == FD->getName()) {
        E.Msl = KC;
        E.HasMsl = true;
        return;
      }
    if (!Desc) return; // (a shader no other backend described: nothing to attach to)
    Desc->Msl = KC;
    Desc->HasMsl = true;
    Out.Kernels.push_back(*Desc);
  }

  void entry(const FunctionDecl *FD, unsigned Stage) {
    if (hasAnnotation(FD, NWgslFile))
      return unsupported(FD, "kernels with a koiw_wgsl_file body are WebGPU-only: declare them under #ifdef "
                             "__KOI_BACKEND_WEBGPU__");
    if (Stage != StageCompute) {
      bool Ours = Stage == StageVertex || Stage == StageFragment;
      return unsupported(FD, Ours ? "shaders are not supported on Metal yet"
                                  : std::string(stageName(Stage)) + " shaders are Vulkan's (__koiv_" +
                                        stageName(Stage) + "__)");
    }
    beginFn(FD);
    KernelInfo K;
    K.Name = FD->getName().str();
    K.Stage = Stage;
    K.FD = FD;
    K.Only = entryBackends(FD);
    K.Loc = FD->getLocation();
    std::string Wg;
    if (hasAnnotation(FD, NWorkgroupSize, &Wg)) sscanf(Wg.c_str(), "koi_workgroup_size:%u,%u,%u", &K.Wg[0], &K.Wg[1], &K.Wg[2]);
    // The argument struct (bound at buffer 0): each parameter at its C
    // offset, pointers as device pointers; the print buffer last.
    std::string Members, Prologue;
    uint64_t End = 0, ArgsEnd = 0, MaxA = 4;
    KernelCode KC;
    for (unsigned i = 0; i < FD->getNumParams(); ++i) {
      const ParmVarDecl *P = FD->getParamDecl(i);
      SourceLocation PL = P->getLocation();
      QualType T = P->getType();
      ParamInfo PI;
      PI.Name = P->getName().empty() ? "_" + std::to_string(i) : P->getName().str();
      std::string PN = name(P), A = "a" + std::to_string(i);
      if (isHandleType(T)) {
        err(PL, "texture and sampler parameters are not supported on Metal yet");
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
        std::string AT = type(T, PL);
        Members += "  " + AT + " " + A + ";\n";
        KC.Push.push_back({PI.Name, (unsigned)O});
        KC.Push.push_back({SI.Name, (unsigned)O + 8});
        End = O + 16;
        Prologue += "  " + AT + " " + PN + " = koi_pc." + A + ";\n";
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
        std::string PT = type(T, PL);
        // MSL allows no pointer to a pointer in the argument struct: those
        // arrive as addresses.
        bool PP = E.getCanonicalType()->isPointerType();
        Members += "  " + (PP ? std::string("ulong") : PT) + " " + A + ";\n";
        KC.Push.push_back({PI.Name, (unsigned)O});
        End = O + 8;
        MaxA = std::max<uint64_t>(MaxA, 8);
        Prologue += "  " + PT + " " + PN + " = " + (PP ? "reinterpret_cast<" + PT + ">(koi_pc." + A + ")" : "koi_pc." + A) +
                    ";\n";
        K.Params.push_back(PI);
        continue;
      }
      uint64_t CA = alignOf(T), CS = sizeOf(T);
      uint64_t O = roundUp(CA, End);
      PI.Kind = PScalar;
      PI.CType = cType(T);
      PI.Size = (unsigned)CS;
      PI.Align = (unsigned)CA;
      PI.WgslType = type(T, PL);
      PI.Offset = (unsigned)roundUp(CA, ArgsEnd);
      ArgsEnd = PI.Offset + CS;
      MaxA = std::max<uint64_t>(MaxA, CA);
      Members += "  " + decl(T, A, PL) + ";\n";
      KC.Push.push_back({PI.Name, (unsigned)O});
      End = O + CS;
      Prologue += "  " + decl(T, PN, PL) + " = koi_pc." + A + ";\n";
      K.Params.push_back(PI);
    }
    uint64_t PrintOff = roundUp(8, End);
    Members += "  device uint *koi_print;\n";
    End = PrintOff + 8;
    KC.PushSize = (unsigned)roundUp(16, End);
    KC.PrintOffset = (unsigned)PrintOff;
    Lines B;
    if (auto *CS = dyn_cast_or_null<CompoundStmt>(FD->getBody()))
      for (auto *S : CS->body()) stmt(S, 1, B);
    std::string Wgs = std::to_string(K.Wg[0] * K.Wg[1] * K.Wg[2]);
    // The kernel: koi_c holds the built-ins and the workgroup variables
    // (KOI_WG_LIST, defined by the runtime from the items it links in).
    KC.Decls = "struct KoiArgs {\n" + Members + "};\n"
               "#define KOI_WGVAR(T, N, D) threadgroup T (*N) D;\n"
               "struct KoiC {\n  uint3 gid, lid, wgid, nwg;\n  uint lidx, sgsize, sglane;\n  device uint *print;\n"
               "  KOI_WG_LIST\n};\n#undef KOI_WGVAR\n";
    KC.Body = "[[max_total_threads_per_threadgroup(" + Wgs + ")]]\n"
              "kernel void koi_main(constant KoiArgs &koi_pc [[buffer(0)]],\n"
              "    uint3 koi_gid [[thread_position_in_grid]], uint3 koi_lid [[thread_position_in_threadgroup]],\n"
              "    uint3 koi_wgid [[threadgroup_position_in_grid]], uint3 koi_nwg [[threadgroups_per_grid]],\n"
              "    uint koi_lidx [[thread_index_in_threadgroup]], uint koi_sgsize [[threads_per_simdgroup]],\n"
              "    uint koi_sglane [[thread_index_in_simdgroup]]) {\n"
              "  KoiC koi_c;\n"
              "  koi_c.gid = koi_gid; koi_c.lid = koi_lid; koi_c.wgid = koi_wgid; koi_c.nwg = koi_nwg;\n"
              "  koi_c.lidx = koi_lidx; koi_c.sgsize = koi_sgsize; koi_c.sglane = koi_sglane;\n"
              "  koi_c.print = koi_pc.koi_print;\n"
              "#define KOI_WGVAR(T, N, D) threadgroup T N D; koi_c.N = &N; koi_tg_zero((threadgroup uchar *)&N, sizeof(N), koi_lidx, " +
              Wgs + "u);\n"
              "  KOI_WG_LIST\n#undef KOI_WGVAR\n  KOI_WG_BARRIER\n" +
              Prologue + join(B) + "}\n";
    KC.Deps = joinDeps();
    KC.Flags = CurFlags;
    if (!CurErr.empty()) KC.Flags |= FlagBroken, KC.Body = CurErr;
    K.ArgsSize = ArgsEnd ? (unsigned)roundUp(16, roundUp(MaxA, ArgsEnd)) : 0;
    K.Flags = CurFlags;
    K.Deps.clear();
    K.Body.clear();
    attach(FD, KC, &K);
  }

  // The C type of a by-value kernel parameter in the launch stub (as the
  // GLSL emitter's).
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
      std::string N = "koi__v_" + std::to_string(sizeOf(T)) + "_" + std::to_string(alignOf(T));
      if (Out.StubTypes.find("struct " + N + " ") == std::string::npos)
        Out.StubTypes += "struct " + N + " { _Alignas(" + std::to_string(alignOf(T)) + ") unsigned char b[" +
                         std::to_string(sizeOf(T)) + "]; };\n";
      return "struct " + N;
    }
    return "int";
  }
};

} // namespace

// Runs the MSL emitter over a translation unit (Consumer, emitter.cpp).
// Generic: generic code is compiled for Metal, not just __koim_ code.
void emitMsl(ASTContext &Ctx, DiagnosticsEngine &Diags, TuOutput &T, bool Strict, bool Generic) {
  MslEmitter Em(Ctx, Diags, T, Strict);
  for (Decl *D : Ctx.getTranslationUnitDecl()->decls()) {
    auto *FD = dyn_cast<FunctionDecl>(D);
    if (!FD) continue;
    unsigned M = entryBackends(FD);
    if (M ? !(M & BkMetal) : !Generic) continue;
    Em.Strict = Strict || M;
    if (!FD->doesThisDeclarationHaveABody() && hasOwnAnnotation(FD, NWgslFile)) {
      if (isEntry(kindOf(FD)))
        Em.unsupported(FD, "kernels and shaders with a koiw_wgsl_file body are WebGPU-only: declare them under "
                           "#ifdef __KOI_BACKEND_WEBGPU__");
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
  T.Backends |= BkMetal;
}

} // namespace koi
