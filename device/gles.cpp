// gles.cpp - the C -> GLSL ES 1.00 translation, for OpenGL ES 2.0.
//
// GLSL ES 1.00 is a small language, and the emitter keeps to it strictly:
// what it lacks is a compile error (on a default backend, the shader is
// just left out), and `#ifdef __KOI_BACKEND_GLES20__` gives a shader a
// version that fits. What it can express:
//
//   - int, float and bool, their vectors (vec2, ivec3, ...), square float
//     matrices, structs and one-dimensional arrays. C's unsigned values are
//     ints (exact below 2^31: OpenGL ES 2.0 promises highp ints only to
//     2^16 anyway); 8-, 16- and 64-bit integers, half and double are errors.
//   - no bitwise operators or shifts; % is a helper (koi_imod).
//   - loops are for loops of Appendix A of the GLSL ES 1.00 specification:
//     one int or float index, declared in the loop, compared with a
//     constant and stepped by a constant, and not changed in the body. No
//     while, do or switch.
//   - arrays are indexed by constant-index expressions (constants and loop
//     indices).
//   - no pointers, except a shader's parameters and device functions'
//     pointer parameters used as *p (in, or inout when not const), and
//     local pointers to const that copy what they point to.
//
// A shader's parameters become:
//   - by-value parameters: uniforms (kv_p<i> in vertex shaders, kf_p<i> in
//     fragment shaders);
//   - pointers read at constant indices: uniforms of the pointee type (or
//     arrays of them), filled from host memory at each draw;
//   - pointers read at other indices: RGBA float data textures (kv_d<i>),
//     read by a fetch function, element by element (float types only);
//   - __vertex__ and __instance__ records: attributes (ka_<location>);
//   - textures: sampler2D and samplerCube uniforms (kv_t<i>), each with the
//     state of the one sampler it is used with.
// Varyings are koi_v<location>. The runtime reads the binding records in
// KernelCode::Decls (see "Records" below). Each shader is one complete
// source: the device functions it reaches, in this file, come with it.
#include "common.h"
#include "koi_device.h"
#include "clang/AST/AST.h"
#include "clang/AST/RecordLayout.h"
#include "clang/Basic/SourceManager.h"
#include <functional>

using namespace clang;

namespace koi {
namespace {

using Lines = std::vector<std::string>;

// Function flags: what a function needs, checked against the stage.
enum : unsigned {
  GDeriv = 1,     // derivatives: fragment shaders, GL_OES_standard_derivatives
  GFrag = 2,      // fragment-only (discard, koi_frag_coord, koi_front_facing, bias)
  GVert = 4,      // vertex-only (koi_vertex_index, koi_instance_index, texture2DLod)
  GFragCoord = 8, // koi_frag_coord: the koi_fcy uniform
  GVid = 16,      // koi_vertex_index: the koi_avid attribute
  GIid = 32,      // koi_instance_index: the koi_aiid attribute
};

class GlesEmitter {
public:
  ASTContext &Ctx;
  DiagnosticsEngine &Diags;
  TuOutput &Out;
  SourceManager &SM;
  bool Strict;
  // GLSL ES 3.00 for OpenGL ES 3.0 and WebGL 2 (gles30), else GLSL ES 1.00
  // for OpenGL ES 2.0 (gles20).
  bool Es3;
  unsigned Bk;

  GlesEmitter(ASTContext &C, DiagnosticsEngine &D, TuOutput &O, bool Strict, bool Es3)
      : Ctx(C), Diags(D), Out(O), SM(C.getSourceManager()), Strict(Strict), Es3(Es3), Bk(Es3 ? BkGles30 : BkGles20) {}

  std::set<std::pair<unsigned, std::string>> Reported;
  std::string CurErr;
  bool Probing = false; // the first pass over a shader's body: finds how its pointers are used
  void err(SourceLocation L, const std::string &M) {
    if (Probing) return;
    // (named once: messages that name the API don't get it again)
    std::string Msg = M.find("OpenGL ES 2.0") != std::string::npos ? M : M + " (OpenGL ES 2.0)";
    if (Es3) // (the messages name OpenGL ES 2.0 and GLSL ES 1.00)
      for (auto [From, To] : {std::pair<const char *, const char *>{"OpenGL ES 2.0", "OpenGL ES 3.0"},
                              {"GLSL ES 1.00", "GLSL ES 3.00"}})
        for (size_t P = 0; (P = Msg.find(From, P)) != std::string::npos; P += strlen(To)) Msg.replace(P, strlen(From), To);
    if (!Strict) {
      if (CurErr.empty()) CurErr = locStr(L) + ": " + Msg;
      return;
    }
    if (!Reported.insert({L.getRawEncoding(), Msg}).second) return;
    Diags.Report(L, Diags.getCustomDiagID(DiagnosticsEngine::Error, "%0")) << Msg;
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
  static std::string ident(std::string S) {
    for (size_t i = 0; (i = S.find("__", i)) != std::string::npos;) S[i + 1] = 'Z';
    return S;
  }

  // ---- units: structs, functions, constants and helpers, by name, with
  // the names they depend on ("s:", "f:", "c:", "h:" prefixes). A shader's
  // source is the closure of its body's dependencies.
  struct Unit {
    std::string Text, Proto, Init; // Init: constants' statements in koi_init
    std::set<std::string> Deps;
    unsigned Flags = 0;
    std::string Err;
    unsigned Order = 0;
  };
  std::map<std::string, Unit> Units;
  unsigned NextOrder = 0;

  // ---- per-function state
  std::set<std::string> CurDeps;
  unsigned CurFlags = 0;
  const FunctionDecl *CurFn = nullptr;
  std::map<const VarDecl *, std::string> Names;
  std::set<const VarDecl *> LoopVars; // indices of the enclosing for loops
  Lines Pre;
  unsigned TmpN = 0;
  unsigned Stage = StageVertex; // the shader being translated (device functions: either)
  bool InFn = false;            // translating a device function

  // Pointers: shader parameters and device functions' pointer parameters,
  // and local pointers (to const: copies).
  enum PtrKind { PkProbe, PkValue, PkUniform, PkUniformArr, PkData, PkAttr };
  struct PtrInfo {
    PtrKind K = PkValue;
    std::string Name; // the GLSL variable (PkData: the fetch function)
    bool Const = true;
    const ValueDecl *Root = nullptr; // PkProbe: the shader parameter it is (a device function's parameter)
  };
  std::map<const ValueDecl *, PtrInfo> Ptrs;
  struct PtrUse {
    bool Dynamic = false, Write = false;
    int64_t Max = -1;
  };
  std::map<const ValueDecl *, PtrUse> Uses;

  std::string tmp() { return "t_" + std::to_string(TmpN++); }
  void pre(const std::string &S) { Pre.push_back(S); }
  void dep(const std::string &D) { CurDeps.insert(D); }

  // ---- types
  bool isMatrix(QualType T) {
    auto *RT = T.getCanonicalType()->getAs<RecordType>();
    const VecInfo *V = RT ? vecInfo(RT->getDecl()) : nullptr;
    return V && V->Matrix;
  }
  // Koi's vector types in GLSL ("" for those it has no type for).
  std::string vecName(const RecordDecl *RD) {
    static const std::map<std::string, std::string> M = {
        {"koi_f32_2", "vec2"},     {"koi_f32_3", "vec3"},     {"koi_f32_4", "vec4"},     {"koi_i32_2", "ivec2"},
        {"koi_i32_3", "ivec3"},    {"koi_i32_4", "ivec4"},    {"koi_u32_2", "ivec2"},    {"koi_u32_3", "ivec3"},
        {"koi_u32_4", "ivec4"},    {"koi_f32_2x2", "mat2"},   {"koi_f32_3x3", "mat3"},   {"koi_f32_4x4", "mat4"},
    };
    auto It = M.find(RD->getName().str());
    if (It == M.end()) {
      // GLSL ES 3.00: the packed formats are their words (uint, uvec2), read
      // and written whole as .bits
      if (Es3 && isPackedFormat(RD)) return RD->field_begin()->getType()->isArrayType() ? "uvec2" : "uint";
      return "";
    }
    if (Es3 && RD->getName().starts_with("koi_u32_")) return "u" + It->second.substr(1);
    return It->second;
  }
  bool isVec(QualType T) {
    auto *RT = T.getCanonicalType()->getAs<RecordType>();
    return RT && vecInfo(RT->getDecl());
  }

  std::string type(QualType QT, SourceLocation L) {
    if (QT.isNull() || QT->isDependentType()) return "int";
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    if (auto *BT = T->getAs<BuiltinType>()) {
      switch (BT->getKind()) {
      case BuiltinType::Int: return "int";
      case BuiltinType::UInt: return Es3 ? "uint" : "int";
      case BuiltinType::Float: return "float";
      case BuiltinType::Bool: return "bool";
      case BuiltinType::Void: return "void";
      case BuiltinType::Long: case BuiltinType::ULong:
        if (Ctx.getTypeSize(T) == 32) return Es3 && BT->getKind() == BuiltinType::ULong ? "uint" : "int";
        err(L, "64-bit integers are not supported");
        return "int";
      case BuiltinType::LongLong: case BuiltinType::ULongLong: err(L, "64-bit integers are not supported"); return "int";
      case BuiltinType::Double: err(L, "'double' is not supported in device code"); return "float";
      case BuiltinType::Float16: case BuiltinType::Half: err(L, "16-bit floats are not supported"); return "float";
      case BuiltinType::Char_S: case BuiltinType::SChar: case BuiltinType::Char_U: case BuiltinType::UChar:
      case BuiltinType::Short: case BuiltinType::UShort:
        err(L, "8- and 16-bit integers are not supported");
        return "int";
      default: err(L, "type '" + QT.getAsString() + "' is not supported in device code"); return "int";
      }
    }
    if (T->getAs<EnumType>()) return "int";
    if (auto *RT = T->getAs<RecordType>()) {
      std::string V = vecName(RT->getDecl());
      if (!V.empty()) return V;
      StringRef RN = RT->getDecl()->getName();
      if (vecInfo(RT->getDecl())) {
        err(L, "'" + RN.str() + "' is not supported" +
                   (Es3 ? std::string(" (GLSL ES 3.00 has 32-bit float, int, uint and bool vectors, and the packed "
                                      "formats as words)")
                        : std::string(" (GLSL ES 1.00 has float, int and bool vectors only)")));
        return "vec4";
      }
      if (RN.starts_with("koi_vertex_")) {
        std::string R = vertexFormatRead(RN.substr(11).str());
        if (R.find("f32") == std::string::npos && !Es3) {
          err(L, "integer vertex attributes are not supported (OpenGL ES 2.0's attributes are floats)");
          return "vec4";
        }
        if (R == "u32" || R == "i32" || R == "f32") // (scalars: the template has vectors' names)
          return R == "u32" ? "uint" : R == "i32" ? "int" : "float";
        if (!R.empty()) return translateTemplate("", R);
      }
      if (RN.starts_with("koiv_") || RN.starts_with("koim_")) {
        err(L, "'" + RN.str() + "' is not available on OpenGL ES 2.0");
        return "int";
      }
      return structType(RT->getDecl(), L);
    }
    if (auto *AT = dyn_cast<ConstantArrayType>(T.getTypePtr())) {
      if (AT->getElementType()->isArrayType()) {
        err(L, "arrays of arrays are not supported (GLSL ES 1.00 arrays have one dimension)");
        return "int";
      }
      return type(AT->getElementType(), L) + "[" + std::to_string(AT->getSize().getZExtValue()) + "]";
    }
    if (T->isArrayType()) {
      err(L, "arrays without a constant size are not supported in device code");
      return "int";
    }
    if (isHandleType(QT)) {
      err(L, "textures and samplers can't be stored or copied in device code");
      return "int";
    }
    if (T->isPointerType()) {
      err(L, "pointers are not supported here (only shader parameters and *p parameters of device functions)");
      return "int";
    }
    err(L, "type '" + QT.getAsString() + "' is not supported in device code");
    return "int";
  }
  std::string decl(QualType QT, const std::string &Name, SourceLocation L) {
    std::string T = type(QT, L);
    size_t B = T.find('[');
    if (B == std::string::npos) return T + " " + Name;
    return T.substr(0, B) + " " + Name + T.substr(B);
  }

  std::map<const RecordDecl *, std::string> StructNames;
  std::set<std::string> UsedStructNames;
  std::string structType(const RecordDecl *RD, SourceLocation L) {
    auto It = StructNames.find(RD);
    if (It != StructNames.end()) {
      dep("s:" + It->second);
      return It->second;
    }
    if (RD->isUnion()) {
      err(L, "unions are not supported in device code");
      return "int";
    }
    const RecordDecl *Def = RD->getDefinition();
    if (!Def) {
      err(L, "incomplete struct type in device code");
      return "int";
    }
    std::string N = "s_" + (!RD->getName().empty()              ? RD->getName().str()
                            : RD->getTypedefNameForAnonDecl() ? RD->getTypedefNameForAnonDecl()->getName().str()
                                                              : std::string("anon"));
    N = ident(N);
    for (unsigned K = 2; !UsedStructNames.insert(N).second; ++K) N = N.substr(0, N.rfind("_k")) + "_k" + std::to_string(K);
    StructNames[Def] = StructNames[RD] = N;
    std::set<std::string> Saved;
    Saved.swap(CurDeps);
    std::string SavedErr;
    SavedErr.swap(CurErr);
    std::string Body = "struct " + N + " {\n";
    unsigned NF = 0;
    for (FieldDecl *F : Def->fields()) {
      if (F->isBitField()) err(F->getLocation(), "bit fields are not supported in device code");
      Body += "  " + decl(F->getType(), ident("m_" + F->getName().str()), F->getLocation()) + ";\n";
      ++NF;
    }
    if (!NF) Body += "  int koi_empty;\n";
    Body += "};\n";
    Unit &U = Units["s:" + N];
    U.Text = Body;
    U.Deps = CurDeps;
    U.Err = CurErr;
    U.Order = NextOrder++;
    Saved.swap(CurDeps);
    SavedErr.swap(CurErr);
    if (!U.Err.empty() && CurErr.empty()) CurErr = U.Err;
    dep("s:" + N);
    return N;
  }

  // ---- literals
  std::string intLit(const llvm::APSInt &V, QualType T) {
    if (T->isBooleanType()) return V.getBoolValue() ? "true" : "false";
    if (Es3 && T->isUnsignedIntegerOrEnumerationType() && !T->isEnumeralType()) // uint: modulo 2^32, as C's
      return std::to_string((uint32_t)V.getZExtValue()) + "u";
    if (V.isSigned() ? (V.getSExtValue() > INT32_MAX || V.getSExtValue() < INT32_MIN) : V.getZExtValue() > INT32_MAX) {
      llvm::SmallString<32> S;
      V.toString(S, 10);
      err(SourceLocation(), "integer constant " + std::string(S) + " is out of range (GLSL ES 1.00 has 32-bit ints only)");
      return "0";
    }
    int64_t X = V.isSigned() ? V.getSExtValue() : (int64_t)V.getZExtValue();
    if (X == INT32_MIN) return "(-2147483647 - 1)";
    return X < 0 ? "(" + std::to_string(X) + ")" : std::to_string(X);
  }
  std::string floatLit(const llvm::APFloat &V0, SourceLocation L) {
    llvm::APFloat V = V0;
    bool Lost;
    if (V.isInfinity() || V.isNaN()) {
      err(L, "infinities and NaNs are not supported as constants");
      return "0.0";
    }
    V.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven, &Lost);
    char B[64];
    snprintf(B, sizeof B, "%.9g", V.convertToDouble());
    std::string S = B;
    if (S.find_first_of(".eE") == std::string::npos) S += ".0";
    return S[0] == '-' ? "(" + S + ")" : S;
  }
  std::string zero(QualType QT, SourceLocation L) {
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    std::string TY = type(T, L);
    if (TY == "bool") return "false";
    if (TY == "int") return "0";
    if (TY == "uint") return "0u";
    if (TY == "float") return "0.0";
    if (TY.compare(0, 3, "vec") == 0 || TY.compare(0, 3, "mat") == 0) return TY + "(0.0)";
    if (TY.compare(0, 4, "ivec") == 0) return TY + "(0)";
    if (TY.compare(0, 4, "uvec") == 0) return TY + "(0u)";
    if (auto *RT = T->getAs<RecordType>()) {
      std::string R = TY + "(";
      unsigned i = 0;
      for (FieldDecl *F : RT->getDecl()->getDefinition()->fields()) {
        if (F->getType()->isArrayType()) {
          err(L, "a struct with an array field can only be zeroed where it is declared");
          return "0";
        }
        R += (i++ ? ", " : "") + zero(F->getType(), L);
      }
      return R + (i ? ")" : "0)");
    }
    err(L, "an array can only be zeroed where it is declared");
    return "0";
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
  // A constant-index expression: constants and loop indices.
  bool constIndex(const Expr *E) {
    if (Es3) return true; // (GLSL ES 3.00 indexes arrays with any integer)
    E = E->IgnoreParenImpCasts();
    if (!E->isValueDependent() && E->isEvaluatable(Ctx)) return true;
    if (auto *DR = dyn_cast<DeclRefExpr>(E)) {
      auto *VD = dyn_cast<VarDecl>(DR->getDecl());
      return VD && (LoopVars.count(VD) || (VD->getType().isConstQualified() && VD->hasGlobalStorage() && VD->hasInit()));
    }
    if (auto *BO = dyn_cast<BinaryOperator>(E))
      return BO->isAdditiveOp() || BO->isMultiplicativeOp() ? constIndex(BO->getLHS()) && constIndex(BO->getRHS()) : false;
    if (auto *UO = dyn_cast<UnaryOperator>(E))
      return (UO->getOpcode() == UO_Minus || UO->getOpcode() == UO_Plus) && constIndex(UO->getSubExpr());
    if (auto *CE = dyn_cast<CastExpr>(E)) return constIndex(CE->getSubExpr());
    return false;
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
  // A global constant: a GLSL const when it is a foldable scalar, else a
  // global variable koi_init fills.
  std::string constName(const VarDecl *VD) {
    std::string N = ident("c_" + VD->getName().str());
    if (!Units.count("c:" + N)) {
      Unit &U0 = Units["c:" + N];
      U0.Order = NextOrder++;
      if (!VD->getType().isConstQualified() || !VD->hasInit()) {
        err(VD->getLocation(), "global variables in device code must be const and initialized");
        Units["c:" + N].Err = CurErr.empty() ? "bad global" : CurErr;
        dep("c:" + N);
        return N;
      }
      std::set<std::string> Saved;
      Saved.swap(CurDeps);
      std::string SavedErr;
      SavedErr.swap(CurErr);
      Lines SavedPre;
      SavedPre.swap(Pre);
      std::string Text, Init;
      QualType T = VD->getType();
      Expr::EvalResult ER;
      const Expr *IE = VD->getInit();
      if (T->isIntegralOrEnumerationType() && IE->EvaluateAsInt(ER, Ctx))
        Text = "const " + type(T, VD->getLocation()) + " " + N + " = " + intLit(ER.Val.getInt(), T) + ";\n";
      else if (T->isRealFloatingType() && IE->EvaluateAsFloat(ER.Val.getFloat(), Ctx))
        Text = "const float " + N + " = " + floatLit(ER.Val.getFloat(), VD->getLocation()) + ";\n";
      else {
        Text = decl(T, N, VD->getLocation()) + ";\n";
        assignInit(N, IE, T, VD->getLocation());
        for (auto &S : Pre) Init += "  " + S + "\n";
      }
      Pre.swap(SavedPre);
      Unit &U = Units["c:" + N];
      U.Text = Text;
      U.Init = Init;
      U.Deps = CurDeps;
      U.Err = CurErr;
      Saved.swap(CurDeps);
      SavedErr.swap(CurErr);
    }
    dep("c:" + N);
    return N;
  }

  std::string builtin(const std::string &N, SourceLocation L) {
    if (N == "__koi_builtin_vertex_index") return CurFlags |= GVert | GVid, Es3 ? "uint(koi_vid)" : "koi_vid";
    if (N == "__koi_builtin_instance_index") return CurFlags |= GVert | GIid, Es3 ? "uint(koi_iid)" : "koi_iid";
    if (N == "__koi_builtin_frag_coord") return CurFlags |= GFrag | GFragCoord, dep("h:koi_fragcoord"), "koi_fragcoord()";
    if (N == "__koi_builtin_front_facing") return CurFlags |= GFrag, "gl_FrontFacing";
    if (N.compare(0, 14, "__koi_builtin_") == 0) {
      auto It = builtinVars().find(N);
      err(L, "'" + (It != builtinVars().end() ? builtinCName(It->second) : N) + "' is not available on OpenGL ES 2.0");
      return "0";
    }
    return "";
  }

  // ---- pointers
  // The pointer variable E names (after casts), or null.
  const ValueDecl *ptrDecl(const Expr *E) {
    E = E->IgnoreParenImpCasts();
    if (auto *DR = dyn_cast<DeclRefExpr>(E))
      if (Ptrs.count(DR->getDecl())) return DR->getDecl();
    return nullptr;
  }
  // Element Idx (null: 0) of what pointer P points to.
  std::string deref(const ValueDecl *P, const Expr *Idx, SourceLocation L) {
    PtrInfo &I = Ptrs[P];
    int64_t C = 0;
    bool Const = true;
    if (Idx) {
      Expr::EvalResult ER;
      if (!Idx->isValueDependent() && Idx->EvaluateAsInt(ER, Ctx)) C = ER.Val.getInt().getExtValue();
      else Const = false;
    }
    if (I.K == PkProbe) {
      PtrUse &U = Uses[I.Root ? I.Root : P];
      if (!Const) U.Dynamic = true;
      else U.Max = std::max(U.Max, C);
      if (Idx && !Const) expr(Idx); // (the pointers the index reads)
      return "koi_probe";
    }
    if (I.K == PkData)
      return I.Name + "(" + (!Idx ? std::string("0") : Es3 && isUint(Idx->getType()) ? "int(" + expr(Idx) + ")" : expr(Idx)) + ")";
    if (I.K == PkUniformArr) {
      if (!Const) err(L, "this pointer is read at constant indices only");
      return I.Name + "[" + std::to_string(C) + "]";
    }
    if (!Const || C != 0) {
      err(L, I.K == PkAttr ? "a vertex attribute record is read as *v or v->field"
                           : "a pointer parameter of a device function is read as *p or p->field (GLSL ES 1.00 has "
                             "no pointers)");
      return I.Name;
    }
    return I.Name;
  }
  // The shader parameter pointer at the root of lvalue E (*p, p->f, p[i].f...), or null.
  const ValueDecl *rootPtr(const Expr *E) {
    E = skipParens(E)->IgnoreParenImpCasts();
    if (auto *UO = dyn_cast<UnaryOperator>(E); UO && UO->getOpcode() == UO_Deref) return ptrDecl(UO->getSubExpr());
    if (auto *ME = dyn_cast<MemberExpr>(E)) return ME->isArrow() ? ptrDecl(ME->getBase()) : rootPtr(ME->getBase());
    if (auto *AS = dyn_cast<ArraySubscriptExpr>(E)) {
      if (auto *P = ptrDecl(AS->getBase())) return P;
      return rootPtr(AS->getBase());
    }
    return nullptr;
  }
  void written(const Expr *LHS) {
    const ValueDecl *P = rootPtr(LHS);
    if (!P) return;
    if (Ptrs[P].K == PkProbe) Uses[Ptrs[P].Root ? Ptrs[P].Root : P].Write = true;
    else if (Ptrs[P].Const && Ptrs[P].K != PkValue)
      err(LHS->getExprLoc(), "OpenGL ES 2.0 shaders can't write memory (only their outputs)");
  }
  // What pointer expression E points to, as an lvalue: &x, p, &p[i], p + i.
  std::string target(const Expr *E, SourceLocation L) {
    E = skipParens(E);
    while (auto *CE = dyn_cast<CastExpr>(E)) {
      if (CE->getCastKind() != CK_NoOp && CE->getCastKind() != CK_LValueToRValue && CE->getCastKind() != CK_BitCast &&
          CE->getCastKind() != CK_ArrayToPointerDecay)
        break;
      if (CE->getCastKind() == CK_BitCast &&
          !Ctx.hasSameUnqualifiedType(CE->getType()->getPointeeType(), CE->getSubExpr()->getType()->getPointeeType()))
        break;
      if (CE->getCastKind() == CK_ArrayToPointerDecay) {
        err(L, "arrays can't be passed by pointer (GLSL ES 1.00 has no pointers)");
        return "0";
      }
      E = skipParens(CE->getSubExpr());
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E); UO && UO->getOpcode() == UO_AddrOf) return expr(UO->getSubExpr());
    if (const ValueDecl *P = ptrDecl(E)) return deref(P, nullptr, L);
    if (auto *BO = dyn_cast<BinaryOperator>(E); BO && BO->getOpcode() == BO_Add)
      if (const ValueDecl *P = ptrDecl(BO->getLHS())) return deref(P, BO->getRHS(), L);
    err(L, "this pointer can't be expressed in GLSL ES 1.00 (use &x, a pointer parameter, or &p[i])");
    return "0";
  }

  // ---- expressions
  std::string member(const std::string &B, QualType BT, const FieldDecl *F) {
    if (!F) return B;
    auto *RT = BT.getCanonicalType()->getAs<RecordType>();
    if (RT && vecInfo(RT->getDecl())) {
      if (isMatrix(BT)) return B; // .c: the matrix's columns
      if (isPackedFormat(RT->getDecl())) return B; // .bits: the word(s)
      return B + "." + F->getName().str();
    }
    return B + "." + ident("m_" + F->getName().str());
  }
  bool isUint(QualType T) { return type(T, SourceLocation()) == "uint"; }
  bool isCompare(BinaryOperatorKind Op) { return BinaryOperator::isComparisonOp(Op); }
  // E as a GLSL bool.
  std::string cond(const Expr *E) {
    E = skipParens(E);
    if (auto *BO = dyn_cast<BinaryOperator>(E)) {
      if (isCompare(BO->getOpcode())) return compare(BO);
      if (BO->getOpcode() == BO_LAnd || BO->getOpcode() == BO_LOr)
        return "(" + cond(BO->getLHS()) + " " + BO->getOpcodeStr().str() + " " + cond(BO->getRHS()) + ")";
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E); UO && UO->getOpcode() == UO_LNot) return "(!" + cond(UO->getSubExpr()) + ")";
    if (auto *CE = dyn_cast<ImplicitCastExpr>(E)) {
      CastKind K = CE->getCastKind();
      if (K == CK_IntegralToBoolean || K == CK_FloatingToBoolean || K == CK_LValueToRValue || K == CK_IntegralCast)
        if (K != CK_LValueToRValue && K != CK_IntegralCast) return cond(CE->getSubExpr());
    }
    QualType T = E->getType();
    if (T->isBooleanType()) return expr(E);
    if (T->isRealFloatingType()) return "(" + expr(E) + " != 0.0)";
    if (T->isPointerType()) {
      err(E->getExprLoc(), "pointers can't be tested (GLSL ES 1.00 has no pointers)");
      return "false";
    }
    return "(" + expr(E) + " != " + (type(T, E->getExprLoc()) == "uint" ? "0u" : "0") + ")";
  }
  std::string compare(const BinaryOperator *BO) {
    if (BO->getLHS()->getType()->isPointerType()) {
      err(BO->getExprLoc(), "pointers can't be compared (GLSL ES 1.00 has no pointers)");
      return "false";
    }
    return "(" + expr(BO->getLHS()) + " " + BO->getOpcodeStr().str() + " " + expr(BO->getRHS()) + ")";
  }

  std::string expr(const Expr *E) {
    if (!E) return "0";
    E = skipParens(E);
    std::string F;
    if (fold(E, F)) return F;
    SourceLocation L = E->getExprLoc();
    if (auto *IL = dyn_cast<IntegerLiteral>(E))
      return intLit(llvm::APSInt(IL->getValue(), !E->getType()->isSignedIntegerType()), E->getType());
    if (auto *CL = dyn_cast<CharacterLiteral>(E)) return intLit(llvm::APSInt::get(CL->getValue()), E->getType());
    if (auto *FL = dyn_cast<FloatingLiteral>(E)) return floatLit(FL->getValue(), L);
    if (isa<StringLiteral>(E)) {
      err(L, "strings are not supported in device code");
      return "0";
    }
    if (auto *DR = dyn_cast<DeclRefExpr>(E)) {
      if (auto *EC = dyn_cast<EnumConstantDecl>(DR->getDecl())) return intLit(EC->getInitVal(), E->getType());
      auto *VD = dyn_cast<VarDecl>(DR->getDecl());
      if (!VD) {
        err(L, "unsupported name in device code");
        return "0";
      }
      std::string B = builtin(VD->getName().str(), L);
      if (!B.empty()) return B;
      if (hasAnnotation(VD, NWorkgroup)) {
        err(L, "__workgroup__ variables are not available (OpenGL ES 2.0 has no compute shaders)");
        return "0";
      }
      if (Ptrs.count(VD)) {
        err(L, "pointers can only be dereferenced (*p, p->field, p[i]) or passed to device functions on OpenGL ES 2.0");
        return "0";
      }
      if (VD->hasGlobalStorage()) return constName(VD);
      return name(VD);
    }
    if (auto *MT = dyn_cast<MaterializeTemporaryExpr>(E)) return expr(MT->getSubExpr());
    if (auto *UO = dyn_cast<UnaryOperator>(E)) return unary(UO);
    if (auto *CAO = dyn_cast<CompoundAssignOperator>(E)) return compoundAssign(CAO);
    if (auto *BO = dyn_cast<BinaryOperator>(E)) return binary(BO);
    if (auto *CO = dyn_cast<ConditionalOperator>(E))
      return "(" + cond(CO->getCond()) + " ? " + expr(CO->getTrueExpr()) + " : " + expr(CO->getFalseExpr()) + ")";
    if (auto *CE = dyn_cast<CastExpr>(E)) return castExpr(CE);
    if (auto *C = dyn_cast<CallExpr>(E)) return call(C);
    if (auto *ME = dyn_cast<MemberExpr>(E)) {
      auto *Fd = dyn_cast<FieldDecl>(ME->getMemberDecl());
      if (ME->isArrow()) {
        const ValueDecl *P = ptrDecl(ME->getBase());
        if (!P) {
          err(L, "'->' needs a pointer parameter here (GLSL ES 1.00 has no pointers)");
          return "0";
        }
        return member(deref(P, nullptr, L), ME->getBase()->getType()->getPointeeType(), Fd);
      }
      return member(expr(ME->getBase()), ME->getBase()->getType(), Fd);
    }
    if (auto *AS = dyn_cast<ArraySubscriptExpr>(E)) {
      const Expr *B = AS->getBase(), *I = AS->getIdx();
      if (const ValueDecl *P = ptrDecl(B)) return deref(P, I, L);
      auto *IC = dyn_cast<ImplicitCastExpr>(skipParens(B));
      if (!IC || IC->getCastKind() != CK_ArrayToPointerDecay) {
        err(L, "only arrays and pointer parameters can be indexed (GLSL ES 1.00 has no pointers)");
        return "0";
      }
      if (!constIndex(I))
        err(I->getExprLoc(), "arrays are indexed by constant-index expressions in GLSL ES 1.00 (constants and the "
                             "indices of for loops)");
      return expr(IC->getSubExpr()) + "[" + expr(I) + "]";
    }
    if (auto *IL = dyn_cast<InitListExpr>(E)) return initValue(IL, E->getType());
    if (auto *CL = dyn_cast<CompoundLiteralExpr>(E)) return initValue(CL->getInitializer(), E->getType());
    if (auto *UE = dyn_cast<UnaryExprOrTypeTraitExpr>(E)) {
      Expr::EvalResult ER;
      if (UE->EvaluateAsInt(ER, Ctx)) return intLit(ER.Val.getInt(), E->getType());
    }
    if (isa<ImplicitValueInitExpr>(E)) return zero(E->getType(), L);
    if (auto *GS = dyn_cast<GenericSelectionExpr>(E)) return expr(GS->getResultExpr());
    if (isa<AtomicExpr>(E)) {
      err(L, "atomics are not available on OpenGL ES 2.0");
      return "0";
    }
    if (isa<StmtExpr>(E)) {
      err(L, "statement expressions are not supported in device code");
      return "0";
    }
    err(L, std::string("unsupported expression in device code (") + E->getStmtClassName() + ")");
    return "0";
  }
  // An initializer list as a value: a vector's constructor, or a temporary.
  std::string initValue(const Expr *E, QualType T) {
    E = skipParens(E);
    if (isVec(T)) return initVec(cast<InitListExpr>(E), T);
    std::string N = tmp();
    pre(decl(T, N, E->getExprLoc()) + ";");
    assignInit(N, E, T, E->getExprLoc());
    return N;
  }
  std::string initVec(const InitListExpr *IL, QualType T) {
    SourceLocation L = IL->getExprLoc();
    const RecordDecl *RD = T.getCanonicalType()->getAs<RecordType>()->getDecl();
    std::string V = type(T, L);
    if (isMatrix(T) || (isPackedFormat(RD) && RD->field_begin()->getType()->isArrayType())) {
      // { { c0, c1, ... } }: a matrix's columns, or a two-word packed format's words
      std::string R = V + "(";
      const InitListExpr *In = IL->getNumInits() == 1 ? dyn_cast<InitListExpr>(skipParens(IL->getInit(0))) : nullptr;
      QualType Col = RD->field_begin()->getType()->getAsArrayTypeUnsafe()->getElementType();
      unsigned NC = cast<ConstantArrayType>(RD->field_begin()->getType().getCanonicalType().getTypePtr())
                        ->getSize().getZExtValue();
      for (unsigned i = 0; i < NC; ++i)
        R += (i ? ", " : "") + (In && i < In->getNumInits() ? valueOf(In->getInit(i), Col) : zero(Col, L));
      return R + ")";
    }
    std::string R = V + "(";
    unsigned i = 0;
    for (FieldDecl *F : RD->fields()) {
      R += (i ? ", " : "") + (i < IL->getNumInits() ? valueOf(IL->getInit(i), F->getType()) : zero(F->getType(), L));
      ++i;
    }
    return R + ")";
  }
  std::string valueOf(const Expr *E, QualType T) {
    if (auto *IL = dyn_cast<InitListExpr>(skipParens(E))) {
      if (isVec(T)) return initVec(IL, T);
      if (IL->getNumInits() == 1 && !T->isRecordType() && !T->isArrayType()) return valueOf(IL->getInit(0), T);
      return initValue(IL, T);
    }
    return expr(E);
  }
  // Statements (into Pre) giving Lhs the value of initializer E (null: zero).
  void assignInit(const std::string &Lhs, const Expr *E, QualType T, SourceLocation L) {
    QualType C = T.getCanonicalType();
    if (E) E = skipParens(E);
    auto *IL = E ? dyn_cast<InitListExpr>(E) : nullptr;
    if (E && !IL && !isa<ImplicitValueInitExpr>(E)) {
      pre(Lhs + " = " + expr(E) + ";");
      return;
    }
    if (IL && IL->isStringLiteralInit()) {
      err(L, "strings are not supported in device code");
      return;
    }
    if (auto *CA = dyn_cast<ConstantArrayType>(C.getTypePtr())) {
      uint64_t N = CA->getSize().getZExtValue();
      for (uint64_t i = 0; i < N; ++i) {
        const Expr *X = IL && i < IL->getNumInits() ? IL->getInit(i) : IL && IL->hasArrayFiller() ? IL->getArrayFiller()
                                                                                                   : nullptr;
        assignInit(Lhs + "[" + std::to_string(i) + "]", X, CA->getElementType(), L);
      }
      return;
    }
    if (isVec(C)) {
      pre(Lhs + " = " + (IL ? initVec(IL, C) : zero(C, L)) + ";");
      return;
    }
    if (auto *RT = C->getAs<RecordType>()) {
      type(C, L);
      unsigned i = 0;
      for (FieldDecl *F : RT->getDecl()->getDefinition()->fields()) {
        const Expr *X = IL && i < IL->getNumInits() ? IL->getInit(i) : nullptr;
        assignInit(member(Lhs, C, F), X, F->getType(), L);
        ++i;
      }
      return;
    }
    if (IL && IL->getNumInits() >= 1) return assignInit(Lhs, IL->getInit(0), T, L);
    pre(Lhs + " = " + zero(T, L) + ";");
  }

  std::string unary(const UnaryOperator *UO) {
    const Expr *S = UO->getSubExpr();
    SourceLocation L = UO->getExprLoc();
    switch (UO->getOpcode()) {
    case UO_Minus: return "(-" + expr(S) + ")";
    case UO_Plus: return expr(S);
    case UO_Not:
      if (Es3) return "(~" + expr(S) + ")";
      err(L, "bitwise operators are not available in GLSL ES 1.00");
      return "0";
    case UO_LNot: return UO->getType()->isBooleanType() ? "(!" + cond(S) + ")" : "int(!" + cond(S) + ")";
    case UO_Deref: {
      const ValueDecl *P = ptrDecl(S);
      if (!P) {
        err(L, "'*' needs a pointer parameter here (GLSL ES 1.00 has no pointers)");
        return "0";
      }
      return deref(P, nullptr, L);
    }
    case UO_AddrOf: err(L, "'&' is only for arguments of device functions' pointer parameters"); return "0";
    case UO_Extension: return expr(S);
    case UO_PreInc: case UO_PreDec: case UO_PostInc: case UO_PostDec: {
      if (S->getType()->isPointerType()) {
        err(L, "pointer arithmetic is not available (GLSL ES 1.00 has no pointers)");
        return "0";
      }
      written(S);
      const char *Op = UO->isIncrementOp() ? "++" : "--";
      return UO->isPrefix() ? "(" + std::string(Op) + expr(S) + ")" : "(" + expr(S) + Op + ")";
    }
    default: break;
    }
    err(L, "unsupported operator in device code");
    return "0";
  }

  std::string binary(const BinaryOperator *BO) {
    const Expr *A = BO->getLHS(), *B = BO->getRHS();
    BinaryOperatorKind Op = BO->getOpcode();
    SourceLocation L = BO->getExprLoc();
    if (Op == BO_Comma) return "(" + expr(A) + ", " + expr(B) + ")";
    if (Op == BO_LAnd || Op == BO_LOr || isCompare(Op)) return BO->getType()->isBooleanType() ? cond(BO) : "int(" + cond(BO) + ")";
    if (A->getType()->isPointerType() || B->getType()->isPointerType()) {
      err(L, Op == BO_Assign ? "pointers can't be assigned (GLSL ES 1.00 has no pointers)"
                             : "pointer arithmetic is not available (GLSL ES 1.00 has no pointers)");
      return "0";
    }
    if (Op == BO_Assign) {
      written(A);
      return "(" + expr(A) + " = " + expr(B) + ")";
    }
    if (Op == BO_Rem && !(Es3 && isUint(BO->getType()))) { // (GLSL's % of negative ints is undefined)
      dep("h:koi_imod");
      return "koi_imod(" + expr(A) + ", " + expr(B) + ")";
    }
    if ((Op == BO_And || Op == BO_Or || Op == BO_Xor || Op == BO_Shl || Op == BO_Shr) && !Es3) {
      err(L, "bitwise operators and shifts are not available in GLSL ES 1.00");
      return "0";
    }
    return "(" + expr(A) + " " + BO->getOpcodeStr().str() + " " + expr(B) + ")";
  }
  std::string compoundAssign(const CompoundAssignOperator *CAO) {
    const Expr *A = CAO->getLHS(), *B = CAO->getRHS();
    SourceLocation L = CAO->getExprLoc();
    BinaryOperatorKind Op = CAO->getOpcode();
    if (A->getType()->isPointerType()) {
      err(L, "pointer arithmetic is not available (GLSL ES 1.00 has no pointers)");
      return "0";
    }
    if ((Op == BO_AndAssign || Op == BO_OrAssign || Op == BO_XorAssign || Op == BO_ShlAssign || Op == BO_ShrAssign) &&
        !Es3) {
      err(L, "bitwise operators and shifts are not available in GLSL ES 1.00");
      return "0";
    }
    written(A);
    std::string LT = type(A->getType(), L), CT = type(CAO->getComputationLHSType(), L);
    std::string OpS = BinaryOperator::getOpcodeStr(BinaryOperator::getOpForCompoundAssignment(Op)).str();
    bool Imod = Op == BO_RemAssign && !(Es3 && isUint(CAO->getComputationLHSType()));
    if (Imod || LT != CT) {
      if (A->HasSideEffects(Ctx)) {
        err(L, "this compound assignment's left side has side effects");
        return "0";
      }
      std::string LV = expr(A), V;
      if (Imod) {
        dep("h:koi_imod");
        V = "koi_imod(" + LV + ", " + expr(B) + ")";
      } else
        V = CT + "(" + LV + ") " + OpS + " " + expr(B);
      return "(" + LV + " = " + (LT == CT ? V : LT + "(" + V + ")") + ")";
    }
    return "(" + expr(A) + " " + OpS + "= " + expr(B) + ")";
  }

  std::string castExpr(const CastExpr *CE) {
    const Expr *S = CE->getSubExpr();
    QualType To = CE->getType();
    SourceLocation L = CE->getExprLoc();
    switch (CE->getCastKind()) {
    case CK_LValueToRValue: case CK_NoOp: case CK_FunctionToPointerDecay: case CK_BuiltinFnToFnPtr:
      return expr(S);
    case CK_ArrayToPointerDecay:
      err(L, "arrays can't be used as pointers (GLSL ES 1.00 has no pointers)");
      return "0";
    case CK_ToVoid: return expr(S);
    case CK_FloatingCast:
      if (auto *FL = dyn_cast<FloatingLiteral>(skipParens(S))) return floatLit(FL->getValue(), L);
      return expr(S);
    case CK_IntegralCast: {
      std::string T = type(To, L), V = expr(S);
      return type(S->getType(), L) == T ? V : T + "(" + V + ")";
    }
    case CK_IntegralToFloating:
      if (auto *IL = dyn_cast<IntegerLiteral>(skipParens(S)))
        return floatLit(llvm::APFloat((double)IL->getValue().getSExtValue()), L);
      return "float(" + expr(S) + ")";
    case CK_FloatingToIntegral: return type(To, L) + "(" + expr(S) + ")";
    case CK_IntegralToBoolean: case CK_FloatingToBoolean: return cond(S);
    case CK_BooleanToSignedIntegral: return "(-int(" + expr(S) + "))";
    case CK_NullToPointer: case CK_BitCast: case CK_IntegralToPointer: case CK_PointerToIntegral:
    case CK_PointerToBoolean:
      err(L, "pointer conversions are not available (GLSL ES 1.00 has no pointers)");
      return "0";
    default: break;
    }
    err(L, std::string("unsupported conversion in device code (") + CE->getCastKindName() + ")");
    return "0";
  }

  // ---- textures
  // The GLSL sampler type of a texture parameter, or "" (and an error).
  std::string samplerType(const ValueDecl *P) {
    const HandleInfo *H = declHandle(P);
    if (!H || !H->Kind) {
      err(P->getLocation(), "texture and sampler parameters need a specific type, such as koi_texture2d or koi_sampler");
      return "";
    }
    if (H->Kind == PSampler) return "-";
    const std::string &W = H->Wgsl;
    if (Es3) {
      // (depth textures are read as floats: comparison isn't available)
      static const std::map<std::string, std::string> M = {
          {"texture_2d<f32>", "sampler2D"},           {"texture_2d<i32>", "isampler2D"},
          {"texture_2d<u32>", "usampler2D"},          {"texture_cube<f32>", "samplerCube"},
          {"texture_cube<i32>", "isamplerCube"},      {"texture_cube<u32>", "usamplerCube"},
          {"texture_2d_array<f32>", "sampler2DArray"}, {"texture_2d_array<i32>", "isampler2DArray"},
          {"texture_2d_array<u32>", "usampler2DArray"}, {"texture_3d<f32>", "sampler3D"},
          {"texture_3d<i32>", "isampler3D"},          {"texture_3d<u32>", "usampler3D"},
          {"texture_depth_2d", "sampler2D"},          {"texture_depth_cube", "samplerCube"},
          {"texture_depth_2d_array", "sampler2DArray"}};
      auto It = H->Kind == PTexture ? M.find(W) : M.end();
      if (It != M.end()) return It->second;
      err(P->getLocation(), "OpenGL ES 3.0 has 2D, cube, 2D array and 3D textures (sampled; no storage, "
                            "multisampled, 1D or cube array textures in shaders)");
      return "";
    }
    if (H->Kind == PTexture && W == "texture_2d<f32>") return "sampler2D";
    if (H->Kind == PTexture && W == "texture_cube<f32>") return "samplerCube";
    err(P->getLocation(), "OpenGL ES 2.0 has float 2D and cube textures (sampled) only");
    return "";
  }
  // A texture record's kind (Decls): 2 (2D), c (cube), a (2D array), 3 (3D).
  static std::string texKind(const std::string &ST) {
    return ST.find("Cube") != std::string::npos ? "c" : ST.find("Array") != std::string::npos ? "a"
           : ST.find("3D") != std::string::npos ? "3" : "2";
  }
  std::string handleName(const Expr *E) {
    E = E->IgnoreParenImpCasts();
    if (auto *DR = dyn_cast<DeclRefExpr>(E))
      if (auto *VD = dyn_cast<VarDecl>(DR->getDecl()); VD && isa<ParmVarDecl>(VD)) return name(VD);
    err(E->getExprLoc(), "textures and samplers can only be passed on as parameters in device code");
    return "v_bad";
  }
  bool textureCall(const std::string &N, const CallExpr *C, std::string &R) {
    SourceLocation L = C->getExprLoc();
    if (N.compare(0, 4, "koi_") != 0) return false;
    if (Es3) return textureCall3(N, C, R);
    std::string Rest = N.substr(4), Fn;
    bool Cube = false;
    if (Rest.compare(0, 10, "texture2d_") == 0) Rest = Rest.substr(10), Fn = "texture2D";
    else if (Rest.compare(0, 13, "texture_cube_") == 0) Rest = Rest.substr(13), Fn = "textureCube", Cube = true;
    else if (Rest.find("texture") != std::string::npos && Rest.find('_') != std::string::npos &&
             (Rest.find("texture") < 12)) {
      err(L, "'" + N + "' is not available (OpenGL ES 2.0 has float 2D and cube textures, sampled)");
      R = "vec4(0.0)";
      return true;
    } else
      return false;
    auto a = [&](unsigned i) { return i < C->getNumArgs() ? expr(C->getArg(i)) : std::string("0.0"); };
    std::string T = C->getNumArgs() ? handleName(C->getArg(0)) : "v_bad";
    (void)Cube;
    if (Rest == "sample") R = Fn + "(" + T + ", " + a(2) + ")";
    else if (Rest == "sample_bias") R = Fn + "(" + T + ", " + a(2) + ", " + a(3) + ")", CurFlags |= GFrag;
    else if (Rest == "sample_level") R = Fn + "Lod(" + T + ", " + a(2) + ", " + a(3) + ")", CurFlags |= GVert;
    else {
      err(L, "'" + N + "' is not available on OpenGL ES 2.0 (it has sample, sample_bias in fragment shaders and "
                       "sample_level in vertex shaders)");
      R = "vec4(0.0)";
    }
    return true;
  }

  // GLSL ES 3.00's texture functions (one sampler per texture, as on 2.0).
  bool textureCall3(const std::string &N, const CallExpr *C, std::string &R) {
    SourceLocation L = C->getExprLoc();
    struct TInfo { const char *Name; unsigned Coords; bool Arrayed; };
    static const TInfo Types[] = {{"texture2d_array", 2, true}, {"texture_cube_array", 3, true},
                                  {"texture_cube", 3, false},   {"texture2d_ms", 2, false},
                                  {"texture1d", 1, false},      {"texture2d", 2, false},
                                  {"texture3d", 3, false}};
    std::string Rest = N.substr(4);
    bool Depth = false;
    if (Rest.compare(0, 6, "depth_") == 0) Depth = true, Rest = Rest.substr(6);
    else if (Rest.find("storage_") != std::string::npos && Rest.find("storage_") < 2) {
      err(L, "'" + N + "' is not available (OpenGL ES 3.0 has no storage textures)");
      R = "vec4(0.0)";
      return true;
    } else if (Rest.compare(0, 8, "itexture") == 0 || Rest.compare(0, 8, "utexture") == 0)
      Rest = Rest.substr(1);
    const TInfo *T = nullptr;
    for (auto &X : Types)
      if (Rest.compare(0, strlen(X.Name), X.Name) == 0 && Rest.size() > strlen(X.Name) && Rest[strlen(X.Name)] == '_') {
        T = &X;
        break;
      }
    if (!T) return false;
    std::string Op = Rest.substr(strlen(T->Name) + 1), Tn = std::string(T->Name);
    if (Tn == "texture_cube_array" || Tn == "texture2d_ms" || Tn == "texture1d") {
      err(L, "'" + N + "' is not available (OpenGL ES 3.0 has 2D, cube, 2D array and 3D textures)");
      R = "vec4(0.0)";
      return true;
    }
    auto a = [&](unsigned i) { return i < C->getNumArgs() ? expr(C->getArg(i)) : std::string("0"); };
    std::string Tx = C->getNumArgs() ? handleName(C->getArg(0)) : "v_bad";
    // (coordinates for sampling, and for loads: evaluated as the operation needs them)
    auto co = [&] { return T->Arrayed ? "vec3(" + a(2) + ", float(" + a(3) + "))" : a(2); };
    unsigned K = T->Arrayed ? 4 : 3;
    auto ic = [&] {
      return T->Arrayed ? "ivec3(" + a(1) + ", " + a(2) + ")" : "ivec" + std::to_string(T->Coords) + "(" + a(1) + ")";
    };
    unsigned KL = T->Arrayed ? 3 : 2;
    std::string Sfx = Depth ? ".x" : "";
    auto size = [&](const std::string &Q) {
      if (Tn == "texture3d") return "uvec3(" + Q + ")";
      if (T->Arrayed) return "uvec2((" + Q + ").xy)";
      return "uvec2(" + Q + ")";
    };
    if (Op == "sample") R = "texture(" + Tx + ", " + co() + ")" + Sfx;
    else if (Op == "sample_bias") R = "texture(" + Tx + ", " + co() + ", " + a(K) + ")", CurFlags |= GFrag;
    else if (Op == "sample_level") R = "textureLod(" + Tx + ", " + co() + ", float(" + a(K) + "))" + Sfx;
    else if (Op == "sample_grad") R = "textureGrad(" + Tx + ", " + co() + ", " + a(K) + ", " + a(K + 1) + ")";
    else if (Op == "load" && Tn != "texture_cube") R = "texelFetch(" + Tx + ", " + ic() + ", int(" + a(KL) + "))" + Sfx;
    else if (Op == "dimensions") R = size("textureSize(" + Tx + ", 0)");
    else if (Op == "dimensions_level") R = size("textureSize(" + Tx + ", int(" + a(1) + "))");
    else if (Op == "num_layers" && T->Arrayed) R = "uint(textureSize(" + Tx + ", 0).z)";
    else {
      err(L, "'" + N + "' is not available on OpenGL ES 3.0" +
                 std::string(Depth ? " (depth textures are read as floats there: no comparison)" : ""));
      R = "vec4(0.0)";
    }
    return true;
  }

  // ---- calls
  // Koi's intrinsics are WGSL templates: most have GLSL equivalents.
  std::string translateTemplate(const std::string &FnName, std::string T) {
    static const std::map<std::string, std::string> Over = {
        {"koi_f32_2x2_identity", "mat2(1.0)"}, {"koi_f32_3x3_identity", "mat3(1.0)"}, {"koi_f32_4x4_identity", "mat4(1.0)"},
    };
    static const std::map<std::string, std::string> Over3 = {
        {"koi_f32_as_u32", "floatBitsToUint($0)"}, {"koi_f32_as_i32", "floatBitsToInt($0)"},
        {"koi_u32_as_f32", "uintBitsToFloat($0)"}, {"koi_i32_as_f32", "intBitsToFloat($0)"},
        // (GLSL ES 3.00 has the 2x16 packs, not the 4x8 ones: helpers)
        {"koi_unorm8x4_unpack", "koi_unpack4x8unorm($0)"}, {"koi_unorm8x4_pack", "koi_pack4x8unorm($0)"},
        {"koi_snorm8x4_unpack", "koi_unpack4x8snorm($0)"}, {"koi_snorm8x4_pack", "koi_pack4x8snorm($0)"},
        {"koi_unorm10_10_10_2_unpack", "koi_unpack1010102($0)"}, {"koi_unorm10_10_10_2_pack", "koi_pack1010102($0)"},
    };
    auto It = Over.find(FnName);
    if (It != Over.end()) return It->second;
    if (Es3 && (It = Over3.find(FnName)) != Over3.end()) return It->second;
    struct R { const char *From, *To; };
    static const R Reps3[] = { // GLSL ES 3.00's own
        {"vec2<u32>", "uvec2"}, {"vec3<u32>", "uvec3"}, {"vec4<u32>", "uvec4"}, {"u32(", "uint("},
        {"round(", "roundEven("}, {"trunc(", "trunc("}, {"transpose(", "transpose("},
        {"pack2x16unorm(", "packUnorm2x16("}, {"pack2x16snorm(", "packSnorm2x16("},
        {"unpack2x16unorm(", "unpackUnorm2x16("}, {"unpack2x16snorm(", "unpackSnorm2x16("},
        {"pack2x16float(", "packHalf2x16("}, {"unpack2x16float(", "unpackHalf2x16("},
    };
    if (Es3)
      for (auto &Rp : Reps3) {
        size_t P = 0;
        while ((P = T.find(Rp.From, P)) != std::string::npos) {
          if (P > 0 && (isalnum((unsigned char)T[P - 1]) || T[P - 1] == '_' || T[P - 1] == '<')) {
            P += strlen(Rp.From);
            continue;
          }
          T.replace(P, strlen(Rp.From), Rp.To);
          P += strlen(Rp.To);
        }
      }
    static const R Reps[] = {
        {"vec2<f32>", "vec2"},  {"vec3<f32>", "vec3"},  {"vec4<f32>", "vec4"},  {"vec2<i32>", "ivec2"},
        {"vec3<i32>", "ivec3"}, {"vec4<i32>", "ivec4"}, {"vec2<u32>", "ivec2"}, {"vec3<u32>", "ivec3"},
        {"vec4<u32>", "ivec4"}, {"vec2<bool>", "bvec2"}, {"vec3<bool>", "bvec3"}, {"vec4<bool>", "bvec4"},
        {"mat2x2<f32>", "mat2"}, {"mat3x3<f32>", "mat3"}, {"mat4x4<f32>", "mat4"},
        {"inverseSqrt(", "inversesqrt("}, {"round(", "koi_rint("}, {"trunc(", "koi_trunc("},
        {"transpose(", "koi_transpose("}, {"select(", "koi_select("},
        {"dpdxFine(", "dFdx("}, {"dpdyFine(", "dFdy("}, {"dpdxCoarse(", "dFdx("}, {"dpdyCoarse(", "dFdy("},
        {"dpdx(", "dFdx("}, {"dpdy(", "dFdy("}, {"fwidthFine(", "fwidth("}, {"fwidthCoarse(", "fwidth("},
        {"f32(", "float("}, {"i32(", "int("}, {"u32(", "int("},
    };
    for (auto &Rp : Reps) {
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
  // Built-ins GLSL ES 1.00 has for floats only: helpers for ints.
  void intHelpers(std::string &T) {
    static const std::vector<const char *> All = {"min(", "max(", "clamp(", "abs(", "sign(", "dot("}, Dot = {"dot("};
    for (const char *F : Es3 ? Dot : All) {
      size_t P = 0;
      std::string S = F;
      while ((P = T.find(S, P)) != std::string::npos) {
        if (P > 0 && (isalnum((unsigned char)T[P - 1]) || T[P - 1] == '_')) {
          P += S.size();
          continue;
        }
        T.replace(P, S.size(), "koi_i" + S);
        dep("h:koi_i" + S.substr(0, S.size() - 1));
        P += S.size() + 5;
      }
    }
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
    if (std::string X = crossBackendCall(FD, Bk); !X.empty()) {
      err(L, X);
      return "0";
    }
    std::string N = FD->getName().str();
    if (N == "__koi_wgsl" || N == "__koi_msl" || N == "__koi_glsl" || N == "__koi_hlsl" || N.compare(0, 7, "__koiv_") == 0 ||
        N.compare(0, 7, "__koim_") == 0) {
      err(L, "'" + N + "' is not available on OpenGL ES 2.0");
      return "0";
    }
    if (N == "__c11_atomic_thread_fence" || N == "atomic_thread_fence") {
      err(L, "atomics are not available on OpenGL ES 2.0");
      return "0";
    }
    if (N == "printf" || N == "__assert_fail" || N == "__assert_rtn") {
      err(L, std::string(N == "printf" ? "printf" : "assert") + " is not available on OpenGL ES 2.0 (shaders there "
                                                                "write only their outputs)");
      return "0";
    }
    if (N == "__builtin_expect" && C->getNumArgs() == 2) return expr(C->getArg(0));
    if (N == "koi_discard") {
      err(L, "koi_discard is a statement");
      return "0";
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
      {
        std::string TR;
        if (textureCall(N, C, TR)) return TR;
      }
      if (N.rfind("koi_color_attachment_read", 0) == 0) {
        err(L, "'" + N + "' is not available on OpenGL ES 2.0 (see koi_limits.color_attachment_read)");
        return "vec4(0.0)";
      }
      std::vector<std::string> A;
      for (unsigned i = 0; i < C->getNumArgs(); ++i) A.push_back(expr(C->getArg(i)));
      std::string T = translateTemplate(N, Intr.substr(strlen(NIntrinsic) + 1)), R;
      {
        std::string SwErr;
        T = swizzleTemplate(N, T, C, Ctx, 'e', SwErr);
        if (!SwErr.empty()) err(L, SwErr);
      }
      std::string Chk = T; // (GLSL ES 3.00's own functions and shifts aren't bad)
      if (Es3)
        for (const char *Ok : {"koi_unpack4x8unorm", "koi_pack4x8unorm", "koi_unpack4x8snorm", "koi_pack4x8snorm",
                               "koi_unpack1010102", "koi_pack1010102", "floatBitsTo", "intBitsTo", "uintBitsTo",
                               "packUnorm2x16", "packSnorm2x16",
                               "packHalf2x16", "unpackUnorm2x16", "unpackSnorm2x16", "unpackHalf2x16", "<<"})
          for (size_t P = 0; (P = Chk.find(Ok, P)) != std::string::npos;) Chk.erase(P, strlen(Ok));
      for (const char *Bad : {"texture", "bitcast", "pack", "Bits", "subgroup", "f16", "frexp", "ldexp", "koi_set_",
                              "Emit", "EndPrimitive", "atomic", "countOneBits", "firstLeading", "firstTrailing",
                              "workgroupBarrier", "storageBarrier", "<"})
        if (Chk.find(Bad) != std::string::npos) {
          err(L, "'" + N + "' is not available on OpenGL ES 2.0");
          return "0";
        }
      if (T.find("dFd") != std::string::npos || T.find("fwidth") != std::string::npos) CurFlags |= GDeriv | GFrag;
      if (Es3) // (GLSL 3.30, for desktop OpenGL, lacks them: koi_pack330)
        for (const char *P : {"packHalf2x16(", "unpackHalf2x16(", "packUnorm2x16(", "unpackUnorm2x16(", "packSnorm2x16(",
                              "unpackSnorm2x16("})
          if (T.find(P) != std::string::npos) dep("h:koi_pack330");
      for (const char *H : {"koi_rint", "koi_trunc", "koi_transpose", "koi_select", "koi_unpack4x8unorm",
                            "koi_pack4x8unorm", "koi_unpack4x8snorm", "koi_pack4x8snorm", "koi_unpack1010102",
                            "koi_pack1010102"})
        if (T.find(std::string(H) + "(") != std::string::npos) dep(std::string("h:") + H);
      // int and ivec arguments: the helpers for GLSL's float-only built-ins
      bool Int = false;
      for (unsigned i = 0; i < C->getNumArgs(); ++i) {
        std::string AT = type(C->getArg(i)->getType(), L);
        Int |= AT == "int" || AT.compare(0, 4, "ivec") == 0;
      }
      if (Int) intHelpers(T);
      for (size_t i = 0; i < T.size(); ++i) {
        if (T[i] == '$' && i + 1 < T.size() && isdigit((unsigned char)T[i + 1])) {
          unsigned K2 = T[++i] - '0';
          R += K2 < A.size() ? "(" + A[K2] + ")" : "0";
        } else R += T[i];
      }
      return R;
    }
    // A device function: textures by name (their samplers' state is on the
    // texture), pointers as what they point to. Shader parameters read from
    // data textures or uniform arrays are read by the function itself: it
    // gets a copy for them (specialized), which reads them as the shader
    // does (GLSL has no pointers). While probing, the function's body is
    // probed with them.
    const FunctionDecl *Def = FD->getDefinition();
    Spec Sp;
    if (Def && !isHookPoint(FD))
      for (unsigned i = 0; i < C->getNumArgs() && i < FD->getNumParams(); ++i) {
        QualType PT = FD->getParamDecl(i)->getType();
        if (!PT->isPointerType() || isHandleType(PT) || isHandleType(C->getArg(i)->IgnoreParenImpCasts()->getType()))
          continue; // (textures and samplers are passed by name)
        const ValueDecl *PD = ptrDecl(C->getArg(i));
        if (!PD) continue;
        const PtrInfo I = Ptrs[PD];
        if (I.K == PkProbe) Sp.push_back({i, {PkProbe, "", I.Const, I.Root ? I.Root : PD}});
        else if (I.K == PkData || I.K == PkUniformArr) Sp.push_back({i, I});
      }
    if (Probing && !Sp.empty()) probeCall(Def, Sp);
    auto specialized = [&](unsigned i) {
      if (Probing) return false;
      for (auto &X : Sp)
        if (X.first == i) return true;
      return false;
    };
    std::string Args;
    for (unsigned i = 0; i < C->getNumArgs(); ++i) {
      const Expr *Arg = C->getArg(i);
      const ParmVarDecl *P = i < FD->getNumParams() ? FD->getParamDecl(i) : nullptr;
      if (specialized(i)) continue;
      if (isHandleType(Arg->getType()) || isHandleType(Arg->IgnoreParenImpCasts()->getType()) ||
          (P && isHandleType(P->getType()))) {
        const HandleInfo *H = P ? declHandle(P) : nullptr;
        if (H && H->Kind == PSampler) continue;
        Args += (Args.empty() ? "" : ", ") + handleName(Arg);
        continue;
      }
      if (P && P->getType()->isPointerType()) {
        bool Const = P->getType()->getPointeeType().isConstQualified();
        if (!Const) {
          const Expr *X = skipParens(Arg)->IgnoreParenImpCasts();
          if (auto *UO = dyn_cast<UnaryOperator>(X); UO && UO->getOpcode() == UO_AddrOf) written(UO->getSubExpr());
          else if (const ValueDecl *PD = ptrDecl(X)) {
            if (Ptrs[PD].K == PkProbe) Uses[Ptrs[PD].Root ? Ptrs[PD].Root : PD].Write = true;
            else if (Ptrs[PD].K != PkValue || Ptrs[PD].Const)
              err(Arg->getExprLoc(), "OpenGL ES 2.0 shaders can't write memory (only their outputs)");
          }
        }
        Args += (Args.empty() ? "" : ", ") + target(Arg, Arg->getExprLoc());
        continue;
      }
      Args += (Args.empty() ? "" : ", ") + expr(Arg);
    }
    if (Probing) return "koi_probe"; // (the function is queued by the pass after)
    return use(FD, Sp) + "(" + Args + ")";
  }
  // Specialized pointer parameters: (index, how the shader reads it).
  using Spec = std::vector<std::pair<unsigned, PtrInfo>>;
  struct Job {
    const FunctionDecl *Def;
    std::string Name;
    Spec Sp;
  };
  std::set<std::string> Done;
  std::vector<Job> Queue;
  std::map<std::string, std::string> SpecNames;
  std::set<const FunctionDecl *> ProbeStack;
  std::string fnName(const FunctionDecl *FD) { return ident("f_" + FD->getName().str()); }
  std::string use(const FunctionDecl *FD, const Spec &Sp = {}) {
    const FunctionDecl *Def = FD->getDefinition();
    std::string Name = fnName(FD);
    if (!Def) {
      err(FD->getLocation(), "'" + FD->getName().str() + "' is defined in another file: OpenGL ES 2.0 shaders call "
                             "device functions defined in their own file");
      return Name;
    }
    if (!Sp.empty()) { // f_name_s<k>: one per set of shader parameters it is given
      std::string Key = Name;
      for (auto &[i, I] : Sp) Key += "|" + std::to_string(i) + ":" + std::to_string(I.K) + ":" + I.Name;
      auto It = SpecNames.find(Key);
      if (It == SpecNames.end()) It = SpecNames.emplace(Key, Name + "_s" + std::to_string(SpecNames.size())).first;
      Name = It->second;
    }
    if (Done.insert(Name).second) Queue.push_back({Def, Name, Sp});
    dep("f:" + Name);
    return Name;
  }
  // Probes Def's body for how it uses the shader parameters it is given.
  void probeCall(const FunctionDecl *Def, const Spec &Sp) {
    if (!Def || !ProbeStack.insert(Def).second) return;
    for (unsigned i = 0; i < Def->getNumParams(); ++i) {
      const ParmVarDecl *P = Def->getParamDecl(i);
      if (P->getType()->isPointerType() && !isHandleType(P->getType()))
        Ptrs[P] = {PkValue, name(P), P->getType()->getPointeeType().isConstQualified()};
    }
    for (auto &[i, I] : Sp) Ptrs[Def->getParamDecl(i)] = I;
    Lines Scratch;
    if (auto *CS = dyn_cast_or_null<CompoundStmt>(Def->getBody()))
      for (auto *S : CS->body()) stmt(S, 1, Scratch);
    ProbeStack.erase(Def);
  }

  bool libm(const CallExpr *C, const FunctionDecl *FD, std::string &R) {
    std::string N = FD->getName().str();
    if (N.compare(0, 10, "__builtin_") == 0) N = N.substr(10);
    static const std::map<std::string, std::string> M = {
        {"fabsf", "abs"},   {"floorf", "floor"}, {"ceilf", "ceil"},   {"fminf", "min"},     {"fmaxf", "max"},
        {"sqrtf", "sqrt"},  {"sinf", "sin"},     {"cosf", "cos"},     {"tanf", "tan"},      {"asinf", "asin"},
        {"acosf", "acos"},  {"atanf", "atan"},   {"atan2f", "atan"},  {"expf", "exp"},      {"exp2f", "exp2"},
        {"logf", "log"},    {"log2f", "log2"},   {"powf", "pow"},     {"truncf", "koi_trunc"}, {"roundf", "koi_roundf"},
        {"rintf", "koi_rint"}, {"nearbyintf", "koi_rint"}, {"fmodf", "koi_fmod"}, {"sinhf", "koi_sinh"},
        {"coshf", "koi_cosh"}, {"tanhf", "koi_tanh"}, {"asinhf", "koi_asinh"}, {"acoshf", "koi_acosh"},
        {"atanhf", "koi_atanh"}, {"abs", "koi_iabs"}, {"labs", "koi_iabs"}, {"copysignf", "koi_copysign"},
        {"fdimf", "koi_fdim"}, {"fmaf", "koi_fma"}, {"log10f", "koi_log10"},
    };
    auto It = M.find(N);
    if (It == M.end()) return false;
    std::string A;
    for (unsigned i = 0; i < C->getNumArgs(); ++i) A += (i ? ", " : "") + expr(C->getArg(i));
    if (It->second.compare(0, 4, "koi_") == 0) dep("h:" + It->second);
    R = It->second + "(" + A + ")";
    return true;
  }

  // ---- statements
  void effect(const Expr *E) {
    if (E->containsErrors()) return;
    E = skipParens(E);
    if (auto *C = dyn_cast<CallExpr>(E))
      if (auto *FD = C->getDirectCallee(); FD && FD->getName() == "koi_discard") {
        CurFlags |= GFrag;
        pre("discard;");
        return;
      }
    if (auto *CE = dyn_cast<CastExpr>(E); CE && CE->getCastKind() == CK_ToVoid) return effect(CE->getSubExpr());
    if (auto *BO = dyn_cast<BinaryOperator>(E); BO && BO->getOpcode() == BO_Comma) {
      effect(BO->getLHS());
      effect(BO->getRHS());
      return;
    }
    // assert: (void)sizeof(...), ({ if (!cond) __assert_fail(...); }) and other forms
    if (containsCall(E, "__assert_fail") || containsCall(E, "__assert_rtn")) {
      err(E->getExprLoc(), "assert is not available on OpenGL ES 2.0 (shaders there write only their outputs)");
      return;
    }
    if (!E->HasSideEffects(Ctx) && !isa<CallExpr>(E)) return;
    pre(expr(E) + ";");
  }
  static bool containsCall(const Stmt *S, StringRef Name) {
    if (!S) return false;
    if (auto *C = dyn_cast<CallExpr>(S))
      if (auto *FD = C->getDirectCallee(); FD && FD->getName() == Name) return true;
    for (auto *Ch : S->children())
      if (containsCall(Ch, Name)) return true;
    return false;
  }
  void flushPre(Lines &O, int D) {
    for (auto &S : Pre) O.push_back(std::string(2 * D, ' ') + S);
    Pre.clear();
  }
  void line(Lines &O, int D, const std::string &S) { O.push_back(std::string(2 * D, ' ') + S); }
  std::string pure(const Expr *E, bool Cond = false) {
    std::string R = Cond ? cond(E) : expr(E);
    if (!Pre.empty()) {
      err(E->getExprLoc(), "this expression needs statements before it, which GLSL ES 1.00 can't place here");
      Pre.clear();
    }
    return R;
  }
  // Is VD changed in S (assigned, incremented or its address taken)?
  static bool changes(const Stmt *S, const VarDecl *VD) {
    if (!S) return false;
    auto isVD = [&](const Expr *E) {
      auto *DR = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
      return DR && DR->getDecl() == VD;
    };
    if (auto *BO = dyn_cast<BinaryOperator>(S); BO && BO->isAssignmentOp() && isVD(BO->getLHS())) return true;
    if (auto *UO = dyn_cast<UnaryOperator>(S);
        UO && (UO->isIncrementDecrementOp() || UO->getOpcode() == UO_AddrOf) && isVD(UO->getSubExpr()))
      return true;
    for (const Stmt *C : S->children())
      if (changes(C, VD)) return true;
    return false;
  }
  // A for loop of Appendix A: for (int i = c; i <op> c; i++ / i-- / i += c / i -= c).
  bool forLoop(const ForStmt *F, int D, Lines &O) {
    SourceLocation L = F->getForLoc();
    if (Es3) { // any for loop: { init; for (; cond; inc) body }
      bool Scope = F->getInit() && isa<DeclStmt>(F->getInit());
      int D2 = D;
      if (Scope) line(O, D, "{"), ++D2;
      if (F->getInit()) stmt(F->getInit(), D2, O);
      std::string C = F->getCond() ? pure(F->getCond(), true) : "";
      std::string Inc;
      if (F->getInc()) {
        const Expr *I = skipParens(F->getInc());
        if (auto *CE = dyn_cast<CastExpr>(I); CE && CE->getCastKind() == CK_ToVoid) I = CE->getSubExpr();
        Inc = pure(I);
      }
      line(O, D2, "for (; " + C + "; " + Inc + ")");
      block(F->getBody(), D2, O);
      if (Scope) line(O, D, "}");
      return true;
    }
    const char *Need = "for loops in GLSL ES 1.00 have one int or float index, declared in the loop with a constant "
                       "start, compared with a constant (i < 10) and stepped by a constant (i++, i += 2), and not "
                       "changed in the body; for a bound that isn't constant, loop to a constant maximum and break";
    auto *DS = dyn_cast_or_null<DeclStmt>(F->getInit());
    const VarDecl *VD = DS && DS->isSingleDecl() ? dyn_cast<VarDecl>(DS->getSingleDecl()) : nullptr;
    if (!VD || !VD->getInit() || !(VD->getType()->isIntegerType() || VD->getType()->isRealFloatingType())) {
      err(L, Need);
      return false;
    }
    std::string Init, Cond, Inc;
    bool Fl = VD->getType()->isRealFloatingType();
    auto constant = [&](const Expr *E, std::string &R) {
      Expr::EvalResult ER;
      if (E->isValueDependent() || !E->EvaluateAsRValue(ER, Ctx)) return false;
      if (ER.Val.isInt()) {
        R = intLit(ER.Val.getInt(), E->getType());
        if (Fl) R = floatLit(llvm::APFloat((double)ER.Val.getInt().getExtValue()), E->getExprLoc());
        return true;
      }
      if (ER.Val.isFloat()) {
        R = floatLit(ER.Val.getFloat(), E->getExprLoc());
        return true;
      }
      return false;
    };
    auto isVar = [&](const Expr *E) {
      auto *DR = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
      return DR && DR->getDecl() == VD;
    };
    if (!constant(VD->getInit(), Init)) {
      err(L, Need);
      return false;
    }
    auto *C = dyn_cast_or_null<BinaryOperator>(F->getCond() ? skipParens(F->getCond()) : nullptr);
    std::string Bound;
    if (!C || !isCompare(C->getOpcode())) {
      err(L, Need);
      return false;
    }
    if (isVar(C->getLHS()) && constant(C->getRHS(), Bound))
      Cond = name(VD) + " " + C->getOpcodeStr().str() + " " + Bound;
    else if (isVar(C->getRHS()) && constant(C->getLHS(), Bound))
      Cond = Bound + " " + C->getOpcodeStr().str() + " " + name(VD);
    else {
      err(L, Need);
      return false;
    }
    const Expr *I = F->getInc() ? skipParens(F->getInc()) : nullptr;
    if (auto *UO = dyn_cast_or_null<UnaryOperator>(I); UO && UO->isIncrementDecrementOp() && isVar(UO->getSubExpr()))
      Inc = name(VD) + (UO->isIncrementOp() ? "++" : "--");
    else if (auto *CA = dyn_cast_or_null<CompoundAssignOperator>(I);
             CA && (CA->getOpcode() == BO_AddAssign || CA->getOpcode() == BO_SubAssign) && isVar(CA->getLHS()) &&
             constant(CA->getRHS(), Bound))
      Inc = name(VD) + (CA->getOpcode() == BO_AddAssign ? " += " : " -= ") + Bound;
    else {
      err(L, Need);
      return false;
    }
    if (changes(F->getBody(), VD)) {
      err(L, Need);
      return false;
    }
    LoopVars.insert(VD);
    line(O, D, "for (" + std::string(Fl ? "float " : "int ") + name(VD) + " = " + Init + "; " + Cond + "; " + Inc + ")");
    block(F->getBody(), D, O);
    LoopVars.erase(VD);
    return true;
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
    if (auto *W = dyn_cast<WhileStmt>(S); W && Es3) {
      if (W->getConditionVariable()) err(S->getBeginLoc(), "declarations in a while condition are not supported");
      line(O, D, "while (" + pure(W->getCond(), true) + ")");
      block(W->getBody(), D, O);
      return;
    }
    if (auto *Do = dyn_cast<DoStmt>(S); Do && Es3) {
      line(O, D, "do");
      block(Do->getBody(), D, O);
      line(O, D, "while (" + pure(Do->getCond(), true) + ");");
      return;
    }
    if (isa<WhileStmt>(S) || isa<DoStmt>(S)) {
      err(S->getBeginLoc(), "while and do loops are not available in GLSL ES 1.00 (use a for loop with a constant "
                            "bound, and break)");
      return;
    }
    if (auto *F = dyn_cast<ForStmt>(S)) {
      forLoop(F, D, O);
      return;
    }
    if (auto *R = dyn_cast<ReturnStmt>(S)) {
      if (!R->getRetValue()) return line(O, D, "return;");
      std::string V = valueOf(R->getRetValue(), R->getRetValue()->getType());
      flushPre(O, D);
      line(O, D, "return " + V + ";");
      return;
    }
    if (isa<BreakStmt>(S)) return line(O, D, "break;");
    if (isa<ContinueStmt>(S)) return line(O, D, "continue;");
    if (isa<NullStmt>(S)) return;
    if (auto *Sw = dyn_cast<SwitchStmt>(S); Sw && Es3) {
      if (Sw->getConditionVariable() || Sw->getInit())
        err(S->getBeginLoc(), "declarations in a switch condition are not supported");
      std::string C = expr(Sw->getCond());
      flushPre(O, D);
      QualType CT = Sw->getCond()->getType();
      line(O, D, "switch (" + C + ")");
      line(O, D, "{");
      bool Label = false; // the last line is a label (GLSL ES 3.00 wants a statement after it)
      std::function<void(const Stmt *)> Item = [&](const Stmt *X) {
        if (auto *Cs = dyn_cast<CaseStmt>(X)) {
          Expr::EvalResult ER;
          if (Cs->getRHS()) err(Cs->getBeginLoc(), "case ranges are not supported in device code");
          else if (Cs->getLHS()->EvaluateAsInt(ER, Ctx)) line(O, D + 1, "case " + intLit(ER.Val.getInt(), CT) + ":");
          Label = true;
          return Item(Cs->getSubStmt());
        }
        if (auto *Df = dyn_cast<DefaultStmt>(X)) {
          line(O, D + 1, "default:");
          Label = true;
          return Item(Df->getSubStmt());
        }
        if (isa<NullStmt>(X)) return;
        size_t N = O.size();
        stmt(X, D + 2, O);
        if (O.size() > N) Label = false;
      };
      if (auto *CS = dyn_cast<CompoundStmt>(Sw->getBody()))
        for (auto *X : CS->body()) Item(X);
      else
        Item(Sw->getBody());
      if (Label) line(O, D + 2, "break;");
      line(O, D, "}");
      return;
    }
    if (isa<SwitchStmt>(S)) {
      err(S->getBeginLoc(), "switch is not available in GLSL ES 1.00 (use if and else)");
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
      err(L, "__workgroup__ variables are not available (OpenGL ES 2.0 has no compute shaders)");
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
      // A pointer to const: a copy of what it points to.
      QualType E = T->getPointeeType();
      if (!E.isConstQualified() || !VD->getInit()) {
        err(L, "local pointers in GLSL ES 1.00 point to const and are initialized where declared (they copy what "
               "they point to)");
        return;
      }
      if (changes(CurFn ? CurFn->getBody() : nullptr, VD)) {
        err(L, "local pointers can't be changed (GLSL ES 1.00 has no pointers)");
        return;
      }
      std::string V = target(VD->getInit(), L);
      flushPre(O, D);
      line(O, D, decl(E.getUnqualifiedType(), N, L) + " = " + V + ";");
      Ptrs[VD] = {PkValue, N, true};
      return;
    }
    const Expr *I = VD->getInit();
    if (I && !isa<InitListExpr>(skipParens(I)) && !T->isArrayType()) {
      std::string V = expr(I);
      flushPre(O, D);
      line(O, D, decl(T, N, L) + " = " + V + ";");
      return;
    }
    if (!I && !T->isArrayType() && !hasArrayField(T)) { // (zeroed, as on the other backends)
      line(O, D, decl(T, N, L) + " = " + zero(T, L) + ";");
      return;
    }
    line(O, D, decl(T, N, L) + ";");
    if (I) assignInit(N, I, T, L);
    flushPre(O, D);
  }
  bool hasArrayField(QualType T) {
    auto *RT = T.getCanonicalType()->getAs<RecordType>();
    if (!RT || vecInfo(RT->getDecl()) || !RT->getDecl()->getDefinition()) return false;
    for (FieldDecl *F : RT->getDecl()->getDefinition()->fields())
      if (F->getType()->isArrayType() || hasArrayField(F->getType())) return true;
    return false;
  }

  static bool endsInReturn(const Stmt *S) {
    if (auto *CS = dyn_cast_or_null<CompoundStmt>(S)) return CS->size() && isa<ReturnStmt>(CS->body_back());
    return false;
  }
  void beginFn(const FunctionDecl *FD) {
    CurFn = FD;
    CurDeps.clear();
    CurFlags = 0;
    Names.clear();
    Pre.clear();
    TmpN = 0;
    CurErr.clear();
    LoopVars.clear();
    Ptrs.clear();
    Uses.clear();
  }
  static std::string join(const Lines &L) {
    std::string O;
    for (auto &S : L) O += S + "\n";
    return O;
  }

  // ---- device functions
  void function(const Job &J) {
    const FunctionDecl *FD = J.Def;
    beginFn(FD);
    InFn = true;
    std::string Name = J.Name, Params;
    for (unsigned PI = 0; PI < FD->getNumParams(); ++PI) {
      const ParmVarDecl *P = FD->getParamDecl(PI);
      QualType T = P->getType();
      std::string PN = name(P), PD;
      bool Sp = false;
      for (auto &[i, I] : J.Sp)
        if (i == PI) Ptrs[P] = I, Sp = true;
      if (Sp) continue; // (read as the shader reads it)
      if (isHandleType(T)) {
        if (std::string X = foreignHandle(P, Bk); !X.empty()) err(P->getLocation(), X);
        std::string ST = samplerType(P);
        if (ST == "-" || ST.empty()) continue; // samplers: their state is on the texture
        PD = ST + " " + PN;
      } else if (T->isPointerType()) {
        QualType E = T->getPointeeType();
        bool Const = E.isConstQualified();
        if (E->isVoidType() || E->isPointerType()) {
          err(P->getLocation(), "this pointer parameter has no GLSL ES 1.00 form");
          continue;
        }
        PD = std::string(Const ? "" : "inout ") + decl(E.getUnqualifiedType(), PN, P->getLocation());
        Ptrs[P] = {PkValue, PN, Const};
      } else
        PD = decl(T, PN, P->getLocation());
      Params += (Params.empty() ? "" : ", ") + PD;
    }
    QualType RQ = FD->getReturnType();
    if (RQ->isArrayType() || RQ->isPointerType())
      err(FD->getLocation(), "device functions return values (GLSL ES 1.00 has no pointers)");
    std::string RT = type(RQ, FD->getLocation());
    Lines B;
    if (auto *CS = dyn_cast_or_null<CompoundStmt>(FD->getBody()))
      for (auto *S : CS->body()) stmt(S, 1, B);
    std::string Tail;
    if (RT != "void" && !endsInReturn(FD->getBody())) Tail = "  return " + zero(RQ, FD->getLocation()) + ";\n";
    std::string Head = RT + " " + Name + "(" + Params + ")";
    Unit &U = Units["f:" + Name];
    U.Proto = Head + ";\n";
    U.Text = Head + " {\n" + join(B) + Tail + "}\n";
    // A hook point's function: in a slot the runtime replaces with the
    // hook's code (see "hooks" in koi.h).
    if (isHookPoint(FD)) U.Text = "/*koi-hook " + FD->getName().str() + " " + Name + "{*/\n" + U.Text + "/*}koi-hook*/\n";
    CurDeps.erase("f:" + Name);
    U.Deps = CurDeps;
    U.Flags = CurFlags;
    U.Err = CurErr;
    U.Order = NextOrder++;
    InFn = false;
  }
  void drain() {
    while (!Queue.empty()) {
      Job J = Queue.front();
      Queue.erase(Queue.begin());
      function(J);
    }
  }

  // ---- helpers (h:)
  std::string helper(const std::string &N, unsigned Stg) {
    auto ints = [](const char *Name, const char *Body1, const char *BodyV) {
      // Body1 for int, BodyV for ivecN ($T the type, $F its float type)
      std::string R;
      for (int n = 1; n <= 4; ++n) {
        std::string T = n == 1 ? "int" : "ivec" + std::to_string(n), F = n == 1 ? "float" : "vec" + std::to_string(n);
        std::string B = n == 1 ? Body1 : BodyV, O;
        for (size_t i = 0; i < B.size(); ++i)
          if (B[i] == '$' && i + 1 < B.size() && (B[i + 1] == 'T' || B[i + 1] == 'F')) O += B[i + 1] == 'T' ? T : F, ++i;
          else O += B[i];
        R += std::string(n == 1 || std::string(Name) != "dot" ? T : "int") + " koi_i" + Name + O + "\n";
      }
      return R;
    };
    if (N == "koi_imod") return "int koi_imod(int a, int b) { return a - (a / b) * b; }\n";
    if (N == "koi_imin") return ints("min", "(int a, int b) { return a < b ? a : b; }", "($T a, $T b) { return $T(min($F(a), $F(b))); }");
    if (N == "koi_imax") return ints("max", "(int a, int b) { return a > b ? a : b; }", "($T a, $T b) { return $T(max($F(a), $F(b))); }");
    if (N == "koi_iclamp")
      return ints("clamp", "(int a, int b, int c) { return a < b ? b : a > c ? c : a; }",
                  "($T a, $T b, $T c) { return $T(clamp($F(a), $F(b), $F(c))); }");
    if (N == "koi_iabs") return ints("abs", "(int a) { return a < 0 ? -a : a; }", "($T a) { return $T(abs($F(a))); }");
    if (N == "koi_isign") return ints("sign", "(int a) { return a < 0 ? -1 : a > 0 ? 1 : 0; }", "($T a) { return $T(sign($F(a))); }");
    if (N == "koi_idot") return ints("dot", "(int a, int b) { return a * b; }", "($T a, $T b) { return int(dot($F(a), $F(b))); }");
    auto floats = [](const std::string &Proto, const std::string &Body) {
      // Proto: "float koi_x(float a)" with $T: one per float type
      std::string R;
      for (int n = 1; n <= 4; ++n) {
        std::string T = n == 1 ? "float" : "vec" + std::to_string(n), S = Proto + " " + Body, O;
        for (size_t i = 0; i < S.size(); ++i)
          if (S[i] == '$' && i + 1 < S.size() && S[i + 1] == 'T') O += T, ++i;
          else O += S[i];
        R += O + "\n";
      }
      return R;
    };
    if (N == "koi_trunc") return floats("$T koi_trunc($T x)", "{ return sign(x) * floor(abs(x)); }");
    if (N == "koi_roundf") return floats("$T koi_roundf($T x)", "{ return sign(x) * floor(abs(x) + 0.5); }");
    if (N == "koi_rint") // to nearest, ties to even
      return floats("$T koi_rint($T x)", "{ $T f = floor(x), d = x - f; return f + step(0.5, d) - step(0.5, d) * "
                                         "step(d, 0.5) * (1.0 - step(0.5, abs(mod(f, 2.0)))); }");
    if (N == "koi_fmod") return floats("$T koi_fmod($T x, $T y)", "{ return x - y * sign(x / y) * floor(abs(x / y)); }");
    if (N == "koi_sinh") return floats("$T koi_sinh($T x)", "{ return (exp(x) - exp(-x)) * 0.5; }");
    if (N == "koi_cosh") return floats("$T koi_cosh($T x)", "{ return (exp(x) + exp(-x)) * 0.5; }");
    if (N == "koi_tanh") return floats("$T koi_tanh($T x)", "{ $T e = exp(-2.0 * abs(x)); return sign(x) * (1.0 - e) / (1.0 + e); }");
    if (N == "koi_asinh") return floats("$T koi_asinh($T x)", "{ return sign(x) * log(abs(x) + sqrt(x * x + 1.0)); }");
    if (N == "koi_acosh") return floats("$T koi_acosh($T x)", "{ return log(x + sqrt(x * x - 1.0)); }");
    if (N == "koi_atanh") return floats("$T koi_atanh($T x)", "{ return 0.5 * log((1.0 + x) / (1.0 - x)); }");
    if (N == "koi_copysign") return floats("$T koi_copysign($T x, $T y)", "{ return abs(x) * (step(0.0, y) * 2.0 - 1.0); }");
    if (N == "koi_fdim") return floats("$T koi_fdim($T x, $T y)", "{ return max(x - y, 0.0); }");
    if (N == "koi_fma") return floats("$T koi_fma($T a, $T b, $T c)", "{ return a * b + c; }");
    if (N == "koi_log10") return floats("$T koi_log10($T x)", "{ return log2(x) * 0.30102999566; }");
    if (N == "koi_transpose")
      return "mat2 koi_transpose(mat2 m) { return mat2(m[0][0], m[1][0], m[0][1], m[1][1]); }\n"
             "mat3 koi_transpose(mat3 m) { return mat3(m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1], m[0][2], "
             "m[1][2], m[2][2]); }\n"
             "mat4 koi_transpose(mat4 m) { return mat4(m[0][0], m[1][0], m[2][0], m[3][0], m[0][1], m[1][1], m[2][1], "
             "m[3][1], m[0][2], m[1][2], m[2][2], m[3][2], m[0][3], m[1][3], m[2][3], m[3][3]); }\n";
    if (N == "koi_select") {
      std::string R;
      std::vector<std::string> Ts = {"float", "vec2", "vec3", "vec4", "int", "ivec2", "ivec3", "ivec4", "bool"},
                               Ps = {"vec", "ivec"};
      if (Es3) Ts.insert(Ts.end(), {"uint", "uvec2", "uvec3", "uvec4"}), Ps.push_back("uvec");
      for (auto &T : Ts) R += T + " koi_select(" + T + " f, " + T + " t, bool c) { return c ? t : f; }\n";
      for (int n = 2; n <= 4; ++n)
        for (auto &P : Ps) {
          std::string T = P + std::to_string(n), B = "bvec" + std::to_string(n), E;
          for (int i = 0; i < n; ++i) E += std::string(i ? ", " : "") + "c." + "xyzw"[i] + " ? t." + "xyzw"[i] + " : f." + "xyzw"[i];
          R += T + " koi_select(" + T + " f, " + T + " t, " + B + " c) { return " + T + "(" + E + "); }\n";
        }
      return R;
    }
    if (N == "koi_fragcoord")
      return "uniform vec2 koi_fcy;\nvec4 koi_fragcoord() { return vec4(gl_FragCoord.x, koi_fcy.x * gl_FragCoord.y + "
             "koi_fcy.y, gl_FragCoord.z, gl_FragCoord.w); }\n";
    if (N == "koi_pack330") // GLSL ES 3.00's 2x16 packs, for GLSL 3.30 without ARB_shading_language_packing
      return "#if !defined(GL_ES) && !defined(KOI__GL_PACKING)\n"
             "uint koi_f2h(float f) {\n"
             "  uint u = floatBitsToUint(f), s = (u >> 16) & 0x8000u, e = (u >> 23) & 255u, m = u & 0x7fffffu;\n"
             "  if (e == 255u) return s | 0x7c00u | (m != 0u ? 0x200u : 0u);\n"
             "  int x = int(e) - 112;\n"
             "  if (x >= 31) return s | 0x7c00u;\n"
             "  if (x <= 0) {\n"
             "    if (x < -10) return s;\n"
             "    m |= 0x800000u;\n"
             "    uint sh = uint(14 - x), r = m >> sh, rem = m & ((1u << sh) - 1u), hf = 1u << (sh - 1u);\n"
             "    if (rem > hf || (rem == hf && (r & 1u) != 0u)) r += 1u;\n"
             "    return s | r;\n"
             "  }\n"
             "  uint r = (uint(x) << 10) | (m >> 13), rem = m & 0x1fffu;\n"
             "  if (rem > 0x1000u || (rem == 0x1000u && (r & 1u) != 0u)) r += 1u;\n"
             "  return s | r;\n"
             "}\n"
             "float koi_h2f(uint h) {\n"
             "  uint s = (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;\n"
             "  if (e == 0u) return (s != 0u ? -1.0 : 1.0) * float(m) * 5.9604644775390625e-8;\n"
             "  if (e == 31u) return uintBitsToFloat(s | 0x7f800000u | (m << 13));\n"
             "  return uintBitsToFloat(s | ((e + 112u) << 23) | (m << 13));\n"
             "}\n"
             "uint packHalf2x16(vec2 v) { return koi_f2h(v.x) | (koi_f2h(v.y) << 16); }\n"
             "vec2 unpackHalf2x16(uint p) { return vec2(koi_h2f(p & 0xffffu), koi_h2f(p >> 16)); }\n"
             "uint packUnorm2x16(vec2 v) {\n  uvec2 u = uvec2(roundEven(clamp(v, 0.0, 1.0) * 65535.0));\n"
             "  return u.x | (u.y << 16);\n}\n"
             "vec2 unpackUnorm2x16(uint p) { return vec2(uvec2(p & 0xffffu, p >> 16)) / 65535.0; }\n"
             "uint packSnorm2x16(vec2 v) {\n  uvec2 u = uvec2(ivec2(roundEven(clamp(v, -1.0, 1.0) * 32767.0))) & 0xffffu;\n"
             "  return u.x | (u.y << 16);\n}\n"
             "vec2 unpackSnorm2x16(uint p) { return clamp(vec2(ivec2(uvec2(p << 16, p)) >> 16) / 32767.0, -1.0, 1.0); }\n"
             "#endif\n";
    if (N == "koi_unpack4x8unorm") return "vec4 koi_unpack4x8unorm(uint p) { return vec4(uvec4(p, p >> 8, p >> 16, p >> 24) & 255u) / 255.0; }\n";
    if (N == "koi_pack4x8unorm")
      return "uint koi_pack4x8unorm(vec4 v) {\n  uvec4 u = uvec4(floor(0.5 + clamp(v, 0.0, 1.0) * 255.0));\n"
             "  return u.x | (u.y << 8) | (u.z << 16) | (u.w << 24);\n}\n";
    if (N == "koi_unpack4x8snorm")
      return "vec4 koi_unpack4x8snorm(uint p) {\n  ivec4 i = ivec4(uvec4(p << 24, p << 16, p << 8, p)) >> 24;\n"
             "  return max(vec4(i) / 127.0, -1.0);\n}\n";
    if (N == "koi_pack4x8snorm")
      return "uint koi_pack4x8snorm(vec4 v) {\n  uvec4 u = uvec4(ivec4(floor(0.5 + clamp(v, -1.0, 1.0) * 127.0))) & 255u;\n"
             "  return u.x | (u.y << 8) | (u.z << 16) | (u.w << 24);\n}\n";
    if (N == "koi_unpack1010102")
      return "vec4 koi_unpack1010102(uint p) {\n  return vec4(uvec4(p & 1023u, (p >> 10) & 1023u, (p >> 20) & 1023u, "
             "p >> 30)) / vec4(1023.0, 1023.0, 1023.0, 3.0);\n}\n";
    if (N == "koi_pack1010102")
      return "uint koi_pack1010102(vec4 v) {\n  uvec4 u = uvec4(roundEven(clamp(v, 0.0, 1.0) * vec4(1023.0, 1023.0, "
             "1023.0, 3.0)));\n  return u.x | (u.y << 10) | (u.z << 20) | (u.w << 30);\n}\n";
    if (N == "koi_dt" && Es3) // texel i (of 32-bit words) of a data texture sz.x wide
      return "uvec4 koi_dt(highp usampler2D t, vec2 sz, int i) {\n  int w = int(sz.x), y = i / w;\n"
             "  return texelFetch(t, ivec2(i - y * w, y), 0);\n}\n";
    if (N == "koi_dt") // texel i of a data texture of size sz
      return std::string("vec4 koi_dt(sampler2D t, vec2 sz, float i) {\n  float y = floor((i + 0.5) / sz.x);\n"
                         "  return ") +
             (Stg == StageVertex ? "texture2DLod(t, (vec2(i - y * sz.x, y) + 0.5) / sz, 0.0)"
                                 : "texture2D(t, (vec2(i - y * sz.x, y) + 0.5) / sz)") +
             ";\n}\n";
    return "";
  }

  // ---- shader parameters
  // The leaves of a value of type T: what the runtime sets, uniform by uniform.
  struct Leaf {
    std::string Path, Type; // f, v2..v4, i, i2..i4, b, m2..m4
    uint64_t Off = 0;
    unsigned ColStride = 0;
  };
  bool leaves(QualType QT, const std::string &Path, uint64_t Off, std::vector<Leaf> &L, SourceLocation Loc) {
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    if (T->isEnumeralType()) T = Ctx.IntTy;
    if (auto *BT = T->getAs<BuiltinType>()) {
      std::string K = BT->isFloatingPoint() && Ctx.getTypeSize(T) == 32 ? "f"
                      : BT->getKind() == BuiltinType::Bool ? "b"
                      : BT->isInteger() && Ctx.getTypeSize(T) == 32 ? (Es3 && BT->isUnsignedInteger() ? "u" : "i")
                                                                    : "";
      if (K.empty()) {
        type(T, Loc);
        return false;
      }
      L.push_back({Path, K, Off, 0});
      return true;
    }
    if (auto *RT = T->getAs<RecordType>()) {
      std::string V = vecName(RT->getDecl());
      if (!V.empty()) {
        Leaf X{Path, "", Off, 0};
        if (V[0] == 'm') {
          QualType Col = RT->getDecl()->field_begin()->getType()->getAsArrayTypeUnsafe()->getElementType();
          X.ColStride = (unsigned)sizeOf(Col);
          X.Type = "m" + V.substr(3);
        } else if (V == "uint")
          X.Type = "u"; // (a packed format: one word)
        else
          X.Type = (V[0] == 'i' ? "i" : V[0] == 'u' ? "u" : "v") + V.substr(V.size() - 1);
        L.push_back(X);
        return true;
      }
      const RecordDecl *Def = RT->getDecl()->getDefinition();
      if (!Def || vecInfo(RT->getDecl())) {
        type(T, Loc);
        return false;
      }
      type(T, Loc);
      const ASTRecordLayout &RL = Ctx.getASTRecordLayout(Def);
      unsigned I = 0;
      bool Ok = true;
      for (FieldDecl *F : Def->fields())
        Ok &= leaves(F->getType(), Path + "." + ident("m_" + F->getName().str()), Off + RL.getFieldOffset(I++) / 8, L,
                     F->getLocation());
      return Ok;
    }
    if (auto *AT = dyn_cast<ConstantArrayType>(T.getTypePtr())) {
      uint64_t ES = sizeOf(AT->getElementType()), N = AT->getSize().getZExtValue();
      bool Ok = true;
      for (uint64_t i = 0; i < N && Ok; ++i)
        Ok &= leaves(AT->getElementType(), Path + "[" + std::to_string(i) + "]", Off + i * ES, L, Loc);
      return Ok;
    }
    type(T, Loc);
    return false;
  }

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
  void attach(const FunctionDecl *FD, const KernelCode &KC, KernelInfo *Desc) {
    for (auto &E : Out.Kernels)
      if (E.Name == FD->getName()) {
        (Es3 ? E.Gles3 : E.Gles) = KC;
        (Es3 ? E.HasGles3 : E.HasGles) = true;
        return;
      }
    if (!Desc) return;
    (Es3 ? Desc->Gles3 : Desc->Gles) = KC;
    (Es3 ? Desc->HasGles3 : Desc->HasGles) = true;
    Out.Kernels.push_back(*Desc);
  }

  // Shader inputs and outputs: one varying (or fragment output) per field.
  struct IoVar {
    const FieldDecl *F = nullptr; // null: the whole value
    QualType T;
    std::string Type;
    int Loc = -1;         // -1: a built-in
    std::string Builtin;  // position, depth
    std::string Qual;     // GLSL ES 3.00: "flat ", "centroid "
  };
  std::vector<IoVar> ioVars(QualType T, bool FragOut, SourceLocation L) {
    std::vector<IoVar> R;
    auto *RT = T.getCanonicalType()->getAs<RecordType>();
    bool Whole = !RT || vecInfo(RT->getDecl()) || T->isRealFloatingType();
    if (Whole) {
      if (T->isVoidType()) return R;
      IoVar V;
      V.T = T;
      V.Type = type(T, L);
      if (FragOut) V.Loc = 0;
      else if (V.Type == "vec4") V.Builtin = "position";
      else err(L, "shader inputs and outputs must be koi_f32_4 or structs");
      R.push_back(V);
      return R;
    }
    int Loc = 0;
    for (FieldDecl *F : RT->getDecl()->fields()) {
      IoVar V;
      V.F = F;
      V.T = F->getType();
      V.Type = type(F->getType(), F->getLocation());
      if (FragOut) {
        if (hasOwnAnnotation(F, NFragDepth)) V.Builtin = "depth";
        else if (hasOwnAnnotation(F, NSampleMask)) err(F->getLocation(), "__sample_mask__ is not available on OpenGL ES 2.0");
        else V.Loc = Loc++;
      } else if (hasOwnAnnotation(F, NPosition)) {
        V.Builtin = "position";
      } else {
        V.Loc = Loc++;
        bool Fl = V.Type == "float" || V.Type.compare(0, 3, "vec") == 0 || V.Type.compare(0, 3, "mat") == 0;
        if (Es3) {
          bool In = V.Type == "int" || V.Type == "uint" || V.Type.compare(0, 4, "ivec") == 0 ||
                    V.Type.compare(0, 4, "uvec") == 0;
          if (!Fl && !In) err(F->getLocation(), "varyings are numbers, vectors and float matrices on OpenGL ES 3.0");
          if (hasOwnAnnotation(F, NFlat)) V.Qual = "flat ";
          else if (In) err(F->getLocation(), "integer varyings are __flat__");
          else if (hasOwnAnnotation(F, NCentroid)) V.Qual = "centroid ";
          if (hasOwnAnnotation(F, NLinear) || hasOwnAnnotation(F, NSample))
            err(F->getLocation(), "linear and per-sample interpolation are not available on OpenGL ES 3.0");
        } else {
          if (!Fl) err(F->getLocation(), "varyings are floats, float vectors and matrices on OpenGL ES 2.0");
          if (hasOwnAnnotation(F, NFlat) || hasOwnAnnotation(F, NLinear) || hasOwnAnnotation(F, NCentroid) ||
              hasOwnAnnotation(F, NSample))
            err(F->getLocation(), "interpolation qualifiers are not available on OpenGL ES 2.0 (varyings are "
                                  "perspective-correct)");
        }
      }
      R.push_back(V);
    }
    return R;
  }

  // ---- shaders
  void entry(const FunctionDecl *FD, unsigned Stg) {
    if (hasAnnotation(FD, NWgslFile))
      return unsupported(FD, "kernels with a koiw_wgsl_file body are WebGPU-only: declare them under #ifdef "
                             "__KOI_BACKEND_WEBGPU__");
    if (Stg != StageVertex && Stg != StageFragment) {
      const char *SN = Stg == StageGeometry ? "geometry shaders are Vulkan's"
                       : Stg == StageTessControl || Stg == StageTessEval ? "tessellation shaders are Vulkan's"
                       : Stg == StageTile ? "tile shaders are Metal's"
                                          : "OpenGL ES 2.0 has vertex and fragment shaders only";
      return unsupported(FD, SN);
    }
    if (Stg == StageFragment && FD->getNumParams() > 1 && hasOwnAnnotation(FD->getParamDecl(1), NPixelLocal))
      return unsupported(FD, "pixel-local storage (__pixel_local__) is not available on OpenGL ES 2.0 (see "
                             "koi_limits.pixel_local)");
    beginFn(FD);
    Stage = Stg;
    const bool Vert = Stg == StageVertex;
    const std::string Pfx = Vert ? "kv_" : "kf_";
    KernelInfo K;
    K.Name = FD->getName().str();
    K.Stage = Stg;
    K.FD = FD;
    K.Only = entryBackends(FD);
    K.Loc = FD->getLocation();
    KernelCode KC;
    std::string Globals, Init, Recs, Fetch, MainPre;
    std::set<std::string> ParamDeps;
    unsigned First = 0, NHandle = 0, NSlot = 0, NLoc = 0, NPtr = 0;
    uint64_t ArgsEnd = 0, MaxA = 4;
    // Parameters: first how the body uses its pointers (Probing), then the bindings.
    std::vector<const ParmVarDecl *> PtrParams;
    First = !Vert && FD->getNumParams() > 0 ? 1 : 0;
    for (unsigned i = First; i < FD->getNumParams(); ++i) {
      const ParmVarDecl *P = FD->getParamDecl(i);
      if (P->getType()->isPointerType() && !hasOwnAnnotation(P, NVertex) && !hasOwnAnnotation(P, NInstance)) {
        Ptrs[P] = {PkProbe, "", P->getType()->getPointeeType().isConstQualified()};
        PtrParams.push_back(P);
      } else if (P->getType()->isPointerType())
        Ptrs[P] = {PkAttr, "", true};
    }
    {
      Probing = true;
      Lines Scratch;
      if (auto *CS = dyn_cast_or_null<CompoundStmt>(FD->getBody()))
        for (auto *S : CS->body()) stmt(S, 1, Scratch);
      Probing = false;
      Pre.clear();
      TmpN = 0;
      CurDeps.clear();
      CurFlags = 0;
      LoopVars.clear();
    }
    // the fragment shader's input: the vertex shader's output, field by field
    if (!Vert && FD->getNumParams() > 0) {
      const ParmVarDecl *P = FD->getParamDecl(0);
      First = 1;
      QualType T = P->getType();
      std::string PN = name(P);
      K.InputCType = cType(T);
      K.IoType = type(T, P->getLocation());
      Globals += decl(T, PN, P->getLocation()) + ";\n";
      for (auto &X : ioVars(T, false, P->getLocation())) {
        std::string Dst = X.F ? member(PN, T, X.F) : PN;
        if (!X.Builtin.empty()) {
          dep("h:koi_fragcoord");
          CurFlags |= GFragCoord;
          MainPre += "  " + Dst + " = koi_fragcoord();\n";
          continue;
        }
        std::string N = "koi_v" + std::to_string(X.Loc);
        Globals += (Es3 ? X.Qual + "in " : std::string("varying ")) + X.Type + " " + N + ";\n";
        MainPre += "  " + Dst + " = " + N + ";\n";
      }
    }
    // which sampler each texture is used with (index of the parameter)
    std::map<unsigned, int> Pairs = pairs(FD);
    std::map<const ParmVarDecl *, unsigned> HandleIdx;
    unsigned PIdx = 0; // index in K.Params
    for (unsigned i = First; i < FD->getNumParams(); ++i, ++PIdx) {
      const ParmVarDecl *P = FD->getParamDecl(i);
      SourceLocation PL = P->getLocation();
      QualType T = P->getType();
      ParamInfo PI;
      PI.Name = P->getName().empty() ? "_" + std::to_string(i) : P->getName().str();
      std::string Idx = std::to_string(PIdx);
      if (hasOwnAnnotation(P, NVertex) || hasOwnAnnotation(P, NInstance)) {
        // A vertex attribute record: attributes, assembled into a global.
        if (!Vert || !T->isPointerType()) {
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
        std::string V = "koi_r" + std::to_string(PI.Offset);
        Globals += decl(E, V, PL) + ";\n";
        Ptrs[P] = {PkAttr, V, true};
        auto In = [&](const std::string &Ty) {
          std::string N = "ka_" + std::to_string(NLoc++);
          Globals += (Es3 ? "in " : "attribute ") + Ty + " " + N + ";\n";
          return N;
        };
        auto addField = [&](QualType FT, const FieldDecl *F, uint64_t Off) {
          std::string Fmt, Dst = F ? member(V, E, F) : V;
          SourceLocation FL = F ? F->getLocation() : PL;
          std::string GT = type(FT, FL);
          if (F && hasOwnAnnotation(F, NVertexFormat, &Fmt)) {
            std::string RT = vertexFormatRead(Fmt);
            if (Es3 && !RT.empty() && Fmt.find("bgra") == std::string::npos) {
              PI.Attrs.push_back({Fmt, (unsigned)Off, NLoc});
              MainPre += "  " + Dst + " = " + In(RT == "u32" ? "uint" : RT == "i32" ? "int" : RT == "f32" ? "float" : translateTemplate("", RT)) + ";\n";
              return;
            }
            if (RT.empty() || RT.find("f32") == std::string::npos || Fmt.find("float16") != std::string::npos ||
                Fmt.find("10_10_10") != std::string::npos || Fmt.find("bgra") != std::string::npos) {
              err(FL, "vertex format '" + Fmt + "' is not available on OpenGL ES 2.0 (it has float32, unorm8, "
                      "snorm8, unorm16 and snorm16 formats)");
              return;
            }
            PI.Attrs.push_back({Fmt, (unsigned)Off, NLoc});
            MainPre += "  " + Dst + " = " + In(RT == "u32" ? "uint" : RT == "i32" ? "int" : RT == "f32" ? "float" : translateTemplate("", RT)) + ";\n";
            return;
          }
          static const std::map<std::string, std::string> Plain = {
              {"float", "float32"}, {"vec2", "float32x2"}, {"vec3", "float32x3"}, {"vec4", "float32x4"}},
                                                          Plain3 = {
              {"int", "sint32"},    {"ivec2", "sint32x2"}, {"ivec3", "sint32x3"}, {"ivec4", "sint32x4"},
              {"uint", "uint32"},   {"uvec2", "uint32x2"}, {"uvec3", "uint32x3"}, {"uvec4", "uint32x4"}};
          if (auto It = Plain3.find(GT); Es3 && It != Plain3.end()) {
            PI.Attrs.push_back({It->second, (unsigned)Off, NLoc});
            MainPre += "  " + Dst + " = " + In(GT) + ";\n";
            return;
          }
          if (auto It = Plain.find(GT); It != Plain.end()) {
            PI.Attrs.push_back({It->second, (unsigned)Off, NLoc});
            MainPre += "  " + Dst + " = " + In(GT) + ";\n";
            return;
          }
          if (GT == "mat2" || GT == "mat3" || GT == "mat4") {
            unsigned M = GT[3] - '0';
            auto *MR = FT.getCanonicalType()->getAs<RecordType>();
            unsigned Stride = (unsigned)sizeOf(MR->getDecl()->field_begin()->getType()->getAsArrayTypeUnsafe()->getElementType());
            std::string Cols;
            for (unsigned c = 0; c < M; ++c) {
              PI.Attrs.push_back({"float32x" + std::to_string(M), (unsigned)(Off + c * Stride), NLoc});
              Cols += (c ? ", " : "") + In("vec" + std::to_string(M));
            }
            MainPre += "  " + Dst + " = " + GT + "(" + Cols + ");\n";
            return;
          }
          err(FL, "type '" + FT.getAsString() + "' has no vertex format on OpenGL ES 2.0 (attributes are floats: "
                  "float, koi_f32_2/3/4, matrices, or koi_vertex_field(unorm8x4) and the like)");
        };
        auto *RT = E->getAs<RecordType>();
        if (RT && !vecInfo(RT->getDecl()) && !RT->getDecl()->getName().starts_with("koi_vertex_")) {
          const ASTRecordLayout &Lay = Ctx.getASTRecordLayout(RT->getDecl());
          unsigned FI = 0;
          for (FieldDecl *F : RT->getDecl()->fields()) addField(F->getType(), F, Lay.getFieldOffset(FI++) / 8);
        } else
          addField(E, nullptr, 0);
        if (PI.Kind == PInstance) Recs += "N\n";
        K.Params.push_back(PI);
        continue;
      }
      if (isHandleType(T)) {
        if (std::string X = foreignHandle(P, Bk); !X.empty()) err(PL, X);
        const HandleInfo *H = declHandle(P);
        std::string ST = samplerType(P);
        if (!H || !H->Kind) continue;
        PI.Kind = H->Kind;
        PI.CType = H->Api & (BkGles20 | BkGles30) ? "void *"
                                       : H->Kind == PSampler ? RawSamplerC : RawTextureC;
        PI.Offset = NHandle++;
        PI.Dim = H->Dim;
        PI.Sample = H->Sample;
        PI.Flags = H->Flags;
        HandleIdx[P] = PIdx;
        if (!ST.empty() && ST != "-") {
          std::string N = Pfx + "t" + Idx;
          Names[P] = N;
          Globals += "uniform " + ST + " " + N + ";\n";
          auto Pr = Pairs.find(i);
          int S = -1;
          if (Pr != Pairs.end() && Pr->second >= 0) S = Pr->second - (int)First; // (parameter index -> K.Params index)
          Recs += "T " + Idx + " " + std::to_string(S) + " " + texKind(ST) + " " + N + "\n";
        }
        K.Params.push_back(PI);
        continue;
      }
      bool Alloc = T->getAs<RecordType>() && T->getAs<RecordType>()->getDecl()->getName() == "koi_arena_allocator";
      if (Alloc) {
        err(PL, "arena allocators are not available on OpenGL ES 2.0 (shaders there can't write memory)");
        continue;
      }
      if (T->isPointerType()) {
        QualType E = T->getPointeeType();
        PI.Kind = PBuffer;
        if (E.isConstQualified()) PI.Flags |= PFConst;
        PI.CType = "void *";
        PI.Size = E->isIncompleteType() || E->isVoidType() ? 1 : (unsigned)sizeOf(E);
        PI.Align = E->isIncompleteType() || E->isVoidType() ? 1 : (unsigned)alignOf(E);
        PI.WgslType = "u32";
        PI.Offset = (unsigned)roundUp(4, ArgsEnd);
        ArgsEnd = PI.Offset + 4;
        ++NPtr;
        K.Params.push_back(PI);
        PtrUse U = Uses[P];
        if (U.Write) err(PL, "OpenGL ES 2.0 shaders can't write memory (only their outputs): '" + PI.Name + "' is written");
        if (E->isVoidType() || E->isIncompleteType()) {
          if (U.Max >= 0 || U.Dynamic) err(PL, "pointers to void are not available on OpenGL ES 2.0");
          Ptrs[P] = {PkUniform, "0", true};
          continue;
        }
        QualType EU = E.getUnqualifiedType();
        if (U.Max < 0 && !U.Dynamic) { // unused
          Ptrs[P] = {PkUniform, "0", true};
          continue;
        }
        if (!U.Dynamic) {
          // read at constant indices: uniforms
          std::string N = Pfx + "p" + Idx;
          std::vector<Leaf> Ls;
          if (U.Max == 0) {
            Globals += "uniform " + decl(EU, N, PL) + ";\n";
            leaves(EU, N, 0, Ls, PL);
            Ptrs[P] = {PkUniform, N, true};
          } else {
            Globals += "uniform " + decl(EU, N + "[" + std::to_string(U.Max + 1) + "]", PL) + ";\n";
            for (int64_t e = 0; e <= U.Max; ++e) leaves(EU, N + "[" + std::to_string(e) + "]", e * sizeOf(EU), Ls, PL);
            Ptrs[P] = {PkUniformArr, N, true};
          }
          for (auto &X : Ls)
            Recs += "U " + Idx + " " + std::to_string(X.Off) + " " + X.Type + " " + std::to_string(X.ColStride) + " " +
                    X.Path + "\n";
          continue;
        }
        // read at other indices: a data texture and its fetch function
        std::vector<Leaf> Ls;
        std::string N = Pfx + "d" + Idx, FN = "koi_fetch" + Idx;
        leaves(EU, "r", 0, Ls, PL);
        uint64_t S = sizeOf(EU), KT = (S + 15) / 16;
        // GLSL ES 3.00: elements of one or two words share texels (KT 0 in
        // the record: packed back to back), word c of the texel and on
        bool Packed = Es3 && (S == 4 || S == 8);
        std::string Body;
        std::set<uint64_t> Texels;
        for (auto &X : Ls) {
          if (Es3) { // 32-bit words: bit casts
            auto w = [&](uint64_t O) {
              Texels.insert(O / 16);
              if (Packed) return "t0[c + " + std::to_string(O / 4) + "]";
              return "t" + std::to_string(O / 16) + "." + "xyzw"[(O % 16) / 4];
            };
            char C = X.Type[0];
            unsigned NC = X.Type.size() == 1 ? 1 : X.Type[1] - '0';
            auto one = [&](uint64_t O) {
              return C == 'f' || C == 'v' || C == 'm' ? "uintBitsToFloat(" + w(O) + ")"
                     : C == 'i' ? "int(" + w(O) + ")" : C == 'b' ? "(" + w(O) + " != 0u)" : w(O);
            };
            std::string V;
            if (C == 'm') {
              for (unsigned c = 0; c < NC; ++c)
                for (unsigned r = 0; r < NC; ++r) V += std::string(c || r ? ", " : "") + one(X.Off + c * X.ColStride + 4 * r);
              V = "mat" + std::to_string(NC) + "(" + V + ")";
            } else {
              for (unsigned c = 0; c < NC; ++c) V += (c ? ", " : "") + one(X.Off + 4 * c);
              if (NC > 1) V = std::string(C == 'i' ? "ivec" : C == 'u' ? "uvec" : "vec") + std::to_string(NC) + "(" + V + ")";
            }
            Body += "  " + X.Path + " = " + V + ";\n";
            continue;
          }
          if (X.Type == "i" || X.Type[0] == 'i' || X.Type == "b") {
            err(PL, "'" + PI.Name + "' is indexed, so it is read from a float texture: its elements must be floats, "
                    "float vectors and matrices (OpenGL ES 2.0)");
            break;
          }
          unsigned NC = X.Type == "f" ? 1 : X.Type[0] == 'v' ? X.Type[1] - '0' : 0;
          auto comp = [&](uint64_t O) {
            Texels.insert(O / 16);
            return "t" + std::to_string(O / 16) + "." + "xyzw"[(O % 16) / 4];
          };
          std::string V;
          if (NC) {
            for (unsigned c = 0; c < NC; ++c) V += (c ? ", " : "") + comp(X.Off + 4 * c);
            if (NC > 1) V = "vec" + std::to_string(NC) + "(" + V + ")";
          } else {
            unsigned M = X.Type[1] - '0';
            for (unsigned c = 0; c < M; ++c)
              for (unsigned r = 0; r < M; ++r) V += std::string(c || r ? ", " : "") + comp(X.Off + c * X.ColStride + 4 * r);
            V = "mat" + std::to_string(M) + "(" + V + ")";
          }
          Body += "  " + X.Path + " = " + V + ";\n";
        }
        std::string TL;
        for (uint64_t t : Texels)
          TL += Es3 ? "  uvec4 t" + std::to_string(t) + " = koi_dt(" + N + ", " + N + "_size, b + " + std::to_string(t) + ");\n"
                    : "  vec4 t" + std::to_string(t) + " = koi_dt(" + N + ", " + N + "_size, b + " + std::to_string(t) + ".0);\n";
        dep("h:koi_dt");
        Globals += std::string(Es3 ? "uniform highp usampler2D " : "uniform sampler2D ") + N + ";\nuniform vec2 " + N + "_size;\n";
        std::string B0 = Packed ? "  int b = i / " + std::to_string(16 / S) + ", c = (i - b * " + std::to_string(16 / S) +
                                      ") * " + std::to_string(S / 4) + ";\n"
                         : Es3 ? "  int b = i * " + std::to_string(KT) + ";\n"
                               : "  float b = float(i) * " + std::to_string(KT) + ".0;\n";
        Fetch += type(EU, PL) + " " + FN + "(int i) {\n" + B0 + TL + "  " + decl(EU, "r", PL) + ";\n" + Body +
                 "  return r;\n}\n";
        Recs += "D " + Idx + " " + std::to_string(S) + " " + std::to_string(Packed ? 0 : KT) + " " + N + "\n";
        Ptrs[P] = {PkData, FN, true};
        continue;
      }
      // by value: a uniform (copied into a global if the body changes it)
      uint64_t CA = alignOf(T), CS = sizeOf(T);
      PI.Kind = PScalar;
      PI.CType = cType(T);
      PI.Size = (unsigned)CS;
      PI.Align = (unsigned)CA;
      PI.WgslType = type(T, PL);
      PI.Offset = (unsigned)roundUp(CA, ArgsEnd);
      ArgsEnd = PI.Offset + CS;
      MaxA = std::max<uint64_t>(MaxA, CA);
      K.Params.push_back(PI);
      std::string N = Pfx + "p" + Idx;
      Globals += "uniform " + decl(T, N, PL) + ";\n";
      std::vector<Leaf> Ls;
      leaves(T, N, 0, Ls, PL);
      for (auto &X : Ls)
        Recs += "U " + Idx + " " + std::to_string(X.Off) + " " + X.Type + " " + std::to_string(X.ColStride) + " " +
                X.Path + "\n";
      if (changes(FD->getBody(), P)) {
        std::string PN = name(P);
        Globals += decl(T, PN, PL) + ";\n";
        MainPre += "  " + PN + " = " + N + ";\n";
      } else
        Names[P] = N;
    }
    // Hidden parameters for the hook points it reaches (hooks.cpp): a
    // uniform array per hook, a sampler2D per texture slot.
    {
      std::vector<ParamInfo> HP;
      hookParams(Out, FD, ArgsEnd, NHandle, HP, K.Hooks);
      size_t q = 0;
      for (size_t u = 0; u < K.Hooks.size(); ++u) {
        const HookPoint &H = Out.Hooks.at(K.Hooks[u].Point);
        std::string US = std::to_string(u);
        if (H.UBytes) {
          std::string N = Pfx + "hu" + US, Idx = std::to_string(PIdx++);
          Globals += "uniform vec4 " + N + "[" + std::to_string(H.UBytes / 16) + "];\n";
          for (unsigned i = 0; i < H.UBytes / 16; ++i)
            Recs += "U " + Idx + " " + std::to_string(16 * i) + " v4 0 " + N + "[" + std::to_string(i) + "]\n";
          MaxA = std::max<uint64_t>(MaxA, 16);
          K.Params.push_back(HP[q++]);
        }
        for (size_t sl = 0; sl < H.Slots.size(); ++sl) {
          std::string N = Pfx + "ht" + US + "_" + std::to_string(sl);
          unsigned TI = PIdx++, SI = PIdx++;
          Globals += "uniform sampler2D " + N + ";\n";
          Recs += "T " + std::to_string(TI) + " " + std::to_string(SI) + " 2 " + N + "\n";
          K.Params.push_back(HP[q++]);
          K.Params.push_back(HP[q++]);
        }
        // Buffer slots: data textures (read-only), and their words, which
        // hook code reads with koi_hkb<use>_l<slot>(i) (a word: a float on
        // GLSL ES 1.00), koi_hkb<use>_v<slot>(i) (words 4i.. as floats) and
        // koi_hkb<use>_n<slot>() (the words).
        if (!H.Buffers.empty()) {
          std::string LN = Pfx + "hn" + US, LIdx = std::to_string(PIdx + H.Buffers.size());
          for (size_t sl = 0; sl < H.Buffers.size(); ++sl) {
            std::string N = Pfx + "hb" + US + "_" + std::to_string(sl), Idx = std::to_string(PIdx++),
                        F = "koi_hkb" + US + "_", S = std::to_string(sl),
                        Len = LN + "[" + std::to_string(sl / 4) + "]." + "xyzw"[sl % 4];
            Globals += std::string(Es3 ? "uniform highp usampler2D " : "uniform sampler2D ") + N + ";\nuniform vec2 " + N +
                       "_size;\n";
            Recs += "D " + Idx + " 4 " + (Es3 ? "0" : "1") + " " + N + "\n";
            std::string L = F + "l" + S + "(4 * i";
            if (Es3) {
              Fetch += "uint " + F + "n" + S + "() { return uint(" + Len + "); }\n";
              Fetch += "uint " + F + "l" + S + "(int i) {\n  if (i < 0 || i >= " + Len + ") return 0u;\n  int b = i / 4;\n"
                       "  return koi_dt(" + N + ", " + N + "_size, b)[i - b * 4];\n}\n";
              Fetch += "vec4 " + F + "v" + S + "(int i) {\n  return uintBitsToFloat(uvec4(" + L + "), " + L + " + 1), " + L +
                       " + 2), " + L + " + 3)));\n}\n";
            } else {
              Fetch += "int " + F + "n" + S + "() { return " + Len + "; }\n";
              Fetch += "float " + F + "l" + S + "(int i) {\n  if (i < 0 || i >= " + Len + ") return 0.0;\n"
                       "  return koi_dt(" + N + ", " + N + "_size, float(i)).x;\n}\n";
              Fetch += "vec4 " + F + "v" + S + "(int i) {\n  return vec4(" + L + "), " + L + " + 1), " + L + " + 2), " + L +
                       " + 3));\n}\n";
            }
            dep("h:koi_dt");
            K.Params.push_back(HP[q++]);
          }
          Globals += "uniform ivec4 " + LN + "[2];\n";
          Recs += "U " + LIdx + " 0 i4 0 " + LN + "[0]\nU " + LIdx + " 16 i4 0 " + LN + "[1]\n";
          ++PIdx;
          MaxA = std::max<uint64_t>(MaxA, 16);
          K.Params.push_back(HP[q++]);
        }
      }
    }
    ParamDeps = CurDeps;
    unsigned ParamFlags = CurFlags;
    // the body
    Lines B;
    if (auto *CS = dyn_cast_or_null<CompoundStmt>(FD->getBody()))
      for (auto *S : CS->body()) stmt(S, 1, B);
    QualType RQ = FD->getReturnType();
    std::string RT = RQ->isVoidType() ? "void" : type(RQ, FD->getLocation());
    K.RetCType = RQ->isVoidType() ? "" : cType(RQ);
    std::string Tail;
    if (RT != "void" && !endsInReturn(FD->getBody())) Tail = "  return " + zero(RQ, FD->getLocation()) + ";\n";
    std::string EntryText = RT + " koi_entry() {\n" + join(B) + Tail + "}\n";
    std::string Writes;
    bool Derivs = false, DrawBuffers = false, FragDepth = false;
    if (Vert) {
      if (RT == "void") err(FD->getLocation(), "a vertex shader returns its output (koi_f32_4 or a struct with a "
                                               "__position__ field)");
      K.IoType = RT;
      bool Pos = false;
      for (auto &X : RT == "void" ? std::vector<IoVar>() : ioVars(RQ, false, FD->getLocation())) {
        std::string Src = X.F ? member("koi_r", RQ, X.F) : "koi_r";
        if (!X.Builtin.empty()) {
          if (Pos) continue;
          Pos = true;
          // WebGPU's clip space: z from 0 to w (GL's is -w to w), and y flipped when drawing to a texture
          Writes += "  gl_Position = " + Src + ";\n  gl_Position.y *= koi_flip;\n"
                    "  gl_Position.z = 2.0 * gl_Position.z - gl_Position.w;\n";
          continue;
        }
        std::string N = "koi_v" + std::to_string(X.Loc);
        Globals += (Es3 ? X.Qual + "out " : std::string("varying ")) + X.Type + " " + N + ";\n";
        Writes += "  " + N + " = " + Src + ";\n";
      }
      if (!Pos && RT != "void") err(FD->getLocation(), "a vertex shader's output is koi_f32_4 or a struct with a "
                                                       "__position__ field");
      Globals += "uniform float koi_flip;\n";
      Writes += "  gl_PointSize = 1.0;\n";
    } else {
      unsigned NC = 0;
      std::vector<std::pair<int, std::string>> Colors;
      for (auto &X : RT == "void" ? std::vector<IoVar>() : ioVars(RQ, true, FD->getLocation())) {
        std::string Src = X.F ? member("koi_r", RQ, X.F) : "koi_r";
        if (X.Builtin == "depth") {
          FragDepth = true;
          Writes += std::string(Es3 ? "  gl_FragDepth = " : "  gl_FragDepthEXT = ") + Src + ";\n";
          continue;
        }
        if (X.Builtin.empty() && X.Loc >= 0) {
          // (the 4 components of a color target, as on the other backends)
          std::string Pf = Es3 && (X.Type[0] == 'i' || X.Type[0] == 'u') ? X.Type.substr(0, 1) : "";
          std::string Z = Pf == "u" ? "0u" : Pf == "i" ? "0" : "0.0", One = Pf == "u" ? "1u" : Pf == "i" ? "1" : "1.0";
          std::string B4 = Pf + "vec", Sc = Pf == "u" ? "uint" : Pf == "i" ? "int" : "float";
          std::string V = X.Type == B4 + "4" ? Src : X.Type == B4 + "3" ? B4 + "4(" + Src + ", " + One + ")"
                          : X.Type == B4 + "2" ? B4 + "4(" + Src + ", " + Z + ", " + One + ")"
                          : X.Type == Sc ? B4 + "4(" + Src + ", " + Z + ", " + Z + ", " + One + ")" : "";
          if (Es3 && !V.empty()) {
            std::string O = "koi_o" + std::to_string(X.Loc);
            Globals += "layout(location = " + std::to_string(X.Loc) + ") out " + B4 + "4 " + O + ";\n";
            Writes += "  " + O + " = " + V + ";\n";
            ++NC;
            continue;
          }
          if (V.empty()) {
            err(X.F ? X.F->getLocation() : FD->getLocation(),
                Es3 ? "fragment outputs are numbers and vectors on OpenGL ES 3.0"
                    : "fragment outputs are floats and float vectors on OpenGL ES 2.0 (its color targets are "
                      "normalized or float)");
            continue;
          }
          Colors.push_back({X.Loc, V});
          ++NC;
        }
      }
      DrawBuffers = NC > 1;
      for (auto &[I, V] : Colors)
        Writes += DrawBuffers ? "  gl_FragData[" + std::to_string(I) + "] = " + V + ";\n" : "  gl_FragColor = " + V + ";\n";
      K.NTargets = NC;
    }
    std::set<std::string> BodyDeps = CurDeps;
    BodyDeps.insert(ParamDeps.begin(), ParamDeps.end());
    unsigned Flags = CurFlags | ParamFlags;
    std::string Err = CurErr;
    drain(); // (the device functions it calls)
    // the closure of its dependencies, in the order they were made (a unit's
    // dependencies are made before it, but for functions, which have
    // prototypes)
    std::set<std::string> All;
    std::function<void(const std::string &)> Visit = [&](const std::string &D) {
      if (!All.insert(D).second) return;
      auto It = Units.find(D);
      if (It == Units.end()) return;
      Flags |= It->second.Flags;
      if (Err.empty() && !It->second.Err.empty()) Err = It->second.Err;
      for (auto &X : It->second.Deps) Visit(X);
    };
    for (auto &D : BodyDeps) Visit(D);
    std::vector<std::pair<unsigned, std::string>> Ordered;
    std::string Helpers;
    for (auto &D : All) {
      if (D.compare(0, 2, "h:") == 0) Helpers += helper(D.substr(2), Stg);
      else if (Units.count(D)) Ordered.push_back({Units[D].Order, D});
    }
    std::sort(Ordered.begin(), Ordered.end());
    std::string Structs, Consts, Protos, Fns, ConstInit;
    for (auto &[O, D] : Ordered) {
      Unit &U = Units[D];
      if (D[0] == 's') Structs += U.Text;
      else if (D[0] == 'c') Consts += U.Text, ConstInit += U.Init;
      else if (D[0] == 'f') Protos += U.Proto, Fns += U.Text;
    }
    // stage checks
    std::string SavedErr = CurErr;
    CurErr = Err;
    if (Vert && (Flags & GFrag))
      err(FD->getLocation(), "this vertex shader uses fragment-only operations (derivatives, koi_discard, "
                             "koi_frag_coord, koi_front_facing or sample_bias)");
    if (!Vert && (Flags & GVert))
      err(FD->getLocation(), "this fragment shader uses vertex-only operations (koi_vertex_index, koi_instance_index "
                             "or sample_level)");
    Err = CurErr;
    CurErr = SavedErr;
    Derivs = Flags & GDeriv;
    if (Es3) { // (GLSL ES 3.00 has both; I is for OpenGL ES 2.0's attributes)
      if (Vert && (Flags & GVid)) Globals += "int koi_vid;\n", MainPre += "  koi_vid = gl_VertexID;\n";
      if (Vert && (Flags & GIid)) Globals += "int koi_iid;\n", MainPre += "  koi_iid = gl_InstanceID;\n", Recs += "N\n";
    } else {
      if (Vert && (Flags & GVid)) Globals += "attribute float koi_avid;\nint koi_vid;\n", MainPre += "  koi_vid = int(koi_avid);\n", Recs += "I vid\n";
      if (Vert && (Flags & GIid)) Globals += "attribute float koi_aiid;\nint koi_iid;\n", MainPre += "  koi_iid = int(koi_aiid);\n", Recs += "I iid\n", Recs += "N\n";
    }
    if (!Vert && (Flags & GFragCoord)) Recs += "F\n";
    // the source
    std::string Src;
    if (Es3) {
      // (the runtime swaps the first line for "#version 330 core" on desktop
      // OpenGL; there precision statements are accepted and ignored)
      Src = "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n"
            "precision highp samplerCube;\nprecision highp sampler3D;\nprecision highp sampler2DArray;\n"
            "precision highp isampler2D;\nprecision highp isamplerCube;\nprecision highp isampler3D;\n"
            "precision highp isampler2DArray;\nprecision highp usampler2D;\nprecision highp usamplerCube;\n"
            "precision highp usampler3D;\nprecision highp usampler2DArray;\n";
      if (DrawBuffers) Recs += "B\n";
    } else {
      Src = "#version 100\n";
      if (Derivs) Src += "#extension GL_OES_standard_derivatives : enable\n";
      if (DrawBuffers) Src += "#extension GL_EXT_draw_buffers : require\n", Recs += "B\n";
      if (FragDepth) Src += "#extension GL_EXT_frag_depth : require\n";
      Src += Vert ? "precision highp float;\nprecision highp int;\n"
                  : "#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\nprecision highp int;\n#else\n"
                    "precision mediump float;\nprecision mediump int;\n#endif\n";
    }
    Src += Structs + Helpers + Consts + Globals + Fetch + Protos + "\n" + Fns + EntryText + "void main() {\n" + ConstInit +
           MainPre;
    if (RT == "void") Src += "  koi_entry();\n";
    else Src += "  " + RT + " koi_r = koi_entry();\n" + Writes;
    Src += "}\n";
    KC.Body = Src;
    KC.Decls = Recs;
    KC.Flags = Flags & GDeriv ? 0 : 0;
    if (!Err.empty()) KC.Flags |= FlagBroken, KC.Body = Err;
    K.ArgsSize = ArgsEnd ? (unsigned)roundUp(16, roundUp(MaxA, ArgsEnd)) : 0;
    (void)NPtr;
    attach(FD, KC, &K);
  }

  // Which sampler parameter (index) each texture parameter of FD (index) is
  // sampled with, through the device functions it calls.
  std::map<unsigned, int> pairs(const FunctionDecl *FD) {
    std::map<unsigned, int> R;
    std::map<const ValueDecl *, unsigned> M;
    for (unsigned i = 0; i < FD->getNumParams(); ++i)
      if (isHandleType(FD->getParamDecl(i)->getType())) M[FD->getParamDecl(i)] = i;
    std::set<const FunctionDecl *> Stack;
    auto idx = [&](const Expr *E, const std::map<const ValueDecl *, unsigned> &Mp) -> int {
      auto *DR = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
      if (!DR) return -1;
      auto It = Mp.find(DR->getDecl());
      return It == Mp.end() ? -1 : (int)It->second;
    };
    std::function<void(const Stmt *, const std::map<const ValueDecl *, unsigned> &)> Walk =
        [&](const Stmt *S, const std::map<const ValueDecl *, unsigned> &Mp) {
          if (!S) return;
          if (auto *C = dyn_cast<CallExpr>(S))
            if (const FunctionDecl *F = C->getDirectCallee()) {
              StringRef N = F->getName();
              if (hasAnnotation(F, NIntrinsic) && N.contains("texture") && N.contains("_sample") && C->getNumArgs() >= 2) {
                int T = idx(C->getArg(0), Mp), Sm = idx(C->getArg(1), Mp);
                if (T >= 0) {
                  auto It = R.find(T);
                  if (It != R.end() && It->second != Sm)
                    err(C->getExprLoc(), "a texture is sampled with two samplers (on OpenGL ES 2.0 the sampler's "
                                         "state is the texture's)");
                  R[T] = Sm;
                }
              } else if (const FunctionDecl *Def = F->getDefinition(); Def && onDevice(kindOf(Def)) && !Stack.count(Def)) {
                std::map<const ValueDecl *, unsigned> Sub;
                for (unsigned i = 0; i < C->getNumArgs() && i < Def->getNumParams(); ++i)
                  if (int X = idx(C->getArg(i), Mp); X >= 0) Sub[Def->getParamDecl(i)] = X;
                if (!Sub.empty()) {
                  Stack.insert(Def);
                  Walk(Def->getBody(), Sub);
                  Stack.erase(Def);
                }
              }
            }
          for (const Stmt *Ch : S->children()) Walk(Ch, Mp);
        };
    Walk(FD->getBody(), M);
    return R;
  }

  // The C type of a by-value parameter in the launch stub (as the other emitters').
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
      case BuiltinType::Bool: return "_Bool";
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

// Runs the GLSL ES emitter over a translation unit (Consumer, emitter.cpp):
// GLSL ES 3.00 for OpenGL ES 3.0 and WebGL 2 (Es3), else GLSL ES 1.00 for
// OpenGL ES 2.0. Generic: generic shaders are compiled too, not just
// namespaced ones. Kernels have no GLSL ES form: on an OpenGL ES context
// they run on the CPU.
static void emitGles(ASTContext &Ctx, DiagnosticsEngine &Diags, TuOutput &T, bool Strict, bool Generic, bool Es3) {
  GlesEmitter Em(Ctx, Diags, T, Strict, Es3);
  for (Decl *D : Ctx.getTranslationUnitDecl()->decls()) {
    auto *FD = dyn_cast<FunctionDecl>(D);
    if (!FD) continue;
    unsigned M = entryBackends(FD);
    if (M ? !(M & Em.Bk) : !Generic) continue;
    Em.Strict = Strict || M;
    Kind K = kindOf(FD);
    if (!FD->doesThisDeclarationHaveABody() && hasOwnAnnotation(FD, NWgslFile)) {
      if (isShader(K))
        Em.unsupported(FD, "shaders with a koiw_wgsl_file body are WebGPU-only: declare them under #ifdef "
                           "__KOI_BACKEND_WEBGPU__");
      continue;
    }
    if (!FD->doesThisDeclarationHaveABody()) continue;
    if (K == KVertex) Em.entry(FD, StageVertex);
    else if (K == KFragment) Em.entry(FD, StageFragment);
    else if (K == KGeometry) Em.entry(FD, StageGeometry);
    else if (K == KTessControl) Em.entry(FD, StageTessControl);
    else if (K == KTessEval) Em.entry(FD, StageTessEval);
    else if (K == KTask) Em.entry(FD, StageTask);
    else if (K == KMesh) Em.entry(FD, StageMesh);
    else if (K == KTile) Em.entry(FD, StageTile);
  }
  Em.Strict = Strict;
  T.Backends |= Em.Bk;
}
void emitGles20(ASTContext &Ctx, DiagnosticsEngine &Diags, TuOutput &T, bool Strict, bool Generic) {
  emitGles(Ctx, Diags, T, Strict, Generic, false);
}
void emitGles30(ASTContext &Ctx, DiagnosticsEngine &Diags, TuOutput &T, bool Strict, bool Generic) {
  emitGles(Ctx, Diags, T, Strict, Generic, true);
}

} // namespace koi
