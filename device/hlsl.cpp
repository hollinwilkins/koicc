// hlsl.cpp - the C -> HLSL translation, for Direct3D 12 (M31).
//
// HLSL at shader model 6.6 has no pointers, but it has the descriptor heap
// as an array (ResourceDescriptorHeap). Koi gives every allocation a raw
// buffer view in its shader-visible heap and a 4 GiB slot of host addresses
// (koi.h, "Direct3D 12"), so a pointer to global memory is a 64-bit address
// whose high word names the view and whose low word is the byte offset in
// it. Memory is read and written through the view:
//
//   p[i]       ->  koi_gload<float>(p + uint64_t(i) * 4ull)
//   p[i] = v   ->  koi_gstore<float>(p + uint64_t(i) * 4ull, v)
//
// (koi_gload and koi_gstore: devlink's prelude). Structs, arrays and
// matrices are read and written member by member, by functions made per
// type, so their layout in memory is C's whatever HLSL's own is. Stores are
// calls that return the value stored, so an assignment is still an
// expression. Bytes are emulated: a byte is read from its word and written
// with two atomics on it (and, then or), and char values are held in an int
// or uint wrapped as C wraps them.
//
// Pointers to local arrays and to workgroup (groupshared) arrays work as in
// the GLSL emitter (glsl.cpp): they are tracked at compile time, and a
// device function taking pointer parameters is emitted once per combination
// of storage its callers pass.
//
// The arguments are root constants: one root signature for every kernel,
// with 64 32-bit constants at b0 and the heap indexed directly (koi.h). They
// are read by byte offset, with C's layout, as memory is.
//
// HLSL expressions have no statements of their own, so what C does inside
// an expression that HLSL can't (a ?: of structs, a compound assignment to
// memory, printf, compare-exchange) becomes pre-statements ahead of the
// statement containing it, as in the GLSL emitter.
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

// A pointer known at compile time.
struct HPtr {
  enum Space { None, Global, Local, Shared } S = None;
  std::string Base; // Local / Shared: the array (an HLSL lvalue of array type)
  std::string Off;  // Local / Shared: int element offset; Global: uint64_t address
  QualType Elem;
  std::string ArrType; // Local: HLSL element type and size of the array, "int[4]" (for instance keys)
  bool Bad = false;
};

using Lines = std::vector<std::string>;

// The root constants: kernels have all 256 bytes (64 constants).
constexpr unsigned RootBytes = 256;

class HlslEmitter {
public:
  ASTContext &Ctx;
  DiagnosticsEngine &Diags;
  TuOutput &Out;
  SourceManager &SM;
  bool Strict; // the user asked for Direct3D 12: errors are errors
  // Direct3D 11 (shader model 5.0, M32): no 64-bit integers, so a global
  // pointer is a uint2, the binding (an index into the kernel's buffers,
  // 0xffffffff for null) and the byte offset in it. Memory is read and
  // written through the prelude's functions, which switch on the binding
  // (devlink's assembleD11); a launch whose pointers each have their own
  // allocation passes literal bindings, so the switches fold away.
  bool D11 = false;
  unsigned bk() const { return D11 ? BkD3d11 : BkD3d12; }
  const char *bkName() const { return D11 ? "Direct3D 11" : "Direct3D 12"; }
  std::string PT() const { return D11 ? "uint2" : "uint64_t"; }
  // A loop's attribute: Direct3D 11's are [loop], kept rolled (vkd3d-shader
  // 2.2's tries at unrolling took minutes on big kernels: Wine bug 58622;
  // drivers unroll what pays)
  std::string Lp() const { return D11 ? "[loop] " : ""; }
  // ... and an if's: [branch], kept a branch (vkd3d-shader 2.2 makes ifs
  // selects, and simplifying a chain of them took it exponential time: 36
  // in a row, minutes; drivers make selects of what pays)
  std::string Bp() const { return D11 ? "[branch] " : ""; }
  std::string nullP() const { return D11 ? "koi_nullp" : "0ull"; }
  // A byte offset added to a global address.
  std::string goff(uint64_t O) const { return D11 ? "uint2(0u, " + std::to_string(O) + "u)" : std::to_string(O) + "ull"; }
  std::string gld(const std::string &T, const std::string &A) const {
    return D11 ? "koi_gload_" + mangle(T) + "(" + A + ")" : "koi_gload<" + T + ">(" + A + ")";
  }
  std::string gst(const std::string &T, const std::string &A, const std::string &V) const {
    return D11 ? "koi_gstore_" + mangle(T) + "(" + A + ", " + V + ")" : "koi_gstore<" + T + ">(" + A + ", " + V + ")";
  }
  std::vector<Item> &items() { return D11 ? Out.D11Items : Out.HlslItems; }
  std::map<std::string, Item> &structs() { return D11 ? Out.D11Structs : Out.HlslStructs; }

  HlslEmitter(ASTContext &C, DiagnosticsEngine &D, TuOutput &O, bool Strict)
      : Ctx(C), Diags(D), Out(O), SM(C.getSourceManager()), Strict(Strict) {}

  // As on Vulkan, code Direct3D 12 can't take isn't an error unless the
  // user asked for it: the kernels using it just aren't available there.
  std::set<std::pair<unsigned, std::string>> Reported;
  std::string CurErr;
  SourceLocation StmtLoc; // the statement being emitted: errors without a location of their own get its
  void err(SourceLocation L, const std::string &M) {
    std::string Msg = M + " (" + bkName() + ")";
    if (L.isInvalid()) L = StmtLoc;
    if (!Strict) {
      if (CurErr.empty()) CurErr = locStr(L) + ": " + Msg;
      return;
    }
    // (once per line: a statement's own error and one placed at it are one)
    SourceLocation X = L.isValid() ? SM.getExpansionLoc(L) : L;
    unsigned Key = L.isValid() ? SM.getFileID(X).getHashValue() * 1000003u + SM.getExpansionLineNumber(X) : 0;
    if (!Reported.insert({Key, Msg}).second) return;
    Diags.Report(L, Diags.getCustomDiagID(DiagnosticsEngine::Error, "%0")) << Msg;
  }
  void addItem(std::vector<Item> *V, const std::string &Name, const std::string &Deps, const std::string &Text,
               unsigned Flags, const std::string &Loc) {
    Item I{Name, Deps, Text, Flags, Loc};
    if (!CurErr.empty()) I.Flags |= FlagBroken, I.Wgsl = CurErr;
    if (V) V->push_back(I);
    else structs()[Name] = I;
  }
  bool haveItem(const std::string &N) {
    if (structs().count(N)) return true;
    for (auto &I : items())
      if (I.Name == N) return true;
    return false;
  }

  // ---- per-function state
  std::set<std::string> CurDeps;
  unsigned CurFlags = 0;
  const FunctionDecl *CurFn = nullptr;
  std::string CurKernel;
  unsigned CurStage = StageCompute;
  const FunctionDecl *CurEntry = nullptr;
  QualType EmitType; // geometry: the type koid12_emit_vertex emits
  std::map<const VarDecl *, HPtr> PtrVars;
  std::map<const VarDecl *, std::string> Names;
  std::set<const VarDecl *> AddrTaken;
  Lines Pre;
  unsigned TmpN = 0;
  QualType CurRet;

  // ---- whole-TU state
  std::map<const RecordDecl *, std::string> StructNames;
  std::set<std::string> FnDone; // memory access functions made
  struct Request {
    const FunctionDecl *FD;
    std::vector<HPtr> Args;
    std::string Name;
  };
  std::vector<Request> Queue;
  std::set<std::string> InstDone;

  std::string tmp() { return "t_" + std::to_string(TmpN++); }
  void pre(const std::string &S) { Pre.push_back(S); }

  // (GLSL's rule, kept so names are the same as Vulkan's.)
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
  std::string joinDeps() {
    std::string O;
    for (auto &D : CurDeps) O += (O.empty() ? "" : ",") + D;
    return O;
  }

  // ---- types
  const VecInfo *vec(QualType T) {
    auto *RT = T.getCanonicalType()->getAs<RecordType>();
    return RT ? vecInfo(RT->getDecl()) : nullptr;
  }
  bool isMatrix(QualType T) {
    const VecInfo *V = vec(T);
    return V && V->Matrix;
  }
  // Koi's vectors in HLSL. A matrix is HLSL's floatNxN with Koi's column i
  // as its row i (so m.c[i] is m[i]); products are mul() with the operands
  // swapped. The byte and 16-bit vectors are vectors (uint4 holds a
  // koi_u8_4's components, wrapped); the packed formats are their words.
  std::string vecName(const RecordDecl *RD) {
    static const std::map<std::string, std::string> M = {
        {"koi_f32_2", "float2"},     {"koi_f32_3", "float3"},       {"koi_f32_4", "float4"},   {"koi_i32_2", "int2"},
        {"koi_i32_3", "int3"},       {"koi_i32_4", "int4"},         {"koi_u32_2", "uint2"},    {"koi_u32_3", "uint3"},
        {"koi_u32_4", "uint4"},      {"koi_f16_2", "float16_t2"},   {"koi_f16_3", "float16_t3"}, {"koi_f16_4", "float16_t4"},
        {"koi_f32_2x2", "float2x2"}, {"koi_f32_3x3", "float3x3"},   {"koi_f32_4x4", "float4x4"}, {"koi_u8_4", "uint4"},
        {"koi_i8_4", "int4"},        {"koi_u16_2", "uint16_t2"},    {"koi_i16_2", "int16_t2"}, {"koi_unorm8x4", "uint"},
        {"koi_snorm8x4", "uint"},    {"koi_unorm16x2", "uint"},     {"koi_snorm16x2", "uint"}, {"koi_unorm10_10_10_2", "uint"},
        {"koi_unorm16x4", "uint2"},  {"koi_snorm16x4", "uint2"},    {"koi_float16x2", "uint"}, {"koi_float16x4", "uint2"},
    };
    auto It = M.find(RD->getName().str());
    return It == M.end() ? "" : It->second;
  }
  // The byte vectors (koi_u8_4, koi_i8_4): 'u' or 'i', else 0.
  char byteVec(QualType T) {
    auto *RT = T.getCanonicalType()->getAs<RecordType>();
    if (!RT) return 0;
    StringRef N = RT->getDecl()->getName();
    return N == "koi_u8_4" ? 'u' : N == "koi_i8_4" ? 'i' : 0;
  }
  // char: held in an int or uint.
  bool isByte(QualType T) {
    if (T.isNull()) return false;
    if (auto *ET = T.getCanonicalType()->getAs<EnumType>()) T = ET->getDecl()->getIntegerType();
    if (auto *BT = T.getCanonicalType()->getAs<BuiltinType>()) switch (BT->getKind()) {
      case BuiltinType::Char_S: case BuiltinType::Char_U: case BuiltinType::SChar: case BuiltinType::UChar: return true;
      default: break;
      }
    return false;
  }

  std::string type(QualType QT, SourceLocation L) {
    if (QT.isNull() || QT->isDependentType()) return "int";
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    if (auto *BT = T->getAs<BuiltinType>()) {
      switch (BT->getKind()) {
      case BuiltinType::Int: return "int";
      case BuiltinType::UInt: return "uint";
      case BuiltinType::Float: return "float";
      case BuiltinType::Double:
        if (D11) err(L, "doubles are not supported yet (vkd3d-shader compiles no double arithmetic at shader model 5.0)");
        return "double";
      case BuiltinType::Float16:
      case BuiltinType::Half:
        if (D11) err(L, "koi_f16 is not supported (shader model 5.0 has no 16-bit types)");
        CurFlags |= FlagF16 | FlagInt16; return "float16_t";
      case BuiltinType::Bool: return "bool";
      case BuiltinType::Void: return "void";
      case BuiltinType::Long: case BuiltinType::LongLong:
        if (D11 && Ctx.getTypeSize(T) != 32) err(L, "64-bit integers are not supported (shader model 5.0 has none)");
        return Ctx.getTypeSize(T) == 32 ? "int" : "int64_t";
      case BuiltinType::ULong: case BuiltinType::ULongLong:
        if (D11 && Ctx.getTypeSize(T) != 32) err(L, "64-bit integers are not supported (shader model 5.0 has none)");
        return Ctx.getTypeSize(T) == 32 ? "uint" : "uint64_t";
      case BuiltinType::Char_S: case BuiltinType::SChar: return "int";
      case BuiltinType::Char_U: case BuiltinType::UChar: return "uint";
      case BuiltinType::Short:
        if (D11) err(L, "16-bit integers are not supported (shader model 5.0 has none)");
        CurFlags |= FlagInt16; return "int16_t";
      case BuiltinType::UShort:
        if (D11) err(L, "16-bit integers are not supported (shader model 5.0 has none)");
        CurFlags |= FlagInt16; return "uint16_t";
      case BuiltinType::LongDouble: err(L, "'long double' is not supported in device code"); return "double";
      default: err(L, "type '" + QT.getAsString() + "' is not supported in device code"); return "int";
      }
    }
    if (auto *ET = T->getAs<EnumType>()) return type(ET->getDecl()->getIntegerType(), L);
    if (auto *RT = T->getAs<RecordType>()) {
      std::string V = vecName(RT->getDecl());
      if (!V.empty()) {
        if (D11 && V.find("16_t") != std::string::npos)
          err(L, "16-bit vectors are not supported (shader model 5.0 has no 16-bit types)");
        if (V.find("16_t") != std::string::npos) CurFlags |= FlagInt16 | (V[0] == 'f' ? FlagF16 : 0);
        return V;
      }
      StringRef RN = RT->getDecl()->getName();
      if (RN.starts_with("koiv_coopmat_")) {
        err(L, "cooperative matrices are Vulkan's");
        return "int";
      }
      if (RN.starts_with("koi_vertex_")) {
        std::string R = vertexFormatRead(RN.substr(11).str());
        if (!R.empty()) return vertexHlsl(R);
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
    if (T->isPointerType()) return PT();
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

  // A struct: its fields, without padding (memory is read and written
  // member by member at C's offsets, so HLSL's own layout doesn't matter).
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
    std::set<std::string> Saved;
    Saved.swap(CurDeps);
    std::string SavedErr;
    SavedErr.swap(CurErr);
    std::string Body = " {\n";
    unsigned I = 0;
    for (FieldDecl *F : Def->fields()) {
      if (F->isBitField()) err(F->getLocation(), "bit fields are not supported in device code");
      Body += "  " + decl(F->getType(), ident("m_" + F->getName().str()), F->getLocation()) + ";\n";
      ++I;
    }
    if (I == 0) Body += "  uint _empty;\n";
    Body += "};\n";
    // Files may define different structs of the same name: the name has a
    // hash of the definition (with its C layout, which its memory functions
    // follow), as in WGSL.
    std::string Lay;
    {
      const ASTRecordLayout &RL = Ctx.getASTRecordLayout(Def);
      for (unsigned k = 0; k < I; ++k) Lay += std::to_string(RL.getFieldOffset(k) / 8) + ",";
      Lay += std::to_string(RL.getSize().getQuantity());
    }
    N += "_" + hex8(llvm::xxh3_64bits(N + Body + Lay));
    StructNames[RD] = N;
    Body = "struct " + N + Body;
    std::string Deps = joinDeps();
    Saved.swap(CurDeps);
    addItem(nullptr, N, Deps, Body, 0, locStr(RD->getLocation()));
    SavedErr.swap(CurErr);
    CurDeps.insert(N);
    return N;
  }

  // ---- memory: global (an address) and the root constants (a byte offset)
  // The HLSL scalar (or vector) that a load at once reads: "" for types
  // read member by member.
  std::string direct(QualType T, SourceLocation L) {
    T = T.getCanonicalType().getUnqualifiedType();
    if (auto *ET = T->getAs<EnumType>()) T = ET->getDecl()->getIntegerType();
    if (T->isPointerType()) {
      return PT(); // (on Direct3D 11, read and written by koi_ldp and koi_stp: see load)
    }
    if (auto *AT = T->getAs<AtomicType>()) return direct(AT->getValueType(), L);
    if (T->getAs<BuiltinType>()) return type(T, L);
    if (const VecInfo *V = vec(T); V && !V->Matrix) return type(T, L);
    return "";
  }
  // The function reading (Sp 'g': memory at uint64_t a; 'c': the root
  // constants at byte uint o) or writing ('s': memory) a value of type T
  // member by member, made once per type.
  std::string memFn(QualType T, char Sp, SourceLocation L) {
    T = T.getCanonicalType().getUnqualifiedType();
    std::string TY = type(T, L), Name = std::string("koi_") + (Sp == 's' ? "st" : Sp == 'g' ? "ld" : "lc") + "_" + mangle(TY);
    CurDeps.insert(Name);
    if (!FnDone.insert(Name).second) return Name;
    std::set<std::string> Saved;
    Saved.swap(CurDeps);
    type(T, L); // (its struct types: the function's dependencies)
    Lines SavedPre;
    SavedPre.swap(Pre);
    std::string A = Sp == 'c' ? "o" : "a", Body;
    auto at = [&](uint64_t Off) -> std::string {
      if (!Off) return A;
      return "(" + A + " + " + (Sp == 'c' ? std::to_string(Off) + "u" : goff(Off)) + ")";
    };
    auto part = [&](QualType PT, const std::string &Dst, uint64_t Off) {
      if (isa<ConstantArrayType>(PT.getCanonicalType().getTypePtr())) { // (arrays: by out parameter)
        Body += "  " + memFn(PT.getCanonicalType(), Sp, L) + "(" + at(Off) + ", " + Dst + ");\n";
        return;
      }
      std::string X = Sp == 's' ? store(PT, at(Off), Dst) : Dst + " = " + load(PT, Sp, at(Off), L);
      for (auto &P : Pre) Body += "  " + P + "\n";
      Pre.clear();
      Body += "  " + X + ";\n";
    };
    if (const VecInfo *V = vec(T); V && V->Matrix) {
      unsigned N = TY[5] - '0', Stride = N == 2 ? 8 : 16;
      QualType Col = Ctx.FloatTy; // (columns below)
      (void)Col;
      std::string CT = "float" + std::to_string(N);
      for (unsigned c = 0; c < N; ++c) {
        std::string Src = at(c * Stride);
        if (Sp == 's') Body += "  " + gst(CT, Src, "v[" + std::to_string(c) + "]") + ";\n";
        else if (Sp == 'g') Body += "  r[" + std::to_string(c) + "] = " + gld(CT, Src) + ";\n";
        else {
          std::string X;
          for (unsigned k = 0; k < N; ++k) X += std::string(k ? ", " : "") + "asfloat(koi_c32(" + Src + " + " + std::to_string(4 * k) + "u))";
          Body += "  r[" + std::to_string(c) + "] = " + CT + "(" + X + ");\n";
        }
      }
    } else if (auto *CA = dyn_cast<ConstantArrayType>(T.getTypePtr())) {
      QualType E = CA->getElementType();
      uint64_t S = sizeOf(E), N = CA->getSize().getZExtValue();
      std::string I = Sp == 'c' ? "i * " + std::to_string(S) + "u"
                      : D11 ? "uint2(0u, i * " + std::to_string(S) + "u)" : "uint64_t(i) * " + std::to_string(S) + "ull";
      Body += "  for (uint i = 0u; i < " + std::to_string(N) + "u; ++i) ";
      if (isa<ConstantArrayType>(E.getCanonicalType().getTypePtr()))
        Body += memFn(E.getCanonicalType(), Sp, L) + "((" + A + " + " + I + "), " + (Sp == 's' ? "v[i]" : "r[i]") + ");\n";
      else if (Sp == 's') Body += store(E, "(" + A + " + " + I + ")", "v[i]") + ";\n";
      else Body += "r[i] = " + load(E, Sp, "(" + A + " + " + I + ")", L) + ";\n";
    } else if (auto *RT = T->getAs<RecordType>()) {
      const RecordDecl *Def = RT->getDecl()->getDefinition();
      const ASTRecordLayout &RL = Ctx.getASTRecordLayout(Def);
      unsigned I = 0;
      for (FieldDecl *F : Def->fields()) {
        uint64_t Off = RL.getFieldOffset(I++) / 8;
        std::string FN = ident("m_" + F->getName().str());
        part(F->getType(), (Sp == 's' ? "v." : "r.") + FN, Off);
      }
    }
    SavedPre.swap(Pre);
    std::string Deps = joinDeps();
    Saved.swap(CurDeps);
    std::string Head = Sp == 's' ? decl(T, "v", L) : "";
    std::string R = TY;
    size_t B = R.find('[');
    std::string Text;
    if (Sp == 's')
      Text = "void " + Name + "(" + PT() + " a, " + Head + ") {\n" + Body + "}\n";
    else
      Text = (B == std::string::npos ? R : "void") + " " + Name + "(" + (Sp == 'c' ? "uint o" : PT() + " a") +
             (B == std::string::npos ? ") {\n  " + R + " r;\n" : ", out " + decl(T, "r", L) + ") {\n") + Body +
             (B == std::string::npos ? "  return r;\n" : "") + "}\n";
    // (HLSL functions can't return arrays: an array is read into an out parameter, by a
    // statement; see load)
    items().push_back({Name, Deps, Text, 0, ""});
    return Name;
  }
  // T read from memory at address A (Sp 'g') or from the root constants at
  // offset A (Sp 'c').
  std::string load(QualType T, char Sp, const std::string &A, SourceLocation L) {
    QualType U = T.getCanonicalType().getUnqualifiedType();
    if (U->isVoidType() || U->isIncompleteType()) U = Ctx.UnsignedCharTy;
    if (auto *AT = U->getAs<AtomicType>()) U = AT->getValueType().getCanonicalType().getUnqualifiedType();
    if (hasBool(U)) {
      err(L, BoolMemMsg);
      return "false";
    }
    if (isa<ConstantArrayType>(U.getTypePtr())) { // (read into a temporary by a statement)
      std::string Tm = tmp();
      pre(decl(U, Tm, L) + ";");
      pre(memFn(U, Sp, L) + "(" + A + ", " + Tm + ");");
      return Tm;
    }
    std::string D = direct(U, L);
    if (D.empty()) return memFn(U, Sp, L) + "(" + A + ")";
    if (char B = byteVec(U)) {
      std::string W = Sp == 'g' ? gld("uint", A) : "koi_c32(" + A + ")";
      return std::string(B == 'u' ? "koi_unpack_u8(" : "koi_unpack_i8(") + W + ")";
    }
    if (isByte(U)) {
      bool S = U->isSignedIntegerType() || (U->getAs<EnumType>() && U->getAs<EnumType>()->getDecl()->getIntegerType()->isSignedIntegerType());
      return std::string(Sp == 'g' ? (S ? "koi_g8s(" : "koi_g8(") : (S ? "koi_c8s(" : "koi_c8(")) + A + ")";
    }
    if (D11 && U->isPointerType()) {
      if (Sp == 'g') return "koi_ldp(" + A + ")";
      err(L, "pointers in arguments' structs aren't supported on Direct3D 11 (pass them as parameters)");
      return nullP();
    }
    if (Sp == 'g') return gld(D, A);
    // root constants: words
    auto w = [&](unsigned K) { return "koi_c32(" + (K ? A + " + " + std::to_string(K) + "u" : A) + ")"; };
    std::string Base = D;
    unsigned N = 1;
    if (isdigit((unsigned char)D.back()) && D.find("int64") == std::string::npos && D.find("16_t") == std::string::npos)
      N = D.back() - '0', Base = D.substr(0, D.size() - 1);
    else if (D.size() > 4 && (D.compare(D.size() - 4, 4, "16_t") != 0) && isdigit((unsigned char)D.back()))
      N = D.back() - '0', Base = D.substr(0, D.size() - 1);
    if (D == "float16_t2" || D == "float16_t3" || D == "float16_t4" || D == "uint16_t2" || D == "int16_t2")
      N = D.back() - '0', Base = D.substr(0, D.size() - 1);
    auto one = [&](const std::string &B, unsigned Off) -> std::string {
      std::string O = Off ? A + " + " + std::to_string(Off) + "u" : A;
      if (B == "float") return "asfloat(" + w(Off) + ")";
      if (B == "int") return "asint(" + w(Off) + ")";
      if (B == "uint") return w(Off);
      if (B == "bool") return "(" + w(Off) + " != 0u)";
      if (B == "double") return "asdouble(" + w(Off) + ", " + w(Off + 4) + ")";
      if (B == "uint64_t") return "koi_c64(" + O + ")";
      if (B == "int64_t") return "int64_t(koi_c64(" + O + "))";
      if (B == "float16_t") return "asfloat16(uint16_t(koi_c16(" + O + ")))";
      if (B == "uint16_t") return "uint16_t(koi_c16(" + O + "))";
      if (B == "int16_t") return "asint16(uint16_t(koi_c16(" + O + ")))";
      return w(Off);
    };
    if (N == 1) return one(D, 0);
    unsigned CS = Base == "double" || Base.find("64") != std::string::npos ? 8 : Base.find("16") != std::string::npos ? 2 : 4;
    std::string R = D + "(";
    for (unsigned c = 0; c < N; ++c) R += (c ? ", " : "") + one(Base, c * CS);
    return R + ")";
  }
  // V (of type T) stored at address A: an expression whose value is V.
  std::string store(QualType T, const std::string &A, const std::string &V) {
    QualType U = T.getCanonicalType().getUnqualifiedType();
    if (auto *AT = U->getAs<AtomicType>()) U = AT->getValueType().getCanonicalType().getUnqualifiedType();
    if (hasBool(U)) {
      err(SourceLocation(), BoolMemMsg);
      return V;
    }
    std::string D = direct(U, SourceLocation());
    if (D.empty()) {
      std::string F = memFn(U, 's', SourceLocation());
      if (isa<ConstantArrayType>(U.getTypePtr())) return F + "(" + A + ", " + V + ")";
      storeValueFn(U);
      return "koi_stv_" + mangle(type(U, SourceLocation())) + "(" + A + ", " + V + ")";
    }
    if (char B = byteVec(U)) return std::string(B == 'u' ? "koi_gst_u8x4(" : "koi_gst_i8x4(") + A + ", " + V + ")";
    if (isByte(U)) return std::string(U->isSignedIntegerType() ? "koi_gst8s(" : "koi_gst8(") + A + ", " + V + ")";
    if (D11 && U->isPointerType()) return "koi_stp(" + A + ", " + V + ")";
    return gst(D, A, V);
  }
  // The store functions of structs and matrices return the value (koi_stv_):
  // made with the store function.
  void storeValueFn(QualType T) {
    T = T.getCanonicalType().getUnqualifiedType();
    if (!direct(T, SourceLocation()).empty() || isa<ConstantArrayType>(T.getTypePtr())) return;
    std::string TY = type(T, SourceLocation()), N = "koi_stv_" + mangle(TY), F = "koi_st_" + mangle(TY);
    CurDeps.insert(N);
    if (!FnDone.insert(N).second) return;
    std::string Deps = F;
    if (TY.compare(0, 2, "s_") == 0) Deps += "," + TY;
    items().push_back({N, Deps, TY + " " + N + "(" + PT() + " a, " + TY + " v) {\n  " + F + "(a, v);\n  return v;\n}\n", 0, ""});
  }
  std::string storeExpr(QualType T, const std::string &A, const std::string &V) {
    std::string S = store(T, A, V);
    storeValueFn(T);
    return S;
  }

  // ---- literals
  std::string intLit(const llvm::APSInt &V, QualType T) {
    if (D11 && T->isIntegerType() && !T->isEnumeralType() && Ctx.getTypeSize(T) == 64) {
      // (shader model 5.0: a 64-bit constant, as sizeof's are, that fits 32 bits is a 32-bit one)
      bool S = T->isSignedIntegerType();
      if (S ? V.getSExtValue() >= INT32_MIN && V.getSExtValue() <= INT32_MAX : V.getZExtValue() <= UINT32_MAX) {
        llvm::SmallString<32> Txt;
        V.toString(Txt, 10);
        if (S && V.getSExtValue() == INT32_MIN) return "(-2147483647 - 1)";
        return std::string(Txt) + (S ? "" : "u");
      }
    }
    std::string TY = type(T, SourceLocation());
    llvm::SmallString<32> S;
    V.toString(S, 10);
    if (TY == "int") {
      if (V.isSigned() && V.getSExtValue() == INT32_MIN) return "(-2147483647 - 1)";
      if (isByte(T) || V.getBitWidth() <= 32 || (V.getSExtValue() >= INT32_MIN && V.getSExtValue() <= INT32_MAX))
        return std::string(S);
      return "int(" + std::string(S) + ")";
    }
    if (TY == "uint") return std::string(S) + "u";
    if (TY == "int64_t") {
      if (V.isSigned() && V.getSExtValue() == INT64_MIN) return "(-9223372036854775807ll - 1ll)";
      return std::string(S) + "ll";
    }
    if (TY == "uint64_t") return std::string(S) + "ull";
    if (TY == "bool") return V.getBoolValue() ? "true" : "false";
    return TY + "(" + std::string(S) + ")";
  }
  std::string floatLit(const llvm::APFloat &V0, QualType T) {
    llvm::APFloat V = V0;
    std::string TY = type(T, SourceLocation());
    bool Lost;
    if (V.isInfinity()) {
      if (TY == "double") return V.isNegative() ? "asdouble(0u, 0xfff00000u)" : "asdouble(0u, 0x7ff00000u)";
      if (TY == "float16_t") return V.isNegative() ? "asfloat16(uint16_t(0xfc00u))" : "asfloat16(uint16_t(0x7c00u))";
      return V.isNegative() ? "asfloat(0xff800000u)" : "asfloat(0x7f800000u)";
    }
    if (V.isNaN()) {
      if (TY == "double") return "asdouble(0u, 0x7ff80000u)";
      if (TY == "float16_t") return "asfloat16(uint16_t(0x7e00u))";
      return "asfloat(0x7fc00000u)";
    }
    if (TY != "double") V.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven, &Lost);
    char B[64];
    snprintf(B, sizeof B, "%.17g", V.convertToDouble());
    std::string S = B;
    if (S.find_first_of(".eE") == std::string::npos) S += ".0";
    if (TY == "double") return S + "L";
    if (TY == "float16_t") return S + "h";
    return S + "f";
  }
  std::string zero(QualType QT, SourceLocation L) {
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    std::string TY = type(T, L);
    if (T->isPointerType()) return nullP();
    if (TY == "bool") return "false";
    if (TY == "float") return "0.0f";
    if (TY == "int") return "0";
    if (TY == "uint") return "0u";
    if (T->getAs<BuiltinType>() || T->getAs<EnumType>()) return TY + "(0)";
    return "(" + TY + ")0";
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
  // V (an int or uint) wrapped to char type T, as C converts.
  std::string narrow(QualType T, const std::string &V) {
    if (!isByte(T)) return V;
    if (T->isSignedIntegerType()) return "((int)((uint)(" + V + ") << 24u) >> 24)";
    return "((uint)(" + V + ") & 0xffu)";
  }
  // A pointer difference (ptrdiff_t: an int on Direct3D 11).
  static bool isPtrDiff(const Expr *E) {
    auto *BO = dyn_cast<BinaryOperator>(E->IgnoreParens());
    return BO && BO->getOpcode() == BO_Sub && BO->getLHS()->getType()->isPointerType() &&
           BO->getRHS()->getType()->isPointerType();
  }
  std::string castTo(QualType To, const Expr *From) {
    std::string TY = type(To, From->getExprLoc()),
                FT = D11 && isPtrDiff(From) ? "int" : type(From->getType(), From->getExprLoc()), S = expr(From);
    if (FT == TY && (!isByte(To) || isByte(From->getType()))) return S;
    if (isByte(To)) {
      std::string C = FT == "int" || FT == "uint" ? S : "int(" + S + ")";
      if (From->getType()->isFloatingType()) C = (To->isSignedIntegerType() ? "int(" : "uint(") + S + ")";
      return narrow(To, C);
    }
    return TY + "(" + S + ")";
  }
  std::string cond(const Expr *E) {
    E = skipParens(E);
    if (auto *IC = dyn_cast<ImplicitCastExpr>(E)) {
      switch (IC->getCastKind()) {
      case CK_IntegralToBoolean: case CK_FloatingToBoolean: case CK_PointerToBoolean: return cond(IC->getSubExpr());
      default: break;
      }
    }
    if (auto *BO = dyn_cast<BinaryOperator>(E)) {
      if (BO->isComparisonOp() && !BO->getLHS()->getType()->isPointerType())
        return "(" + expr(BO->getLHS()) + " " + BO->getOpcodeStr().str() + " " + expr(BO->getRHS()) + ")";
      if (BO->isComparisonOp()) return "(" + expr(BO) + " != 0)";
      if (BO->getOpcode() == BO_LAnd || BO->getOpcode() == BO_LOr) return logical(BO);
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E); UO && UO->getOpcode() == UO_LNot) return "!" + cond(UO->getSubExpr());
    QualType T = E->getType().getCanonicalType();
    if (T->isBooleanType()) return expr(E);
    if (T->isPointerType()) {
      HPtr P = ptr(E);
      if (P.S == HPtr::Global) return D11 ? "(" + P.Off + ".x != 0xffffffffu)" : "(" + P.Off + " != 0ull)";
      return "true";
    }
    std::string TY = type(T, E->getExprLoc());
    return "(" + expr(E) + " != " + zero(T, E->getExprLoc()) + ")";
  }
  // && and ||: C's short circuit even when the right side has
  // pre-statements (HLSL's && and || short-circuit scalars).
  std::string logical(const BinaryOperator *BO) {
    bool And = BO->getOpcode() == BO_LAnd;
    std::string A = cond(BO->getLHS());
    Lines Saved;
    Saved.swap(Pre);
    std::string B = cond(BO->getRHS());
    Saved.swap(Pre);
    // (Direct3D 11: vkd3d-shader's && and || evaluate both sides, so a right
    // side with side effects is lowered too)
    if (Saved.empty() && !(D11 && BO->getRHS()->HasSideEffects(Ctx)))
      return "(" + A + (And ? " && " : " || ") + B + ")";
    std::string T = tmp();
    pre("bool " + T + " = " + A + ";");
    pre(Bp() + "if (" + (And ? "" : "!") + T + ") {");
    for (auto &S : Saved) pre("  " + S);
    pre("  " + T + " = " + B + ";");
    pre("}");
    return T;
  }

  // ---- pointers
  HPtr bad() {
    HPtr P;
    P.Bad = true;
    return P;
  }
  uint64_t fieldOffset(const FieldDecl *F) {
    const ASTRecordLayout &RL = Ctx.getASTRecordLayout(F->getParent());
    return RL.getFieldOffset(F->getFieldIndex()) / 8;
  }
  std::string scaled(const std::string &I, QualType IT, uint64_t Size) {
    if (D11) return "uint2(0u, uint(" + I + ")" + (Size == 1 ? std::string() : " * " + std::to_string(Size) + "u") + ")";
    std::string W = IT->isSignedIntegerType() ? "uint64_t(int64_t(" + I + "))" : "uint64_t(" + I + ")";
    return Size == 1 ? W : W + " * " + std::to_string(Size) + "ull";
  }
  std::string idx(const Expr *I) {
    std::string S = expr(I);
    std::string T = type(I->getType(), I->getExprLoc());
    if (T == "int" || T == "uint") return S;
    return "int(" + S + ")";
  }
  // The address of a global-memory lvalue; false if it isn't one.
  bool globalAddr(const Expr *E, std::string &A) {
    E = skipParens(E);
    if (auto *UO = dyn_cast<UnaryOperator>(E); UO && UO->getOpcode() == UO_Deref) {
      HPtr P = ptr(UO->getSubExpr());
      if (P.S != HPtr::Global) return false;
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
      HPtr P = ptr(B);
      if (P.S != HPtr::Global) return false;
      A = "(" + P.Off + " + " + scaled(expr(I), I->getType(), sizeOf(AS->getType())) + ")";
      return true;
    }
    if (auto *ME = dyn_cast<MemberExpr>(E)) {
      auto *F = dyn_cast<FieldDecl>(ME->getMemberDecl());
      if (!F) return false;
      if (F->isBitField()) {
        err(ME->getMemberLoc(), "bit fields are not supported in device code");
        A = nullP();
        return true;
      }
      std::string BA;
      if (ME->isArrow()) {
        HPtr P = ptr(ME->getBase());
        if (P.S != HPtr::Global) return false;
        BA = P.Off;
      } else if (!globalAddr(ME->getBase(), BA))
        return false;
      uint64_t O = fieldOffset(F);
      A = O ? "(" + BA + " + " + goff(O) + ")" : BA;
      return true;
    }
    return false;
  }
  bool arrayElem(const Expr *E, HPtr &P) {
    E = skipParens(E);
    if (auto *DR = dyn_cast<DeclRefExpr>(E)) {
      auto *VD = dyn_cast<VarDecl>(DR->getDecl());
      if (!VD) return false;
      if (hasAnnotation(VD, NWorkgroup)) {
        P.S = HPtr::Shared;
        P.Base = sharedName(VD);
        P.Off = "0";
        return true;
      }
      if (VD->hasGlobalStorage()) {
        P.S = HPtr::Shared; // a constant array: read-only, named directly
        P.Base = constName(VD);
        P.Off = "0";
        return true;
      }
      P.S = HPtr::Local;
      P.Base = name(VD);
      P.Off = "0";
      P.ArrType = type(VD->getType(), VD->getLocation());
      return true;
    }
    if (auto *ME = dyn_cast<MemberExpr>(E); ME && !ME->isArrow()) {
      HPtr B;
      if (!arrayElem(ME->getBase(), B) || B.Off != "0") return false;
      P = B;
      P.Base = lvalue(E);
      P.Off = "0";
      P.ArrType = type(E->getType(), E->getExprLoc());
      return true;
    }
    return false;
  }
  static bool sameElem(QualType A, QualType B) {
    if (A.isNull() || B.isNull()) return true;
    return A.getCanonicalType().getUnqualifiedType() == B.getCanonicalType().getUnqualifiedType();
  }
  static std::string addOff(const std::string &O, const std::string &I, bool Sub = false) {
    if (O == "0" && !Sub) return I;
    return "(" + O + (Sub ? " - " : " + ") + I + ")";
  }
  HPtr ptr(const Expr *E) {
    E = skipParens(E);
    QualType ET = E->getType()->isPointerType() ? E->getType()->getPointeeType() : QualType();
    HPtr R;
    R.Elem = ET;
    if (auto *IC = dyn_cast<ImplicitCastExpr>(E)) {
      switch (IC->getCastKind()) {
      case CK_ArrayToPointerDecay: {
        const Expr *A = IC->getSubExpr();
        std::string GA;
        if (globalAddr(A, GA)) {
          R.S = HPtr::Global;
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
        R.S = HPtr::Global;
        R.Off = nullP();
        return R;
      case CK_BitCast: case CK_NoOp: {
        HPtr P = ptr(IC->getSubExpr());
        if ((P.S == HPtr::Local || P.S == HPtr::Shared) && !sameElem(P.Elem, ET)) {
          err(E->getExprLoc(), "pointers to local or workgroup memory can't change type in device code");
          return bad();
        }
        P.Elem = ET;
        return P;
      }
      case CK_LValueToRValue: break;
      case CK_IntegralToPointer:
        R.S = HPtr::Global;
        if (D11) err(E->getExprLoc(), "integers can't be converted to pointers (pointers aren't addresses on Direct3D 11)");
        R.Off = D11 ? nullP() : "uint64_t(" + expr(IC->getSubExpr()) + ")";
        return R;
      default: break;
      }
    }
    if (auto *CE = dyn_cast<CStyleCastExpr>(E)) {
      if (CE->getCastKind() == CK_IntegralToPointer) {
        R.S = HPtr::Global;
        if (D11) err(E->getExprLoc(), "integers can't be converted to pointers (pointers aren't addresses on Direct3D 11)");
        R.Off = D11 ? nullP() : "uint64_t(" + expr(CE->getSubExpr()) + ")";
        return R;
      }
      if (CE->getCastKind() == CK_NullToPointer) {
        R.S = HPtr::Global;
        R.Off = nullP();
        return R;
      }
      HPtr P = ptr(CE->getSubExpr());
      if ((P.S == HPtr::Local || P.S == HPtr::Shared) && !sameElem(P.Elem, ET)) {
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
            HPtr P = It->second;
            P.Elem = ET;
            return P;
          }
          if (VD->getType()->isPointerType() && !VD->hasLocalStorage()) {
            err(S->getExprLoc(), "global pointer variables are not supported in device code");
            return bad();
          }
          if (VD->getType()->isPointerType()) {
            err(S->getExprLoc(), "pointer '" + VD->getName().str() + "' is used before it points anywhere");
            return bad();
          }
        }
      // a pointer loaded from memory (a struct field, an array element): an
      // address (on Direct3D 11, koi_ldp's binding and offset: see load)
      R.S = HPtr::Global;
      R.Off = lvalue(S);
      return R;
    }
    if (auto *DR = dyn_cast<DeclRefExpr>(E)) {
      if (auto *VD = dyn_cast<VarDecl>(DR->getDecl()); VD && PtrVars.count(VD)) return PtrVars[VD];
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E)) {
      if (UO->getOpcode() == UO_AddrOf) {
        const Expr *LV = skipParens(UO->getSubExpr());
        std::string GA;
        if (globalAddr(LV, GA)) {
          R.S = HPtr::Global;
          R.Off = GA;
          return R;
        }
        if (auto *DR = dyn_cast<DeclRefExpr>(LV)) {
          auto *VD = dyn_cast<VarDecl>(DR->getDecl());
          if (VD && hasAnnotation(VD, NWorkgroup) && !VD->getType()->isArrayType()) {
            R.S = HPtr::Shared;
            R.Base = sharedName(VD);
            R.Off = "0";
            return R;
          }
          if (VD && VD->hasLocalStorage() && !VD->getType()->isArrayType()) {
            R.S = HPtr::Local;
            R.Base = name(VD);
            R.Off = "0";
            R.ArrType = type(VD->getType(), VD->getLocation()) + "[1]";
            return R;
          }
        }
        if (auto *AS = dyn_cast<ArraySubscriptExpr>(LV)) {
          const Expr *B = AS->getBase(), *I = AS->getIdx();
          if (!B->getType()->isPointerType()) std::swap(B, I);
          HPtr P = ptr(B);
          if (P.Bad) return P;
          if (P.S == HPtr::Global) {
            R.S = HPtr::Global;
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
        HPtr P = PtrVars[VD];
        P.Off = ptrIncDec(UO);
        P.Elem = ET;
        return P;
      }
    }
    if (auto *BO = dyn_cast<BinaryOperator>(E)) {
      if (BO->getOpcode() == BO_Add || BO->getOpcode() == BO_Sub) {
        const Expr *P = BO->getLHS(), *I = BO->getRHS();
        if (!P->getType()->isPointerType()) std::swap(P, I);
        HPtr B = ptr(P);
        if (B.Bad) return B;
        bool Sub = BO->getOpcode() == BO_Sub;
        if (B.S == HPtr::Global)
          B.Off = "(" + B.Off + (Sub ? " - " : " + ") + scaled(expr(I), I->getType(), sizeOf(ET)) + ")";
        else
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
        pre(S + ";");
        return ptr(BO->getLHS());
      }
    }
    if (auto *CO = dyn_cast<ConditionalOperator>(E)) {
      HPtr A = ptr(CO->getTrueExpr()), B = ptr(CO->getFalseExpr());
      if (A.Bad || B.Bad) return bad();
      if (A.S != B.S || (A.S != HPtr::Global && A.Base != B.Base)) {
        err(E->getExprLoc(), "both sides of ?: must point into the same array in device code (or both to global memory)");
        return bad();
      }
      A.Off = "(" + cond(CO->getCond()) + " ? " + A.Off + " : " + B.Off + ")";
      A.Elem = ET;
      return A;
    }
    if (auto *C = dyn_cast<CallExpr>(E)) {
      R.S = HPtr::Global;
      R.Off = call(C);
      return R;
    }
    if (isa<IntegerLiteral>(E)) {
      R.S = HPtr::Global;
      R.Off = nullP();
      return R;
    }
    err(E->getExprLoc(), "unsupported pointer expression in device code");
    return bad();
  }
  // The value a pointer points at (with an element index): a load for
  // global memory, an lvalue for local and workgroup memory.
  std::string deref(const HPtr &P, const std::string &Index, QualType IdxT, QualType Elem, SourceLocation L) {
    if (P.S == HPtr::Global) return load(Elem, 'g', addrOf(P, Index, IdxT, Elem), L);
    return localElem(P, Index, IdxT, L);
  }
  std::string addrOf(const HPtr &P, const std::string &Index, QualType IdxT, QualType Elem) {
    return Index.empty() ? P.Off : "(" + P.Off + " + " + scaled(Index, IdxT, sizeOf(Elem)) + ")";
  }
  std::string localElem(const HPtr &P, const std::string &Index, QualType IdxT, SourceLocation L) {
    std::string O = Index.empty() ? P.Off
                                  : addOff(P.Off, IdxT->isSignedIntegerType() || type(IdxT, L) == "int" ? Index : "int(" + Index + ")");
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
  // Workgroup variables start as zero: HLSL's groupshared variables can't
  // have initializers, so the kernel zeroes them as it starts (devlink's
  // KOI_WG_ZERO, from the "// koi-wgzero: name" lines).
  std::string sharedDecl(const VarDecl *VD, const std::string &N) {
    std::string D = SharedAddr.count(VD->getCanonicalDecl()) ? type(VD->getType(), VD->getLocation()) + " " + N + "[1]"
                                                             : decl(VD->getType(), N, VD->getLocation());
    QualType T = VD->getType().getCanonicalType();
    std::string Elem = type(T, VD->getLocation());
    uint64_t Count = SharedAddr.count(VD->getCanonicalDecl()) ? 1 : 0;
    if (auto *AT = dyn_cast<ConstantArrayType>(T.getTypePtr())) {
      Count = AT->getSize().getZExtValue();
      Elem = type(AT->getElementType(), VD->getLocation());
    }
    return "groupshared " + D + ";\n// koi-wgzero: " + N + " " + std::to_string(Count) + " " + Elem + "\n";
  }
  std::string sharedName(const VarDecl *VD) {
    const FunctionDecl *F = dyn_cast_or_null<FunctionDecl>(VD->getDeclContext());
    std::string N = "w_" + (F ? F->getName().str() + "_" : std::string()) + VD->getName().str();
    if (!F) N = "w_" + VD->getName().str() + "_t" + Out.TuHash;
    N = ident(N);
    bool Have = haveItem(N);
    std::set<std::string> Saved;
    Saved.swap(CurDeps);
    std::string SavedErr;
    SavedErr.swap(CurErr);
    std::string D = sharedDecl(VD, N);
    std::string Deps = joinDeps();
    Saved.swap(CurDeps);
    if (!Have) addItem(&items(), N, Deps, D, FlagWgZero, "");
    SavedErr.swap(CurErr);
    CurDeps.insert(N);
    return N;
  }
  std::string constName(const VarDecl *VD) {
    std::string N = ident("c_" + VD->getName().str() + (VD->getFormalLinkage() == Linkage::External ? "" : "_t" + Out.TuHash));
    if (!haveItem(N)) {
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
      std::string Init = initDecl(VD->getInit(), VD->getType());
      if (!Pre.empty()) err(VD->getLocation(), "this constant's initializer is not supported in device code");
      std::string D = "static const " + decl(VD->getType(), N, VD->getLocation()) + " = " + Init + ";\n";
      SavedPre.swap(Pre);
      std::string Deps = joinDeps();
      Saved.swap(CurDeps);
      addItem(&items(), N, Deps, D, 0, locStr(VD->getLocation()));
      SavedErr.swap(CurErr);
    }
    CurDeps.insert(N);
    return N;
  }

  std::string builtin(const std::string &N) {
    static const std::map<std::string, std::string> M = {
        {"__koi_builtin_global_id", "koi_gid"},          {"__koi_builtin_local_id", "koi_lid"},
        {"__koi_builtin_workgroup_id", "koi_wid"},       {"__koi_builtin_num_workgroups", "koi_nwg"},
        {"__koi_builtin_local_index", "koi_li"},         {"__koi_builtin_subgroup_size", "WaveGetLaneCount()"},
        {"__koi_builtin_subgroup_invocation_id", "WaveGetLaneIndex()"},
        {"__koi_builtin_vertex_index", "koi_vid"},       {"__koi_builtin_instance_index", "koi_iid"},
        {"__koi_builtin_frag_coord", "koi_fc"},          {"__koi_builtin_front_facing", "koi_ff"},
        {"__koi_builtin_sample_index", "koi_sid"},       {"__koi_builtin_sample_mask", "koi_smi"},
        {"__koi_builtin_invocation_id", "koi_cpid"},     {"__koi_builtin_primitive_id", "koi_pid"},
        {"__koi_builtin_tess_coord", "koi_tc"},
    };
    auto It = M.find(N);
    if (It == M.end()) {
      if (N.compare(0, 14, "__koi_builtin_") == 0)
        err(SourceLocation(), "'" + N.substr(14) + "' is not available in " + std::string(bkName()) + " kernels yet");
      return "";
    }
    if (N.find("subgroup") != std::string::npos) CurFlags |= FlagSubgroups;
    if (D11 && N.find("subgroup") != std::string::npos)
      err(SourceLocation(), "subgroups are not supported (shader model 5.0 has none)");
    return It->second;
  }

  // ---- lvalues
  // An lvalue's value (memory is loaded); for writes, see assignTo.
  std::string lvalue(const Expr *E) {
    E = skipParens(E);
    std::string GA;
    if (globalAddr(E, GA)) return load(E->getType(), 'g', GA, E->getExprLoc());
    return localLvalue(E);
  }
  // An HLSL lvalue (E is not in global memory).
  std::string localLvalue(const Expr *E) {
    E = skipParens(E);
    if (auto *DR = dyn_cast<DeclRefExpr>(E)) {
      auto *VD = dyn_cast<VarDecl>(DR->getDecl());
      if (!VD) {
        err(E->getExprLoc(), "not an lvalue in device code");
        return "v_bad";
      }
      std::string B = builtin(VD->getName().str());
      if (!B.empty()) return B;
      if (hasAnnotation(VD, NWorkgroup)) return sharedName(VD) + (SharedAddr.count(VD->getCanonicalDecl()) ? "[0]" : "");
      if (VD->hasGlobalStorage()) return constName(VD);
      if (AddrTaken.count(VD) && !VD->getType()->isArrayType()) return name(VD) + "[0]";
      return name(VD);
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E); UO && UO->getOpcode() == UO_Deref) {
      HPtr P = ptr(UO->getSubExpr());
      if (P.Bad) return "v_bad";
      if (P.S == HPtr::Global) return load(E->getType(), 'g', P.Off, E->getExprLoc());
      return localElem(P, "", QualType(), E->getExprLoc());
    }
    if (auto *AS = dyn_cast<ArraySubscriptExpr>(E)) {
      const Expr *B = AS->getBase(), *I = AS->getIdx();
      if (!B->getType()->isPointerType()) std::swap(B, I);
      if (auto *IC = dyn_cast<ImplicitCastExpr>(skipParens(B)); IC && IC->getCastKind() == CK_ArrayToPointerDecay)
        return localLvalue(IC->getSubExpr()) + "[" + idx(I) + "]";
      HPtr P = ptr(B);
      if (P.Bad) return "v_bad";
      return deref(P, expr(I), I->getType(), E->getType(), E->getExprLoc());
    }
    if (auto *ME = dyn_cast<MemberExpr>(E)) {
      auto *F = dyn_cast<FieldDecl>(ME->getMemberDecl());
      QualType BT = ME->isArrow() ? ME->getBase()->getType()->getPointeeType() : ME->getBase()->getType();
      std::string B;
      if (ME->isArrow()) {
        HPtr P = ptr(ME->getBase());
        if (P.Bad) return "v_bad";
        B = deref(P, "", QualType(), BT, E->getExprLoc());
      } else
        B = lvalue(ME->getBase());
      return member(B, BT, F);
    }
    if (auto *CL = dyn_cast<CompoundLiteralExpr>(E)) return expr(CL);
    if (auto *MT = dyn_cast<MaterializeTemporaryExpr>(E)) return "(" + expr(MT->getSubExpr()) + ")";
    if (E->isPRValue()) return "(" + expr(E) + ")";
    err(E->getExprLoc(), "unsupported lvalue in device code");
    return "v_bad";
  }
  std::string member(const std::string &B, QualType BT, const FieldDecl *F) {
    if (!F) return B;
    auto *RT = BT.getCanonicalType()->getAs<RecordType>();
    if (RT && !vecName(RT->getDecl()).empty()) {
      if (isMatrix(BT)) return B;                  // .c: the matrix's columns (its rows in HLSL)
      if (isPackedFormat(RT->getDecl())) return B; // .bits: the word(s)
      return B + "." + F->getName().str();
    }
    return B + "." + ident("m_" + F->getName().str());
  }
  // L = V as an expression whose value is V (stores to memory return it).
  std::string assignTo(const Expr *L, const std::string &V) {
    std::string GA;
    if (globalAddr(L, GA)) return storeExpr(L->getType(), GA, V);
    QualType T = L->getType().getCanonicalType();
    if (isa<ConstantArrayType>(T.getTypePtr())) { // (an array assignment isn't an expression in HLSL)
      std::string LV = localLvalue(L);
      pre(LV + " = " + V + ";");
      return LV;
    }
    return "(" + localLvalue(L) + " = " + V + ")";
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
      QualType T = E->getType().getCanonicalType();
      std::string C = cond(CO->getCond());
      // HLSL's ?: takes numbers, vectors and matrices only; and like C it
      // evaluates one side only when the sides have no pre-statements.
      Lines SA, SB;
      std::string A, B;
      {
        Lines Saved;
        Saved.swap(Pre);
        A = expr(CO->getTrueExpr());
        Saved.swap(Pre);
        SA = Saved;
      }
      {
        Lines Saved;
        Saved.swap(Pre);
        B = expr(CO->getFalseExpr());
        Saved.swap(Pre);
        SB = Saved;
      }
      bool Value = T->getAs<BuiltinType>() || T->getAs<EnumType>() || (vec(T) != nullptr);
      // (Direct3D 11: vkd3d-shader's ?: evaluates both sides, so sides with
      // side effects are lowered too)
      bool Eff = D11 && (CO->getTrueExpr()->HasSideEffects(Ctx) || CO->getFalseExpr()->HasSideEffects(Ctx));
      if (Value && SA.empty() && SB.empty() && !Eff) return "(" + C + " ? " + A + " : " + B + ")";
      std::string Tm = tmp();
      pre(decl(T, Tm, E->getExprLoc()) + ";");
      pre(Bp() + "if (" + C + ") {");
      for (auto &S : SA) pre("  " + S);
      pre("  " + Tm + " = " + A + ";");
      pre("} else {");
      for (auto &S : SB) pre("  " + S);
      pre("  " + Tm + " = " + B + ";");
      pre("}");
      return Tm;
    }
    if (auto *CE = dyn_cast<CastExpr>(E)) return castExpr(CE);
    if (auto *C = dyn_cast<CallExpr>(E)) return call(C);
    if (auto *ME = dyn_cast<MemberExpr>(E)) return lvalue(ME);
    if (auto *AS = dyn_cast<ArraySubscriptExpr>(E)) return lvalue(AS);
    if (auto *IL = dyn_cast<InitListExpr>(E)) return initValue(IL, E->getType());
    if (auto *CL = dyn_cast<CompoundLiteralExpr>(E)) return initValue(CL->getInitializer(), E->getType());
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
  std::string ptrValue(const Expr *E) {
    HPtr P = ptr(E);
    if (P.Bad) return nullP();
    if (P.S != HPtr::Global) {
      err(E->getExprLoc(), "pointers to local or workgroup memory can only be used directly in device code (not "
                           "stored, returned or converted)");
      return nullP();
    }
    return P.Off;
  }

  // The address of a global lvalue in a temporary (evaluated once), or "".
  std::string stableAddr(const Expr *L) {
    std::string GA;
    if (!globalAddr(L, GA)) return "";
    std::string A = tmp();
    pre(PT() + " " + A + " = " + GA + ";");
    return A;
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
      QualType T = S->getType();
      std::string TY = type(T, UO->getExprLoc()), Op = Inc ? " + " : " - ";
      std::string One = TY == "float" ? "1.0f" : TY == "double" ? "1.0L" : TY == "float16_t" ? "1.0h" : TY + "(1)";
      if (std::string A = stableAddr(S); !A.empty()) {
        std::string Old = tmp();
        pre(TY + " " + Old + " = " + load(T, 'g', A, UO->getExprLoc()) + ";");
        std::string New = narrow(T, TY + "(" + Old + Op + One + ")");
        if (Prefix) return storeExpr(T, A, New);
        pre(storeExpr(T, A, New) + ";");
        return Old;
      }
      std::string L = localLvalue(S);
      if (isByte(T)) {
        std::string New = narrow(T, L + Op + One);
        if (Prefix) return "(" + L + " = " + New + ")";
        std::string Tm = tmp();
        pre(TY + " " + Tm + " = " + L + ";");
        pre(L + " = " + narrow(T, Tm + Op + One) + ";");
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
    HPtr &P = PtrVars[VD];
    std::string V = name(VD), Op = UO->isIncrementOp() ? "+" : "-";
    std::string Step = P.S == HPtr::Global ? goff(sizeOf(VD->getType()->getPointeeType())) : "1";
    if (UO->isPrefix()) return "(" + V + " " + Op + "= " + Step + ")";
    return "((" + V + " " + Op + "= " + Step + ") " + (Op == "+" ? "-" : "+") + " " + Step + ")";
  }

  // Direct3D 11: two pointers compared (uint2: equal if both parts are,
  // ordered by offset).
  std::string ptrCmp(const std::string &X, const std::string &Y, BinaryOperatorKind Op) {
    if (Op == BO_EQ) return "int(all(" + X + " == " + Y + "))";
    if (Op == BO_NE) return "int(any(" + X + " != " + Y + "))";
    return "int(" + X + ".y " + BinaryOperator::getOpcodeStr(Op).str() + " " + Y + ".y)";
  }
  std::string binary(const BinaryOperator *BO) {
    const Expr *A = BO->getLHS(), *B = BO->getRHS();
    BinaryOperatorKind Op = BO->getOpcode();
    if (Op == BO_Assign) return assign(BO);
    if (Op == BO_Comma) {
      effect(A);
      return expr(B);
    }
    if (Op == BO_LAnd || Op == BO_LOr) return "int(" + cond(BO) + ")";
    if (BO->getType()->isPointerType()) return ptrValue(BO);
    if (A->getType()->isPointerType() && B->getType()->isPointerType()) {
      HPtr P = ptr(A), Q = ptr(B);
      if (P.Bad || Q.Bad) return "0";
      if (P.S != Q.S || (P.S != HPtr::Global && P.Base != Q.Base)) {
        err(BO->getExprLoc(), "these pointers point into different arrays in device code");
        return "0";
      }
      if (Op == BO_Sub) {
        // (Direct3D 11: ptrdiff_t, 64-bit on the host, is an int, as on WebGPU)
        std::string RT = D11 ? "int" : type(BO->getType(), BO->getExprLoc());
        if (P.S == HPtr::Global && D11)
          return RT + "(int(" + P.Off + ".y - " + Q.Off + ".y) / " + std::to_string(sizeOf(A->getType()->getPointeeType())) + ")";
        if (P.S == HPtr::Global)
          return RT + "(int64_t(" + P.Off + " - " + Q.Off + ") / " + std::to_string(sizeOf(A->getType()->getPointeeType())) + "ll)";
        return RT + "(" + P.Off + " - " + Q.Off + ")";
      }
      if (P.S == HPtr::Global && D11) return ptrCmp(P.Off, Q.Off, Op);
      return "int(" + P.Off + " " + BO->getOpcodeStr().str() + " " + Q.Off + ")";
    }
    if (BO->isComparisonOp()) {
      if (A->getType()->isPointerType() || B->getType()->isPointerType()) {
        std::string X = A->getType()->isPointerType() ? ptrValue(A) : expr(A);
        std::string Y = B->getType()->isPointerType() ? ptrValue(B) : expr(B);
        if (D11) return ptrCmp(X, Y, Op);
        return "int(" + X + " " + BO->getOpcodeStr().str() + " " + Y + ")";
      }
      return "int(" + expr(A) + " " + BO->getOpcodeStr().str() + " " + expr(B) + ")";
    }
    std::string X = expr(A), Y = expr(B);
    QualType T = BO->getType();
    if (Op == BO_Rem && T->isFloatingType()) return "fmod(" + X + ", " + Y + ")";
    if ((Op == BO_Shl || Op == BO_Shr) && type(A->getType(), A->getExprLoc()) != type(B->getType(), B->getExprLoc()))
      Y = "uint(" + Y + ")";
    return "(" + X + " " + BO->getOpcodeStr().str() + " " + Y + ")";
  }

  std::string assign(const BinaryOperator *BO) {
    const Expr *L = BO->getLHS(), *R = BO->getRHS();
    if (L->getType()->isPointerType()) {
      auto *DR = dyn_cast<DeclRefExpr>(skipParens(L));
      auto *VD = DR ? dyn_cast<VarDecl>(DR->getDecl()) : nullptr;
      if (VD && VD->hasLocalStorage() && !AddrTaken.count(VD)) { // a pointer variable
        HPtr P = ptr(R);
        if (P.Bad) return "0";
        auto It = PtrVars.find(VD);
        if (It == PtrVars.end()) {
          err(BO->getExprLoc(), "pointer '" + VD->getName().str() + "' must be initialized where it is declared in device code");
          return "0";
        }
        if (It->second.S != P.S || (P.S != HPtr::Global && It->second.Base != P.Base)) {
          err(BO->getExprLoc(), "pointer '" + VD->getName().str() + "' must always point into the same array in device code "
                                "(or always to global memory)");
          return "0";
        }
        return "(" + name(VD) + " = " + P.Off + ")";
      }
      return assignTo(L, ptrValue(R));
    }
    std::string V = expr(R);
    return assignTo(L, V);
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
      HPtr &P = PtrVars[VD];
      bool Sub = CA->getOpcode() == BO_SubAssign;
      if (P.S == HPtr::Global)
        return "(" + name(VD) + (Sub ? " -= " : " += ") + scaled(expr(R), R->getType(), sizeOf(VD->getType()->getPointeeType())) + ")";
      return "(" + name(VD) + (Sub ? " -= " : " += ") + idx(R) + ")";
    }
    QualType LT = L->getType(), CT = CA->getComputationLHSType(), RT = CA->getComputationResultType();
    std::string LTy = type(LT, CA->getExprLoc()), CTy = type(CT, CA->getExprLoc());
    std::string A = stableAddr(L);
    std::string LV = A.empty() ? localLvalue(L) : load(LT, 'g', A, CA->getExprLoc());
    std::string RV = expr(R);
    BinaryOperatorKind BOp = BinaryOperator::getOpForCompoundAssignment(CA->getOpcode());
    std::string OpS = BinaryOperator::getOpcodeStr(BOp).str();
    std::string X = CTy == LTy ? LV : CTy + "(" + LV + ")";
    std::string V;
    if (BOp == BO_Rem && RT->isFloatingType()) V = "fmod(" + X + ", " + RV + ")";
    else {
      if ((BOp == BO_Shl || BOp == BO_Shr) && type(R->getType(), R->getExprLoc()) != CTy) RV = "uint(" + RV + ")";
      V = "(" + X + " " + OpS + " " + RV + ")";
    }
    if (type(RT, CA->getExprLoc()) != LTy || isByte(LT)) V = isByte(LT) ? narrow(LT, V) : LTy + "(" + V + ")";
    if (!A.empty()) return storeExpr(LT, A, V);
    if (V == "(" + LV + " " + OpS + " " + RV + ")") return "(" + LV + " " + OpS + "= " + RV + ")";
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
      if (S->getType()->isBooleanType()) {
        std::string V = type(To, CE->getExprLoc()) + "(" + cond(S) + ")";
        return CE->getCastKind() == CK_BooleanToSignedIntegral ? "(-" + V + ")" : V;
      }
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

  // ---- initializers
  // A declaration's initializer: brace lists for structs and arrays.
  std::string initDecl(const Expr *E, QualType T) {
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
      std::string R = "{";
      uint64_t N = CA->getSize().getZExtValue();
      for (uint64_t i = 0; i < N; ++i) {
        std::string V = i < IL->getNumInits() ? initDecl(IL->getInit(i), CA->getElementType())
                                              : (IL->hasArrayFiller() ? initDecl(IL->getArrayFiller(), CA->getElementType())
                                                                      : zero(CA->getElementType(), L));
        R += (i ? ", " : "") + V;
      }
      return R + "}";
    }
    if (auto *RT = C->getAs<RecordType>()) {
      const RecordDecl *RD = RT->getDecl();
      if (!vecName(RD).empty()) return initValue(IL, T);
      std::string R = "{";
      unsigned i = 0;
      for (FieldDecl *F : RD->getDefinition()->fields()) {
        R += (i ? ", " : "") + (i < IL->getNumInits() ? initDecl(IL->getInit(i), F->getType()) : zero(F->getType(), L));
        ++i;
      }
      if (!i) R += "0u";
      structType(RD, L);
      return R + "}";
    }
    if (IL->getNumInits() == 1) return initDecl(IL->getInit(0), T);
    if (IL->getNumInits() == 0) return zero(T, L);
    err(L, "unsupported initializer in device code");
    return "0";
  }
  // An initializer list as a value: vectors and matrices by their
  // constructors; structs and arrays in a temporary declared by a
  // pre-statement.
  std::string initValue(const Expr *E, QualType T) {
    E = skipParens(E);
    auto *IL = dyn_cast<InitListExpr>(E);
    if (!IL) return T->isPointerType() ? ptrValue(E) : expr(E);
    QualType C = T.getCanonicalType();
    SourceLocation L = E->getExprLoc();
    if (auto *RT = C->getAs<RecordType>()) {
      const RecordDecl *RD = RT->getDecl();
      std::string V = vecName(RD);
      if (!V.empty()) {
        if (byteVec(C) || isMatrix(C) || (isPackedFormat(RD) && RD->field_begin()->getType()->isArrayType())) {
          // { { c0, c1, ... } }: a matrix's columns or a two-word packed format's words; a byte vector's components
          if (byteVec(C) && !(IL->getNumInits() == 1 && isa<InitListExpr>(skipParens(IL->getInit(0))))) {
            std::string R = V + "(";
            unsigned i = 0;
            for (FieldDecl *F : RD->fields()) {
              R += (i ? ", " : "") + (i < IL->getNumInits() ? initValue(IL->getInit(i), F->getType()) : zero(F->getType(), L));
              ++i;
            }
            return R + ")";
          }
          std::string R = V + "(";
          const InitListExpr *In = IL->getNumInits() == 1 ? dyn_cast<InitListExpr>(skipParens(IL->getInit(0))) : nullptr;
          QualType Col = RD->field_begin()->getType()->getAsArrayTypeUnsafe()->getElementType();
          unsigned NC = cast<ConstantArrayType>(RD->field_begin()->getType().getCanonicalType().getTypePtr())->getSize().getZExtValue();
          for (unsigned i = 0; i < NC; ++i)
            R += (i ? ", " : "") + (In && i < In->getNumInits() ? initValue(In->getInit(i), Col) : zero(Col, L));
          return R + ")";
        }
        std::string R = V + "(";
        unsigned i = 0;
        for (FieldDecl *F : RD->fields()) {
          R += (i ? ", " : "") + (i < IL->getNumInits() ? initValue(IL->getInit(i), F->getType()) : zero(F->getType(), L));
          ++i;
        }
        return R + ")";
      }
    }
    if (IL->getNumInits() == 1 && !C->isArrayType() && !C->getAs<RecordType>()) return initValue(IL->getInit(0), T);
    if (IL->getNumInits() == 0) return zero(T, L);
    std::string Tm = tmp();
    std::string Init = initDecl(IL, T);
    pre(decl(T, Tm, L) + " = " + Init + ";");
    return Tm;
  }

  // ---- atomics (C11 builtins)
  // Memory orders other than relaxed are fences around the atomic
  // (AllMemoryBarrier: device and groupshared memory). seq_cst is
  // acquire-release, as on Vulkan.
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
    if (Rel) pre("AllMemoryBarrier();");
    std::string R = atomicOp(A);
    if (!Acq || R == "0") return R;
    std::string T = tmp();
    pre(type(A->getType(), L) + " " + T + " = " + R + ";");
    pre("AllMemoryBarrier();");
    return T;
  }
  std::string atomicOp(const AtomicExpr *A) {
    SourceLocation L = A->getExprLoc();
    HPtr P = ptr(A->getPtr());
    if (P.Bad) return "0";
    QualType VT = A->getPtr()->getType()->getPointeeType();
    if (auto *AT = VT->getAs<AtomicType>()) VT = AT->getValueType();
    std::string TY = type(VT, L);
    auto val = [&]() { return expr(A->getVal1()); };
    uint64_t Sz = sizeOf(VT);
    unsigned Op;
    switch (A->getOp()) {
    case AtomicExpr::AO__c11_atomic_load: case AtomicExpr::AO__atomic_load_n: Op = 9; break;
    case AtomicExpr::AO__c11_atomic_init: Op = 12; break;
    case AtomicExpr::AO__c11_atomic_store: case AtomicExpr::AO__atomic_store_n: Op = 13; break;
    case AtomicExpr::AO__c11_atomic_exchange: case AtomicExpr::AO__atomic_exchange_n: Op = 5; break;
    case AtomicExpr::AO__c11_atomic_fetch_add: case AtomicExpr::AO__atomic_fetch_add: Op = 0; break;
    case AtomicExpr::AO__c11_atomic_fetch_sub: case AtomicExpr::AO__atomic_fetch_sub: Op = 1; break;
    case AtomicExpr::AO__c11_atomic_fetch_and: case AtomicExpr::AO__atomic_fetch_and: Op = 2; break;
    case AtomicExpr::AO__c11_atomic_fetch_or: case AtomicExpr::AO__atomic_fetch_or: Op = 3; break;
    case AtomicExpr::AO__c11_atomic_fetch_xor: case AtomicExpr::AO__atomic_fetch_xor: Op = 4; break;
    case AtomicExpr::AO__c11_atomic_fetch_min: case AtomicExpr::AO__atomic_fetch_min: Op = 6; break;
    case AtomicExpr::AO__c11_atomic_fetch_max: case AtomicExpr::AO__atomic_fetch_max: Op = 7; break;
    case AtomicExpr::AO__c11_atomic_compare_exchange_strong: case AtomicExpr::AO__c11_atomic_compare_exchange_weak:
    case AtomicExpr::AO__atomic_compare_exchange_n: Op = 8; break;
    default: err(L, "unsupported atomic operation in device code"); return "0";
    }
    bool Float = VT->isFloatingType();
    if (Float && (Op == 2 || Op == 3 || Op == 4)) {
      err(L, "bitwise atomics on floats are not supported in device code");
      return "0";
    }
    if (Sz == 8) CurFlags |= FlagAtomic64;
    // The expected value of a compare-exchange: where it is, read and
    // written back on failure.
    auto expected = [&](std::string &ELoad, std::function<std::string(const std::string &)> &EStore) -> bool {
      HPtr EP = ptr(A->getVal1());
      if (EP.Bad) return false;
      if (EP.S == HPtr::Global) {
        std::string EA = tmp();
        pre(PT() + " " + EA + " = " + EP.Off + ";");
        ELoad = load(VT, 'g', EA, L);
        EStore = [this, EA, VT](const std::string &V) { return storeExpr(VT, EA, V); };
      } else {
        std::string LV = localElem(EP, "", QualType(), L);
        ELoad = LV;
        EStore = [LV](const std::string &V) { return "(" + LV + " = " + V + ")"; };
      }
      return true;
    };
    if (P.S == HPtr::Local) { // private memory: no other invocation sees it
      std::string LV = localElem(P, "", QualType(), L), Old = tmp();
      pre(TY + " " + Old + " = " + LV + ";");
      static const char *const Ops[] = {" + ", " - ", " & ", " | ", " ^ "};
      if (Op == 9) return Old;
      if (Op == 12 || Op == 13) return "(" + LV + " = " + val() + ")";
      if (Op == 5) pre(LV + " = " + val() + ";");
      else if (Op <= 4) pre(LV + " = " + narrow(VT, TY + "(" + Old + Ops[Op] + val() + ")") + ";");
      else if (Op == 6 || Op == 7) pre(LV + " = " + (Op == 6 ? "min(" : "max(") + Old + ", " + val() + ");");
      else {
        std::string EL;
        std::function<std::string(const std::string &)> ES;
        if (!expected(EL, ES)) return "0";
        std::string Ok = tmp();
        pre("bool " + Ok + " = " + Old + " == " + EL + ";");
        pre("if (" + Ok + ") " + LV + " = " + expr(A->getVal2()) + "; else " + ES(Old) + ";");
        return Ok;
      }
      return Old;
    }
    if (Sz < 4) { // no 8- or 16-bit atomics: compare-and-swap on the word holding it
      if (P.S != HPtr::Global) {
        err(L, "8- and 16-bit atomics on workgroup memory are not supported in device code");
        return "0";
      }
      unsigned SOp = Op == 12 || Op == 13 ? 5 : Op;
      if (VT->isSignedIntegerType() && (Op == 6 || Op == 7)) SOp = Op == 6 ? 10 : 11;
      std::string Bits = std::to_string(Sz * 8) + "u";
      std::string Addr = tmp();
      pre(PT() + " " + Addr + " = " + P.Off + ";");
      auto back = [&](const std::string &W) {
        if (isByte(VT)) return narrow(VT, W);
        return TY + "(" + W + ")";
      };
      if (Op == 8) {
        std::string EL;
        std::function<std::string(const std::string &)> ES;
        if (!expected(EL, ES)) return "0";
        std::string Old = tmp(), Exp = tmp();
        pre("uint " + Exp + " = uint(" + EL + ") & ((1u << " + Bits + ") - 1u);");
        pre("uint " + Old + " = koi_atomic_sub(" + Addr + ", 8u, uint(" + expr(A->getVal2()) + "), " + Exp + ", " + Bits + ");");
        pre("if (" + Old + " != " + Exp + ") " + ES(back(Old)) + ";");
        return "(" + Old + " == " + Exp + ")";
      }
      std::string V = Op == 9 ? std::string("0u") : "uint(" + val() + ")";
      return back("koi_atomic_sub(" + Addr + ", " + std::to_string(SOp) + "u, " + V + ", 0u, " + Bits + ")");
    }
    // 32- and 64-bit: the Interlocked functions, on memory (koi_atom_*, the
    // prelude's, by address) or on groupshared lvalues; floats by
    // compare-and-swap on their bits.
    std::string W = Sz == 8 ? (VT->isSignedIntegerType() ? "int64_t" : "uint64_t") : VT->isSignedIntegerType() ? "int" : "uint";
    if (Float) W = Sz == 8 ? "uint64_t" : "uint";
    auto bits = [&](const std::string &X) { return Float ? (Sz == 8 ? "koi_dbits(" + X + ")" : "asuint(" + X + ")") : X; };
    auto unbits = [&](const std::string &X) { return Float ? (Sz == 8 ? "koi_bitsd(" + X + ")" : "asfloat(" + X + ")") : X; };
    if (P.S == HPtr::Global) {
      std::string Addr = P.Off;
      if (Float && (Op == 0 || Op == 1 || Op == 6 || Op == 7)) {
        if (Sz == 8) {
          err(L, "atomic arithmetic on doubles is not supported in device code");
          return "0";
        }
        std::string V = val();
        return std::string("koi_atom_f") + (Op == 0 ? "add(" : Op == 1 ? "add(" : Op == 6 ? "min(" : "max(") + Addr +
               ", " + (Op == 1 ? "-(" + V + ")" : V) + ")";
      }
      if (Op == 8) {
        std::string EL;
        std::function<std::string(const std::string &)> ES;
        if (!expected(EL, ES)) return "0";
        std::string Old = tmp(), Exp = tmp();
        pre(W + " " + Exp + " = " + bits(EL) + ";");
        pre(W + " " + Old + " = koi_atom_cas(" + Addr + ", " + Exp + ", " + bits(expr(A->getVal2())) + ");");
        pre("if (" + Old + " != " + Exp + ") " + ES(unbits(Old)) + ";");
        return "(" + Old + " == " + Exp + ")";
      }
      static const char *const Fn[] = {"add", "add", "and", "or", "xor", "xchg", "min", "max", "", "or", "", "", "xchg", "xchg"};
      std::string V = Op == 9 ? W + "(0)" : Op == 1 ? "-" + W + "(" + val() + ")" : W + "(" + bits(val()) + ")";
      if (Op == 1 && !VT->isSignedIntegerType()) V = W + "(0) - " + W + "(" + val() + ")";
      return unbits(std::string("koi_atom_") + Fn[Op] + "(" + Addr + ", " + V + ")");
    }
    // groupshared
    std::string LV = localElem(P, "", QualType(), L), Old = tmp();
    if (Float && Sz == 8) {
      err(L, "atomics on doubles in workgroup memory are not supported in device code");
      return "0";
    }
    if (Float && Op != 9 && Op != 12 && Op != 13 && Op != 5 && Op != 8) {
      err(L, "atomic arithmetic on floats in workgroup memory is not supported in device code");
      return "0";
    }
    std::string Sfx = Sz == 8 ? "64" : "";
    pre(W + " " + Old + ";");
    if (Op == 8) {
      std::string EL;
      std::function<std::string(const std::string &)> ES;
      if (!expected(EL, ES)) return "0";
      std::string Exp = tmp();
      pre(W + " " + Exp + " = " + bits(EL) + ";");
      pre("InterlockedCompareExchange(" + LV + ", " + Exp + ", " + bits(expr(A->getVal2())) + ", " + Old + ");");
      pre("if (" + Old + " != " + Exp + ") " + ES(unbits(Old)) + ";");
      return "(" + Old + " == " + Exp + ")";
    }
    if (Float) { // (load, store, exchange: on the bits, through a uint view isn't possible: plain)
      if (Op == 9) return LV;
      pre(Old + " = asuint(" + LV + ");");
      pre(LV + " = " + val() + ";");
      return "asfloat(" + Old + ")";
    }
    static const char *const GFn[] = {"InterlockedAdd", "InterlockedAdd", "InterlockedAnd", "InterlockedOr",
                                      "InterlockedXor", "InterlockedExchange", "InterlockedMin", "InterlockedMax",
                                      "", "InterlockedOr", "", "", "InterlockedExchange", "InterlockedExchange"};
    std::string V = Op == 9 ? W + "(0)" : Op == 1 ? "-" + W + "(" + val() + ")" : W + "(" + val() + ")";
    if (Op == 1 && !VT->isSignedIntegerType()) V = W + "(0) - " + W + "(" + val() + ")";
    pre(std::string(GFn[Op]) + "(" + LV + ", " + V + ", " + Old + ");");
    return Old;
  }

  // ---- calls
  // ---- textures and samplers
  // The HLSL type of a texture or sampler parameter: an SRV (sampled), a UAV
  // (storage) or a sampler, read from the shader-visible heaps by index.
  std::string handleHlsl(const ValueDecl *P) {
    const HandleInfo *H = declHandle(P);
    if (!H || !H->Kind) {
      err(P->getLocation(), "texture and sampler parameters need a specific type, such as koi_texture2d or koi_sampler");
      return "SamplerState";
    }
    const std::string &W = H->Wgsl;
    if (H->Kind == PSampler) return W.find("comparison") != std::string::npos ? "SamplerComparisonState" : "SamplerState";
    static const std::pair<const char *, const char *> Dims[] = {
        {"cube_array", "TextureCubeArray"}, {"2d_array", "Texture2DArray"}, {"multisampled_2d", "Texture2DMS"},
        {"cube", "TextureCube"},           {"1d", "Texture1D"},            {"2d", "Texture2D"},
        {"3d", "Texture3D"}};
    std::string D = "Texture2D";
    for (auto &X : Dims)
      if (W.find(X.first) != std::string::npos) {
        D = X.second;
        break;
      }
    if (H->Kind == PStorageTexture) {
      std::string F = H->Format.empty() ? handleFormat(P) : H->Format;
      char C = H->Chan ? H->Chan : F.find("uint") != std::string::npos ? 'u' : F.find("sint") != std::string::npos ? 'i' : 'f';
      return "RW" + D + "<" + (C == 'u' ? "uint4" : C == 'i' ? "int4" : "float4") + ">";
    }
    if (W.find("depth") != std::string::npos) return D + "<float>";
    return D + "<" + (W.find("<i32>") != std::string::npos ? "int4" : W.find("<u32>") != std::string::npos ? "uint4" : "float4") +
           ">";
  }
  // A texture or sampler argument: a parameter, named directly.
  std::string handleArg(const Expr *E) {
    E = E->IgnoreParenImpCasts();
    if (auto *DR = dyn_cast<DeclRefExpr>(E))
      if (auto *VD = dyn_cast<VarDecl>(DR->getDecl()); VD && isa<ParmVarDecl>(VD)) return name(VD);
    err(E->getExprLoc(), "textures and samplers can only be passed on as parameters in device code");
    return "v_bad";
  }
  // koi_<texture type>_<op>(...) as HLSL; false if N isn't a texture function.
  bool textureCall(const std::string &N, const std::vector<std::string> &A, SourceLocation L, std::string &R) {
    struct TInfo { const char *Name, *D; unsigned Coords; bool Arrayed; };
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
    std::string Op = Rest.substr(strlen(T->Name) + 1), D = T->D;
    auto a = [&](size_t i) { return i < A.size() ? "(" + A[i] + ")" : std::string("0"); };
    std::string t = a(0), s = a(1);
    // sampling: coordinates a(2), with the layer a(3) for arrays, then the rest
    std::string Fc = T->Coords == 1 ? "float" : "float" + std::to_string(T->Coords);
    std::string C = T->Arrayed ? "float" + std::to_string(T->Coords + 1) + "(" + a(2) + ", float" + a(3) + ")" : a(2);
    size_t K = T->Arrayed ? 4 : 3;
    // load and store: coordinates a(1), the layer a(2) for arrays
    unsigned NC = T->Coords + (T->Arrayed ? 1 : 0);
    std::string Ic = T->Arrayed ? "int" + std::to_string(NC) + "(" + a(1) + ", int" + a(2) + ")" : "int" +
                     (T->Coords == 1 ? std::string("") : std::to_string(T->Coords)) + a(1);
    size_t KL = T->Arrayed ? 3 : 2;
    std::string Sfx = Depth ? ".x" : "";
    (void)Fc;
    // sizes: koi_dims_<dim>(t, level) (the prelude)
    std::string DimFn = std::string("koi_dims_") + (Storage ? "rw" : "") + D;
    if (D11 && (Op == "dimensions" || Op == "dimensions_level" || Op == "num_levels" || Op == "num_layers" ||
                Op == "num_samples")) {
      // (shader model 5.0 has no templates: GetDimensions into temporaries)
      std::string Outs = Storage ? (D == "1D" ? "w" : D == "3D" ? "whd" : D == "2DArray" ? "whe" : "wh")
                         : D == "2DMS" ? "whn" : D == "1D" ? "wn" : D == "3D" ? "whdn"
                         : D == "2DArray" || D == "CubeArray" ? "when" : "whn";
      std::string X = tmp(), Args;
      bool Level = !Storage && D != "2DMS";
      if (Level) Args = Op == "dimensions_level" ? "uint" + a(1) : std::string("0u");
      std::string Decl = "uint";
      for (size_t i = 0; i < Outs.size(); ++i) {
        std::string V = X + "_" + Outs[i];
        Decl += std::string(i ? ", " : " ") + V;
        Args += (Args.empty() ? "" : ", ") + V;
      }
      pre(Decl + ";");
      pre(t + ".GetDimensions(" + Args + ");");
      auto v = [&](char C) { return X + "_" + C; };
      if (Op == "num_levels" || Op == "num_samples") R = v('n');
      else if (Op == "num_layers") R = v('e');
      else if (D == "1D") R = v('w');
      else if (D == "3D") R = "uint3(" + v('w') + ", " + v('h') + ", " + v('d') + ")";
      else R = "uint2(" + v('w') + ", " + v('h') + ")";
      return true;
    }
    if (Storage) {
      if (Op == "load") R = t + "[" + Ic + "]";
      else if (Op == "store") R = "(" + t + "[" + Ic + "] = " + a(KL) + ")";
      else if (Op == "dimensions") R = DimFn + "(" + t + ")";
      else if (Op == "num_layers") R = "koi_layers_rw" + D + "(" + t + ")";
      else return false;
      return true;
    }
    if (D == "2DMS") {
      if (Op == "load") R = t + ".Load(int2" + a(1) + ", int" + a(2) + ")" + Sfx;
      else if (Op == "dimensions") R = "koi_dims_2DMS(" + t + ")";
      else if (Op == "num_samples") R = "koi_samples_2DMS(" + t + ")";
      else return false;
      return true;
    }
    auto loadC = [&]() {
      // Load's coordinates: the texel and, last, the level
      std::string Lv = "int" + a(KL);
      if (T->Arrayed) return "int" + std::to_string(NC + 1) + "(" + a(1) + ", int" + a(2) + ", " + Lv + ")";
      return "int" + std::to_string(T->Coords + 1) + "(" + a(1) + ", " + Lv + ")";
    };
    std::string Gather = "koi_gather(" + t + ", " + s + ", " + C + ", int" + a(K) + ")";
    if (Op == "sample") R = t + ".Sample(" + s + ", " + C + ")" + Sfx;
    else if (Op == "sample_bias") R = t + ".SampleBias(" + s + ", " + C + ", " + a(K) + ")";
    else if (Op == "sample_level") R = t + ".SampleLevel(" + s + ", " + C + ", float" + a(K) + ")" + Sfx;
    else if (Op == "sample_grad") R = t + ".SampleGrad(" + s + ", " + C + ", " + a(K) + ", " + a(K + 1) + ")";
    else if (Op == "gather" && Depth) R = t + ".GatherRed(" + s + ", " + C + ")";
    else if (Op == "gather") R = Gather;
    else if (Op == "load") R = t + ".Load(" + loadC() + ")" + Sfx;
    else if (Op == "dimensions") R = DimFn + "(" + t + ", 0u)";
    else if (Op == "dimensions_level") R = DimFn + "(" + t + ", uint" + a(1) + ")";
    else if (Op == "num_levels") R = "koi_levels_" + D + "(" + t + ")";
    else if (Op == "num_layers") R = "koi_layers_" + D + "(" + t + ")";
    else if (Depth && Op == "sample_compare") R = t + ".SampleCmp(" + s + ", " + C + ", " + a(K) + ")";
    else if (Depth && Op == "sample_compare_level") R = t + ".SampleCmpLevelZero(" + s + ", " + C + ", " + a(K) + ")";
    else if (Depth && Op == "gather_compare") R = t + ".GatherCmp(" + s + ", " + C + ", " + a(K) + ")";
    else {
      err(L, "'" + N + "' is not supported on " + std::string(bkName()));
      R = "float4(0.0f, 0.0f, 0.0f, 0.0f)";
    }
    return true;
  }

  // A vertex format's read type (vertexFormatRead's WGSL: f32, vec4<u32>) in HLSL.
  static std::string vertexHlsl(const std::string &R) {
    size_t A = R.find('<');
    std::string S = A == std::string::npos ? R : R.substr(A + 1, 3);
    std::string B = S == "u32" ? "uint" : S == "i32" ? "int" : "float";
    return A == std::string::npos ? B : B + R.substr(3, 1);
  }
  std::string translateTemplate(const std::string &FnName, std::string T) {
    static const std::map<std::string, std::string> Over = {
        {"koi_workgroup_barrier", "GroupMemoryBarrierWithGroupSync()"},
        {"__koi_workgroup_uniform_barrier", "GroupMemoryBarrierWithGroupSync()"},
        {"koi_storage_barrier", "DeviceMemoryBarrierWithGroupSync()"},
        {"koi_f32_as_u32", "asuint($0)"}, {"koi_f32_as_i32", "asint($0)"},
        {"koi_u32_as_f32", "asfloat($0)"}, {"koi_i32_as_f32", "asfloat($0)"},
        // byte and 16-bit vectors are vectors here (packed words in WGSL)
        {"koi_u8_4_make", "(uint4($0, $1, $2, $3) & 0xffu)"}, {"koi_u8_4_pack", "($0 & 0xffu)"},
        {"koi_u8_4_unpack", "$0"}, {"koi_i8_4_make", "((int4($0, $1, $2, $3) << 24u) >> 24u)"},
        {"koi_i8_4_pack", "(($0 << 24u) >> 24u)"}, {"koi_i8_4_unpack", "$0"},
        {"koi_u16_2_make", "uint16_t2(uint2($0, $1))"}, {"koi_u16_2_pack", "uint16_t2($0)"},
        {"koi_u16_2_unpack", "uint2($0)"}, {"koi_i16_2_make", "int16_t2(int2($0, $1))"},
        {"koi_i16_2_pack", "int16_t2($0)"}, {"koi_i16_2_unpack", "int2($0)"},
        {"koi__frexp_e", "koi_frexp_e($0)"},
        // matrices: Koi's columns are HLSL's rows (see vecName)
        {"koi_f32_2x2_mul_f32_2", "mul($1, $0)"}, {"koi_f32_3x3_mul_f32_3", "mul($1, $0)"},
        {"koi_f32_4x4_mul_f32_4", "mul($1, $0)"}, {"koi_f32_2x2_mul", "mul($1, $0)"},
        {"koi_f32_3x3_mul", "mul($1, $0)"}, {"koi_f32_4x4_mul", "mul($1, $0)"},
        {"koi_subgroup_ballot", "WaveActiveBallot($0)"}, {"koi_subgroup_all", "WaveActiveAllTrue($0)"},
        {"koi_subgroup_any", "WaveActiveAnyTrue($0)"}, {"koi_subgroup_elect", "WaveIsFirstLane()"},
    };
    auto It = Over.find(FnName);
    if (It != Over.end()) return It->second;
    struct R { const char *From, *To; };
    static const R Reps[] = {
        {"countOneBits(", "countbits("}, {"firstLeadingBit(", "koi_first_leading_bit("},
        {"firstTrailingBit(", "koi_first_trailing_bit("},
        {"reverseBits(", "reversebits("}, {"extractBits(", "koi_extract_bits("}, {"insertBits(", "koi_insert_bits("},
        {"inverseSqrt(", "rsqrt("}, {"mix(", "lerp("}, {"fract(", "frac("},
        {"pack4x8unorm(", "koi_pack4x8unorm("}, {"pack4x8snorm(", "koi_pack4x8snorm("},
        {"unpack4x8unorm(", "koi_unpack4x8unorm("}, {"unpack4x8snorm(", "koi_unpack4x8snorm("},
        {"pack2x16unorm(", "koi_pack2x16unorm("}, {"pack2x16snorm(", "koi_pack2x16snorm("},
        {"unpack2x16unorm(", "koi_unpack2x16unorm("}, {"unpack2x16snorm(", "koi_unpack2x16snorm("},
        {"pack2x16float(", "koi_pack2x16float("}, {"unpack2x16float(", "koi_unpack2x16float("},
        {"dpdxFine(", "ddx_fine("}, {"dpdyFine(", "ddy_fine("}, {"dpdxCoarse(", "ddx_coarse("},
        {"dpdyCoarse(", "ddy_coarse("}, {"dpdx(", "ddx("}, {"dpdy(", "ddy("},
        {"fwidthFine(", "koi_fwidth_fine("}, {"fwidthCoarse(", "koi_fwidth_coarse("},
        {"bitcast<u32>(", "asuint("}, {"bitcast<i32>(", "asint("}, {"bitcast<f32>(", "asfloat("},
        {"select(", "koi_select("}, {"ldexp(", "koi_ldexp("},
        {"subgroupAdd(", "WaveActiveSum("}, {"subgroupMul(", "WaveActiveProduct("},
        {"subgroupMin(", "WaveActiveMin("}, {"subgroupMax(", "WaveActiveMax("},
        {"subgroupAnd(", "WaveActiveBitAnd("}, {"subgroupOr(", "WaveActiveBitOr("},
        {"subgroupXor(", "WaveActiveBitXor("}, {"subgroupInclusiveAdd(", "koi_wave_inclusive_add("},
        {"subgroupExclusiveAdd(", "WavePrefixSum("}, {"subgroupBroadcastFirst(", "WaveReadLaneFirst("},
        {"subgroupShuffle(", "WaveReadLaneAt("}, {"subgroupShuffleXor(", "koi_wave_shuffle_xor("},
        {"subgroupShuffleUp(", "koi_wave_shuffle_up("}, {"subgroupShuffleDown(", "koi_wave_shuffle_down("},
        {"subgroupBallot(", "WaveActiveBallot("}, {"subgroupAll(", "WaveActiveAllTrue("},
        {"subgroupAny(", "WaveActiveAnyTrue("}, {"subgroupElect(", "WaveIsFirstLane("},
        {"workgroupBarrier(", "GroupMemoryBarrierWithGroupSync("}, {"storageBarrier(", "DeviceMemoryBarrierWithGroupSync("},
        {"frexp(", "koi_frexp_s("},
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
    T = vectorCtors(T);
    if (D11) { // (shader model 5.0: no wave intrinsics; vkd3d-shader has no reversebits)
      if (T.find("Wave") != std::string::npos || T.find("koi_wave_") != std::string::npos)
        err(SourceLocation(), "subgroups are not supported (shader model 5.0 has none)");
      for (size_t P = 0; (P = T.find("reversebits(", P)) != std::string::npos; P += 16) T.replace(P, 12, "koi_reversebits(");
    }
    // WGSL's literals: 1.0f is HLSL's too; 1u too; 1i is 1
    for (size_t P = 0; P < T.size(); ++P)
      if (T[P] == 'i' && P > 0 && isdigit((unsigned char)T[P - 1]) && (P + 1 == T.size() || !isalnum((unsigned char)T[P + 1]))) {
        size_t S = P;
        while (S > 0 && (isalnum((unsigned char)T[S - 1]) || T[S - 1] == '.')) --S;
        if (isdigit((unsigned char)T[S])) T.erase(P, 1);
      }
    return T;
  }

  // WGSL's vec4<f32>(...) and mat4x4<f32>(...) as HLSL's types. HLSL has
  // no one-argument constructor: vec4<f32>(x) (a splat or a conversion) is
  // the cast (float4)(x).
  static std::string vectorCtors(const std::string &T) {
    static const std::map<std::string, std::string> Elem = {
        {"f32", "float"}, {"i32", "int"}, {"u32", "uint"}, {"f16", "float16_t"}, {"bool", "bool"}};
    std::string R;
    for (size_t i = 0; i < T.size();) {
      bool Start = i == 0 || !(isalnum((unsigned char)T[i - 1]) || T[i - 1] == '_');
      size_t Lt = T.find('<', i);
      bool Vec = Start && T.compare(i, 3, "vec") == 0 && i + 4 < T.size() && isdigit((unsigned char)T[i + 3]) && T[i + 4] == '<';
      bool Mat = Start && T.compare(i, 3, "mat") == 0 && i + 6 < T.size() && T[i + 4] == 'x' && T[i + 6] == '<';
      size_t Gt = (Vec || Mat) ? T.find('>', Lt) : std::string::npos;
      if (Gt == std::string::npos || Gt + 1 >= T.size() || T[Gt + 1] != '(' || !Elem.count(T.substr(Lt + 1, Gt - Lt - 1))) {
        R += T[i++];
        continue;
      }
      std::string Ty = Elem.at(T.substr(Lt + 1, Gt - Lt - 1)) + (Vec ? T.substr(i + 3, 1) : T.substr(i + 3, 3));
      // the arguments, to the matching parenthesis
      size_t A = Gt + 2, E = A;
      int Depth = 1;
      unsigned Commas = 0;
      for (; E < T.size(); ++E) {
        if (T[E] == '(') ++Depth;
        else if (T[E] == ')' && --Depth == 0) break;
        else if (T[E] == ',' && Depth == 1) ++Commas;
      }
      std::string Args = vectorCtors(T.substr(A, E - A));
      R += Commas ? Ty + "(" + Args + ")" : "((" + Ty + ")(" + Args + "))";
      i = E + 1;
    }
    return R;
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
    if (std::string X = crossBackendCall(FD, bk()); !X.empty()) {
      err(L, X);
      return "0";
    }
    std::string N = FD->getName().str();
    if (N == "__koi_wgsl") {
      err(L, "koiw_wgsl is WebGPU-only: use it in __koiw_ code or under #ifdef __KOI_BACKEND_WEBGPU__");
      return "0";
    }
    if (N == "__koi_glsl") {
      err(L, "koiv_glsl is Vulkan-only: use it in __koiv_ code or under #ifdef __KOI_BACKEND_VULKAN__");
      return "0";
    }
    if (N == "__koi_msl") {
      err(L, "koim_msl is Metal-only: use it in __koim_ code or under #ifdef __KOI_BACKEND_METAL__");
      return "0";
    }
    if (N == "__koi_hlsl" || N == "__koi_hlsl11") {
      if (N == (D11 ? "__koi_hlsl" : "__koi_hlsl11"))
        err(L, D11 ? "koid12_hlsl is Direct3D 12-only: use it in __koid12_ code or under #ifdef __KOI_BACKEND_D3D12__"
                   : "koid11_hlsl is Direct3D 11-only: use it in __koid11_ code or under #ifdef __KOI_BACKEND_D3D11__");
      else err(L, std::string(D11 ? "koid11_hlsl" : "koid12_hlsl") + " is a statement");
      return "0";
    }
    if (N.compare(0, 15, "__koiv_coopmat_") == 0 || N == "__koiv_emit_vertex") {
      err(L, "'" + N.substr(2) + "' is Vulkan's");
      return "0";
    }
    // A geometry shader's output stream is its main's parameter, which
    // koi_entry takes: emits and strip ends are in the shader's own body.
    if (N == "__koid12_emit_vertex" || N == "koid12_end_primitive") {
      bool Emit = N[0] == '_';
      if (CurStage != StageGeometry || CurFn != CurEntry || C->getNumArgs() != (Emit ? 2u : 0u)) {
        err(L, std::string(Emit ? "koid12_emit_vertex" : "koid12_end_primitive") +
                   " is for the body of a __koid12_geometry__ shader");
        return "0";
      }
      if (!Emit) return "koi_stream.RestartStrip()";
      const Expr *A = C->getArg(1)->IgnoreImpCasts();
      QualType T = A->getType().getUnqualifiedType();
      if (EmitType.isNull()) EmitType = T;
      else if (!Ctx.hasSameType(EmitType, T)) {
        err(L, "koid12_emit_vertex emits '" + T.getAsString() + "' here but '" + EmitType.getAsString() +
                   "' elsewhere: a geometry shader has one output type");
        return "0";
      }
      return "koi_emit(koi_stream, " + expr(A) + ")";
    }
    if (N == "koid12_set_mesh_outputs" && (CurStage != StageMesh || CurFn != CurEntry)) {
      err(L, "koid12_set_mesh_outputs is for the body of a __koid12_mesh__ shader");
      return "0";
    }
    if (N == "koid12_dispatch_mesh" && (CurStage != StageTask || CurFn != CurEntry)) {
      err(L, "koid12_dispatch_mesh is for the body of a __koid12_amplification__ shader");
      return "0";
    }
    if (N == "koid12_set_tess_levels" && CurStage != StageTessControl) {
      err(L, "koid12_set_tess_levels is for __koid12_hull__ shaders");
      return "0";
    }
    if (N == "__c11_atomic_thread_fence" || N == "atomic_thread_fence") {
      int64_t O = 0;
      if (C->getNumArgs() != 1 || !memoryOrder(C->getArg(0), O)) {
        err(L, "atomic_thread_fence's memory order must be a constant in device code");
        return "0";
      }
      if (O == 0) return "0";
      return "AllMemoryBarrier()";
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
      if (D11 && FnDone.insert(Name).second) // (the same, on (binding, offset) pointers)
        items().push_back({Name, AT,
                           "uint2 " + Name + "(" + AT + " a, uint size) {\n"
                           "  if (a.m_state.x == 0xffffffffu) return koi_nullp;\n"
                           "  uint sz = (size + 15u) & ~15u;\n"
                           "  uint o = koi_atom_add(a.m_state, sz);\n"
                           "  uint e = koi_atom_or(a.m_state + uint2(0u, 4u), 0u);\n"
                           "  if (o > e || sz > e - o) return koi_nullp;\n"
                           "  return a.m_arena + uint2(0u, o - koi_atom_or(a.m_state + uint2(0u, 8u), 0u));\n"
                           "}\n",
                           0, ""});
      else if (FnDone.insert(Name).second)
        items().push_back({Name, AT,
                                 "uint64_t " + Name + "(" + AT + " a, uint size) {\n"
                                 "  if (a.m_state == 0ull) return 0ull;\n"
                                 "  uint sz = (size + 15u) & ~15u;\n"
                                 "  uint o = koi_atom_add(a.m_state, sz);\n"
                                 "  uint e = koi_atom_or(a.m_state + 4ull, 0u);\n"
                                 "  if (o > e || sz > e - o) return 0ull;\n"
                                 "  return a.m_arena - uint64_t(koi_atom_or(a.m_state + 8ull, 0u)) + uint64_t(o);\n"
                                 "}\n",
                                 0, ""});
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
      if (N.rfind("koi_color_attachment_read", 0) == 0) {
        err(L, "'" + N + "' is not supported on " + std::string(bkName()));
        return "float4(0.0f, 0.0f, 0.0f, 0.0f)";
      }
      std::string T = translateTemplate(N, Intr.substr(strlen(NIntrinsic) + 1)), R;
      {
        std::string SwErr;
        T = swizzleTemplate(N, T, C, Ctx, 'h', SwErr);
        if (!SwErr.empty()) err(L, SwErr);
      }
      if (T.find("Wave") != std::string::npos || T.find("koi_wave") != std::string::npos) CurFlags |= FlagSubgroups;
      if (T.find("texture") != std::string::npos) {
        err(L, "'" + N + "' is not supported on " + std::string(bkName()) + " yet");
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
    std::vector<HPtr> PA;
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
        HPtr P = ptr(Arg);
        if (P.Bad) Bad = true;
        if ((P.S == HPtr::Local || P.S == HPtr::Shared) && !sameElem(P.Elem, PT->getPointeeType())) {
          err(Arg->getExprLoc(), "pointer argument points to '" + P.Elem.getAsString() + "' but the parameter to '" +
                                     PT->getPointeeType().getAsString() + "'");
          Bad = true;
        }
        PA.push_back(P);
        if (P.S == HPtr::Local) {
          A.push_back(P.Base);
          A.push_back("int(" + P.Off + ")");
        } else
          A.push_back(P.S == HPtr::Global ? P.Off : "int(" + P.Off + ")");
        continue;
      }
      A.push_back(expr(Arg));
    }
    if (Bad) return "0";
    const FunctionDecl *Def = FD->getDefinition();
    std::string Key, Name = fnName(FD);
    bool AllGlobal = true;
    for (auto &P : PA) {
      if (P.S != HPtr::Global) AllGlobal = false;
      Key += P.S == HPtr::Global ? "G|" : P.S == HPtr::Local ? "L:" + P.ArrType + "|" : "S:" + P.Base + "|";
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
    if (FD->getFormalLinkage() == Linkage::External && (!Def || AllGlobal)) Out.UsedExtern.insert(N);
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
        {"fabsf", "abs"},   {"floorf", "floor"}, {"ceilf", "ceil"},   {"truncf", "trunc"},  {"rintf", "round"},
        {"nearbyintf", "round"}, {"fminf", "min"}, {"fmaxf", "max"}, {"abs", "abs"},
        {"sqrtf", "sqrt"},  {"sinf", "sin"},     {"cosf", "cos"},     {"tanf", "tan"},      {"asinf", "asin"},
        {"acosf", "acos"},  {"atanf", "atan"},   {"atan2f", "atan2"}, {"sinhf", "sinh"},    {"coshf", "cosh"},
        {"tanhf", "tanh"},  {"asinhf", "koi_asinh"}, {"acoshf", "koi_acosh"}, {"atanhf", "koi_atanh"},  {"expf", "exp"},
        {"exp2f", "exp2"},  {"logf", "log"},     {"log2f", "log2"},   {"powf", "pow"},
        {"fabs", "abs"},    {"floor", "floor"},  {"ceil", "ceil"},    {"trunc", "trunc"},   {"sqrt", "sqrt"},
        {"fmin", "min"},    {"fmax", "max"},     {"fmaf", "mad"},     {"fma", "fma"},
        {"ldexpf", "koi_ldexp"}, {"copysignf", "koi_copysign"},
        {"labs", "abs"},    {"llabs", "abs"},
    };
    auto arg = [&](unsigned i) { return i < C->getNumArgs() ? expr(C->getArg(i)) : std::string("0"); };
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
    static const std::map<std::string, std::string> Pred = {
        {"isnan", "int((asuint($0) & 0x7fffffffu) > 0x7f800000u)"},
        {"isinf", "int((asuint($0) & 0x7fffffffu) == 0x7f800000u)"},
        {"isfinite", "int((asuint($0) & 0x7fffffffu) < 0x7f800000u)"},
        {"isnormal", "int(((asuint($0) & 0x7fffffffu) - 0x00800000u) < 0x7f000000u)"},
        {"signbit", "int(asuint($0) >> 31u)"}, {"signbitf", "int(asuint($0) >> 31u)"},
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
    // pointer arguments (frexp, modf, sincos): written after the call
    auto out = [&](unsigned i, const std::string &V) -> std::string {
      if (i >= C->getNumArgs()) return "0";
      const Expr *PA = C->getArg(i);
      HPtr P = ptr(PA);
      if (P.Bad) return "0";
      QualType E = PA->getType()->getPointeeType();
      if (P.S == HPtr::Global) return storeExpr(E, P.Off, V);
      return "(" + localElem(P, "", QualType(), C->getExprLoc()) + " = " + V + ")";
    };
    if (N == "frexpf" || N == "modff") {
      std::string X = tmp(), O = tmp(), Rv = tmp();
      pre("float " + X + " = " + arg(0) + ";");
      pre("float " + O + ";");
      if (N == "frexpf") {
        pre("float " + Rv + " = koi_frexp_m(" + X + ", " + O + ");");
        pre(out(1, "int(" + O + ")") + ";");
      } else {
        // (exact, without modf: vkd3d-proton's translation of it is off on lavapipe)
        pre(O + " = trunc(" + X + ");");
        pre("float " + Rv + " = isinf(" + X + ") ? asfloat(asuint(" + X + ") & 0x80000000u) : " + X + " - " + O + ";");
        pre(out(1, O) + ";");
      }
      R = Rv;
      return true;
    }
    if (N == "sincosf") {
      std::string X = tmp();
      pre("float " + X + " = " + arg(0) + ";");
      pre(out(1, "sin(" + X + ")") + ";");
      R = out(2, "cos(" + X + ")");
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
        pre(PT() + " " + V + " = " + ptrValue(A) + ";");
        if (D11) { // (the address: the binding's allocation's, from the constant buffer, plus the offset)
          std::string B = tmp(), Lo = tmp();
          pre("uint2 " + B + " = koi_pbase(" + V + ".x);");
          pre("uint " + Lo + " = " + B + ".x + " + V + ".y;");
          Words.push_back(Lo);
          Words.push_back("(" + B + ".y + uint(" + Lo + " < " + V + ".y))");
        } else {
          Words.push_back("uint(" + V + ")");
          Words.push_back("uint(" + V + " >> 32)");
        }
        continue;
      }
      if (strchr("fFeEgGaA", Conv)) {
        const Expr *V = A;
        if (auto *IC = dyn_cast<ImplicitCastExpr>(skipParens(V)); IC && IC->getCastKind() == CK_FloatingCast)
          V = IC->getSubExpr();
        std::string T = tmp();
        pre("uint " + T + " = asuint(float(" + expr(V) + "));");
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
    printRecord(Id, {"koi_nwg.x", "koi_wid.x", "koi_wid.y", "koi_wid.z", "koi_lid.x", "koi_lid.y", "koi_lid.z", "0u", "0u"});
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
    if (auto *C = dyn_cast<CallExpr>(E)) {
      if (auto *FD = C->getDirectCallee(); FD && FD->getName() == "printf") {
        devicePrintf(C);
        return;
      }
      if (auto *FD = C->getDirectCallee(); FD && FD->getName() == (D11 ? "__koi_hlsl11" : "__koi_hlsl")) {
        inlineHlsl(C);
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
    std::string S = expr(E);
    if (S != "0" && !S.empty()) pre(S + ";");
  }

  // ---- inline HLSL (koid12_hlsl statements)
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
  std::string hlslName(const std::string &N, const CallExpr *C, SourceLocation L) {
    if (const VarDecl *VD = varInScope(N, C)) {
      QualType T = VD->getType();
      if (isHandleType(T)) return name(VD);
      if (T->isPointerType()) {
        auto P = PtrVars.find(VD);
        if (P == PtrVars.end() || P->second.Bad || P->second.S != HPtr::Global) {
          err(L, "'$" + N + "' points to local or workgroup memory: inline HLSL reads it as $" + N + "[i]");
          return "0";
        }
        return P->second.Off; // the address (koi_gload<T>($p + ...), koi_gstore)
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
      if (auto *RD = dyn_cast<RecordDecl>(D); RD && RD->getDefinition()) return type(Ctx.getRecordType(RD->getDefinition()), L);
      if (auto *FD = dyn_cast<FunctionDecl>(D)) {
        Kind K = kindOf(FD);
        if (K != KDevice && K != KHostDevice) {
          err(L, "'$" + N + "' is not a device function");
          return "0";
        }
        if (std::string X = crossBackendCall(FD, bk()); !X.empty()) {
          err(L, X);
          return "0";
        }
        for (auto *P : FD->parameters())
          if (P->getType()->isPointerType() || hasAnnotation(FD, NIntrinsic)) {
            err(L, "'$" + N + "' cannot be called from inline HLSL (" +
                       (hasAnnotation(FD, NIntrinsic) ? "it is a Koi built-in; use the HLSL one" : "it has pointer parameters") + ")");
            return "0";
          }
        const FunctionDecl *Def = FD->getDefinition();
        std::string Name = fnName(FD);
        if (Def && InstDone.insert(Name).second) Queue.push_back({Def, {}, Name});
        if (FD->getFormalLinkage() == Linkage::External) Out.UsedExtern.insert(FD->getName().str());
        CurDeps.insert(Name);
        return Name;
      }
    }
    err(L, "'$" + N + "' does not name a parameter, local variable, built-in, constant, type or device function here");
    return "0";
  }
  // koid12_hlsl("..."): the text, substituted, as statements here. A
  // pointer $p to global memory is its address; $p[i] reads element i (of
  // any pointer); writes go through koi_gstore<T>(address, value).
  void inlineHlsl(const CallExpr *C) {
    SourceLocation L = C->getExprLoc();
    const Expr *A = C->getNumArgs() == 1 ? C->getArg(0)->IgnoreParenImpCasts() : nullptr;
    auto *SL = dyn_cast_or_null<StringLiteral>(A);
    if (!SL) {
      err(L, std::string(D11 ? "koid11_hlsl" : "koid12_hlsl") + " takes a string literal");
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
          err(L, "'$' in inline HLSL must name something ($$ is a literal $)");
          return R;
        }
        const VarDecl *VD = varInScope(N, C);
        if (VD && VD->getType()->isPointerType() && !isHandleType(VD->getType()) && E < T.size() && T[E] == '[') {
          auto P = PtrVars.find(VD);
          if (P == PtrVars.end() || P->second.Bad) {
            err(L, "inline HLSL cannot index '$" + N + "': it has no value here");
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
            err(L, "unclosed '[' in inline HLSL");
            return R;
          }
          std::string Idx = "int(" + Subst(T.substr(E + 1, B - E - 1)) + ")";
          Lines Saved;
          Saved.swap(Pre);
          R += deref(P->second, Idx, Ctx.IntTy, VD->getType()->getPointeeType(), L);
          Saved.swap(Pre);
          for (auto &S : Saved) pre(S);
          K = B + 1;
          continue;
        }
        R += hlslName(N, C, L);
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
    if (S->getBeginLoc().isValid()) StmtLoc = S->getBeginLoc();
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
      line(O, D, Bp() + "if (" + C + ")");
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
        line(O, D, Lp() + "while (" + C + ")");
        block(W->getBody(), D, O);
      } else {
        line(O, D, Lp() + "while (true) {");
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
        line(O, D, Lp() + "do");
        block(DW->getBody(), D, O);
        line(O, D, "while (" + C + ");");
      } else {
        // (a continue in the body must still test the condition)
        std::string First = "t_first" + std::to_string(TmpN++);
        line(O, D, "bool " + First + " = true;");
        line(O, D, Lp() + "while (true) {");
        line(O, D + 1, "if (!" + First + ") {");
        for (auto &L : CP) line(O, D + 2, L);
        line(O, D + 2, "if (!" + C + ") break;");
        line(O, D + 1, "}");
        line(O, D + 1, First + " = false;");
        block(DW->getBody(), D + 1, O);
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
      if (F->getInc()) {
        Lines Saved;
        Saved.swap(Pre);
        effect(F->getInc());
        Saved.swap(Pre);
        IP = Saved;
      }
      if (CP.empty() && IP.size() <= 1) {
        std::string Inc = IP.empty() ? "" : IP[0].substr(0, IP[0].size() - 1);
        if (Inc.find(';') == std::string::npos) {
          line(O, D + 1, Lp() + "for (; " + C + "; " + Inc + ")");
          block(F->getBody(), D + 1, O);
          line(O, D, "}");
          return;
        }
      }
      std::string First = "t_first" + std::to_string(TmpN++);
      line(O, D + 1, "bool " + First + " = true;");
      line(O, D + 1, Lp() + "while (true) {");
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
      std::string V = CurRet->isPointerType() ? ptrValue(R->getRetValue()) : initValue(R->getRetValue(), CurRet);
      flushPre(O, D);
      line(O, D, "return " + V + ";");
      return;
    }
    if (isa<BreakStmt>(S)) return line(O, D, "break;");
    if (isa<ContinueStmt>(S)) return line(O, D, continueStmt(S));
    if (isa<NullStmt>(S)) return;
    if (auto *SW = dyn_cast<SwitchStmt>(S)) {
      std::string C = expr(SW->getCond());
      flushPre(O, D);
      // (Direct3D 11: vkd3d-shader allows no continue in a switch, so one
      // sets a flag and breaks, and the switch continues after)
      std::string Flag;
      if (D11) {
        bool Any = false;
        std::string F = "t_cont" + std::to_string(TmpN++);
        for (auto *Ch : SW->getBody()->children()) scanCont(Ch, F, Any);
        if (Any) Flag = F, line(O, D, "bool " + F + " = false;");
      }
      line(O, D, "switch (" + C + ") {");
      if (auto *CS = dyn_cast<CompoundStmt>(SW->getBody()))
        for (auto *B : CS->body()) switchItem(B, D + 1, O);
      else
        switchItem(SW->getBody(), D + 1, O);
      if (D11) line(O, D + 1, "break;"); // (vkd3d-shader: the last case can't fall off the end)
      line(O, D, "}");
      if (!Flag.empty()) line(O, D, "if (" + Flag + ") " + continueStmt(SW));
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
  // Direct3D 11's continues in switches: each continue (and switch) in a
  // switch, outside loops in it, maps to the innermost such switch's flag.
  std::map<const Stmt *, std::string> ContFlag;
  void scanCont(const Stmt *S, const std::string &F, bool &Any) {
    if (!S || isa<ForStmt>(S) || isa<WhileStmt>(S) || isa<DoStmt>(S)) return;
    if (isa<ContinueStmt>(S) || isa<SwitchStmt>(S)) ContFlag[S] = F;
    if (isa<ContinueStmt>(S)) Any = true;
    for (auto *Ch : S->children()) scanCont(Ch, F, Any);
  }
  // What continue (or a switch's continue after it) is at S.
  std::string continueStmt(const Stmt *S) {
    auto It = ContFlag.find(S);
    return It == ContFlag.end() ? "continue;" : "{ " + It->second + " = true; break; }";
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
    // (in braces when it declares temporaries: HLSL, like C++, won't jump
    // to a later case past a declaration)
    Lines B;
    stmt(S, D + 2, B);
    bool Temps = !isa<DeclStmt>(S) && !isa<CompoundStmt>(S) && B.size() > 1;
    if (Temps) line(O, D + 1, "{");
    for (auto &L : B) O.push_back(Temps ? L : L.substr(2));
    if (Temps) line(O, D + 1, "}");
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
      HPtr P = ptr(VD->getInit());
      if (P.Bad) return;
      flushPre(O, D);
      PtrVars[VD] = P;
      PtrVars[VD].Elem = T->getPointeeType();
      if (P.S == HPtr::Global) line(O, D, PT() + " " + N + " = " + P.Off + ";");
      else line(O, D, "int " + N + " = " + P.Off + ";");
      PtrVars[VD].Off = N;
      return;
    }
    std::string Init = VD->getInit() ? initDecl(VD->getInit(), T) : zero(T, L);
    flushPre(O, D);
    if (AddrTaken.count(VD) && !T->isArrayType()) {
      line(O, D, type(T, L) + " " + N + "[1] = {" + Init + "};");
      return;
    }
    line(O, D, decl(T, N, L) + " = " + Init + ";");
  }

  void collectSharedAddr(const Stmt *S) {
    if (!S) return;
    if (auto *UO = dyn_cast<UnaryOperator>(S); UO && UO->getOpcode() == UO_AddrOf)
      if (auto *DR = dyn_cast<DeclRefExpr>(skipParens(UO->getSubExpr())))
        if (auto *VD = dyn_cast<VarDecl>(DR->getDecl()); VD && hasAnnotation(VD, NWorkgroup) && !VD->getType()->isArrayType())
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

  // ---- device functions
  void deviceFn(const FunctionDecl *FD) {
    if (FD->getFormalLinkage() != Linkage::External) return; // static: emitted when called
    std::vector<HPtr> PA;
    for (auto *P : FD->parameters())
      if (P->getType()->isPointerType()) {
        HPtr G;
        G.S = HPtr::Global;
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
        // (vkd3d-shader 2.2 lowers a storage texture's stores only on the
        // global itself: through a copy or a parameter it fails)
        if (D11 && handleHlsl(P).compare(0, 2, "RW") == 0)
          err(P->getLocation(), "storage textures can't be passed to device functions on Direct3D 11 (use them in "
                                "the kernel or shader that takes them)");
        Params += (Params.empty() ? "" : ", ") + handleHlsl(P) + " " + PN;
        continue;
      }
      if (T->isPointerType()) {
        HPtr A = K < Rq.Args.size() ? Rq.Args[K] : HPtr();
        ++K;
        HPtr V;
        V.Elem = T->getPointeeType();
        V.S = A.S;
        if (A.S == HPtr::Global) {
          Params += (Params.empty() ? "" : ", ") + PT() + " " + PN;
          V.Off = PN;
        } else if (A.S == HPtr::Local) {
          std::string AT = A.ArrType, Base = ident("a_" + P->getName().str());
          size_t B = AT.find('[');
          Params += (Params.empty() ? "" : ", ") + ("inout " + AT.substr(0, B) + " " + Base + AT.substr(B)) + ", int " + PN;
          for (auto &SN : StructNames)
            if (SN.second == AT.substr(0, B)) CurDeps.insert(SN.second);
          V.Base = Base;
          V.Off = PN;
          V.ArrType = AT;
        } else {
          Params += (Params.empty() ? "" : ", ") + std::string("int ") + PN;
          V.Base = A.Base;
          V.Off = PN;
          CurDeps.insert(A.Base);
        }
        PtrVars[P] = V;
        continue;
      }
      std::string TY = type(T, P->getLocation());
      if (AddrTaken.count(P)) {
        Params += (Params.empty() ? "" : ", ") + decl(T, ident("p_" + P->getName().str()), P->getLocation());
        Prologue += "  " + TY + " " + PN + "[1] = {" + ident("p_" + P->getName().str()) + "};\n";
      } else
        Params += (Params.empty() ? "" : ", ") + decl(T, PN, P->getLocation());
    }
    QualType RQ = FD->getReturnType();
    std::string RT = RQ->isPointerType() ? PT() : type(RQ, FD->getLocation());
    if (RQ->isArrayType()) err(FD->getLocation(), "functions cannot return arrays");
    Lines B;
    if (auto *CS = dyn_cast_or_null<CompoundStmt>(FD->getBody()))
      for (auto *S : CS->body()) stmt(S, 1, B);
    std::string Tail;
    if (RT != "void" && !endsInReturn(FD->getBody()))
      Tail = "  return " + (RQ->isPointerType() ? nullP() : zero(RQ, FD->getLocation())) + ";\n";
    std::string Text = RT + " " + Rq.Name + "(" + Params + ") {\n" + Prologue + join(B) + Tail + "}\n";
    if (isHookPoint(FD)) {
      // A hook point's function, in a slot the runtime replaces with the
      // hook's code (see "hooks" in koi.h), after what that code reads: the
      // uniforms and the slots' heap indices (which kernels set), and
      // sampling the slots.
      std::string PN = FD->getName().str(), D;
      auto It = Out.Hooks.find(PN);
      if (It != Out.Hooks.end()) {
        const HookPoint &H = It->second;
        if (H.UBytes) D += "static float4 koi_hu_" + PN + "[" + std::to_string(H.UBytes / 16) + "];\n";
        if (!H.Buffers.empty()) D += "static float4 koi_hn_" + PN + "[2];\n"; // (buffer slots' lengths, in words)
        for (auto &S : H.Buffers) D += "static " + PT() + " koi_hb_" + PN + "_" + S + ";\n"; // (their addresses)
        for (auto &S : H.Slots) {
          std::string X = PN + "_" + S;
          if (D11) {
            // (registers: each kernel's, which it defines before the items, KOI_HTR_ and KOI_HSR_)
            D += "Texture2D<float4> koi_ht_" + X + " : register(KOI_HTR_" + X + ");\nSamplerState koi_hs_" + X +
                 " : register(KOI_HSR_" + X + ");\n#ifdef KOI_PS\nfloat4 koi_hsample_" + X + "(float2 c) { return koi_ht_" +
                 X + ".Sample(koi_hs_" + X + ", c); }\n#endif\nfloat4 koi_hsamplel_" + X +
                 "(float2 c, float l) { return koi_ht_" + X + ".SampleLevel(koi_hs_" + X + ", c, l); }\n";
            continue;
          }
          D += "static uint koi_ht_" + X + ", koi_hs_" + X + ";\n";
          D += "#if __SHADER_TARGET_STAGE == __SHADER_STAGE_PIXEL\nfloat4 koi_hsample_" + X +
               "(float2 c) {\n  Texture2D<float4> t = ResourceDescriptorHeap[koi_ht_" + X +
               "];\n  SamplerState s = SamplerDescriptorHeap[koi_hs_" + X + "];\n  return t.Sample(s, c);\n}\n#endif\n";
          D += "float4 koi_hsamplel_" + X + "(float2 c, float l) {\n  Texture2D<float4> t = ResourceDescriptorHeap[koi_ht_" +
               X + "];\n  SamplerState s = SamplerDescriptorHeap[koi_hs_" + X + "];\n  return t.SampleLevel(s, c, l);\n}\n";
        }
      }
      Text = D + "/*koi-hook " + PN + " " + Rq.Name + "{*/\n" + Text + "/*}koi-hook*/\n";
    }
    CurDeps.erase(Rq.Name);
    addItem(&items(), Rq.Name, joinDeps(), Text, CurFlags, locStr(FD->getLocation()));
  }
  void drain() {
    while (!Queue.empty()) {
      Request R = Queue.front();
      Queue.erase(Queue.begin());
      instance(R);
    }
  }

  // ---- kernels
  void unsupported(const FunctionDecl *FD, const std::string &Why) {
    CurErr.clear();
    err(FD->getLocation(), Why);
    if (Strict) return;
    for (auto &E : Out.Kernels)
      if (E.Name == FD->getName()) {
        (D11 ? E.HasD11 : E.HasHlsl) = true;
        (D11 ? E.D11 : E.Hlsl).Flags = FlagBroken;
        (D11 ? E.D11 : E.Hlsl).Body = CurErr;
      }
    CurErr.clear();
  }

  // Whether S, or a function it calls, reads built-in variable N.
  static bool usesBuiltin(const Stmt *S, StringRef N, std::set<const FunctionDecl *> &Seen) {
    if (!S) return false;
    if (auto *DR = dyn_cast<DeclRefExpr>(S))
      if (DR->getDecl()->getName() == N) return true;
    if (auto *C = dyn_cast<CallExpr>(S))
      if (const FunctionDecl *F = C->getDirectCallee())
        if (const FunctionDecl *Def = F->getDefinition(); Def && Seen.insert(Def).second && usesBuiltin(Def->getBody(), N, Seen))
          return true;
    for (const Stmt *Ch : S->children())
      if (usesBuiltin(Ch, N, Seen)) return true;
    return false;
  }
  // A shader stage's inputs or outputs: varyings (KOIV<n>), targets
  // (SV_Target<n>) and the system values.
  struct IoVar {
    const FieldDecl *F = nullptr; // null: the whole value (a koi_f32_4)
    std::string Type, Qual;      // HLSL type; interpolation modifiers
    int Loc = -1;                // -1: a system value
    std::string Sem;             // the system value: SV_Position, SV_Depth, SV_Coverage
  };
  bool isF32x4(QualType T) {
    auto *RT = T.getCanonicalType()->getAs<RecordType>();
    return RT && RT->getDecl()->getName() == "koi_f32_4";
  }
  std::vector<IoVar> ioVars(QualType T, bool FragOut, SourceLocation L) {
    std::vector<IoVar> R;
    if (isF32x4(T)) {
      IoVar V;
      V.Type = "float4";
      if (FragOut) V.Loc = 0;
      else V.Sem = "SV_Position";
      R.push_back(V);
      return R;
    }
    auto *RT = T.getCanonicalType()->getAs<RecordType>();
    if (FragOut && (!RT || !vecName(RT->getDecl()).empty()) && !T->isVoidType()) {
      IoVar V; // one target: a scalar or vector
      V.Type = type(T, L);
      V.Loc = 0;
      R.push_back(V);
      return R;
    }
    if (!RT || !vecName(RT->getDecl()).empty()) {
      if (!T->isVoidType()) err(L, "shader inputs and outputs must be koi_f32_4 or structs");
      return R;
    }
    int Loc = 0;
    for (FieldDecl *F : RT->getDecl()->fields()) {
      IoVar V;
      V.F = F;
      V.Type = type(F->getType(), F->getLocation());
      bool Int = V.Type.find("int") != std::string::npos;
      if (FragOut) {
        if (hasOwnAnnotation(F, NFragDepth)) V.Sem = "SV_Depth";
        else if (hasOwnAnnotation(F, NSampleMask)) V.Sem = "SV_Coverage";
        else V.Loc = Loc++;
      } else if (hasOwnAnnotation(F, NPosition)) {
        V.Sem = "SV_Position";
      } else {
        V.Loc = Loc++;
        if (hasOwnAnnotation(F, NFlat) || Int) V.Qual = "nointerpolation ";
        else if (hasOwnAnnotation(F, NLinear)) V.Qual = "noperspective ";
        if (hasOwnAnnotation(F, NCentroid) && V.Qual != "nointerpolation ") V.Qual += "centroid ";
        if (hasOwnAnnotation(F, NSample) && V.Qual != "nointerpolation ") V.Qual += "sample ";
      }
      R.push_back(V);
    }
    return R;
  }
  // The struct declaration of a stage's inputs or outputs, named N.
  std::string ioStruct(const std::string &N, const std::vector<IoVar> &V, bool FragOut) {
    std::string S = "struct " + N + " {\n";
    for (size_t i = 0; i < V.size(); ++i) {
      const IoVar &X = V[i];
      std::string Sem = !X.Sem.empty() ? X.Sem : FragOut ? "SV_Target" + std::to_string(X.Loc) : "KOIV" + std::to_string(X.Loc);
      std::string Ty = X.Sem == "SV_Coverage" ? "uint" : X.Type;
      S += "  " + X.Qual + Ty + " f" + std::to_string(i) + " : " + Sem + ";\n";
    }
    return S + "};\n";
  }

  // A kernel or shader. Root constants (koi.h): a kernel's and a vertex
  // shader's parameters from byte 0 (a vertex shader's below byte 120, where
  // the middle stages' table of argument blocks goes), a fragment shader's
  // from byte 128,
  // each at its C alignment (pointers are 8-byte addresses; textures and
  // samplers 4-byte heap indices), then the print buffer's address; a
  // kernel's grid size (num_workgroups) follows, and a vertex shader's base
  // vertex and instance. Arguments that don't fit go in an argument block
  // in memory, whose address is at the stage's first byte.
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
    // Hull, domain and geometry shaders (Mid) sit between the vertex and
    // pixel shaders: their arguments are always in an argument block, whose
    // address is in a table at the vertex shader's root constants 120-127
    // (hull, domain, geometry), since the root constants are the vertex and
    // pixel shaders'.
    // An amplification shader's are in the fourth block of the table; a
    // mesh shader's root constants are a vertex shader's.
    const bool Mid = Stage == StageTessControl || Stage == StageTessEval || Stage == StageGeometry;
    const bool Amp = Stage == StageTask, Mesh = Stage == StageMesh, Blk = Mid || Amp;
    const unsigned TabIdx = Amp ? 3 : Stage - StageTessControl;
    if (Stage != StageCompute && Stage != StageVertex && Stage != StageFragment && !Mid && !Amp && !Mesh)
      return unsupported(FD, std::string(stageName(Stage)) + " shaders are not supported on Direct3D 12 yet");
    if (D11 && Stage != StageCompute && Stage != StageVertex && Stage != StageFragment)
      return unsupported(FD, std::string(stageName(Stage)) + " shaders are not supported on Direct3D 11");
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
    std::string Wg;
    if (hasAnnotation(FD, NWorkgroupSize, &Wg)) sscanf(Wg.c_str(), "koi_workgroup_size:%u,%u,%u", &K.Wg[0], &K.Wg[1], &K.Wg[2]);
    // Parameters: (name, type, root-constant offset), read in the prologue.
    struct Arg {
      const ParmVarDecl *P;
      unsigned Off;
      bool Ptr;
    };
    std::vector<Arg> Args;
    std::string Prologue, Globals, MainIn, MainSet;
    // (Direct3D 11: a constant buffer, 64 KiB)
    const unsigned Base = Stage == StageFragment && !D11 ? 128 : 0,
                   Limit = D11 ? 65536 : Stage == StageCompute ? RootBytes : Stage == StageVertex || Mesh ? 120 : Base + 128;
    unsigned NPtr = 0;       // Direct3D 11: pointer parameters so far (their bindings, in a launch's static form)
    std::string ConstMask;   // ... and for each, 'r' if const (bound as a shader resource view there) or 'w'

    uint64_t End = Base, ArgsEnd = 0, MaxA = 4;
    unsigned NSlot = 0, NLoc = 0, NHandle = 0, First = 0;
    unsigned NTex = 0, NSamp = 0, NStor = 0; // Direct3D 11: textures, samplers and storage textures so far
    int PosIn = -1; // a fragment shader's input's SV_Position field
    KernelCode KC;
    if (Stage == StageFragment && FD->getNumParams() > 0) {
      // the input: the vertex shader's output, field by field
      const ParmVarDecl *P = FD->getParamDecl(0);
      First = 1;
      QualType T = P->getType();
      std::string GT = type(T, P->getLocation()), PN = name(P), V = AddrTaken.count(P) ? PN + "[0]" : PN;
      K.InputCType = cType(T);
      Prologue += "  " + GT + " " + PN + (AddrTaken.count(P) ? "[1]" : "") + ";\n";
      auto IV = ioVars(T, false, P->getLocation());
      for (size_t j = 0; j < IV.size(); ++j)
        if (IV[j].Sem == "SV_Position") PosIn = (int)j;
      Globals += ioStruct("koi_fin", IV, false) + "static koi_fin koi_in;\n";
      MainIn += ", koi_fin koi_in0";
      MainSet += "  koi_in = koi_in0;\n";
      for (size_t j = 0; j < IV.size(); ++j)
        Prologue += "  " + (IV[j].F ? member(V, T, IV[j].F) : V) + " = koi_in.f" + std::to_string(j) + ";\n";
      if (FD->getNumParams() > 1 && hasOwnAnnotation(FD->getParamDecl(1), NPixelLocal)) {
        err(FD->getParamDecl(1)->getLocation(), "pixel-local storage (__pixel_local__) is not supported on Direct3D 12");
        First = 2;
      }
    }
    // Mesh and amplification shaders' leading parameters: the payload (an
    // amplification shader's first; a mesh shader's when marked
    // __koid12_payload__), then a mesh shader's vertex and index arrays. The
    // stub ignores them; here they are groupshared arrays (the payload a
    // mesh shader reads is main's), copied to the mesh outputs at the end.
    std::string MeshOut, MeshCopy, MeshPayload, MeshTopo;
    unsigned MeshMaxV = 0, MeshMaxP = 0;
    if (Amp || Mesh) {
      auto lead = [&](unsigned i, const char *What) -> QualType {
        const ParmVarDecl *P = i < FD->getNumParams() ? FD->getParamDecl(i) : nullptr;
        if (!P || !P->getType()->isPointerType()) {
          err(P ? P->getLocation() : FD->getLocation(), std::string(What));
          return QualType();
        }
        return P->getType()->getPointeeType().getUnqualifiedType();
      };
      auto bind = [&](unsigned i, const std::string &Base, QualType E, HPtr::Space Sp) {
        HPtr G;
        G.S = Sp;
        G.Base = Base;
        G.Off = "0";
        G.Elem = E;
        G.ArrType = type(E, FD->getLocation()) + "[1]";
        PtrVars[FD->getParamDecl(i)] = G;
        ++K.NLead;
      };
      unsigned i0 = 0;
      bool Payload = Amp || (FD->getNumParams() && hasOwnAnnotation(FD->getParamDecl(0), NPayload));
      if (Payload) {
        QualType E = lead(0, "an amplification shader's first parameter is its payload, a pointer to a struct the "
                             "mesh shaders read (__koid12_payload__ const Payload *)");
        if (!E.isNull()) {
          std::string PT = type(E, FD->getLocation());
          // (an amplification shader's body writes koi_payload_a; DispatchMesh
          // takes a groupshared struct, koi_payload, copied from it)
          if (Amp) Globals += "groupshared " + PT + " koi_payload_a[1];\ngroupshared " + PT + " koi_payload;\n";
          else Globals += "static " + PT + " koi_payload[1];\n", MeshPayload = ", in payload " + PT + " koi_pl0";
          bind(0, Amp ? "koi_payload_a" : "koi_payload", E, Amp ? HPtr::Shared : HPtr::Local);
        }
        i0 = 1;
      }
      if (Mesh) {
        const char *Need = "a mesh shader's parameters start with its outputs: a pointer to its vertex type and one "
                           "to its indices (koi_u32_2 or koi_u32_3), after the payload if any";
        QualType VT = lead(i0, Need), IT = VT.isNull() ? QualType() : lead(i0 + 1, Need);
        std::string MO, IG = IT.isNull() ? "" : type(IT, FD->getLocation());
        if (!annotationArg(FD, NMeshOutput, &MO))
          err(FD->getLocation(), "a mesh shader needs koid12_mesh_output(max_vertices, max_primitives)");
        else if (sscanf(MO.c_str(), "%u,%u", &MeshMaxV, &MeshMaxP) != 2 || !MeshMaxV || !MeshMaxP)
          err(FD->getLocation(), "koid12_mesh_output takes positive integer literals");
        MeshTopo = IG == "uint2" ? "line" : IG == "uint3" ? "triangle" : "";
        if (!IT.isNull() && MeshTopo.empty())
          err(FD->getParamDecl(i0 + 1)->getLocation(), "a mesh shader's indices are koi_u32_2 (lines) or koi_u32_3 "
                                                         "(triangles): Direct3D 12's mesh shaders don't output points");
        if (!VT.isNull() && !MeshTopo.empty() && MeshMaxV && MeshMaxP) {
          std::string VS = std::to_string(MeshMaxV), PS = std::to_string(MeshMaxP);
          auto OV = ioVars(VT, false, FD->getLocation());
          Globals += "groupshared " + type(VT, FD->getLocation()) + " koi_verts[" + VS + "];\ngroupshared " + IG +
                     " koi_prims[" + PS + "];\ngroupshared uint koi_nv, koi_np;\n"
                     "void koi_set_mesh_outputs(uint v, uint p) { koi_nv = v; koi_np = p; }\n" +
                     ioStruct("koi_vout", OV, false);
          MeshOut = ", out vertices koi_vout koi_ov[" + VS + "], out indices " + IG + " koi_oi[" + PS + "]";
          unsigned WG = K.Wg[0] * K.Wg[1] * K.Wg[2];
          std::string Step = "; koi_i += " + std::to_string(WG ? WG : 1) + "u) {\n";
          MeshCopy = "  for (uint koi_i = koi_li0; koi_i < min(koi_nv, " + VS + "u)" + Step + "    koi_vout o;\n";
          for (size_t j = 0; j < OV.size(); ++j)
            MeshCopy += "    o.f" + std::to_string(j) + " = " +
                        (OV[j].F ? member("koi_verts[koi_i]", VT, OV[j].F) : std::string("koi_verts[koi_i]")) + ";\n";
          MeshCopy += "    koi_ov[koi_i] = o;\n  }\n  for (uint koi_i = koi_li0; koi_i < min(koi_np, " + PS + "u)" + Step +
                      "    koi_oi[koi_i] = koi_prims[koi_i];\n  }\n";
          HPtr G;
          G.S = HPtr::Shared, G.Base = "koi_verts", G.Off = "0", G.Elem = VT;
          PtrVars[FD->getParamDecl(i0)] = G;
          G.Base = "koi_prims", G.Elem = IT;
          PtrVars[FD->getParamDecl(i0 + 1)] = G;
          K.NLead += 2;
        }
        i0 += 2;
      }
      First = std::min<unsigned>(i0, FD->getNumParams());
    }
    unsigned MidN = 0;    // a middle stage's input vertices (or control points)
    std::string MidElem;  // their HLSL type
    QualType MidElemT;
    if (Mid) {
      // The input: an array of the previous stage's output (const vout
      // in[3]), copied from main's input patch or primitive (koi_in).
      const ParmVarDecl *P = FD->getNumParams() ? FD->getParamDecl(0) : nullptr;
      const ConstantArrayType *AT = P ? Ctx.getAsConstantArrayType(P->getOriginalType()) : nullptr;
      if (!AT) {
        err(FD->getLocation(), "a geometry, hull or domain shader's first parameter is its input, an array of the "
                               "previous stage's output type (const vout in[3])");
        First = FD->getNumParams();
      } else {
        First = 1;
        MidN = (unsigned)AT->getSize().getZExtValue();
        MidElemT = AT->getElementType().getUnqualifiedType();
        SourceLocation PL = P->getLocation();
        K.InputCType = "const void *";
        K.Wg[0] = MidN; // the vertices per input primitive or patch, for the runtime
        MidElem = type(MidElemT, PL);
        std::string PN = name(P), NS = std::to_string(MidN);
        Prologue += "  " + MidElem + " " + PN + "[" + NS + "];\n";
        auto IV = ioVars(MidElemT, false, PL);
        Globals += ioStruct("koi_min", IV, false) + "static koi_min koi_in[" + NS + "];\n";
        for (unsigned v = 0; v < MidN; ++v) {
          std::string Dst = PN + "[" + std::to_string(v) + "]";
          for (size_t j = 0; j < IV.size(); ++j)
            Prologue += "  " + (IV[j].F ? member(Dst, MidElemT, IV[j].F) : Dst) + " = koi_in[" + std::to_string(v) +
                        "].f" + std::to_string(j) + ";\n";
        }
        HPtr G;
        G.S = HPtr::Local;
        G.Base = PN;
        G.Off = "0";
        G.Elem = MidElemT;
        G.ArrType = MidElem + "[" + NS + "]";
        PtrVars[P] = G;
      }
    }
    for (unsigned i = First; i < FD->getNumParams(); ++i) {
      const ParmVarDecl *P = FD->getParamDecl(i);
      SourceLocation PL = P->getLocation();
      QualType T = P->getType();
      ParamInfo PI;
      PI.Name = P->getName().empty() ? "_" + std::to_string(i) : P->getName().str();
      std::string PN = name(P);
      if (hasOwnAnnotation(P, NVertex) || hasOwnAnnotation(P, NInstance)) {
        // A vertex attribute record: attributes in (KOIA<location>), copied into a local.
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
          std::string GT = type(FT, FL);
          auto In = [&](const std::string &Ty) {
            std::string N = "koi_a" + std::to_string(PI.Offset) + "_" + std::to_string(NLoc);
            Globals += "static " + Ty + " " + N + ";\n";
            MainIn += ", " + Ty + " " + N + "_in : KOIA" + std::to_string(NLoc);
            MainSet += "  " + N + " = " + N + "_in;\n";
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
            std::string Ty = vertexHlsl(RT);
            Prologue += "  " + Dst + " = (" + GT + ")" + In(Ty) + ";\n";
            return;
          }
          static const std::map<std::string, std::string> Plain = {
              {"float", "float32"}, {"float2", "float32x2"}, {"float3", "float32x3"}, {"float4", "float32x4"},
              {"int", "sint32"},    {"int2", "sint32x2"},    {"int3", "sint32x3"},    {"int4", "sint32x4"},
              {"uint", "uint32"},   {"uint2", "uint32x2"},   {"uint3", "uint32x3"},   {"uint4", "uint32x4"},
              {"float16_t2", "float16x2"}, {"float16_t4", "float16x4"}, {"vector<float16_t, 2>", "float16x2"},
              {"vector<float16_t, 4>", "float16x4"}};
          if (auto It = Plain.find(GT); It != Plain.end()) {
            PI.Attrs.push_back({It->second, (unsigned)Off, NLoc});
            std::string In32 = It->second.compare(0, 7, "float16") == 0 ? "float" + It->second.substr(8) : GT;
            Prologue += "  " + Dst + " = (" + GT + ")" + In(In32) + ";\n";
            return;
          }
          if (GT == "float2x2" || GT == "float3x3" || GT == "float4x4") {
            // (a Koi column is an HLSL row)
            unsigned M = GT[5] - '0', Stride = M == 2 ? 8 : 16;
            std::string Rows;
            for (unsigned c = 0; c < M; ++c) {
              PI.Attrs.push_back({"float32x" + std::to_string(M), (unsigned)(Off + c * Stride), NLoc});
              Rows += (c ? ", " : "") + In("float" + std::to_string(M));
            }
            Prologue += "  " + Dst + " = " + GT + "(" + Rows + ");\n";
            return;
          }
          err(FL, "type '" + FT.getAsString() + "' has no vertex format; use a 32-bit scalar, vector or matrix, "
                  "koi_f16_2/4, or koi_vertex_field(format)");
        };
        auto *RT = E->getAs<RecordType>();
        if (RT && !vecInfo(RT->getDecl()) && !RT->getDecl()->getName().starts_with("koi_vertex_")) {
          const ASTRecordLayout &Lay = Ctx.getASTRecordLayout(RT->getDecl());
          unsigned Idx = 0;
          for (FieldDecl *F : RT->getDecl()->fields()) addField(F->getType(), F, Lay.getFieldOffset(Idx++) / 8);
        } else
          addField(E, nullptr, 0);
        HPtr G;
        G.S = HPtr::Local;
        G.Base = V;
        G.Off = "0";
        G.Elem = T->getPointeeType();
        G.ArrType = RTy + "[1]";
        PtrVars[P] = G;
        K.Params.push_back(PI);
        continue;
      }
      if (isHandleType(T) && D11) {
        // A register, in the parameters' order per kind: a texture t64 on
        // (t0-t63 are pointers' views), a sampler s0 on, and a storage
        // texture an unordered access view after the pointers' (its number
        // set below, when they are all known).
        if (std::string X = foreignHandle(P, bk()); !X.empty()) err(PL, X);
        const HandleInfo *H = declHandle(P);
        std::string HT = handleHlsl(P);
        if (!H || !H->Kind) continue;
        PI.Kind = H->Kind;
        PI.CType = "void *";
        PI.Dim = H->Dim;
        PI.Sample = H->Sample;
        PI.Flags = H->Flags;
        std::string G;
        if (H->Kind == PSampler) {
          PI.Offset = NSamp++;
          G = "koi_s" + std::to_string(PI.Offset);
          Globals += HT + " " + G + " : register(s" + std::to_string(PI.Offset) + ");\n";
        } else if (H->Kind == PStorageTexture) {
          PI.Format = H->Format.empty() ? handleFormat(P) : H->Format;
          PI.Offset = NStor++;
          G = "koi_u" + std::to_string(PI.Offset);
          Globals += HT + " " + G + " : register(u@KOIU" + std::to_string(PI.Offset) + "@);\n";
          if (Stage == StageVertex)
            err(PL, "storage textures in vertex shaders are not supported on Direct3D 11 (use a fragment or compute "
                    "shader)");
        } else {
          PI.Offset = NTex++;
          G = "koi_t" + std::to_string(PI.Offset);
          Globals += HT + " " + G + " : register(t" + std::to_string(64 + PI.Offset) + ");\n";
        }
        if (H->Kind == PStorageTexture) // (the global itself: see instance)
          Globals += "#define " + PN + " " + G + "\n";
        else
          Prologue += "  " + HT + " " + PN + " = " + G + ";\n";
        K.Params.push_back(PI);
        continue;
      }
      if (isHandleType(T)) {
        // A heap index: the runtime copies the handle's descriptor into the
        // shader-visible heap for the launch or draw.
        if (std::string X = foreignHandle(P, bk()); !X.empty()) err(PL, X);
        const HandleInfo *H = declHandle(P);
        std::string HT = handleHlsl(P);
        if (!H || !H->Kind) continue;
        PI.Kind = H->Kind;
        PI.CType = "struct koid12__descriptor *";
        PI.Offset = NHandle++;
        PI.Dim = H->Dim;
        PI.Sample = H->Sample;
        PI.Flags = H->Flags;
        if (H->Kind == PStorageTexture) PI.Format = H->Format.empty() ? handleFormat(P) : H->Format;
        uint64_t O = roundUp(4, End);
        KC.Push.push_back({PI.Name, (unsigned)O});
        End = O + 4;
        Prologue += "  " + HT + " " + PN + " = " + (H->Kind == PSampler ? "SamplerDescriptorHeap" : "ResourceDescriptorHeap") +
                    "[$H" + std::to_string(O) + "$];\n";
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
        KC.Push.push_back({PI.Name, (unsigned)O});
        KC.Push.push_back({SI.Name, (unsigned)O + 8});
        End = O + 16;
        std::string AT = type(T, PL);
        Prologue += "  " + AT + " " + PN + ";\n  " + PN + ".m_arena = $A" + std::to_string(O) + ":" +
                    std::to_string(NPtr) + "$;\n  " + PN + ".m_state = $A" + std::to_string(O + 8) + ":" +
                    std::to_string(NPtr + 1) + "$;\n";
        NPtr += 2, ConstMask += "ww";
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
        KC.Push.push_back({PI.Name, (unsigned)O});
        End = O + 8;
        MaxA = std::max<uint64_t>(MaxA, 8);
        HPtr G;
        G.S = HPtr::Global;
        G.Elem = E;
        G.Off = PN;
        PtrVars[P] = G;
        Prologue += "  " + PT() + " " + PN + " = $A" + std::to_string(O) + ":" + std::to_string(NPtr++) + "$;\n";
        ConstMask += E.isConstQualified() ? 'r' : 'w';
        if (D11 && Stage == StageVertex && !E.isConstQualified())
          err(PL, "a vertex shader's pointers are read-only on Direct3D 11 (make it const, or write from a fragment or "
                  "compute shader)");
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
      uint64_t CA = alignOf(T), CS = sizeOf(T);
      uint64_t O = roundUp(std::max<uint64_t>(CA, 1), End);
      PI.Kind = PScalar;
      PI.CType = cType(T);
      PI.Size = (unsigned)CS;
      PI.Align = (unsigned)CA;
      PI.WgslType = type(T, PL);
      PI.Offset = (unsigned)roundUp(CA, ArgsEnd);
      ArgsEnd = PI.Offset + CS;
      MaxA = std::max<uint64_t>(MaxA, CA);
      KC.Push.push_back({PI.Name, (unsigned)O});
      End = O + CS;
      std::string TY = type(T, PL);
      std::string V = "$V" + std::to_string(i) + ":" + std::to_string(O) + "$";
      if (AddrTaken.count(P)) Prologue += "  " + TY + " " + PN + "[1] = {" + V + "};\n";
      else Prologue += "  " + decl(T, PN, PL) + " = " + V + ";\n";
      Args.push_back({P, (unsigned)O, false});
      K.Params.push_back(PI);
    }
    // Hidden parameters for the hook points it reaches (hooks.cpp), which
    // the hook point's item declares and the prologue sets: its uniforms
    // (float4s), its texture slots' heap indices and its buffer slots' addresses.
    std::vector<ParamInfo> HookP;
    hookParams(Out, FD, ArgsEnd, NHandle, HookP, K.Hooks);
    for (auto &P : HookP) {
      if (P.Kind == PBuffer) { // a buffer slot's address, which the hook's helpers (koi.h) read and write through
        uint64_t O = roundUp(8, End);
        KC.Push.push_back({P.Name, (unsigned)O});
        End = O + 8;
        MaxA = std::max<uint64_t>(MaxA, 8);
        Prologue += "  " + P.Name + " = $A" + std::to_string(O) + ":" + std::to_string(NPtr++) + "$;\n";
        ConstMask += D11 && (P.Flags & PFConst) ? 'r' : 'w';
      } else if (P.Kind == PScalar) {
        uint64_t O = roundUp(16, End);
        KC.Push.push_back({P.Name, (unsigned)O});
        End = O + P.Size;
        MaxA = std::max<uint64_t>(MaxA, 16);
        for (unsigned v = 0; v < P.Size / 16; ++v) {
          Prologue += "  " + P.Name + "[" + std::to_string(v) + "] = asfloat(uint4(";
          for (unsigned c = 0; c < 4; ++c)
            Prologue += (c ? ", " : "") + std::string("$H") + std::to_string(O + 16 * v + 4 * c) + "$";
          Prologue += "));\n";
        }
      } else if (D11) { // (a register, after the kernel's own: the hook point's item names it)
        std::string X = P.Name.substr(7);
        Globals += P.Kind == PSampler ? "//koi-hoist #define KOI_HSR_" + X + " s" + std::to_string(NSamp++) + "\n"
                                      : "//koi-hoist #define KOI_HTR_" + X + " t" + std::to_string(64 + NTex++) + "\n";
      } else {
        uint64_t O = roundUp(4, End);
        KC.Push.push_back({P.Name, (unsigned)O});
        End = O + 4;
        Prologue += "  " + P.Name + " = $H" + std::to_string(O) + "$;\n";
      }
      K.Params.push_back(P);
    }
    // the print buffer's address and the grid size (a vertex shader's base
    // vertex and instance), after the arguments; in an argument block when
    // they don't all fit
    uint64_t PrintOff = roundUp(8, End);
    const unsigned Tail = Stage == StageFragment || Mid ? 0 : Stage == StageVertex ? 8 : 12;
    bool Block = Blk || PrintOff + 8 + Tail > Limit;
    if (Blk) // (the print buffer's address is in the block, after the arguments, and an amplification shader's grid)
      KC.ArgsBlock = (unsigned)roundUp(16, PrintOff + 8 + Tail);
    else if (Block) {
      KC.ArgsBlock = (unsigned)roundUp(16, End);
      PrintOff = Base + 8;
    }
    unsigned NwgOff = (unsigned)PrintOff + 8;
    KC.PushSize = Blk ? 0 : NwgOff + Tail;
    KC.PrintOffset = (unsigned)PrintOff;
    const std::string BlockAddr = Blk ? std::string("koi_mid") : "koi_c64(" + std::to_string(Base) + "u)";
    // The prologue reads each argument from the root constants, or from
    // the block (its address at byte 0).
    std::string Pro;
    for (size_t At = 0; At < Prologue.size();) {
      size_t D = Prologue.find('$', At);
      if (D == std::string::npos) {
        Pro += Prologue.substr(At);
        break;
      }
      Pro += Prologue.substr(At, D - At);
      size_t E = Prologue.find('$', D + 1);
      std::string Ref = Prologue.substr(D + 1, E - D - 1);
      if (Ref[0] == 'A' && D11) { // (binding, byte offset); the binding literal in a launch's static form
        unsigned O = (unsigned)atoi(Ref.c_str() + 1), N = (unsigned)atoi(Ref.c_str() + Ref.find(':') + 1);
        Pro += "koi_cptr(" + std::to_string(O) + "u, " + std::to_string(N) + "u)";
      } else if (Ref[0] == 'A') {
        unsigned O = (unsigned)atoi(Ref.c_str() + 1);
        Pro += Block ? "koi_gload<uint64_t>(" + BlockAddr + " + " + std::to_string(O) + "ull)" : "koi_c64(" + std::to_string(O) + "u)";
      } else if (Ref[0] == 'H') {
        unsigned O = (unsigned)atoi(Ref.c_str() + 1);
        Pro += Block ? "koi_gload<uint>(" + BlockAddr + " + " + std::to_string(O) + "ull)" : "koi_c32(" + std::to_string(O) + "u)";
      } else {
        unsigned I = (unsigned)atoi(Ref.c_str() + 1), O = (unsigned)atoi(Ref.c_str() + Ref.find(':') + 1);
        QualType T = FD->getParamDecl(I)->getType();
        Pro += Block ? load(T, 'g', "(" + BlockAddr + " + " + std::to_string(O) + "ull)", FD->getParamDecl(I)->getLocation())
                     : load(T, 'c', std::to_string(O) + "u", FD->getParamDecl(I)->getLocation());
        if (!Pre.empty()) { // (an array argument: read by a statement)
          std::string P2;
          for (auto &S : Pre) P2 += "  " + S + "\n";
          Pre.clear();
          size_t LS = Pro.rfind('\n', Pro.size() - 1);
          Pro.insert(LS == std::string::npos ? 0 : LS + 1, P2);
        }
      }
      At = E + 1;
    }
    Lines B;
    if (auto *CS = dyn_cast_or_null<CompoundStmt>(FD->getBody()))
      for (auto *S : CS->body()) stmt(S, 1, B);
    if (Mid) {
      // koi_entry is the body; main copies the input patch or primitive into
      // koi_in. A hull shader's main returns its control point, and its
      // patch constant function runs the body once per control point too,
      // keeping the tessellation levels koid12_set_tess_levels set; a domain
      // shader's returns its vertex; a geometry shader's appends each
      // emitted vertex to its stream (koi_emit).
      SourceLocation FL = FD->getLocation();
      QualType RT = FD->getReturnType();
      std::string GT = RT->isVoidType() ? "void" : type(RT, FL), Writes, NS = std::to_string(MidN);
      K.RetCType = RT->isVoidType() ? "" : cType(RT);
      const bool Gs = Stage == StageGeometry;
      if (Gs && !RT->isVoidType()) err(FL, "a geometry shader returns void; it emits vertices with koid12_emit_vertex");
      if (!Gs && RT->isVoidType()) err(FL, "a hull or domain shader returns its output control point or vertex");
      QualType OT = Gs ? EmitType : RT;
      if (Gs && EmitType.isNull()) err(FL, "a geometry shader emits vertices with koid12_emit_vertex(v)");
      std::string Outs;
      if (!OT.isNull() && !OT->isVoidType()) {
        auto OV = ioVars(OT, false, FL);
        Outs = ioStruct("koi_vout", OV, false);
        Writes += "  koi_vout o;\n";
        for (size_t j = 0; j < OV.size(); ++j)
          Writes += "  o.f" + std::to_string(j) + " = " + (OV[j].F ? member("r", OT, OV[j].F) : "r") + ";\n";
      }
      std::string SysSet = "  koi_mid = koi_gload<uint64_t>(koi_c64(120u) + " +
                           std::to_string(8 * TabIdx) + "ull);\n  koi_print_addr = "
                           "koi_gload<uint64_t>(koi_mid + " + std::to_string(PrintOff) + "ull);\n  koi_pid = koi_pid0;\n"
                           "  for (uint koi_j = 0u; koi_j < " + NS + "u; ++koi_j) koi_in[koi_j] = koi_ip[koi_j];\n";
      std::string Ret;
      if (GT != "void" && !endsInReturn(FD->getBody())) Ret = "  return " + zero(RT, FL) + ";\n";
      const std::string Root = "[RootSignature(KOI_ROOT_SIGNATURE)]\n";
      if (Gs) {
        const char *In = MidN == 1 ? "point" : MidN == 2 ? "line" : MidN == 3 ? "triangle" : MidN == 4 ? "lineadj"
                         : MidN == 6 ? "triangleadj" : nullptr;
        if (MidN && !In)
          err(FL, "a geometry shader's input has 1 (points), 2 (lines), 3 (triangles), 4 (lines with adjacency) or "
                  "6 vertices (triangles with adjacency)");
        std::string O, Prim, Stream = "TriangleStream";
        unsigned Max = 0;
        if (!annotationArg(FD, NGeometryOutput, &O)) {
          err(FL, "a geometry shader needs koid12_geometry_output(primitive, max_vertices), such as "
                  "koid12_geometry_output(triangle_strip, 4)");
        } else {
          size_t Comma = O.find(',');
          Prim = O.substr(0, Comma);
          if (Comma != std::string::npos) Max = (unsigned)atoi(O.c_str() + Comma + 1);
          if (Prim == "points") Stream = "PointStream";
          else if (Prim == "line_strip") Stream = "LineStream";
          else if (Prim != "triangle_strip")
            err(FL, "koid12_geometry_output's primitive is points, line_strip or triangle_strip");
          if (!Max) err(FL, "koid12_geometry_output's max_vertices must be a positive integer literal");
        }
        std::string ST = Stream + "<koi_vout>";
        KC.Decls = Globals + Outs;
        if (!OT.isNull())
          KC.Decls += "void koi_emit(inout " + ST + " koi_stream, " + type(OT, FL) + " r) {\n" + Writes +
                      "  koi_stream.Append(o);\n}\n";
        KC.Body = "void koi_entry(inout " + ST + " koi_stream) {\n" + Pro + join(B) + "}\n" + Root + "[maxvertexcount(" +
                  std::to_string(Max ? Max : 1) + ")]\nvoid main(" + (In ? In : "triangle") + " koi_min koi_ip[" + NS +
                  "], uint koi_pid0 : SV_PrimitiveID, inout " + ST + " koi_stream) {\n" + SysSet +
                  "  koi_entry(koi_stream);\n}\n";
      } else {
        // The layout: koid12_tess_layout(domain, spacing, winding), on the
        // hull shader (D3D12 takes it there) and the domain shader (whose
        // domain must be the same).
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
          err(FL, "koid12_tess_layout takes a domain (triangles, quads, isolines), a spacing (equal_spacing, "
                  "fractional_even_spacing, fractional_odd_spacing) and a winding (cw, ccw)");
        const bool Tri = Dom == "triangles", Quad = Dom == "quads";
        const std::string HD = Tri ? "tri" : Quad ? "quad" : "isoline";
        std::string Pc = std::string("struct koi_hpc {\n  float e[") + (Tri ? "3" : Quad ? "4" : "2") +
                         "] : SV_TessFactor;\n" + (Tri ? "  float i : SV_InsideTessFactor;\n" : Quad ? "  float i[2] : "
                         "SV_InsideTessFactor;\n" : "") + "};\n";
        KC.Decls = Globals + Outs + Pc;
        std::string Entry = GT + " koi_entry() {\n" + Pro + join(B) + Ret + "}\n";
        if (Stage == StageTessControl) {
          // (Koi's counter-clockwise is clockwise as D3D sees it: see
          // koid12__gpipeline)
          std::string Part = Sp == "equal_spacing" ? "integer" : Sp == "fractional_even_spacing" ? "fractional_even"
                                                                                                    : "fractional_odd";
          std::string Topo = !Tri && !Quad ? "line" : Wi == "ccw" ? "triangle_cw" : "triangle_ccw";
          std::string Fill = "  p.e[0] = koi_tlo.x;\n  p.e[1] = koi_tlo.y;\n";
          if (Tri || Quad) Fill += "  p.e[2] = koi_tlo.z;\n";
          if (Quad) Fill += "  p.e[3] = koi_tlo.w;\n  p.i[0] = koi_tli.x;\n  p.i[1] = koi_tli.y;\n";
          if (Tri) Fill += "  p.i = koi_tli.x;\n";
          KC.Decls += "static float4 koi_tlo;\nstatic float2 koi_tli;\n"
                      "void koi_set_tess_levels(float4 o, float2 i) { koi_tlo = o; koi_tli = i; }\n";
          KC.Body = Entry + "koi_hpc koi_pcf(InputPatch<koi_min, " + NS + "> koi_ip, uint koi_pid0 : SV_PrimitiveID) {\n" +
                    SysSet + "  koi_tlo = float4(0.0f, 0.0f, 0.0f, 0.0f);\n  koi_tli = float2(0.0f, 0.0f);\n"
                    "  for (uint koi_c = 0u; koi_c < " + NS + "u; ++koi_c) {\n    koi_cpid = koi_c;\n    koi_entry();\n"
                    "  }\n  koi_hpc p;\n" + Fill + "  return p;\n}\n" + Root + "[domain(\"" + HD + "\")]\n[partitioning(\"" +
                    Part + "\")]\n[outputtopology(\"" + Topo + "\")]\n[outputcontrolpoints(" + NS + ")]\n"
                    "[patchconstantfunc(\"koi_pcf\")]\nkoi_vout main(InputPatch<koi_min, " + NS + "> koi_ip, uint koi_cp0 : "
                    "SV_OutputControlPointID, uint koi_pid0 : SV_PrimitiveID) {\n" + SysSet + "  koi_cpid = koi_cp0;\n" +
                    (GT == "void" ? "  koi_entry();\n  koi_vout o = (koi_vout)0;\n" : "  " + GT + " r = koi_entry();\n" + Writes) +
                    "  return o;\n}\n";
        } else {
          KC.Body = Entry + Root + "[domain(\"" + HD + "\")]\nkoi_vout main(koi_hpc koi_pc0, " + (Tri ? "float3" : "float2") +
                    " koi_tc0 : SV_DomainLocation, const OutputPatch<koi_min, " + NS + "> koi_ip, uint koi_pid0 : "
                    "SV_PrimitiveID) {\n" + SysSet + "  koi_tc = " + (Tri ? "koi_tc0" : "float3(koi_tc0, 0.0f)") + ";\n" +
                    (GT == "void" ? "  koi_entry();\n  koi_vout o = (koi_vout)0;\n" : "  " + GT + " r = koi_entry();\n" + Writes) +
                    "  return o;\n}\n";
        }
      }
    } else if (Amp || Mesh) {
      // The body is koi_entry, between barriers: a mesh shader's main then
      // sets the output counts koid12_set_mesh_outputs gave and copies the
      // groupshared vertices and indices out; an amplification shader's
      // copies its payload and dispatches the grid koid12_dispatch_mesh gave.
      SourceLocation FL = FD->getLocation();
      if (!FD->getReturnType()->isVoidType()) err(FL, "mesh and amplification shaders return void");
      std::string WG = std::to_string(K.Wg[0] * K.Wg[1] * K.Wg[2]) + "u";
      std::string Set = "  koi_gid = koi_gid0;\n  koi_lid = koi_lid0;\n  koi_wid = koi_wid0;\n  koi_li = koi_li0;\n";
      if (Amp) {
        std::string N = std::to_string(PrintOff + 8);
        Set += "  koi_mid = koi_gload<uint64_t>(koi_c64(120u) + 24ull);\n  koi_print_addr = koi_gload<uint64_t>(koi_mid + " +
               std::to_string(PrintOff) + "ull);\n  koi_nwg = uint3(koi_gload<uint>(koi_mid + " + N +
               "ull), koi_gload<uint>(koi_mid + " + std::to_string(PrintOff + 12) + "ull), koi_gload<uint>(koi_mid + " +
               std::to_string(PrintOff + 16) + "ull));\n";
      } else {
        Set += "  koi_print_addr = koi_c64(" + std::to_string(PrintOff) + "u);\n  koi_nwg = uint3(koi_c32(" +
               std::to_string(NwgOff) + "u), koi_c32(" + std::to_string(NwgOff + 4) + "u), koi_c32(" +
               std::to_string(NwgOff + 8) + "u));\n";
        if (!MeshPayload.empty()) Set += "  koi_payload[0] = koi_pl0;\n";
      }
      Set += "  KOI_WG_ZERO(koi_li0, " + WG + ")\n";
      const std::string Sys = "uint3 koi_gid0 : SV_DispatchThreadID, uint3 koi_lid0 : SV_GroupThreadID, uint3 koi_wid0 : "
                              "SV_GroupID, uint koi_li0 : SV_GroupIndex";
      const std::string Threads = "[numthreads(" + std::to_string(K.Wg[0]) + ", " + std::to_string(K.Wg[1]) + ", " +
                                  std::to_string(K.Wg[2]) + ")]\n";
      std::string Entry = "void koi_entry() {\n" + Pro + join(B) + "}\n[RootSignature(KOI_ROOT_SIGNATURE)]\n";
      if (Amp) {
        KC.Decls = Globals + "groupshared uint3 koi_dm;\n"
                             "void koi_dispatch_mesh(uint x, uint y, uint z) { koi_dm = uint3(x, y, z); }\n";
        KC.Body = Entry + Threads + "void main(" + Sys + ") {\n" + Set +
                  "  if (koi_li0 == 0u) koi_dm = uint3(0u, 0u, 0u);\n  GroupMemoryBarrierWithGroupSync();\n"
                  "  koi_entry();\n  GroupMemoryBarrierWithGroupSync();\n"
                  "  if (koi_li0 == 0u) koi_payload = koi_payload_a[0];\n  GroupMemoryBarrierWithGroupSync();\n"
                  "  DispatchMesh(koi_dm.x, koi_dm.y, koi_dm.z, koi_payload);\n}\n";
      } else {
        KC.Decls = Globals;
        KC.Body = Entry + "[outputtopology(\"" + (MeshTopo.empty() ? "triangle" : MeshTopo) + "\")]\n" + Threads +
                  "void main(" + Sys + MeshOut + MeshPayload + ") {\n" + Set +
                  "  if (koi_li0 == 0u) { koi_nv = 0u; koi_np = 0u; }\n  GroupMemoryBarrierWithGroupSync();\n"
                  "  koi_entry();\n  GroupMemoryBarrierWithGroupSync();\n  SetMeshOutputCounts(min(koi_nv, " +
                  std::to_string(MeshMaxV) + "u), min(koi_np, " + std::to_string(MeshMaxP) + "u));\n" + MeshCopy + "}\n";
      }
    } else if (Stage != StageCompute) {
      // The body becomes koi_entry, which main calls before writing the
      // outputs.
      QualType RT = FD->getReturnType();
      std::string GT = RT->isVoidType() ? "void" : type(RT, FD->getLocation()), Writes, OutT = "void";
      K.RetCType = RT->isVoidType() ? "" : cType(RT);
      unsigned NT = 0;
      int KeepAt = -1; // (a pixel shader's first color output)
      if (!RT->isVoidType()) {
        auto OV = ioVars(RT, Stage == StageFragment, FD->getLocation());
        OutT = Stage == StageFragment ? "koi_fout" : "koi_vout";
        Globals += ioStruct(OutT, OV, Stage == StageFragment);
        Writes += "  " + OutT + " o;\n";
        for (size_t j = 0; j < OV.size(); ++j) {
          std::string Src = OV[j].F ? member("r", RT, OV[j].F) : "r";
          Writes += "  o.f" + std::to_string(j) + " = " + (OV[j].Sem == "SV_Coverage" ? "(uint)" : "") + Src + ";\n";
          if (OV[j].Sem.empty() && KeepAt < 0) KeepAt = (int)j;
          if (OV[j].Sem.empty()) ++NT;
        }
        Writes += "  return o;\n";
      }
      if (Stage == StageFragment) K.NTargets = NT;
      std::string Sys, SysSet = D11 ? "" : "  koi_print_addr = koi_c64(" + std::to_string(PrintOff) + "u);\n";
      if (Stage == StageVertex) {
        Sys = "uint koi_vid0 : SV_VertexID, uint koi_iid0 : SV_InstanceID";
        SysSet += "  koi_vid = koi_vid0 + koi_c32(" + std::to_string(NwgOff) + "u);\n  koi_iid = koi_iid0 + koi_c32(" +
                  std::to_string(NwgOff + 4) + "u);\n";
      } else {
        std::set<const FunctionDecl *> Seen;
        bool Sid = usesBuiltin(FD->getBody(), "__koi_builtin_sample_index", Seen);
        Seen.clear();
        bool Smi = usesBuiltin(FD->getBody(), "__koi_builtin_sample_mask", Seen);
        Sys = PosIn >= 0 ? "bool koi_ff0 : SV_IsFrontFace" : "float4 koi_fc0 : SV_Position, bool koi_ff0 : SV_IsFrontFace";
        SysSet += (PosIn >= 0 ? "  koi_fc = koi_in0.f" + std::to_string(PosIn) + ";\n" : "  koi_fc = koi_fc0;\n") +
                  "  koi_ff = koi_ff0;\n";
        if (Sid) Sys += ", uint koi_sid0 : SV_SampleIndex", SysSet += "  koi_sid = koi_sid0;\n";
        if (Smi) Sys += ", uint koi_smi0 : SV_Coverage", SysSet += "  koi_smi = koi_smi0;\n";
        Seen.clear();
        if (usesBuiltin(FD->getBody(), "__koi_builtin_primitive_id", Seen))
          Sys += ", uint koi_pid0 : SV_PrimitiveID", SysSet += "  koi_pid = koi_pid0;\n";
        // (the input struct's own SV_Position is the same value)
        size_t At = MainIn.find(", koi_fin koi_in0");
        if (At != std::string::npos) MainIn.erase(At, 17), Sys = "koi_fin koi_in0, " + Sys;
        // Direct3D 11: a pixel shader that reads none of its inputs has its
        // first color depend on SV_Position, which can't be folded away and
        // never changes it (through DXVK, lavapipe crashed drawing more than
        // one triangle with a pixel shader that read nothing).
        Seen.clear();
        bool Fc = usesBuiltin(FD->getBody(), "__koi_builtin_frag_coord", Seen);
        Seen.clear();
        bool Ff = usesBuiltin(FD->getBody(), "__koi_builtin_front_facing", Seen);
        Seen.clear();
        bool Pid = usesBuiltin(FD->getBody(), "__koi_builtin_primitive_id", Seen);
        const ParmVarDecl *In0 = FD->getNumParams() ? FD->getParamDecl(0) : nullptr;
        if (D11 && !Fc && !Ff && !Pid && !Sid && !Smi && (!In0 || !In0->isReferenced()) && KeepAt >= 0)
          Writes.insert(Writes.rfind("  return o;"), "  o.f" + std::to_string(KeepAt) +
                                                       " *= koi_fc.x == koi_fc.x ? 1 : 0; /* (always 1) */\n");
      }
      std::string Ret;
      if (GT != "void" && !endsInReturn(FD->getBody())) Ret = "  return " + zero(RT, FD->getLocation()) + ";\n";
      KC.Decls = (D11 ? d11Header(KC, ConstMask) : "") + Globals +
                 (Stage != StageFragment ? ""
                  : D11 ? "void koi_discard() { discard; }\n" // (vkd3d-shader takes no empty macro parameter list)
                        : "#define koi_discard() discard\n");
      KC.Body = GT + " koi_entry() {\n" + Pro + join(B) + Ret + "}\n" +
                (D11 ? "" : "[RootSignature(KOI_ROOT_SIGNATURE)]\n") + OutT +
                " main(" + Sys + MainIn + ") {\n" + SysSet +
                MainSet + (GT == "void" ? "  koi_entry();\n" : "  " + GT + " r = koi_entry();\n" + Writes) + "}\n";
    } else if (D11) {
      KC.Decls = d11Header(KC, ConstMask) + Globals + "[numthreads(" + std::to_string(K.Wg[0]) + ", " +
                 std::to_string(K.Wg[1]) + ", " + std::to_string(K.Wg[2]) + ")]\n";
      KC.Body = "void main(uint3 koi_gid0 : SV_DispatchThreadID, uint3 koi_lid0 : SV_GroupThreadID, uint3 koi_wid0 : "
                "SV_GroupID, uint koi_li0 : SV_GroupIndex) {\n"
                "  koi_gid = koi_gid0;\n  koi_lid = koi_lid0;\n  koi_wid = koi_wid0;\n  koi_li = koi_li0;\n"
                "  koi_nwg = uint3(koi_c32(" + std::to_string(NwgOff) + "u), koi_c32(" + std::to_string(NwgOff + 4) +
                "u), koi_c32(" + std::to_string(NwgOff + 8) + "u));\n"
                "  KOI_WG_ZERO(koi_li0, " + std::to_string(K.Wg[0] * K.Wg[1] * K.Wg[2]) + "u)\n" +
                Pro + join(B) + "}\n";
    } else {
    KC.Decls = "[RootSignature(KOI_ROOT_SIGNATURE)]\n[numthreads(" + std::to_string(K.Wg[0]) + ", " +
               std::to_string(K.Wg[1]) + ", " + std::to_string(K.Wg[2]) + ")]\n";
    KC.Body = "void main(uint3 koi_gid0 : SV_DispatchThreadID, uint3 koi_lid0 : SV_GroupThreadID, uint3 koi_wid0 : "
              "SV_GroupID, uint koi_li0 : SV_GroupIndex) {\n"
              "  koi_gid = koi_gid0;\n  koi_lid = koi_lid0;\n  koi_wid = koi_wid0;\n  koi_li = koi_li0;\n"
              "  koi_print_addr = koi_c64(" + std::to_string(PrintOff) + "u);\n"
              "  koi_nwg = uint3(koi_c32(" + std::to_string(NwgOff) + "u), koi_c32(" + std::to_string(NwgOff + 4) +
              "u), koi_c32(" + std::to_string(NwgOff + 8) + "u));\n"
              "  KOI_WG_ZERO(koi_li0, " + std::to_string(K.Wg[0] * K.Wg[1] * K.Wg[2]) + "u)\n" +
              Pro + join(B) + "}\n";
    }
    if (D11) { // (storage textures' registers: after the pointers' views, u1 on, or u9 on in shaders, past the targets)
      for (size_t At; (At = KC.Decls.find("@KOIU")) != std::string::npos;) {
        size_t E = KC.Decls.find('@', At + 5);
        unsigned J = (unsigned)atoi(KC.Decls.c_str() + At + 5);
        KC.Decls.replace(At, E + 1 - At, std::to_string((Stage == StageCompute ? 1 : 9) + NPtr + J));
      }
    }
    KC.Deps = joinDeps();
    KC.Flags = CurFlags;
    if (!CurErr.empty()) KC.Flags |= FlagBroken, KC.Body = CurErr;
    K.ArgsSize = ArgsEnd ? (unsigned)roundUp(16, roundUp(MaxA, ArgsEnd)) : 0;
    K.Flags = CurFlags;
    for (auto &E : Out.Kernels)
      if (E.Name == K.Name) {
        (D11 ? E.D11 : E.Hlsl) = KC;
        (D11 ? E.HasD11 : E.HasHlsl) = true;
        return;
      }
    (D11 ? K.D11 : K.Hlsl) = KC;
    (D11 ? K.HasD11 : K.HasHlsl) = true;
    K.Deps.clear();
    K.Body.clear();
    Out.Kernels.push_back(K);
  }

  std::string cType(QualType QT) { return stubCType(Ctx, Out, QT); }
  // The first line of a Direct3D 11 entry's declarations, which tells
  // devlink its bindings: its constant buffer's size in 16-byte rows, then
  // 'r' or 'w' for each pointer parameter (a shader resource view, or an
  // unordered access view, in a launch's static form).
  static std::string d11Header(const KernelCode &KC, const std::string &Mask) {
    return "// koi-d11: " + std::to_string((KC.PushSize + 15) / 16) + " " + (Mask.empty() ? "-" : Mask) + "\n";
  }
};

} // namespace

static void emitHlslFor(ASTContext &Ctx, DiagnosticsEngine &Diags, TuOutput &T, bool Strict, bool Generic, bool D11);
// Runs the HLSL emitter over a translation unit (Consumer, emitter.cpp).
// Generic: generic code (__compute__, __device__) is compiled for Direct3D
// 12, not just namespaced __koid12_ code, which is always strict.
void emitHlsl(ASTContext &Ctx, DiagnosticsEngine &Diags, TuOutput &T, bool Strict, bool Generic) {
  emitHlslFor(Ctx, Diags, T, Strict, Generic, false);
}
void emitHlsl11(ASTContext &Ctx, DiagnosticsEngine &Diags, TuOutput &T, bool Strict, bool Generic) {
  emitHlslFor(Ctx, Diags, T, Strict, Generic, true);
}
static void emitHlslFor(ASTContext &Ctx, DiagnosticsEngine &Diags, TuOutput &T, bool Strict, bool Generic, bool D11) {
  HlslEmitter Em(Ctx, Diags, T, Strict);
  Em.D11 = D11;
  for (Decl *D : Ctx.getTranslationUnitDecl()->decls())
    if (auto *FD = dyn_cast<FunctionDecl>(D); FD && FD->doesThisDeclarationHaveABody() && onDevice(kindOf(FD)))
      Em.collectSharedAddr(FD->getBody());
  for (Decl *D : Ctx.getTranslationUnitDecl()->decls()) {
    auto *FD = dyn_cast<FunctionDecl>(D);
    if (!FD) continue;
    unsigned M = entryBackends(FD);
    if (M ? !(M & Em.bk()) : !Generic) continue;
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
  // 16-bit types wherever they are named: DXC compiles such code with
  // native 16-bit types (devlink), which the device must have.
  auto mark = [](const std::string &Text, unsigned &F) {
    if (Text.find("16_t") != std::string::npos) F |= FlagInt16;
  };
  if (D11) {
    T.Backends |= BkD3d11;
    return;
  }
  for (auto &[N, I] : T.HlslStructs) mark(I.Wgsl, I.Flags);
  for (auto &I : T.HlslItems) mark(I.Wgsl, I.Flags);
  for (auto &K : T.Kernels)
    if (K.HasHlsl && !(K.Hlsl.Flags & FlagBroken)) mark(K.Hlsl.Body, K.Hlsl.Flags);
  T.Backends |= BkD3d12;
}

} // namespace koi
