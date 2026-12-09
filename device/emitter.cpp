// emitter.cpp - host/device checks and the C -> WGSL translation.
//
// The translation works directly on the Clang AST. Every construct that has
// no WGSL equivalent (yet) is reported as an error at its source location;
// nothing is silently dropped.
#include "cwua_device.h"
#include "clang/AST/AST.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Frontend/CompilerInstance.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/xxhash.h"
#include <functional>

using namespace clang;

namespace cwua {
namespace {

std::string hex8(uint64_t h) {
  char b[17];
  snprintf(b, sizeof b, "%08x", (unsigned)(h & 0xffffffff));
  return b;
}

// Names of the device built-ins (see cwua.h) and their WGSL private variables.
const std::map<std::string, std::string> &builtinVars() {
  static const std::map<std::string, std::string> M = {
      {"__cwua_builtin_global_id", "cw_global_id"},
      {"__cwua_builtin_local_id", "cw_local_id"},
      {"__cwua_builtin_workgroup_id", "cw_workgroup_id"},
      {"__cwua_builtin_num_workgroups", "cw_num_workgroups"},
      {"__cwua_builtin_local_index", "cw_local_index"},
  };
  return M;
}

class Emitter {
public:
  ASTContext &Ctx;
  DiagnosticsEngine &Diags;
  TuOutput &Out;
  std::map<const FunctionDecl *, std::set<const FunctionDecl *>> CallGraph;

  // per-function state
  std::set<std::string> CurDeps;
  const FunctionDecl *CurFn = nullptr;
  bool CurIsKernel = false;
  std::map<const ParmVarDecl *, unsigned> BufParams; // kernel pointer param -> buffer index

  Emitter(ASTContext &C, DiagnosticsEngine &D, TuOutput &O) : Ctx(C), Diags(D), Out(O) {}

  void err(SourceLocation L, const std::string &M) {
    Diags.Report(L, Diags.getCustomDiagID(DiagnosticsEngine::Error, "%0")) << M;
  }

  std::string fnName(const FunctionDecl *FD) {
    if (FD->getFormalLinkage() == Linkage::External) return "f_" + FD->getName().str();
    return "f_" + FD->getName().str() + "_t" + Out.TuHash;
  }

  // ---- types
  std::string type(QualType QT, SourceLocation L) {
    QualType T = QT.getCanonicalType().getUnqualifiedType();
    if (auto *BT = T->getAs<BuiltinType>()) {
      switch (BT->getKind()) {
      case BuiltinType::Int: return "i32";
      case BuiltinType::UInt: return "u32";
      case BuiltinType::Float: return "f32";
      case BuiltinType::Bool: return "bool";
      case BuiltinType::Void: return "";
      case BuiltinType::Double:
      case BuiltinType::LongDouble:
        err(L, "'double' is not supported in device code (WebGPU has no 64-bit floats)");
        return "f32";
      case BuiltinType::Long:
      case BuiltinType::ULong:
      case BuiltinType::LongLong:
      case BuiltinType::ULongLong:
        err(L, "64-bit integer type '" + QT.getAsString() + "' is not supported in device code");
        return "i32";
      default:
        err(L, "type '" + QT.getAsString() + "' is not supported in device code");
        return "i32";
      }
    }
    if (auto *RT = T->getAs<RecordType>()) {
      RecordDecl *RD = RT->getDecl();
      std::string N = RD->getName().str();
      if (N.empty())
        if (auto *TD = RD->getTypedefNameForAnonDecl()) N = TD->getName().str();
      if (N == "cwua_uint3") return "vec3<u32>";
      return structType(RD, N, L);
    }
    if (auto *AT = dyn_cast<ConstantArrayType>(T.getTypePtr()))
      return "array<" + type(AT->getElementType(), L) + ", " +
             std::to_string(AT->getSize().getZExtValue()) + ">";
    if (T->isPointerType()) {
      err(L, "pointers are only supported as kernel parameters so far");
      return "i32";
    }
    if (T->isEnumeralType()) return "i32";
    err(L, "type '" + QT.getAsString() + "' is not supported in device code");
    return "i32";
  }

  std::string structType(RecordDecl *RD, std::string N, SourceLocation L) {
    if (RD->isUnion()) {
      err(L, "unions are not supported in device code");
      return "i32";
    }
    std::string Body, Sig = N;
    for (FieldDecl *F : RD->fields()) {
      if (F->isBitField()) err(F->getLocation(), "bit-fields are not supported in device code");
      std::string FT = type(F->getType(), F->getLocation());
      Body += "  m_" + F->getName().str() + ": " + FT + ",\n";
      Sig += ";" + F->getName().str() + ":" + FT;
    }
    // Structural name: identical definitions in different files get the same
    // name and are merged at device-link time.
    std::string WN = "S_" + (N.empty() ? std::string("anon") : N) + "_" + hex8(llvm::xxh3_64bits(Sig));
    Out.Structs[WN] = "struct " + WN + " {\n" + Body + "}\n";
    CurDeps.insert(WN);
    return WN;
  }

  // ---- expressions
  static bool isBoolExpr(const Expr *E) {
    E = E->IgnoreParens();
    if (auto *BO = dyn_cast<BinaryOperator>(E)) return BO->isComparisonOp() || BO->isLogicalOp();
    if (auto *UO = dyn_cast<UnaryOperator>(E)) return UO->getOpcode() == UO_LNot;
    if (auto *IC = dyn_cast<ImplicitCastExpr>(E))
      if (IC->getCastKind() == CK_IntegralToBoolean || IC->getCastKind() == CK_FloatingToBoolean)
        return true;
    return E->getType()->isBooleanType();
  }
  std::string zeroOf(const Expr *E) {
    std::string T = type(E->getType(), E->getExprLoc());
    return T == "u32" ? "0u" : T == "f32" ? "0.0f" : "0i";
  }
  std::string cond(const Expr *E) { // a WGSL bool
    if (isBoolExpr(E)) return boolExpr(E);
    return "(" + expr(E) + " != " + zeroOf(E) + ")";
  }
  std::string boolExpr(const Expr *E) {
    E = E->IgnoreParens();
    if (auto *IC = dyn_cast<ImplicitCastExpr>(E))
      if (IC->getCastKind() == CK_IntegralToBoolean || IC->getCastKind() == CK_FloatingToBoolean)
        return cond(IC->getSubExpr());
    if (auto *BO = dyn_cast<BinaryOperator>(E)) {
      if (BO->isLogicalOp())
        return "(" + cond(BO->getLHS()) + " " + BO->getOpcodeStr().str() + " " + cond(BO->getRHS()) + ")";
      return "(" + expr(BO->getLHS()) + " " + BO->getOpcodeStr().str() + " " + expr(BO->getRHS()) + ")";
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E)) return "!" + cond(UO->getSubExpr());
    return expr(E);
  }

  static std::string floatLit(llvm::APFloat V) {
    bool LosesInfo;
    V.convert(llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven, &LosesInfo);
    llvm::SmallString<32> S;
    V.toString(S, 9, 0);
    std::string R = S.str().str();
    if (R.find_first_of(".eE") == std::string::npos) R += ".0";
    return R + "f";
  }

  // A buffer element: kernel pointer parameter P indexed by Idx (or element 0).
  std::string bufferRef(const ParmVarDecl *P, const Expr *Idx) {
    unsigned K = BufParams[P];
    std::string B = "$b" + std::to_string(K) + "$", O = "cw_args.o" + std::to_string(K);
    if (!Idx) return B + "[" + O + "]";
    std::string I = expr(Idx);
    if (type(Idx->getType(), Idx->getExprLoc()) != "u32") I = "u32(" + I + ")";
    return B + "[" + O + " + " + I + "]";
  }
  const ParmVarDecl *asBufferParam(const Expr *E) {
    if (auto *DR = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts()))
      if (auto *PV = dyn_cast<ParmVarDecl>(DR->getDecl()); PV && BufParams.count(PV)) return PV;
    return nullptr;
  }

  std::string expr(const Expr *E) {
    SourceLocation L = E->getExprLoc();
    if (auto *P = dyn_cast<ParenExpr>(E)) return "(" + expr(P->getSubExpr()) + ")";
    if (isBoolExpr(E) && !E->getType()->isBooleanType()) // C comparisons are int-valued
      return "select(0i, 1i, " + boolExpr(E) + ")";
    if (auto *IL = dyn_cast<IntegerLiteral>(E)) {
      std::string T = type(E->getType(), L);
      return std::to_string(IL->getValue().getZExtValue()) + (T == "u32" ? "u" : "i");
    }
    if (auto *FL = dyn_cast<FloatingLiteral>(E)) {
      if (!E->getType()->isSpecificBuiltinType(BuiltinType::Float))
        err(L, "unsuffixed floating constant has type 'double', which makes this a double "
               "operation; add an 'f' suffix");
      return floatLit(FL->getValue());
    }
    if (auto *U = dyn_cast<UnaryExprOrTypeTraitExpr>(E)) {
      Expr::EvalResult R;
      if (U->EvaluateAsInt(R, Ctx)) return std::to_string(R.Val.getInt().getZExtValue()) + "u";
    }
    if (auto *DR = dyn_cast<DeclRefExpr>(E)) {
      const ValueDecl *D = DR->getDecl();
      if (auto *EC = dyn_cast<EnumConstantDecl>(D))
        return std::to_string(EC->getInitVal().getSExtValue()) + "i";
      std::string N = D->getName().str();
      if (auto It = builtinVars().find(N); It != builtinVars().end()) return It->second;
      if (auto *VD = dyn_cast<VarDecl>(D)) {
        if (VD->hasGlobalStorage() && !VD->isLocalVarDeclOrParm()) {
          err(L, "global variable '" + N + "' cannot be used in device code");
          return "0i";
        }
        if (auto *PV = dyn_cast<ParmVarDecl>(VD); PV && BufParams.count(PV)) {
          err(L, "kernel pointer parameters can only be subscripted or dereferenced so far");
          return "0i";
        }
        return "v_" + N;
      }
      err(L, "unsupported reference to '" + N + "' in device code");
      return "0i";
    }
    if (auto *ME = dyn_cast<MemberExpr>(E)) {
      std::string F = ME->getMemberDecl()->getName().str();
      if (ME->isArrow()) {
        if (auto *PV = asBufferParam(ME->getBase())) return bufferRef(PV, nullptr) + ".m_" + F;
        err(L, "'->' is only supported on kernel pointer parameters so far");
        return "0i";
      }
      std::string Base = expr(ME->getBase());
      if (type(ME->getBase()->getType(), L) == "vec3<u32>") return Base + "." + F;
      return Base + ".m_" + F;
    }
    if (auto *AS = dyn_cast<ArraySubscriptExpr>(E)) {
      if (auto *PV = asBufferParam(AS->getBase())) return bufferRef(PV, AS->getIdx());
      const Expr *B = AS->getBase()->IgnoreParenImpCasts();
      if (B->getType()->isArrayType()) return expr(B) + "[" + expr(AS->getIdx()) + "]";
      err(L, "subscript of this pointer is not supported in device code yet");
      return "0i";
    }
    if (auto *CE = dyn_cast<CastExpr>(E)) return cast(CE);
    if (auto *BO = dyn_cast<BinaryOperator>(E)) {
      if (BO->isAssignmentOp()) {
        err(L, "assignment used as a value is not supported in device code yet");
        return "0i";
      }
      if (BO->getOpcode() == BO_Comma) {
        err(L, "the comma operator is not supported in device code yet");
        return "0i";
      }
      std::string R = expr(BO->getRHS());
      if (BO->isShiftOp()) R = "u32(" + R + ")";
      return "(" + expr(BO->getLHS()) + " " + BO->getOpcodeStr().str() + " " + R + ")";
    }
    if (auto *UO = dyn_cast<UnaryOperator>(E)) {
      switch (UO->getOpcode()) {
      case UO_Minus: return "-" + expr(UO->getSubExpr());
      case UO_Plus: return expr(UO->getSubExpr());
      case UO_Not: return "~" + expr(UO->getSubExpr());
      case UO_Deref:
        if (auto *PV = asBufferParam(UO->getSubExpr())) return bufferRef(PV, nullptr);
        err(L, "dereference of this pointer is not supported in device code yet");
        return "0i";
      default:
        err(L, "'" + UnaryOperator::getOpcodeStr(UO->getOpcode()).str() +
                   "' used as a value is not supported in device code yet");
        return "0i";
      }
    }
    if (auto *C = dyn_cast<CallExpr>(E)) return call(C);
    if (auto *IL = dyn_cast<InitListExpr>(E)) { // struct/array initializer -> constructor
      std::string T = type(E->getType(), L), A;
      for (unsigned i = 0; i < IL->getNumInits(); ++i) A += (i ? ", " : "") + expr(IL->getInit(i));
      return T + "(" + A + ")";
    }
    if (isa<ImplicitValueInitExpr>(E)) return type(E->getType(), L) + "()"; // zero value
    if (auto *CO = dyn_cast<ConditionalOperator>(E)) {
      if (CO->getTrueExpr()->HasSideEffects(Ctx) || CO->getFalseExpr()->HasSideEffects(Ctx))
        err(L, "'?:' with side effects is not supported in device code yet");
      return "select(" + expr(CO->getFalseExpr()) + ", " + expr(CO->getTrueExpr()) + ", " +
             cond(CO->getCond()) + ")";
    }
    err(L, std::string("expression '") + E->getStmtClassName() + "' is not supported in device code");
    return "0i";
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
    switch (CE->getCastKind()) {
    case CK_LValueToRValue: case CK_NoOp: case CK_ArrayToPointerDecay:
    case CK_FunctionToPointerDecay: case CK_BuiltinFnToFnPtr:
      return expr(S);
    case CK_IntegralToBoolean: case CK_FloatingToBoolean:
      return cond(S);
    case CK_IntegralCast: case CK_IntegralToFloating: case CK_FloatingToIntegral:
    case CK_BooleanToSignedIntegral: {
      std::string T = type(CE->getType(), L), ST = type(S->getType(), L);
      if (T == ST) return expr(S);
      if (isBoolExpr(S))
        return "select(" + std::string(T == "f32" ? "0.0f, 1.0f" : T == "u32" ? "0u, 1u" : "0i, 1i") +
               ", " + boolExpr(S) + ")";
      return T + "(" + expr(S) + ")";
    }
    case CK_FloatingCast: {
      // double -> float is allowed only for compile-time constants.
      llvm::APFloat V(0.0);
      if (CE->getType()->isSpecificBuiltinType(BuiltinType::Float) && S->EvaluateAsFloat(V, Ctx))
        return floatLit(V);
      // float -> double happens around a double operand that is reported
      // itself; a double operation caused by an unsuffixed constant is
      // reported once, at the constant.
      if (CE->getType()->isSpecificBuiltinType(BuiltinType::Float) && !hasDoubleLiteral(S))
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
      err(L, "kernels cannot be called directly; use cwua_launch");
      return "0i";
    }
    if (!onDevice(K)) {
      err(L, "cannot call host function '" + FD->getName().str() + "' from device code");
      return "0i";
    }
    std::string Args;
    for (unsigned i = 0; i < C->getNumArgs(); ++i) Args += (i ? ", " : "") + expr(C->getArg(i));
    CallGraph[CurFn].insert(FD->getCanonicalDecl());
    std::string N = fnName(FD);
    CurDeps.insert(N);
    if (FD->getFormalLinkage() == Linkage::External) Out.UsedExtern.insert(FD->getName().str());
    return N + "(" + Args + ")";
  }

  // ---- statements
  static std::string ind(int D) { return std::string(D * 2, ' '); }
  static bool isSimpleStmtExpr(const Expr *E) {
    E = E->IgnoreParens();
    if (auto *BO = dyn_cast<BinaryOperator>(E)) return BO->isAssignmentOp();
    if (auto *UO = dyn_cast<UnaryOperator>(E)) return UO->isIncrementDecrementOp();
    return isa<CallExpr>(E);
  }
  std::string stmtExpr(const Expr *E) { // an assignment, ++/-- or call as a WGSL statement
    E = E->IgnoreParens();
    if (auto *CA = dyn_cast<CompoundAssignOperator>(E)) {
      std::string R = expr(CA->getRHS()), LT = type(CA->getLHS()->getType(), E->getExprLoc()),
                  CT = type(CA->getComputationLHSType(), E->getExprLoc());
      if (CA->isShiftAssignOp()) R = "u32(" + R + ")";
      if (LT != CT) { // e.g. int += float: computed in float, converted back
        std::string Lhs = expr(CA->getLHS());
        std::string Op = BinaryOperator::getOpcodeStr(BinaryOperator::getOpForCompoundAssignment(CA->getOpcode())).str();
        return Lhs + " = " + LT + "(" + CT + "(" + Lhs + ") " + Op + " " + R + ")";
      }
      return expr(CA->getLHS()) + " " + CA->getOpcodeStr().str() + " " + R;
    }
    if (auto *BO = dyn_cast<BinaryOperator>(E); BO && BO->isAssignmentOp())
      return expr(BO->getLHS()) + " = " + expr(BO->getRHS());
    if (auto *UO = dyn_cast<UnaryOperator>(E); UO && UO->isIncrementDecrementOp())
      return expr(UO->getSubExpr()) + (UO->isIncrementOp() ? "++" : "--");
    if (auto *C = dyn_cast<CallExpr>(E)) {
      std::string S = call(C);
      return C->getCallReturnType(Ctx)->isVoidType() ? S : "_ = " + S;
    }
    return "_ = " + expr(E);
  }

  std::string stmt(const Stmt *S, int D) {
    if (!S) return "";
    if (auto *CS = dyn_cast<CompoundStmt>(S)) {
      std::string O = ind(D) + "{\n";
      for (auto *C : CS->body()) O += stmt(C, D + 1);
      return O + ind(D) + "}\n";
    }
    if (auto *DS = dyn_cast<DeclStmt>(S)) {
      std::string O;
      for (auto *Dc : DS->decls()) {
        auto *VD = dyn_cast<VarDecl>(Dc);
        if (!VD) continue;
        if (VD->isStaticLocal()) {
          err(VD->getLocation(), "static local variables are not supported in device code");
          continue;
        }
        O += ind(D) + "var v_" + VD->getName().str() + ": " + type(VD->getType(), VD->getLocation());
        if (VD->hasInit()) O += " = " + expr(VD->getInit());
        O += ";\n";
      }
      return O;
    }
    if (auto *E = dyn_cast<Expr>(S)) {
      if (!isSimpleStmtExpr(E) && !E->HasSideEffects(Ctx)) return ""; // value unused
      return ind(D) + stmtExpr(E) + ";\n";
    }
    if (auto *R = dyn_cast<ReturnStmt>(S))
      return ind(D) + "return" + (R->getRetValue() ? " " + expr(R->getRetValue()) : "") + ";\n";
    if (auto *I = dyn_cast<IfStmt>(S)) {
      std::string O = ind(D) + "if " + cond(I->getCond()) + " {\n" + stmt(I->getThen(), D + 1) + ind(D) + "}";
      if (I->getElse()) O += " else {\n" + stmt(I->getElse(), D + 1) + ind(D) + "}";
      return O + "\n";
    }
    if (auto *F = dyn_cast<ForStmt>(S)) {
      std::string O = ind(D) + "{\n" + stmt(F->getInit(), D + 1) + ind(D + 1) + "loop {\n";
      if (F->getCond()) O += ind(D + 2) + "if !" + cond(F->getCond()) + " { break; }\n";
      O += stmt(F->getBody(), D + 2);
      if (F->getInc())
        O += ind(D + 2) + "continuing {\n" + ind(D + 3) + stmtExpr(F->getInc()) + ";\n" + ind(D + 2) + "}\n";
      return O + ind(D + 1) + "}\n" + ind(D) + "}\n";
    }
    if (auto *W = dyn_cast<WhileStmt>(S))
      return ind(D) + "loop {\n" + ind(D + 1) + "if !" + cond(W->getCond()) + " { break; }\n" +
             stmt(W->getBody(), D + 1) + ind(D) + "}\n";
    if (auto *DW = dyn_cast<DoStmt>(S))
      return ind(D) + "loop {\n" + stmt(DW->getBody(), D + 1) + ind(D + 1) + "continuing {\n" + ind(D + 2) +
             "break if !" + cond(DW->getCond()) + ";\n" + ind(D + 1) + "}\n" + ind(D) + "}\n";
    if (isa<BreakStmt>(S)) return ind(D) + "break;\n";
    if (isa<ContinueStmt>(S)) return ind(D) + "continue;\n";
    if (isa<NullStmt>(S)) return "";
    if (isa<GotoStmt>(S) || isa<LabelStmt>(S)) {
      err(S->getBeginLoc(), "goto and labels are not supported in device code (WGSL needs structured control flow)");
      return "";
    }
    err(S->getBeginLoc(), std::string("statement '") + S->getStmtClassName() + "' is not supported in device code yet");
    return "";
  }

  std::string joinDeps() {
    std::string O;
    for (auto &D : CurDeps) O += (O.empty() ? "" : ",") + D;
    return O;
  }

  // ---- functions
  void deviceFn(const FunctionDecl *FD) {
    CurFn = FD->getCanonicalDecl();
    CurDeps.clear();
    CurIsKernel = false;
    BufParams.clear();
    std::string N = fnName(FD), Params, Prologue;
    for (auto *P : FD->parameters()) {
      std::string PN = P->getName().str();
      std::string T = type(P->getType(), P->getLocation());
      Params += (Params.empty() ? "" : ", ") + ("p_" + PN) + ": " + T;
      Prologue += "  var v_" + PN + " = p_" + PN + ";\n"; // C parameters are mutable
    }
    std::string RT = type(FD->getReturnType(), FD->getLocation());
    std::string Body = stmt(FD->getBody(), 1);
    std::string Text = "fn " + N + "(" + Params + ")" + (RT.empty() ? "" : " -> " + RT) + " {\n" + Prologue +
                       Body + "}\n";
    Out.Fns.push_back({N, Text});
    Out.FnDeps[N] = joinDeps();
    if (FD->getFormalLinkage() == Linkage::External) Out.DefinedExtern.insert(FD->getName().str());
  }

  void kernel(const FunctionDecl *FD) {
    CurFn = FD->getCanonicalDecl();
    CurDeps.clear();
    CurIsKernel = true;
    BufParams.clear();
    KernelInfo K;
    K.Name = FD->getName().str();
    SourceLocation L = FD->getLocation();
    if (FD->getFormalLinkage() != Linkage::External)
      err(L, "kernels must have external linkage (remove 'static')");
    if (!FD->getReturnType()->isVoidType()) err(L, "kernels must return void");
    if (FD->isVariadic()) err(L, "kernels cannot be variadic");
    std::string Wg;
    if (hasAnnotation(FD, NWorkgroupSize, &Wg))
      sscanf(Wg.c_str(), "cwua_workgroup_size:%u,%u,%u", &K.Wg[0], &K.Wg[1], &K.Wg[2]);
    else
      err(L, "kernel '" + K.Name + "' needs a cwua_workgroup_size(x, y, z) attribute");

    // Argument block: one 4-byte slot per parameter, in order. Scalars hold
    // their value, pointer parameters their element offset.
    std::string Fields, Prologue;
    unsigned NBuf = 0;
    for (unsigned i = 0; i < FD->getNumParams(); ++i) {
      const ParmVarDecl *P = FD->getParamDecl(i);
      ParamInfo PI;
      PI.Name = P->getName().empty() ? "_" + std::to_string(i) : P->getName().str();
      QualType T = P->getType();
      PI.Offset = 4 * i;
      if (T->isPointerType()) {
        QualType E = T->getPointeeType();
        if (E->isVoidType() || E->isIncompleteType() || E->isPointerType() || E->isFunctionType()) {
          err(P->getLocation(), "kernel pointer parameters must point to a complete non-pointer type");
          continue;
        }
        PI.Buffer = true;
        PI.WgslType = type(E, P->getLocation());
        PI.CType = "void *";
        PI.Size = (unsigned)Ctx.getTypeSizeInChars(E).getQuantity();
        PI.Align = (unsigned)Ctx.getTypeAlignInChars(E).getQuantity();
        Fields += "  o" + std::to_string(NBuf) + ": u32,\n";
        BufParams[P] = NBuf++;
      } else {
        PI.WgslType = type(T, P->getLocation());
        if (PI.WgslType != "i32" && PI.WgslType != "u32" && PI.WgslType != "f32") {
          err(P->getLocation(), "only int, unsigned and float kernel parameters are supported so far");
          continue;
        }
        PI.CType = PI.WgslType == "i32" ? "int" : PI.WgslType == "u32" ? "unsigned" : "float";
        PI.Size = PI.Align = 4;
        Fields += "  s_" + PI.Name + ": " + PI.WgslType + ",\n";
        Prologue += "  var v_" + PI.Name + " = cw_args.s_" + PI.Name + ";\n";
      }
      K.Params.push_back(PI);
    }
    if (!K.Params.empty()) {
      K.ArgsDecl = "struct CwArgs {\n" + Fields + "}\n";
      K.ArgsSize = (4 * FD->getNumParams() + 15) & ~15u;
    }
    K.Body = Prologue + stmt(FD->getBody(), 1);
    K.Deps = joinDeps();
    Out.Kernels.push_back(K);
  }

  // WGSL forbids recursion; find cycles in this file's device call graph.
  void checkRecursion() {
    std::map<const FunctionDecl *, int> State;
    std::function<bool(const FunctionDecl *)> Dfs = [&](const FunctionDecl *F) {
      State[F] = 1;
      for (auto *C : CallGraph[F]) {
        if (State[C] == 1) {
          err(C->getLocation(), "recursion is not supported in device code ('" + C->getName().str() + "')");
          return true;
        }
        if (State[C] == 0 && Dfs(C)) return true;
      }
      State[F] = 2;
      return false;
    };
    for (auto &Entry : CallGraph)
      if (State[Entry.first] == 0) Dfs(Entry.first);
  }
};

// Host code must not call device-only functions or kernels, or use built-ins.
class HostChecker : public RecursiveASTVisitor<HostChecker> {
public:
  Emitter &E;
  explicit HostChecker(Emitter &E) : E(E) {}
  bool VisitCallExpr(CallExpr *C) {
    if (auto *FD = C->getDirectCallee()) {
      Kind K = kindOf(FD);
      if (K == KCompute)
        E.err(C->getExprLoc(), "kernels cannot be called directly; use cwua_launch(kernel, groups, ...)");
      else if (!onHost(K))
        E.err(C->getExprLoc(), "cannot call __device__ function '" + FD->getName().str() + "' from host code");
    }
    return true;
  }
  bool VisitDeclRefExpr(DeclRefExpr *D) {
    if (builtinVars().count(D->getDecl()->getName().str()))
      E.err(D->getLocation(), "device built-ins (cwua_global_id etc.) cannot be used in host code");
    return true;
  }
};

class Consumer : public ASTConsumer {
  CompilerInstance &CI;
  std::string OutPath;

public:
  Consumer(CompilerInstance &CI, std::string OutPath) : CI(CI), OutPath(std::move(OutPath)) {}

  void HandleTranslationUnit(ASTContext &Ctx) override {
    auto &SM = Ctx.getSourceManager();
    TuOutput T;
    T.Source = SM.getFileEntryRefForID(SM.getMainFileID())->getName().str();
    llvm::SmallString<256> Real;
    if (llvm::sys::fs::real_path(T.Source, Real)) Real = T.Source;
    T.TuHash = hex8(llvm::xxh3_64bits(Real.str()));
    Emitter Em(Ctx, CI.getDiagnostics(), T);
    HostChecker HC(Em);
    for (Decl *D : Ctx.getTranslationUnitDecl()->decls()) {
      auto *FD = dyn_cast<FunctionDecl>(D);
      if (!FD || !FD->doesThisDeclarationHaveABody()) continue;
      Kind K = kindOf(FD);
      if (onHost(K)) HC.TraverseDecl(FD);
      if (K == KCompute) Em.kernel(FD);
      else if (onDevice(K)) Em.deviceFn(FD);
    }
    Em.checkRecursion();
    if (CI.getDiagnostics().hasErrorOccurred() || OutPath.empty()) return;
    std::string Err;
    if (!writeStub(T, OutPath, Err)) {
      auto &D = CI.getDiagnostics();
      D.Report(D.getCustomDiagID(DiagnosticsEngine::Error, "cwua: %0")) << Err;
    }
  }
};

} // namespace

std::unique_ptr<ASTConsumer> createConsumer(CompilerInstance &CI, std::string OutPath) {
  return std::make_unique<Consumer>(CI, std::move(OutPath));
}

} // namespace cwua
