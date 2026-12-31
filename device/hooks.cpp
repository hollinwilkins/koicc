// hooks.cpp - hook points (__hook__): the device function whose body the
// runtime replaces with hook source (see "hooks" in koi.h).
//
// Each entry point that reaches a hook point gets hidden parameters for it
// (not in the C signature): the hook's uniforms, an array of vec4<f32> at
// the end of the argument block; a 2D float texture and a sampler per
// texture slot, after its own handles; and a pointer per buffer slot, with
// the slots' lengths. The default code ignores them; the runtime's hook
// code reads them. Every backend's emitter adds the same parameters with
// hookParams.
#include "koi_device.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Lex/Lexer.h"
#include <algorithm>
#include <functional>

using namespace clang;

extern "C" int koi__device_hook_check(const char *name, unsigned ret, unsigned nparams, const unsigned *params,
                                      const char *src, int *line, int *col, char *msg, size_t n);

namespace koi {

// The hook compiler's type codes (KOI__HT in koi.h).
enum : unsigned { HI = 2, HU = 3, HF = 4 };
static unsigned ht(unsigned K, unsigned N, bool M) { return K | (N << 4) | (M ? 0x100u : 0u); }

// T's code, or ~0u if a hook point can't take it.
static unsigned hookType(QualType T) {
  T = T.getCanonicalType().getUnqualifiedType();
  if (auto *BT = T->getAs<BuiltinType>()) {
    if (BT->getKind() == BuiltinType::Float) return ht(HF, 1, false);
    if (BT->getKind() == BuiltinType::Int) return ht(HI, 1, false);
    if (BT->getKind() == BuiltinType::UInt) return ht(HU, 1, false);
    return ~0u;
  }
  auto *RT = T->getAs<RecordType>();
  if (!RT) return ~0u;
  StringRef N = RT->getDecl()->getName();
  if (!N.consume_front("koi_")) return ~0u;
  unsigned K = N.consume_front("f32_") ? HF : N.consume_front("i32_") ? HI : N.consume_front("u32_") ? HU : 0;
  if (!K) return ~0u;
  if (N == "2" || N == "3" || N == "4") return ht(K, N[0] - '0', false);
  if (K == HF && (N == "2x2" || N == "3x3" || N == "4x4")) return ht(K, N[0] - '0', true);
  return ~0u;
}

static std::string typeName(unsigned T) {
  unsigned K = T & 15, N = (T >> 4) & 15;
  bool M = T & 0x100;
  if (N == 1 && !M) return K == HF ? "float" : K == HI ? "int" : "unsigned";
  std::string R = K == HF ? "koi_f32_" : K == HI ? "koi_i32_" : "koi_u32_";
  return R + std::to_string(N) + (M ? "x" + std::to_string(N) : "");
}

static std::vector<std::string> splitList(StringRef S) {
  std::vector<std::string> R;
  SmallVector<StringRef, 8> Parts;
  S.split(Parts, ',', -1, false);
  for (StringRef P : Parts)
    if (!P.trim().empty()) R.push_back(P.trim().str());
  return R;
}

static bool isIdent(const std::string &S) {
  if (S.empty() || isdigit((unsigned char)S[0])) return false;
  for (char c : S)
    if (!isalnum((unsigned char)c) && c != '_') return false;
  return true;
}

bool isHookPoint(const FunctionDecl *FD) { return FD && hasAnnotation(FD, NHook); }

void collectHooks(ASTContext &Ctx, DiagnosticsEngine &Diags, TuOutput &T) {
  auto &SM = Ctx.getSourceManager();
  auto err = [&](SourceLocation L, const std::string &M) {
    Diags.Report(L, Diags.getCustomDiagID(DiagnosticsEngine::Error, "%0")) << M;
  };
  std::set<const FunctionDecl *> Seen;
  std::vector<const FunctionDecl *> Points;
  for (Decl *D : Ctx.getTranslationUnitDecl()->decls()) {
    auto *FD = dyn_cast<FunctionDecl>(D);
    if (!FD || !isHookPoint(FD) || !Seen.insert(FD->getCanonicalDecl()).second) continue;
    const FunctionDecl *Def = FD->getDefinition();
    Points.push_back(Def ? Def : FD);
  }
  for (const FunctionDecl *FD : Points) {
    SourceLocation L = FD->getLocation();
    HookPoint H;
    H.Name = FD->getName().str();
    bool Ok = true;
    if (isEntry(kindOf(FD))) err(L, "__hook__ marks device functions, not kernels or shaders"), Ok = false;
    if (FD->getFormalLinkage() != Linkage::External)
      err(L, "a hook point must have external linkage (remove 'static')"), Ok = false;
    if (FD->isVariadic()) err(L, "a hook point cannot be variadic"), Ok = false;
    const char *Types = "int, unsigned, float, or Koi's 32-bit vectors (koi_f32_4, koi_i32_2, ...) and square float "
                        "matrices (koi_f32_4x4)";
    H.Ret = hookType(FD->getReturnType());
    if (H.Ret == ~0u) err(L, std::string("a hook point returns ") + Types), Ok = false;
    for (const ParmVarDecl *P : FD->parameters()) {
      unsigned PT = hookType(P->getType());
      if (PT == ~0u) err(P->getLocation(), std::string("a hook point's parameters are ") + Types), Ok = false;
      H.Params.push_back(PT);
    }
    if (H.Params.size() > 16) err(L, "a hook point has at most 16 parameters"), Ok = false;
    std::string A;
    if (hasAnnotation(FD, NHookTextures, &A)) {
      H.Slots = splitList(StringRef(A).drop_front(strlen(NHookTextures) + 1));
      for (auto &S : H.Slots)
        if (!isIdent(S)) err(L, "koi_hook_textures takes the texture slots' names"), Ok = false;
      if (H.Slots.size() > 8) err(L, "a hook point has at most 8 texture slots"), Ok = false;
    }
    if (hasAnnotation(FD, NHookBuffers, &A)) {
      H.Buffers = splitList(StringRef(A).drop_front(strlen(NHookBuffers) + 1));
      for (auto &S : H.Buffers) {
        if (!isIdent(S)) err(L, "koi_hook_buffers takes the buffer slots' names"), Ok = false;
        if (std::count(H.Slots.begin(), H.Slots.end(), S) || std::count(H.Buffers.begin(), H.Buffers.end(), S) > 1)
          err(L, "slot '" + S + "' is named twice (texture and buffer slots share their names)"), Ok = false;
      }
      if (H.Buffers.size() > 8) err(L, "a hook point has at most 8 buffer slots"), Ok = false;
    }
    if (hasAnnotation(FD, NHookUniforms, &A)) {
      StringRef V = StringRef(A).drop_front(strlen(NHookUniforms) + 1).trim();
      unsigned long long U;
      if (V.getAsInteger(0, U) || U > 1024) err(L, "koi_hook_uniforms takes a byte count from 0 to 1024"), Ok = false;
      else H.UBytes = (unsigned)(U + 15) / 16 * 16;
    }
    if (hasAnnotation(FD, NHookChildren, &A)) {
      H.Children = splitList(StringRef(A).drop_front(strlen(NHookChildren) + 1));
      if (H.Children.size() > 8) err(L, "a hook point has at most 8 children"), Ok = false;
      for (auto &C : H.Children) {
        const FunctionDecl *CF = nullptr;
        for (auto *P : Points)
          if (P->getName() == C) CF = P;
        if (!CF) {
          err(L, "child '" + C + "' isn't a hook point declared in this file (declare it with __hook__ first)");
          Ok = false;
        } else if (hasAnnotation(CF, NHookTextures) || hasAnnotation(CF, NHookChildren) ||
                   hasAnnotation(CF, NHookBuffers)) {
          err(L, "child '" + C + "' has slots or children of its own, which children can't have");
          Ok = false;
        } else if (hasAnnotation(CF, NHookMany)) {
          err(L, "child '" + C + "' is a many-hook point (koi_hook_many), which can't be a child");
          Ok = false;
        } else if (CF == FD) {
          err(L, "a hook point can't be its own child");
          Ok = false;
        }
      }
    }
    // koi_hook_many(sel): the point takes a list of hooks, sel (an int or
    // unsigned parameter) choosing one per call. Its hooks' uniforms are in
    // an implicit read-only buffer slot, koi_hu, that the runtime fills (N
    // hooks, uniform_bytes apart), not in the argument block.
    if (hasAnnotation(FD, NHookMany, &A)) {
      std::string Sel = StringRef(A).drop_front(strlen(NHookMany) + 1).trim().str();
      for (unsigned i = 0; i < FD->getNumParams(); ++i)
        if (FD->getParamDecl(i)->getName() == Sel) H.Many = i + 1;
      if (!H.Many) {
        err(L, "koi_hook_many takes the name of the parameter that chooses the hook ('" + Sel + "' isn't one)");
        Ok = false;
      } else if (H.Params[H.Many - 1] != ht(HI, 1, false) && H.Params[H.Many - 1] != ht(HU, 1, false)) {
        err(FD->getParamDecl(H.Many - 1)->getLocation(), "a many-hook point's selector is an int or unsigned parameter");
        Ok = false;
      }
      if (!H.Slots.empty())
        err(L, "a many-hook point (koi_hook_many) can't have texture slots yet"), Ok = false;
      if (!H.Children.empty())
        err(L, "a many-hook point (koi_hook_many) can't have children yet"), Ok = false;
      for (auto &S : H.Buffers)
        if (S == "koi_hu") err(L, "'koi_hu' is the uniforms' slot of a many-hook point: name the slot otherwise"), Ok = false;
      if (H.UBytes && H.Buffers.size() > 7)
        err(L, "a many-hook point with uniforms has at most 7 buffer slots (its uniforms take the eighth)"), Ok = false;
      H.ManyBytes = H.UBytes;
      H.UBytes = 0;
      if (H.ManyBytes) H.Buffers.push_back("koi_hu");
    }
    // koi_hook_params(slot, at): hooks may declare named per-call params
    // (koi_hook_param), read from buffer slot `slot` from word `at`, an int
    // or unsigned parameter.
    if (hasAnnotation(FD, NHookParams, &A)) {
      std::vector<std::string> PA = splitList(StringRef(A).drop_front(strlen(NHookParams) + 1));
      if (PA.size() != 2) {
        err(L, "koi_hook_params takes a buffer slot and the parameter with the params' first word index");
        Ok = false;
      } else {
        H.ParamSlot = PA[0];
        if (!std::count(H.Buffers.begin(), H.Buffers.end(), PA[0]) || PA[0] == "koi_hu") {
          err(L, "koi_hook_params: '" + PA[0] + "' isn't one of the point's buffer slots (koi_hook_buffers)");
          Ok = false;
        }
        for (unsigned i = 0; i < FD->getNumParams(); ++i)
          if (FD->getParamDecl(i)->getName() == PA[1]) H.ParamAt = i + 1;
        if (!H.ParamAt) {
          err(L, "koi_hook_params: '" + PA[1] + "' isn't one of the hook point's parameters");
          Ok = false;
        } else if (H.Params[H.ParamAt - 1] != ht(HI, 1, false) && H.Params[H.ParamAt - 1] != ht(HU, 1, false)) {
          err(FD->getParamDecl(H.ParamAt - 1)->getLocation(), "koi_hook_params' base is an int or unsigned parameter");
          Ok = false;
        }
      }
    }
    // The default body, as hook source: checked by the hook compiler.
    if (Ok && FD->doesThisDeclarationHaveABody()) {
      const Stmt *B = FD->getBody();
      CharSourceRange R = CharSourceRange::getTokenRange(SM.getExpansionRange(B->getSourceRange()).getAsRange());
      std::string Body = Lexer::getSourceText(R, SM, Ctx.getLangOpts()).str();
      std::string Head = typeName(H.Ret) + " " + H.Name + "(";
      for (unsigned i = 0; i < FD->getNumParams(); ++i) {
        std::string PN = FD->getParamDecl(i)->getName().str();
        Head += (i ? ", " : "") + typeName(H.Params[i]) + " " + (PN.empty() ? "_" + std::to_string(i) : PN);
      }
      Head += ") ";
      H.Source = Head + Body + "\n";
      int Line = 0, Col = 0;
      char Msg[256];
      if (koi__device_hook_check(H.Name.c_str(), H.Ret, (unsigned)H.Params.size(), H.Params.data(), H.Source.c_str(),
                                 &Line, &Col, Msg, sizeof Msg)) {
        // Back to the file: line 1 of the source is the head, then the body.
        SourceLocation BL = SM.getExpansionLoc(B->getBeginLoc());
        unsigned BLine = SM.getExpansionLineNumber(BL), BCol = SM.getExpansionColumnNumber(BL);
        SourceLocation EL = BL;
        if (Line >= 1) {
          unsigned FL = BLine + Line - 1, FC = Line == 1 ? (unsigned)std::max<int>(1, Col - (int)Head.size()) + BCol - 1
                                                         : (unsigned)std::max(Col, 1);
          SourceLocation X = SM.translateLineCol(SM.getFileID(BL), FL, FC);
          if (X.isValid()) EL = X;
        }
        err(EL, std::string("a hook point's default body must be hook source (its parameters, Koi's vector and math "
                            "functions; no uniforms, slots or children): ") + Msg);
      }
    }
    T.Hooks[H.Name] = H;
  }
}

namespace {
struct CallFinder : RecursiveASTVisitor<CallFinder> {
  std::vector<const FunctionDecl *> Callees;
  bool VisitCallExpr(CallExpr *C) {
    if (auto *F = C->getDirectCallee()) Callees.push_back(F);
    return true;
  }
};
} // namespace

std::vector<std::string> hooksReached(const FunctionDecl *Entry) {
  std::set<std::string> R;
  std::set<const FunctionDecl *> Seen;
  std::function<void(const FunctionDecl *)> Walk = [&](const FunctionDecl *F) {
    if (!Seen.insert(F->getCanonicalDecl()).second) return;
    if (isHookPoint(F)) {
      R.insert(F->getName().str());
      return; // a default body calls nothing
    }
    const FunctionDecl *Def = F->getDefinition();
    if (!Def || !Def->getBody()) return;
    CallFinder CF;
    CF.TraverseStmt(const_cast<Stmt *>(Def->getBody()));
    for (auto *C : CF.Callees) Walk(C);
  };
  Walk(Entry);
  return std::vector<std::string>(R.begin(), R.end());
}

void hookParams(const TuOutput &T, const FunctionDecl *Entry, uint64_t &End, unsigned &NHandle,
                std::vector<ParamInfo> &Params, std::vector<HookUse> &Uses) {
  Uses.clear();
  for (auto &N : hooksReached(Entry)) {
    auto It = T.Hooks.find(N);
    if (It == T.Hooks.end()) continue;
    const HookPoint &H = It->second;
    HookUse U;
    U.Point = N;
    if (H.UBytes) {
      ParamInfo P;
      P.Name = "koi_hu_" + N;
      P.Kind = PScalar;
      P.WgslType = "array<vec4<f32>, " + std::to_string(H.UBytes / 16) + ">";
      P.CType = "float";
      P.Size = H.UBytes;
      P.Align = 16;
      P.Offset = (unsigned)((End + 15) / 16 * 16);
      P.NoSig = true;
      End = P.Offset + H.UBytes;
      U.UOff = P.Offset;
      Params.push_back(P);
    }
    U.Handle = NHandle;
    for (auto &S : H.Slots) {
      ParamInfo Tx, Sm;
      Tx.Name = "koi_ht_" + N + "_" + S;
      Tx.Kind = PTexture;
      Tx.WgslType = "texture_2d<f32>";
      Tx.CType = "void *";
      Tx.Dim = 2;
      Tx.Sample = 1;
      Tx.Flags = PFFiltered;
      Tx.Offset = NHandle++;
      Tx.NoSig = true;
      Sm.Name = "koi_hs_" + N + "_" + S;
      Sm.Kind = PSampler;
      Sm.WgslType = "sampler";
      Sm.CType = "void *";
      Sm.Offset = NHandle++;
      Sm.NoSig = true;
      Params.push_back(Tx);
      Params.push_back(Sm);
    }
    // Per buffer slot a pointer (its words), then the slots' lengths in
    // words, eight in two vectors. Vertex, tessellation and geometry
    // shaders' are read-only (WebGPU; Vulkan's vertexPipelineStoresAndAtomics).
    for (auto &S : H.Buffers) {
      ParamInfo B;
      B.Name = "koi_hb_" + N + "_" + S;
      B.Kind = PBuffer;
      Kind EK = kindOf(Entry); // (hooks there don't store: koi__stage_no_stores)
      B.Flags = EK == KVertex || EK == KTessControl || EK == KTessEval || EK == KGeometry ? PFConst : 0;
      if (H.Many && S == "koi_hu") B.Flags = PFConst; // (a many-hook point's uniforms: read-only)
      B.WgslType = "u32";
      B.CType = "void *";
      B.Size = B.Align = 4;
      B.Offset = (unsigned)((End + 3) / 4 * 4);
      End = B.Offset + 4;
      B.PtrExpr = "0";
      B.NoSig = true;
      Params.push_back(B);
    }
    if (!H.Buffers.empty()) {
      ParamInfo P;
      P.Name = "koi_hn_" + N;
      P.Kind = PScalar;
      P.WgslType = "array<vec4<u32>, 2>";
      P.CType = "unsigned";
      P.Size = 32;
      P.Align = 16;
      P.Offset = (unsigned)((End + 15) / 16 * 16);
      P.NoSig = true;
      End = P.Offset + 32;
      Params.push_back(P);
    }
    Uses.push_back(U);
  }
}

} // namespace koi
