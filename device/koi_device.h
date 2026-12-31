// koi_device.h - shared declarations for the Koi device compiler.
//
// The device compiler runs as a Clang frontend action over a whole C
// translation unit (with __KOI_DEVICE__ defined). It
//   - checks the host/device rules,
//   - translates device functions and kernels to WGSL,
//   - validates each kernel whose call graph is complete in the file with
//     Tint (standalone binary only), mapping errors back to C lines, and
//   - writes a C "stub" file holding the WGSL, a registration constructor,
//     kernel launch stubs and link anchors (see the internal section of koi.h).
// It is built both as a Clang plugin (plugin.cpp) and as a standalone binary
// with Clang linked in (main.cpp).
//
// Generated WGSL lines end in a "// file.c:LINE:COL" marker naming the C
// construct they came from, so WGSL errors (from Tint here, or from the
// browser or Dawn at run time) point back at C source.
#pragma once

#include "clang/AST/ASTConsumer.h"
#include "clang/Frontend/CompilerInstance.h"
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace koi {

// Annotation names attached by the attribute handlers (attrs.cpp) and by the
// declarations in koi.h.
extern const char NDevice[], NHost[], NCompute[], NWorkgroupSize[], NWorkgroup[], NIntrinsic[], NVertex[],
    NFragment[], NInstance[], NPosition[], NFlat[], NLinear[], NPerspective[], NCentroid[], NSample[], NInvariant[],
    NFragDepth[], NSampleMask[], NTextureFormat[], NVertexFormat[], NArena[], NWgslFile[], NBinding[], NTextureType[],
    NStorageTextureType[], NSamplerType[], NBackend[], NGeometry[], NTessControl[], NTessEval[], NGeometryOutput[],
    NTessLayout[], NTask[], NMesh[], NMeshOutput[], NPayload[], NTile[], NPixelLocal[], NPixelPrivate[], NHook[], NHookTextures[],
    NHookUniforms[], NHookChildren[], NHookBuffers[], NHookMany[], NHookParams[], NUniform[];

enum Kind { KHost, KDevice, KHostDevice, KCompute, KVertex, KFragment, KGeometry, KTessControl, KTessEval, KTask,
            KMesh, KTile };
Kind kindOf(const clang::FunctionDecl *FD);
bool hasAnnotation(const clang::Decl *D, llvm::StringRef Prefix, std::string *Out = nullptr);
// On D itself (not its redeclarations); *Out is the value after "name:".
bool hasOwnAnnotation(const clang::Decl *D, llvm::StringRef Prefix, std::string *Out = nullptr);
inline bool onDevice(Kind K) { return K != KHost; }
inline bool isShader(Kind K) {
  return K == KVertex || K == KFragment || K == KGeometry || K == KTessControl || K == KTessEval || K == KTask ||
         K == KMesh || K == KTile;
}
inline bool isEntry(Kind K) { return K == KCompute || isShader(K); }
inline bool onHost(Kind K) { return K == KHost || K == KHostDevice; }

// Must match enum koi__flags in koi.h (internal section).
enum : unsigned { FlagF16 = 1, FlagNoImmediates = 2, FlagUniformStd = 4, FlagTemplate = 8, FlagBarrier = 16,
                  FlagPrint = 32, FlagWgslBody = 64, FlagSubgroups = 128,
                  FlagMemoryModel = 256 /* GLSL: acquire/release atomics, under the Vulkan memory model */,
                  FlagCoopmat = 512 /* GLSL: cooperative matrices (VK_KHR_cooperative_matrix) */,
                  FlagWorkgroupVar = 1024 /* MSL item: a workgroup variable */,
                  FlagAtomic64 = 2048 /* MSL: 64-bit atomics */,
                  FlagAttachmentRead = 8192 /* koi_color_attachment_read */,
                  FlagPixelLocal = 16384 /* a __pixel_local__ parameter: its size in 32-bit words in bits 16-23 */,
                  FlagWgZero = 1u << 24 /* HLSL item: a groupshared variable the kernel zeroes as it starts */,
                  FlagInt16 = 1u << 25 /* HLSL: 16-bit types (native: -enable-16bit-types) */,
                  FlagBroken = 1u << 30 /* GLSL: not translatable; the text is the reason */ };

// Must match enum koi__param_kind and koi__param_flags in koi.h (internal section).
enum : unsigned { PBuffer = 1, PScalar = 2, PTexture = 3, PStorageTexture = 4, PSampler = 5, PVertex = 6, PInstance = 7 };
enum : unsigned { PFConst = 1, PFMultisampled = 2, PFComparison = 4, PFRead = 8, PFWrite = 16, PFArena = 32,
                  PFExplicit = 64, PFFiltered = 128, PFNonFiltering = 256, PFPixelPrivate = 512, PFUniform = 1024 };
// (Must match koi__stage in koi.h.) Tessellation and geometry are Vulkan's.
enum : unsigned { StageCompute = 0, StageVertex = 1, StageFragment = 2, StageTessControl = 3, StageTessEval = 4,
                  StageGeometry = 5, StageTask = 6, StageMesh = 7, StageTile = 8 };

struct AttrInfo {
  std::string Format;
  unsigned Offset = 0, Location = 0;
};

// One kernel parameter as described to the runtime (koi__param).
struct ParamInfo {
  std::string Name;
  unsigned Kind = PScalar;
  std::string WgslType; // buffer: element type; scalar: value type; handle: WGSL type
  std::string CType;    // C type used for the parameter in the launch stub
  unsigned Size = 0, Align = 0, Offset = 0;
  unsigned Flags = 0, Dim = 0, Sample = 0;
  unsigned Group = 0, Binding = 0; // PFExplicit: koiw_binding(group, binding)
  std::string Format;
  std::vector<AttrInfo> Attrs;
  std::string PtrExpr; // stub: the pointer passed for this parameter, if not Name (alloc.state)
  bool NoSig = false;  // stub: not a C parameter of its own (the second half of an allocator)
  bool isPtr() const { return Kind == PBuffer || Kind == PVertex || Kind == PInstance; }
  bool isHandle() const { return Kind == PTexture || Kind == PStorageTexture || Kind == PSampler; }
};

// One kernel's code for an address-model backend (GLSL for Vulkan).
struct KernelCode {
  std::string Deps, Body, Decls;
  unsigned Flags = 0, PushSize = 0, PrintOffset = 0;
  unsigned ArgsBlock = 0; // nonzero: the arguments are in a block of this size whose address is pushed
  std::vector<std::pair<std::string, unsigned>> Push; // parameter name: push-constant (or block) offset
};

// Must match koi__backend in koi.h (internal section).
enum : unsigned { BkWebgpu = 1, BkVulkan = 2, BkCpu = 4, BkMetal = 8, BkGles20 = 16, BkGles30 = 32, BkD3d12 = 64, BkD3d11 = 128 };
// The backends a namespaced function (__koiv_compute__, __koiw_device__, ...)
// is for; 0 for a generic one (__compute__, __device__).
unsigned entryBackends(const clang::FunctionDecl *FD);
unsigned backendBit(llvm::StringRef Name);  // "webgpu" -> BkWebgpu; 0 if unknown
const char *backendName(unsigned Bit);      // "Vulkan"
const char *backendPrefix(unsigned Bit);    // "koiv"
std::string backendList(unsigned Mask);     // "Vulkan and Metal"
std::string crossBackendCall(const clang::FunctionDecl *FD, unsigned Bit);

// A hook point (__hook__, koi__hookpoint). Types are the hook compiler's
// codes (KOI__HT in koi.h).
struct HookPoint {
  std::string Name;
  unsigned Ret = 0;
  std::vector<unsigned> Params;
  std::vector<std::string> Slots, Children, Buffers; // Buffers: koi_hook_buffers
  unsigned UBytes = 0;  // koi_hook_uniforms, rounded up to 16 (0 on a many-hook point: see ManyBytes)
  unsigned Many = 0;    // koi_hook_many: the selector parameter's index + 1, or 0
  unsigned ManyBytes = 0; // a many-hook point's koi_hook_uniforms per hook, in the implicit slot "koi_hu"
  std::string ParamSlot; // koi_hook_params: the buffer slot of per-call params, or ""
  unsigned ParamAt = 0;  // koi_hook_params: the parameter holding their base word index, + 1, or 0
  std::string Source;   // the default body as hook source; "" if defined in another file
};
// A hook point an entry reaches, and where its hidden parameters are
// (koi__hookuse).
struct HookUse {
  std::string Point;
  unsigned UOff = 0, Handle = 0;
};

struct KernelInfo {
  std::string Name, Deps, Body, ArgsDecl, HandlesDecl, IoType;
  unsigned Wg[3] = {1, 1, 1};
  unsigned Stage = StageCompute, NTargets = 0;
  std::vector<ParamInfo> Params;
  std::string InputCType; // fragment: C type of the input parameter (stub signature only)
  unsigned NLead = 0;     // mesh and task: leading pointer parameters (payload, outputs) the stub ignores
  std::string RetCType;   // shaders: C return type in the stub ("" for void)
  unsigned ArgsSize = 0, Flags = 0;
  bool NoCBody = false; // koiw_wgsl_file without a C body: nothing for CPU contexts
  std::string IoSig; // shaders: the varyings (locations, types, interpolation), for link-time checks
  clang::SourceLocation Loc;
  const clang::FunctionDecl *FD = nullptr;
  unsigned Backends = 0; // BkWebgpu etc.: the backends this kernel was compiled for
  unsigned Only = 0;     // namespaced (__koiv_compute__, ...): its backends; no CPU version
  bool HasWgsl = false, HasGlsl = false, HasMsl = false, HasGles = false, HasGles3 = false, HasHlsl = false, HasD11 = false;
  KernelCode Glsl, Msl, Gles, Gles3, Hlsl, D11; // D11: HLSL for Direct3D 11 (shader model 5.0); Gles: GLSL ES 1.00 (gles20), Gles3: GLSL ES 3.00 (gles30), Hlsl: Direct3D 12
  std::vector<HookUse> Hooks; // the hook points it reaches
};

// A named piece of module-scope WGSL (koi__item).
struct Item {
  std::string Name, Deps, Wgsl;
  unsigned Flags = 0;
  std::string Loc; // "file:line:col" of the C definition, for link-time checks
};

// A device printf format or assert (koi__fmt).
struct FmtInfo {
  unsigned Id = 0, Kind = 0, Line = 0;
  std::string Text, File, Func;
};

// Everything the stub writer needs from one translation unit.
struct TuOutput {
  std::string Source, TuHash;
  std::map<std::string, Item> Structs;             // by WGSL name (merged across files)
  std::vector<Item> Items;                         // functions, constants, workgroup variables
  std::set<std::string> DefinedExtern, UsedExtern; // C names of external device functions
  std::vector<KernelInfo> Kernels;
  std::vector<FmtInfo> Fmts;
  // The link-time note (koicc checks across files): tab-separated lines,
  //   I name hash loc                item (struct, function, constant)
  //   C caller callee loc declloc    call between device functions
  //   S stage name iotype iosig loc  shader
  //   W vertex fragment loc          shaders drawn together (koiw_draw)
  std::vector<std::string> Note;
  std::string StubTypes; // C definitions of struct types used by launch stubs
  std::set<std::string> WgslDeps; // .wgsl files read (koiw_wgsl_file), for dependency files
  // What the device code fixed about the target (a C constant expression:
  // what it says, "pointers are 8 bytes"): asserted in the stub, whose
  // koicc --koi-emit copy other compilers build for other targets.
  std::map<std::string, std::string> Asserts;
  unsigned Backends = 0;          // device backends compiled (BkWebgpu, BkVulkan) plus BkCpu
  std::map<std::string, Item> GlslStructs; // GLSL (Item::Wgsl holds the GLSL text)
  std::vector<Item> GlslItems;
  std::map<std::string, Item> MslStructs; // MSL
  std::vector<Item> MslItems;
  std::map<std::string, Item> HlslStructs; // HLSL (Direct3D 12)
  std::vector<Item> HlslItems;
  std::map<std::string, Item> D11Structs; // HLSL (Direct3D 11, shader model 5.0)
  std::vector<Item> D11Items;
  std::map<std::string, HookPoint> Hooks; // hook points declared in the file
};

// Hook points (hooks.cpp). collectHooks records and checks the file's hook
// points in T.Hooks; hooksReached lists those an entry point reaches
// through calls in this file (by name); hookParams appends the hidden
// parameters of each to Params, the uniforms at the argument block's end
// End (which it advances) and the handles from NHandle on, recording the
// uses in Uses. Handle parameters get WGSL types; scalar ones an array of
// vec4<f32>.
void collectHooks(clang::ASTContext &Ctx, clang::DiagnosticsEngine &Diags, TuOutput &T);
std::vector<std::string> hooksReached(const clang::FunctionDecl *Entry);
void hookParams(const TuOutput &T, const clang::FunctionDecl *Entry, uint64_t &End, unsigned &NHandle,
                std::vector<ParamInfo> &Params, std::vector<HookUse> &Uses);
bool isHookPoint(const clang::FunctionDecl *FD);

// Translates the translation unit to GLSL into T (glsl.cpp).
void emitGlsl(clang::ASTContext &Ctx, clang::DiagnosticsEngine &Diags, TuOutput &T, bool Strict, bool Generic);

// Translates the translation unit to MSL into T (msl.cpp).
void emitMsl(clang::ASTContext &Ctx, clang::DiagnosticsEngine &Diags, TuOutput &T, bool Strict, bool Generic);

// Translates the translation unit to HLSL (shader model 6.6) into T (hlsl.cpp).
void emitHlsl(clang::ASTContext &Ctx, clang::DiagnosticsEngine &Diags, TuOutput &T, bool Strict, bool Generic);
// ... and to HLSL for shader model 5.0 (Direct3D 11) into T's D11 fields (hlsl.cpp).
void emitHlsl11(clang::ASTContext &Ctx, clang::DiagnosticsEngine &Diags, TuOutput &T, bool Strict, bool Generic);

// Translates the translation unit's shaders to GLSL ES 1.00 (OpenGL ES 2.0)
// or GLSL ES 3.00 (OpenGL ES 3.0, WebGL 2) into T (gles.cpp).
void emitGles20(clang::ASTContext &Ctx, clang::DiagnosticsEngine &Diags, TuOutput &T, bool Strict, bool Generic);
void emitGles30(clang::ASTContext &Ctx, clang::DiagnosticsEngine &Diags, TuOutput &T, bool Strict, bool Generic);

bool writeStub(const TuOutput &T, const std::string &Path, std::string &Err);

// WGSL validation (Tint). Set by validate.cpp when it is linked in.
struct WgslDiag {
  bool Error; // else a note
  unsigned Line, Col;
  std::string Msg;
};
using WgslValidator = bool (*)(const std::string &Src, std::vector<WgslDiag> &Diags);
extern WgslValidator Validator;

// Backends: "webgpu", "vulkan", "cpu", in order (the first device backend is
// the one this parse defines a macro for); "name?" for a backend the user
// didn't ask for (its translation errors only disable kernels).
std::unique_ptr<clang::ASTConsumer> createConsumer(clang::CompilerInstance &CI, std::string OutPath,
                                                   std::vector<std::string> Backends);

} // namespace koi
