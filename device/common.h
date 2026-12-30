// common.h - helpers shared by the device pass's emitters (WGSL, GLSL).
#pragma once
#include "koi_device.h"
#include "clang/AST/AST.h"
#include <map>
#include <string>

namespace koi {

std::string hex8(uint64_t h);
uint64_t roundUp(uint64_t A, uint64_t V);
// The C type naming a parameter's type in a launch stub (emitter.cpp).
std::string stubCType(clang::ASTContext &Ctx, TuOutput &Out, clang::QualType QT);

// Names of the device built-ins (see koi.h) and their private variable names.
const std::map<std::string, std::string> &builtinVars();
unsigned builtinStage(const std::string &W);
std::string builtinCName(const std::string &W);
bool fragmentOnly(llvm::StringRef N);
const char *stageName(unsigned S);
// koi.h's swizzles (koi_<T>_<n>_swizzle<m>, koi_<T>_<n>_with<m>): T with
// "$s<k>" replaced by the component letter of constant argument k, and
// "$with" by a select in language Lang ('w' WGSL, 'g' GLSL 4.50, 'm' MSL, 'e'
// GLSL ES 1.00) that takes argument 1's components at the constant indices
// from argument 2 on and argument 0's elsewhere. On a bad index Err is set.
std::string swizzleTemplate(llvm::StringRef Fn, std::string T, const clang::CallExpr *C, clang::ASTContext &Ctx,
                            char Lang, std::string &Err);

// Texture and sampler handle types (see emitter.cpp).
struct HandleInfo {
  unsigned Kind; // PTexture, PStorageTexture, PSampler; 0: a type that needs an attribute (or the koiw_texture struct)
  std::string Wgsl; // sampled: full type; storage: the stem (texture_storage_2d)
  unsigned Dim = 0, Sample = 0, Flags = 0;
  char Chan = 'f'; // storage: channel type of the texel format (f, i, u)
  std::string Format; // storage texture declared with koi_storage_texture_type: its texel format
  unsigned Access = 0; // ... and its declared access (PFRead | PFWrite), 0 if inferred
  unsigned Api = 0;    // the backend API the type belongs to (BkWebgpu: koiw_ and WGPU types, BkVulkan: koiv_
                       // and Vk types); 0: generic (koi_)
};
extern const char *const RawTexture, *const RawSampler, *const VkRawTexture, *const VkRawSampler;
extern const char *const RawTextureC, *const RawSamplerC;
// "'koiv_texture2d' is a Vulkan type; WebGPU code can't use it", or "" if code for backend Bit may.
std::string foreignHandle(const clang::ValueDecl *D, unsigned Bit);
const HandleInfo *handleInfo(clang::QualType T);
bool isHandleType(clang::QualType T);
bool isRawHandle(clang::QualType T);
const HandleInfo *declHandle(const clang::ValueDecl *D);
std::string handleFormat(const clang::ValueDecl *D);

// Vertex formats (emitter.cpp): the WGSL type a format reads as ("" if
// unknown).
std::string vertexFormatRead(const std::string &F);

// Koi's vector and matrix types (koi.h).
struct VecInfo {
  const char *Wgsl;
  unsigned Size, Align;
  bool F16, Matrix;
  unsigned PackBits = 0;
  bool PackSigned = false;
};
const VecInfo *vecInfo(const clang::RecordDecl *RD);
// The packed formats (koi_unorm8x4, ..., koi_float16x2/x4): one word (u32)
// or two (vec2<u32>) on the device, read and written whole as .bits.
bool isPackedFormat(const clang::RecordDecl *RD);
// char and short.
bool isSmall(clang::QualType T);
// Why T can't be a __pixel_local__ struct's member (pixel-local storage
// holds 32-bit words: 32-bit scalars and vectors, packed formats, and
// structs and fixed arrays of them), or "".
std::string pixelLocalBad(clang::QualType T);
// koi_dptr(U) in the device pass.
bool isDptr(clang::QualType T);

} // namespace koi
