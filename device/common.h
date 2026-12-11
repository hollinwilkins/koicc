// common.h - helpers shared by the device pass's emitters (WGSL, GLSL).
#pragma once
#include "koi_device.h"
#include "clang/AST/AST.h"
#include <map>
#include <string>

namespace koi {

std::string hex8(uint64_t h);
uint64_t roundUp(uint64_t A, uint64_t V);

// Names of the device built-ins (see koi.h) and their private variable names.
const std::map<std::string, std::string> &builtinVars();
unsigned builtinStage(const std::string &W);
std::string builtinCName(const std::string &W);
bool fragmentOnly(llvm::StringRef N);
const char *stageName(unsigned S);

// Texture and sampler handle types (see emitter.cpp).
struct HandleInfo {
  unsigned Kind; // PTexture, PStorageTexture, PSampler; 0: a type that needs an attribute (or the koiw_texture struct)
  std::string Wgsl; // sampled: full type; storage: the stem (texture_storage_2d)
  unsigned Dim = 0, Sample = 0, Flags = 0;
  char Chan = 'f'; // storage: channel type of the texel format (f, i, u)
  std::string Format; // storage texture declared with koi_storage_texture_type: its texel format
  unsigned Access = 0; // ... and its declared access (PFRead | PFWrite), 0 if inferred
};
extern const char *const RawTexture, *const RawSampler;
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
// char and short.
bool isSmall(clang::QualType T);
// koi_dptr(U) in the device pass.
bool isDptr(clang::QualType T);

} // namespace koi
