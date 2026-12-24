// devlink.cpp - links device code across files (M28).
//
// A kernel's code uses device items (functions, structs, constants) that
// other files of the program may define. Each object's note (written by
// koi-device, see device/stub.cpp) lists its items and kernels for every
// backend:
//   X  backend name flags deps text      an item (backend: w WGSL, g GLSL, m MSL, h HLSL)
//   K  name tu source wdeps gflags gdeps gdecls gbody stage mdeps has hflags hdeps hdecls hbody
//                                         a kernel or shader (has: "wgmh" for its backends)
// (text fields escaped: \\ \n \t). The link step resolves each kernel's items
// within the set of objects it is given, in the order the runtime used to
// (WGSL: an item, then its dependencies; GLSL and MSL: dependencies first),
// assembles each kernel's GLSL as the Vulkan runtime did and compiles it to
// SPIR-V (and its HLSL, compiled to DXIL with DXC), and writes a C file that registers the result with the runtime
// (koi__linked, koi__link_table in koi.h). Kernels are named by their name
// and their file's hash, so link files of different libraries never mix.
#include "devlink.h"
#include "linkcheck.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>
#ifdef KOI_LINK_DXC
#include <dlfcn.h>
#include "WinAdapter.h"
#include "dxcapi.h"
#endif
#ifdef KOI_LINK_GLSLANG
#include <glslang/Include/glslang_c_interface.h>
#include <glslang/Public/resource_limits_c.h>
#endif

namespace koi {
namespace {

// Must match enum koi__flags in koi.h.
enum : unsigned { FTemplate = 8, FSubgroups = 128, FMemoryModel = 256, FCoopmat = 512, FAtomic64 = 2048,
                  FAtomicFloat = 4096, FFloat64 = 32768, FWgZero = 1u << 24, FInt16 = 1u << 25, FBroken = 1u << 30 };

std::string unesc(const std::string &S) {
  std::string O;
  for (size_t i = 0; i < S.size(); ++i) {
    if (S[i] != '\\' || i + 1 == S.size()) {
      O += S[i];
      continue;
    }
    char C = S[++i];
    O += C == 'n' ? '\n' : C == 't' ? '\t' : C;
  }
  return O;
}

// A C string literal, split at newlines.
std::string cstr(const std::string &S) {
  std::string O = "\"";
  for (unsigned char c : S) {
    if (c == '"' || c == '\\') O += '\\', O += (char)c;
    else if (c == '\n') O += "\\n\"\n    \"";
    else if (c == '\t') O += "\\t";
    else if (c < 32 || c == 127) {
      char B[8];
      snprintf(B, sizeof B, "\\%03o", c);
      O += B;
    } else O += (char)c;
  }
  return O + "\"";
}

std::vector<std::string> split(const std::string &Deps) {
  std::vector<std::string> R;
  size_t A = 0;
  while (A < Deps.size()) {
    size_t E = Deps.find(',', A);
    if (E == std::string::npos) E = Deps.size();
    if (E > A) R.push_back(Deps.substr(A, E - A));
    A = E + 1;
  }
  return R;
}

struct Item {
  std::string Name, Deps, Text, Obj;
  unsigned Flags = 0;
  int Index = -1; // in the link file's table of its backend
};

struct Kernel {
  std::string Name, Tu, Source, WDeps, GDeps, GDecls, GBody, MDeps, Obj, HDeps, HDecls, HBody;
  unsigned GFlags = 0, Stage = 0, HFlags = 0;
  bool HasW = false, HasG = false, HasM = false, HasH = false;
};

// One backend's resolution of a kernel: its items, or why it can't run.
struct Resolved {
  std::vector<Item *> Items;
  unsigned Flags = 0;
  std::string Why;     // empty: resolved
  bool Missing = false; // Why is a missing item (else an item that couldn't be translated)
  std::string Absent;   // the missing item
};

// Items by name. A name can have several definitions: the same text from
// different files (structs from a shared header), or, in archive members
// the program may not use, different ones (linkcheck reports those the
// program does use). A kernel takes its own file's, else the first.
using Table = std::map<std::string, std::vector<Item>>;

Item *pick(Table &T, const std::string &N, const std::string &Obj) {
  auto It = T.find(N);
  if (It == T.end()) return nullptr;
  for (auto &I : It->second)
    if (I.Obj == Obj) return &I;
  return &It->second.front();
}

// WGSL: each item, then what it depends on (module-scope order is free).
void closePre(Table &T, const std::string &Deps, const std::string &Obj, Resolved &R, std::set<std::string> &Seen) {
  for (auto &N : split(Deps)) {
    if (!R.Why.empty()) return;
    Item *I = pick(T, N, Obj);
    if (!I) {
      R.Why = "device item " + N + " is not defined by any file linked with it", R.Missing = true, R.Absent = N;
      return;
    }
    if (!Seen.insert(N).second) continue;
    R.Items.push_back(I);
    R.Flags |= I->Flags;
    closePre(T, I->Deps, Obj, R, Seen);
  }
}

// GLSL and MSL: what an item depends on, then the item (declare before use).
void closePost(Table &T, const std::string &Deps, const std::string &Obj, Resolved &R, std::set<std::string> &Seen,
               const char *Backend, int Depth) {
  if (Depth > 256) {
    R.Why = "device items nest too deeply", R.Missing = true;
    return;
  }
  for (auto &N : split(Deps)) {
    if (!R.Why.empty()) return;
    Item *I = pick(T, N, Obj);
    if (!I) {
      R.Why = "device item " + N + " is not defined by any file linked with it (" + Backend + ")", R.Missing = true;
      R.Absent = N;
      return;
    }
    if (Seen.count(N)) continue;
    if (I->Flags & FBroken) {
      R.Why = std::string("is not available on ") + Backend + ": " + I->Text;
      return;
    }
    closePost(T, I->Deps, Obj, R, Seen, Backend, Depth + 1);
    if (!R.Why.empty()) return;
    if (!Seen.insert(N).second) continue; // (a diamond)
    R.Items.push_back(I);
    R.Flags |= I->Flags;
  }
}

// The Vulkan runtime's GLSL around a kernel (moved here from koi.h).
const char PreludeHead[] =
    "#version 460\n"
    "#extension GL_EXT_buffer_reference : require\n"
    "#extension GL_EXT_buffer_reference2 : require\n"
    "#extension GL_EXT_samplerless_texture_functions : require\n"
    "#extension GL_EXT_shader_explicit_arithmetic_types : require\n"
    "#extension GL_EXT_shader_8bit_storage : require\n"
    "#extension GL_EXT_shader_16bit_storage : require\n"
    "#extension GL_EXT_scalar_block_layout : require\n"
    "#extension GL_EXT_control_flow_attributes : enable\n"
    "#extension GL_EXT_null_initializer : require\n";
// lavapipe (Mesa 26) loads from the first active lane's address when an
// address is uniform, even when no lane is active, so a loop that ends on a
// NULL pointer loads through NULL and faults. Addresses therefore pass
// through koi_addr, which on lavapipe moves the lowest 64 KiB (NULL plus a
// field offset) into a zeroed buffer whose address the runtime gives as
// specialization constants 0 and 1; elsewhere they are 0 and the driver
// folds koi_addr away.
const char NullPage[] =
    "layout(constant_id = 0) const uint koi_null_lo = 0u;\n"
    "layout(constant_id = 1) const uint koi_null_hi = 0u;\n"
    "uint64_t koi_addr(uint64_t p) {\n"
    "  return p >= 65536ul ? p : p + ((uint64_t(koi_null_hi) << 32) | uint64_t(koi_null_lo));\n"
    "}\n";
const char Prelude[] =
    "#define KOI_A0 gl_NumWorkGroups.x\n"
    "#define KOI_A1 gl_WorkGroupID.x\n"
    "#define KOI_A2 gl_WorkGroupID.y\n"
    "#define KOI_A3 gl_WorkGroupID.z\n"
    "#define KOI_A4 gl_LocalInvocationID.x\n"
    "#define KOI_A5 gl_LocalInvocationID.y\n"
    "#define KOI_A6 gl_LocalInvocationID.z\n"
    "#define KOI_A7 0u\n"
    "#define KOI_A8 0u\n"
    "layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer KOI_PW { uint v; };\n"
    "uint koi_print_reserve(uint n);\n"
    "void koi_print_word(uint i, uint v);\n"
    "int koi_rem(int a, int b) { return a - b * (a / b); }\n"
    "int64_t koi_rem(int64_t a, int64_t b) { return a - b * (a / b); }\n"
    "float koi_fmod(float x, float y) { return x - y * trunc(x / y); }\n"
    "double koi_fmod(double x, double y) { return x - y * trunc(x / y); }\n"
    "float16_t koi_fmod(float16_t x, float16_t y) { return x - y * trunc(x / y); }\n"
    "float koi_copysign(float x, float y) { return (floatBitsToUint(y) & 0x80000000u) != 0u ? -abs(x) : abs(x); }\n"
    "float koi_roundf(float x) { float t = trunc(x); if (abs(x - t) >= 0.5) t += sign(x); return t; }\n"
    "int koi_isnormal(float x) { uint e = (floatBitsToUint(x) >> 23) & 0xffu; return int(e != 0u && e != 0xffu); }\n"
    "int koi_signbit(float x) { return int(floatBitsToUint(x) >> 31); }\n"
    "float koi_cbrt(float x) { if (x == 0.0) return x; float r = pow(abs(x), 1.0 / 3.0); return x < 0.0 ? -r : r; }\n"
    "float koi_expm1(float x) { return exp(x) - 1.0; }\n"
    "float koi_log1p(float x) { return log(1.0 + x); }\n"
    "float koi_log10(float x) { return log2(x) * 0.30102999566398120; }\n"
    "float koi_nextafter(float x, float y) {\n"
    "  if (isnan(x) || isnan(y)) return x + y;\n"
    "  if (x == y) return y;\n"
    "  if (x == 0.0) return y > 0.0 ? uintBitsToFloat(1u) : -uintBitsToFloat(1u);\n"
    "  uint b = floatBitsToUint(x);\n"
    "  return uintBitsToFloat((y > x) == (x > 0.0) ? b + 1u : b - 1u);\n"
    "}\n"
    "float koi_remainder(float x, float y) { return x - y * roundEven(x / y); }\n"
    "uint koi_bits_u32(float x) { return floatBitsToUint(x); }\n"
    "uint koi_bits_u32(int x) { return uint(x); }\n"
    "uint koi_bits_u32(uint x) { return x; }\n"
    "int koi_bits_i32(float x) { return floatBitsToInt(x); }\n"
    "int koi_bits_i32(uint x) { return int(x); }\n"
    "int koi_bits_i32(int x) { return x; }\n"
    "float koi_bits_f32(uint x) { return uintBitsToFloat(x); }\n"
    "float koi_bits_f32(int x) { return intBitsToFloat(x); }\n"
    "float koi_bits_f32(float x) { return x; }\n"
    "int koi_dot(ivec2 a, ivec2 b) { return a.x * b.x + a.y * b.y; }\n"
    "int koi_dot(ivec3 a, ivec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }\n"
    "int koi_dot(ivec4 a, ivec4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }\n"
    "uint koi_dot(uvec2 a, uvec2 b) { return a.x * b.x + a.y * b.y; }\n"
    "uint koi_dot(uvec3 a, uvec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }\n"
    "uint koi_dot(uvec4 a, uvec4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }\n"
    "float koi_dot(vec2 a, vec2 b) { return dot(a, b); }\n"
    "float koi_dot(vec3 a, vec3 b) { return dot(a, b); }\n"
    "float koi_dot(vec4 a, vec4 b) { return dot(a, b); }\n"
    "float16_t koi_dot(f16vec2 a, f16vec2 b) { return dot(a, b); }\n"
    "float16_t koi_dot(f16vec3 a, f16vec3 b) { return dot(a, b); }\n"
    "float16_t koi_dot(f16vec4 a, f16vec4 b) { return dot(a, b); }\n"
    // 8- and 16-bit atomics: op on the low `bits` bits at byte address a, by
    // compare-and-swap on the word holding them; returns the old value.
    // op: 0 add, 1 sub, 2 and, 3 or, 4 xor, 5 exchange, 6 min, 7 max,
    // 8 compare-exchange (with cmp), 9 load, 10 signed min, 11 signed max.
    "uint koi_atomic_sub(uint64_t a, uint op, uint v, uint cmp, uint bits) {\n"
    "  uint64_t w = a & ~3ul;\n"
    "  uint sh = uint(a & 3ul) * 8u, m = ((1u << bits) - 1u) << sh;\n"
    "  if (op == 9u) return (atomicOr(KOI_PW(koi_addr(w)).v, 0u) & m) >> sh;\n"
    "  uint old = KOI_PW(koi_addr(w)).v;\n"
    "  for (;;) {\n"
    "    uint ov = (old & m) >> sh, nv = ov;\n"
    "    int so = bitfieldExtract(int(ov), 0, int(bits)), sv = bitfieldExtract(int(v), 0, int(bits));\n"
    "    switch (op) {\n"
    "    case 0u: nv = ov + v; break;\n"
    "    case 1u: nv = ov - v; break;\n"
    "    case 2u: nv = ov & v; break;\n"
    "    case 3u: nv = ov | v; break;\n"
    "    case 4u: nv = ov ^ v; break;\n"
    "    case 5u: nv = v; break;\n"
    "    case 6u: nv = min(ov, v & (m >> sh)); break;\n"
    "    case 7u: nv = max(ov, v & (m >> sh)); break;\n"
    "    case 8u: nv = ov == cmp ? v : ov; break;\n"
    "    case 10u: nv = uint(min(so, sv)); break;\n"
    "    case 11u: nv = uint(max(so, sv)); break;\n"
    "    }\n"
    "    uint nw = (old & ~m) | ((nv << sh) & m);\n"
    "    if (nw == old) return ov;\n"
    "    uint prev = atomicCompSwap(KOI_PW(koi_addr(w)).v, old, nw);\n"
    "    if (prev == old) return ov;\n"
    "    old = prev;\n"
    "  }\n"
    "}\n"
    "int koi_frexp_e(float x) { int e; frexp(x, e); return e; }\n"
    // WGSL's bit built-ins: offset and count clamped as WGSL clamps them
    // (GLSL leaves offset + count > 32 undefined), results of the argument's
    // type (GLSL's bitCount, findLSB and findMSB return int).
    "#define KOI_BITS_OC uint oc = min(o, 32u); uint cc = min(c, 32u - oc);\n"
    "uint koi_extract_bits(uint e, uint o, uint c) { KOI_BITS_OC return bitfieldExtract(e, int(oc), int(cc)); }\n"
    "int koi_extract_bits(int e, uint o, uint c) { KOI_BITS_OC return bitfieldExtract(e, int(oc), int(cc)); }\n"
    "uvec2 koi_extract_bits(uvec2 e, uint o, uint c) { KOI_BITS_OC return bitfieldExtract(e, int(oc), int(cc)); }\n"
    "uvec3 koi_extract_bits(uvec3 e, uint o, uint c) { KOI_BITS_OC return bitfieldExtract(e, int(oc), int(cc)); }\n"
    "uvec4 koi_extract_bits(uvec4 e, uint o, uint c) { KOI_BITS_OC return bitfieldExtract(e, int(oc), int(cc)); }\n"
    "uint koi_insert_bits(uint e, uint n, uint o, uint c) { KOI_BITS_OC return bitfieldInsert(e, n, int(oc), int(cc)); }\n"
    "int koi_insert_bits(int e, int n, uint o, uint c) { KOI_BITS_OC return bitfieldInsert(e, n, int(oc), int(cc)); }\n"
    "uint koi_count_one_bits(uint x) { return uint(bitCount(x)); }\n"
    "int koi_count_one_bits(int x) { return bitCount(x); }\n"
    "uint koi_first_trailing_bit(uint x) { return uint(findLSB(x)); }\n"
    "int koi_first_trailing_bit(int x) { return findLSB(x); }\n"
    "uint koi_first_leading_bit(uint x) { return uint(findMSB(x)); }\n"
    "int koi_first_leading_bit(int x) { return findMSB(x); }\n"
    "#define koi_select(f, t, c) ((c) ? (t) : (f))\n"
    "#define koi_saturate(x) clamp((x), 0.0, 1.0)\n";
const char SubgroupExt[] =
    "#extension GL_KHR_shader_subgroup_basic : require\n"
    "#extension GL_KHR_shader_subgroup_vote : enable\n"
    "#extension GL_KHR_shader_subgroup_arithmetic : enable\n"
    "#extension GL_KHR_shader_subgroup_ballot : enable\n"
    "#extension GL_KHR_shader_subgroup_shuffle : enable\n"
    "#extension GL_KHR_shader_subgroup_shuffle_relative : enable\n"
    "#extension GL_KHR_shader_subgroup_quad : enable\n";
// After the push constants (KOI_PRINT_ADDR). Words 0-3 are the header; [2]
// is the capacity in words.
const char PrintFns[] =
    "uint koi_print_reserve(uint n) {\n"
    "  uint o = atomicAdd(KOI_PW(KOI_PRINT_ADDR).v, n);\n"
    "  if (o + n > KOI_PW(KOI_PRINT_ADDR + 8ul).v || o + n < o) { atomicAdd(KOI_PW(KOI_PRINT_ADDR + 4ul).v, 1u); "
    "return 0xffffffffu; }\n"
    "  return 4u + o;\n"
    "}\n"
    "void koi_print_word(uint i, uint v) { KOI_PW(KOI_PRINT_ADDR + uint64_t(i) * 4ul).v = v; }\n";

// A kernel's GLSL, as the Vulkan runtime assembled it. The atomics
// extensions are always enabled: the SPIR-V declares their capabilities only
// when the kernel uses them, and the runtime checks the device has them.
std::string assembleGlsl(const Kernel &K, const Resolved &R) {
  unsigned F = K.GFlags | R.Flags;
  std::string S = PreludeHead;
  if (F & FMemoryModel)
    S += "#pragma use_vulkan_memory_model\n#extension GL_KHR_memory_scope_semantics : require\n"
         "#define KOI_NONPRIVATE nonprivate\n";
  else S += "#define KOI_NONPRIVATE\n";
  S += NullPage;
  S += Prelude;
  if (F & FSubgroups) S += SubgroupExt;
  if (F & FCoopmat) S += "#extension GL_KHR_cooperative_matrix : require\n#extension GL_KHR_memory_scope_semantics : require\n";
  S += "#extension GL_EXT_shader_atomic_int64 : enable\n";
  S += "#extension GL_EXT_shader_atomic_float : enable\n";
  // The shader's input attachments (koi_color_attachment_read) go before
  // the items, which may read them.
  std::string Decls = K.GDecls;
  for (size_t At; (At = Decls.find("layout(input_attachment_index")) != std::string::npos;) {
    size_t E = Decls.find('\n', At);
    E = E == std::string::npos ? Decls.size() : E + 1;
    S += Decls.substr(At, E - At);
    Decls.erase(At, E - At);
  }
  for (auto *I : R.Items) S += I->Text;
  S += Decls;
  S += PrintFns;
  S += K.GBody;
  return S;
}

uint64_t fnv(const std::string &S, uint64_t H = 0xcbf29ce484222325ull) {
  for (unsigned char c : S) H = (H ^ c) * 0x100000001b3ull;
  return H;
}

std::string readFile(const std::string &P) {
  std::ifstream F(P, std::ios::binary);
  std::stringstream S;
  S << F.rdbuf();
  return S.str();
}

#ifdef KOI_LINK_GLSLANG
glslang_stage_t glslangStage(unsigned Stage) {
  switch (Stage) { // koi__stage
  case 1: return GLSLANG_STAGE_VERTEX;
  case 2: return GLSLANG_STAGE_FRAGMENT;
  case 3: return GLSLANG_STAGE_TESSCONTROL;
  case 4: return GLSLANG_STAGE_TESSEVALUATION;
  case 5: return GLSLANG_STAGE_GEOMETRY;
  case 6: return GLSLANG_STAGE_TASK;
  case 7: return GLSLANG_STAGE_MESH;
  default: return GLSLANG_STAGE_COMPUTE;
  }
}
#endif

// GLSL to SPIR-V (from Cache when there), or an error message.
std::string compileSpirv(const std::string &Src, unsigned Stage, const std::string &Cache, std::vector<uint32_t> &Out) {
  uint64_t H = fnv(Src, fnv("glslang-16.7/koi-link-1/" + std::to_string(Stage)));
  char Name[64];
  snprintf(Name, sizeof Name, "/spirv-%016llx.spv", (unsigned long long)H);
  if (!Cache.empty()) {
    std::string B = readFile(Cache + Name);
    if (B.size() >= 20 && B.size() % 4 == 0) {
      Out.resize(B.size() / 4);
      memcpy(Out.data(), B.data(), B.size());
      if (Out[0] == 0x07230203u) return "";
    }
    Out.clear();
  }
#ifdef KOI_LINK_GLSLANG
  static bool Init = glslang_initialize_process();
  (void)Init;
  glslang_input_t In = {};
  In.language = GLSLANG_SOURCE_GLSL;
  In.stage = glslangStage(Stage);
  In.client = GLSLANG_CLIENT_VULKAN;
  In.client_version = GLSLANG_TARGET_VULKAN_1_3;
  In.target_language = GLSLANG_TARGET_SPV;
  In.target_language_version = GLSLANG_TARGET_SPV_1_6;
  In.code = Src.c_str();
  In.default_version = 460;
  In.default_profile = GLSLANG_NO_PROFILE;
  // Hook points' helpers (koi_hkh_*) stay though nothing calls them: the
  // runtime's hook code calls them (koi.h, "hooks").
  const int Keep = Src.find("koi_hkh_") != std::string::npos ? GLSLANG_MSG_KEEP_UNCALLED_BIT : 0;
  In.messages = (glslang_messages_t)(GLSLANG_MSG_DEFAULT_BIT | GLSLANG_MSG_SPV_RULES_BIT | GLSLANG_MSG_VULKAN_RULES_BIT | Keep);
  In.resource = glslang_default_resource();
  std::string Err;
  glslang_shader_t *Sh = glslang_shader_create(&In);
  glslang_program_t *P = nullptr;
  if (!glslang_shader_preprocess(Sh, &In) || !glslang_shader_parse(Sh, &In)) {
    Err = std::string("GLSL compile failed (a Koi bug; KOI_DUMP_GLSL=dir saves it):\n") + glslang_shader_get_info_log(Sh);
  } else {
    P = glslang_program_create();
    glslang_program_add_shader(P, Sh);
    if (!glslang_program_link(P, (glslang_messages_t)(GLSLANG_MSG_SPV_RULES_BIT | GLSLANG_MSG_VULKAN_RULES_BIT | Keep))) {
      Err = std::string("GLSL link failed: ") + glslang_program_get_info_log(P);
    } else {
      glslang_program_SPIRV_generate(P, In.stage);
      Out.resize(glslang_program_SPIRV_get_size(P));
      glslang_program_SPIRV_get(P, Out.data());
    }
  }
  if (P) glslang_program_delete(P);
  glslang_shader_delete(Sh);
  if (!Err.empty()) return Err;
  if (!Cache.empty()) {
    std::string Tmp = Cache + Name + "." + std::to_string(getpid());
    std::ofstream F(Tmp, std::ios::binary);
    F.write((const char *)Out.data(), Out.size() * 4);
    F.close();
    if (F) rename(Tmp.c_str(), (Cache + Name).c_str());
    else remove(Tmp.c_str());
  }
  return "";
#else
  return "this koicc was built without glslang, so it can't compile Vulkan kernels";
#endif
}

// A compute module with zero-initialized workgroup variables (Koi's
// `shared ... = {}`) gets a WorkgroupSize built-in constant equal to its
// LocalSize, as glslang wrote before SPIR-V 1.6 (still valid there, though
// deprecated). MoltenVK's SPIRV-Cross clears such variables in a loop over
// gl_WorkGroupSize and declares it only from that built-in; without it the
// Metal source doesn't compile.
void addWorkgroupSize(std::vector<uint32_t> &W) {
  enum { OpEntryPoint = 15, OpExecutionMode = 16, OpTypeInt = 21, OpTypeVector = 23, OpConstant = 43,
         OpConstantComposite = 44, OpFunction = 54, OpVariable = 59, OpDecorate = 71 };
  if (W.size() < 5) return;
  bool Compute = false, ZeroWg = false;
  uint32_t Size[3] = {0, 0, 0}, U = 0, V3 = 0;
  size_t FirstDecorate = 0, FirstFunction = 0;
  for (size_t i = 5; i < W.size();) {
    unsigned N = W[i] >> 16, Op = W[i] & 0xffff;
    if (N == 0 || i + N > W.size()) return;
    if (Op == OpEntryPoint && N >= 2 && W[i + 1] == 5 /* GLCompute */) Compute = true;
    if (Op == OpExecutionMode && N == 6 && W[i + 2] == 17 /* LocalSize */) Size[0] = W[i + 3], Size[1] = W[i + 4], Size[2] = W[i + 5];
    if (Op == OpDecorate && N >= 4 && W[i + 2] == 11 /* BuiltIn */ && W[i + 3] == 25 /* WorkgroupSize */) return;
    if (Op == OpDecorate && !FirstDecorate) FirstDecorate = i;
    if (Op == OpTypeInt && N == 4 && W[i + 2] == 32 && W[i + 3] == 0) U = W[i + 1];
    if (Op == OpTypeVector && N == 4 && U && W[i + 2] == U && W[i + 3] == 3) V3 = W[i + 1];
    if (Op == OpVariable && N == 5 && W[i + 3] == 4 /* Workgroup */) ZeroWg = true;
    if (Op == OpFunction) {
      FirstFunction = i;
      break;
    }
    i += N;
  }
  if (!Compute || !ZeroWg || !Size[0] || !FirstDecorate || !FirstFunction) return;
  uint32_t &Bound = W[3];
  std::vector<uint32_t> Defs;
  if (!U) U = Bound++, Defs.insert(Defs.end(), {4u << 16 | OpTypeInt, U, 32, 0});
  if (!V3) V3 = Bound++, Defs.insert(Defs.end(), {4u << 16 | OpTypeVector, V3, U, 3});
  uint32_t C[3];
  for (int k = 0; k < 3; ++k) C[k] = Bound++, Defs.insert(Defs.end(), {4u << 16 | OpConstant, U, C[k], Size[k]});
  uint32_t Wgs = Bound++;
  Defs.insert(Defs.end(), {6u << 16 | OpConstantComposite, V3, Wgs, C[0], C[1], C[2]});
  W.insert(W.begin() + FirstFunction, Defs.begin(), Defs.end()); // (the later position first)
  W.insert(W.begin() + FirstDecorate, {4u << 16 | OpDecorate, Wgs, 11, 25});
}

// Capabilities the device must have that the SPIR-V declares (OpCapability).
unsigned spirvNeeds(const std::vector<uint32_t> &W) {
  unsigned F = 0;
  for (size_t i = 5; i < W.size();) {
    unsigned N = W[i] >> 16, Op = W[i] & 0xffff;
    if (N == 0) break;
    if (Op == 17 && i + 1 < W.size()) { // OpCapability
      unsigned C = W[i + 1];
      if (C == 12) F |= FAtomic64;                                   // Int64Atomics
      if (C == 6033) F |= FAtomicFloat;                              // AtomicFloat32AddEXT
      if (C == 10) F |= FFloat64;                                    // Float64
    }
    if (Op == 54) break; // OpFunction: capabilities come first
    i += N;
  }
  return F;
}

// ---- Direct3D 12 (M31): HLSL for shader model 6.6, compiled to DXIL by DXC.
// The prelude: the root constants (Koi's one root signature: 64 32-bit
// constants at b0, the descriptor heaps indexed directly), global memory
// through each allocation's raw view (koi.h, "Direct3D 12": a pointer's high
// word names the view, its low word is the offset), and the helpers the
// emitter's code calls (device/hlsl.cpp).
const char HlslPrelude[] = R"KOIHLSL(#define KOI_ROOT_SIGNATURE "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT | CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | SAMPLER_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=64, b0)"
cbuffer KoiRoot : register(b0) { uint4 koi_pc[16]; }
static uint3 koi_gid, koi_lid, koi_wid, koi_nwg;
static uint koi_li, koi_vid, koi_iid, koi_sid, koi_smi, koi_cpid, koi_pid;
static float3 koi_tc;
static uint64_t koi_mid;
static float4 koi_fc;
static bool koi_ff;
// Texture sizes, levels, layers and samples; gathers by component.
template<typename T> uint koi_dims_1D(T t, uint l) { uint w, n; t.GetDimensions(l, w, n); return w; }
template<typename T> uint2 koi_dims_2D(T t, uint l) { uint w, h, n; t.GetDimensions(l, w, h, n); return uint2(w, h); }
template<typename T> uint2 koi_dims_Cube(T t, uint l) { uint w, h, n; t.GetDimensions(l, w, h, n); return uint2(w, h); }
template<typename T> uint2 koi_dims_2DArray(T t, uint l) { uint w, h, e, n; t.GetDimensions(l, w, h, e, n); return uint2(w, h); }
template<typename T> uint2 koi_dims_CubeArray(T t, uint l) { uint w, h, e, n; t.GetDimensions(l, w, h, e, n); return uint2(w, h); }
template<typename T> uint3 koi_dims_3D(T t, uint l) { uint w, h, d, n; t.GetDimensions(l, w, h, d, n); return uint3(w, h, d); }
template<typename T> uint koi_levels_1D(T t) { uint w, n; t.GetDimensions(0u, w, n); return n; }
template<typename T> uint koi_levels_2D(T t) { uint w, h, n; t.GetDimensions(0u, w, h, n); return n; }
template<typename T> uint koi_levels_Cube(T t) { uint w, h, n; t.GetDimensions(0u, w, h, n); return n; }
template<typename T> uint koi_levels_2DArray(T t) { uint w, h, e, n; t.GetDimensions(0u, w, h, e, n); return n; }
template<typename T> uint koi_levels_CubeArray(T t) { uint w, h, e, n; t.GetDimensions(0u, w, h, e, n); return n; }
template<typename T> uint koi_levels_3D(T t) { uint w, h, d, n; t.GetDimensions(0u, w, h, d, n); return n; }
template<typename T> uint koi_layers_2DArray(T t) { uint w, h, e, n; t.GetDimensions(0u, w, h, e, n); return e; }
template<typename T> uint koi_layers_CubeArray(T t) { uint w, h, e, n; t.GetDimensions(0u, w, h, e, n); return e; }
template<typename T> uint2 koi_dims_2DMS(T t) { uint w, h, n; t.GetDimensions(w, h, n); return uint2(w, h); }
template<typename T> uint koi_samples_2DMS(T t) { uint w, h, n; t.GetDimensions(w, h, n); return n; }
template<typename T> uint koi_dims_rw1D(T t) { uint w; t.GetDimensions(w); return w; }
template<typename T> uint2 koi_dims_rw2D(T t) { uint w, h; t.GetDimensions(w, h); return uint2(w, h); }
template<typename T> uint2 koi_dims_rw2DArray(T t) { uint w, h, e; t.GetDimensions(w, h, e); return uint2(w, h); }
template<typename T> uint koi_layers_rw2DArray(T t) { uint w, h, e; t.GetDimensions(w, h, e); return e; }
template<typename T> uint3 koi_dims_rw3D(T t) { uint w, h, d; t.GetDimensions(w, h, d); return uint3(w, h, d); }
#define koi_gather(t, s, c, i) ((i) == 0 ? (t).GatherRed(s, c) : (i) == 1 ? (t).GatherGreen(s, c) : (i) == 2 ? (t).GatherBlue(s, c) : (t).GatherAlpha(s, c))
static uint64_t koi_print_addr;
uint koi_c32(uint o) { return koi_pc[o >> 4u][(o >> 2u) & 3u]; }
uint64_t koi_c64(uint o) { return uint64_t(koi_c32(o)) | (uint64_t(koi_c32(o + 4u)) << 32); }
uint koi_c16(uint o) { return (koi_c32(o & ~3u) >> ((o & 2u) * 8u)) & 0xffffu; }
uint koi_c8(uint o) { return (koi_c32(o & ~3u) >> ((o & 3u) * 8u)) & 0xffu; }
int koi_c8s(uint o) { return int(koi_c8(o) << 24u) >> 24; }
RWByteAddressBuffer koi_buf(uint64_t a) {
  uint i = uint(a >> 32) - 0x4000u;
  return ResourceDescriptorHeap[NonUniformResourceIndex(i < 16128u ? i : 0u)];
}
template<typename T> T koi_gload(uint64_t a) { return koi_buf(a).Load<T>(uint(a)); }
template<typename T> T koi_gstore(uint64_t a, T v) { koi_buf(a).Store<T>(uint(a), v); return v; }
uint koi_g8(uint64_t a) { return (koi_buf(a).Load(uint(a) & ~3u) >> ((uint(a) & 3u) * 8u)) & 0xffu; }
int koi_g8s(uint64_t a) { return int(koi_g8(a) << 24u) >> 24; }
void koi_st8(uint64_t a, uint v) {
  uint sh = (uint(a) & 3u) * 8u, o = uint(a) & ~3u;
  koi_buf(a).InterlockedAnd(o, ~(0xffu << sh));
  koi_buf(a).InterlockedOr(o, (v & 0xffu) << sh);
}
uint koi_gst8(uint64_t a, uint v) { koi_st8(a, v); return v; }
int koi_gst8s(uint64_t a, int v) { koi_st8(a, uint(v)); return v; }
uint4 koi_unpack_u8(uint w) { return uint4(w & 0xffu, (w >> 8u) & 0xffu, (w >> 16u) & 0xffu, w >> 24u); }
int4 koi_unpack_i8(uint w) { return int4(int(w << 24u) >> 24, int(w << 16u) >> 24, int(w << 8u) >> 24, int(w) >> 24); }
uint koi_pack_u8(uint4 v) { v &= 0xffu; return v.x | (v.y << 8u) | (v.z << 16u) | (v.w << 24u); }
uint4 koi_gst_u8x4(uint64_t a, uint4 v) { koi_gstore<uint>(a, koi_pack_u8(v)); return v; }
int4 koi_gst_i8x4(uint64_t a, int4 v) { koi_gstore<uint>(a, koi_pack_u8(uint4(v))); return v; }
uint64_t koi_dbits(double d) { uint lo, hi; asuint(d, lo, hi); return uint64_t(lo) | (uint64_t(hi) << 32); }
double koi_bitsd(uint64_t b) { return asdouble(uint(b), uint(b >> 32)); }
// Atomics on memory: the old value.
#define KOI_ATOM(N, F, T) T koi_atom_##N(uint64_t a, T v) { T o; koi_buf(a).F(uint(a), v, o); return o; }
#define KOI_ATOMS(T, S) KOI_ATOM(add, InterlockedAdd##S, T) KOI_ATOM(and, InterlockedAnd##S, T) \
  KOI_ATOM(or, InterlockedOr##S, T) KOI_ATOM(xor, InterlockedXor##S, T) KOI_ATOM(min, InterlockedMin##S, T) \
  KOI_ATOM(max, InterlockedMax##S, T) KOI_ATOM(xchg, InterlockedExchange##S, T) \
  T koi_atom_cas(uint64_t a, T c, T v) { T o; koi_buf(a).InterlockedCompareExchange##S(uint(a), c, v, o); return o; }
KOI_ATOMS(uint, )
KOI_ATOMS(int, )
KOI_ATOMS(uint64_t, 64)
KOI_ATOMS(int64_t, 64)
#define KOI_ATOM_F(N, E) float koi_atom_f##N(uint64_t a, float v) { \
    uint o = koi_buf(a).Load(uint(a)); \
    for (;;) { uint p; koi_buf(a).InterlockedCompareExchange(uint(a), o, asuint(E), p); if (p == o) return asfloat(o); o = p; } }
KOI_ATOM_F(add, asfloat(o) + v)
KOI_ATOM_F(min, min(asfloat(o), v))
KOI_ATOM_F(max, max(asfloat(o), v))
// 8- and 16-bit atomics: op on the low `bits` bits at byte address a, by
// compare-and-swap on the word holding them; returns the old value.
// op: 0 add, 1 sub, 2 and, 3 or, 4 xor, 5 exchange, 6 min, 7 max,
// 8 compare-exchange (with cmp), 9 load, 10 signed min, 11 signed max.
uint koi_atomic_sub(uint64_t a, uint op, uint v, uint cmp, uint bits) {
  uint w = uint(a) & ~3u, sh = (uint(a) & 3u) * 8u, m = ((1u << bits) - 1u) << sh;
  uint old;
  koi_buf(a).InterlockedOr(w, 0u, old);
  if (op == 9u) return (old & m) >> sh;
  for (;;) {
    uint ov = (old & m) >> sh, nv = ov;
    int so = int(ov << (32u - bits)) >> (32u - bits), sv = int(v << (32u - bits)) >> (32u - bits);
    switch (op) {
    case 0u: nv = ov + v; break;
    case 1u: nv = ov - v; break;
    case 2u: nv = ov & v; break;
    case 3u: nv = ov | v; break;
    case 4u: nv = ov ^ v; break;
    case 5u: nv = v; break;
    case 6u: nv = min(ov, v & (m >> sh)); break;
    case 7u: nv = max(ov, v & (m >> sh)); break;
    case 8u: nv = ov == cmp ? v : ov; break;
    case 10u: nv = uint(min(so, sv)); break;
    case 11u: nv = uint(max(so, sv)); break;
    }
    uint nw = (old & ~m) | ((nv << sh) & m);
    if (nw == old) return ov;
    uint prev;
    koi_buf(a).InterlockedCompareExchange(w, old, nw, prev);
    if (prev == old) return ov;
    old = prev;
  }
}
// printf: words 0-3 of the buffer are its header; [2] is the capacity in words.
uint koi_print_reserve(uint n) {
  if (koi_print_addr == 0ull) return 0xffffffffu;
  uint o = koi_atom_add(koi_print_addr, n);
  if (o + n > koi_gload<uint>(koi_print_addr + 8ull) || o + n < o) {
    koi_atom_add(koi_print_addr + 4ull, 1u);
    return 0xffffffffu;
  }
  return 4u + o;
}
void koi_print_word(uint i, uint v) { koi_gstore<uint>(koi_print_addr + uint64_t(i) * 4ull, v); }
// libm and WGSL's built-ins.
float koi_frexp_m(float x, out float e) {
  uint b = asuint(x), ex = (b >> 23u) & 0xffu;
  if (x == 0.0f || ex == 0xffu) { e = 0.0f; return x; }
  int bias = 126;
  if (ex == 0u) { x *= 33554432.0f; b = asuint(x); ex = (b >> 23u) & 0xffu; bias = 151; }
  e = float(int(ex) - bias);
  return asfloat((b & 0x807fffffu) | 0x3f000000u);
}
int koi_frexp_e(float x) { float e; koi_frexp_m(x, e); return int(e); }
float koi_ldexp(float x, int e) {
  // (in two steps, so 2^e stays finite where x * 2^e is)
  int h = e / 2;
  return x * exp2(float(h)) * exp2(float(e - h));
}
float koi_copysign(float x, float y) { return asfloat((asuint(x) & 0x7fffffffu) | (asuint(y) & 0x80000000u)); }
float koi_asinh(float x) { float a = abs(x); return koi_copysign(log(a + sqrt(a * a + 1.0f)), x); }
float koi_acosh(float x) { return log(x + sqrt(x * x - 1.0f)); }
float koi_atanh(float x) { return 0.5f * log((1.0f + x) / (1.0f - x)); }
uint koi_bits_mask(uint c) { return c >= 32u ? 0xffffffffu : (1u << c) - 1u; }
#define KOI_BITS_OC uint oc = min(o, 32u); uint cc = min(c, 32u - oc);
uint koi_extract_bits(uint e, uint o, uint c) { KOI_BITS_OC return cc == 0u ? 0u : (e >> oc) & koi_bits_mask(cc); }
uint2 koi_extract_bits(uint2 e, uint o, uint c) { KOI_BITS_OC return cc == 0u ? (uint2)0 : (e >> oc) & koi_bits_mask(cc); }
uint3 koi_extract_bits(uint3 e, uint o, uint c) { KOI_BITS_OC return cc == 0u ? (uint3)0 : (e >> oc) & koi_bits_mask(cc); }
uint4 koi_extract_bits(uint4 e, uint o, uint c) { KOI_BITS_OC return cc == 0u ? (uint4)0 : (e >> oc) & koi_bits_mask(cc); }
int koi_extract_bits(int e, uint o, uint c) { KOI_BITS_OC return cc == 0u ? 0 : (e << (32u - oc - cc)) >> (32u - cc); }
uint koi_insert_bits(uint e, uint n, uint o, uint c) {
  KOI_BITS_OC uint m = cc == 0u ? 0u : koi_bits_mask(cc) << oc;
  return (e & ~m) | ((n << oc) & m);
}
int koi_insert_bits(int e, int n, uint o, uint c) { return int(koi_insert_bits(uint(e), uint(n), o, c)); }
uint koi_first_leading_bit(uint x) { return firstbithigh(x); }
int koi_first_leading_bit(int x) { return int(firstbithigh(x)); }
uint koi_first_trailing_bit(uint x) { return firstbitlow(x); }
int koi_first_trailing_bit(int x) { return int(firstbitlow(x)); }
#define koi_select(f, t, c) select((c), (t), (f))
#define koi_fwidth_fine(x) (abs(ddx_fine(x)) + abs(ddy_fine(x)))
#define koi_fwidth_coarse(x) (abs(ddx_coarse(x)) + abs(ddy_coarse(x)))
#define koi_wave_inclusive_add(x) (WavePrefixSum(x) + (x))
#define koi_wave_shuffle_xor(x, m) WaveReadLaneAt((x), WaveGetLaneIndex() ^ (m))
#define koi_wave_shuffle_up(x, d) WaveReadLaneAt((x), WaveGetLaneIndex() - (d))
#define koi_wave_shuffle_down(x, d) WaveReadLaneAt((x), WaveGetLaneIndex() + (d))
uint koi_pack4x8unorm(float4 v) { return koi_pack_u8(uint4(round(saturate(v) * 255.0f))); }
uint koi_pack4x8snorm(float4 v) { return koi_pack_u8(uint4(int4(round(clamp(v, -1.0f, 1.0f) * 127.0f)))); }
float4 koi_unpack4x8unorm(uint w) { return float4(koi_unpack_u8(w)) / 255.0f; }
float4 koi_unpack4x8snorm(uint w) { return max(float4(koi_unpack_i8(w)) / 127.0f, -1.0f); }
uint koi_pack2x16unorm(float2 v) { uint2 b = uint2(round(saturate(v) * 65535.0f)); return b.x | (b.y << 16u); }
uint koi_pack2x16snorm(float2 v) { int2 b = int2(round(clamp(v, -1.0f, 1.0f) * 32767.0f)); return (uint(b.x) & 0xffffu) | (uint(b.y) << 16u); }
float2 koi_unpack2x16unorm(uint w) { return float2(w & 0xffffu, w >> 16u) / 65535.0f; }
float2 koi_unpack2x16snorm(uint w) { return max(float2(int(w << 16u) >> 16, int(w) >> 16) / 32767.0f, -1.0f); }
uint koi_pack2x16float(float2 v) { return f32tof16(v.x) | (f32tof16(v.y) << 16u); }
float2 koi_unpack2x16float(uint w) { return float2(f16tof32(w), f16tof32(w >> 16u)); }
)KOIHLSL";

// A kernel's HLSL: the prelude, its items, KOI_WG_ZERO (zeroing its
// workgroup variables, which HLSL can't initialize, as the kernel starts:
// the "// koi-wgzero: name count type" lines of the groupshared items) and
// the kernel.
std::string assembleHlsl(const Kernel &K, const Resolved &R) {
  std::string S = HlslPrelude, Zero;
  for (auto *I : R.Items) {
    S += I->Text;
    if (!(I->Flags & FWgZero)) continue;
    size_t P = I->Text.find("// koi-wgzero: ");
    if (P == std::string::npos) continue;
    std::istringstream L(I->Text.substr(P + 15, I->Text.find('\n', P) - P - 15));
    std::string Name, Type;
    unsigned long N = 0;
    L >> Name >> N;
    std::getline(L, Type);
    Type = Type.substr(Type.find_first_not_of(' '));
    // (an element that is itself an array: element by element)
    std::string Inner, Sub;
    if (size_t B = Type.find('['); B != std::string::npos) {
      Sub = "[j]";
      Inner = "for (uint j = 0u; j < " + Type.substr(B + 1, Type.find(']') - B - 1) + "u; ++j) ";
      Type = Type.substr(0, B);
    }
    if (N == 0) Zero += " if (li == 0u) { " + Inner + Name + Sub + " = (" + Type + ")0; }";
    else Zero += " for (uint i = li; i < " + std::to_string(N) + "u; i += n) { " + Inner + Name + "[i]" + Sub + " = (" + Type + ")0; }";
  }
  S += "#define KOI_WG_ZERO(li, n) {" + Zero + (Zero.empty() ? "" : " GroupMemoryBarrierWithGroupSync();") + " }\n";
  S += K.HDecls;
  S += K.HBody;
  return S;
}

// The shader flags of a DXIL container (its SFI0 part), as koi__flags the
// device must have: doubles and 64-bit atomics.
unsigned dxilNeeds(const std::vector<unsigned char> &B) {
  if (B.size() < 32 || memcmp(B.data(), "DXBC", 4) != 0) return 0;
  uint32_t N;
  memcpy(&N, &B[28], 4);
  for (uint32_t i = 0; i < N && 32 + 4 * i + 4 <= B.size(); ++i) {
    uint32_t O;
    memcpy(&O, &B[32 + 4 * i], 4);
    if (O + 16 > B.size() || memcmp(&B[O], "SFI0", 4) != 0) continue;
    uint64_t F;
    memcpy(&F, &B[O + 8], 8);
    // D3D_SHADER_REQUIRES_DOUBLES; _ATOMIC_INT64_ON_GROUP_SHARED and _ON_DESCRIPTOR_HEAP_RESOURCE
    return ((F & 1) ? FFloat64 : 0) | ((F & 0x10800000ull) ? FAtomic64 : 0);
  }
  return 0;
}

// HLSL to DXIL (from Cache when there), or an error message.
// Native 16-bit types only for a kernel using them: the DXIL of one
// compiled with them needs the device's native 16-bit operations.
std::string compileDxil(const std::string &Src, unsigned Stage, bool Int16, const std::string &Dxc,
                        const std::string &Cache, std::vector<unsigned char> &Out) {
  // the profile by koi__stage: kernels, vertex, pixel, hull, domain,
  // geometry, amplification and mesh shaders
  static const wchar_t *const Profiles[] = {L"cs_6_6", L"vs_6_6", L"ps_6_6", L"hs_6_6",
                                             L"ds_6_6", L"gs_6_6", L"as_6_6", L"ms_6_6"};
  static const char *const Short[] = {"cs", "vs", "ps", "hs", "ds", "gs", "as", "ms"};
  if (Stage > 7) Stage = 0;
  const wchar_t *Profile = Profiles[Stage];
  const wchar_t *Args[] = {L"-T", Profile, L"-E", L"main", L"-HV", L"2021", L"-Qstrip_debug",
                           L"-Qstrip_reflect", L"-enable-16bit-types"};
  const unsigned NArgs = sizeof Args / sizeof *Args - (Int16 ? 0 : 1);
  uint64_t H = fnv(Src, fnv(std::string("dxc-1.10.2611/koi-link-1/") + Short[Stage] +
                                "_6_6" + (Int16 ? "/16" : "")));
  char Name[64];
  snprintf(Name, sizeof Name, "/dxil-%016llx.dxil", (unsigned long long)H);
  if (!Cache.empty()) {
    std::string B = readFile(Cache + Name);
    if (B.size() >= 32 && B.compare(0, 4, "DXBC") == 0) {
      Out.assign(B.begin(), B.end());
      return "";
    }
  }
#ifdef KOI_LINK_DXC
  static IDxcCompiler3 *C = nullptr;
  static std::string LoadErr;
  if (!C && LoadErr.empty()) {
    // libdxil (validation and signing) beside it, loaded first so that
    // libdxcompiler finds it by name.
    std::string Dir = Dxc.substr(0, Dxc.rfind('/') + 1);
    dlopen((Dir + "libdxil.so").c_str(), RTLD_NOW | RTLD_GLOBAL);
    void *L = dlopen(Dxc.c_str(), RTLD_NOW | RTLD_LOCAL);
    auto Create = L ? (DxcCreateInstanceProc)dlsym(L, "DxcCreateInstance") : nullptr;
    if (!Create) LoadErr = "cannot load DXC (" + Dxc + "): " + (dlerror() ? dlerror() : "no DxcCreateInstance");
    else if (FAILED(Create(CLSID_DxcCompiler, __uuidof(IDxcCompiler3), (void **)&C)) || !C)
      LoadErr = "DXC (" + Dxc + ") would not start";
  }
  if (!C) return LoadErr;
  DxcBuffer In = {Src.data(), Src.size(), DXC_CP_UTF8};
  IDxcResult *Res = nullptr;
  if (FAILED(C->Compile(&In, (LPCWSTR *)Args, NArgs, nullptr, __uuidof(IDxcResult), (void **)&Res)) || !Res)
    return "DXC failed to run";
  HRESULT St = E_FAIL;
  Res->GetStatus(&St);
  std::string Err;
  if (FAILED(St)) {
    IDxcBlobUtf8 *E = nullptr;
    Res->GetOutput(DXC_OUT_ERRORS, __uuidof(IDxcBlobUtf8), (void **)&E, nullptr);
    Err = std::string("HLSL compile failed (a Koi bug; KOI_DUMP_HLSL=dir saves it):\n") +
          (E && E->GetStringLength() ? std::string(E->GetStringPointer(), E->GetStringLength()) : "(no message)");
    if (E) E->Release();
  } else {
    IDxcBlob *O = nullptr;
    Res->GetOutput(DXC_OUT_OBJECT, __uuidof(IDxcBlob), (void **)&O, nullptr);
    if (O) {
      const unsigned char *P = (const unsigned char *)O->GetBufferPointer();
      Out.assign(P, P + O->GetBufferSize());
      O->Release();
    }
    if (Out.empty()) Err = "DXC returned no DXIL";
  }
  Res->Release();
  if (!Err.empty()) return Err;
  if (!Cache.empty()) {
    std::string Tmp = Cache + Name + "." + std::to_string(getpid());
    std::ofstream F(Tmp, std::ios::binary);
    F.write((const char *)Out.data(), Out.size());
    F.close();
    if (F) rename(Tmp.c_str(), (Cache + Name).c_str());
    else remove(Tmp.c_str());
  }
  return "";
#else
  (void)Dxc;
  return "this koicc was built without DXC, so it can't compile Direct3D 12 kernels";
#endif
}

} // namespace

int writeDeviceLink(const std::vector<std::string> &Inputs, const std::string &Out, const DevLinkOptions &O) {
  std::vector<NoteLine> L = readNotes(Inputs);
  Table W, G, M, Hl;
  std::vector<Kernel> Ks;
  std::set<std::pair<std::string, std::string>> Seen; // (name, tu)
  int Errors = 0;
  for (auto &X : L) {
    auto &F = X.F;
    if (F[0] == "X" && F.size() >= 6) {
      Table &T = F[1] == "w" ? W : F[1] == "g" ? G : F[1] == "h" ? Hl : M;
      Item I;
      I.Name = F[2], I.Flags = (unsigned)strtoul(F[3].c_str(), nullptr, 10), I.Deps = F[4], I.Text = unesc(F[5]);
      I.Obj = X.Obj;
      auto &V = T[I.Name];
      bool Same = false;
      for (auto &J : V) Same |= J.Text == I.Text;
      if (!Same) V.push_back(I);
    } else if (F[0] == "K" && F.size() >= 12) {
      Kernel K;
      K.Name = F[1], K.Tu = F[2], K.Source = unesc(F[3]), K.WDeps = F[4];
      K.GFlags = (unsigned)strtoul(F[5].c_str(), nullptr, 10), K.GDeps = F[6], K.GDecls = unesc(F[7]);
      K.GBody = unesc(F[8]), K.Stage = (unsigned)strtoul(F[9].c_str(), nullptr, 10), K.MDeps = F[10];
      K.HasW = F[11].find('w') != std::string::npos, K.HasG = F[11].find('g') != std::string::npos;
      K.HasM = F[11].find('m') != std::string::npos, K.Obj = X.Obj;
      K.HasH = F[11].find('h') != std::string::npos && F.size() >= 16;
      if (K.HasH) {
        K.HFlags = (unsigned)strtoul(F[12].c_str(), nullptr, 10), K.HDeps = F[13];
        K.HDecls = unesc(F[14]), K.HBody = unesc(F[15]);
      }
      if (Seen.insert({K.Name, K.Tu}).second) Ks.push_back(K);
    }
  }
  if (O.Kernels) *O.Kernels = (unsigned)Ks.size();

  std::ostringstream S;
  if (O.Header.empty())
    S << "/* Generated by koicc: the device code of " << Ks.size()
      << " kernels and shaders, linked across their files. Do not edit. */\n";
  else S << O.Header;
  S << "#include <koi.h>\n"
    << "#if KOI__ABI_VERSION != " << KOI_ABI_VERSION << "\n"
    << "#error \"this link file was generated for Koi's runtime ABI " << KOI_ABI_VERSION
    << ", and this koi.h is another: build it with the koi.h of the Koi that generated it, or generate it again\"\n"
    << "#endif\n\n";
  // What each file's stub refers to, so that a linker taking the stub from
  // an archive takes this file too (else nothing refers to it). Weak: two
  // libraries may hold the same file.
  {
    std::set<std::string> Tus;
    for (auto &K : Ks)
      if (Tus.insert(K.Tu).second) S << "__attribute__((weak)) const char koi__link_file_" << K.Tu << " = 0;\n";
    if (!Tus.empty()) S << "\n";
  }
  // The items kernels use, once each.
  auto table = [&](const char *Pfx, std::vector<const Item *> &Used) {
    for (auto *I : Used) S << "static const koi__item " << Pfx << I->Index << " = {" << cstr(I->Name) << ", "
                           << cstr(I->Deps) << ",\n    " << cstr(I->Text) << ", " << I->Flags << "u};\n";
  };
  std::vector<const Item *> UsedW, UsedM;
  struct Out1 {
    Resolved W, M, G, H;
    std::vector<uint32_t> Spv;
    std::vector<unsigned char> Dxil;
    std::string Coop;
    std::string HSrc; // the HLSL of a kernel with hook slots, which the runtime compiles again with hooks in them
  };
  std::vector<Out1> R(Ks.size());
  for (size_t k = 0; k < Ks.size(); ++k) {
    Kernel &K = Ks[k];
    std::set<std::string> SW, SM, SG, SH;
    if (K.HasW) closePre(W, K.WDeps, K.Obj, R[k].W, SW);
    if (K.HasM) closePost(M, K.MDeps, K.Obj, R[k].M, SM, "Metal", 0);
    for (auto *I : R[k].W.Items)
      if (I->Index < 0) const_cast<Item *>(I)->Index = (int)UsedW.size(), UsedW.push_back(I);
    for (auto *I : R[k].M.Items)
      if (I->Index < 0) const_cast<Item *>(I)->Index = (int)UsedM.size(), UsedM.push_back(I);
    if (K.HasG && O.Spirv) {
      closePost(G, K.GDeps, K.Obj, R[k].G, SG, "Vulkan", 0);
      if (R[k].G.Why.empty()) {
        std::string Src = assembleGlsl(K, R[k].G);
        if (!O.DumpGlsl.empty()) {
          static const char *const Ext[] = {"comp", "vert", "frag", "tesc", "tese", "geom", "task", "mesh", "comp"};
          std::ofstream D(O.DumpGlsl + "/" + K.Name + "." + Ext[K.Stage < 9 ? K.Stage : 0], std::ios::binary);
          D << Src;
        }
        for (size_t P = Src.find("// koi-coopmat: "); P != std::string::npos; P = Src.find("// koi-coopmat: ", P + 1))
          R[k].Coop += Src.substr(P, Src.find('\n', P) - P) + "\n";
        std::string Err = compileSpirv(Src, K.Stage, O.Cache, R[k].Spv);
        if (!Err.empty()) {
          fprintf(stderr, "%s: error: kernel %s: %s\n", K.Source.c_str(), K.Name.c_str(), Err.c_str());
          ++Errors;
        }
        if (K.Stage == 0) addWorkgroupSize(R[k].Spv);
        R[k].G.Flags |= spirvNeeds(R[k].Spv);
      }
    }
    if (K.HasH && !O.Dxc.empty()) {
      closePost(Hl, K.HDeps, K.Obj, R[k].H, SH, "Direct3D 12", 0);
      if (R[k].H.Why.empty()) {
        std::string Src = assembleHlsl(K, R[k].H);
        if (!O.DumpHlsl.empty()) {
          std::ofstream D(O.DumpHlsl + "/" + K.Name + ".hlsl", std::ios::binary);
          D << Src;
        }
        std::string Err = compileDxil(Src, K.Stage, ((K.HFlags | R[k].H.Flags) & FInt16) != 0, O.Dxc, O.Cache, R[k].Dxil);
        if (!Err.empty()) {
          fprintf(stderr, "%s: error: kernel %s: %s\n", K.Source.c_str(), K.Name.c_str(), Err.c_str());
          ++Errors;
        }
        R[k].H.Flags |= dxilNeeds(R[k].Dxil);
        if (Src.find("/*koi-hook ") != std::string::npos) R[k].HSrc = Src;
      }
    }
  }
  // A library's set of files must hold all its device code.
  if (O.Complete)
    for (size_t k = 0; k < Ks.size(); ++k)
      for (const Resolved *X : {&R[k].W, &R[k].M, &R[k].G, &R[k].H})
        if (X->Missing && !X->Absent.empty()) {
          std::string N = X->Absent, What = "device item '" + N + "'";
          if (N.compare(0, 2, "f_") == 0) What = "device function '" + N.substr(2) + "'";
          fprintf(stderr, "%s: error: %s %s calls %s, which none of the files given together define\n",
                  Ks[k].Source.c_str(), Ks[k].Stage ? "shader" : "kernel", Ks[k].Name.c_str(), What.c_str());
          ++Errors;
          break;
        }
  if (Errors) return Errors;
  S << "#ifdef KOI_WEBGPU\n";
  table("koi__w", UsedW);
  S << "#endif\n#ifdef KOI_METAL\n";
  table("koi__m", UsedM);
  S << "#endif\n";
  S << "\n";
  for (size_t k = 0; k < Ks.size(); ++k) {
    auto list = [&](const Resolved &X, const char *Pfx, const char *Sfx) {
      if (X.Items.empty()) return;
      S << "static const koi__item *const koi__k" << k << Sfx << "[] = {";
      for (auto *I : X.Items) S << "&" << Pfx << I->Index << ", ";
      S << "};\n";
    };
    if (!R[k].W.Items.empty()) S << "#ifdef KOI_WEBGPU\n";
    list(R[k].W, "koi__w", "w");
    if (!R[k].W.Items.empty()) S << "#endif\n";
    if (!R[k].M.Items.empty()) S << "#ifdef KOI_METAL\n";
    list(R[k].M, "koi__m", "m");
    if (!R[k].M.Items.empty()) S << "#endif\n";
    if (!R[k].Spv.empty()) {
      S << "#ifdef KOI_VULKAN\nstatic const unsigned koi__k" << k << "s[] = {";
      for (size_t i = 0; i < R[k].Spv.size(); ++i) {
        if (i % 8 == 0) S << "\n ";
        char B[16];
        snprintf(B, sizeof B, " 0x%08x,", R[k].Spv[i]);
        S << B;
      }
      S << "\n};\n#endif\n";
    }
    if (!R[k].Dxil.empty()) {
      S << "#ifdef KOI_D3D12\nstatic const unsigned char koi__k" << k << "d[] = {";
      for (size_t i = 0; i < R[k].Dxil.size(); ++i) {
        if (i % 16 == 0) S << "\n ";
        S << " " << (unsigned)R[k].Dxil[i] << ",";
      }
      S << "\n};\n#endif\n";
    }
  }
  // The why of a backend: the error code (0: available) and the message.
  auto why = [&](const Kernel &K, const Resolved &X) {
    if (X.Why.empty()) return std::string("0, 0");
    std::string What = K.Stage ? "shader " : "kernel ";
    return std::string(X.Missing ? "KOI_ERROR_INVALID_KERNEL, " : "KOI_ERROR_UNSUPPORTED, ") +
           cstr(What + K.Name + (X.Missing ? ": " : " ") + X.Why);
  };
  S << "\nstatic const koi__linked koi__links[] = {\n";
  for (size_t k = 0; k < Ks.size(); ++k) {
    const Kernel &K = Ks[k];
    std::string Kk = "koi__k" + std::to_string(k);
    // (A backend the build leaves out gets no items: its kernels can't run.)
    auto on = [](const char *If, size_t N, const std::string &V) {
      return N ? std::string(If) + "(" + V + "), " + If + "(" + std::to_string(N) + ")" : std::string("0, 0");
    };
    S << "  {" << cstr(K.Name) << ", " << cstr(K.Tu) << ",\n"
      << "   " << on("KOI__IF_WEBGPU", R[k].W.Items.size(), Kk + "w") << ", " << why(K, R[k].W) << ",\n"
      << "   " << on("KOI__IF_METAL", R[k].M.Items.size(), Kk + "m") << ", " << why(K, R[k].M) << ",\n"
      << "   " << on("KOI__IF_VULKAN", R[k].Spv.size(), Kk + "s") << ", " << (K.GFlags | R[k].G.Flags)
      << "u, " << why(K, R[k].G) << ", " << (R[k].Coop.empty() ? "0" : cstr(R[k].Coop)) << ",\n"
      << "   " << on("KOI__IF_D3D12", R[k].Dxil.size(), Kk + "d") << ", " << (K.HFlags | R[k].H.Flags) << "u, "
      << why(K, R[k].H) << ", "
      << (R[k].HSrc.empty() || R[k].Dxil.empty() ? std::string("0") : "KOI__IF_D3D12(" + cstr(R[k].HSrc) + ")") << "},\n";
  }
  if (Ks.empty()) S << "  {0},\n";
  S << "};\n"
    << "static const koi__link_table koi__link_data = {KOI__ABI_VERSION, koi__links, " << Ks.size() << "};\n"
    << "__attribute__((constructor)) static void koi__register_link_data(void) {\n"
    << "  koi__register_link(&koi__link_data);\n}\n";
  std::string Tmp = Out + ".part" + std::to_string(getpid());
  std::ofstream F(Tmp, std::ios::binary);
  F << S.str();
  F.close();
  if (!F || rename(Tmp.c_str(), Out.c_str()) != 0) {
    remove(Tmp.c_str());
    fprintf(stderr, "koicc: error: cannot write %s\n", Out.c_str());
    return 1;
  }
  return 0;
}

} // namespace koi
