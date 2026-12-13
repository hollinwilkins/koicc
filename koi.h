/*
 * koi.h - Koi, in one file.
 *
 * Include this header in every C file that defines or launches GPU code.
 * The same header is read twice per file by koicc:
 *   - by the device pass (__KOI_DEVICE__ defined), where the Koi keywords
 *     are attributes understood by the Koi Clang plugin, and
 *   - by the host pass (the user's own C compiler), where they are plain C.
 *
 * Function kinds:
 *   (no keyword)          host only
 *   __device__            device only (callable from GPU code)
 *   __host__ __device__   compiled for both
 *   __compute__           a kernel, launched from host code with koi_launch
 *   __vertex__            a vertex shader   } drawn from host code with
 *   __fragment__          a fragment shader } koiw_draw (see "graphics")
 *
 * Variables:
 *   __workgroup__ T name;  memory shared by the invocations of one workgroup
 *                          (WGSL var<workgroup>), at file scope or inside a
 *                          device function. No initializer; it starts as zero.
 *   static const T name = ...;  a constant usable from device code
 *
 * Parameters:
 *   void *p, __arena__ T *p  an arena: untyped device memory holding linked
 *                            structures (see "arenas")
 *
 * Runtime calls that can fail return a koi_result. The message for the most
 * recent failure on the calling thread is available from
 * koi_get_error_string().
 *
 * This one file is the whole of Koi's C side: the public API, the vector,
 * graphics and math definitions, the interface to code that koicc
 * generates, and (after KOI_IMPLEMENTATION, below) the runtime. Programs
 * just include it: koicc compiles the implementation itself, once per
 * target and set of flags, and links it, so programs never define
 * KOI_IMPLEMENTATION. It needs C11 and the platform's system headers.
 */
#ifndef KOI_H
#define KOI_H

#include <stddef.h>
#include <stdint.h>
#include <webgpu/webgpu.h>
/* The Vulkan backend (Linux). */
#if defined(__linux__) && !defined(__EMSCRIPTEN__) && !defined(KOI_NO_VULKAN) && defined(__has_include)
#  if __has_include(<vulkan/vulkan_core.h>)
#    define KOI_VULKAN 1
#    include <vulkan/vulkan_core.h>
#  endif
#endif
/* The Metal backend (macOS). The implementation is Objective-C: koicc
 * compiles it with -x objective-c. */
#if defined(__APPLE__) && !defined(KOI_NO_METAL)
#  define KOI_METAL 1
#endif
/* The OpenGL ES 2.0 backend (Linux, macOS and the web). EGL and OpenGL ES
 * 2.0 are loaded when a context is made (libEGL and libGLESv2; ANGLE's on
 * macOS), so programs need neither at build time; on the web it is WebGL 1,
 * through Emscripten. */
#if (defined(__linux__) || defined(__APPLE__) || defined(__EMSCRIPTEN__)) && !defined(KOI_NO_GLES20)
#  define KOI_GLES20 1
#endif

/* ---- BEGIN GENERATED vec: tools/gen-vec.py writes this region; do not edit ---- */
/*
 * Vectors, matrices and half precision: types shared by host and device
 * code.
 *
 * Each type has the same size and alignment on the host as the matching WGSL
 * type has in GPU buffers, so structs containing them can be copied between
 * host and device unchanged:
 *
 *   koi_f32_2/3/4, koi_i32_2/3/4, koi_u32_2/3/4  vec2/3/4 of f32, i32, u32
 *   koi_f16_2/3/4                              vec2/3/4<f16>
 *   koi_f32_2x2, koi_f32_3x3, koi_f32_4x4        mat2x2/3x3/4x4<f32>,
 *                                             stored as columns c[i]
 *   koi_f16                                    f16
 *   koi_u8_4, koi_i8_4, koi_u16_2, koi_i16_2      4 bytes or 2 16-bit values
 *                                             packed in a u32
 *
 * Note that a 3-component vector is 16-byte aligned (8 for half) and that
 * sizeof includes the padding after its last component.
 *
 * Components are .x .y .z .w; matrix columns are m.c[i]. Operations come as
 * typed functions, koi_<type>_<op> (koi_f32_4_add; matrix times vector is
 * koi_f32_4x4_mul_f32_4), and as type-generic macros, koi_<op>:
 *
 *   make, splat           construct from components / one value
 *   add sub mul div       component-wise
 *   scale(v, s)           v * s
 *   neg abs min max clamp component-wise (neg/abs: signed types)
 *   dot                   dot product
 *   length normalize lerp(a, b, t) cross     float and half only
 *   mul(m, v) mul(m, m) transpose identity   matrices
 *
 * koi_f32_as_u32, koi_u32_as_f32, koi_f32_as_i32 and
 * koi_i32_as_f32 reinterpret the bits of a 32-bit value.
 *
 * Packed types are how device code stores bytes and 16-bit values: GPU memory
 * is written in 32-bit words, so a kernel writes a whole koi_u8_4 (or
 * reads single bytes through an unsigned char pointer). Their components are
 * readable and assignable like any struct member; device code assigns a
 * component as a read-modify-write of the word, which is not atomic.
 *   koi_u8_4_make(x, y, z, w)  from four values (low 8 bits of each)
 *   koi_u8_4_pack(v)           from a koi_u32_4 (low 8 bits of each)
 *   koi_u8_4_unpack(p)         to a koi_u32_4
 * and likewise for char4 (int4), ushort2 (uint2) and short2 (int2).
 *
 * In host code the operations use SIMD instructions where the target has
 * them (x86 SSE2/SSE4.1, AArch64 NEON, WebAssembly SIMD128; for half vectors
 * x86 F16C or AArch64), with the same results as plain C; see "SIMD" below.
 * Half arithmetic on x86 without F16C converts through library calls and is
 * much slower: build with -mf16c (or -march=x86-64-v3) where it matters.
 *
 * On the device these are WGSL operators and built-ins. length, normalize and
 * lerp may differ from the host in the last bits; the math section documents the
 * bounds. Half-precision arithmetic on the host (KOI_HAVE_FLOAT16) needs a
 * compiler with _Float16 (gcc 12+ and Clang on x86_64 and arm64) or
 * Emscripten (native __fp16, set up by koicc). Elsewhere koi_f16 is 16-bit
 * storage with koi_f16_from_f32 and koi_f16_to_f32, and device code
 * that does half arithmetic does not compile.
 */
#ifndef __KOI_DEVICE__
#include <math.h>
#endif

#ifdef __KOI_DEVICE__
#  define KOI__INTRINSIC(wgsl) __attribute__((koi_host, koi_device, annotate("koi_intrinsic:" wgsl)))
#endif

/* Launch grid: number of workgroups in x, y, z. Host-side only. */
typedef struct koi_dim3 { unsigned x, y, z; } koi_dim3;
static inline koi_dim3 koi_dim3_make(unsigned x, unsigned y, unsigned z) {
  koi_dim3 d = {x, y, z};
  return d;
}

/* ------------------------------------------------------------- half */
#if defined(__FLT16_MAX__)
#  define KOI_HAVE_FLOAT16 1
__extension__ typedef _Float16 koi_f16;
#elif defined(__KOI_DEVICE__) || defined(__KOI_NATIVE_FP16__)
/* wasm32 has no _Float16; koicc makes __fp16 a native arithmetic type */
#  define KOI_HAVE_FLOAT16 1
typedef __fp16 koi_f16;
#else
typedef struct koi_f16 { unsigned short bits; } koi_f16;
#endif

#ifdef __KOI_DEVICE__
KOI__INTRINSIC("f16($0)") koi_f16 koi_f16_from_f32(float f);
KOI__INTRINSIC("f32($0)") float koi_f16_to_f32(koi_f16 h);
#elif defined(KOI_HAVE_FLOAT16)
static inline koi_f16 koi_f16_from_f32(float f) { return (koi_f16)f; }
static inline float koi_f16_to_f32(koi_f16 h) { return (float)h; }
#else
/* Round to nearest even, as a float -> _Float16 conversion would. */
static inline koi_f16 koi_f16_from_f32(float f) {
  union { float f; unsigned u; } v = {f};
  unsigned u = v.u, sign = (u >> 16) & 0x8000u, e = (u >> 23) & 0xffu, m = u & 0x7fffffu;
  koi_f16 h;
  if (e == 0xffu) { h.bits = (unsigned short)(sign | 0x7c00u | (m ? 0x200u : 0u)); return h; }
  int ex = (int)e - 127 + 15;
  if (ex >= 31) { h.bits = (unsigned short)(sign | 0x7c00u); return h; }
  if (ex <= 0) {
    if (ex < -10) { h.bits = (unsigned short)sign; return h; }
    m |= 0x800000u;
    unsigned shift = (unsigned)(14 - ex), r = m >> shift, rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (r & 1u))) ++r;
    h.bits = (unsigned short)(sign | r);
    return h;
  }
  unsigned r = ((unsigned)ex << 10) | (m >> 13), rem = m & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r; /* may carry into the exponent: correct */
  h.bits = (unsigned short)(sign | r);
  return h;
}
static inline float koi_f16_to_f32(koi_f16 h) {
  unsigned sign = (unsigned)(h.bits & 0x8000u) << 16, e = (h.bits >> 10) & 0x1fu, m = h.bits & 0x3ffu, u;
  if (e == 0x1fu) u = sign | 0x7f800000u | (m << 13);
  else if (e) u = sign | ((e - 15u + 127u) << 23) | (m << 13);
  else if (!m) u = sign;
  else {
    e = 127u - 15u + 1u;
    while (!(m & 0x400u)) { m <<= 1; --e; }
    u = sign | (e << 23) | ((m & 0x3ffu) << 13);
  }
  union { unsigned u; float f; } v = {u};
  return v.f;
}
#endif

/* ------------------------------------------------------------- SIMD */
/* In the host pass, the vector and matrix functions below use SIMD
 * instructions when the compiler targets them: SSE2 on x86-64 (with SSE4.1
 * and SSSE3 instructions when enabled, e.g. -msse4.1 or -march=native), NEON
 * on AArch64, and SIMD128 on WebAssembly (-msimd128). KOI_SIMD is then defined
 * as the instruction set's name ("sse2", "sse4.1", "neon", "simd128").
 * Elsewhere, or when KOI_NO_SIMD is defined before including koi.h, they are
 * plain C. Both give bit-identical results: lanes are computed with the same
 * IEEE operations, selected as the C conditionals select, and summed in the
 * same order (without FMA). Only the compiler's own contraction of the plain
 * C (-ffp-contract) can differ. Half vectors use SIMD where the target can
 * convert f16 (KOI_SIMD_HALF, below). Packed types, constructors and integer
 * division are plain C in both. The types are unchanged. */
#if !defined(__KOI_DEVICE__) && !defined(KOI_NO_SIMD)
#  if defined(__SSE2__) || defined(_M_X64)
#    include <emmintrin.h>
#    if defined(__SSE4_1__)
#      include <smmintrin.h>
#      define KOI_SIMD "sse4.1"
#    else
#      define KOI_SIMD "sse2"
#    endif
#    if defined(__SSSE3__)
#      include <tmmintrin.h>
#    endif
#    define KOI__SSE 1
#  elif defined(__ARM_NEON) && defined(__aarch64__)
#    include <arm_neon.h>
#    define KOI_SIMD "neon"
#    define KOI__NEON 1
#  elif defined(__wasm_simd128__)
#    include <wasm_simd128.h>
#    define KOI_SIMD "simd128"
#    define KOI__WASM 1
#  endif
#endif

/* Four f32 (koi__vf) or 32-bit integer (koi__vi) lanes. ld/st move 16 aligned
 * bytes (a 4- or 3-component vector, padding included), ld2/st2 the low 8
 * bytes, ldu/stu 16 unaligned bytes. Comparisons give all-ones lanes where
 * true; sel(m, a, b) is m ? a : b per lane. min(a, b) is a < b ? a : b and
 * max(a, b) is a > b ? a : b, NaNs and signed zeros included. Integer kinds:
 * s signed, u unsigned. */
#if defined(KOI__SSE)
typedef __m128 koi__vf;
typedef __m128i koi__vi;
static inline koi__vf koi__ldf(const void *p) { return _mm_load_ps((const float *)p); }
static inline void koi__stf(void *p, koi__vf v) { _mm_store_ps((float *)p, v); }
static inline koi__vf koi__ldf2(const void *p) { return _mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)p); }
static inline void koi__stf2(void *p, koi__vf v) { _mm_storel_pi((__m64 *)p, v); }
static inline koi__vf koi__ldfu(const void *p) { return _mm_loadu_ps((const float *)p); }
static inline void koi__stfu(void *p, koi__vf v) { _mm_storeu_ps((float *)p, v); }
static inline koi__vf koi__splatf(float x) { return _mm_set1_ps(x); }
static inline koi__vf koi__addf(koi__vf a, koi__vf b) { return _mm_add_ps(a, b); }
static inline koi__vf koi__subf(koi__vf a, koi__vf b) { return _mm_sub_ps(a, b); }
static inline koi__vf koi__mulf(koi__vf a, koi__vf b) { return _mm_mul_ps(a, b); }
static inline koi__vf koi__divf(koi__vf a, koi__vf b) { return _mm_div_ps(a, b); }
static inline koi__vf koi__minf(koi__vf a, koi__vf b) { return _mm_min_ps(a, b); } /* a < b ? a : b */
static inline koi__vf koi__maxf(koi__vf a, koi__vf b) { return _mm_max_ps(a, b); } /* a > b ? a : b */
static inline koi__vf koi__negf(koi__vf a) { return _mm_xor_ps(a, _mm_set1_ps(-0.0f)); }
static inline koi__vf koi__absf(koi__vf a) { return _mm_andnot_ps(_mm_set1_ps(-0.0f), a); }
static inline koi__vf koi__ltf(koi__vf a, koi__vf b) { return _mm_cmplt_ps(a, b); }
static inline koi__vf koi__gtf(koi__vf a, koi__vf b) { return _mm_cmpgt_ps(a, b); }
static inline koi__vf koi__self(koi__vf m, koi__vf a, koi__vf b) { return _mm_or_ps(_mm_and_ps(m, a), _mm_andnot_ps(m, b)); }
static inline void koi__lanesf(koi__vf v, float *t) { _mm_storeu_ps(t, v); }
static inline koi__vf koi__yzx(koi__vf a) { return _mm_shuffle_ps(a, a, _MM_SHUFFLE(3, 0, 2, 1)); }
static inline koi__vf koi__zxy(koi__vf a) { return _mm_shuffle_ps(a, a, _MM_SHUFFLE(3, 1, 0, 2)); }
static inline koi__vf koi__tr2(koi__vf a) { return _mm_shuffle_ps(a, a, _MM_SHUFFLE(3, 1, 2, 0)); }
static inline void koi__tr4(koi__vf *a, koi__vf *b, koi__vf *c, koi__vf *d) { _MM_TRANSPOSE4_PS(*a, *b, *c, *d); }
static inline koi__vi koi__ldi(const void *p) { return _mm_load_si128((const __m128i *)p); }
static inline void koi__sti(void *p, koi__vi v) { _mm_store_si128((__m128i *)p, v); }
static inline koi__vi koi__ldi2(const void *p) { return _mm_loadl_epi64((const __m128i *)p); }
static inline void koi__sti2(void *p, koi__vi v) { _mm_storel_epi64((__m128i *)p, v); }
static inline koi__vi koi__splati(int x) { return _mm_set1_epi32(x); }
static inline koi__vi koi__addi(koi__vi a, koi__vi b) { return _mm_add_epi32(a, b); }
static inline koi__vi koi__subi(koi__vi a, koi__vi b) { return _mm_sub_epi32(a, b); }
static inline koi__vi koi__negi(koi__vi a) { return _mm_sub_epi32(_mm_setzero_si128(), a); }
static inline koi__vi koi__seli(koi__vi m, koi__vi a, koi__vi b) {
#  if defined(__SSE4_1__)
  return _mm_blendv_epi8(b, a, m);
#  else
  return _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b));
#  endif
}
static inline koi__vi koi__lts(koi__vi a, koi__vi b) { return _mm_cmplt_epi32(a, b); }
static inline koi__vi koi__gts(koi__vi a, koi__vi b) { return _mm_cmpgt_epi32(a, b); }
static inline koi__vi koi__ltu(koi__vi a, koi__vi b) { /* unsigned: compare with the sign bits flipped */
  koi__vi k = _mm_set1_epi32((int)0x80000000u);
  return _mm_cmplt_epi32(_mm_xor_si128(a, k), _mm_xor_si128(b, k));
}
static inline koi__vi koi__gtu(koi__vi a, koi__vi b) { return koi__ltu(b, a); }
#  if defined(__SSE4_1__)
static inline koi__vi koi__muli(koi__vi a, koi__vi b) { return _mm_mullo_epi32(a, b); }
static inline koi__vi koi__mins(koi__vi a, koi__vi b) { return _mm_min_epi32(a, b); }
static inline koi__vi koi__maxs(koi__vi a, koi__vi b) { return _mm_max_epi32(a, b); }
static inline koi__vi koi__minu(koi__vi a, koi__vi b) { return _mm_min_epu32(a, b); }
static inline koi__vi koi__maxu(koi__vi a, koi__vi b) { return _mm_max_epu32(a, b); }
#  else
static inline koi__vi koi__muli(koi__vi a, koi__vi b) { /* low 32 bits of the even and odd lane products */
  koi__vi e = _mm_mul_epu32(a, b), o = _mm_mul_epu32(_mm_srli_epi64(a, 32), _mm_srli_epi64(b, 32));
  return _mm_unpacklo_epi32(_mm_shuffle_epi32(e, _MM_SHUFFLE(0, 0, 2, 0)), _mm_shuffle_epi32(o, _MM_SHUFFLE(0, 0, 2, 0)));
}
static inline koi__vi koi__mins(koi__vi a, koi__vi b) { return koi__seli(koi__lts(a, b), a, b); }
static inline koi__vi koi__maxs(koi__vi a, koi__vi b) { return koi__seli(koi__gts(a, b), a, b); }
static inline koi__vi koi__minu(koi__vi a, koi__vi b) { return koi__seli(koi__ltu(a, b), a, b); }
static inline koi__vi koi__maxu(koi__vi a, koi__vi b) { return koi__seli(koi__gtu(a, b), a, b); }
#  endif
static inline koi__vi koi__absi(koi__vi a) {
#  if defined(__SSSE3__)
  return _mm_abs_epi32(a);
#  else
  koi__vi m = _mm_srai_epi32(a, 31);
  return _mm_sub_epi32(_mm_xor_si128(a, m), m);
#  endif
}
static inline void koi__lanesi(koi__vi v, unsigned *t) { _mm_storeu_si128((__m128i *)t, v); }
#elif defined(KOI__NEON)
typedef float32x4_t koi__vf;
typedef int32x4_t koi__vi;
static inline koi__vf koi__ldf(const void *p) { return vld1q_f32((const float *)p); }
static inline void koi__stf(void *p, koi__vf v) { vst1q_f32((float *)p, v); }
static inline koi__vf koi__ldf2(const void *p) { return vcombine_f32(vld1_f32((const float *)p), vdup_n_f32(0.0f)); }
static inline void koi__stf2(void *p, koi__vf v) { vst1_f32((float *)p, vget_low_f32(v)); }
static inline koi__vf koi__ldfu(const void *p) { return vld1q_f32((const float *)p); }
static inline void koi__stfu(void *p, koi__vf v) { vst1q_f32((float *)p, v); }
static inline koi__vf koi__splatf(float x) { return vdupq_n_f32(x); }
static inline koi__vf koi__addf(koi__vf a, koi__vf b) { return vaddq_f32(a, b); }
static inline koi__vf koi__subf(koi__vf a, koi__vf b) { return vsubq_f32(a, b); }
static inline koi__vf koi__mulf(koi__vf a, koi__vf b) { return vmulq_f32(a, b); }
static inline koi__vf koi__divf(koi__vf a, koi__vf b) { return vdivq_f32(a, b); }
static inline koi__vf koi__ltf(koi__vf a, koi__vf b) { return vreinterpretq_f32_u32(vcltq_f32(a, b)); }
static inline koi__vf koi__gtf(koi__vf a, koi__vf b) { return vreinterpretq_f32_u32(vcgtq_f32(a, b)); }
static inline koi__vf koi__self(koi__vf m, koi__vf a, koi__vf b) { return vbslq_f32(vreinterpretq_u32_f32(m), a, b); }
static inline koi__vf koi__minf(koi__vf a, koi__vf b) { return koi__self(koi__ltf(a, b), a, b); } /* not vminq: NaN, -0 */
static inline koi__vf koi__maxf(koi__vf a, koi__vf b) { return koi__self(koi__gtf(a, b), a, b); }
static inline koi__vf koi__negf(koi__vf a) { return vnegq_f32(a); }
static inline koi__vf koi__absf(koi__vf a) { return vabsq_f32(a); }
static inline void koi__lanesf(koi__vf v, float *t) { vst1q_f32(t, v); }
static inline koi__vf koi__yzx(koi__vf a) { return vsetq_lane_f32(vgetq_lane_f32(a, 0), vextq_f32(a, a, 1), 2); }
static inline koi__vf koi__zxy(koi__vf a) { return vsetq_lane_f32(vgetq_lane_f32(a, 2), vextq_f32(a, a, 3), 0); }
static inline koi__vf koi__tr2(koi__vf a) {
  float32x2_t lo = vget_low_f32(a), hi = vget_high_f32(a);
  return vcombine_f32(vzip1_f32(lo, hi), vzip2_f32(lo, hi));
}
static inline void koi__tr4(koi__vf *a, koi__vf *b, koi__vf *c, koi__vf *d) {
  float64x2_t t0 = vreinterpretq_f64_f32(vtrn1q_f32(*a, *b)), t1 = vreinterpretq_f64_f32(vtrn2q_f32(*a, *b));
  float64x2_t t2 = vreinterpretq_f64_f32(vtrn1q_f32(*c, *d)), t3 = vreinterpretq_f64_f32(vtrn2q_f32(*c, *d));
  *a = vreinterpretq_f32_f64(vtrn1q_f64(t0, t2));
  *b = vreinterpretq_f32_f64(vtrn1q_f64(t1, t3));
  *c = vreinterpretq_f32_f64(vtrn2q_f64(t0, t2));
  *d = vreinterpretq_f32_f64(vtrn2q_f64(t1, t3));
}
static inline koi__vi koi__ldi(const void *p) { return vld1q_s32((const int32_t *)p); }
static inline void koi__sti(void *p, koi__vi v) { vst1q_s32((int32_t *)p, v); }
static inline koi__vi koi__ldi2(const void *p) { return vcombine_s32(vld1_s32((const int32_t *)p), vdup_n_s32(0)); }
static inline void koi__sti2(void *p, koi__vi v) { vst1_s32((int32_t *)p, vget_low_s32(v)); }
static inline koi__vi koi__splati(int x) { return vdupq_n_s32(x); }
static inline koi__vi koi__addi(koi__vi a, koi__vi b) { return vaddq_s32(a, b); }
static inline koi__vi koi__subi(koi__vi a, koi__vi b) { return vsubq_s32(a, b); }
static inline koi__vi koi__muli(koi__vi a, koi__vi b) { return vmulq_s32(a, b); }
static inline koi__vi koi__negi(koi__vi a) { return vnegq_s32(a); }
static inline koi__vi koi__absi(koi__vi a) { return vabsq_s32(a); }
static inline koi__vi koi__seli(koi__vi m, koi__vi a, koi__vi b) { return vbslq_s32(vreinterpretq_u32_s32(m), a, b); }
static inline koi__vi koi__lts(koi__vi a, koi__vi b) { return vreinterpretq_s32_u32(vcltq_s32(a, b)); }
static inline koi__vi koi__gts(koi__vi a, koi__vi b) { return vreinterpretq_s32_u32(vcgtq_s32(a, b)); }
static inline koi__vi koi__ltu(koi__vi a, koi__vi b) {
  return vreinterpretq_s32_u32(vcltq_u32(vreinterpretq_u32_s32(a), vreinterpretq_u32_s32(b)));
}
static inline koi__vi koi__gtu(koi__vi a, koi__vi b) { return koi__ltu(b, a); }
static inline koi__vi koi__mins(koi__vi a, koi__vi b) { return vminq_s32(a, b); }
static inline koi__vi koi__maxs(koi__vi a, koi__vi b) { return vmaxq_s32(a, b); }
static inline koi__vi koi__minu(koi__vi a, koi__vi b) {
  return vreinterpretq_s32_u32(vminq_u32(vreinterpretq_u32_s32(a), vreinterpretq_u32_s32(b)));
}
static inline koi__vi koi__maxu(koi__vi a, koi__vi b) {
  return vreinterpretq_s32_u32(vmaxq_u32(vreinterpretq_u32_s32(a), vreinterpretq_u32_s32(b)));
}
static inline void koi__lanesi(koi__vi v, unsigned *t) { vst1q_u32(t, vreinterpretq_u32_s32(v)); }
#elif defined(KOI__WASM)
typedef v128_t koi__vf;
typedef v128_t koi__vi;
static inline koi__vf koi__ldf(const void *p) { return wasm_v128_load(p); }
static inline void koi__stf(void *p, koi__vf v) { wasm_v128_store(p, v); }
static inline koi__vf koi__ldf2(const void *p) { return wasm_v128_load64_zero(p); }
static inline void koi__stf2(void *p, koi__vf v) { wasm_v128_store64_lane(p, v, 0); }
static inline koi__vf koi__ldfu(const void *p) { return wasm_v128_load(p); }
static inline void koi__stfu(void *p, koi__vf v) { wasm_v128_store(p, v); }
static inline koi__vf koi__splatf(float x) { return wasm_f32x4_splat(x); }
static inline koi__vf koi__addf(koi__vf a, koi__vf b) { return wasm_f32x4_add(a, b); }
static inline koi__vf koi__subf(koi__vf a, koi__vf b) { return wasm_f32x4_sub(a, b); }
static inline koi__vf koi__mulf(koi__vf a, koi__vf b) { return wasm_f32x4_mul(a, b); }
static inline koi__vf koi__divf(koi__vf a, koi__vf b) { return wasm_f32x4_div(a, b); }
static inline koi__vf koi__minf(koi__vf a, koi__vf b) { return wasm_f32x4_pmin(b, a); } /* pmin(b, a) = a < b ? a : b */
static inline koi__vf koi__maxf(koi__vf a, koi__vf b) { return wasm_f32x4_pmax(b, a); } /* pmax(b, a) = b < a ? a : b */
static inline koi__vf koi__negf(koi__vf a) { return wasm_f32x4_neg(a); }
static inline koi__vf koi__absf(koi__vf a) { return wasm_f32x4_abs(a); }
static inline koi__vf koi__ltf(koi__vf a, koi__vf b) { return wasm_f32x4_lt(a, b); }
static inline koi__vf koi__gtf(koi__vf a, koi__vf b) { return wasm_f32x4_gt(a, b); }
static inline koi__vf koi__self(koi__vf m, koi__vf a, koi__vf b) { return wasm_v128_bitselect(a, b, m); }
static inline void koi__lanesf(koi__vf v, float *t) { wasm_v128_store(t, v); }
static inline koi__vf koi__yzx(koi__vf a) { return wasm_i32x4_shuffle(a, a, 1, 2, 0, 3); }
static inline koi__vf koi__zxy(koi__vf a) { return wasm_i32x4_shuffle(a, a, 2, 0, 1, 3); }
static inline koi__vf koi__tr2(koi__vf a) { return wasm_i32x4_shuffle(a, a, 0, 2, 1, 3); }
static inline void koi__tr4(koi__vf *a, koi__vf *b, koi__vf *c, koi__vf *d) {
  v128_t t0 = wasm_i32x4_shuffle(*a, *b, 0, 4, 1, 5), t1 = wasm_i32x4_shuffle(*a, *b, 2, 6, 3, 7);
  v128_t t2 = wasm_i32x4_shuffle(*c, *d, 0, 4, 1, 5), t3 = wasm_i32x4_shuffle(*c, *d, 2, 6, 3, 7);
  *a = wasm_i32x4_shuffle(t0, t2, 0, 1, 4, 5);
  *b = wasm_i32x4_shuffle(t0, t2, 2, 3, 6, 7);
  *c = wasm_i32x4_shuffle(t1, t3, 0, 1, 4, 5);
  *d = wasm_i32x4_shuffle(t1, t3, 2, 3, 6, 7);
}
static inline koi__vi koi__ldi(const void *p) { return wasm_v128_load(p); }
static inline void koi__sti(void *p, koi__vi v) { wasm_v128_store(p, v); }
static inline koi__vi koi__ldi2(const void *p) { return wasm_v128_load64_zero(p); }
static inline void koi__sti2(void *p, koi__vi v) { wasm_v128_store64_lane(p, v, 0); }
static inline koi__vi koi__splati(int x) { return wasm_i32x4_splat(x); }
static inline koi__vi koi__addi(koi__vi a, koi__vi b) { return wasm_i32x4_add(a, b); }
static inline koi__vi koi__subi(koi__vi a, koi__vi b) { return wasm_i32x4_sub(a, b); }
static inline koi__vi koi__muli(koi__vi a, koi__vi b) { return wasm_i32x4_mul(a, b); }
static inline koi__vi koi__negi(koi__vi a) { return wasm_i32x4_neg(a); }
static inline koi__vi koi__absi(koi__vi a) { return wasm_i32x4_abs(a); }
static inline koi__vi koi__seli(koi__vi m, koi__vi a, koi__vi b) { return wasm_v128_bitselect(a, b, m); }
static inline koi__vi koi__lts(koi__vi a, koi__vi b) { return wasm_i32x4_lt(a, b); }
static inline koi__vi koi__gts(koi__vi a, koi__vi b) { return wasm_i32x4_gt(a, b); }
static inline koi__vi koi__ltu(koi__vi a, koi__vi b) { return wasm_u32x4_lt(a, b); }
static inline koi__vi koi__gtu(koi__vi a, koi__vi b) { return wasm_u32x4_gt(a, b); }
static inline koi__vi koi__mins(koi__vi a, koi__vi b) { return wasm_i32x4_min(a, b); }
static inline koi__vi koi__maxs(koi__vi a, koi__vi b) { return wasm_i32x4_max(a, b); }
static inline koi__vi koi__minu(koi__vi a, koi__vi b) { return wasm_u32x4_min(a, b); }
static inline koi__vi koi__maxu(koi__vi a, koi__vi b) { return wasm_u32x4_max(a, b); }
static inline void koi__lanesi(koi__vi v, unsigned *t) { wasm_v128_store(t, v); }
#endif
#if defined(KOI_SIMD)
/* Lane sums, in the order the plain C adds (x + y) + z ...; integer sums
 * wrap. */
static inline float koi__sumf2(koi__vf v) { float t[4]; koi__lanesf(v, t); return t[0] + t[1]; }
static inline float koi__sumf3(koi__vf v) { float t[4]; koi__lanesf(v, t); return t[0] + t[1] + t[2]; }
static inline float koi__sumf4(koi__vf v) { float t[4]; koi__lanesf(v, t); return t[0] + t[1] + t[2] + t[3]; }
static inline unsigned koi__sumi2(koi__vi v) { unsigned t[4]; koi__lanesi(v, t); return t[0] + t[1]; }
static inline unsigned koi__sumi3(koi__vi v) { unsigned t[4]; koi__lanesi(v, t); return t[0] + t[1] + t[2]; }
static inline unsigned koi__sumi4(koi__vi v) { unsigned t[4]; koi__lanesi(v, t); return t[0] + t[1] + t[2] + t[3]; }
#endif

/* Four f16 lanes (koi__vh), for the half vectors: KOI_SIMD_HALF names how.
 * "neon-fp16" (the Armv8.2 FP16 extension, e.g. -march=armv8.2-a+fp16)
 * computes in f16. "f16c" (x86 F16C, e.g. -mf16c or -march=x86-64-v3) and
 * "neon" (any AArch64) convert to f32 lanes, compute there and round the
 * result back to f16 after every operation, which gives the f16 result
 * exactly (f32 has 24 bits, enough for one f32 rounding not to change the
 * f16 one). Either way each operation rounds to f16 once, as WGSL's f16 and
 * the plain C (which casts each intermediate result to koi_f16) do. ldh/sth
 * move 8 bytes (a 3- or 4-component half vector), ldh2/sth2 4 bytes. */
#if defined(KOI_SIMD) && defined(KOI_HAVE_FLOAT16) && !defined(__KOI_NATIVE_FP16__)
#  if defined(KOI__SSE) && defined(__F16C__)
#    include <immintrin.h>
#    define KOI_SIMD_HALF "f16c"
#    define KOI__HCVT 1
static inline koi__vf koi__ldh(const void *p) { return _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)p)); }
static inline void koi__sth(void *p, koi__vf v) { _mm_storel_epi64((__m128i *)p, _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT)); }
static inline koi__vf koi__ldh2(const void *p) { return _mm_cvtph_ps(_mm_loadu_si32(p)); }
static inline void koi__sth2(void *p, koi__vf v) { _mm_storeu_si32(p, _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT)); }
static inline koi__vf koi__rh(koi__vf v) { return _mm_cvtph_ps(_mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT)); }
#  elif defined(KOI__NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#    define KOI_SIMD_HALF "neon-fp16"
typedef float16x4_t koi__vh;
static inline koi__vh koi__ldh(const void *p) { return vld1_f16((const float16_t *)p); }
static inline void koi__sth(void *p, koi__vh v) { vst1_f16((float16_t *)p, v); }
static inline koi__vh koi__ldh2(const void *p) {
  return vreinterpret_f16_u32(vld1_lane_u32((const uint32_t *)p, vdup_n_u32(0), 0));
}
static inline void koi__sth2(void *p, koi__vh v) { vst1_lane_u32((uint32_t *)p, vreinterpret_u32_f16(v), 0); }
static inline koi__vh koi__splath(koi_f16 x) { return vdup_n_f16((float16_t)x); }
static inline koi__vh koi__addh(koi__vh a, koi__vh b) { return vadd_f16(a, b); }
static inline koi__vh koi__subh(koi__vh a, koi__vh b) { return vsub_f16(a, b); }
static inline koi__vh koi__mulh(koi__vh a, koi__vh b) { return vmul_f16(a, b); }
static inline koi__vh koi__divh(koi__vh a, koi__vh b) { return vdiv_f16(a, b); }
static inline koi__vh koi__lth(koi__vh a, koi__vh b) { return vreinterpret_f16_u16(vclt_f16(a, b)); }
static inline koi__vh koi__gth(koi__vh a, koi__vh b) { return vreinterpret_f16_u16(vcgt_f16(a, b)); }
static inline koi__vh koi__selh(koi__vh m, koi__vh a, koi__vh b) { return vbsl_f16(vreinterpret_u16_f16(m), a, b); }
static inline koi__vh koi__minh(koi__vh a, koi__vh b) { return koi__selh(koi__lth(a, b), a, b); }
static inline koi__vh koi__maxh(koi__vh a, koi__vh b) { return koi__selh(koi__gth(a, b), a, b); }
static inline koi__vh koi__negh(koi__vh a) { return vneg_f16(a); }
static inline koi__vh koi__absh(koi__vh a) { return vabs_f16(a); }
static inline koi__vh koi__yzxh(koi__vh a) { return vset_lane_f16(vget_lane_f16(a, 0), vext_f16(a, a, 1), 2); }
static inline koi__vh koi__zxyh(koi__vh a) { return vset_lane_f16(vget_lane_f16(a, 2), vext_f16(a, a, 3), 0); }
static inline void koi__lanesh(koi__vh v, koi_f16 *t) {
  float16_t u[4];
  vst1_f16(u, v);
  for (int i = 0; i < 4; ++i) t[i] = (koi_f16)u[i];
}
#  elif defined(KOI__NEON)
#    define KOI_SIMD_HALF "neon"
#    define KOI__HCVT 1
static inline koi__vf koi__ldh(const void *p) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16((const uint16_t *)p))); }
static inline void koi__sth(void *p, koi__vf v) { vst1_u16((uint16_t *)p, vreinterpret_u16_f16(vcvt_f16_f32(v))); }
static inline koi__vf koi__ldh2(const void *p) {
  return vcvt_f32_f16(vreinterpret_f16_u32(vld1_lane_u32((const uint32_t *)p, vdup_n_u32(0), 0)));
}
static inline void koi__sth2(void *p, koi__vf v) { vst1_lane_u32((uint32_t *)p, vreinterpret_u32_f16(vcvt_f16_f32(v)), 0); }
static inline koi__vf koi__rh(koi__vf v) { return vcvt_f32_f16(vcvt_f16_f32(v)); }
#  endif
#  if defined(KOI__HCVT) /* f32 lanes holding f16 values */
typedef koi__vf koi__vh;
static inline koi__vh koi__splath(koi_f16 x) { return koi__splatf((float)x); }
static inline koi__vh koi__addh(koi__vh a, koi__vh b) { return koi__rh(koi__addf(a, b)); }
static inline koi__vh koi__subh(koi__vh a, koi__vh b) { return koi__rh(koi__subf(a, b)); }
static inline koi__vh koi__mulh(koi__vh a, koi__vh b) { return koi__rh(koi__mulf(a, b)); }
static inline koi__vh koi__divh(koi__vh a, koi__vh b) { return koi__rh(koi__divf(a, b)); }
static inline koi__vh koi__lth(koi__vh a, koi__vh b) { return koi__ltf(a, b); }
static inline koi__vh koi__gth(koi__vh a, koi__vh b) { return koi__gtf(a, b); }
static inline koi__vh koi__selh(koi__vh m, koi__vh a, koi__vh b) { return koi__self(m, a, b); }
static inline koi__vh koi__minh(koi__vh a, koi__vh b) { return koi__minf(a, b); }
static inline koi__vh koi__maxh(koi__vh a, koi__vh b) { return koi__maxf(a, b); }
static inline koi__vh koi__negh(koi__vh a) { return koi__negf(a); }
static inline koi__vh koi__absh(koi__vh a) { return koi__absf(a); }
static inline koi__vh koi__yzxh(koi__vh a) { return koi__yzx(a); }
static inline koi__vh koi__zxyh(koi__vh a) { return koi__zxy(a); }
static inline void koi__lanesh(koi__vh v, koi_f16 *t) {
  float u[4];
  koi__lanesf(v, u);
  for (int i = 0; i < 4; ++i) t[i] = (koi_f16)u[i];
}
#  endif
#  if defined(KOI_SIMD_HALF) /* lane sums, rounding after each addition */
static inline koi_f16 koi__sumh2(koi__vh v) { koi_f16 t[4]; koi__lanesh(v, t); return (koi_f16)(t[0] + t[1]); }
static inline koi_f16 koi__sumh3(koi__vh v) {
  koi_f16 t[4];
  koi__lanesh(v, t);
  return (koi_f16)((koi_f16)(t[0] + t[1]) + t[2]);
}
static inline koi_f16 koi__sumh4(koi__vh v) {
  koi_f16 t[4];
  koi__lanesh(v, t);
  return (koi_f16)((koi_f16)((koi_f16)(t[0] + t[1]) + t[2]) + t[3]);
}
#  endif
#endif

/* ------------------------------------------------------------- bit casts */
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("bitcast<u32>($0)") unsigned koi_f32_as_u32(float v);
KOI__INTRINSIC("bitcast<i32>($0)") int koi_f32_as_i32(float v);
KOI__INTRINSIC("bitcast<f32>($0)") float koi_u32_as_f32(unsigned v);
KOI__INTRINSIC("bitcast<f32>($0)") float koi_i32_as_f32(int v);
#else
static inline unsigned koi_f32_as_u32(float v) { union { float a; unsigned b; } u; u.a = v; return u.b; }
static inline int koi_f32_as_i32(float v) { union { float a; int b; } u; u.a = v; return u.b; }
static inline float koi_u32_as_f32(unsigned v) { union { unsigned a; float b; } u; u.a = v; return u.b; }
static inline float koi_i32_as_f32(int v) { union { int a; float b; } u; u.a = v; return u.b; }
#endif

/* ------------------------------------------------------------- types */
typedef struct koi_f32_2 { _Alignas(8) float x; float y; } koi_f32_2;
typedef struct koi_f32_3 { _Alignas(16) float x; float y, z; } koi_f32_3;
typedef struct koi_f32_4 { _Alignas(16) float x; float y, z, w; } koi_f32_4;
typedef struct koi_i32_2 { _Alignas(8) int x; int y; } koi_i32_2;
typedef struct koi_i32_3 { _Alignas(16) int x; int y, z; } koi_i32_3;
typedef struct koi_i32_4 { _Alignas(16) int x; int y, z, w; } koi_i32_4;
typedef struct koi_u32_2 { _Alignas(8) unsigned x; unsigned y; } koi_u32_2;
typedef struct koi_u32_3 { _Alignas(16) unsigned x; unsigned y, z; } koi_u32_3;
typedef struct koi_u32_4 { _Alignas(16) unsigned x; unsigned y, z, w; } koi_u32_4;
typedef struct koi_f16_2 { _Alignas(4) koi_f16 x; koi_f16 y; } koi_f16_2;
typedef struct koi_f16_3 { _Alignas(8) koi_f16 x; koi_f16 y, z; } koi_f16_3;
typedef struct koi_f16_4 { _Alignas(8) koi_f16 x; koi_f16 y, z, w; } koi_f16_4;
typedef struct koi_f32_2x2 { koi_f32_2 c[2]; } koi_f32_2x2;
typedef struct koi_f32_3x3 { koi_f32_3 c[3]; } koi_f32_3x3;
typedef struct koi_f32_4x4 { koi_f32_4 c[4]; } koi_f32_4x4;
typedef struct koi_u8_4 { _Alignas(4) unsigned char x; unsigned char y, z, w; } koi_u8_4;
typedef struct koi_i8_4 { _Alignas(4) signed char x; signed char y, z, w; } koi_i8_4;
typedef struct koi_u16_2 { _Alignas(4) unsigned short x; unsigned short y; } koi_u16_2;
typedef struct koi_i16_2 { _Alignas(4) short x; short y; } koi_i16_2;

/* ------------------------------------------------------------- float vectors */
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("vec2<f32>($0, $1)") koi_f32_2 koi_f32_2_make(float x, float y);
KOI__INTRINSIC("vec2<f32>($0)") koi_f32_2 koi_f32_2_splat(float v);
KOI__INTRINSIC("($0 + $1)") koi_f32_2 koi_f32_2_add(koi_f32_2 a, koi_f32_2 b);
KOI__INTRINSIC("($0 - $1)") koi_f32_2 koi_f32_2_sub(koi_f32_2 a, koi_f32_2 b);
KOI__INTRINSIC("($0 * $1)") koi_f32_2 koi_f32_2_mul(koi_f32_2 a, koi_f32_2 b);
KOI__INTRINSIC("($0 / $1)") koi_f32_2 koi_f32_2_div(koi_f32_2 a, koi_f32_2 b);
KOI__INTRINSIC("($0 * $1)") koi_f32_2 koi_f32_2_scale(koi_f32_2 a, float k);
KOI__INTRINSIC("(-$0)") koi_f32_2 koi_f32_2_neg(koi_f32_2 a);
KOI__INTRINSIC("dot($0, $1)") float koi_f32_2_dot(koi_f32_2 a, koi_f32_2 b);
KOI__INTRINSIC("min($0, $1)") koi_f32_2 koi_f32_2_min(koi_f32_2 a, koi_f32_2 b);
KOI__INTRINSIC("max($0, $1)") koi_f32_2 koi_f32_2_max(koi_f32_2 a, koi_f32_2 b);
KOI__INTRINSIC("clamp($0, $1, $2)") koi_f32_2 koi_f32_2_clamp(koi_f32_2 v, koi_f32_2 lo, koi_f32_2 hi);
KOI__INTRINSIC("abs($0)") koi_f32_2 koi_f32_2_abs(koi_f32_2 a);
KOI__INTRINSIC("length($0)") float koi_f32_2_length(koi_f32_2 a);
KOI__INTRINSIC("normalize($0)") koi_f32_2 koi_f32_2_normalize(koi_f32_2 a);
KOI__INTRINSIC("mix($0, $1, $2)") koi_f32_2 koi_f32_2_lerp(koi_f32_2 a, koi_f32_2 b, float t);
#elif defined(KOI_SIMD)
static inline koi_f32_2 koi_f32_2_make(float x, float y) { koi_f32_2 r = {x, y}; return r; }
static inline koi_f32_2 koi_f32_2_splat(float v) { koi_f32_2 r = {v, v}; return r; }
static inline koi_f32_2 koi_f32_2_add(koi_f32_2 a, koi_f32_2 b) { koi_f32_2 r; koi__stf2(&r.x, koi__addf(koi__ldf2(&a.x), koi__ldf2(&b.x))); return r; }
static inline koi_f32_2 koi_f32_2_sub(koi_f32_2 a, koi_f32_2 b) { koi_f32_2 r; koi__stf2(&r.x, koi__subf(koi__ldf2(&a.x), koi__ldf2(&b.x))); return r; }
static inline koi_f32_2 koi_f32_2_mul(koi_f32_2 a, koi_f32_2 b) { koi_f32_2 r; koi__stf2(&r.x, koi__mulf(koi__ldf2(&a.x), koi__ldf2(&b.x))); return r; }
static inline koi_f32_2 koi_f32_2_div(koi_f32_2 a, koi_f32_2 b) { koi_f32_2 r; koi__stf2(&r.x, koi__divf(koi__ldf2(&a.x), koi__ldf2(&b.x))); return r; }
static inline koi_f32_2 koi_f32_2_scale(koi_f32_2 a, float k) { koi_f32_2 r; koi__stf2(&r.x, koi__mulf(koi__ldf2(&a.x), koi__splatf(k))); return r; }
static inline koi_f32_2 koi_f32_2_neg(koi_f32_2 a) { koi_f32_2 r; koi__stf2(&r.x, koi__negf(koi__ldf2(&a.x))); return r; }
static inline float koi_f32_2_dot(koi_f32_2 a, koi_f32_2 b) { return koi__sumf2(koi__mulf(koi__ldf2(&a.x), koi__ldf2(&b.x))); }
static inline koi_f32_2 koi_f32_2_min(koi_f32_2 a, koi_f32_2 b) { koi_f32_2 r; koi__stf2(&r.x, koi__minf(koi__ldf2(&a.x), koi__ldf2(&b.x))); return r; }
static inline koi_f32_2 koi_f32_2_max(koi_f32_2 a, koi_f32_2 b) { koi_f32_2 r; koi__stf2(&r.x, koi__maxf(koi__ldf2(&a.x), koi__ldf2(&b.x))); return r; }
static inline koi_f32_2 koi_f32_2_clamp(koi_f32_2 v, koi_f32_2 lo, koi_f32_2 hi) { koi__vf v_ = koi__ldf2(&v.x), lo_ = koi__ldf2(&lo.x), hi_ = koi__ldf2(&hi.x); koi_f32_2 r; koi__stf2(&r.x, koi__self(koi__ltf(v_, lo_), lo_, koi__self(koi__gtf(v_, hi_), hi_, v_))); return r; }
static inline koi_f32_2 koi_f32_2_abs(koi_f32_2 a) { koi_f32_2 r; koi__stf2(&r.x, koi__absf(koi__ldf2(&a.x))); return r; }
static inline float koi_f32_2_length(koi_f32_2 a) { return sqrtf((float)koi_f32_2_dot(a, a)); }
static inline koi_f32_2 koi_f32_2_normalize(koi_f32_2 a) { float l = koi_f32_2_length(a); koi_f32_2 r; koi__stf2(&r.x, koi__divf(koi__ldf2(&a.x), koi__splatf(l))); return r; }
static inline koi_f32_2 koi_f32_2_lerp(koi_f32_2 a, koi_f32_2 b, float t) { koi_f32_2 r; koi__stf2(&r.x, koi__addf(koi__mulf(koi__ldf2(&a.x), koi__splatf(1.0f - t)), koi__mulf(koi__ldf2(&b.x), koi__splatf(t)))); return r; }
#else
static inline koi_f32_2 koi_f32_2_make(float x, float y) { koi_f32_2 r = {x, y}; return r; }
static inline koi_f32_2 koi_f32_2_splat(float v) { koi_f32_2 r = {v, v}; return r; }
static inline koi_f32_2 koi_f32_2_add(koi_f32_2 a, koi_f32_2 b) { koi_f32_2 r = {a.x + b.x, a.y + b.y}; return r; }
static inline koi_f32_2 koi_f32_2_sub(koi_f32_2 a, koi_f32_2 b) { koi_f32_2 r = {a.x - b.x, a.y - b.y}; return r; }
static inline koi_f32_2 koi_f32_2_mul(koi_f32_2 a, koi_f32_2 b) { koi_f32_2 r = {a.x * b.x, a.y * b.y}; return r; }
static inline koi_f32_2 koi_f32_2_div(koi_f32_2 a, koi_f32_2 b) { koi_f32_2 r = {a.x / b.x, a.y / b.y}; return r; }
static inline koi_f32_2 koi_f32_2_scale(koi_f32_2 a, float k) { koi_f32_2 r = {a.x * k, a.y * k}; return r; }
static inline koi_f32_2 koi_f32_2_neg(koi_f32_2 a) { koi_f32_2 r = {-a.x, -a.y}; return r; }
static inline float koi_f32_2_dot(koi_f32_2 a, koi_f32_2 b) { return a.x * b.x + a.y * b.y; }
static inline koi_f32_2 koi_f32_2_min(koi_f32_2 a, koi_f32_2 b) { koi_f32_2 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y}; return r; }
static inline koi_f32_2 koi_f32_2_max(koi_f32_2 a, koi_f32_2 b) { koi_f32_2 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y}; return r; }
static inline koi_f32_2 koi_f32_2_clamp(koi_f32_2 v, koi_f32_2 lo, koi_f32_2 hi) { koi_f32_2 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y}; return r; }
static inline koi_f32_2 koi_f32_2_abs(koi_f32_2 a) { koi_f32_2 r = {fabsf(a.x), fabsf(a.y)}; return r; }
static inline float koi_f32_2_length(koi_f32_2 a) { return sqrtf((float)koi_f32_2_dot(a, a)); }
static inline koi_f32_2 koi_f32_2_normalize(koi_f32_2 a) { float l = koi_f32_2_length(a); koi_f32_2 r = {a.x / l, a.y / l}; return r; }
static inline koi_f32_2 koi_f32_2_lerp(koi_f32_2 a, koi_f32_2 b, float t) { koi_f32_2 r = {a.x * (1.0f - t) + b.x * t, a.y * (1.0f - t) + b.y * t}; return r; }
#endif
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("vec3<f32>($0, $1, $2)") koi_f32_3 koi_f32_3_make(float x, float y, float z);
KOI__INTRINSIC("vec3<f32>($0)") koi_f32_3 koi_f32_3_splat(float v);
KOI__INTRINSIC("($0 + $1)") koi_f32_3 koi_f32_3_add(koi_f32_3 a, koi_f32_3 b);
KOI__INTRINSIC("($0 - $1)") koi_f32_3 koi_f32_3_sub(koi_f32_3 a, koi_f32_3 b);
KOI__INTRINSIC("($0 * $1)") koi_f32_3 koi_f32_3_mul(koi_f32_3 a, koi_f32_3 b);
KOI__INTRINSIC("($0 / $1)") koi_f32_3 koi_f32_3_div(koi_f32_3 a, koi_f32_3 b);
KOI__INTRINSIC("($0 * $1)") koi_f32_3 koi_f32_3_scale(koi_f32_3 a, float k);
KOI__INTRINSIC("(-$0)") koi_f32_3 koi_f32_3_neg(koi_f32_3 a);
KOI__INTRINSIC("dot($0, $1)") float koi_f32_3_dot(koi_f32_3 a, koi_f32_3 b);
KOI__INTRINSIC("min($0, $1)") koi_f32_3 koi_f32_3_min(koi_f32_3 a, koi_f32_3 b);
KOI__INTRINSIC("max($0, $1)") koi_f32_3 koi_f32_3_max(koi_f32_3 a, koi_f32_3 b);
KOI__INTRINSIC("clamp($0, $1, $2)") koi_f32_3 koi_f32_3_clamp(koi_f32_3 v, koi_f32_3 lo, koi_f32_3 hi);
KOI__INTRINSIC("abs($0)") koi_f32_3 koi_f32_3_abs(koi_f32_3 a);
KOI__INTRINSIC("length($0)") float koi_f32_3_length(koi_f32_3 a);
KOI__INTRINSIC("normalize($0)") koi_f32_3 koi_f32_3_normalize(koi_f32_3 a);
KOI__INTRINSIC("mix($0, $1, $2)") koi_f32_3 koi_f32_3_lerp(koi_f32_3 a, koi_f32_3 b, float t);
KOI__INTRINSIC("cross($0, $1)") koi_f32_3 koi_f32_3_cross(koi_f32_3 a, koi_f32_3 b);
#elif defined(KOI_SIMD)
static inline koi_f32_3 koi_f32_3_make(float x, float y, float z) { koi_f32_3 r = {x, y, z}; return r; }
static inline koi_f32_3 koi_f32_3_splat(float v) { koi_f32_3 r = {v, v, v}; return r; }
static inline koi_f32_3 koi_f32_3_add(koi_f32_3 a, koi_f32_3 b) { koi_f32_3 r; koi__stf(&r.x, koi__addf(koi__ldf(&a.x), koi__ldf(&b.x))); return r; }
static inline koi_f32_3 koi_f32_3_sub(koi_f32_3 a, koi_f32_3 b) { koi_f32_3 r; koi__stf(&r.x, koi__subf(koi__ldf(&a.x), koi__ldf(&b.x))); return r; }
static inline koi_f32_3 koi_f32_3_mul(koi_f32_3 a, koi_f32_3 b) { koi_f32_3 r; koi__stf(&r.x, koi__mulf(koi__ldf(&a.x), koi__ldf(&b.x))); return r; }
static inline koi_f32_3 koi_f32_3_div(koi_f32_3 a, koi_f32_3 b) { koi_f32_3 r; koi__stf(&r.x, koi__divf(koi__ldf(&a.x), koi__ldf(&b.x))); return r; }
static inline koi_f32_3 koi_f32_3_scale(koi_f32_3 a, float k) { koi_f32_3 r; koi__stf(&r.x, koi__mulf(koi__ldf(&a.x), koi__splatf(k))); return r; }
static inline koi_f32_3 koi_f32_3_neg(koi_f32_3 a) { koi_f32_3 r; koi__stf(&r.x, koi__negf(koi__ldf(&a.x))); return r; }
static inline float koi_f32_3_dot(koi_f32_3 a, koi_f32_3 b) { return koi__sumf3(koi__mulf(koi__ldf(&a.x), koi__ldf(&b.x))); }
static inline koi_f32_3 koi_f32_3_min(koi_f32_3 a, koi_f32_3 b) { koi_f32_3 r; koi__stf(&r.x, koi__minf(koi__ldf(&a.x), koi__ldf(&b.x))); return r; }
static inline koi_f32_3 koi_f32_3_max(koi_f32_3 a, koi_f32_3 b) { koi_f32_3 r; koi__stf(&r.x, koi__maxf(koi__ldf(&a.x), koi__ldf(&b.x))); return r; }
static inline koi_f32_3 koi_f32_3_clamp(koi_f32_3 v, koi_f32_3 lo, koi_f32_3 hi) { koi__vf v_ = koi__ldf(&v.x), lo_ = koi__ldf(&lo.x), hi_ = koi__ldf(&hi.x); koi_f32_3 r; koi__stf(&r.x, koi__self(koi__ltf(v_, lo_), lo_, koi__self(koi__gtf(v_, hi_), hi_, v_))); return r; }
static inline koi_f32_3 koi_f32_3_abs(koi_f32_3 a) { koi_f32_3 r; koi__stf(&r.x, koi__absf(koi__ldf(&a.x))); return r; }
static inline float koi_f32_3_length(koi_f32_3 a) { return sqrtf((float)koi_f32_3_dot(a, a)); }
static inline koi_f32_3 koi_f32_3_normalize(koi_f32_3 a) { float l = koi_f32_3_length(a); koi_f32_3 r; koi__stf(&r.x, koi__divf(koi__ldf(&a.x), koi__splatf(l))); return r; }
static inline koi_f32_3 koi_f32_3_lerp(koi_f32_3 a, koi_f32_3 b, float t) { koi_f32_3 r; koi__stf(&r.x, koi__addf(koi__mulf(koi__ldf(&a.x), koi__splatf(1.0f - t)), koi__mulf(koi__ldf(&b.x), koi__splatf(t)))); return r; }
static inline koi_f32_3 koi_f32_3_cross(koi_f32_3 a, koi_f32_3 b) { koi__vf a_ = koi__ldf(&a.x), b_ = koi__ldf(&b.x); koi_f32_3 r; koi__stf(&r.x, koi__subf(koi__mulf(koi__yzx(a_), koi__zxy(b_)), koi__mulf(koi__zxy(a_), koi__yzx(b_)))); return r; }
#else
static inline koi_f32_3 koi_f32_3_make(float x, float y, float z) { koi_f32_3 r = {x, y, z}; return r; }
static inline koi_f32_3 koi_f32_3_splat(float v) { koi_f32_3 r = {v, v, v}; return r; }
static inline koi_f32_3 koi_f32_3_add(koi_f32_3 a, koi_f32_3 b) { koi_f32_3 r = {a.x + b.x, a.y + b.y, a.z + b.z}; return r; }
static inline koi_f32_3 koi_f32_3_sub(koi_f32_3 a, koi_f32_3 b) { koi_f32_3 r = {a.x - b.x, a.y - b.y, a.z - b.z}; return r; }
static inline koi_f32_3 koi_f32_3_mul(koi_f32_3 a, koi_f32_3 b) { koi_f32_3 r = {a.x * b.x, a.y * b.y, a.z * b.z}; return r; }
static inline koi_f32_3 koi_f32_3_div(koi_f32_3 a, koi_f32_3 b) { koi_f32_3 r = {a.x / b.x, a.y / b.y, a.z / b.z}; return r; }
static inline koi_f32_3 koi_f32_3_scale(koi_f32_3 a, float k) { koi_f32_3 r = {a.x * k, a.y * k, a.z * k}; return r; }
static inline koi_f32_3 koi_f32_3_neg(koi_f32_3 a) { koi_f32_3 r = {-a.x, -a.y, -a.z}; return r; }
static inline float koi_f32_3_dot(koi_f32_3 a, koi_f32_3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline koi_f32_3 koi_f32_3_min(koi_f32_3 a, koi_f32_3 b) { koi_f32_3 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z}; return r; }
static inline koi_f32_3 koi_f32_3_max(koi_f32_3 a, koi_f32_3 b) { koi_f32_3 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z}; return r; }
static inline koi_f32_3 koi_f32_3_clamp(koi_f32_3 v, koi_f32_3 lo, koi_f32_3 hi) { koi_f32_3 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z}; return r; }
static inline koi_f32_3 koi_f32_3_abs(koi_f32_3 a) { koi_f32_3 r = {fabsf(a.x), fabsf(a.y), fabsf(a.z)}; return r; }
static inline float koi_f32_3_length(koi_f32_3 a) { return sqrtf((float)koi_f32_3_dot(a, a)); }
static inline koi_f32_3 koi_f32_3_normalize(koi_f32_3 a) { float l = koi_f32_3_length(a); koi_f32_3 r = {a.x / l, a.y / l, a.z / l}; return r; }
static inline koi_f32_3 koi_f32_3_lerp(koi_f32_3 a, koi_f32_3 b, float t) { koi_f32_3 r = {a.x * (1.0f - t) + b.x * t, a.y * (1.0f - t) + b.y * t, a.z * (1.0f - t) + b.z * t}; return r; }
static inline koi_f32_3 koi_f32_3_cross(koi_f32_3 a, koi_f32_3 b) { koi_f32_3 r = {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; return r; }
#endif
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("vec4<f32>($0, $1, $2, $3)") koi_f32_4 koi_f32_4_make(float x, float y, float z, float w);
KOI__INTRINSIC("vec4<f32>($0)") koi_f32_4 koi_f32_4_splat(float v);
KOI__INTRINSIC("($0 + $1)") koi_f32_4 koi_f32_4_add(koi_f32_4 a, koi_f32_4 b);
KOI__INTRINSIC("($0 - $1)") koi_f32_4 koi_f32_4_sub(koi_f32_4 a, koi_f32_4 b);
KOI__INTRINSIC("($0 * $1)") koi_f32_4 koi_f32_4_mul(koi_f32_4 a, koi_f32_4 b);
KOI__INTRINSIC("($0 / $1)") koi_f32_4 koi_f32_4_div(koi_f32_4 a, koi_f32_4 b);
KOI__INTRINSIC("($0 * $1)") koi_f32_4 koi_f32_4_scale(koi_f32_4 a, float k);
KOI__INTRINSIC("(-$0)") koi_f32_4 koi_f32_4_neg(koi_f32_4 a);
KOI__INTRINSIC("dot($0, $1)") float koi_f32_4_dot(koi_f32_4 a, koi_f32_4 b);
KOI__INTRINSIC("min($0, $1)") koi_f32_4 koi_f32_4_min(koi_f32_4 a, koi_f32_4 b);
KOI__INTRINSIC("max($0, $1)") koi_f32_4 koi_f32_4_max(koi_f32_4 a, koi_f32_4 b);
KOI__INTRINSIC("clamp($0, $1, $2)") koi_f32_4 koi_f32_4_clamp(koi_f32_4 v, koi_f32_4 lo, koi_f32_4 hi);
KOI__INTRINSIC("abs($0)") koi_f32_4 koi_f32_4_abs(koi_f32_4 a);
KOI__INTRINSIC("length($0)") float koi_f32_4_length(koi_f32_4 a);
KOI__INTRINSIC("normalize($0)") koi_f32_4 koi_f32_4_normalize(koi_f32_4 a);
KOI__INTRINSIC("mix($0, $1, $2)") koi_f32_4 koi_f32_4_lerp(koi_f32_4 a, koi_f32_4 b, float t);
#elif defined(KOI_SIMD)
static inline koi_f32_4 koi_f32_4_make(float x, float y, float z, float w) { koi_f32_4 r = {x, y, z, w}; return r; }
static inline koi_f32_4 koi_f32_4_splat(float v) { koi_f32_4 r = {v, v, v, v}; return r; }
static inline koi_f32_4 koi_f32_4_add(koi_f32_4 a, koi_f32_4 b) { koi_f32_4 r; koi__stf(&r.x, koi__addf(koi__ldf(&a.x), koi__ldf(&b.x))); return r; }
static inline koi_f32_4 koi_f32_4_sub(koi_f32_4 a, koi_f32_4 b) { koi_f32_4 r; koi__stf(&r.x, koi__subf(koi__ldf(&a.x), koi__ldf(&b.x))); return r; }
static inline koi_f32_4 koi_f32_4_mul(koi_f32_4 a, koi_f32_4 b) { koi_f32_4 r; koi__stf(&r.x, koi__mulf(koi__ldf(&a.x), koi__ldf(&b.x))); return r; }
static inline koi_f32_4 koi_f32_4_div(koi_f32_4 a, koi_f32_4 b) { koi_f32_4 r; koi__stf(&r.x, koi__divf(koi__ldf(&a.x), koi__ldf(&b.x))); return r; }
static inline koi_f32_4 koi_f32_4_scale(koi_f32_4 a, float k) { koi_f32_4 r; koi__stf(&r.x, koi__mulf(koi__ldf(&a.x), koi__splatf(k))); return r; }
static inline koi_f32_4 koi_f32_4_neg(koi_f32_4 a) { koi_f32_4 r; koi__stf(&r.x, koi__negf(koi__ldf(&a.x))); return r; }
static inline float koi_f32_4_dot(koi_f32_4 a, koi_f32_4 b) { return koi__sumf4(koi__mulf(koi__ldf(&a.x), koi__ldf(&b.x))); }
static inline koi_f32_4 koi_f32_4_min(koi_f32_4 a, koi_f32_4 b) { koi_f32_4 r; koi__stf(&r.x, koi__minf(koi__ldf(&a.x), koi__ldf(&b.x))); return r; }
static inline koi_f32_4 koi_f32_4_max(koi_f32_4 a, koi_f32_4 b) { koi_f32_4 r; koi__stf(&r.x, koi__maxf(koi__ldf(&a.x), koi__ldf(&b.x))); return r; }
static inline koi_f32_4 koi_f32_4_clamp(koi_f32_4 v, koi_f32_4 lo, koi_f32_4 hi) { koi__vf v_ = koi__ldf(&v.x), lo_ = koi__ldf(&lo.x), hi_ = koi__ldf(&hi.x); koi_f32_4 r; koi__stf(&r.x, koi__self(koi__ltf(v_, lo_), lo_, koi__self(koi__gtf(v_, hi_), hi_, v_))); return r; }
static inline koi_f32_4 koi_f32_4_abs(koi_f32_4 a) { koi_f32_4 r; koi__stf(&r.x, koi__absf(koi__ldf(&a.x))); return r; }
static inline float koi_f32_4_length(koi_f32_4 a) { return sqrtf((float)koi_f32_4_dot(a, a)); }
static inline koi_f32_4 koi_f32_4_normalize(koi_f32_4 a) { float l = koi_f32_4_length(a); koi_f32_4 r; koi__stf(&r.x, koi__divf(koi__ldf(&a.x), koi__splatf(l))); return r; }
static inline koi_f32_4 koi_f32_4_lerp(koi_f32_4 a, koi_f32_4 b, float t) { koi_f32_4 r; koi__stf(&r.x, koi__addf(koi__mulf(koi__ldf(&a.x), koi__splatf(1.0f - t)), koi__mulf(koi__ldf(&b.x), koi__splatf(t)))); return r; }
#else
static inline koi_f32_4 koi_f32_4_make(float x, float y, float z, float w) { koi_f32_4 r = {x, y, z, w}; return r; }
static inline koi_f32_4 koi_f32_4_splat(float v) { koi_f32_4 r = {v, v, v, v}; return r; }
static inline koi_f32_4 koi_f32_4_add(koi_f32_4 a, koi_f32_4 b) { koi_f32_4 r = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; return r; }
static inline koi_f32_4 koi_f32_4_sub(koi_f32_4 a, koi_f32_4 b) { koi_f32_4 r = {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; return r; }
static inline koi_f32_4 koi_f32_4_mul(koi_f32_4 a, koi_f32_4 b) { koi_f32_4 r = {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; return r; }
static inline koi_f32_4 koi_f32_4_div(koi_f32_4 a, koi_f32_4 b) { koi_f32_4 r = {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; return r; }
static inline koi_f32_4 koi_f32_4_scale(koi_f32_4 a, float k) { koi_f32_4 r = {a.x * k, a.y * k, a.z * k, a.w * k}; return r; }
static inline koi_f32_4 koi_f32_4_neg(koi_f32_4 a) { koi_f32_4 r = {-a.x, -a.y, -a.z, -a.w}; return r; }
static inline float koi_f32_4_dot(koi_f32_4 a, koi_f32_4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
static inline koi_f32_4 koi_f32_4_min(koi_f32_4 a, koi_f32_4 b) { koi_f32_4 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z, a.w < b.w ? a.w : b.w}; return r; }
static inline koi_f32_4 koi_f32_4_max(koi_f32_4 a, koi_f32_4 b) { koi_f32_4 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w}; return r; }
static inline koi_f32_4 koi_f32_4_clamp(koi_f32_4 v, koi_f32_4 lo, koi_f32_4 hi) { koi_f32_4 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z, v.w < lo.w ? lo.w : v.w > hi.w ? hi.w : v.w}; return r; }
static inline koi_f32_4 koi_f32_4_abs(koi_f32_4 a) { koi_f32_4 r = {fabsf(a.x), fabsf(a.y), fabsf(a.z), fabsf(a.w)}; return r; }
static inline float koi_f32_4_length(koi_f32_4 a) { return sqrtf((float)koi_f32_4_dot(a, a)); }
static inline koi_f32_4 koi_f32_4_normalize(koi_f32_4 a) { float l = koi_f32_4_length(a); koi_f32_4 r = {a.x / l, a.y / l, a.z / l, a.w / l}; return r; }
static inline koi_f32_4 koi_f32_4_lerp(koi_f32_4 a, koi_f32_4 b, float t) { koi_f32_4 r = {a.x * (1.0f - t) + b.x * t, a.y * (1.0f - t) + b.y * t, a.z * (1.0f - t) + b.z * t, a.w * (1.0f - t) + b.w * t}; return r; }
#endif

/* ------------------------------------------------------------- int vectors */
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("vec2<i32>($0, $1)") koi_i32_2 koi_i32_2_make(int x, int y);
KOI__INTRINSIC("vec2<i32>($0)") koi_i32_2 koi_i32_2_splat(int v);
KOI__INTRINSIC("($0 + $1)") koi_i32_2 koi_i32_2_add(koi_i32_2 a, koi_i32_2 b);
KOI__INTRINSIC("($0 - $1)") koi_i32_2 koi_i32_2_sub(koi_i32_2 a, koi_i32_2 b);
KOI__INTRINSIC("($0 * $1)") koi_i32_2 koi_i32_2_mul(koi_i32_2 a, koi_i32_2 b);
KOI__INTRINSIC("($0 / $1)") koi_i32_2 koi_i32_2_div(koi_i32_2 a, koi_i32_2 b);
KOI__INTRINSIC("($0 * $1)") koi_i32_2 koi_i32_2_scale(koi_i32_2 a, int k);
KOI__INTRINSIC("(-$0)") koi_i32_2 koi_i32_2_neg(koi_i32_2 a);
KOI__INTRINSIC("dot($0, $1)") int koi_i32_2_dot(koi_i32_2 a, koi_i32_2 b);
KOI__INTRINSIC("min($0, $1)") koi_i32_2 koi_i32_2_min(koi_i32_2 a, koi_i32_2 b);
KOI__INTRINSIC("max($0, $1)") koi_i32_2 koi_i32_2_max(koi_i32_2 a, koi_i32_2 b);
KOI__INTRINSIC("clamp($0, $1, $2)") koi_i32_2 koi_i32_2_clamp(koi_i32_2 v, koi_i32_2 lo, koi_i32_2 hi);
KOI__INTRINSIC("abs($0)") koi_i32_2 koi_i32_2_abs(koi_i32_2 a);
#elif defined(KOI_SIMD)
static inline koi_i32_2 koi_i32_2_make(int x, int y) { koi_i32_2 r = {x, y}; return r; }
static inline koi_i32_2 koi_i32_2_splat(int v) { koi_i32_2 r = {v, v}; return r; }
static inline koi_i32_2 koi_i32_2_add(koi_i32_2 a, koi_i32_2 b) { koi_i32_2 r; koi__sti2(&r.x, koi__addi(koi__ldi2(&a.x), koi__ldi2(&b.x))); return r; }
static inline koi_i32_2 koi_i32_2_sub(koi_i32_2 a, koi_i32_2 b) { koi_i32_2 r; koi__sti2(&r.x, koi__subi(koi__ldi2(&a.x), koi__ldi2(&b.x))); return r; }
static inline koi_i32_2 koi_i32_2_mul(koi_i32_2 a, koi_i32_2 b) { koi_i32_2 r; koi__sti2(&r.x, koi__muli(koi__ldi2(&a.x), koi__ldi2(&b.x))); return r; }
static inline koi_i32_2 koi_i32_2_div(koi_i32_2 a, koi_i32_2 b) { koi_i32_2 r = {a.x / b.x, a.y / b.y}; return r; }
static inline koi_i32_2 koi_i32_2_scale(koi_i32_2 a, int k) { koi_i32_2 r; koi__sti2(&r.x, koi__muli(koi__ldi2(&a.x), koi__splati(k))); return r; }
static inline koi_i32_2 koi_i32_2_neg(koi_i32_2 a) { koi_i32_2 r; koi__sti2(&r.x, koi__negi(koi__ldi2(&a.x))); return r; }
static inline int koi_i32_2_dot(koi_i32_2 a, koi_i32_2 b) { return (int)koi__sumi2(koi__muli(koi__ldi2(&a.x), koi__ldi2(&b.x))); }
static inline koi_i32_2 koi_i32_2_min(koi_i32_2 a, koi_i32_2 b) { koi_i32_2 r; koi__sti2(&r.x, koi__mins(koi__ldi2(&a.x), koi__ldi2(&b.x))); return r; }
static inline koi_i32_2 koi_i32_2_max(koi_i32_2 a, koi_i32_2 b) { koi_i32_2 r; koi__sti2(&r.x, koi__maxs(koi__ldi2(&a.x), koi__ldi2(&b.x))); return r; }
static inline koi_i32_2 koi_i32_2_clamp(koi_i32_2 v, koi_i32_2 lo, koi_i32_2 hi) { koi__vi v_ = koi__ldi2(&v.x), lo_ = koi__ldi2(&lo.x), hi_ = koi__ldi2(&hi.x); koi_i32_2 r; koi__sti2(&r.x, koi__seli(koi__lts(v_, lo_), lo_, koi__seli(koi__gts(v_, hi_), hi_, v_))); return r; }
static inline koi_i32_2 koi_i32_2_abs(koi_i32_2 a) { koi_i32_2 r; koi__sti2(&r.x, koi__absi(koi__ldi2(&a.x))); return r; }
#else
static inline koi_i32_2 koi_i32_2_make(int x, int y) { koi_i32_2 r = {x, y}; return r; }
static inline koi_i32_2 koi_i32_2_splat(int v) { koi_i32_2 r = {v, v}; return r; }
static inline koi_i32_2 koi_i32_2_add(koi_i32_2 a, koi_i32_2 b) { koi_i32_2 r = {a.x + b.x, a.y + b.y}; return r; }
static inline koi_i32_2 koi_i32_2_sub(koi_i32_2 a, koi_i32_2 b) { koi_i32_2 r = {a.x - b.x, a.y - b.y}; return r; }
static inline koi_i32_2 koi_i32_2_mul(koi_i32_2 a, koi_i32_2 b) { koi_i32_2 r = {a.x * b.x, a.y * b.y}; return r; }
static inline koi_i32_2 koi_i32_2_div(koi_i32_2 a, koi_i32_2 b) { koi_i32_2 r = {a.x / b.x, a.y / b.y}; return r; }
static inline koi_i32_2 koi_i32_2_scale(koi_i32_2 a, int k) { koi_i32_2 r = {a.x * k, a.y * k}; return r; }
static inline koi_i32_2 koi_i32_2_neg(koi_i32_2 a) { koi_i32_2 r = {-a.x, -a.y}; return r; }
static inline int koi_i32_2_dot(koi_i32_2 a, koi_i32_2 b) { return a.x * b.x + a.y * b.y; }
static inline koi_i32_2 koi_i32_2_min(koi_i32_2 a, koi_i32_2 b) { koi_i32_2 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y}; return r; }
static inline koi_i32_2 koi_i32_2_max(koi_i32_2 a, koi_i32_2 b) { koi_i32_2 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y}; return r; }
static inline koi_i32_2 koi_i32_2_clamp(koi_i32_2 v, koi_i32_2 lo, koi_i32_2 hi) { koi_i32_2 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y}; return r; }
static inline koi_i32_2 koi_i32_2_abs(koi_i32_2 a) { koi_i32_2 r = {(int)(a.x < 0 ? 0u - (unsigned)a.x : (unsigned)a.x), (int)(a.y < 0 ? 0u - (unsigned)a.y : (unsigned)a.y)}; return r; }
#endif
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("vec3<i32>($0, $1, $2)") koi_i32_3 koi_i32_3_make(int x, int y, int z);
KOI__INTRINSIC("vec3<i32>($0)") koi_i32_3 koi_i32_3_splat(int v);
KOI__INTRINSIC("($0 + $1)") koi_i32_3 koi_i32_3_add(koi_i32_3 a, koi_i32_3 b);
KOI__INTRINSIC("($0 - $1)") koi_i32_3 koi_i32_3_sub(koi_i32_3 a, koi_i32_3 b);
KOI__INTRINSIC("($0 * $1)") koi_i32_3 koi_i32_3_mul(koi_i32_3 a, koi_i32_3 b);
KOI__INTRINSIC("($0 / $1)") koi_i32_3 koi_i32_3_div(koi_i32_3 a, koi_i32_3 b);
KOI__INTRINSIC("($0 * $1)") koi_i32_3 koi_i32_3_scale(koi_i32_3 a, int k);
KOI__INTRINSIC("(-$0)") koi_i32_3 koi_i32_3_neg(koi_i32_3 a);
KOI__INTRINSIC("dot($0, $1)") int koi_i32_3_dot(koi_i32_3 a, koi_i32_3 b);
KOI__INTRINSIC("min($0, $1)") koi_i32_3 koi_i32_3_min(koi_i32_3 a, koi_i32_3 b);
KOI__INTRINSIC("max($0, $1)") koi_i32_3 koi_i32_3_max(koi_i32_3 a, koi_i32_3 b);
KOI__INTRINSIC("clamp($0, $1, $2)") koi_i32_3 koi_i32_3_clamp(koi_i32_3 v, koi_i32_3 lo, koi_i32_3 hi);
KOI__INTRINSIC("abs($0)") koi_i32_3 koi_i32_3_abs(koi_i32_3 a);
#elif defined(KOI_SIMD)
static inline koi_i32_3 koi_i32_3_make(int x, int y, int z) { koi_i32_3 r = {x, y, z}; return r; }
static inline koi_i32_3 koi_i32_3_splat(int v) { koi_i32_3 r = {v, v, v}; return r; }
static inline koi_i32_3 koi_i32_3_add(koi_i32_3 a, koi_i32_3 b) { koi_i32_3 r; koi__sti(&r.x, koi__addi(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_i32_3 koi_i32_3_sub(koi_i32_3 a, koi_i32_3 b) { koi_i32_3 r; koi__sti(&r.x, koi__subi(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_i32_3 koi_i32_3_mul(koi_i32_3 a, koi_i32_3 b) { koi_i32_3 r; koi__sti(&r.x, koi__muli(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_i32_3 koi_i32_3_div(koi_i32_3 a, koi_i32_3 b) { koi_i32_3 r = {a.x / b.x, a.y / b.y, a.z / b.z}; return r; }
static inline koi_i32_3 koi_i32_3_scale(koi_i32_3 a, int k) { koi_i32_3 r; koi__sti(&r.x, koi__muli(koi__ldi(&a.x), koi__splati(k))); return r; }
static inline koi_i32_3 koi_i32_3_neg(koi_i32_3 a) { koi_i32_3 r; koi__sti(&r.x, koi__negi(koi__ldi(&a.x))); return r; }
static inline int koi_i32_3_dot(koi_i32_3 a, koi_i32_3 b) { return (int)koi__sumi3(koi__muli(koi__ldi(&a.x), koi__ldi(&b.x))); }
static inline koi_i32_3 koi_i32_3_min(koi_i32_3 a, koi_i32_3 b) { koi_i32_3 r; koi__sti(&r.x, koi__mins(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_i32_3 koi_i32_3_max(koi_i32_3 a, koi_i32_3 b) { koi_i32_3 r; koi__sti(&r.x, koi__maxs(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_i32_3 koi_i32_3_clamp(koi_i32_3 v, koi_i32_3 lo, koi_i32_3 hi) { koi__vi v_ = koi__ldi(&v.x), lo_ = koi__ldi(&lo.x), hi_ = koi__ldi(&hi.x); koi_i32_3 r; koi__sti(&r.x, koi__seli(koi__lts(v_, lo_), lo_, koi__seli(koi__gts(v_, hi_), hi_, v_))); return r; }
static inline koi_i32_3 koi_i32_3_abs(koi_i32_3 a) { koi_i32_3 r; koi__sti(&r.x, koi__absi(koi__ldi(&a.x))); return r; }
#else
static inline koi_i32_3 koi_i32_3_make(int x, int y, int z) { koi_i32_3 r = {x, y, z}; return r; }
static inline koi_i32_3 koi_i32_3_splat(int v) { koi_i32_3 r = {v, v, v}; return r; }
static inline koi_i32_3 koi_i32_3_add(koi_i32_3 a, koi_i32_3 b) { koi_i32_3 r = {a.x + b.x, a.y + b.y, a.z + b.z}; return r; }
static inline koi_i32_3 koi_i32_3_sub(koi_i32_3 a, koi_i32_3 b) { koi_i32_3 r = {a.x - b.x, a.y - b.y, a.z - b.z}; return r; }
static inline koi_i32_3 koi_i32_3_mul(koi_i32_3 a, koi_i32_3 b) { koi_i32_3 r = {a.x * b.x, a.y * b.y, a.z * b.z}; return r; }
static inline koi_i32_3 koi_i32_3_div(koi_i32_3 a, koi_i32_3 b) { koi_i32_3 r = {a.x / b.x, a.y / b.y, a.z / b.z}; return r; }
static inline koi_i32_3 koi_i32_3_scale(koi_i32_3 a, int k) { koi_i32_3 r = {a.x * k, a.y * k, a.z * k}; return r; }
static inline koi_i32_3 koi_i32_3_neg(koi_i32_3 a) { koi_i32_3 r = {-a.x, -a.y, -a.z}; return r; }
static inline int koi_i32_3_dot(koi_i32_3 a, koi_i32_3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline koi_i32_3 koi_i32_3_min(koi_i32_3 a, koi_i32_3 b) { koi_i32_3 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z}; return r; }
static inline koi_i32_3 koi_i32_3_max(koi_i32_3 a, koi_i32_3 b) { koi_i32_3 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z}; return r; }
static inline koi_i32_3 koi_i32_3_clamp(koi_i32_3 v, koi_i32_3 lo, koi_i32_3 hi) { koi_i32_3 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z}; return r; }
static inline koi_i32_3 koi_i32_3_abs(koi_i32_3 a) { koi_i32_3 r = {(int)(a.x < 0 ? 0u - (unsigned)a.x : (unsigned)a.x), (int)(a.y < 0 ? 0u - (unsigned)a.y : (unsigned)a.y), (int)(a.z < 0 ? 0u - (unsigned)a.z : (unsigned)a.z)}; return r; }
#endif
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("vec4<i32>($0, $1, $2, $3)") koi_i32_4 koi_i32_4_make(int x, int y, int z, int w);
KOI__INTRINSIC("vec4<i32>($0)") koi_i32_4 koi_i32_4_splat(int v);
KOI__INTRINSIC("($0 + $1)") koi_i32_4 koi_i32_4_add(koi_i32_4 a, koi_i32_4 b);
KOI__INTRINSIC("($0 - $1)") koi_i32_4 koi_i32_4_sub(koi_i32_4 a, koi_i32_4 b);
KOI__INTRINSIC("($0 * $1)") koi_i32_4 koi_i32_4_mul(koi_i32_4 a, koi_i32_4 b);
KOI__INTRINSIC("($0 / $1)") koi_i32_4 koi_i32_4_div(koi_i32_4 a, koi_i32_4 b);
KOI__INTRINSIC("($0 * $1)") koi_i32_4 koi_i32_4_scale(koi_i32_4 a, int k);
KOI__INTRINSIC("(-$0)") koi_i32_4 koi_i32_4_neg(koi_i32_4 a);
KOI__INTRINSIC("dot($0, $1)") int koi_i32_4_dot(koi_i32_4 a, koi_i32_4 b);
KOI__INTRINSIC("min($0, $1)") koi_i32_4 koi_i32_4_min(koi_i32_4 a, koi_i32_4 b);
KOI__INTRINSIC("max($0, $1)") koi_i32_4 koi_i32_4_max(koi_i32_4 a, koi_i32_4 b);
KOI__INTRINSIC("clamp($0, $1, $2)") koi_i32_4 koi_i32_4_clamp(koi_i32_4 v, koi_i32_4 lo, koi_i32_4 hi);
KOI__INTRINSIC("abs($0)") koi_i32_4 koi_i32_4_abs(koi_i32_4 a);
#elif defined(KOI_SIMD)
static inline koi_i32_4 koi_i32_4_make(int x, int y, int z, int w) { koi_i32_4 r = {x, y, z, w}; return r; }
static inline koi_i32_4 koi_i32_4_splat(int v) { koi_i32_4 r = {v, v, v, v}; return r; }
static inline koi_i32_4 koi_i32_4_add(koi_i32_4 a, koi_i32_4 b) { koi_i32_4 r; koi__sti(&r.x, koi__addi(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_i32_4 koi_i32_4_sub(koi_i32_4 a, koi_i32_4 b) { koi_i32_4 r; koi__sti(&r.x, koi__subi(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_i32_4 koi_i32_4_mul(koi_i32_4 a, koi_i32_4 b) { koi_i32_4 r; koi__sti(&r.x, koi__muli(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_i32_4 koi_i32_4_div(koi_i32_4 a, koi_i32_4 b) { koi_i32_4 r = {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; return r; }
static inline koi_i32_4 koi_i32_4_scale(koi_i32_4 a, int k) { koi_i32_4 r; koi__sti(&r.x, koi__muli(koi__ldi(&a.x), koi__splati(k))); return r; }
static inline koi_i32_4 koi_i32_4_neg(koi_i32_4 a) { koi_i32_4 r; koi__sti(&r.x, koi__negi(koi__ldi(&a.x))); return r; }
static inline int koi_i32_4_dot(koi_i32_4 a, koi_i32_4 b) { return (int)koi__sumi4(koi__muli(koi__ldi(&a.x), koi__ldi(&b.x))); }
static inline koi_i32_4 koi_i32_4_min(koi_i32_4 a, koi_i32_4 b) { koi_i32_4 r; koi__sti(&r.x, koi__mins(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_i32_4 koi_i32_4_max(koi_i32_4 a, koi_i32_4 b) { koi_i32_4 r; koi__sti(&r.x, koi__maxs(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_i32_4 koi_i32_4_clamp(koi_i32_4 v, koi_i32_4 lo, koi_i32_4 hi) { koi__vi v_ = koi__ldi(&v.x), lo_ = koi__ldi(&lo.x), hi_ = koi__ldi(&hi.x); koi_i32_4 r; koi__sti(&r.x, koi__seli(koi__lts(v_, lo_), lo_, koi__seli(koi__gts(v_, hi_), hi_, v_))); return r; }
static inline koi_i32_4 koi_i32_4_abs(koi_i32_4 a) { koi_i32_4 r; koi__sti(&r.x, koi__absi(koi__ldi(&a.x))); return r; }
#else
static inline koi_i32_4 koi_i32_4_make(int x, int y, int z, int w) { koi_i32_4 r = {x, y, z, w}; return r; }
static inline koi_i32_4 koi_i32_4_splat(int v) { koi_i32_4 r = {v, v, v, v}; return r; }
static inline koi_i32_4 koi_i32_4_add(koi_i32_4 a, koi_i32_4 b) { koi_i32_4 r = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; return r; }
static inline koi_i32_4 koi_i32_4_sub(koi_i32_4 a, koi_i32_4 b) { koi_i32_4 r = {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; return r; }
static inline koi_i32_4 koi_i32_4_mul(koi_i32_4 a, koi_i32_4 b) { koi_i32_4 r = {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; return r; }
static inline koi_i32_4 koi_i32_4_div(koi_i32_4 a, koi_i32_4 b) { koi_i32_4 r = {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; return r; }
static inline koi_i32_4 koi_i32_4_scale(koi_i32_4 a, int k) { koi_i32_4 r = {a.x * k, a.y * k, a.z * k, a.w * k}; return r; }
static inline koi_i32_4 koi_i32_4_neg(koi_i32_4 a) { koi_i32_4 r = {-a.x, -a.y, -a.z, -a.w}; return r; }
static inline int koi_i32_4_dot(koi_i32_4 a, koi_i32_4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
static inline koi_i32_4 koi_i32_4_min(koi_i32_4 a, koi_i32_4 b) { koi_i32_4 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z, a.w < b.w ? a.w : b.w}; return r; }
static inline koi_i32_4 koi_i32_4_max(koi_i32_4 a, koi_i32_4 b) { koi_i32_4 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w}; return r; }
static inline koi_i32_4 koi_i32_4_clamp(koi_i32_4 v, koi_i32_4 lo, koi_i32_4 hi) { koi_i32_4 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z, v.w < lo.w ? lo.w : v.w > hi.w ? hi.w : v.w}; return r; }
static inline koi_i32_4 koi_i32_4_abs(koi_i32_4 a) { koi_i32_4 r = {(int)(a.x < 0 ? 0u - (unsigned)a.x : (unsigned)a.x), (int)(a.y < 0 ? 0u - (unsigned)a.y : (unsigned)a.y), (int)(a.z < 0 ? 0u - (unsigned)a.z : (unsigned)a.z), (int)(a.w < 0 ? 0u - (unsigned)a.w : (unsigned)a.w)}; return r; }
#endif

/* ------------------------------------------------------------- uint vectors */
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("vec2<u32>($0, $1)") koi_u32_2 koi_u32_2_make(unsigned x, unsigned y);
KOI__INTRINSIC("vec2<u32>($0)") koi_u32_2 koi_u32_2_splat(unsigned v);
KOI__INTRINSIC("($0 + $1)") koi_u32_2 koi_u32_2_add(koi_u32_2 a, koi_u32_2 b);
KOI__INTRINSIC("($0 - $1)") koi_u32_2 koi_u32_2_sub(koi_u32_2 a, koi_u32_2 b);
KOI__INTRINSIC("($0 * $1)") koi_u32_2 koi_u32_2_mul(koi_u32_2 a, koi_u32_2 b);
KOI__INTRINSIC("($0 / $1)") koi_u32_2 koi_u32_2_div(koi_u32_2 a, koi_u32_2 b);
KOI__INTRINSIC("($0 * $1)") koi_u32_2 koi_u32_2_scale(koi_u32_2 a, unsigned k);
KOI__INTRINSIC("dot($0, $1)") unsigned koi_u32_2_dot(koi_u32_2 a, koi_u32_2 b);
KOI__INTRINSIC("min($0, $1)") koi_u32_2 koi_u32_2_min(koi_u32_2 a, koi_u32_2 b);
KOI__INTRINSIC("max($0, $1)") koi_u32_2 koi_u32_2_max(koi_u32_2 a, koi_u32_2 b);
KOI__INTRINSIC("clamp($0, $1, $2)") koi_u32_2 koi_u32_2_clamp(koi_u32_2 v, koi_u32_2 lo, koi_u32_2 hi);
#elif defined(KOI_SIMD)
static inline koi_u32_2 koi_u32_2_make(unsigned x, unsigned y) { koi_u32_2 r = {x, y}; return r; }
static inline koi_u32_2 koi_u32_2_splat(unsigned v) { koi_u32_2 r = {v, v}; return r; }
static inline koi_u32_2 koi_u32_2_add(koi_u32_2 a, koi_u32_2 b) { koi_u32_2 r; koi__sti2(&r.x, koi__addi(koi__ldi2(&a.x), koi__ldi2(&b.x))); return r; }
static inline koi_u32_2 koi_u32_2_sub(koi_u32_2 a, koi_u32_2 b) { koi_u32_2 r; koi__sti2(&r.x, koi__subi(koi__ldi2(&a.x), koi__ldi2(&b.x))); return r; }
static inline koi_u32_2 koi_u32_2_mul(koi_u32_2 a, koi_u32_2 b) { koi_u32_2 r; koi__sti2(&r.x, koi__muli(koi__ldi2(&a.x), koi__ldi2(&b.x))); return r; }
static inline koi_u32_2 koi_u32_2_div(koi_u32_2 a, koi_u32_2 b) { koi_u32_2 r = {a.x / b.x, a.y / b.y}; return r; }
static inline koi_u32_2 koi_u32_2_scale(koi_u32_2 a, unsigned k) { koi_u32_2 r; koi__sti2(&r.x, koi__muli(koi__ldi2(&a.x), koi__splati(k))); return r; }
static inline unsigned koi_u32_2_dot(koi_u32_2 a, koi_u32_2 b) { return (unsigned)koi__sumi2(koi__muli(koi__ldi2(&a.x), koi__ldi2(&b.x))); }
static inline koi_u32_2 koi_u32_2_min(koi_u32_2 a, koi_u32_2 b) { koi_u32_2 r; koi__sti2(&r.x, koi__minu(koi__ldi2(&a.x), koi__ldi2(&b.x))); return r; }
static inline koi_u32_2 koi_u32_2_max(koi_u32_2 a, koi_u32_2 b) { koi_u32_2 r; koi__sti2(&r.x, koi__maxu(koi__ldi2(&a.x), koi__ldi2(&b.x))); return r; }
static inline koi_u32_2 koi_u32_2_clamp(koi_u32_2 v, koi_u32_2 lo, koi_u32_2 hi) { koi__vi v_ = koi__ldi2(&v.x), lo_ = koi__ldi2(&lo.x), hi_ = koi__ldi2(&hi.x); koi_u32_2 r; koi__sti2(&r.x, koi__seli(koi__ltu(v_, lo_), lo_, koi__seli(koi__gtu(v_, hi_), hi_, v_))); return r; }
#else
static inline koi_u32_2 koi_u32_2_make(unsigned x, unsigned y) { koi_u32_2 r = {x, y}; return r; }
static inline koi_u32_2 koi_u32_2_splat(unsigned v) { koi_u32_2 r = {v, v}; return r; }
static inline koi_u32_2 koi_u32_2_add(koi_u32_2 a, koi_u32_2 b) { koi_u32_2 r = {a.x + b.x, a.y + b.y}; return r; }
static inline koi_u32_2 koi_u32_2_sub(koi_u32_2 a, koi_u32_2 b) { koi_u32_2 r = {a.x - b.x, a.y - b.y}; return r; }
static inline koi_u32_2 koi_u32_2_mul(koi_u32_2 a, koi_u32_2 b) { koi_u32_2 r = {a.x * b.x, a.y * b.y}; return r; }
static inline koi_u32_2 koi_u32_2_div(koi_u32_2 a, koi_u32_2 b) { koi_u32_2 r = {a.x / b.x, a.y / b.y}; return r; }
static inline koi_u32_2 koi_u32_2_scale(koi_u32_2 a, unsigned k) { koi_u32_2 r = {a.x * k, a.y * k}; return r; }
static inline unsigned koi_u32_2_dot(koi_u32_2 a, koi_u32_2 b) { return a.x * b.x + a.y * b.y; }
static inline koi_u32_2 koi_u32_2_min(koi_u32_2 a, koi_u32_2 b) { koi_u32_2 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y}; return r; }
static inline koi_u32_2 koi_u32_2_max(koi_u32_2 a, koi_u32_2 b) { koi_u32_2 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y}; return r; }
static inline koi_u32_2 koi_u32_2_clamp(koi_u32_2 v, koi_u32_2 lo, koi_u32_2 hi) { koi_u32_2 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y}; return r; }
#endif
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("vec3<u32>($0, $1, $2)") koi_u32_3 koi_u32_3_make(unsigned x, unsigned y, unsigned z);
KOI__INTRINSIC("vec3<u32>($0)") koi_u32_3 koi_u32_3_splat(unsigned v);
KOI__INTRINSIC("($0 + $1)") koi_u32_3 koi_u32_3_add(koi_u32_3 a, koi_u32_3 b);
KOI__INTRINSIC("($0 - $1)") koi_u32_3 koi_u32_3_sub(koi_u32_3 a, koi_u32_3 b);
KOI__INTRINSIC("($0 * $1)") koi_u32_3 koi_u32_3_mul(koi_u32_3 a, koi_u32_3 b);
KOI__INTRINSIC("($0 / $1)") koi_u32_3 koi_u32_3_div(koi_u32_3 a, koi_u32_3 b);
KOI__INTRINSIC("($0 * $1)") koi_u32_3 koi_u32_3_scale(koi_u32_3 a, unsigned k);
KOI__INTRINSIC("dot($0, $1)") unsigned koi_u32_3_dot(koi_u32_3 a, koi_u32_3 b);
KOI__INTRINSIC("min($0, $1)") koi_u32_3 koi_u32_3_min(koi_u32_3 a, koi_u32_3 b);
KOI__INTRINSIC("max($0, $1)") koi_u32_3 koi_u32_3_max(koi_u32_3 a, koi_u32_3 b);
KOI__INTRINSIC("clamp($0, $1, $2)") koi_u32_3 koi_u32_3_clamp(koi_u32_3 v, koi_u32_3 lo, koi_u32_3 hi);
#elif defined(KOI_SIMD)
static inline koi_u32_3 koi_u32_3_make(unsigned x, unsigned y, unsigned z) { koi_u32_3 r = {x, y, z}; return r; }
static inline koi_u32_3 koi_u32_3_splat(unsigned v) { koi_u32_3 r = {v, v, v}; return r; }
static inline koi_u32_3 koi_u32_3_add(koi_u32_3 a, koi_u32_3 b) { koi_u32_3 r; koi__sti(&r.x, koi__addi(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_u32_3 koi_u32_3_sub(koi_u32_3 a, koi_u32_3 b) { koi_u32_3 r; koi__sti(&r.x, koi__subi(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_u32_3 koi_u32_3_mul(koi_u32_3 a, koi_u32_3 b) { koi_u32_3 r; koi__sti(&r.x, koi__muli(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_u32_3 koi_u32_3_div(koi_u32_3 a, koi_u32_3 b) { koi_u32_3 r = {a.x / b.x, a.y / b.y, a.z / b.z}; return r; }
static inline koi_u32_3 koi_u32_3_scale(koi_u32_3 a, unsigned k) { koi_u32_3 r; koi__sti(&r.x, koi__muli(koi__ldi(&a.x), koi__splati(k))); return r; }
static inline unsigned koi_u32_3_dot(koi_u32_3 a, koi_u32_3 b) { return (unsigned)koi__sumi3(koi__muli(koi__ldi(&a.x), koi__ldi(&b.x))); }
static inline koi_u32_3 koi_u32_3_min(koi_u32_3 a, koi_u32_3 b) { koi_u32_3 r; koi__sti(&r.x, koi__minu(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_u32_3 koi_u32_3_max(koi_u32_3 a, koi_u32_3 b) { koi_u32_3 r; koi__sti(&r.x, koi__maxu(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_u32_3 koi_u32_3_clamp(koi_u32_3 v, koi_u32_3 lo, koi_u32_3 hi) { koi__vi v_ = koi__ldi(&v.x), lo_ = koi__ldi(&lo.x), hi_ = koi__ldi(&hi.x); koi_u32_3 r; koi__sti(&r.x, koi__seli(koi__ltu(v_, lo_), lo_, koi__seli(koi__gtu(v_, hi_), hi_, v_))); return r; }
#else
static inline koi_u32_3 koi_u32_3_make(unsigned x, unsigned y, unsigned z) { koi_u32_3 r = {x, y, z}; return r; }
static inline koi_u32_3 koi_u32_3_splat(unsigned v) { koi_u32_3 r = {v, v, v}; return r; }
static inline koi_u32_3 koi_u32_3_add(koi_u32_3 a, koi_u32_3 b) { koi_u32_3 r = {a.x + b.x, a.y + b.y, a.z + b.z}; return r; }
static inline koi_u32_3 koi_u32_3_sub(koi_u32_3 a, koi_u32_3 b) { koi_u32_3 r = {a.x - b.x, a.y - b.y, a.z - b.z}; return r; }
static inline koi_u32_3 koi_u32_3_mul(koi_u32_3 a, koi_u32_3 b) { koi_u32_3 r = {a.x * b.x, a.y * b.y, a.z * b.z}; return r; }
static inline koi_u32_3 koi_u32_3_div(koi_u32_3 a, koi_u32_3 b) { koi_u32_3 r = {a.x / b.x, a.y / b.y, a.z / b.z}; return r; }
static inline koi_u32_3 koi_u32_3_scale(koi_u32_3 a, unsigned k) { koi_u32_3 r = {a.x * k, a.y * k, a.z * k}; return r; }
static inline unsigned koi_u32_3_dot(koi_u32_3 a, koi_u32_3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline koi_u32_3 koi_u32_3_min(koi_u32_3 a, koi_u32_3 b) { koi_u32_3 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z}; return r; }
static inline koi_u32_3 koi_u32_3_max(koi_u32_3 a, koi_u32_3 b) { koi_u32_3 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z}; return r; }
static inline koi_u32_3 koi_u32_3_clamp(koi_u32_3 v, koi_u32_3 lo, koi_u32_3 hi) { koi_u32_3 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z}; return r; }
#endif
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("vec4<u32>($0, $1, $2, $3)") koi_u32_4 koi_u32_4_make(unsigned x, unsigned y, unsigned z, unsigned w);
KOI__INTRINSIC("vec4<u32>($0)") koi_u32_4 koi_u32_4_splat(unsigned v);
KOI__INTRINSIC("($0 + $1)") koi_u32_4 koi_u32_4_add(koi_u32_4 a, koi_u32_4 b);
KOI__INTRINSIC("($0 - $1)") koi_u32_4 koi_u32_4_sub(koi_u32_4 a, koi_u32_4 b);
KOI__INTRINSIC("($0 * $1)") koi_u32_4 koi_u32_4_mul(koi_u32_4 a, koi_u32_4 b);
KOI__INTRINSIC("($0 / $1)") koi_u32_4 koi_u32_4_div(koi_u32_4 a, koi_u32_4 b);
KOI__INTRINSIC("($0 * $1)") koi_u32_4 koi_u32_4_scale(koi_u32_4 a, unsigned k);
KOI__INTRINSIC("dot($0, $1)") unsigned koi_u32_4_dot(koi_u32_4 a, koi_u32_4 b);
KOI__INTRINSIC("min($0, $1)") koi_u32_4 koi_u32_4_min(koi_u32_4 a, koi_u32_4 b);
KOI__INTRINSIC("max($0, $1)") koi_u32_4 koi_u32_4_max(koi_u32_4 a, koi_u32_4 b);
KOI__INTRINSIC("clamp($0, $1, $2)") koi_u32_4 koi_u32_4_clamp(koi_u32_4 v, koi_u32_4 lo, koi_u32_4 hi);
#elif defined(KOI_SIMD)
static inline koi_u32_4 koi_u32_4_make(unsigned x, unsigned y, unsigned z, unsigned w) { koi_u32_4 r = {x, y, z, w}; return r; }
static inline koi_u32_4 koi_u32_4_splat(unsigned v) { koi_u32_4 r = {v, v, v, v}; return r; }
static inline koi_u32_4 koi_u32_4_add(koi_u32_4 a, koi_u32_4 b) { koi_u32_4 r; koi__sti(&r.x, koi__addi(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_u32_4 koi_u32_4_sub(koi_u32_4 a, koi_u32_4 b) { koi_u32_4 r; koi__sti(&r.x, koi__subi(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_u32_4 koi_u32_4_mul(koi_u32_4 a, koi_u32_4 b) { koi_u32_4 r; koi__sti(&r.x, koi__muli(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_u32_4 koi_u32_4_div(koi_u32_4 a, koi_u32_4 b) { koi_u32_4 r = {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; return r; }
static inline koi_u32_4 koi_u32_4_scale(koi_u32_4 a, unsigned k) { koi_u32_4 r; koi__sti(&r.x, koi__muli(koi__ldi(&a.x), koi__splati(k))); return r; }
static inline unsigned koi_u32_4_dot(koi_u32_4 a, koi_u32_4 b) { return (unsigned)koi__sumi4(koi__muli(koi__ldi(&a.x), koi__ldi(&b.x))); }
static inline koi_u32_4 koi_u32_4_min(koi_u32_4 a, koi_u32_4 b) { koi_u32_4 r; koi__sti(&r.x, koi__minu(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_u32_4 koi_u32_4_max(koi_u32_4 a, koi_u32_4 b) { koi_u32_4 r; koi__sti(&r.x, koi__maxu(koi__ldi(&a.x), koi__ldi(&b.x))); return r; }
static inline koi_u32_4 koi_u32_4_clamp(koi_u32_4 v, koi_u32_4 lo, koi_u32_4 hi) { koi__vi v_ = koi__ldi(&v.x), lo_ = koi__ldi(&lo.x), hi_ = koi__ldi(&hi.x); koi_u32_4 r; koi__sti(&r.x, koi__seli(koi__ltu(v_, lo_), lo_, koi__seli(koi__gtu(v_, hi_), hi_, v_))); return r; }
#else
static inline koi_u32_4 koi_u32_4_make(unsigned x, unsigned y, unsigned z, unsigned w) { koi_u32_4 r = {x, y, z, w}; return r; }
static inline koi_u32_4 koi_u32_4_splat(unsigned v) { koi_u32_4 r = {v, v, v, v}; return r; }
static inline koi_u32_4 koi_u32_4_add(koi_u32_4 a, koi_u32_4 b) { koi_u32_4 r = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; return r; }
static inline koi_u32_4 koi_u32_4_sub(koi_u32_4 a, koi_u32_4 b) { koi_u32_4 r = {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; return r; }
static inline koi_u32_4 koi_u32_4_mul(koi_u32_4 a, koi_u32_4 b) { koi_u32_4 r = {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; return r; }
static inline koi_u32_4 koi_u32_4_div(koi_u32_4 a, koi_u32_4 b) { koi_u32_4 r = {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; return r; }
static inline koi_u32_4 koi_u32_4_scale(koi_u32_4 a, unsigned k) { koi_u32_4 r = {a.x * k, a.y * k, a.z * k, a.w * k}; return r; }
static inline unsigned koi_u32_4_dot(koi_u32_4 a, koi_u32_4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
static inline koi_u32_4 koi_u32_4_min(koi_u32_4 a, koi_u32_4 b) { koi_u32_4 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z, a.w < b.w ? a.w : b.w}; return r; }
static inline koi_u32_4 koi_u32_4_max(koi_u32_4 a, koi_u32_4 b) { koi_u32_4 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w}; return r; }
static inline koi_u32_4 koi_u32_4_clamp(koi_u32_4 v, koi_u32_4 lo, koi_u32_4 hi) { koi_u32_4 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z, v.w < lo.w ? lo.w : v.w > hi.w ? hi.w : v.w}; return r; }
#endif

/* ------------------------------------------------------------- half vectors */
#if defined(KOI_HAVE_FLOAT16)
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("vec2<f16>($0, $1)") koi_f16_2 koi_f16_2_make(koi_f16 x, koi_f16 y);
KOI__INTRINSIC("vec2<f16>($0)") koi_f16_2 koi_f16_2_splat(koi_f16 v);
KOI__INTRINSIC("($0 + $1)") koi_f16_2 koi_f16_2_add(koi_f16_2 a, koi_f16_2 b);
KOI__INTRINSIC("($0 - $1)") koi_f16_2 koi_f16_2_sub(koi_f16_2 a, koi_f16_2 b);
KOI__INTRINSIC("($0 * $1)") koi_f16_2 koi_f16_2_mul(koi_f16_2 a, koi_f16_2 b);
KOI__INTRINSIC("($0 / $1)") koi_f16_2 koi_f16_2_div(koi_f16_2 a, koi_f16_2 b);
KOI__INTRINSIC("($0 * $1)") koi_f16_2 koi_f16_2_scale(koi_f16_2 a, koi_f16 k);
KOI__INTRINSIC("(-$0)") koi_f16_2 koi_f16_2_neg(koi_f16_2 a);
KOI__INTRINSIC("dot($0, $1)") koi_f16 koi_f16_2_dot(koi_f16_2 a, koi_f16_2 b);
KOI__INTRINSIC("min($0, $1)") koi_f16_2 koi_f16_2_min(koi_f16_2 a, koi_f16_2 b);
KOI__INTRINSIC("max($0, $1)") koi_f16_2 koi_f16_2_max(koi_f16_2 a, koi_f16_2 b);
KOI__INTRINSIC("clamp($0, $1, $2)") koi_f16_2 koi_f16_2_clamp(koi_f16_2 v, koi_f16_2 lo, koi_f16_2 hi);
KOI__INTRINSIC("abs($0)") koi_f16_2 koi_f16_2_abs(koi_f16_2 a);
KOI__INTRINSIC("length($0)") koi_f16 koi_f16_2_length(koi_f16_2 a);
KOI__INTRINSIC("normalize($0)") koi_f16_2 koi_f16_2_normalize(koi_f16_2 a);
KOI__INTRINSIC("mix($0, $1, $2)") koi_f16_2 koi_f16_2_lerp(koi_f16_2 a, koi_f16_2 b, koi_f16 t);
#elif defined(KOI_SIMD_HALF)
static inline koi_f16_2 koi_f16_2_make(koi_f16 x, koi_f16 y) { koi_f16_2 r = {x, y}; return r; }
static inline koi_f16_2 koi_f16_2_splat(koi_f16 v) { koi_f16_2 r = {v, v}; return r; }
static inline koi_f16_2 koi_f16_2_add(koi_f16_2 a, koi_f16_2 b) { koi_f16_2 r; koi__sth2(&r.x, koi__addh(koi__ldh2(&a.x), koi__ldh2(&b.x))); return r; }
static inline koi_f16_2 koi_f16_2_sub(koi_f16_2 a, koi_f16_2 b) { koi_f16_2 r; koi__sth2(&r.x, koi__subh(koi__ldh2(&a.x), koi__ldh2(&b.x))); return r; }
static inline koi_f16_2 koi_f16_2_mul(koi_f16_2 a, koi_f16_2 b) { koi_f16_2 r; koi__sth2(&r.x, koi__mulh(koi__ldh2(&a.x), koi__ldh2(&b.x))); return r; }
static inline koi_f16_2 koi_f16_2_div(koi_f16_2 a, koi_f16_2 b) { koi_f16_2 r; koi__sth2(&r.x, koi__divh(koi__ldh2(&a.x), koi__ldh2(&b.x))); return r; }
static inline koi_f16_2 koi_f16_2_scale(koi_f16_2 a, koi_f16 k) { koi_f16_2 r; koi__sth2(&r.x, koi__mulh(koi__ldh2(&a.x), koi__splath(k))); return r; }
static inline koi_f16_2 koi_f16_2_neg(koi_f16_2 a) { koi_f16_2 r; koi__sth2(&r.x, koi__negh(koi__ldh2(&a.x))); return r; }
static inline koi_f16 koi_f16_2_dot(koi_f16_2 a, koi_f16_2 b) { return koi__sumh2(koi__mulh(koi__ldh2(&a.x), koi__ldh2(&b.x))); }
static inline koi_f16_2 koi_f16_2_min(koi_f16_2 a, koi_f16_2 b) { koi_f16_2 r; koi__sth2(&r.x, koi__minh(koi__ldh2(&a.x), koi__ldh2(&b.x))); return r; }
static inline koi_f16_2 koi_f16_2_max(koi_f16_2 a, koi_f16_2 b) { koi_f16_2 r; koi__sth2(&r.x, koi__maxh(koi__ldh2(&a.x), koi__ldh2(&b.x))); return r; }
static inline koi_f16_2 koi_f16_2_clamp(koi_f16_2 v, koi_f16_2 lo, koi_f16_2 hi) { koi__vh v_ = koi__ldh2(&v.x), lo_ = koi__ldh2(&lo.x), hi_ = koi__ldh2(&hi.x); koi_f16_2 r; koi__sth2(&r.x, koi__selh(koi__lth(v_, lo_), lo_, koi__selh(koi__gth(v_, hi_), hi_, v_))); return r; }
static inline koi_f16_2 koi_f16_2_abs(koi_f16_2 a) { koi_f16_2 r; koi__sth2(&r.x, koi__absh(koi__ldh2(&a.x))); return r; }
static inline koi_f16 koi_f16_2_length(koi_f16_2 a) { return (koi_f16)sqrtf((float)koi_f16_2_dot(a, a)); }
static inline koi_f16_2 koi_f16_2_normalize(koi_f16_2 a) { koi_f16 l = koi_f16_2_length(a); koi_f16_2 r; koi__sth2(&r.x, koi__divh(koi__ldh2(&a.x), koi__splath(l))); return r; }
static inline koi_f16_2 koi_f16_2_lerp(koi_f16_2 a, koi_f16_2 b, koi_f16 t) { koi_f16 u = (koi_f16)1.0f - t; koi_f16_2 r; koi__sth2(&r.x, koi__addh(koi__mulh(koi__ldh2(&a.x), koi__splath(u)), koi__mulh(koi__ldh2(&b.x), koi__splath(t)))); return r; }
#else
static inline koi_f16_2 koi_f16_2_make(koi_f16 x, koi_f16 y) { koi_f16_2 r = {x, y}; return r; }
static inline koi_f16_2 koi_f16_2_splat(koi_f16 v) { koi_f16_2 r = {v, v}; return r; }
static inline koi_f16_2 koi_f16_2_add(koi_f16_2 a, koi_f16_2 b) { koi_f16_2 r = {a.x + b.x, a.y + b.y}; return r; }
static inline koi_f16_2 koi_f16_2_sub(koi_f16_2 a, koi_f16_2 b) { koi_f16_2 r = {a.x - b.x, a.y - b.y}; return r; }
static inline koi_f16_2 koi_f16_2_mul(koi_f16_2 a, koi_f16_2 b) { koi_f16_2 r = {a.x * b.x, a.y * b.y}; return r; }
static inline koi_f16_2 koi_f16_2_div(koi_f16_2 a, koi_f16_2 b) { koi_f16_2 r = {a.x / b.x, a.y / b.y}; return r; }
static inline koi_f16_2 koi_f16_2_scale(koi_f16_2 a, koi_f16 k) { koi_f16_2 r = {a.x * k, a.y * k}; return r; }
static inline koi_f16_2 koi_f16_2_neg(koi_f16_2 a) { koi_f16_2 r = {-a.x, -a.y}; return r; }
static inline koi_f16 koi_f16_2_dot(koi_f16_2 a, koi_f16_2 b) { return (koi_f16)((koi_f16)(a.x * b.x) + (koi_f16)(a.y * b.y)); }
static inline koi_f16_2 koi_f16_2_min(koi_f16_2 a, koi_f16_2 b) { koi_f16_2 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y}; return r; }
static inline koi_f16_2 koi_f16_2_max(koi_f16_2 a, koi_f16_2 b) { koi_f16_2 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y}; return r; }
static inline koi_f16_2 koi_f16_2_clamp(koi_f16_2 v, koi_f16_2 lo, koi_f16_2 hi) { koi_f16_2 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y}; return r; }
static inline koi_f16_2 koi_f16_2_abs(koi_f16_2 a) { koi_f16_2 r = {(koi_f16)fabsf((float)a.x), (koi_f16)fabsf((float)a.y)}; return r; }
static inline koi_f16 koi_f16_2_length(koi_f16_2 a) { return (koi_f16)sqrtf((float)koi_f16_2_dot(a, a)); }
static inline koi_f16_2 koi_f16_2_normalize(koi_f16_2 a) { koi_f16 l = koi_f16_2_length(a); koi_f16_2 r = {a.x / l, a.y / l}; return r; }
static inline koi_f16_2 koi_f16_2_lerp(koi_f16_2 a, koi_f16_2 b, koi_f16 t) { koi_f16 u = (koi_f16)1.0f - t; koi_f16_2 r = {(koi_f16)((koi_f16)(a.x * u) + (koi_f16)(b.x * t)), (koi_f16)((koi_f16)(a.y * u) + (koi_f16)(b.y * t))}; return r; }
#endif
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("vec3<f16>($0, $1, $2)") koi_f16_3 koi_f16_3_make(koi_f16 x, koi_f16 y, koi_f16 z);
KOI__INTRINSIC("vec3<f16>($0)") koi_f16_3 koi_f16_3_splat(koi_f16 v);
KOI__INTRINSIC("($0 + $1)") koi_f16_3 koi_f16_3_add(koi_f16_3 a, koi_f16_3 b);
KOI__INTRINSIC("($0 - $1)") koi_f16_3 koi_f16_3_sub(koi_f16_3 a, koi_f16_3 b);
KOI__INTRINSIC("($0 * $1)") koi_f16_3 koi_f16_3_mul(koi_f16_3 a, koi_f16_3 b);
KOI__INTRINSIC("($0 / $1)") koi_f16_3 koi_f16_3_div(koi_f16_3 a, koi_f16_3 b);
KOI__INTRINSIC("($0 * $1)") koi_f16_3 koi_f16_3_scale(koi_f16_3 a, koi_f16 k);
KOI__INTRINSIC("(-$0)") koi_f16_3 koi_f16_3_neg(koi_f16_3 a);
KOI__INTRINSIC("dot($0, $1)") koi_f16 koi_f16_3_dot(koi_f16_3 a, koi_f16_3 b);
KOI__INTRINSIC("min($0, $1)") koi_f16_3 koi_f16_3_min(koi_f16_3 a, koi_f16_3 b);
KOI__INTRINSIC("max($0, $1)") koi_f16_3 koi_f16_3_max(koi_f16_3 a, koi_f16_3 b);
KOI__INTRINSIC("clamp($0, $1, $2)") koi_f16_3 koi_f16_3_clamp(koi_f16_3 v, koi_f16_3 lo, koi_f16_3 hi);
KOI__INTRINSIC("abs($0)") koi_f16_3 koi_f16_3_abs(koi_f16_3 a);
KOI__INTRINSIC("length($0)") koi_f16 koi_f16_3_length(koi_f16_3 a);
KOI__INTRINSIC("normalize($0)") koi_f16_3 koi_f16_3_normalize(koi_f16_3 a);
KOI__INTRINSIC("mix($0, $1, $2)") koi_f16_3 koi_f16_3_lerp(koi_f16_3 a, koi_f16_3 b, koi_f16 t);
KOI__INTRINSIC("cross($0, $1)") koi_f16_3 koi_f16_3_cross(koi_f16_3 a, koi_f16_3 b);
#elif defined(KOI_SIMD_HALF)
static inline koi_f16_3 koi_f16_3_make(koi_f16 x, koi_f16 y, koi_f16 z) { koi_f16_3 r = {x, y, z}; return r; }
static inline koi_f16_3 koi_f16_3_splat(koi_f16 v) { koi_f16_3 r = {v, v, v}; return r; }
static inline koi_f16_3 koi_f16_3_add(koi_f16_3 a, koi_f16_3 b) { koi_f16_3 r; koi__sth(&r.x, koi__addh(koi__ldh(&a.x), koi__ldh(&b.x))); return r; }
static inline koi_f16_3 koi_f16_3_sub(koi_f16_3 a, koi_f16_3 b) { koi_f16_3 r; koi__sth(&r.x, koi__subh(koi__ldh(&a.x), koi__ldh(&b.x))); return r; }
static inline koi_f16_3 koi_f16_3_mul(koi_f16_3 a, koi_f16_3 b) { koi_f16_3 r; koi__sth(&r.x, koi__mulh(koi__ldh(&a.x), koi__ldh(&b.x))); return r; }
static inline koi_f16_3 koi_f16_3_div(koi_f16_3 a, koi_f16_3 b) { koi_f16_3 r; koi__sth(&r.x, koi__divh(koi__ldh(&a.x), koi__ldh(&b.x))); return r; }
static inline koi_f16_3 koi_f16_3_scale(koi_f16_3 a, koi_f16 k) { koi_f16_3 r; koi__sth(&r.x, koi__mulh(koi__ldh(&a.x), koi__splath(k))); return r; }
static inline koi_f16_3 koi_f16_3_neg(koi_f16_3 a) { koi_f16_3 r; koi__sth(&r.x, koi__negh(koi__ldh(&a.x))); return r; }
static inline koi_f16 koi_f16_3_dot(koi_f16_3 a, koi_f16_3 b) { return koi__sumh3(koi__mulh(koi__ldh(&a.x), koi__ldh(&b.x))); }
static inline koi_f16_3 koi_f16_3_min(koi_f16_3 a, koi_f16_3 b) { koi_f16_3 r; koi__sth(&r.x, koi__minh(koi__ldh(&a.x), koi__ldh(&b.x))); return r; }
static inline koi_f16_3 koi_f16_3_max(koi_f16_3 a, koi_f16_3 b) { koi_f16_3 r; koi__sth(&r.x, koi__maxh(koi__ldh(&a.x), koi__ldh(&b.x))); return r; }
static inline koi_f16_3 koi_f16_3_clamp(koi_f16_3 v, koi_f16_3 lo, koi_f16_3 hi) { koi__vh v_ = koi__ldh(&v.x), lo_ = koi__ldh(&lo.x), hi_ = koi__ldh(&hi.x); koi_f16_3 r; koi__sth(&r.x, koi__selh(koi__lth(v_, lo_), lo_, koi__selh(koi__gth(v_, hi_), hi_, v_))); return r; }
static inline koi_f16_3 koi_f16_3_abs(koi_f16_3 a) { koi_f16_3 r; koi__sth(&r.x, koi__absh(koi__ldh(&a.x))); return r; }
static inline koi_f16 koi_f16_3_length(koi_f16_3 a) { return (koi_f16)sqrtf((float)koi_f16_3_dot(a, a)); }
static inline koi_f16_3 koi_f16_3_normalize(koi_f16_3 a) { koi_f16 l = koi_f16_3_length(a); koi_f16_3 r; koi__sth(&r.x, koi__divh(koi__ldh(&a.x), koi__splath(l))); return r; }
static inline koi_f16_3 koi_f16_3_lerp(koi_f16_3 a, koi_f16_3 b, koi_f16 t) { koi_f16 u = (koi_f16)1.0f - t; koi_f16_3 r; koi__sth(&r.x, koi__addh(koi__mulh(koi__ldh(&a.x), koi__splath(u)), koi__mulh(koi__ldh(&b.x), koi__splath(t)))); return r; }
static inline koi_f16_3 koi_f16_3_cross(koi_f16_3 a, koi_f16_3 b) { koi__vh a_ = koi__ldh(&a.x), b_ = koi__ldh(&b.x); koi_f16_3 r; koi__sth(&r.x, koi__subh(koi__mulh(koi__yzxh(a_), koi__zxyh(b_)), koi__mulh(koi__zxyh(a_), koi__yzxh(b_)))); return r; }
#else
static inline koi_f16_3 koi_f16_3_make(koi_f16 x, koi_f16 y, koi_f16 z) { koi_f16_3 r = {x, y, z}; return r; }
static inline koi_f16_3 koi_f16_3_splat(koi_f16 v) { koi_f16_3 r = {v, v, v}; return r; }
static inline koi_f16_3 koi_f16_3_add(koi_f16_3 a, koi_f16_3 b) { koi_f16_3 r = {a.x + b.x, a.y + b.y, a.z + b.z}; return r; }
static inline koi_f16_3 koi_f16_3_sub(koi_f16_3 a, koi_f16_3 b) { koi_f16_3 r = {a.x - b.x, a.y - b.y, a.z - b.z}; return r; }
static inline koi_f16_3 koi_f16_3_mul(koi_f16_3 a, koi_f16_3 b) { koi_f16_3 r = {a.x * b.x, a.y * b.y, a.z * b.z}; return r; }
static inline koi_f16_3 koi_f16_3_div(koi_f16_3 a, koi_f16_3 b) { koi_f16_3 r = {a.x / b.x, a.y / b.y, a.z / b.z}; return r; }
static inline koi_f16_3 koi_f16_3_scale(koi_f16_3 a, koi_f16 k) { koi_f16_3 r = {a.x * k, a.y * k, a.z * k}; return r; }
static inline koi_f16_3 koi_f16_3_neg(koi_f16_3 a) { koi_f16_3 r = {-a.x, -a.y, -a.z}; return r; }
static inline koi_f16 koi_f16_3_dot(koi_f16_3 a, koi_f16_3 b) { return (koi_f16)((koi_f16)((koi_f16)(a.x * b.x) + (koi_f16)(a.y * b.y)) + (koi_f16)(a.z * b.z)); }
static inline koi_f16_3 koi_f16_3_min(koi_f16_3 a, koi_f16_3 b) { koi_f16_3 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z}; return r; }
static inline koi_f16_3 koi_f16_3_max(koi_f16_3 a, koi_f16_3 b) { koi_f16_3 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z}; return r; }
static inline koi_f16_3 koi_f16_3_clamp(koi_f16_3 v, koi_f16_3 lo, koi_f16_3 hi) { koi_f16_3 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z}; return r; }
static inline koi_f16_3 koi_f16_3_abs(koi_f16_3 a) { koi_f16_3 r = {(koi_f16)fabsf((float)a.x), (koi_f16)fabsf((float)a.y), (koi_f16)fabsf((float)a.z)}; return r; }
static inline koi_f16 koi_f16_3_length(koi_f16_3 a) { return (koi_f16)sqrtf((float)koi_f16_3_dot(a, a)); }
static inline koi_f16_3 koi_f16_3_normalize(koi_f16_3 a) { koi_f16 l = koi_f16_3_length(a); koi_f16_3 r = {a.x / l, a.y / l, a.z / l}; return r; }
static inline koi_f16_3 koi_f16_3_lerp(koi_f16_3 a, koi_f16_3 b, koi_f16 t) { koi_f16 u = (koi_f16)1.0f - t; koi_f16_3 r = {(koi_f16)((koi_f16)(a.x * u) + (koi_f16)(b.x * t)), (koi_f16)((koi_f16)(a.y * u) + (koi_f16)(b.y * t)), (koi_f16)((koi_f16)(a.z * u) + (koi_f16)(b.z * t))}; return r; }
static inline koi_f16_3 koi_f16_3_cross(koi_f16_3 a, koi_f16_3 b) { koi_f16_3 r = {(koi_f16)((koi_f16)(a.y * b.z) - (koi_f16)(a.z * b.y)), (koi_f16)((koi_f16)(a.z * b.x) - (koi_f16)(a.x * b.z)), (koi_f16)((koi_f16)(a.x * b.y) - (koi_f16)(a.y * b.x))}; return r; }
#endif
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("vec4<f16>($0, $1, $2, $3)") koi_f16_4 koi_f16_4_make(koi_f16 x, koi_f16 y, koi_f16 z, koi_f16 w);
KOI__INTRINSIC("vec4<f16>($0)") koi_f16_4 koi_f16_4_splat(koi_f16 v);
KOI__INTRINSIC("($0 + $1)") koi_f16_4 koi_f16_4_add(koi_f16_4 a, koi_f16_4 b);
KOI__INTRINSIC("($0 - $1)") koi_f16_4 koi_f16_4_sub(koi_f16_4 a, koi_f16_4 b);
KOI__INTRINSIC("($0 * $1)") koi_f16_4 koi_f16_4_mul(koi_f16_4 a, koi_f16_4 b);
KOI__INTRINSIC("($0 / $1)") koi_f16_4 koi_f16_4_div(koi_f16_4 a, koi_f16_4 b);
KOI__INTRINSIC("($0 * $1)") koi_f16_4 koi_f16_4_scale(koi_f16_4 a, koi_f16 k);
KOI__INTRINSIC("(-$0)") koi_f16_4 koi_f16_4_neg(koi_f16_4 a);
KOI__INTRINSIC("dot($0, $1)") koi_f16 koi_f16_4_dot(koi_f16_4 a, koi_f16_4 b);
KOI__INTRINSIC("min($0, $1)") koi_f16_4 koi_f16_4_min(koi_f16_4 a, koi_f16_4 b);
KOI__INTRINSIC("max($0, $1)") koi_f16_4 koi_f16_4_max(koi_f16_4 a, koi_f16_4 b);
KOI__INTRINSIC("clamp($0, $1, $2)") koi_f16_4 koi_f16_4_clamp(koi_f16_4 v, koi_f16_4 lo, koi_f16_4 hi);
KOI__INTRINSIC("abs($0)") koi_f16_4 koi_f16_4_abs(koi_f16_4 a);
KOI__INTRINSIC("length($0)") koi_f16 koi_f16_4_length(koi_f16_4 a);
KOI__INTRINSIC("normalize($0)") koi_f16_4 koi_f16_4_normalize(koi_f16_4 a);
KOI__INTRINSIC("mix($0, $1, $2)") koi_f16_4 koi_f16_4_lerp(koi_f16_4 a, koi_f16_4 b, koi_f16 t);
#elif defined(KOI_SIMD_HALF)
static inline koi_f16_4 koi_f16_4_make(koi_f16 x, koi_f16 y, koi_f16 z, koi_f16 w) { koi_f16_4 r = {x, y, z, w}; return r; }
static inline koi_f16_4 koi_f16_4_splat(koi_f16 v) { koi_f16_4 r = {v, v, v, v}; return r; }
static inline koi_f16_4 koi_f16_4_add(koi_f16_4 a, koi_f16_4 b) { koi_f16_4 r; koi__sth(&r.x, koi__addh(koi__ldh(&a.x), koi__ldh(&b.x))); return r; }
static inline koi_f16_4 koi_f16_4_sub(koi_f16_4 a, koi_f16_4 b) { koi_f16_4 r; koi__sth(&r.x, koi__subh(koi__ldh(&a.x), koi__ldh(&b.x))); return r; }
static inline koi_f16_4 koi_f16_4_mul(koi_f16_4 a, koi_f16_4 b) { koi_f16_4 r; koi__sth(&r.x, koi__mulh(koi__ldh(&a.x), koi__ldh(&b.x))); return r; }
static inline koi_f16_4 koi_f16_4_div(koi_f16_4 a, koi_f16_4 b) { koi_f16_4 r; koi__sth(&r.x, koi__divh(koi__ldh(&a.x), koi__ldh(&b.x))); return r; }
static inline koi_f16_4 koi_f16_4_scale(koi_f16_4 a, koi_f16 k) { koi_f16_4 r; koi__sth(&r.x, koi__mulh(koi__ldh(&a.x), koi__splath(k))); return r; }
static inline koi_f16_4 koi_f16_4_neg(koi_f16_4 a) { koi_f16_4 r; koi__sth(&r.x, koi__negh(koi__ldh(&a.x))); return r; }
static inline koi_f16 koi_f16_4_dot(koi_f16_4 a, koi_f16_4 b) { return koi__sumh4(koi__mulh(koi__ldh(&a.x), koi__ldh(&b.x))); }
static inline koi_f16_4 koi_f16_4_min(koi_f16_4 a, koi_f16_4 b) { koi_f16_4 r; koi__sth(&r.x, koi__minh(koi__ldh(&a.x), koi__ldh(&b.x))); return r; }
static inline koi_f16_4 koi_f16_4_max(koi_f16_4 a, koi_f16_4 b) { koi_f16_4 r; koi__sth(&r.x, koi__maxh(koi__ldh(&a.x), koi__ldh(&b.x))); return r; }
static inline koi_f16_4 koi_f16_4_clamp(koi_f16_4 v, koi_f16_4 lo, koi_f16_4 hi) { koi__vh v_ = koi__ldh(&v.x), lo_ = koi__ldh(&lo.x), hi_ = koi__ldh(&hi.x); koi_f16_4 r; koi__sth(&r.x, koi__selh(koi__lth(v_, lo_), lo_, koi__selh(koi__gth(v_, hi_), hi_, v_))); return r; }
static inline koi_f16_4 koi_f16_4_abs(koi_f16_4 a) { koi_f16_4 r; koi__sth(&r.x, koi__absh(koi__ldh(&a.x))); return r; }
static inline koi_f16 koi_f16_4_length(koi_f16_4 a) { return (koi_f16)sqrtf((float)koi_f16_4_dot(a, a)); }
static inline koi_f16_4 koi_f16_4_normalize(koi_f16_4 a) { koi_f16 l = koi_f16_4_length(a); koi_f16_4 r; koi__sth(&r.x, koi__divh(koi__ldh(&a.x), koi__splath(l))); return r; }
static inline koi_f16_4 koi_f16_4_lerp(koi_f16_4 a, koi_f16_4 b, koi_f16 t) { koi_f16 u = (koi_f16)1.0f - t; koi_f16_4 r; koi__sth(&r.x, koi__addh(koi__mulh(koi__ldh(&a.x), koi__splath(u)), koi__mulh(koi__ldh(&b.x), koi__splath(t)))); return r; }
#else
static inline koi_f16_4 koi_f16_4_make(koi_f16 x, koi_f16 y, koi_f16 z, koi_f16 w) { koi_f16_4 r = {x, y, z, w}; return r; }
static inline koi_f16_4 koi_f16_4_splat(koi_f16 v) { koi_f16_4 r = {v, v, v, v}; return r; }
static inline koi_f16_4 koi_f16_4_add(koi_f16_4 a, koi_f16_4 b) { koi_f16_4 r = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; return r; }
static inline koi_f16_4 koi_f16_4_sub(koi_f16_4 a, koi_f16_4 b) { koi_f16_4 r = {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; return r; }
static inline koi_f16_4 koi_f16_4_mul(koi_f16_4 a, koi_f16_4 b) { koi_f16_4 r = {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; return r; }
static inline koi_f16_4 koi_f16_4_div(koi_f16_4 a, koi_f16_4 b) { koi_f16_4 r = {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; return r; }
static inline koi_f16_4 koi_f16_4_scale(koi_f16_4 a, koi_f16 k) { koi_f16_4 r = {a.x * k, a.y * k, a.z * k, a.w * k}; return r; }
static inline koi_f16_4 koi_f16_4_neg(koi_f16_4 a) { koi_f16_4 r = {-a.x, -a.y, -a.z, -a.w}; return r; }
static inline koi_f16 koi_f16_4_dot(koi_f16_4 a, koi_f16_4 b) { return (koi_f16)((koi_f16)((koi_f16)((koi_f16)(a.x * b.x) + (koi_f16)(a.y * b.y)) + (koi_f16)(a.z * b.z)) + (koi_f16)(a.w * b.w)); }
static inline koi_f16_4 koi_f16_4_min(koi_f16_4 a, koi_f16_4 b) { koi_f16_4 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z, a.w < b.w ? a.w : b.w}; return r; }
static inline koi_f16_4 koi_f16_4_max(koi_f16_4 a, koi_f16_4 b) { koi_f16_4 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w}; return r; }
static inline koi_f16_4 koi_f16_4_clamp(koi_f16_4 v, koi_f16_4 lo, koi_f16_4 hi) { koi_f16_4 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z, v.w < lo.w ? lo.w : v.w > hi.w ? hi.w : v.w}; return r; }
static inline koi_f16_4 koi_f16_4_abs(koi_f16_4 a) { koi_f16_4 r = {(koi_f16)fabsf((float)a.x), (koi_f16)fabsf((float)a.y), (koi_f16)fabsf((float)a.z), (koi_f16)fabsf((float)a.w)}; return r; }
static inline koi_f16 koi_f16_4_length(koi_f16_4 a) { return (koi_f16)sqrtf((float)koi_f16_4_dot(a, a)); }
static inline koi_f16_4 koi_f16_4_normalize(koi_f16_4 a) { koi_f16 l = koi_f16_4_length(a); koi_f16_4 r = {a.x / l, a.y / l, a.z / l, a.w / l}; return r; }
static inline koi_f16_4 koi_f16_4_lerp(koi_f16_4 a, koi_f16_4 b, koi_f16 t) { koi_f16 u = (koi_f16)1.0f - t; koi_f16_4 r = {(koi_f16)((koi_f16)(a.x * u) + (koi_f16)(b.x * t)), (koi_f16)((koi_f16)(a.y * u) + (koi_f16)(b.y * t)), (koi_f16)((koi_f16)(a.z * u) + (koi_f16)(b.z * t)), (koi_f16)((koi_f16)(a.w * u) + (koi_f16)(b.w * t))}; return r; }
#endif
#endif

/* ------------------------------------------------------------- packed types */
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("((($0 & 0xffu) << 0u) | (($1 & 0xffu) << 8u) | (($2 & 0xffu) << 16u) | (($3 & 0xffu) << 24u))") koi_u8_4 koi_u8_4_make(unsigned x, unsigned y, unsigned z, unsigned w);
KOI__INTRINSIC("((($0.x & 0xffu) << 0u) | (($0.y & 0xffu) << 8u) | (($0.z & 0xffu) << 16u) | (($0.w & 0xffu) << 24u))") koi_u8_4 koi_u8_4_pack(koi_u32_4 v);
KOI__INTRINSIC("vec4<u32>(extractBits($0, 0u, 8u), extractBits($0, 8u, 8u), extractBits($0, 16u, 8u), extractBits($0, 24u, 8u))") koi_u32_4 koi_u8_4_unpack(koi_u8_4 p);
#else
static inline koi_u8_4 koi_u8_4_make(unsigned x, unsigned y, unsigned z, unsigned w) { koi_u8_4 r = {(unsigned char)x, (unsigned char)y, (unsigned char)z, (unsigned char)w}; return r; }
static inline koi_u8_4 koi_u8_4_pack(koi_u32_4 v) { koi_u8_4 r = {(unsigned char)v.x, (unsigned char)v.y, (unsigned char)v.z, (unsigned char)v.w}; return r; }
static inline koi_u32_4 koi_u8_4_unpack(koi_u8_4 p) { koi_u32_4 r = {p.x, p.y, p.z, p.w}; return r; }
#endif
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("(((bitcast<u32>($0) & 0xffu) << 0u) | ((bitcast<u32>($1) & 0xffu) << 8u) | ((bitcast<u32>($2) & 0xffu) << 16u) | ((bitcast<u32>($3) & 0xffu) << 24u))") koi_i8_4 koi_i8_4_make(int x, int y, int z, int w);
KOI__INTRINSIC("(((bitcast<u32>($0.x) & 0xffu) << 0u) | ((bitcast<u32>($0.y) & 0xffu) << 8u) | ((bitcast<u32>($0.z) & 0xffu) << 16u) | ((bitcast<u32>($0.w) & 0xffu) << 24u))") koi_i8_4 koi_i8_4_pack(koi_i32_4 v);
KOI__INTRINSIC("vec4<i32>(extractBits(bitcast<i32>($0), 0u, 8u), extractBits(bitcast<i32>($0), 8u, 8u), extractBits(bitcast<i32>($0), 16u, 8u), extractBits(bitcast<i32>($0), 24u, 8u))") koi_i32_4 koi_i8_4_unpack(koi_i8_4 p);
#else
static inline koi_i8_4 koi_i8_4_make(int x, int y, int z, int w) { koi_i8_4 r = {(signed char)x, (signed char)y, (signed char)z, (signed char)w}; return r; }
static inline koi_i8_4 koi_i8_4_pack(koi_i32_4 v) { koi_i8_4 r = {(signed char)v.x, (signed char)v.y, (signed char)v.z, (signed char)v.w}; return r; }
static inline koi_i32_4 koi_i8_4_unpack(koi_i8_4 p) { koi_i32_4 r = {p.x, p.y, p.z, p.w}; return r; }
#endif
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("((($0 & 0xffffu) << 0u) | (($1 & 0xffffu) << 16u))") koi_u16_2 koi_u16_2_make(unsigned x, unsigned y);
KOI__INTRINSIC("((($0.x & 0xffffu) << 0u) | (($0.y & 0xffffu) << 16u))") koi_u16_2 koi_u16_2_pack(koi_u32_2 v);
KOI__INTRINSIC("vec2<u32>(extractBits($0, 0u, 16u), extractBits($0, 16u, 16u))") koi_u32_2 koi_u16_2_unpack(koi_u16_2 p);
#else
static inline koi_u16_2 koi_u16_2_make(unsigned x, unsigned y) { koi_u16_2 r = {(unsigned short)x, (unsigned short)y}; return r; }
static inline koi_u16_2 koi_u16_2_pack(koi_u32_2 v) { koi_u16_2 r = {(unsigned short)v.x, (unsigned short)v.y}; return r; }
static inline koi_u32_2 koi_u16_2_unpack(koi_u16_2 p) { koi_u32_2 r = {p.x, p.y}; return r; }
#endif
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("(((bitcast<u32>($0) & 0xffffu) << 0u) | ((bitcast<u32>($1) & 0xffffu) << 16u))") koi_i16_2 koi_i16_2_make(int x, int y);
KOI__INTRINSIC("(((bitcast<u32>($0.x) & 0xffffu) << 0u) | ((bitcast<u32>($0.y) & 0xffffu) << 16u))") koi_i16_2 koi_i16_2_pack(koi_i32_2 v);
KOI__INTRINSIC("vec2<i32>(extractBits(bitcast<i32>($0), 0u, 16u), extractBits(bitcast<i32>($0), 16u, 16u))") koi_i32_2 koi_i16_2_unpack(koi_i16_2 p);
#else
static inline koi_i16_2 koi_i16_2_make(int x, int y) { koi_i16_2 r = {(short)x, (short)y}; return r; }
static inline koi_i16_2 koi_i16_2_pack(koi_i32_2 v) { koi_i16_2 r = {(short)v.x, (short)v.y}; return r; }
static inline koi_i32_2 koi_i16_2_unpack(koi_i16_2 p) { koi_i32_2 r = {p.x, p.y}; return r; }
#endif

/* ------------------------------------------------------------- matrices */
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("mat2x2<f32>($0, $1)") koi_f32_2x2 koi_f32_2x2_make(koi_f32_2 c0, koi_f32_2 c1);
KOI__INTRINSIC("mat2x2<f32>(1.0f, 0.0f, 0.0f, 1.0f)") koi_f32_2x2 koi_f32_2x2_identity(void);
KOI__INTRINSIC("($0 * $1)") koi_f32_2 koi_f32_2x2_mul_f32_2(koi_f32_2x2 m, koi_f32_2 v);
KOI__INTRINSIC("($0 * $1)") koi_f32_2x2 koi_f32_2x2_mul(koi_f32_2x2 a, koi_f32_2x2 b);
KOI__INTRINSIC("transpose($0)") koi_f32_2x2 koi_f32_2x2_transpose(koi_f32_2x2 m);
#elif defined(KOI_SIMD)
static inline koi_f32_2x2 koi_f32_2x2_make(koi_f32_2 c0, koi_f32_2 c1) { koi_f32_2x2 m = {{c0, c1}}; return m; }
static inline koi_f32_2x2 koi_f32_2x2_identity(void) { koi_f32_2x2 m = {{{1.0f, 0.0f}, {0.0f, 1.0f}}}; return m; }
static inline koi_f32_2 koi_f32_2x2_mul_f32_2(koi_f32_2x2 m, koi_f32_2 v) { koi__vf r_ = koi__mulf(koi__ldf2(&m.c[0].x), koi__splatf(v.x)); r_ = koi__addf(r_, koi__mulf(koi__ldf2(&m.c[1].x), koi__splatf(v.y))); koi_f32_2 r; koi__stf2(&r.x, r_); return r; }
static inline koi_f32_2x2 koi_f32_2x2_mul(koi_f32_2x2 a, koi_f32_2x2 b) { koi_f32_2x2 r; r.c[0] = koi_f32_2x2_mul_f32_2(a, b.c[0]); r.c[1] = koi_f32_2x2_mul_f32_2(a, b.c[1]); return r; }
static inline koi_f32_2x2 koi_f32_2x2_transpose(koi_f32_2x2 m) { koi_f32_2x2 r; koi__stfu(&r.c[0].x, koi__tr2(koi__ldfu(&m.c[0].x))); return r; }
#else
static inline koi_f32_2x2 koi_f32_2x2_make(koi_f32_2 c0, koi_f32_2 c1) { koi_f32_2x2 m = {{c0, c1}}; return m; }
static inline koi_f32_2x2 koi_f32_2x2_identity(void) { koi_f32_2x2 m = {{{1.0f, 0.0f}, {0.0f, 1.0f}}}; return m; }
static inline koi_f32_2 koi_f32_2x2_mul_f32_2(koi_f32_2x2 m, koi_f32_2 v) { koi_f32_2 r = {m.c[0].x * v.x + m.c[1].x * v.y, m.c[0].y * v.x + m.c[1].y * v.y}; return r; }
static inline koi_f32_2x2 koi_f32_2x2_mul(koi_f32_2x2 a, koi_f32_2x2 b) { koi_f32_2x2 r; r.c[0] = koi_f32_2x2_mul_f32_2(a, b.c[0]); r.c[1] = koi_f32_2x2_mul_f32_2(a, b.c[1]); return r; }
static inline koi_f32_2x2 koi_f32_2x2_transpose(koi_f32_2x2 m) { koi_f32_2x2 r = {{{m.c[0].x, m.c[1].x}, {m.c[0].y, m.c[1].y}}}; return r; }
#endif
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("mat3x3<f32>($0, $1, $2)") koi_f32_3x3 koi_f32_3x3_make(koi_f32_3 c0, koi_f32_3 c1, koi_f32_3 c2);
KOI__INTRINSIC("mat3x3<f32>(1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f)") koi_f32_3x3 koi_f32_3x3_identity(void);
KOI__INTRINSIC("($0 * $1)") koi_f32_3 koi_f32_3x3_mul_f32_3(koi_f32_3x3 m, koi_f32_3 v);
KOI__INTRINSIC("($0 * $1)") koi_f32_3x3 koi_f32_3x3_mul(koi_f32_3x3 a, koi_f32_3x3 b);
KOI__INTRINSIC("transpose($0)") koi_f32_3x3 koi_f32_3x3_transpose(koi_f32_3x3 m);
#elif defined(KOI_SIMD)
static inline koi_f32_3x3 koi_f32_3x3_make(koi_f32_3 c0, koi_f32_3 c1, koi_f32_3 c2) { koi_f32_3x3 m = {{c0, c1, c2}}; return m; }
static inline koi_f32_3x3 koi_f32_3x3_identity(void) { koi_f32_3x3 m = {{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}}}; return m; }
static inline koi_f32_3 koi_f32_3x3_mul_f32_3(koi_f32_3x3 m, koi_f32_3 v) { koi__vf r_ = koi__mulf(koi__ldf(&m.c[0].x), koi__splatf(v.x)); r_ = koi__addf(r_, koi__mulf(koi__ldf(&m.c[1].x), koi__splatf(v.y))); r_ = koi__addf(r_, koi__mulf(koi__ldf(&m.c[2].x), koi__splatf(v.z))); koi_f32_3 r; koi__stf(&r.x, r_); return r; }
static inline koi_f32_3x3 koi_f32_3x3_mul(koi_f32_3x3 a, koi_f32_3x3 b) { koi_f32_3x3 r; r.c[0] = koi_f32_3x3_mul_f32_3(a, b.c[0]); r.c[1] = koi_f32_3x3_mul_f32_3(a, b.c[1]); r.c[2] = koi_f32_3x3_mul_f32_3(a, b.c[2]); return r; }
static inline koi_f32_3x3 koi_f32_3x3_transpose(koi_f32_3x3 m) { koi__vf c0 = koi__ldf(&m.c[0].x), c1 = koi__ldf(&m.c[1].x), c2 = koi__ldf(&m.c[2].x), c3 = koi__splatf(0.0f); koi__tr4(&c0, &c1, &c2, &c3); koi_f32_3x3 r; koi__stf(&r.c[0].x, c0); koi__stf(&r.c[1].x, c1); koi__stf(&r.c[2].x, c2); return r; }
#else
static inline koi_f32_3x3 koi_f32_3x3_make(koi_f32_3 c0, koi_f32_3 c1, koi_f32_3 c2) { koi_f32_3x3 m = {{c0, c1, c2}}; return m; }
static inline koi_f32_3x3 koi_f32_3x3_identity(void) { koi_f32_3x3 m = {{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}}}; return m; }
static inline koi_f32_3 koi_f32_3x3_mul_f32_3(koi_f32_3x3 m, koi_f32_3 v) { koi_f32_3 r = {m.c[0].x * v.x + m.c[1].x * v.y + m.c[2].x * v.z, m.c[0].y * v.x + m.c[1].y * v.y + m.c[2].y * v.z, m.c[0].z * v.x + m.c[1].z * v.y + m.c[2].z * v.z}; return r; }
static inline koi_f32_3x3 koi_f32_3x3_mul(koi_f32_3x3 a, koi_f32_3x3 b) { koi_f32_3x3 r; r.c[0] = koi_f32_3x3_mul_f32_3(a, b.c[0]); r.c[1] = koi_f32_3x3_mul_f32_3(a, b.c[1]); r.c[2] = koi_f32_3x3_mul_f32_3(a, b.c[2]); return r; }
static inline koi_f32_3x3 koi_f32_3x3_transpose(koi_f32_3x3 m) { koi_f32_3x3 r = {{{m.c[0].x, m.c[1].x, m.c[2].x}, {m.c[0].y, m.c[1].y, m.c[2].y}, {m.c[0].z, m.c[1].z, m.c[2].z}}}; return r; }
#endif
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("mat4x4<f32>($0, $1, $2, $3)") koi_f32_4x4 koi_f32_4x4_make(koi_f32_4 c0, koi_f32_4 c1, koi_f32_4 c2, koi_f32_4 c3);
KOI__INTRINSIC("mat4x4<f32>(1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f)") koi_f32_4x4 koi_f32_4x4_identity(void);
KOI__INTRINSIC("($0 * $1)") koi_f32_4 koi_f32_4x4_mul_f32_4(koi_f32_4x4 m, koi_f32_4 v);
KOI__INTRINSIC("($0 * $1)") koi_f32_4x4 koi_f32_4x4_mul(koi_f32_4x4 a, koi_f32_4x4 b);
KOI__INTRINSIC("transpose($0)") koi_f32_4x4 koi_f32_4x4_transpose(koi_f32_4x4 m);
#elif defined(KOI_SIMD)
static inline koi_f32_4x4 koi_f32_4x4_make(koi_f32_4 c0, koi_f32_4 c1, koi_f32_4 c2, koi_f32_4 c3) { koi_f32_4x4 m = {{c0, c1, c2, c3}}; return m; }
static inline koi_f32_4x4 koi_f32_4x4_identity(void) { koi_f32_4x4 m = {{{1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}}}; return m; }
static inline koi_f32_4 koi_f32_4x4_mul_f32_4(koi_f32_4x4 m, koi_f32_4 v) { koi__vf r_ = koi__mulf(koi__ldf(&m.c[0].x), koi__splatf(v.x)); r_ = koi__addf(r_, koi__mulf(koi__ldf(&m.c[1].x), koi__splatf(v.y))); r_ = koi__addf(r_, koi__mulf(koi__ldf(&m.c[2].x), koi__splatf(v.z))); r_ = koi__addf(r_, koi__mulf(koi__ldf(&m.c[3].x), koi__splatf(v.w))); koi_f32_4 r; koi__stf(&r.x, r_); return r; }
static inline koi_f32_4x4 koi_f32_4x4_mul(koi_f32_4x4 a, koi_f32_4x4 b) { koi_f32_4x4 r; r.c[0] = koi_f32_4x4_mul_f32_4(a, b.c[0]); r.c[1] = koi_f32_4x4_mul_f32_4(a, b.c[1]); r.c[2] = koi_f32_4x4_mul_f32_4(a, b.c[2]); r.c[3] = koi_f32_4x4_mul_f32_4(a, b.c[3]); return r; }
static inline koi_f32_4x4 koi_f32_4x4_transpose(koi_f32_4x4 m) { koi__vf c0 = koi__ldf(&m.c[0].x), c1 = koi__ldf(&m.c[1].x), c2 = koi__ldf(&m.c[2].x), c3 = koi__ldf(&m.c[3].x); koi__tr4(&c0, &c1, &c2, &c3); koi_f32_4x4 r; koi__stf(&r.c[0].x, c0); koi__stf(&r.c[1].x, c1); koi__stf(&r.c[2].x, c2); koi__stf(&r.c[3].x, c3); return r; }
#else
static inline koi_f32_4x4 koi_f32_4x4_make(koi_f32_4 c0, koi_f32_4 c1, koi_f32_4 c2, koi_f32_4 c3) { koi_f32_4x4 m = {{c0, c1, c2, c3}}; return m; }
static inline koi_f32_4x4 koi_f32_4x4_identity(void) { koi_f32_4x4 m = {{{1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}}}; return m; }
static inline koi_f32_4 koi_f32_4x4_mul_f32_4(koi_f32_4x4 m, koi_f32_4 v) { koi_f32_4 r = {m.c[0].x * v.x + m.c[1].x * v.y + m.c[2].x * v.z + m.c[3].x * v.w, m.c[0].y * v.x + m.c[1].y * v.y + m.c[2].y * v.z + m.c[3].y * v.w, m.c[0].z * v.x + m.c[1].z * v.y + m.c[2].z * v.z + m.c[3].z * v.w, m.c[0].w * v.x + m.c[1].w * v.y + m.c[2].w * v.z + m.c[3].w * v.w}; return r; }
static inline koi_f32_4x4 koi_f32_4x4_mul(koi_f32_4x4 a, koi_f32_4x4 b) { koi_f32_4x4 r; r.c[0] = koi_f32_4x4_mul_f32_4(a, b.c[0]); r.c[1] = koi_f32_4x4_mul_f32_4(a, b.c[1]); r.c[2] = koi_f32_4x4_mul_f32_4(a, b.c[2]); r.c[3] = koi_f32_4x4_mul_f32_4(a, b.c[3]); return r; }
static inline koi_f32_4x4 koi_f32_4x4_transpose(koi_f32_4x4 m) { koi_f32_4x4 r = {{{m.c[0].x, m.c[1].x, m.c[2].x, m.c[3].x}, {m.c[0].y, m.c[1].y, m.c[2].y, m.c[3].y}, {m.c[0].z, m.c[1].z, m.c[2].z, m.c[3].z}, {m.c[0].w, m.c[1].w, m.c[2].w, m.c[3].w}}}; return r; }
#endif

/* ------------------------------------------------------------- generic forms */
#if defined(KOI_HAVE_FLOAT16)
#  define KOI__GH(op, n) , koi_f16_##n: koi_f16_##n##_##op
#else
#  define KOI__GH(op, n)
#endif
#define koi_add(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), koi_f32_2: koi_f32_2_add, koi_f32_3: koi_f32_3_add, koi_f32_4: koi_f32_4_add, koi_i32_2: koi_i32_2_add, koi_i32_3: koi_i32_3_add, koi_i32_4: koi_i32_4_add, koi_u32_2: koi_u32_2_add, koi_u32_3: koi_u32_3_add, koi_u32_4: koi_u32_4_add KOI__GH(add, 2) KOI__GH(add, 3) KOI__GH(add, 4))(__VA_ARGS__)
#define koi_sub(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), koi_f32_2: koi_f32_2_sub, koi_f32_3: koi_f32_3_sub, koi_f32_4: koi_f32_4_sub, koi_i32_2: koi_i32_2_sub, koi_i32_3: koi_i32_3_sub, koi_i32_4: koi_i32_4_sub, koi_u32_2: koi_u32_2_sub, koi_u32_3: koi_u32_3_sub, koi_u32_4: koi_u32_4_sub KOI__GH(sub, 2) KOI__GH(sub, 3) KOI__GH(sub, 4))(__VA_ARGS__)
#define koi_div(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), koi_f32_2: koi_f32_2_div, koi_f32_3: koi_f32_3_div, koi_f32_4: koi_f32_4_div, koi_i32_2: koi_i32_2_div, koi_i32_3: koi_i32_3_div, koi_i32_4: koi_i32_4_div, koi_u32_2: koi_u32_2_div, koi_u32_3: koi_u32_3_div, koi_u32_4: koi_u32_4_div KOI__GH(div, 2) KOI__GH(div, 3) KOI__GH(div, 4))(__VA_ARGS__)
#define koi_scale(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), koi_f32_2: koi_f32_2_scale, koi_f32_3: koi_f32_3_scale, koi_f32_4: koi_f32_4_scale, koi_i32_2: koi_i32_2_scale, koi_i32_3: koi_i32_3_scale, koi_i32_4: koi_i32_4_scale, koi_u32_2: koi_u32_2_scale, koi_u32_3: koi_u32_3_scale, koi_u32_4: koi_u32_4_scale KOI__GH(scale, 2) KOI__GH(scale, 3) KOI__GH(scale, 4))(__VA_ARGS__)
#define koi_dot(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), koi_f32_2: koi_f32_2_dot, koi_f32_3: koi_f32_3_dot, koi_f32_4: koi_f32_4_dot, koi_i32_2: koi_i32_2_dot, koi_i32_3: koi_i32_3_dot, koi_i32_4: koi_i32_4_dot, koi_u32_2: koi_u32_2_dot, koi_u32_3: koi_u32_3_dot, koi_u32_4: koi_u32_4_dot KOI__GH(dot, 2) KOI__GH(dot, 3) KOI__GH(dot, 4))(__VA_ARGS__)
#define koi_min(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), koi_f32_2: koi_f32_2_min, koi_f32_3: koi_f32_3_min, koi_f32_4: koi_f32_4_min, koi_i32_2: koi_i32_2_min, koi_i32_3: koi_i32_3_min, koi_i32_4: koi_i32_4_min, koi_u32_2: koi_u32_2_min, koi_u32_3: koi_u32_3_min, koi_u32_4: koi_u32_4_min KOI__GH(min, 2) KOI__GH(min, 3) KOI__GH(min, 4))(__VA_ARGS__)
#define koi_max(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), koi_f32_2: koi_f32_2_max, koi_f32_3: koi_f32_3_max, koi_f32_4: koi_f32_4_max, koi_i32_2: koi_i32_2_max, koi_i32_3: koi_i32_3_max, koi_i32_4: koi_i32_4_max, koi_u32_2: koi_u32_2_max, koi_u32_3: koi_u32_3_max, koi_u32_4: koi_u32_4_max KOI__GH(max, 2) KOI__GH(max, 3) KOI__GH(max, 4))(__VA_ARGS__)
#define koi_clamp(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), koi_f32_2: koi_f32_2_clamp, koi_f32_3: koi_f32_3_clamp, koi_f32_4: koi_f32_4_clamp, koi_i32_2: koi_i32_2_clamp, koi_i32_3: koi_i32_3_clamp, koi_i32_4: koi_i32_4_clamp, koi_u32_2: koi_u32_2_clamp, koi_u32_3: koi_u32_3_clamp, koi_u32_4: koi_u32_4_clamp KOI__GH(clamp, 2) KOI__GH(clamp, 3) KOI__GH(clamp, 4))(__VA_ARGS__)
#define koi_neg(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), koi_f32_2: koi_f32_2_neg, koi_f32_3: koi_f32_3_neg, koi_f32_4: koi_f32_4_neg, koi_i32_2: koi_i32_2_neg, koi_i32_3: koi_i32_3_neg, koi_i32_4: koi_i32_4_neg KOI__GH(neg, 2) KOI__GH(neg, 3) KOI__GH(neg, 4))(__VA_ARGS__)
#define koi_abs(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), koi_f32_2: koi_f32_2_abs, koi_f32_3: koi_f32_3_abs, koi_f32_4: koi_f32_4_abs, koi_i32_2: koi_i32_2_abs, koi_i32_3: koi_i32_3_abs, koi_i32_4: koi_i32_4_abs KOI__GH(abs, 2) KOI__GH(abs, 3) KOI__GH(abs, 4))(__VA_ARGS__)
#define koi_length(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), koi_f32_2: koi_f32_2_length, koi_f32_3: koi_f32_3_length, koi_f32_4: koi_f32_4_length KOI__GH(length, 2) KOI__GH(length, 3) KOI__GH(length, 4))(__VA_ARGS__)
#define koi_normalize(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), koi_f32_2: koi_f32_2_normalize, koi_f32_3: koi_f32_3_normalize, koi_f32_4: koi_f32_4_normalize KOI__GH(normalize, 2) KOI__GH(normalize, 3) KOI__GH(normalize, 4))(__VA_ARGS__)
#define koi_lerp(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), koi_f32_2: koi_f32_2_lerp, koi_f32_3: koi_f32_3_lerp, koi_f32_4: koi_f32_4_lerp KOI__GH(lerp, 2) KOI__GH(lerp, 3) KOI__GH(lerp, 4))(__VA_ARGS__)
#define koi_cross(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), koi_f32_3: koi_f32_3_cross KOI__GH(cross, 3))(__VA_ARGS__)
#define koi_mul(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), koi_f32_2: koi_f32_2_mul, koi_f32_3: koi_f32_3_mul, koi_f32_4: koi_f32_4_mul, koi_i32_2: koi_i32_2_mul, koi_i32_3: koi_i32_3_mul, koi_i32_4: koi_i32_4_mul, koi_u32_2: koi_u32_2_mul, koi_u32_3: koi_u32_3_mul, koi_u32_4: koi_u32_4_mul KOI__GH(mul, 2) KOI__GH(mul, 3) KOI__GH(mul, 4), koi_f32_2x2: _Generic(KOI__SECOND(__VA_ARGS__, 0, 0), koi_f32_2: koi_f32_2x2_mul_f32_2, default: koi_f32_2x2_mul), koi_f32_3x3: _Generic(KOI__SECOND(__VA_ARGS__, 0, 0), koi_f32_3: koi_f32_3x3_mul_f32_3, default: koi_f32_3x3_mul), koi_f32_4x4: _Generic(KOI__SECOND(__VA_ARGS__, 0, 0), koi_f32_4: koi_f32_4x4_mul_f32_4, default: koi_f32_4x4_mul))(__VA_ARGS__)
#define koi_transpose(m) _Generic((m), koi_f32_2x2: koi_f32_2x2_transpose, koi_f32_3x3: koi_f32_3x3_transpose, koi_f32_4x4: koi_f32_4x4_transpose)(m)
#define KOI__FIRST(a, ...) (a)
#define KOI__SECOND(a, b, ...) (b)
/* ---- END GENERATED vec ---- */

/* ---- BEGIN GENERATED graphics: tools/gen-graphics.py writes this region; do not edit ---- */
/*
 * Textures, samplers, derivatives and vertex formats.
 *
 * Texture and sampler parameters
 *   Device code reads textures through texture and sampler parameters of
 *   kernels and shaders (and of device functions they call), which the
 *   host passes as WebGPU's own WGPUTextureView and WGPUSampler. They
 *   cannot be stored, copied into variables or have their address taken.
 *   A parameter's WGSL type comes from an attribute on a raw WebGPU type:
 *
 *     koi_texture_type(dim, sample) WGPUTextureView t
 *         dim: 1d, 2d, 2d_array, cube, cube_array, 3d or 2d_ms;
 *         sample: f32, i32, u32 or depth (WGSL texture_*<f32>,
 *         texture_depth_*, ...)
 *     koi_storage_texture_type(dim, format[, access]) WGPUTextureView t
 *         dim: 1d, 2d, 2d_array or 3d; format: a storage texel format such
 *         as rgba8unorm; access: read, write or read_write, inferred from
 *         the uses (_load, _store) when left out
 *     koi_sampler_type(filtering | nonfiltering | comparison) WGPUSampler s
 *         a WGPUSampler without the attribute is a filtering sampler
 *
 *   or from one of the shorthands below, each the raw type with the
 *   matching attribute (one function can mix both spellings):
 *
 *   koi_texture1d, koi_texture2d, koi_texture2d_array, koi_texture3d,
 *   koi_texture_cube, koi_texture_cube_array, koi_texture2d_ms
 *       float textures (texture_*<f32>); koi_itexture2d etc. are int
 *       textures and koi_utexture2d etc. unsigned ones (load only)
 *   koi_depth_texture2d, _2d_array, _cube, _cube_array, _2d_ms
 *       depth textures
 *   koi_storage_texture1d, _2d, _2d_array, _3d (and koi_istorage_...,
 *   koi_ustorage_...)
 *       storage textures. The parameter names its texel format:
 *         __texture_format__(rgba8unorm) koi_storage_texture2d out
 *       Read or write access is inferred from the use (_load, _store).
 *   koi_sampler, koi_sampler_nonfiltering, koi_sampler_comparison
 *
 *   A float texture binds as filterable when it is sampled with a filtering
 *   sampler, and as unfilterable float (which also takes formats such as
 *   r32float) when it is only loaded or sampled with a non-filtering one. A
 *   sampler used with a depth texture binds as non-filtering. In a
 *   koiw_wgsl_file function, which can't be inspected, float textures are
 *   filterable when the function has a filtering sampler.
 *
 *   The runtime can't check a raw view against its parameter: a mismatch is
 *   a WebGPU validation error (KOI_VALIDATE=1 names the parameter). Views
 *   of a koiw_texture (koi.h) are checked, and the view of the shape the
 *   parameter needs is bound for them.
 *
 * Functions are koi_<texture type>_<op>, with WGSL's semantics:
 *   _sample(t, s, coords[, layer])     filtered read (float textures; needs
 *                                       uniform control flow, see below)
 *   _sample_bias, _sample_grad, _sample_level, _gather(..., component)
 *   _load(t, coords[, layer], level)   one texel (multisampled: sample index)
 *   _store(t, coords[, layer], value)  storage textures
 *   _dimensions, _dimensions_level, _num_levels, _num_layers, _num_samples
 *   depth: _sample_compare, _sample_compare_level, _gather_compare
 * Coordinates are float (normalized) for sampling and int (texels) for
 * _load and _store. _sample and _sample_bias compute derivatives, so WGSL
 * requires them in uniform control flow; use _sample_level elsewhere.
 *
 * Derivatives (fragment shaders): koi_dpdx(v), koi_dpdy(v), koi_fwidth(v)
 * and their _coarse and _fine variants, for float and koi_f32_2/3/4; also
 * as koi_<type>_<op>. koi_discard() ends the fragment invocation without
 * writing.
 *
 * Vertex formats
 *   A field of a vertex attribute record (see koi.h) has the vertex format
 *   of its type: float, int, unsigned and their vectors (32-bit), koi_f16_2/4
 *   (float16x2/x4), matrices (one attribute per column), and the 32-bit
 *   packed types (uint32). Other formats come two ways:
 *
 *   koi_vertex_field(unorm8x4) color;
 *       4 bytes (the storage type koi_vertex_unorm8x4, a struct holding
 *       unsigned char v[4]), read in the shader with
 *       koi_vertex_unpack(v->color): a koi_f32_4 converted by the GPU.
 *       Every WebGPU vertex format is available. A struct with such fields
 *       can only be used as a vertex attribute record in device code.
 *   koi_unorm8x4 color;   (also snorm8x4, unorm16x2/x4, snorm16x2/x4,
 *                           unorm10_10_10_2)
 *       a packed value usable anywhere, buffers included, converted with
 *       koi_unorm8x4_unpack(p) and koi_unorm8x4_pack(v) (WGSL's
 *       unpack4x8unorm and friends on the device, the same math on the host).
 */
/* ------------------------------------------------------------- handles */
typedef WGPUSampler koi_sampler, koi_sampler_nonfiltering, koi_sampler_comparison;
/* The host versions of the texture functions take any backend's handle
 * (WebGPU's, or the Vulkan API's VkImageView and VkSampler); only the
 * device versions read them. */
#ifndef __KOI_DEVICE__
typedef union { WGPUTextureView w; struct VkImageView_T *v; struct koim__texture *m; struct koigles20__texture *g; } koi__texture_arg __attribute__((transparent_union));
typedef union { WGPUSampler w; struct VkSampler_T *v; struct koim__sampler *m; } koi__sampler_arg __attribute__((transparent_union));
#endif

typedef WGPUTextureView koi_texture1d, koi_texture2d, koi_texture2d_array, koi_texture3d;
typedef WGPUTextureView koi_texture_cube, koi_texture_cube_array, koi_texture2d_ms, koi_itexture1d;
typedef WGPUTextureView koi_itexture2d, koi_itexture2d_array, koi_itexture3d, koi_itexture_cube;
typedef WGPUTextureView koi_itexture_cube_array, koi_itexture2d_ms, koi_utexture1d, koi_utexture2d;
typedef WGPUTextureView koi_utexture2d_array, koi_utexture3d, koi_utexture_cube, koi_utexture_cube_array;
typedef WGPUTextureView koi_utexture2d_ms, koi_depth_texture2d, koi_depth_texture2d_array, koi_depth_texture_cube;
typedef WGPUTextureView koi_depth_texture_cube_array, koi_depth_texture2d_ms, koi_storage_texture1d, koi_storage_texture2d;
typedef WGPUTextureView koi_storage_texture2d_array, koi_storage_texture3d, koi_istorage_texture1d, koi_istorage_texture2d;
typedef WGPUTextureView koi_istorage_texture2d_array, koi_istorage_texture3d, koi_ustorage_texture1d, koi_ustorage_texture2d;
typedef WGPUTextureView koi_ustorage_texture2d_array, koi_ustorage_texture3d;
/* The same types in the WebGPU API's namespace, for __koiw_ code (the koi_
 * ones become the generic API's own handles in M26). */
typedef WGPUSampler koiw_sampler, koiw_sampler_nonfiltering, koiw_sampler_comparison;

typedef WGPUTextureView koiw_texture1d, koiw_texture2d, koiw_texture2d_array, koiw_texture3d;
typedef WGPUTextureView koiw_texture_cube, koiw_texture_cube_array, koiw_texture2d_ms, koiw_itexture1d;
typedef WGPUTextureView koiw_itexture2d, koiw_itexture2d_array, koiw_itexture3d, koiw_itexture_cube;
typedef WGPUTextureView koiw_itexture_cube_array, koiw_itexture2d_ms, koiw_utexture1d, koiw_utexture2d;
typedef WGPUTextureView koiw_utexture2d_array, koiw_utexture3d, koiw_utexture_cube, koiw_utexture_cube_array;
typedef WGPUTextureView koiw_utexture2d_ms, koiw_depth_texture2d, koiw_depth_texture2d_array, koiw_depth_texture_cube;
typedef WGPUTextureView koiw_depth_texture_cube_array, koiw_depth_texture2d_ms, koiw_storage_texture1d, koiw_storage_texture2d;
typedef WGPUTextureView koiw_storage_texture2d_array, koiw_storage_texture3d, koiw_istorage_texture1d, koiw_istorage_texture2d;
typedef WGPUTextureView koiw_istorage_texture2d_array, koiw_istorage_texture3d, koiw_ustorage_texture1d, koiw_ustorage_texture2d;
typedef WGPUTextureView koiw_ustorage_texture2d_array, koiw_ustorage_texture3d;

/* ------------------------------------------------------------- texture functions */
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("textureSample($0, $1, $2)") koi_f32_4 koi_texture1d_sample(koi_texture1d t, koi_sampler s, float coords);
KOI__INTRINSIC("textureLoad($0, $1, $2)") koi_f32_4 koi_texture1d_load(koi_texture1d t, int coords, int level);
KOI__INTRINSIC("textureDimensions($0)") unsigned koi_texture1d_dimensions(koi_texture1d t);
KOI__INTRINSIC("textureDimensions($0, $1)") unsigned koi_texture1d_dimensions_level(koi_texture1d t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_texture1d_num_levels(koi_texture1d t);
KOI__INTRINSIC("textureSample($0, $1, $2)") koi_f32_4 koi_texture2d_sample(koi_texture2d t, koi_sampler s, koi_f32_2 coords);
KOI__INTRINSIC("textureSampleBias($0, $1, $2, $3)") koi_f32_4 koi_texture2d_sample_bias(koi_texture2d t, koi_sampler s, koi_f32_2 coords, float bias);
KOI__INTRINSIC("textureSampleGrad($0, $1, $2, $3, $4)") koi_f32_4 koi_texture2d_sample_grad(koi_texture2d t, koi_sampler s, koi_f32_2 coords, koi_f32_2 ddx, koi_f32_2 ddy);
KOI__INTRINSIC("textureSampleLevel($0, $1, $2, $3)") koi_f32_4 koi_texture2d_sample_level(koi_texture2d t, koi_sampler s, koi_f32_2 coords, float level);
KOI__INTRINSIC("textureGather($3, $0, $1, $2)") koi_f32_4 koi_texture2d_gather(koi_texture2d t, koi_sampler s, koi_f32_2 coords, int component);
KOI__INTRINSIC("textureLoad($0, $1, $2)") koi_f32_4 koi_texture2d_load(koi_texture2d t, koi_i32_2 coords, int level);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_texture2d_dimensions(koi_texture2d t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_texture2d_dimensions_level(koi_texture2d t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_texture2d_num_levels(koi_texture2d t);
KOI__INTRINSIC("textureSample($0, $1, $2, $3)") koi_f32_4 koi_texture2d_array_sample(koi_texture2d_array t, koi_sampler s, koi_f32_2 coords, int layer);
KOI__INTRINSIC("textureSampleBias($0, $1, $2, $3, $4)") koi_f32_4 koi_texture2d_array_sample_bias(koi_texture2d_array t, koi_sampler s, koi_f32_2 coords, int layer, float bias);
KOI__INTRINSIC("textureSampleGrad($0, $1, $2, $3, $4, $5)") koi_f32_4 koi_texture2d_array_sample_grad(koi_texture2d_array t, koi_sampler s, koi_f32_2 coords, int layer, koi_f32_2 ddx, koi_f32_2 ddy);
KOI__INTRINSIC("textureSampleLevel($0, $1, $2, $3, $4)") koi_f32_4 koi_texture2d_array_sample_level(koi_texture2d_array t, koi_sampler s, koi_f32_2 coords, int layer, float level);
KOI__INTRINSIC("textureGather($4, $0, $1, $2, $3)") koi_f32_4 koi_texture2d_array_gather(koi_texture2d_array t, koi_sampler s, koi_f32_2 coords, int layer, int component);
KOI__INTRINSIC("textureLoad($0, $1, $2, $3)") koi_f32_4 koi_texture2d_array_load(koi_texture2d_array t, koi_i32_2 coords, int layer, int level);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_texture2d_array_dimensions(koi_texture2d_array t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_texture2d_array_dimensions_level(koi_texture2d_array t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_texture2d_array_num_levels(koi_texture2d_array t);
KOI__INTRINSIC("textureNumLayers($0)") unsigned koi_texture2d_array_num_layers(koi_texture2d_array t);
KOI__INTRINSIC("textureSample($0, $1, $2)") koi_f32_4 koi_texture3d_sample(koi_texture3d t, koi_sampler s, koi_f32_3 coords);
KOI__INTRINSIC("textureSampleBias($0, $1, $2, $3)") koi_f32_4 koi_texture3d_sample_bias(koi_texture3d t, koi_sampler s, koi_f32_3 coords, float bias);
KOI__INTRINSIC("textureSampleGrad($0, $1, $2, $3, $4)") koi_f32_4 koi_texture3d_sample_grad(koi_texture3d t, koi_sampler s, koi_f32_3 coords, koi_f32_3 ddx, koi_f32_3 ddy);
KOI__INTRINSIC("textureSampleLevel($0, $1, $2, $3)") koi_f32_4 koi_texture3d_sample_level(koi_texture3d t, koi_sampler s, koi_f32_3 coords, float level);
KOI__INTRINSIC("textureLoad($0, $1, $2)") koi_f32_4 koi_texture3d_load(koi_texture3d t, koi_i32_3 coords, int level);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_3 koi_texture3d_dimensions(koi_texture3d t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_3 koi_texture3d_dimensions_level(koi_texture3d t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_texture3d_num_levels(koi_texture3d t);
KOI__INTRINSIC("textureSample($0, $1, $2)") koi_f32_4 koi_texture_cube_sample(koi_texture_cube t, koi_sampler s, koi_f32_3 coords);
KOI__INTRINSIC("textureSampleBias($0, $1, $2, $3)") koi_f32_4 koi_texture_cube_sample_bias(koi_texture_cube t, koi_sampler s, koi_f32_3 coords, float bias);
KOI__INTRINSIC("textureSampleGrad($0, $1, $2, $3, $4)") koi_f32_4 koi_texture_cube_sample_grad(koi_texture_cube t, koi_sampler s, koi_f32_3 coords, koi_f32_3 ddx, koi_f32_3 ddy);
KOI__INTRINSIC("textureSampleLevel($0, $1, $2, $3)") koi_f32_4 koi_texture_cube_sample_level(koi_texture_cube t, koi_sampler s, koi_f32_3 coords, float level);
KOI__INTRINSIC("textureGather($3, $0, $1, $2)") koi_f32_4 koi_texture_cube_gather(koi_texture_cube t, koi_sampler s, koi_f32_3 coords, int component);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_texture_cube_dimensions(koi_texture_cube t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_texture_cube_dimensions_level(koi_texture_cube t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_texture_cube_num_levels(koi_texture_cube t);
KOI__INTRINSIC("textureSample($0, $1, $2, $3)") koi_f32_4 koi_texture_cube_array_sample(koi_texture_cube_array t, koi_sampler s, koi_f32_3 coords, int layer);
KOI__INTRINSIC("textureSampleBias($0, $1, $2, $3, $4)") koi_f32_4 koi_texture_cube_array_sample_bias(koi_texture_cube_array t, koi_sampler s, koi_f32_3 coords, int layer, float bias);
KOI__INTRINSIC("textureSampleGrad($0, $1, $2, $3, $4, $5)") koi_f32_4 koi_texture_cube_array_sample_grad(koi_texture_cube_array t, koi_sampler s, koi_f32_3 coords, int layer, koi_f32_3 ddx, koi_f32_3 ddy);
KOI__INTRINSIC("textureSampleLevel($0, $1, $2, $3, $4)") koi_f32_4 koi_texture_cube_array_sample_level(koi_texture_cube_array t, koi_sampler s, koi_f32_3 coords, int layer, float level);
KOI__INTRINSIC("textureGather($4, $0, $1, $2, $3)") koi_f32_4 koi_texture_cube_array_gather(koi_texture_cube_array t, koi_sampler s, koi_f32_3 coords, int layer, int component);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_texture_cube_array_dimensions(koi_texture_cube_array t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_texture_cube_array_dimensions_level(koi_texture_cube_array t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_texture_cube_array_num_levels(koi_texture_cube_array t);
KOI__INTRINSIC("textureNumLayers($0)") unsigned koi_texture_cube_array_num_layers(koi_texture_cube_array t);
KOI__INTRINSIC("textureLoad($0, $1, $2)") koi_f32_4 koi_texture2d_ms_load(koi_texture2d_ms t, koi_i32_2 coords, int sample);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_texture2d_ms_dimensions(koi_texture2d_ms t);
KOI__INTRINSIC("textureNumSamples($0)") unsigned koi_texture2d_ms_num_samples(koi_texture2d_ms t);
KOI__INTRINSIC("textureLoad($0, $1, $2)") koi_i32_4 koi_itexture1d_load(koi_itexture1d t, int coords, int level);
KOI__INTRINSIC("textureDimensions($0)") unsigned koi_itexture1d_dimensions(koi_itexture1d t);
KOI__INTRINSIC("textureDimensions($0, $1)") unsigned koi_itexture1d_dimensions_level(koi_itexture1d t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_itexture1d_num_levels(koi_itexture1d t);
KOI__INTRINSIC("textureGather($3, $0, $1, $2)") koi_i32_4 koi_itexture2d_gather(koi_itexture2d t, koi_sampler s, koi_f32_2 coords, int component);
KOI__INTRINSIC("textureLoad($0, $1, $2)") koi_i32_4 koi_itexture2d_load(koi_itexture2d t, koi_i32_2 coords, int level);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_itexture2d_dimensions(koi_itexture2d t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_itexture2d_dimensions_level(koi_itexture2d t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_itexture2d_num_levels(koi_itexture2d t);
KOI__INTRINSIC("textureGather($4, $0, $1, $2, $3)") koi_i32_4 koi_itexture2d_array_gather(koi_itexture2d_array t, koi_sampler s, koi_f32_2 coords, int layer, int component);
KOI__INTRINSIC("textureLoad($0, $1, $2, $3)") koi_i32_4 koi_itexture2d_array_load(koi_itexture2d_array t, koi_i32_2 coords, int layer, int level);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_itexture2d_array_dimensions(koi_itexture2d_array t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_itexture2d_array_dimensions_level(koi_itexture2d_array t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_itexture2d_array_num_levels(koi_itexture2d_array t);
KOI__INTRINSIC("textureNumLayers($0)") unsigned koi_itexture2d_array_num_layers(koi_itexture2d_array t);
KOI__INTRINSIC("textureLoad($0, $1, $2)") koi_i32_4 koi_itexture3d_load(koi_itexture3d t, koi_i32_3 coords, int level);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_3 koi_itexture3d_dimensions(koi_itexture3d t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_3 koi_itexture3d_dimensions_level(koi_itexture3d t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_itexture3d_num_levels(koi_itexture3d t);
KOI__INTRINSIC("textureGather($3, $0, $1, $2)") koi_i32_4 koi_itexture_cube_gather(koi_itexture_cube t, koi_sampler s, koi_f32_3 coords, int component);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_itexture_cube_dimensions(koi_itexture_cube t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_itexture_cube_dimensions_level(koi_itexture_cube t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_itexture_cube_num_levels(koi_itexture_cube t);
KOI__INTRINSIC("textureGather($4, $0, $1, $2, $3)") koi_i32_4 koi_itexture_cube_array_gather(koi_itexture_cube_array t, koi_sampler s, koi_f32_3 coords, int layer, int component);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_itexture_cube_array_dimensions(koi_itexture_cube_array t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_itexture_cube_array_dimensions_level(koi_itexture_cube_array t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_itexture_cube_array_num_levels(koi_itexture_cube_array t);
KOI__INTRINSIC("textureNumLayers($0)") unsigned koi_itexture_cube_array_num_layers(koi_itexture_cube_array t);
KOI__INTRINSIC("textureLoad($0, $1, $2)") koi_i32_4 koi_itexture2d_ms_load(koi_itexture2d_ms t, koi_i32_2 coords, int sample);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_itexture2d_ms_dimensions(koi_itexture2d_ms t);
KOI__INTRINSIC("textureNumSamples($0)") unsigned koi_itexture2d_ms_num_samples(koi_itexture2d_ms t);
KOI__INTRINSIC("textureLoad($0, $1, $2)") koi_u32_4 koi_utexture1d_load(koi_utexture1d t, int coords, int level);
KOI__INTRINSIC("textureDimensions($0)") unsigned koi_utexture1d_dimensions(koi_utexture1d t);
KOI__INTRINSIC("textureDimensions($0, $1)") unsigned koi_utexture1d_dimensions_level(koi_utexture1d t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_utexture1d_num_levels(koi_utexture1d t);
KOI__INTRINSIC("textureGather($3, $0, $1, $2)") koi_u32_4 koi_utexture2d_gather(koi_utexture2d t, koi_sampler s, koi_f32_2 coords, int component);
KOI__INTRINSIC("textureLoad($0, $1, $2)") koi_u32_4 koi_utexture2d_load(koi_utexture2d t, koi_i32_2 coords, int level);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_utexture2d_dimensions(koi_utexture2d t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_utexture2d_dimensions_level(koi_utexture2d t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_utexture2d_num_levels(koi_utexture2d t);
KOI__INTRINSIC("textureGather($4, $0, $1, $2, $3)") koi_u32_4 koi_utexture2d_array_gather(koi_utexture2d_array t, koi_sampler s, koi_f32_2 coords, int layer, int component);
KOI__INTRINSIC("textureLoad($0, $1, $2, $3)") koi_u32_4 koi_utexture2d_array_load(koi_utexture2d_array t, koi_i32_2 coords, int layer, int level);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_utexture2d_array_dimensions(koi_utexture2d_array t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_utexture2d_array_dimensions_level(koi_utexture2d_array t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_utexture2d_array_num_levels(koi_utexture2d_array t);
KOI__INTRINSIC("textureNumLayers($0)") unsigned koi_utexture2d_array_num_layers(koi_utexture2d_array t);
KOI__INTRINSIC("textureLoad($0, $1, $2)") koi_u32_4 koi_utexture3d_load(koi_utexture3d t, koi_i32_3 coords, int level);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_3 koi_utexture3d_dimensions(koi_utexture3d t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_3 koi_utexture3d_dimensions_level(koi_utexture3d t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_utexture3d_num_levels(koi_utexture3d t);
KOI__INTRINSIC("textureGather($3, $0, $1, $2)") koi_u32_4 koi_utexture_cube_gather(koi_utexture_cube t, koi_sampler s, koi_f32_3 coords, int component);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_utexture_cube_dimensions(koi_utexture_cube t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_utexture_cube_dimensions_level(koi_utexture_cube t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_utexture_cube_num_levels(koi_utexture_cube t);
KOI__INTRINSIC("textureGather($4, $0, $1, $2, $3)") koi_u32_4 koi_utexture_cube_array_gather(koi_utexture_cube_array t, koi_sampler s, koi_f32_3 coords, int layer, int component);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_utexture_cube_array_dimensions(koi_utexture_cube_array t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_utexture_cube_array_dimensions_level(koi_utexture_cube_array t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_utexture_cube_array_num_levels(koi_utexture_cube_array t);
KOI__INTRINSIC("textureNumLayers($0)") unsigned koi_utexture_cube_array_num_layers(koi_utexture_cube_array t);
KOI__INTRINSIC("textureLoad($0, $1, $2)") koi_u32_4 koi_utexture2d_ms_load(koi_utexture2d_ms t, koi_i32_2 coords, int sample);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_utexture2d_ms_dimensions(koi_utexture2d_ms t);
KOI__INTRINSIC("textureNumSamples($0)") unsigned koi_utexture2d_ms_num_samples(koi_utexture2d_ms t);
KOI__INTRINSIC("textureSample($0, $1, $2)") float koi_depth_texture2d_sample(koi_depth_texture2d t, koi_sampler s, koi_f32_2 coords);
KOI__INTRINSIC("textureSampleLevel($0, $1, $2, $3)") float koi_depth_texture2d_sample_level(koi_depth_texture2d t, koi_sampler s, koi_f32_2 coords, int level);
KOI__INTRINSIC("textureSampleCompare($0, $1, $2, $3)") float koi_depth_texture2d_sample_compare(koi_depth_texture2d t, koi_sampler_comparison s, koi_f32_2 coords, float ref);
KOI__INTRINSIC("textureSampleCompareLevel($0, $1, $2, $3)") float koi_depth_texture2d_sample_compare_level(koi_depth_texture2d t, koi_sampler_comparison s, koi_f32_2 coords, float ref);
KOI__INTRINSIC("textureGather($0, $1, $2)") koi_f32_4 koi_depth_texture2d_gather(koi_depth_texture2d t, koi_sampler s, koi_f32_2 coords);
KOI__INTRINSIC("textureGatherCompare($0, $1, $2, $3)") koi_f32_4 koi_depth_texture2d_gather_compare(koi_depth_texture2d t, koi_sampler_comparison s, koi_f32_2 coords, float ref);
KOI__INTRINSIC("textureLoad($0, $1, $2)") float koi_depth_texture2d_load(koi_depth_texture2d t, koi_i32_2 coords, int level);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_depth_texture2d_dimensions(koi_depth_texture2d t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_depth_texture2d_dimensions_level(koi_depth_texture2d t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_depth_texture2d_num_levels(koi_depth_texture2d t);
KOI__INTRINSIC("textureSample($0, $1, $2, $3)") float koi_depth_texture2d_array_sample(koi_depth_texture2d_array t, koi_sampler s, koi_f32_2 coords, int layer);
KOI__INTRINSIC("textureSampleLevel($0, $1, $2, $3, $4)") float koi_depth_texture2d_array_sample_level(koi_depth_texture2d_array t, koi_sampler s, koi_f32_2 coords, int layer, int level);
KOI__INTRINSIC("textureSampleCompare($0, $1, $2, $3, $4)") float koi_depth_texture2d_array_sample_compare(koi_depth_texture2d_array t, koi_sampler_comparison s, koi_f32_2 coords, int layer, float ref);
KOI__INTRINSIC("textureSampleCompareLevel($0, $1, $2, $3, $4)") float koi_depth_texture2d_array_sample_compare_level(koi_depth_texture2d_array t, koi_sampler_comparison s, koi_f32_2 coords, int layer, float ref);
KOI__INTRINSIC("textureGather($0, $1, $2, $3)") koi_f32_4 koi_depth_texture2d_array_gather(koi_depth_texture2d_array t, koi_sampler s, koi_f32_2 coords, int layer);
KOI__INTRINSIC("textureGatherCompare($0, $1, $2, $3, $4)") koi_f32_4 koi_depth_texture2d_array_gather_compare(koi_depth_texture2d_array t, koi_sampler_comparison s, koi_f32_2 coords, int layer, float ref);
KOI__INTRINSIC("textureLoad($0, $1, $2, $3)") float koi_depth_texture2d_array_load(koi_depth_texture2d_array t, koi_i32_2 coords, int layer, int level);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_depth_texture2d_array_dimensions(koi_depth_texture2d_array t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_depth_texture2d_array_dimensions_level(koi_depth_texture2d_array t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_depth_texture2d_array_num_levels(koi_depth_texture2d_array t);
KOI__INTRINSIC("textureNumLayers($0)") unsigned koi_depth_texture2d_array_num_layers(koi_depth_texture2d_array t);
KOI__INTRINSIC("textureSample($0, $1, $2)") float koi_depth_texture_cube_sample(koi_depth_texture_cube t, koi_sampler s, koi_f32_3 coords);
KOI__INTRINSIC("textureSampleLevel($0, $1, $2, $3)") float koi_depth_texture_cube_sample_level(koi_depth_texture_cube t, koi_sampler s, koi_f32_3 coords, int level);
KOI__INTRINSIC("textureSampleCompare($0, $1, $2, $3)") float koi_depth_texture_cube_sample_compare(koi_depth_texture_cube t, koi_sampler_comparison s, koi_f32_3 coords, float ref);
KOI__INTRINSIC("textureSampleCompareLevel($0, $1, $2, $3)") float koi_depth_texture_cube_sample_compare_level(koi_depth_texture_cube t, koi_sampler_comparison s, koi_f32_3 coords, float ref);
KOI__INTRINSIC("textureGather($0, $1, $2)") koi_f32_4 koi_depth_texture_cube_gather(koi_depth_texture_cube t, koi_sampler s, koi_f32_3 coords);
KOI__INTRINSIC("textureGatherCompare($0, $1, $2, $3)") koi_f32_4 koi_depth_texture_cube_gather_compare(koi_depth_texture_cube t, koi_sampler_comparison s, koi_f32_3 coords, float ref);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_depth_texture_cube_dimensions(koi_depth_texture_cube t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_depth_texture_cube_dimensions_level(koi_depth_texture_cube t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_depth_texture_cube_num_levels(koi_depth_texture_cube t);
KOI__INTRINSIC("textureSample($0, $1, $2, $3)") float koi_depth_texture_cube_array_sample(koi_depth_texture_cube_array t, koi_sampler s, koi_f32_3 coords, int layer);
KOI__INTRINSIC("textureSampleLevel($0, $1, $2, $3, $4)") float koi_depth_texture_cube_array_sample_level(koi_depth_texture_cube_array t, koi_sampler s, koi_f32_3 coords, int layer, int level);
KOI__INTRINSIC("textureSampleCompare($0, $1, $2, $3, $4)") float koi_depth_texture_cube_array_sample_compare(koi_depth_texture_cube_array t, koi_sampler_comparison s, koi_f32_3 coords, int layer, float ref);
KOI__INTRINSIC("textureSampleCompareLevel($0, $1, $2, $3, $4)") float koi_depth_texture_cube_array_sample_compare_level(koi_depth_texture_cube_array t, koi_sampler_comparison s, koi_f32_3 coords, int layer, float ref);
KOI__INTRINSIC("textureGather($0, $1, $2, $3)") koi_f32_4 koi_depth_texture_cube_array_gather(koi_depth_texture_cube_array t, koi_sampler s, koi_f32_3 coords, int layer);
KOI__INTRINSIC("textureGatherCompare($0, $1, $2, $3, $4)") koi_f32_4 koi_depth_texture_cube_array_gather_compare(koi_depth_texture_cube_array t, koi_sampler_comparison s, koi_f32_3 coords, int layer, float ref);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_depth_texture_cube_array_dimensions(koi_depth_texture_cube_array t);
KOI__INTRINSIC("textureDimensions($0, $1)") koi_u32_2 koi_depth_texture_cube_array_dimensions_level(koi_depth_texture_cube_array t, int level);
KOI__INTRINSIC("textureNumLevels($0)") unsigned koi_depth_texture_cube_array_num_levels(koi_depth_texture_cube_array t);
KOI__INTRINSIC("textureNumLayers($0)") unsigned koi_depth_texture_cube_array_num_layers(koi_depth_texture_cube_array t);
KOI__INTRINSIC("textureLoad($0, $1, $2)") float koi_depth_texture2d_ms_load(koi_depth_texture2d_ms t, koi_i32_2 coords, int sample);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_depth_texture2d_ms_dimensions(koi_depth_texture2d_ms t);
KOI__INTRINSIC("textureNumSamples($0)") unsigned koi_depth_texture2d_ms_num_samples(koi_depth_texture2d_ms t);
KOI__INTRINSIC("textureLoad($0, $1)") koi_f32_4 koi_storage_texture1d_load(koi_storage_texture1d t, int coords);
KOI__INTRINSIC("textureStore($0, $1, $2)") void koi_storage_texture1d_store(koi_storage_texture1d t, int coords, koi_f32_4 value);
KOI__INTRINSIC("textureDimensions($0)") unsigned koi_storage_texture1d_dimensions(koi_storage_texture1d t);
KOI__INTRINSIC("textureLoad($0, $1)") koi_f32_4 koi_storage_texture2d_load(koi_storage_texture2d t, koi_i32_2 coords);
KOI__INTRINSIC("textureStore($0, $1, $2)") void koi_storage_texture2d_store(koi_storage_texture2d t, koi_i32_2 coords, koi_f32_4 value);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_storage_texture2d_dimensions(koi_storage_texture2d t);
KOI__INTRINSIC("textureLoad($0, $1, $2)") koi_f32_4 koi_storage_texture2d_array_load(koi_storage_texture2d_array t, koi_i32_2 coords, int layer);
KOI__INTRINSIC("textureStore($0, $1, $2, $3)") void koi_storage_texture2d_array_store(koi_storage_texture2d_array t, koi_i32_2 coords, int layer, koi_f32_4 value);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_storage_texture2d_array_dimensions(koi_storage_texture2d_array t);
KOI__INTRINSIC("textureNumLayers($0)") unsigned koi_storage_texture2d_array_num_layers(koi_storage_texture2d_array t);
KOI__INTRINSIC("textureLoad($0, $1)") koi_f32_4 koi_storage_texture3d_load(koi_storage_texture3d t, koi_i32_3 coords);
KOI__INTRINSIC("textureStore($0, $1, $2)") void koi_storage_texture3d_store(koi_storage_texture3d t, koi_i32_3 coords, koi_f32_4 value);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_3 koi_storage_texture3d_dimensions(koi_storage_texture3d t);
KOI__INTRINSIC("textureLoad($0, $1)") koi_i32_4 koi_istorage_texture1d_load(koi_istorage_texture1d t, int coords);
KOI__INTRINSIC("textureStore($0, $1, $2)") void koi_istorage_texture1d_store(koi_istorage_texture1d t, int coords, koi_i32_4 value);
KOI__INTRINSIC("textureDimensions($0)") unsigned koi_istorage_texture1d_dimensions(koi_istorage_texture1d t);
KOI__INTRINSIC("textureLoad($0, $1)") koi_i32_4 koi_istorage_texture2d_load(koi_istorage_texture2d t, koi_i32_2 coords);
KOI__INTRINSIC("textureStore($0, $1, $2)") void koi_istorage_texture2d_store(koi_istorage_texture2d t, koi_i32_2 coords, koi_i32_4 value);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_istorage_texture2d_dimensions(koi_istorage_texture2d t);
KOI__INTRINSIC("textureLoad($0, $1, $2)") koi_i32_4 koi_istorage_texture2d_array_load(koi_istorage_texture2d_array t, koi_i32_2 coords, int layer);
KOI__INTRINSIC("textureStore($0, $1, $2, $3)") void koi_istorage_texture2d_array_store(koi_istorage_texture2d_array t, koi_i32_2 coords, int layer, koi_i32_4 value);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_istorage_texture2d_array_dimensions(koi_istorage_texture2d_array t);
KOI__INTRINSIC("textureNumLayers($0)") unsigned koi_istorage_texture2d_array_num_layers(koi_istorage_texture2d_array t);
KOI__INTRINSIC("textureLoad($0, $1)") koi_i32_4 koi_istorage_texture3d_load(koi_istorage_texture3d t, koi_i32_3 coords);
KOI__INTRINSIC("textureStore($0, $1, $2)") void koi_istorage_texture3d_store(koi_istorage_texture3d t, koi_i32_3 coords, koi_i32_4 value);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_3 koi_istorage_texture3d_dimensions(koi_istorage_texture3d t);
KOI__INTRINSIC("textureLoad($0, $1)") koi_u32_4 koi_ustorage_texture1d_load(koi_ustorage_texture1d t, int coords);
KOI__INTRINSIC("textureStore($0, $1, $2)") void koi_ustorage_texture1d_store(koi_ustorage_texture1d t, int coords, koi_u32_4 value);
KOI__INTRINSIC("textureDimensions($0)") unsigned koi_ustorage_texture1d_dimensions(koi_ustorage_texture1d t);
KOI__INTRINSIC("textureLoad($0, $1)") koi_u32_4 koi_ustorage_texture2d_load(koi_ustorage_texture2d t, koi_i32_2 coords);
KOI__INTRINSIC("textureStore($0, $1, $2)") void koi_ustorage_texture2d_store(koi_ustorage_texture2d t, koi_i32_2 coords, koi_u32_4 value);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_ustorage_texture2d_dimensions(koi_ustorage_texture2d t);
KOI__INTRINSIC("textureLoad($0, $1, $2)") koi_u32_4 koi_ustorage_texture2d_array_load(koi_ustorage_texture2d_array t, koi_i32_2 coords, int layer);
KOI__INTRINSIC("textureStore($0, $1, $2, $3)") void koi_ustorage_texture2d_array_store(koi_ustorage_texture2d_array t, koi_i32_2 coords, int layer, koi_u32_4 value);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_2 koi_ustorage_texture2d_array_dimensions(koi_ustorage_texture2d_array t);
KOI__INTRINSIC("textureNumLayers($0)") unsigned koi_ustorage_texture2d_array_num_layers(koi_ustorage_texture2d_array t);
KOI__INTRINSIC("textureLoad($0, $1)") koi_u32_4 koi_ustorage_texture3d_load(koi_ustorage_texture3d t, koi_i32_3 coords);
KOI__INTRINSIC("textureStore($0, $1, $2)") void koi_ustorage_texture3d_store(koi_ustorage_texture3d t, koi_i32_3 coords, koi_u32_4 value);
KOI__INTRINSIC("textureDimensions($0)") koi_u32_3 koi_ustorage_texture3d_dimensions(koi_ustorage_texture3d t);
KOI__INTRINSIC("dpdx($0)") float koi_f32_dpdx(float v);
KOI__INTRINSIC("dpdx($0)") koi_f32_2 koi_f32_2_dpdx(koi_f32_2 v);
KOI__INTRINSIC("dpdx($0)") koi_f32_3 koi_f32_3_dpdx(koi_f32_3 v);
KOI__INTRINSIC("dpdx($0)") koi_f32_4 koi_f32_4_dpdx(koi_f32_4 v);
KOI__INTRINSIC("dpdy($0)") float koi_f32_dpdy(float v);
KOI__INTRINSIC("dpdy($0)") koi_f32_2 koi_f32_2_dpdy(koi_f32_2 v);
KOI__INTRINSIC("dpdy($0)") koi_f32_3 koi_f32_3_dpdy(koi_f32_3 v);
KOI__INTRINSIC("dpdy($0)") koi_f32_4 koi_f32_4_dpdy(koi_f32_4 v);
KOI__INTRINSIC("fwidth($0)") float koi_f32_fwidth(float v);
KOI__INTRINSIC("fwidth($0)") koi_f32_2 koi_f32_2_fwidth(koi_f32_2 v);
KOI__INTRINSIC("fwidth($0)") koi_f32_3 koi_f32_3_fwidth(koi_f32_3 v);
KOI__INTRINSIC("fwidth($0)") koi_f32_4 koi_f32_4_fwidth(koi_f32_4 v);
KOI__INTRINSIC("dpdxCoarse($0)") float koi_f32_dpdx_coarse(float v);
KOI__INTRINSIC("dpdxCoarse($0)") koi_f32_2 koi_f32_2_dpdx_coarse(koi_f32_2 v);
KOI__INTRINSIC("dpdxCoarse($0)") koi_f32_3 koi_f32_3_dpdx_coarse(koi_f32_3 v);
KOI__INTRINSIC("dpdxCoarse($0)") koi_f32_4 koi_f32_4_dpdx_coarse(koi_f32_4 v);
KOI__INTRINSIC("dpdyCoarse($0)") float koi_f32_dpdy_coarse(float v);
KOI__INTRINSIC("dpdyCoarse($0)") koi_f32_2 koi_f32_2_dpdy_coarse(koi_f32_2 v);
KOI__INTRINSIC("dpdyCoarse($0)") koi_f32_3 koi_f32_3_dpdy_coarse(koi_f32_3 v);
KOI__INTRINSIC("dpdyCoarse($0)") koi_f32_4 koi_f32_4_dpdy_coarse(koi_f32_4 v);
KOI__INTRINSIC("fwidthCoarse($0)") float koi_f32_fwidth_coarse(float v);
KOI__INTRINSIC("fwidthCoarse($0)") koi_f32_2 koi_f32_2_fwidth_coarse(koi_f32_2 v);
KOI__INTRINSIC("fwidthCoarse($0)") koi_f32_3 koi_f32_3_fwidth_coarse(koi_f32_3 v);
KOI__INTRINSIC("fwidthCoarse($0)") koi_f32_4 koi_f32_4_fwidth_coarse(koi_f32_4 v);
KOI__INTRINSIC("dpdxFine($0)") float koi_f32_dpdx_fine(float v);
KOI__INTRINSIC("dpdxFine($0)") koi_f32_2 koi_f32_2_dpdx_fine(koi_f32_2 v);
KOI__INTRINSIC("dpdxFine($0)") koi_f32_3 koi_f32_3_dpdx_fine(koi_f32_3 v);
KOI__INTRINSIC("dpdxFine($0)") koi_f32_4 koi_f32_4_dpdx_fine(koi_f32_4 v);
KOI__INTRINSIC("dpdyFine($0)") float koi_f32_dpdy_fine(float v);
KOI__INTRINSIC("dpdyFine($0)") koi_f32_2 koi_f32_2_dpdy_fine(koi_f32_2 v);
KOI__INTRINSIC("dpdyFine($0)") koi_f32_3 koi_f32_3_dpdy_fine(koi_f32_3 v);
KOI__INTRINSIC("dpdyFine($0)") koi_f32_4 koi_f32_4_dpdy_fine(koi_f32_4 v);
KOI__INTRINSIC("fwidthFine($0)") float koi_f32_fwidth_fine(float v);
KOI__INTRINSIC("fwidthFine($0)") koi_f32_2 koi_f32_2_fwidth_fine(koi_f32_2 v);
KOI__INTRINSIC("fwidthFine($0)") koi_f32_3 koi_f32_3_fwidth_fine(koi_f32_3 v);
KOI__INTRINSIC("fwidthFine($0)") koi_f32_4 koi_f32_4_fwidth_fine(koi_f32_4 v);
#else
static inline koi_f32_4 koi_texture1d_sample(koi__texture_arg t, koi__sampler_arg s, float coords) { (void)t; (void)s; (void)coords; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture1d_load(koi__texture_arg t, int coords, int level) { (void)t; (void)coords; (void)level; koi_f32_4 r = {0}; return r; }
static inline unsigned koi_texture1d_dimensions(koi__texture_arg t) { (void)t; return 0; }
static inline unsigned koi_texture1d_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; return 0; }
static inline unsigned koi_texture1d_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline koi_f32_4 koi_texture2d_sample(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords) { (void)t; (void)s; (void)coords; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture2d_sample_bias(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, float bias) { (void)t; (void)s; (void)coords; (void)bias; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture2d_sample_grad(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, koi_f32_2 ddx, koi_f32_2 ddy) { (void)t; (void)s; (void)coords; (void)ddx; (void)ddy; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture2d_sample_level(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, float level) { (void)t; (void)s; (void)coords; (void)level; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture2d_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int component) { (void)t; (void)s; (void)coords; (void)component; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture2d_load(koi__texture_arg t, koi_i32_2 coords, int level) { (void)t; (void)coords; (void)level; koi_f32_4 r = {0}; return r; }
static inline koi_u32_2 koi_texture2d_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_texture2d_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_texture2d_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline koi_f32_4 koi_texture2d_array_sample(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int layer) { (void)t; (void)s; (void)coords; (void)layer; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture2d_array_sample_bias(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int layer, float bias) { (void)t; (void)s; (void)coords; (void)layer; (void)bias; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture2d_array_sample_grad(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int layer, koi_f32_2 ddx, koi_f32_2 ddy) { (void)t; (void)s; (void)coords; (void)layer; (void)ddx; (void)ddy; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture2d_array_sample_level(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int layer, float level) { (void)t; (void)s; (void)coords; (void)layer; (void)level; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture2d_array_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int layer, int component) { (void)t; (void)s; (void)coords; (void)layer; (void)component; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture2d_array_load(koi__texture_arg t, koi_i32_2 coords, int layer, int level) { (void)t; (void)coords; (void)layer; (void)level; koi_f32_4 r = {0}; return r; }
static inline koi_u32_2 koi_texture2d_array_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_texture2d_array_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_texture2d_array_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline unsigned koi_texture2d_array_num_layers(koi__texture_arg t) { (void)t; return 0; }
static inline koi_f32_4 koi_texture3d_sample(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords) { (void)t; (void)s; (void)coords; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture3d_sample_bias(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, float bias) { (void)t; (void)s; (void)coords; (void)bias; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture3d_sample_grad(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, koi_f32_3 ddx, koi_f32_3 ddy) { (void)t; (void)s; (void)coords; (void)ddx; (void)ddy; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture3d_sample_level(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, float level) { (void)t; (void)s; (void)coords; (void)level; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture3d_load(koi__texture_arg t, koi_i32_3 coords, int level) { (void)t; (void)coords; (void)level; koi_f32_4 r = {0}; return r; }
static inline koi_u32_3 koi_texture3d_dimensions(koi__texture_arg t) { (void)t; koi_u32_3 r = {0}; return r; }
static inline koi_u32_3 koi_texture3d_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_3 r = {0}; return r; }
static inline unsigned koi_texture3d_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline koi_f32_4 koi_texture_cube_sample(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords) { (void)t; (void)s; (void)coords; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture_cube_sample_bias(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, float bias) { (void)t; (void)s; (void)coords; (void)bias; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture_cube_sample_grad(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, koi_f32_3 ddx, koi_f32_3 ddy) { (void)t; (void)s; (void)coords; (void)ddx; (void)ddy; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture_cube_sample_level(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, float level) { (void)t; (void)s; (void)coords; (void)level; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture_cube_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int component) { (void)t; (void)s; (void)coords; (void)component; koi_f32_4 r = {0}; return r; }
static inline koi_u32_2 koi_texture_cube_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_texture_cube_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_texture_cube_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline koi_f32_4 koi_texture_cube_array_sample(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int layer) { (void)t; (void)s; (void)coords; (void)layer; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture_cube_array_sample_bias(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int layer, float bias) { (void)t; (void)s; (void)coords; (void)layer; (void)bias; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture_cube_array_sample_grad(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int layer, koi_f32_3 ddx, koi_f32_3 ddy) { (void)t; (void)s; (void)coords; (void)layer; (void)ddx; (void)ddy; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture_cube_array_sample_level(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int layer, float level) { (void)t; (void)s; (void)coords; (void)layer; (void)level; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_texture_cube_array_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int layer, int component) { (void)t; (void)s; (void)coords; (void)layer; (void)component; koi_f32_4 r = {0}; return r; }
static inline koi_u32_2 koi_texture_cube_array_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_texture_cube_array_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_texture_cube_array_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline unsigned koi_texture_cube_array_num_layers(koi__texture_arg t) { (void)t; return 0; }
static inline koi_f32_4 koi_texture2d_ms_load(koi__texture_arg t, koi_i32_2 coords, int sample) { (void)t; (void)coords; (void)sample; koi_f32_4 r = {0}; return r; }
static inline koi_u32_2 koi_texture2d_ms_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_texture2d_ms_num_samples(koi__texture_arg t) { (void)t; return 0; }
static inline koi_i32_4 koi_itexture1d_load(koi__texture_arg t, int coords, int level) { (void)t; (void)coords; (void)level; koi_i32_4 r = {0}; return r; }
static inline unsigned koi_itexture1d_dimensions(koi__texture_arg t) { (void)t; return 0; }
static inline unsigned koi_itexture1d_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; return 0; }
static inline unsigned koi_itexture1d_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline koi_i32_4 koi_itexture2d_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int component) { (void)t; (void)s; (void)coords; (void)component; koi_i32_4 r = {0}; return r; }
static inline koi_i32_4 koi_itexture2d_load(koi__texture_arg t, koi_i32_2 coords, int level) { (void)t; (void)coords; (void)level; koi_i32_4 r = {0}; return r; }
static inline koi_u32_2 koi_itexture2d_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_itexture2d_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_itexture2d_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline koi_i32_4 koi_itexture2d_array_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int layer, int component) { (void)t; (void)s; (void)coords; (void)layer; (void)component; koi_i32_4 r = {0}; return r; }
static inline koi_i32_4 koi_itexture2d_array_load(koi__texture_arg t, koi_i32_2 coords, int layer, int level) { (void)t; (void)coords; (void)layer; (void)level; koi_i32_4 r = {0}; return r; }
static inline koi_u32_2 koi_itexture2d_array_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_itexture2d_array_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_itexture2d_array_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline unsigned koi_itexture2d_array_num_layers(koi__texture_arg t) { (void)t; return 0; }
static inline koi_i32_4 koi_itexture3d_load(koi__texture_arg t, koi_i32_3 coords, int level) { (void)t; (void)coords; (void)level; koi_i32_4 r = {0}; return r; }
static inline koi_u32_3 koi_itexture3d_dimensions(koi__texture_arg t) { (void)t; koi_u32_3 r = {0}; return r; }
static inline koi_u32_3 koi_itexture3d_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_3 r = {0}; return r; }
static inline unsigned koi_itexture3d_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline koi_i32_4 koi_itexture_cube_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int component) { (void)t; (void)s; (void)coords; (void)component; koi_i32_4 r = {0}; return r; }
static inline koi_u32_2 koi_itexture_cube_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_itexture_cube_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_itexture_cube_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline koi_i32_4 koi_itexture_cube_array_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int layer, int component) { (void)t; (void)s; (void)coords; (void)layer; (void)component; koi_i32_4 r = {0}; return r; }
static inline koi_u32_2 koi_itexture_cube_array_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_itexture_cube_array_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_itexture_cube_array_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline unsigned koi_itexture_cube_array_num_layers(koi__texture_arg t) { (void)t; return 0; }
static inline koi_i32_4 koi_itexture2d_ms_load(koi__texture_arg t, koi_i32_2 coords, int sample) { (void)t; (void)coords; (void)sample; koi_i32_4 r = {0}; return r; }
static inline koi_u32_2 koi_itexture2d_ms_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_itexture2d_ms_num_samples(koi__texture_arg t) { (void)t; return 0; }
static inline koi_u32_4 koi_utexture1d_load(koi__texture_arg t, int coords, int level) { (void)t; (void)coords; (void)level; koi_u32_4 r = {0}; return r; }
static inline unsigned koi_utexture1d_dimensions(koi__texture_arg t) { (void)t; return 0; }
static inline unsigned koi_utexture1d_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; return 0; }
static inline unsigned koi_utexture1d_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline koi_u32_4 koi_utexture2d_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int component) { (void)t; (void)s; (void)coords; (void)component; koi_u32_4 r = {0}; return r; }
static inline koi_u32_4 koi_utexture2d_load(koi__texture_arg t, koi_i32_2 coords, int level) { (void)t; (void)coords; (void)level; koi_u32_4 r = {0}; return r; }
static inline koi_u32_2 koi_utexture2d_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_utexture2d_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_utexture2d_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline koi_u32_4 koi_utexture2d_array_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int layer, int component) { (void)t; (void)s; (void)coords; (void)layer; (void)component; koi_u32_4 r = {0}; return r; }
static inline koi_u32_4 koi_utexture2d_array_load(koi__texture_arg t, koi_i32_2 coords, int layer, int level) { (void)t; (void)coords; (void)layer; (void)level; koi_u32_4 r = {0}; return r; }
static inline koi_u32_2 koi_utexture2d_array_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_utexture2d_array_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_utexture2d_array_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline unsigned koi_utexture2d_array_num_layers(koi__texture_arg t) { (void)t; return 0; }
static inline koi_u32_4 koi_utexture3d_load(koi__texture_arg t, koi_i32_3 coords, int level) { (void)t; (void)coords; (void)level; koi_u32_4 r = {0}; return r; }
static inline koi_u32_3 koi_utexture3d_dimensions(koi__texture_arg t) { (void)t; koi_u32_3 r = {0}; return r; }
static inline koi_u32_3 koi_utexture3d_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_3 r = {0}; return r; }
static inline unsigned koi_utexture3d_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline koi_u32_4 koi_utexture_cube_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int component) { (void)t; (void)s; (void)coords; (void)component; koi_u32_4 r = {0}; return r; }
static inline koi_u32_2 koi_utexture_cube_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_utexture_cube_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_utexture_cube_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline koi_u32_4 koi_utexture_cube_array_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int layer, int component) { (void)t; (void)s; (void)coords; (void)layer; (void)component; koi_u32_4 r = {0}; return r; }
static inline koi_u32_2 koi_utexture_cube_array_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_utexture_cube_array_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_utexture_cube_array_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline unsigned koi_utexture_cube_array_num_layers(koi__texture_arg t) { (void)t; return 0; }
static inline koi_u32_4 koi_utexture2d_ms_load(koi__texture_arg t, koi_i32_2 coords, int sample) { (void)t; (void)coords; (void)sample; koi_u32_4 r = {0}; return r; }
static inline koi_u32_2 koi_utexture2d_ms_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_utexture2d_ms_num_samples(koi__texture_arg t) { (void)t; return 0; }
static inline float koi_depth_texture2d_sample(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords) { (void)t; (void)s; (void)coords; return 0; }
static inline float koi_depth_texture2d_sample_level(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int level) { (void)t; (void)s; (void)coords; (void)level; return 0; }
static inline float koi_depth_texture2d_sample_compare(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, float ref) { (void)t; (void)s; (void)coords; (void)ref; return 0; }
static inline float koi_depth_texture2d_sample_compare_level(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, float ref) { (void)t; (void)s; (void)coords; (void)ref; return 0; }
static inline koi_f32_4 koi_depth_texture2d_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords) { (void)t; (void)s; (void)coords; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_depth_texture2d_gather_compare(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, float ref) { (void)t; (void)s; (void)coords; (void)ref; koi_f32_4 r = {0}; return r; }
static inline float koi_depth_texture2d_load(koi__texture_arg t, koi_i32_2 coords, int level) { (void)t; (void)coords; (void)level; return 0; }
static inline koi_u32_2 koi_depth_texture2d_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_depth_texture2d_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_depth_texture2d_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline float koi_depth_texture2d_array_sample(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int layer) { (void)t; (void)s; (void)coords; (void)layer; return 0; }
static inline float koi_depth_texture2d_array_sample_level(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int layer, int level) { (void)t; (void)s; (void)coords; (void)layer; (void)level; return 0; }
static inline float koi_depth_texture2d_array_sample_compare(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int layer, float ref) { (void)t; (void)s; (void)coords; (void)layer; (void)ref; return 0; }
static inline float koi_depth_texture2d_array_sample_compare_level(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int layer, float ref) { (void)t; (void)s; (void)coords; (void)layer; (void)ref; return 0; }
static inline koi_f32_4 koi_depth_texture2d_array_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int layer) { (void)t; (void)s; (void)coords; (void)layer; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_depth_texture2d_array_gather_compare(koi__texture_arg t, koi__sampler_arg s, koi_f32_2 coords, int layer, float ref) { (void)t; (void)s; (void)coords; (void)layer; (void)ref; koi_f32_4 r = {0}; return r; }
static inline float koi_depth_texture2d_array_load(koi__texture_arg t, koi_i32_2 coords, int layer, int level) { (void)t; (void)coords; (void)layer; (void)level; return 0; }
static inline koi_u32_2 koi_depth_texture2d_array_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_depth_texture2d_array_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_depth_texture2d_array_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline unsigned koi_depth_texture2d_array_num_layers(koi__texture_arg t) { (void)t; return 0; }
static inline float koi_depth_texture_cube_sample(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords) { (void)t; (void)s; (void)coords; return 0; }
static inline float koi_depth_texture_cube_sample_level(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int level) { (void)t; (void)s; (void)coords; (void)level; return 0; }
static inline float koi_depth_texture_cube_sample_compare(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, float ref) { (void)t; (void)s; (void)coords; (void)ref; return 0; }
static inline float koi_depth_texture_cube_sample_compare_level(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, float ref) { (void)t; (void)s; (void)coords; (void)ref; return 0; }
static inline koi_f32_4 koi_depth_texture_cube_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords) { (void)t; (void)s; (void)coords; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_depth_texture_cube_gather_compare(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, float ref) { (void)t; (void)s; (void)coords; (void)ref; koi_f32_4 r = {0}; return r; }
static inline koi_u32_2 koi_depth_texture_cube_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_depth_texture_cube_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_depth_texture_cube_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline float koi_depth_texture_cube_array_sample(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int layer) { (void)t; (void)s; (void)coords; (void)layer; return 0; }
static inline float koi_depth_texture_cube_array_sample_level(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int layer, int level) { (void)t; (void)s; (void)coords; (void)layer; (void)level; return 0; }
static inline float koi_depth_texture_cube_array_sample_compare(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int layer, float ref) { (void)t; (void)s; (void)coords; (void)layer; (void)ref; return 0; }
static inline float koi_depth_texture_cube_array_sample_compare_level(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int layer, float ref) { (void)t; (void)s; (void)coords; (void)layer; (void)ref; return 0; }
static inline koi_f32_4 koi_depth_texture_cube_array_gather(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int layer) { (void)t; (void)s; (void)coords; (void)layer; koi_f32_4 r = {0}; return r; }
static inline koi_f32_4 koi_depth_texture_cube_array_gather_compare(koi__texture_arg t, koi__sampler_arg s, koi_f32_3 coords, int layer, float ref) { (void)t; (void)s; (void)coords; (void)layer; (void)ref; koi_f32_4 r = {0}; return r; }
static inline koi_u32_2 koi_depth_texture_cube_array_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_2 koi_depth_texture_cube_array_dimensions_level(koi__texture_arg t, int level) { (void)t; (void)level; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_depth_texture_cube_array_num_levels(koi__texture_arg t) { (void)t; return 0; }
static inline unsigned koi_depth_texture_cube_array_num_layers(koi__texture_arg t) { (void)t; return 0; }
static inline float koi_depth_texture2d_ms_load(koi__texture_arg t, koi_i32_2 coords, int sample) { (void)t; (void)coords; (void)sample; return 0; }
static inline koi_u32_2 koi_depth_texture2d_ms_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_depth_texture2d_ms_num_samples(koi__texture_arg t) { (void)t; return 0; }
static inline koi_f32_4 koi_storage_texture1d_load(koi__texture_arg t, int coords) { (void)t; (void)coords; koi_f32_4 r = {0}; return r; }
static inline void koi_storage_texture1d_store(koi__texture_arg t, int coords, koi_f32_4 value) { (void)t; (void)coords; (void)value; }
static inline unsigned koi_storage_texture1d_dimensions(koi__texture_arg t) { (void)t; return 0; }
static inline koi_f32_4 koi_storage_texture2d_load(koi__texture_arg t, koi_i32_2 coords) { (void)t; (void)coords; koi_f32_4 r = {0}; return r; }
static inline void koi_storage_texture2d_store(koi__texture_arg t, koi_i32_2 coords, koi_f32_4 value) { (void)t; (void)coords; (void)value; }
static inline koi_u32_2 koi_storage_texture2d_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_f32_4 koi_storage_texture2d_array_load(koi__texture_arg t, koi_i32_2 coords, int layer) { (void)t; (void)coords; (void)layer; koi_f32_4 r = {0}; return r; }
static inline void koi_storage_texture2d_array_store(koi__texture_arg t, koi_i32_2 coords, int layer, koi_f32_4 value) { (void)t; (void)coords; (void)layer; (void)value; }
static inline koi_u32_2 koi_storage_texture2d_array_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_storage_texture2d_array_num_layers(koi__texture_arg t) { (void)t; return 0; }
static inline koi_f32_4 koi_storage_texture3d_load(koi__texture_arg t, koi_i32_3 coords) { (void)t; (void)coords; koi_f32_4 r = {0}; return r; }
static inline void koi_storage_texture3d_store(koi__texture_arg t, koi_i32_3 coords, koi_f32_4 value) { (void)t; (void)coords; (void)value; }
static inline koi_u32_3 koi_storage_texture3d_dimensions(koi__texture_arg t) { (void)t; koi_u32_3 r = {0}; return r; }
static inline koi_i32_4 koi_istorage_texture1d_load(koi__texture_arg t, int coords) { (void)t; (void)coords; koi_i32_4 r = {0}; return r; }
static inline void koi_istorage_texture1d_store(koi__texture_arg t, int coords, koi_i32_4 value) { (void)t; (void)coords; (void)value; }
static inline unsigned koi_istorage_texture1d_dimensions(koi__texture_arg t) { (void)t; return 0; }
static inline koi_i32_4 koi_istorage_texture2d_load(koi__texture_arg t, koi_i32_2 coords) { (void)t; (void)coords; koi_i32_4 r = {0}; return r; }
static inline void koi_istorage_texture2d_store(koi__texture_arg t, koi_i32_2 coords, koi_i32_4 value) { (void)t; (void)coords; (void)value; }
static inline koi_u32_2 koi_istorage_texture2d_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_i32_4 koi_istorage_texture2d_array_load(koi__texture_arg t, koi_i32_2 coords, int layer) { (void)t; (void)coords; (void)layer; koi_i32_4 r = {0}; return r; }
static inline void koi_istorage_texture2d_array_store(koi__texture_arg t, koi_i32_2 coords, int layer, koi_i32_4 value) { (void)t; (void)coords; (void)layer; (void)value; }
static inline koi_u32_2 koi_istorage_texture2d_array_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_istorage_texture2d_array_num_layers(koi__texture_arg t) { (void)t; return 0; }
static inline koi_i32_4 koi_istorage_texture3d_load(koi__texture_arg t, koi_i32_3 coords) { (void)t; (void)coords; koi_i32_4 r = {0}; return r; }
static inline void koi_istorage_texture3d_store(koi__texture_arg t, koi_i32_3 coords, koi_i32_4 value) { (void)t; (void)coords; (void)value; }
static inline koi_u32_3 koi_istorage_texture3d_dimensions(koi__texture_arg t) { (void)t; koi_u32_3 r = {0}; return r; }
static inline koi_u32_4 koi_ustorage_texture1d_load(koi__texture_arg t, int coords) { (void)t; (void)coords; koi_u32_4 r = {0}; return r; }
static inline void koi_ustorage_texture1d_store(koi__texture_arg t, int coords, koi_u32_4 value) { (void)t; (void)coords; (void)value; }
static inline unsigned koi_ustorage_texture1d_dimensions(koi__texture_arg t) { (void)t; return 0; }
static inline koi_u32_4 koi_ustorage_texture2d_load(koi__texture_arg t, koi_i32_2 coords) { (void)t; (void)coords; koi_u32_4 r = {0}; return r; }
static inline void koi_ustorage_texture2d_store(koi__texture_arg t, koi_i32_2 coords, koi_u32_4 value) { (void)t; (void)coords; (void)value; }
static inline koi_u32_2 koi_ustorage_texture2d_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline koi_u32_4 koi_ustorage_texture2d_array_load(koi__texture_arg t, koi_i32_2 coords, int layer) { (void)t; (void)coords; (void)layer; koi_u32_4 r = {0}; return r; }
static inline void koi_ustorage_texture2d_array_store(koi__texture_arg t, koi_i32_2 coords, int layer, koi_u32_4 value) { (void)t; (void)coords; (void)layer; (void)value; }
static inline koi_u32_2 koi_ustorage_texture2d_array_dimensions(koi__texture_arg t) { (void)t; koi_u32_2 r = {0}; return r; }
static inline unsigned koi_ustorage_texture2d_array_num_layers(koi__texture_arg t) { (void)t; return 0; }
static inline koi_u32_4 koi_ustorage_texture3d_load(koi__texture_arg t, koi_i32_3 coords) { (void)t; (void)coords; koi_u32_4 r = {0}; return r; }
static inline void koi_ustorage_texture3d_store(koi__texture_arg t, koi_i32_3 coords, koi_u32_4 value) { (void)t; (void)coords; (void)value; }
static inline koi_u32_3 koi_ustorage_texture3d_dimensions(koi__texture_arg t) { (void)t; koi_u32_3 r = {0}; return r; }
static inline float koi_f32_dpdx(float v) { (void)v; return 0; }
static inline koi_f32_2 koi_f32_2_dpdx(koi_f32_2 v) { (void)v; koi_f32_2 r = {0}; return r; }
static inline koi_f32_3 koi_f32_3_dpdx(koi_f32_3 v) { (void)v; koi_f32_3 r = {0}; return r; }
static inline koi_f32_4 koi_f32_4_dpdx(koi_f32_4 v) { (void)v; koi_f32_4 r = {0}; return r; }
static inline float koi_f32_dpdy(float v) { (void)v; return 0; }
static inline koi_f32_2 koi_f32_2_dpdy(koi_f32_2 v) { (void)v; koi_f32_2 r = {0}; return r; }
static inline koi_f32_3 koi_f32_3_dpdy(koi_f32_3 v) { (void)v; koi_f32_3 r = {0}; return r; }
static inline koi_f32_4 koi_f32_4_dpdy(koi_f32_4 v) { (void)v; koi_f32_4 r = {0}; return r; }
static inline float koi_f32_fwidth(float v) { (void)v; return 0; }
static inline koi_f32_2 koi_f32_2_fwidth(koi_f32_2 v) { (void)v; koi_f32_2 r = {0}; return r; }
static inline koi_f32_3 koi_f32_3_fwidth(koi_f32_3 v) { (void)v; koi_f32_3 r = {0}; return r; }
static inline koi_f32_4 koi_f32_4_fwidth(koi_f32_4 v) { (void)v; koi_f32_4 r = {0}; return r; }
static inline float koi_f32_dpdx_coarse(float v) { (void)v; return 0; }
static inline koi_f32_2 koi_f32_2_dpdx_coarse(koi_f32_2 v) { (void)v; koi_f32_2 r = {0}; return r; }
static inline koi_f32_3 koi_f32_3_dpdx_coarse(koi_f32_3 v) { (void)v; koi_f32_3 r = {0}; return r; }
static inline koi_f32_4 koi_f32_4_dpdx_coarse(koi_f32_4 v) { (void)v; koi_f32_4 r = {0}; return r; }
static inline float koi_f32_dpdy_coarse(float v) { (void)v; return 0; }
static inline koi_f32_2 koi_f32_2_dpdy_coarse(koi_f32_2 v) { (void)v; koi_f32_2 r = {0}; return r; }
static inline koi_f32_3 koi_f32_3_dpdy_coarse(koi_f32_3 v) { (void)v; koi_f32_3 r = {0}; return r; }
static inline koi_f32_4 koi_f32_4_dpdy_coarse(koi_f32_4 v) { (void)v; koi_f32_4 r = {0}; return r; }
static inline float koi_f32_fwidth_coarse(float v) { (void)v; return 0; }
static inline koi_f32_2 koi_f32_2_fwidth_coarse(koi_f32_2 v) { (void)v; koi_f32_2 r = {0}; return r; }
static inline koi_f32_3 koi_f32_3_fwidth_coarse(koi_f32_3 v) { (void)v; koi_f32_3 r = {0}; return r; }
static inline koi_f32_4 koi_f32_4_fwidth_coarse(koi_f32_4 v) { (void)v; koi_f32_4 r = {0}; return r; }
static inline float koi_f32_dpdx_fine(float v) { (void)v; return 0; }
static inline koi_f32_2 koi_f32_2_dpdx_fine(koi_f32_2 v) { (void)v; koi_f32_2 r = {0}; return r; }
static inline koi_f32_3 koi_f32_3_dpdx_fine(koi_f32_3 v) { (void)v; koi_f32_3 r = {0}; return r; }
static inline koi_f32_4 koi_f32_4_dpdx_fine(koi_f32_4 v) { (void)v; koi_f32_4 r = {0}; return r; }
static inline float koi_f32_dpdy_fine(float v) { (void)v; return 0; }
static inline koi_f32_2 koi_f32_2_dpdy_fine(koi_f32_2 v) { (void)v; koi_f32_2 r = {0}; return r; }
static inline koi_f32_3 koi_f32_3_dpdy_fine(koi_f32_3 v) { (void)v; koi_f32_3 r = {0}; return r; }
static inline koi_f32_4 koi_f32_4_dpdy_fine(koi_f32_4 v) { (void)v; koi_f32_4 r = {0}; return r; }
static inline float koi_f32_fwidth_fine(float v) { (void)v; return 0; }
static inline koi_f32_2 koi_f32_2_fwidth_fine(koi_f32_2 v) { (void)v; koi_f32_2 r = {0}; return r; }
static inline koi_f32_3 koi_f32_3_fwidth_fine(koi_f32_3 v) { (void)v; koi_f32_3 r = {0}; return r; }
static inline koi_f32_4 koi_f32_4_fwidth_fine(koi_f32_4 v) { (void)v; koi_f32_4 r = {0}; return r; }
#endif

#define KOI__DERIV(op, v) _Generic((v), float: koi_f32_##op, koi_f32_2: koi_f32_2_##op, \
                                    koi_f32_3: koi_f32_3_##op, koi_f32_4: koi_f32_4_##op)(v)
#define koi_dpdx(v) KOI__DERIV(dpdx, v)
#define koi_dpdy(v) KOI__DERIV(dpdy, v)
#define koi_fwidth(v) KOI__DERIV(fwidth, v)
#define koi_dpdx_coarse(v) KOI__DERIV(dpdx_coarse, v)
#define koi_dpdy_coarse(v) KOI__DERIV(dpdy_coarse, v)
#define koi_fwidth_coarse(v) KOI__DERIV(fwidth_coarse, v)
#define koi_dpdx_fine(v) KOI__DERIV(dpdx_fine, v)
#define koi_dpdy_fine(v) KOI__DERIV(dpdy_fine, v)
#define koi_fwidth_fine(v) KOI__DERIV(fwidth_fine, v)

#ifdef __KOI_DEVICE__
KOI__INTRINSIC("discard") void koi_discard(void);
#else
static inline void koi_discard(void) {}
#endif

/* ------------------------------------------------------------- packed formats */
typedef struct koi_unorm8x4 { unsigned bits; } koi_unorm8x4;
typedef struct koi_snorm8x4 { unsigned bits; } koi_snorm8x4;
typedef struct koi_unorm16x2 { unsigned bits; } koi_unorm16x2;
typedef struct koi_snorm16x2 { unsigned bits; } koi_snorm16x2;
typedef struct koi_unorm16x4 { _Alignas(8) unsigned bits[2]; } koi_unorm16x4;
typedef struct koi_snorm16x4 { _Alignas(8) unsigned bits[2]; } koi_snorm16x4;
typedef struct koi_unorm10_10_10_2 { unsigned bits; } koi_unorm10_10_10_2;
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("unpack4x8unorm($0)") koi_f32_4 koi_unorm8x4_unpack(koi_unorm8x4 p);
KOI__INTRINSIC("pack4x8unorm($0)") koi_unorm8x4 koi_unorm8x4_pack(koi_f32_4 v);
KOI__INTRINSIC("unpack4x8snorm($0)") koi_f32_4 koi_snorm8x4_unpack(koi_snorm8x4 p);
KOI__INTRINSIC("pack4x8snorm($0)") koi_snorm8x4 koi_snorm8x4_pack(koi_f32_4 v);
KOI__INTRINSIC("unpack2x16unorm($0)") koi_f32_2 koi_unorm16x2_unpack(koi_unorm16x2 p);
KOI__INTRINSIC("pack2x16unorm($0)") koi_unorm16x2 koi_unorm16x2_pack(koi_f32_2 v);
KOI__INTRINSIC("unpack2x16snorm($0)") koi_f32_2 koi_snorm16x2_unpack(koi_snorm16x2 p);
KOI__INTRINSIC("pack2x16snorm($0)") koi_snorm16x2 koi_snorm16x2_pack(koi_f32_2 v);
KOI__INTRINSIC("vec4<f32>(unpack2x16unorm($0.x), unpack2x16unorm($0.y))") koi_f32_4 koi_unorm16x4_unpack(koi_unorm16x4 p);
KOI__INTRINSIC("vec2<u32>(pack2x16unorm($0.xy), pack2x16unorm($0.zw))") koi_unorm16x4 koi_unorm16x4_pack(koi_f32_4 v);
KOI__INTRINSIC("vec4<f32>(unpack2x16snorm($0.x), unpack2x16snorm($0.y))") koi_f32_4 koi_snorm16x4_unpack(koi_snorm16x4 p);
KOI__INTRINSIC("vec2<u32>(pack2x16snorm($0.xy), pack2x16snorm($0.zw))") koi_snorm16x4 koi_snorm16x4_pack(koi_f32_4 v);
KOI__INTRINSIC("(vec4<f32>(vec4<u32>($0 & 1023u, ($0 >> 10u) & 1023u, ($0 >> 20u) & 1023u, $0 >> 30u)) / vec4<f32>(1023.0f, 1023.0f, 1023.0f, 3.0f))") koi_f32_4 koi_unorm10_10_10_2_unpack(koi_unorm10_10_10_2 p);
KOI__INTRINSIC("dot(vec4<u32>(round(clamp($0, vec4<f32>(0.0f), vec4<f32>(1.0f)) * vec4<f32>(1023.0f, 1023.0f, 1023.0f, 3.0f))), vec4<u32>(1u, 1024u, 1048576u, 1073741824u))") koi_unorm10_10_10_2 koi_unorm10_10_10_2_pack(koi_f32_4 v);
#else
static inline float koi__clampf(float x, float lo, float hi) { return x < lo ? lo : x > hi ? hi : x; }
/* WGSL pack rounding: floor(0.5 + x) after scaling. */
static inline unsigned koi__packn(float x, float lo, float scale, unsigned mask) {
  float y = koi__clampf(x, lo, 1.0f) * scale;
  return (unsigned)(int)floorf(0.5f + y) & mask;
}
static inline float koi__unpacks(unsigned bits, unsigned width, float scale) {
  int v = (int)(bits << (32 - width)) >> (32 - width);
  float f = (float)v / scale;
  return f < -1.0f ? -1.0f : f;
}
static inline koi_f32_4 koi_unorm8x4_unpack(koi_unorm8x4 p) { koi_f32_4 r = {(float)((p.bits >> 0) & 0xffu) / 255.0f, (float)((p.bits >> 8) & 0xffu) / 255.0f, (float)((p.bits >> 16) & 0xffu) / 255.0f, (float)((p.bits >> 24) & 0xffu) / 255.0f}; return r; }
static inline koi_unorm8x4 koi_unorm8x4_pack(koi_f32_4 v) { koi_unorm8x4 r = {(koi__packn(v.x, 0.0f, 255.0f, 0xffu) << 0) | (koi__packn(v.y, 0.0f, 255.0f, 0xffu) << 8) | (koi__packn(v.z, 0.0f, 255.0f, 0xffu) << 16) | (koi__packn(v.w, 0.0f, 255.0f, 0xffu) << 24)}; return r; }
static inline koi_f32_4 koi_snorm8x4_unpack(koi_snorm8x4 p) { koi_f32_4 r = {koi__unpacks(p.bits >> 0, 8, 127.0f), koi__unpacks(p.bits >> 8, 8, 127.0f), koi__unpacks(p.bits >> 16, 8, 127.0f), koi__unpacks(p.bits >> 24, 8, 127.0f)}; return r; }
static inline koi_snorm8x4 koi_snorm8x4_pack(koi_f32_4 v) { koi_snorm8x4 r = {(koi__packn(v.x, -1.0f, 127.0f, 0xffu) << 0) | (koi__packn(v.y, -1.0f, 127.0f, 0xffu) << 8) | (koi__packn(v.z, -1.0f, 127.0f, 0xffu) << 16) | (koi__packn(v.w, -1.0f, 127.0f, 0xffu) << 24)}; return r; }
static inline koi_f32_2 koi_unorm16x2_unpack(koi_unorm16x2 p) { koi_f32_2 r = {(float)((p.bits >> 0) & 0xffffu) / 65535.0f, (float)((p.bits >> 16) & 0xffffu) / 65535.0f}; return r; }
static inline koi_unorm16x2 koi_unorm16x2_pack(koi_f32_2 v) { koi_unorm16x2 r = {(koi__packn(v.x, 0.0f, 65535.0f, 0xffffu) << 0) | (koi__packn(v.y, 0.0f, 65535.0f, 0xffffu) << 16)}; return r; }
static inline koi_f32_2 koi_snorm16x2_unpack(koi_snorm16x2 p) { koi_f32_2 r = {koi__unpacks(p.bits >> 0, 16, 32767.0f), koi__unpacks(p.bits >> 16, 16, 32767.0f)}; return r; }
static inline koi_snorm16x2 koi_snorm16x2_pack(koi_f32_2 v) { koi_snorm16x2 r = {(koi__packn(v.x, -1.0f, 32767.0f, 0xffffu) << 0) | (koi__packn(v.y, -1.0f, 32767.0f, 0xffffu) << 16)}; return r; }
static inline koi_f32_4 koi_unorm16x4_unpack(koi_unorm16x4 p) { koi_f32_4 r = {(float)((p.bits[0] >> 0) & 0xffffu) / 65535.0f, (float)((p.bits[0] >> 16) & 0xffffu) / 65535.0f, (float)((p.bits[1] >> 0) & 0xffffu) / 65535.0f, (float)((p.bits[1] >> 16) & 0xffffu) / 65535.0f}; return r; }
static inline koi_unorm16x4 koi_unorm16x4_pack(koi_f32_4 v) { koi_unorm16x4 r = {{(koi__packn(v.x, 0.0f, 65535.0f, 0xffffu) | (koi__packn(v.y, 0.0f, 65535.0f, 0xffffu) << 16)), (koi__packn(v.z, 0.0f, 65535.0f, 0xffffu) | (koi__packn(v.w, 0.0f, 65535.0f, 0xffffu) << 16))}}; return r; }
static inline koi_f32_4 koi_snorm16x4_unpack(koi_snorm16x4 p) { koi_f32_4 r = {koi__unpacks(p.bits[0] >> 0, 16, 32767.0f), koi__unpacks(p.bits[0] >> 16, 16, 32767.0f), koi__unpacks(p.bits[1] >> 0, 16, 32767.0f), koi__unpacks(p.bits[1] >> 16, 16, 32767.0f)}; return r; }
static inline koi_snorm16x4 koi_snorm16x4_pack(koi_f32_4 v) { koi_snorm16x4 r = {{(koi__packn(v.x, -1.0f, 32767.0f, 0xffffu) | (koi__packn(v.y, -1.0f, 32767.0f, 0xffffu) << 16)), (koi__packn(v.z, -1.0f, 32767.0f, 0xffffu) | (koi__packn(v.w, -1.0f, 32767.0f, 0xffffu) << 16))}}; return r; }
static inline koi_f32_4 koi_unorm10_10_10_2_unpack(koi_unorm10_10_10_2 p) { koi_f32_4 r = {(float)(p.bits & 1023u) / 1023.0f, (float)((p.bits >> 10) & 1023u) / 1023.0f, (float)((p.bits >> 20) & 1023u) / 1023.0f, (float)(p.bits >> 30) / 3.0f}; return r; }
static inline koi_unorm10_10_10_2 koi_unorm10_10_10_2_pack(koi_f32_4 v) { koi_unorm10_10_10_2 r = {koi__packn(v.x, 0.0f, 1023.0f, 1023u) | (koi__packn(v.y, 0.0f, 1023.0f, 1023u) << 10) | (koi__packn(v.z, 0.0f, 1023.0f, 1023u) << 20) | (koi__packn(v.w, 0.0f, 3.0f, 3u) << 30)}; return r; }
#endif

/* ------------------------------------------------------------- vertex fields */
/* Storage types of the vertex formats, for koi_vertex_field(fmt): each a
 * struct holding v (an array for vector formats), laid out as the format. */
typedef struct koi_vertex_uint8 { unsigned char v; } koi_vertex_uint8;
typedef struct koi_vertex_uint8x2 { _Alignas(2) unsigned char v[2]; } koi_vertex_uint8x2;
typedef struct koi_vertex_uint8x4 { _Alignas(4) unsigned char v[4]; } koi_vertex_uint8x4;
typedef struct koi_vertex_sint8 { signed char v; } koi_vertex_sint8;
typedef struct koi_vertex_sint8x2 { _Alignas(2) signed char v[2]; } koi_vertex_sint8x2;
typedef struct koi_vertex_sint8x4 { _Alignas(4) signed char v[4]; } koi_vertex_sint8x4;
typedef struct koi_vertex_unorm8 { unsigned char v; } koi_vertex_unorm8;
typedef struct koi_vertex_unorm8x2 { _Alignas(2) unsigned char v[2]; } koi_vertex_unorm8x2;
typedef struct koi_vertex_unorm8x4 { _Alignas(4) unsigned char v[4]; } koi_vertex_unorm8x4;
typedef struct koi_vertex_snorm8 { signed char v; } koi_vertex_snorm8;
typedef struct koi_vertex_snorm8x2 { _Alignas(2) signed char v[2]; } koi_vertex_snorm8x2;
typedef struct koi_vertex_snorm8x4 { _Alignas(4) signed char v[4]; } koi_vertex_snorm8x4;
typedef struct koi_vertex_uint16 { unsigned short v; } koi_vertex_uint16;
typedef struct koi_vertex_uint16x2 { _Alignas(4) unsigned short v[2]; } koi_vertex_uint16x2;
typedef struct koi_vertex_uint16x4 { _Alignas(4) unsigned short v[4]; } koi_vertex_uint16x4;
typedef struct koi_vertex_sint16 { short v; } koi_vertex_sint16;
typedef struct koi_vertex_sint16x2 { _Alignas(4) short v[2]; } koi_vertex_sint16x2;
typedef struct koi_vertex_sint16x4 { _Alignas(4) short v[4]; } koi_vertex_sint16x4;
typedef struct koi_vertex_unorm16 { unsigned short v; } koi_vertex_unorm16;
typedef struct koi_vertex_unorm16x2 { _Alignas(4) unsigned short v[2]; } koi_vertex_unorm16x2;
typedef struct koi_vertex_unorm16x4 { _Alignas(4) unsigned short v[4]; } koi_vertex_unorm16x4;
typedef struct koi_vertex_snorm16 { short v; } koi_vertex_snorm16;
typedef struct koi_vertex_snorm16x2 { _Alignas(4) short v[2]; } koi_vertex_snorm16x2;
typedef struct koi_vertex_snorm16x4 { _Alignas(4) short v[4]; } koi_vertex_snorm16x4;
typedef struct koi_vertex_float16 { koi_f16 v; } koi_vertex_float16;
typedef struct koi_vertex_float16x2 { _Alignas(4) koi_f16 v[2]; } koi_vertex_float16x2;
typedef struct koi_vertex_float16x4 { _Alignas(4) koi_f16 v[4]; } koi_vertex_float16x4;
typedef struct koi_vertex_float32 { float v; } koi_vertex_float32;
typedef struct koi_vertex_float32x2 { _Alignas(4) float v[2]; } koi_vertex_float32x2;
typedef struct koi_vertex_float32x3 { _Alignas(4) float v[3]; } koi_vertex_float32x3;
typedef struct koi_vertex_float32x4 { _Alignas(4) float v[4]; } koi_vertex_float32x4;
typedef struct koi_vertex_uint32 { unsigned v; } koi_vertex_uint32;
typedef struct koi_vertex_uint32x2 { _Alignas(4) unsigned v[2]; } koi_vertex_uint32x2;
typedef struct koi_vertex_uint32x3 { _Alignas(4) unsigned v[3]; } koi_vertex_uint32x3;
typedef struct koi_vertex_uint32x4 { _Alignas(4) unsigned v[4]; } koi_vertex_uint32x4;
typedef struct koi_vertex_sint32 { int v; } koi_vertex_sint32;
typedef struct koi_vertex_sint32x2 { _Alignas(4) int v[2]; } koi_vertex_sint32x2;
typedef struct koi_vertex_sint32x3 { _Alignas(4) int v[3]; } koi_vertex_sint32x3;
typedef struct koi_vertex_sint32x4 { _Alignas(4) int v[4]; } koi_vertex_sint32x4;
typedef struct koi_vertex_unorm10_10_10_2 { unsigned v; } koi_vertex_unorm10_10_10_2;
typedef struct koi_vertex_unorm8x4_bgra { _Alignas(4) unsigned char v[4]; } koi_vertex_unorm8x4_bgra;
typedef struct koi_vertex_snorm10_10_10_2 { unsigned v; } koi_vertex_snorm10_10_10_2;
#ifdef __KOI_DEVICE__
#  define koi_vertex_field(fmt) __attribute__((koi_vertex_format(#fmt))) koi_vertex_##fmt
#else
#  define koi_vertex_field(fmt) koi_vertex_##fmt
#endif
/* koi_vertex_unpack(r.field): the value of a koi_vertex_field member,
 * converted as the GPU converts the format (in a shader, the attribute). */
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("$0") unsigned koi_vertex_uint8_unpack(koi_vertex_uint8 x);
KOI__INTRINSIC("$0") koi_u32_2 koi_vertex_uint8x2_unpack(koi_vertex_uint8x2 x);
KOI__INTRINSIC("$0") koi_u32_4 koi_vertex_uint8x4_unpack(koi_vertex_uint8x4 x);
KOI__INTRINSIC("$0") int koi_vertex_sint8_unpack(koi_vertex_sint8 x);
KOI__INTRINSIC("$0") koi_i32_2 koi_vertex_sint8x2_unpack(koi_vertex_sint8x2 x);
KOI__INTRINSIC("$0") koi_i32_4 koi_vertex_sint8x4_unpack(koi_vertex_sint8x4 x);
KOI__INTRINSIC("$0") float koi_vertex_unorm8_unpack(koi_vertex_unorm8 x);
KOI__INTRINSIC("$0") koi_f32_2 koi_vertex_unorm8x2_unpack(koi_vertex_unorm8x2 x);
KOI__INTRINSIC("$0") koi_f32_4 koi_vertex_unorm8x4_unpack(koi_vertex_unorm8x4 x);
KOI__INTRINSIC("$0") float koi_vertex_snorm8_unpack(koi_vertex_snorm8 x);
KOI__INTRINSIC("$0") koi_f32_2 koi_vertex_snorm8x2_unpack(koi_vertex_snorm8x2 x);
KOI__INTRINSIC("$0") koi_f32_4 koi_vertex_snorm8x4_unpack(koi_vertex_snorm8x4 x);
KOI__INTRINSIC("$0") unsigned koi_vertex_uint16_unpack(koi_vertex_uint16 x);
KOI__INTRINSIC("$0") koi_u32_2 koi_vertex_uint16x2_unpack(koi_vertex_uint16x2 x);
KOI__INTRINSIC("$0") koi_u32_4 koi_vertex_uint16x4_unpack(koi_vertex_uint16x4 x);
KOI__INTRINSIC("$0") int koi_vertex_sint16_unpack(koi_vertex_sint16 x);
KOI__INTRINSIC("$0") koi_i32_2 koi_vertex_sint16x2_unpack(koi_vertex_sint16x2 x);
KOI__INTRINSIC("$0") koi_i32_4 koi_vertex_sint16x4_unpack(koi_vertex_sint16x4 x);
KOI__INTRINSIC("$0") float koi_vertex_unorm16_unpack(koi_vertex_unorm16 x);
KOI__INTRINSIC("$0") koi_f32_2 koi_vertex_unorm16x2_unpack(koi_vertex_unorm16x2 x);
KOI__INTRINSIC("$0") koi_f32_4 koi_vertex_unorm16x4_unpack(koi_vertex_unorm16x4 x);
KOI__INTRINSIC("$0") float koi_vertex_snorm16_unpack(koi_vertex_snorm16 x);
KOI__INTRINSIC("$0") koi_f32_2 koi_vertex_snorm16x2_unpack(koi_vertex_snorm16x2 x);
KOI__INTRINSIC("$0") koi_f32_4 koi_vertex_snorm16x4_unpack(koi_vertex_snorm16x4 x);
KOI__INTRINSIC("$0") float koi_vertex_float16_unpack(koi_vertex_float16 x);
KOI__INTRINSIC("$0") koi_f32_2 koi_vertex_float16x2_unpack(koi_vertex_float16x2 x);
KOI__INTRINSIC("$0") koi_f32_4 koi_vertex_float16x4_unpack(koi_vertex_float16x4 x);
KOI__INTRINSIC("$0") float koi_vertex_float32_unpack(koi_vertex_float32 x);
KOI__INTRINSIC("$0") koi_f32_2 koi_vertex_float32x2_unpack(koi_vertex_float32x2 x);
KOI__INTRINSIC("$0") koi_f32_3 koi_vertex_float32x3_unpack(koi_vertex_float32x3 x);
KOI__INTRINSIC("$0") koi_f32_4 koi_vertex_float32x4_unpack(koi_vertex_float32x4 x);
KOI__INTRINSIC("$0") unsigned koi_vertex_uint32_unpack(koi_vertex_uint32 x);
KOI__INTRINSIC("$0") koi_u32_2 koi_vertex_uint32x2_unpack(koi_vertex_uint32x2 x);
KOI__INTRINSIC("$0") koi_u32_3 koi_vertex_uint32x3_unpack(koi_vertex_uint32x3 x);
KOI__INTRINSIC("$0") koi_u32_4 koi_vertex_uint32x4_unpack(koi_vertex_uint32x4 x);
KOI__INTRINSIC("$0") int koi_vertex_sint32_unpack(koi_vertex_sint32 x);
KOI__INTRINSIC("$0") koi_i32_2 koi_vertex_sint32x2_unpack(koi_vertex_sint32x2 x);
KOI__INTRINSIC("$0") koi_i32_3 koi_vertex_sint32x3_unpack(koi_vertex_sint32x3 x);
KOI__INTRINSIC("$0") koi_i32_4 koi_vertex_sint32x4_unpack(koi_vertex_sint32x4 x);
KOI__INTRINSIC("$0") koi_f32_4 koi_vertex_unorm10_10_10_2_unpack(koi_vertex_unorm10_10_10_2 x);
KOI__INTRINSIC("$0") koi_f32_4 koi_vertex_unorm8x4_bgra_unpack(koi_vertex_unorm8x4_bgra x);
KOI__INTRINSIC("$0") koi_f32_4 koi_vertex_snorm10_10_10_2_unpack(koi_vertex_snorm10_10_10_2 x);
#else
static inline unsigned koi_vertex_uint8_unpack(koi_vertex_uint8 x) { return (unsigned)x.v; }
static inline koi_u32_2 koi_vertex_uint8x2_unpack(koi_vertex_uint8x2 x) { koi_u32_2 r = {(unsigned)x.v[0], (unsigned)x.v[1]}; return r; }
static inline koi_u32_4 koi_vertex_uint8x4_unpack(koi_vertex_uint8x4 x) { koi_u32_4 r = {(unsigned)x.v[0], (unsigned)x.v[1], (unsigned)x.v[2], (unsigned)x.v[3]}; return r; }
static inline int koi_vertex_sint8_unpack(koi_vertex_sint8 x) { return (int)x.v; }
static inline koi_i32_2 koi_vertex_sint8x2_unpack(koi_vertex_sint8x2 x) { koi_i32_2 r = {(int)x.v[0], (int)x.v[1]}; return r; }
static inline koi_i32_4 koi_vertex_sint8x4_unpack(koi_vertex_sint8x4 x) { koi_i32_4 r = {(int)x.v[0], (int)x.v[1], (int)x.v[2], (int)x.v[3]}; return r; }
static inline float koi_vertex_unorm8_unpack(koi_vertex_unorm8 x) { return (float)x.v / 255.0f; }
static inline koi_f32_2 koi_vertex_unorm8x2_unpack(koi_vertex_unorm8x2 x) { koi_f32_2 r = {(float)x.v[0] / 255.0f, (float)x.v[1] / 255.0f}; return r; }
static inline koi_f32_4 koi_vertex_unorm8x4_unpack(koi_vertex_unorm8x4 x) { koi_f32_4 r = {(float)x.v[0] / 255.0f, (float)x.v[1] / 255.0f, (float)x.v[2] / 255.0f, (float)x.v[3] / 255.0f}; return r; }
static inline float koi_vertex_snorm8_unpack(koi_vertex_snorm8 x) { return koi__clampf((float)x.v / 127.0f, -1.0f, 1.0f); }
static inline koi_f32_2 koi_vertex_snorm8x2_unpack(koi_vertex_snorm8x2 x) { koi_f32_2 r = {koi__clampf((float)x.v[0] / 127.0f, -1.0f, 1.0f), koi__clampf((float)x.v[1] / 127.0f, -1.0f, 1.0f)}; return r; }
static inline koi_f32_4 koi_vertex_snorm8x4_unpack(koi_vertex_snorm8x4 x) { koi_f32_4 r = {koi__clampf((float)x.v[0] / 127.0f, -1.0f, 1.0f), koi__clampf((float)x.v[1] / 127.0f, -1.0f, 1.0f), koi__clampf((float)x.v[2] / 127.0f, -1.0f, 1.0f), koi__clampf((float)x.v[3] / 127.0f, -1.0f, 1.0f)}; return r; }
static inline unsigned koi_vertex_uint16_unpack(koi_vertex_uint16 x) { return (unsigned)x.v; }
static inline koi_u32_2 koi_vertex_uint16x2_unpack(koi_vertex_uint16x2 x) { koi_u32_2 r = {(unsigned)x.v[0], (unsigned)x.v[1]}; return r; }
static inline koi_u32_4 koi_vertex_uint16x4_unpack(koi_vertex_uint16x4 x) { koi_u32_4 r = {(unsigned)x.v[0], (unsigned)x.v[1], (unsigned)x.v[2], (unsigned)x.v[3]}; return r; }
static inline int koi_vertex_sint16_unpack(koi_vertex_sint16 x) { return (int)x.v; }
static inline koi_i32_2 koi_vertex_sint16x2_unpack(koi_vertex_sint16x2 x) { koi_i32_2 r = {(int)x.v[0], (int)x.v[1]}; return r; }
static inline koi_i32_4 koi_vertex_sint16x4_unpack(koi_vertex_sint16x4 x) { koi_i32_4 r = {(int)x.v[0], (int)x.v[1], (int)x.v[2], (int)x.v[3]}; return r; }
static inline float koi_vertex_unorm16_unpack(koi_vertex_unorm16 x) { return (float)x.v / 65535.0f; }
static inline koi_f32_2 koi_vertex_unorm16x2_unpack(koi_vertex_unorm16x2 x) { koi_f32_2 r = {(float)x.v[0] / 65535.0f, (float)x.v[1] / 65535.0f}; return r; }
static inline koi_f32_4 koi_vertex_unorm16x4_unpack(koi_vertex_unorm16x4 x) { koi_f32_4 r = {(float)x.v[0] / 65535.0f, (float)x.v[1] / 65535.0f, (float)x.v[2] / 65535.0f, (float)x.v[3] / 65535.0f}; return r; }
static inline float koi_vertex_snorm16_unpack(koi_vertex_snorm16 x) { return koi__clampf((float)x.v / 32767.0f, -1.0f, 1.0f); }
static inline koi_f32_2 koi_vertex_snorm16x2_unpack(koi_vertex_snorm16x2 x) { koi_f32_2 r = {koi__clampf((float)x.v[0] / 32767.0f, -1.0f, 1.0f), koi__clampf((float)x.v[1] / 32767.0f, -1.0f, 1.0f)}; return r; }
static inline koi_f32_4 koi_vertex_snorm16x4_unpack(koi_vertex_snorm16x4 x) { koi_f32_4 r = {koi__clampf((float)x.v[0] / 32767.0f, -1.0f, 1.0f), koi__clampf((float)x.v[1] / 32767.0f, -1.0f, 1.0f), koi__clampf((float)x.v[2] / 32767.0f, -1.0f, 1.0f), koi__clampf((float)x.v[3] / 32767.0f, -1.0f, 1.0f)}; return r; }
static inline float koi_vertex_float16_unpack(koi_vertex_float16 x) { return koi_f16_to_f32(x.v); }
static inline koi_f32_2 koi_vertex_float16x2_unpack(koi_vertex_float16x2 x) { koi_f32_2 r = {koi_f16_to_f32(x.v[0]), koi_f16_to_f32(x.v[1])}; return r; }
static inline koi_f32_4 koi_vertex_float16x4_unpack(koi_vertex_float16x4 x) { koi_f32_4 r = {koi_f16_to_f32(x.v[0]), koi_f16_to_f32(x.v[1]), koi_f16_to_f32(x.v[2]), koi_f16_to_f32(x.v[3])}; return r; }
static inline float koi_vertex_float32_unpack(koi_vertex_float32 x) { return x.v; }
static inline koi_f32_2 koi_vertex_float32x2_unpack(koi_vertex_float32x2 x) { koi_f32_2 r = {x.v[0], x.v[1]}; return r; }
static inline koi_f32_3 koi_vertex_float32x3_unpack(koi_vertex_float32x3 x) { koi_f32_3 r = {x.v[0], x.v[1], x.v[2]}; return r; }
static inline koi_f32_4 koi_vertex_float32x4_unpack(koi_vertex_float32x4 x) { koi_f32_4 r = {x.v[0], x.v[1], x.v[2], x.v[3]}; return r; }
static inline unsigned koi_vertex_uint32_unpack(koi_vertex_uint32 x) { return (unsigned)x.v; }
static inline koi_u32_2 koi_vertex_uint32x2_unpack(koi_vertex_uint32x2 x) { koi_u32_2 r = {(unsigned)x.v[0], (unsigned)x.v[1]}; return r; }
static inline koi_u32_3 koi_vertex_uint32x3_unpack(koi_vertex_uint32x3 x) { koi_u32_3 r = {(unsigned)x.v[0], (unsigned)x.v[1], (unsigned)x.v[2]}; return r; }
static inline koi_u32_4 koi_vertex_uint32x4_unpack(koi_vertex_uint32x4 x) { koi_u32_4 r = {(unsigned)x.v[0], (unsigned)x.v[1], (unsigned)x.v[2], (unsigned)x.v[3]}; return r; }
static inline int koi_vertex_sint32_unpack(koi_vertex_sint32 x) { return (int)x.v; }
static inline koi_i32_2 koi_vertex_sint32x2_unpack(koi_vertex_sint32x2 x) { koi_i32_2 r = {(int)x.v[0], (int)x.v[1]}; return r; }
static inline koi_i32_3 koi_vertex_sint32x3_unpack(koi_vertex_sint32x3 x) { koi_i32_3 r = {(int)x.v[0], (int)x.v[1], (int)x.v[2]}; return r; }
static inline koi_i32_4 koi_vertex_sint32x4_unpack(koi_vertex_sint32x4 x) { koi_i32_4 r = {(int)x.v[0], (int)x.v[1], (int)x.v[2], (int)x.v[3]}; return r; }
static inline koi_f32_4 koi_vertex_unorm10_10_10_2_unpack(koi_vertex_unorm10_10_10_2 x) { koi_f32_4 r = {(float)(x.v & 1023u) / 1023.0f, (float)((x.v >> 10) & 1023u) / 1023.0f, (float)((x.v >> 20) & 1023u) / 1023.0f, (float)(x.v >> 30) / 3.0f}; return r; }
static inline koi_f32_4 koi_vertex_unorm8x4_bgra_unpack(koi_vertex_unorm8x4_bgra x) { koi_f32_4 r = {x.v[2] / 255.0f, x.v[1] / 255.0f, x.v[0] / 255.0f, x.v[3] / 255.0f}; return r; }
static inline koi_f32_4 koi_vertex_snorm10_10_10_2_unpack(koi_vertex_snorm10_10_10_2 x) { koi_f32_4 r = {koi__clampf((float)((int)(x.v << 22) >> 22) / 511.0f, -1.0f, 1.0f), koi__clampf((float)((int)(x.v << 12) >> 22) / 511.0f, -1.0f, 1.0f), koi__clampf((float)((int)(x.v << 2) >> 22) / 511.0f, -1.0f, 1.0f), koi__clampf((float)((int)x.v >> 30), -1.0f, 1.0f)}; return r; }
#endif
#define koi_vertex_unpack(x) _Generic((x), \
    koi_vertex_uint8: koi_vertex_uint8_unpack, \
    koi_vertex_uint8x2: koi_vertex_uint8x2_unpack, \
    koi_vertex_uint8x4: koi_vertex_uint8x4_unpack, \
    koi_vertex_sint8: koi_vertex_sint8_unpack, \
    koi_vertex_sint8x2: koi_vertex_sint8x2_unpack, \
    koi_vertex_sint8x4: koi_vertex_sint8x4_unpack, \
    koi_vertex_unorm8: koi_vertex_unorm8_unpack, \
    koi_vertex_unorm8x2: koi_vertex_unorm8x2_unpack, \
    koi_vertex_unorm8x4: koi_vertex_unorm8x4_unpack, \
    koi_vertex_snorm8: koi_vertex_snorm8_unpack, \
    koi_vertex_snorm8x2: koi_vertex_snorm8x2_unpack, \
    koi_vertex_snorm8x4: koi_vertex_snorm8x4_unpack, \
    koi_vertex_uint16: koi_vertex_uint16_unpack, \
    koi_vertex_uint16x2: koi_vertex_uint16x2_unpack, \
    koi_vertex_uint16x4: koi_vertex_uint16x4_unpack, \
    koi_vertex_sint16: koi_vertex_sint16_unpack, \
    koi_vertex_sint16x2: koi_vertex_sint16x2_unpack, \
    koi_vertex_sint16x4: koi_vertex_sint16x4_unpack, \
    koi_vertex_unorm16: koi_vertex_unorm16_unpack, \
    koi_vertex_unorm16x2: koi_vertex_unorm16x2_unpack, \
    koi_vertex_unorm16x4: koi_vertex_unorm16x4_unpack, \
    koi_vertex_snorm16: koi_vertex_snorm16_unpack, \
    koi_vertex_snorm16x2: koi_vertex_snorm16x2_unpack, \
    koi_vertex_snorm16x4: koi_vertex_snorm16x4_unpack, \
    koi_vertex_float16: koi_vertex_float16_unpack, \
    koi_vertex_float16x2: koi_vertex_float16x2_unpack, \
    koi_vertex_float16x4: koi_vertex_float16x4_unpack, \
    koi_vertex_float32: koi_vertex_float32_unpack, \
    koi_vertex_float32x2: koi_vertex_float32x2_unpack, \
    koi_vertex_float32x3: koi_vertex_float32x3_unpack, \
    koi_vertex_float32x4: koi_vertex_float32x4_unpack, \
    koi_vertex_uint32: koi_vertex_uint32_unpack, \
    koi_vertex_uint32x2: koi_vertex_uint32x2_unpack, \
    koi_vertex_uint32x3: koi_vertex_uint32x3_unpack, \
    koi_vertex_uint32x4: koi_vertex_uint32x4_unpack, \
    koi_vertex_sint32: koi_vertex_sint32_unpack, \
    koi_vertex_sint32x2: koi_vertex_sint32x2_unpack, \
    koi_vertex_sint32x3: koi_vertex_sint32x3_unpack, \
    koi_vertex_sint32x4: koi_vertex_sint32x4_unpack, \
    koi_vertex_unorm10_10_10_2: koi_vertex_unorm10_10_10_2_unpack, \
    koi_vertex_unorm8x4_bgra: koi_vertex_unorm8x4_bgra_unpack, \
    koi_vertex_snorm10_10_10_2: koi_vertex_snorm10_10_10_2_unpack)(x)
/* ---- END GENERATED graphics ---- */


#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------- keywords */
#ifdef __KOI_DEVICE__
#  define __device__   __attribute__((koi_device))
#  define __host__     __attribute__((koi_host))
#  define __compute__  __attribute__((koi_compute))
#  define koi_workgroup_size(x, y, z) __attribute__((koi_workgroup_size(x, y, z)))
#  define __workgroup__ static __attribute__((koi_workgroup))
#  define __vertex__   __attribute__((koi_vertex))
#  define __fragment__ __attribute__((koi_fragment))
#  define __instance__ __attribute__((koi_instance))
#  define __position__ __attribute__((koi_position))
#  define __flat__     __attribute__((koi_flat))
#  define __linear__   __attribute__((koi_linear))
#  define __perspective__ __attribute__((koi_perspective))
#  define __centroid__ __attribute__((koi_centroid))
#  define __sample__   __attribute__((koi_sample))
#  define __invariant__ __attribute__((koi_invariant))
#  define __frag_depth__ __attribute__((koi_frag_depth))
#  define __sample_mask__ __attribute__((koi_sample_mask))
#  define __texture_format__(fmt) __attribute__((koi_texture_format(#fmt)))
#  define koi_texture_type(dim, sample) __attribute__((koi_texture_type(#dim "," #sample)))
#  define koi_storage_texture_type(dim, ...) __attribute__((koi_storage_texture_type(#dim "," #__VA_ARGS__)))
#  define koi_sampler_type(kind) __attribute__((koi_sampler_type(#kind)))
#  define __arena__    __attribute__((koi_arena))
#else
/* Host pass: device-only bodies compile as ordinary (dead) host code. All
 * host/device misuse is diagnosed by the device pass, which sees the whole
 * translation unit. */
#  define __device__   __attribute__((unused))
#  define __host__
#  define __compute__  __attribute__((unused))
#  define koi_workgroup_size(x, y, z)
/* The CPU runtime runs a workgroup on one thread and zeroes section koi_wg
 * (Mach-O: __DATA,__koi_wg, thread-local zero-fill) before each workgroup. */
#  if defined(__ELF__) || defined(__EMSCRIPTEN__)
#    define __workgroup__ static _Thread_local __attribute__((section("koi_wg")))
#  elif defined(__APPLE__)
#    define __workgroup__ static _Thread_local __attribute__((section("__DATA,__koi_wg,thread_local_zerofill")))
#  else
#    define __workgroup__ static _Thread_local
#  endif
#  define __vertex__   __attribute__((unused))
#  define __fragment__ __attribute__((unused))
#  define __instance__
#  define __position__
#  define __flat__
#  define __linear__
#  define __perspective__
#  define __centroid__
#  define __sample__
#  define __invariant__
#  define __frag_depth__
#  define __sample_mask__
#  define __texture_format__(fmt)
#  define koi_texture_type(dim, sample)
#  define koi_storage_texture_type(dim, ...)
#  define koi_sampler_type(kind)
#  define __arena__
#endif

/* Namespaced keywords: an entry or device function for one backend's API
 * (__koiw_ WebGPU, __koiv_ Vulkan, __koim_ Metal, __koigles20_ OpenGL ES
 * 2.0). It is compiled for that backend only, whatever --koi-backends says,
 * and can use that backend's types and features; generic code (__compute__,
 * __device__) is compiled for every selected backend. One function may
 * carry the keywords of several backends. */
#ifdef __KOI_DEVICE__
#  define KOI__BK_ATTR(kind, bk) __attribute__((kind, koi_backend(bk)))
#else
#  define KOI__BK_ATTR(kind, bk) __attribute__((unused))
#endif
#define __koiw_compute__  KOI__BK_ATTR(koi_compute, "webgpu")
#define __koiw_vertex__   KOI__BK_ATTR(koi_vertex, "webgpu")
#define __koiw_fragment__ KOI__BK_ATTR(koi_fragment, "webgpu")
#define __koiw_device__   KOI__BK_ATTR(koi_device, "webgpu")
#define __koiv_compute__  KOI__BK_ATTR(koi_compute, "vulkan")
#define __koiv_vertex__   KOI__BK_ATTR(koi_vertex, "vulkan")
#define __koiv_fragment__ KOI__BK_ATTR(koi_fragment, "vulkan")
#define __koiv_device__   KOI__BK_ATTR(koi_device, "vulkan")
/* Vulkan's other shader stages, drawn with koiv_draw_tess and
 * koiv_draw_geometry (see "Tessellation and geometry shaders" below). */
#define __koiv_tess_control__ KOI__BK_ATTR(koi_tess_control, "vulkan")
#define __koiv_tess_eval__    KOI__BK_ATTR(koi_tess_eval, "vulkan")
#define __koiv_geometry__     KOI__BK_ATTR(koi_geometry, "vulkan")
#define __koiv_task__         KOI__BK_ATTR(koi_task, "vulkan")
#define __koiv_mesh__         KOI__BK_ATTR(koi_mesh, "vulkan")
#define __koim_compute__  KOI__BK_ATTR(koi_compute, "metal")
#define __koim_vertex__   KOI__BK_ATTR(koi_vertex, "metal")
#define __koim_fragment__ KOI__BK_ATTR(koi_fragment, "metal")
#define __koim_device__   KOI__BK_ATTR(koi_device, "metal")
#define __koim_object__   KOI__BK_ATTR(koi_task, "metal")
#define __koim_mesh__     KOI__BK_ATTR(koi_mesh, "metal")
#define __koim_tile__     KOI__BK_ATTR(koi_tile, "metal")
#define __koigles20_vertex__   KOI__BK_ATTR(koi_vertex, "gles20") /* (no compute on OpenGL ES 2.0) */
#define __koigles20_fragment__ KOI__BK_ATTR(koi_fragment, "gles20")
#define __koigles20_device__   KOI__BK_ATTR(koi_device, "gles20")

/* ------------------------------------------------------------- sizes */
/* 32-bit size and pointer-difference types, the same on the host and the
 * device, so they can be used in shared structs, buffers and kernel
 * parameters. size_t and ptrdiff_t are 64-bit on most hosts, and WebGPU has
 * no 64-bit integers. The difference of two device pointers converts to
 * koi_ptrdiff (koi_ptrdiff n = end - p;). */
typedef int koi_ptrdiff;
typedef unsigned koi_size;

/* ------------------------------------------------------------- built-ins */
/* Read-only values describing the current GPU invocation. Using them in host
 * code is a compile error. On the host they are thread-local variables in the
 * runtime, so device-only bodies still link. */
#ifdef __KOI_DEVICE__
#  define KOI__BUILTIN extern const
#elif defined(KOI_IMPLEMENTATION)
#  define KOI__BUILTIN extern _Thread_local /* the runtime sets them */
#else
#  define KOI__BUILTIN extern _Thread_local const
#endif
KOI__BUILTIN koi_u32_3 __koi_builtin_global_id;
KOI__BUILTIN koi_u32_3 __koi_builtin_local_id;
KOI__BUILTIN koi_u32_3 __koi_builtin_workgroup_id;
KOI__BUILTIN koi_u32_3 __koi_builtin_num_workgroups;
KOI__BUILTIN unsigned __koi_builtin_local_index;
#define koi_global_id     __koi_builtin_global_id      /* workgroup_id * size + local_id */
#define koi_local_id      __koi_builtin_local_id       /* position within the workgroup */
#define koi_workgroup_id  __koi_builtin_workgroup_id   /* position of the workgroup in the grid */
#define koi_num_workgroups __koi_builtin_num_workgroups /* the grid passed to koi_launch */
#define koi_local_index   __koi_builtin_local_index    /* local_id flattened to one number */
/* Graphics built-ins: vertex shaders, and fragment shaders. */
KOI__BUILTIN unsigned __koi_builtin_vertex_index;
KOI__BUILTIN unsigned __koi_builtin_instance_index;
KOI__BUILTIN koi_f32_4 __koi_builtin_frag_coord;
KOI__BUILTIN _Bool __koi_builtin_front_facing;
KOI__BUILTIN unsigned __koi_builtin_sample_index;
KOI__BUILTIN unsigned __koi_builtin_sample_mask;
#define koi_vertex_index   __koi_builtin_vertex_index   /* vertex: index of the vertex (the index value when indexed) */
#define koi_instance_index __koi_builtin_instance_index /* vertex: index of the instance */
#define koi_frag_coord     __koi_builtin_frag_coord     /* fragment: framebuffer position (x, y), depth, 1/w */
#define koi_front_facing   __koi_builtin_front_facing   /* fragment: the primitive faces the viewer */
#define koi_sample_index   __koi_builtin_sample_index   /* fragment: sample being shaded (per-sample shading) */
#define koi_sample_mask    __koi_builtin_sample_mask    /* fragment: coverage mask of the fragment */

/* ------------------------------------------------------------- barriers */
/* Device only. koi_workgroup_barrier() waits until every invocation in the
 * workgroup has reached it, and makes their __workgroup__ writes visible.
 * koi_storage_barrier() orders buffer accesses within the workgroup. Both
 * must be reached by all invocations of a workgroup (uniform control flow);
 * the compiler reports an error otherwise. */
#ifdef __KOI_DEVICE__
__attribute__((koi_device, annotate("koi_intrinsic:workgroupBarrier()"))) void koi_workgroup_barrier(void);
__attribute__((koi_device, annotate("koi_intrinsic:storageBarrier()"))) void koi_storage_barrier(void);
#else
/* The CPU runtime: switches to the workgroup's next invocation. */
void koi__host_barrier(void);
static inline void koi_workgroup_barrier(void) { koi__host_barrier(); }
static inline void koi_storage_barrier(void) { koi__host_barrier(); }
#endif

/* ------------------------------------------------------------- subgroups */
/* A subgroup is a set of invocations of a workgroup that the GPU runs
 * together (a warp on NVIDIA, a SIMD-group on Apple). Its size depends on the
 * device and must not be assumed: 8 on lavapipe, 32 on many GPUs, 1 on CPU
 * contexts. In kernels:
 *
 *   koi_subgroup_size            invocations in this invocation's subgroup
 *   koi_subgroup_invocation_id   this invocation's index in it (0 to size - 1)
 *
 * and in kernels and fragment shaders, over the subgroup's active
 * invocations (int, unsigned or float; and, or and xor on integers):
 *
 *   koi_subgroup_add(x), _mul, _min, _max, _and, _or, _xor   reductions
 *   koi_subgroup_inclusive_add(x), koi_subgroup_exclusive_add(x)  prefix sums
 *   koi_subgroup_broadcast_first(x)   x of the lowest active invocation
 *   koi_subgroup_shuffle(x, id)       x of invocation `id`
 *   koi_subgroup_shuffle_xor(x, mask), _up(x, delta), _down(x, delta)
 *   koi_subgroup_ballot(b)            a koi_u32_4 bit mask of where b is true
 *   koi_subgroup_all(b), koi_subgroup_any(b), koi_subgroup_elect()
 *
 * Each also has typed names (koi_subgroup_add_i32, _u32, _f32). A kernel or
 * shader that uses any of them needs the device's subgroups feature:
 * launching it where the device lacks it returns KOI_ERROR_UNSUPPORTED.
 * Check with koi_device_has(KOI_FEATURE_SUBGROUPS) or koi_kernel_supported. */
KOI__BUILTIN unsigned __koi_builtin_subgroup_size;
KOI__BUILTIN unsigned __koi_builtin_subgroup_invocation_id;
#define koi_subgroup_size          __koi_builtin_subgroup_size
#define koi_subgroup_invocation_id __koi_builtin_subgroup_invocation_id

/* Tessellation and geometry shaders (Vulkan). They run between a vertex
 * shader and a fragment shader, and take their input as their first
 * parameter: an array of the previous stage's output type, one element per
 * vertex of the input primitive or patch.
 *
 *   __koiv_tess_control__ vout tcs(const vout in[3], float level)
 *     runs once per control point of a patch of 3 (koiv_invocation_id) and
 *     returns that control point; koiv_set_tess_levels(outer, inner) sets
 *     the patch's tessellation levels.
 *   __koiv_tess_eval__ koiv_tess_layout(triangles, equal_spacing, ccw)
 *   vout tes(const vout in[3], ...)
 *     runs once per generated vertex (koiv_tess_coord) and returns it, as a
 *     vertex shader does. The layout is optional (these are the defaults;
 *     domains quads and isolines, spacings fractional_even_spacing and
 *     fractional_odd_spacing, winding cw).
 *   __koiv_geometry__ koiv_geometry_output(triangle_strip, 4)
 *   void gs(const vout in[1], float size)
 *     runs once per input primitive (1 vertex: points, 2: lines, 3:
 *     triangles, 4 and 6: with adjacency); koiv_emit_vertex(v) emits a
 *     vertex of the output primitive (points, line_strip or triangle_strip;
 *     at most max_vertices) and koiv_end_primitive() ends a strip. Every
 *     emitted vertex has the same type, the fragment shader's input.
 *
 * koiv_primitive_id is the input primitive's (or patch's) index. A draw
 * needs the device's tessellationShader or geometryShader feature, else it
 * returns KOI_ERROR_UNSUPPORTED. */
/* Task and mesh shaders (Vulkan, VK_EXT_mesh_shader) run in workgroups, as
 * kernels do (koi_workgroup_size, koi_local_index, __workgroup__ memory,
 * barriers), drawn over a grid with koiv_draw_mesh or koiv_draw_mesh_tasks.
 *
 *   __koiv_mesh__ koi_workgroup_size(32, 1, 1) koiv_mesh_output(64, 32)
 *   void ms(vout *verts, koi_u32_3 *tris, const float *data)
 *     writes up to 64 vertices into verts and 32 triangles (indices into
 *     verts) into tris, after koiv_set_mesh_outputs(nverts, ntris); the
 *     workgroup's invocations share both arrays. Indices of koi_u32_2 make
 *     lines, of unsigned points. Every invocation must reach the end.
 *   __koiv_task__ koi_workgroup_size(32, 1, 1)
 *   void ts(Payload *payload, ...)
 *     fills the payload its mesh workgroups read and ends with
 *     koiv_emit_mesh_tasks(x, y, z), the grid of mesh workgroups to run;
 *     the mesh shader then takes __koiv_payload__ const Payload *payload
 *     before its outputs.
 *
 * Drawing needs the device's meshShader (and taskShader) features, else
 * KOI_ERROR_UNSUPPORTED. */
/* Cooperative matrices (Vulkan, VK_KHR_cooperative_matrix): a subgroup's
 * invocations hold one matrix together and multiply them on the GPU's
 * matrix units. koiv_coopmat_<elem>_<rows>x<cols>_<use> is one, for
 * elements f16, f32, i8, u8, i32 or u32, 8, 16 or 32 rows and columns, and
 * use a (the left operand, MxK), b (the right, KxN) or acc (MxN):
 *
 *   koiv_coopmat_f16_16x16_a a;  koiv_coopmat_f32_16x16_acc c;
 *   koiv_coopmat_fill(c, 0.0f);
 *   koiv_coopmat_load(a, p, stride, KOIV_COOPMAT_ROW_MAJOR);  (p: koi_f16 *)
 *   koiv_coopmat_mul_add(c, a, b, c);                          (c = a * b + c)
 *   koiv_coopmat_store(c, q, stride, KOIV_COOPMAT_ROW_MAJOR);
 *
 * The first argument is the matrix written (stored, for _store). Pointers
 * are device memory (16-byte aligned) or __workgroup__ arrays, with stride
 * elements between rows (columns, column-major). Every invocation of the
 * subgroup must make the same calls. Devices support a few shapes and type
 * combinations (koiv_coopmat_shapes); launching a kernel that multiplies
 * others returns KOI_ERROR_UNSUPPORTED. */
#define KOI__CM_USES(el, d) \
  typedef struct koiv_coopmat_##el##_##d##_a { int koi__opaque_; } koiv_coopmat_##el##_##d##_a; \
  typedef struct koiv_coopmat_##el##_##d##_b { int koi__opaque_; } koiv_coopmat_##el##_##d##_b; \
  typedef struct koiv_coopmat_##el##_##d##_acc { int koi__opaque_; } koiv_coopmat_##el##_##d##_acc;
#define KOI__CM_DIMS(el) \
  KOI__CM_USES(el, 8x8) KOI__CM_USES(el, 8x16) KOI__CM_USES(el, 8x32) KOI__CM_USES(el, 16x8) \
  KOI__CM_USES(el, 16x16) KOI__CM_USES(el, 16x32) KOI__CM_USES(el, 32x8) KOI__CM_USES(el, 32x16) \
  KOI__CM_USES(el, 32x32)
KOI__CM_DIMS(f16) KOI__CM_DIMS(f32) KOI__CM_DIMS(i8) KOI__CM_DIMS(u8) KOI__CM_DIMS(i32) KOI__CM_DIMS(u32)
#undef KOI__CM_DIMS
#undef KOI__CM_USES
#define KOIV_COOPMAT_ROW_MAJOR 0
#define KOIV_COOPMAT_COL_MAJOR 1
#ifdef __KOI_DEVICE__
__attribute__((koi_device, koi_host)) void __koiv_coopmat_fill(int, ...);
__attribute__((koi_device, koi_host)) void __koiv_coopmat_load(int, ...);
__attribute__((koi_device, koi_host)) void __koiv_coopmat_store(int, ...);
__attribute__((koi_device, koi_host)) void __koiv_coopmat_mul_add(int, ...);
#  define koiv_coopmat_fill(m, x) __koiv_coopmat_fill(0, m, x)
#  define koiv_coopmat_load(m, p, stride, layout) __koiv_coopmat_load(0, m, p, stride, layout)
#  define koiv_coopmat_store(m, p, stride, layout) __koiv_coopmat_store(0, m, p, stride, layout)
#  define koiv_coopmat_mul_add(d, a, b, c) __koiv_coopmat_mul_add(0, d, a, b, c)
#else
#  define koiv_coopmat_fill(m, x) ((void)&(m), (void)(x))
#  define koiv_coopmat_load(m, p, stride, layout) ((void)&(m), (void)(p), (void)(stride), (void)(layout))
#  define koiv_coopmat_store(m, p, stride, layout) ((void)&(m), (void)(p), (void)(stride), (void)(layout))
#  define koiv_coopmat_mul_add(d, a, b, c) ((void)&(d), (void)&(a), (void)&(b), (void)&(c))
#endif

/* SIMD-group matrices (Metal): a SIMD-group's threads hold one 8x8 matrix
 * together and multiply them on the GPU's matrix hardware, as Vulkan's
 * cooperative matrices do. koim_simdgroup_matrix_f32_8x8 and _f16_8x8 are
 * the types (any use: left, right or accumulator):
 *
 *   koim_simdgroup_matrix_f16_8x8 a, b;  koim_simdgroup_matrix_f32_8x8 c;
 *   koim_simdgroup_matrix_fill(c, 0.0f);
 *   koim_simdgroup_matrix_load(a, p, stride, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
 *   koim_simdgroup_matrix_mul_add(c, a, b, c);              (c = a * b + c)
 *   koim_simdgroup_matrix_store(c, q, stride, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
 *
 * The first argument is the matrix written (stored, for _store). Pointers
 * are device memory or __workgroup__ arrays of the matrix's elements, with
 * stride elements between rows (columns, column-major). Every thread of the
 * SIMD-group must make the same calls. */
typedef struct koim_simdgroup_matrix_f32_8x8 { int koi__opaque_; } koim_simdgroup_matrix_f32_8x8;
typedef struct koim_simdgroup_matrix_f16_8x8 { int koi__opaque_; } koim_simdgroup_matrix_f16_8x8;
#define KOIM_SIMDGROUP_MATRIX_ROW_MAJOR 0
#define KOIM_SIMDGROUP_MATRIX_COL_MAJOR 1
#ifdef __KOI_DEVICE__
__attribute__((koi_device, koi_host)) void __koim_simdgroup_matrix_fill(int, ...);
__attribute__((koi_device, koi_host)) void __koim_simdgroup_matrix_load(int, ...);
__attribute__((koi_device, koi_host)) void __koim_simdgroup_matrix_store(int, ...);
__attribute__((koi_device, koi_host)) void __koim_simdgroup_matrix_mul_add(int, ...);
#  define koim_simdgroup_matrix_fill(m, x) __koim_simdgroup_matrix_fill(0, m, x)
#  define koim_simdgroup_matrix_load(m, p, stride, layout) __koim_simdgroup_matrix_load(0, m, p, stride, layout)
#  define koim_simdgroup_matrix_store(m, p, stride, layout) __koim_simdgroup_matrix_store(0, m, p, stride, layout)
#  define koim_simdgroup_matrix_mul_add(d, a, b, c) __koim_simdgroup_matrix_mul_add(0, d, a, b, c)
#else
#  define koim_simdgroup_matrix_fill(m, x) ((void)&(m), (void)(x))
#  define koim_simdgroup_matrix_load(m, p, stride, layout) ((void)&(m), (void)(p), (void)(stride), (void)(layout))
#  define koim_simdgroup_matrix_store(m, p, stride, layout) ((void)&(m), (void)(p), (void)(stride), (void)(layout))
#  define koim_simdgroup_matrix_mul_add(d, a, b, c) ((void)&(d), (void)&(a), (void)&(b), (void)&(c))
#endif

/* Object and mesh shaders (Metal, Apple7 and later) run in workgroups, as
 * kernels do (koi_workgroup_size, koi_local_index, __workgroup__ memory,
 * barriers), drawn over a grid with koim_draw_mesh or
 * koim_draw_mesh_objects, as Vulkan's task and mesh shaders:
 *
 *   __koim_mesh__ koi_workgroup_size(32, 1, 1) koim_mesh_output(64, 32)
 *   void ms(vout *verts, koi_u32_3 *tris, const float *data)
 *     writes up to 64 vertices (at most 256) into verts and 32 triangles
 *     (at most 512; indices into verts) into tris, and calls
 *     koim_set_mesh_outputs(nverts, ntris); the workgroup's threads share
 *     both arrays. Indices of koi_u32_2 make lines, of unsigned points.
 *     Every thread must reach the end.
 *   __koim_object__ koi_workgroup_size(32, 1, 1)
 *   void os(Payload *payload, ...)
 *     fills the payload its mesh workgroups read and calls
 *     koim_emit_mesh_tasks(x, y, z), the grid of mesh workgroups to run;
 *     the mesh shader then takes __koim_payload__ const Payload *payload
 *     before its outputs. */
#ifdef __KOI_DEVICE__
#  define koim_mesh_output(max_vertices, max_primitives) \
    __attribute__((__koiv_mesh_output__(KOI__ATTR_STR(max_vertices) "," KOI__ATTR_STR(max_primitives))))
#  define __koim_payload__ __attribute__((koiv_payload))
KOI__INTRINSIC("koim_set_mesh_outputs") void koim_set_mesh_outputs(unsigned vertices, unsigned primitives);
KOI__INTRINSIC("koim_emit_mesh_tasks") void koim_emit_mesh_tasks(unsigned x, unsigned y, unsigned z);
#else
#  define koim_mesh_output(max_vertices, max_primitives)
#  define __koim_payload__
static inline void koim_set_mesh_outputs(unsigned vertices, unsigned primitives) { (void)vertices; (void)primitives; }
static inline void koim_emit_mesh_tasks(unsigned x, unsigned y, unsigned z) { (void)x; (void)y; (void)z; }
#endif

/* Tile memory (Metal, Apple GPUs). A fragment shader reads the color
 * attachments' current values at its pixel with
 * koim_color_attachment_read(i) (koi_f32_4; _u and _i for integer
 * formats; i a constant), for blending of its own. A __koim_tile__ shader
 * runs inside a render pass, one thread per pixel of a tile (its
 * koi_workgroup_size, which is the pass's tile size: (16, 16, 1),
 * (32, 16, 1) or (32, 32, 1)), reading and writing
 * the attachments in tile memory with koim_color_attachment_read and
 * koim_color_attachment_write(i, v), and sharing __workgroup__ memory
 * across the tile; koi_local_id is the pixel in the tile and
 * koi_workgroup_id the tile. Every thread must reach the end. Dispatch it
 * with koim_dispatch_tile, into a pass of its own or the program's render
 * encoder, after the draws it reads, without the attachments leaving tile
 * memory. A program's render pass needs the shader's tile size and a
 * threadgroupMemoryLength covering its __workgroup__ variables. Explicit
 * imageblock layouts are not supported. */
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("koim_color_attachment_read") koi_f32_4 koim_color_attachment_read(unsigned i);
KOI__INTRINSIC("koim_color_attachment_read_u") koi_u32_4 koim_color_attachment_read_u(unsigned i);
KOI__INTRINSIC("koim_color_attachment_read_i") koi_i32_4 koim_color_attachment_read_i(unsigned i);
KOI__INTRINSIC("koim_color_attachment_write") void koim_color_attachment_write(unsigned i, koi_f32_4 v);
KOI__INTRINSIC("koim_color_attachment_write_u") void koim_color_attachment_write_u(unsigned i, koi_u32_4 v);
KOI__INTRINSIC("koim_color_attachment_write_i") void koim_color_attachment_write_i(unsigned i, koi_i32_4 v);
#else
static inline koi_f32_4 koim_color_attachment_read(unsigned i) { (void)i; return (koi_f32_4){0, 0, 0, 0}; }
static inline koi_u32_4 koim_color_attachment_read_u(unsigned i) { (void)i; return (koi_u32_4){0, 0, 0, 0}; }
static inline koi_i32_4 koim_color_attachment_read_i(unsigned i) { (void)i; return (koi_i32_4){0, 0, 0, 0}; }
static inline void koim_color_attachment_write(unsigned i, koi_f32_4 v) { (void)i; (void)v; }
static inline void koim_color_attachment_write_u(unsigned i, koi_u32_4 v) { (void)i; (void)v; }
static inline void koim_color_attachment_write_i(unsigned i, koi_i32_4 v) { (void)i; (void)v; }
#endif

KOI__BUILTIN unsigned __koi_builtin_invocation_id;
KOI__BUILTIN unsigned __koi_builtin_primitive_id;
KOI__BUILTIN koi_f32_3 __koi_builtin_tess_coord;
#define koiv_invocation_id __koi_builtin_invocation_id /* tessellation control: the control point written */
#define koiv_primitive_id  __koi_builtin_primitive_id  /* the primitive's or patch's index in the draw */
#define koiv_tess_coord    __koi_builtin_tess_coord    /* tessellation evaluation: the vertex's coordinates */
#define KOI__ATTR_STR(x) #x
#ifdef __KOI_DEVICE__
#  define koiv_geometry_output(primitive, max_vertices) \
    __attribute__((koiv_geometry_output(#primitive "," KOI__ATTR_STR(max_vertices))))
#  define koiv_tess_layout(domain, spacing, winding) \
    __attribute__((koiv_tess_layout(#domain "," #spacing "," #winding)))
__attribute__((koi_device, koi_host)) void __koiv_emit_vertex(int, ...);
#  define koiv_emit_vertex(v) __koiv_emit_vertex(0, v)
KOI__INTRINSIC("EndPrimitive()") void koiv_end_primitive(void);
KOI__INTRINSIC("koi_set_tess_levels($0, $1)") void koiv_set_tess_levels(koi_f32_4 outer, koi_f32_2 inner);
#  define koiv_mesh_output(max_vertices, max_primitives) \
    __attribute__((koiv_mesh_output(KOI__ATTR_STR(max_vertices) "," KOI__ATTR_STR(max_primitives))))
#  define __koiv_payload__ __attribute__((koiv_payload))
KOI__INTRINSIC("koi_set_mesh_outputs($0, $1)") void koiv_set_mesh_outputs(unsigned vertices, unsigned primitives);
KOI__INTRINSIC("EmitMeshTasksEXT($0, $1, $2)") void koiv_emit_mesh_tasks(unsigned x, unsigned y, unsigned z);
#else
#  define koiv_mesh_output(max_vertices, max_primitives)
#  define __koiv_payload__
static inline void koiv_set_mesh_outputs(unsigned vertices, unsigned primitives) { (void)vertices; (void)primitives; }
static inline void koiv_emit_mesh_tasks(unsigned x, unsigned y, unsigned z) { (void)x; (void)y; (void)z; }
#  define koiv_geometry_output(primitive, max_vertices)
#  define koiv_tess_layout(domain, spacing, winding)
#  define koiv_emit_vertex(v) ((void)(v))
static inline void koiv_end_primitive(void) {}
static inline void koiv_set_tess_levels(koi_f32_4 outer, koi_f32_2 inner) { (void)outer; (void)inner; }
#endif

#ifdef __KOI_DEVICE__
#  define KOI__SG1(name, wgsl, T, s) KOI__INTRINSIC(wgsl "($0)") T koi_subgroup_##name##_##s(T x);
#  define KOI__SG2(name, wgsl, T, s) KOI__INTRINSIC(wgsl "($0, $1)") T koi_subgroup_##name##_##s(T x, unsigned n);
#else /* CPU contexts: a subgroup is one invocation */
#  define KOI__SG1(name, wgsl, T, s) \
    static inline T koi_subgroup_##name##_##s(T x) { (void)x; return KOI__SG_ONE_##name; }
#  define KOI__SG2(name, wgsl, T, s) \
    static inline T koi_subgroup_##name##_##s(T x, unsigned n) { (void)n; return x; }
#  define KOI__SG_ONE_add x
#  define KOI__SG_ONE_mul x
#  define KOI__SG_ONE_min x
#  define KOI__SG_ONE_max x
#  define KOI__SG_ONE_and x
#  define KOI__SG_ONE_or x
#  define KOI__SG_ONE_xor x
#  define KOI__SG_ONE_inclusive_add x
#  define KOI__SG_ONE_exclusive_add 0
#  define KOI__SG_ONE_broadcast_first x
#endif
#define KOI__SG_NUM(M, name, wgsl) M(name, wgsl, int, i32) M(name, wgsl, unsigned, u32) M(name, wgsl, float, f32)
#define KOI__SG_INT(M, name, wgsl) M(name, wgsl, int, i32) M(name, wgsl, unsigned, u32)
KOI__SG_NUM(KOI__SG1, add, "subgroupAdd")
KOI__SG_NUM(KOI__SG1, mul, "subgroupMul")
KOI__SG_NUM(KOI__SG1, min, "subgroupMin")
KOI__SG_NUM(KOI__SG1, max, "subgroupMax")
KOI__SG_INT(KOI__SG1, and, "subgroupAnd")
KOI__SG_INT(KOI__SG1, or, "subgroupOr")
KOI__SG_INT(KOI__SG1, xor, "subgroupXor")
KOI__SG_NUM(KOI__SG1, inclusive_add, "subgroupInclusiveAdd")
KOI__SG_NUM(KOI__SG1, exclusive_add, "subgroupExclusiveAdd")
KOI__SG_NUM(KOI__SG1, broadcast_first, "subgroupBroadcastFirst")
KOI__SG_NUM(KOI__SG2, shuffle, "subgroupShuffle")
KOI__SG_NUM(KOI__SG2, shuffle_xor, "subgroupShuffleXor")
KOI__SG_NUM(KOI__SG2, shuffle_up, "subgroupShuffleUp")
KOI__SG_NUM(KOI__SG2, shuffle_down, "subgroupShuffleDown")
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("subgroupBallot($0)") koi_u32_4 koi_subgroup_ballot(_Bool b);
KOI__INTRINSIC("subgroupAll($0)") _Bool koi_subgroup_all(_Bool b);
KOI__INTRINSIC("subgroupAny($0)") _Bool koi_subgroup_any(_Bool b);
KOI__INTRINSIC("subgroupElect()") _Bool koi_subgroup_elect(void);
#else
static inline koi_u32_4 koi_subgroup_ballot(_Bool b) { koi_u32_4 m = {b ? 1u : 0u, 0u, 0u, 0u}; return m; }
static inline _Bool koi_subgroup_all(_Bool b) { return b; }
static inline _Bool koi_subgroup_any(_Bool b) { return b; }
static inline _Bool koi_subgroup_elect(void) { return 1; }
#endif
#define KOI__SG_GEN(name, x) _Generic((x), int: koi_subgroup_##name##_i32, unsigned: koi_subgroup_##name##_u32, \
                                      float: koi_subgroup_##name##_f32)
#define KOI__SG_GEN_INT(name, x) _Generic((x), int: koi_subgroup_##name##_i32, unsigned: koi_subgroup_##name##_u32)
#define koi_subgroup_add(x) KOI__SG_GEN(add, x)(x)
#define koi_subgroup_mul(x) KOI__SG_GEN(mul, x)(x)
#define koi_subgroup_min(x) KOI__SG_GEN(min, x)(x)
#define koi_subgroup_max(x) KOI__SG_GEN(max, x)(x)
#define koi_subgroup_and(x) KOI__SG_GEN_INT(and, x)(x)
#define koi_subgroup_or(x) KOI__SG_GEN_INT(or, x)(x)
#define koi_subgroup_xor(x) KOI__SG_GEN_INT(xor, x)(x)
#define koi_subgroup_inclusive_add(x) KOI__SG_GEN(inclusive_add, x)(x)
#define koi_subgroup_exclusive_add(x) KOI__SG_GEN(exclusive_add, x)(x)
#define koi_subgroup_broadcast_first(x) KOI__SG_GEN(broadcast_first, x)(x)
#define koi_subgroup_shuffle(x, id) KOI__SG_GEN(shuffle, x)(x, id)
#define koi_subgroup_shuffle_xor(x, mask) KOI__SG_GEN(shuffle_xor, x)(x, mask)
#define koi_subgroup_shuffle_up(x, delta) KOI__SG_GEN(shuffle_up, x)(x, delta)
#define koi_subgroup_shuffle_down(x, delta) KOI__SG_GEN(shuffle_down, x)(x, delta)

/* ------------------------------------------------------------- atomics */
/* Device code uses C11 atomics from <stdatomic.h> on _Atomic int, unsigned
 * (any operation) and _Atomic unsigned char/short (load and store only),
 * with memory_order_relaxed, through the atomic_*_explicit functions.
 * C11 has no atomic min and max; these are WGSL's atomicMin/atomicMax:
 *   koi_atomic_fetch_min_explicit(obj, value, order)
 *   koi_atomic_fetch_max_explicit(obj, value, order) */
#if defined(__clang__)
#  define koi_atomic_fetch_min_explicit(p, v, o) __c11_atomic_fetch_min(p, v, o)
#  define koi_atomic_fetch_max_explicit(p, v, o) __c11_atomic_fetch_max(p, v, o)
#else /* host code with GCC: a compare-exchange loop */
#  define KOI__ATOMIC_MINMAX(p, v, o, cmp)                                                                   \
    __extension__({                                                                                           \
      __typeof__(p) koi_p_ = (p);                                                                            \
      __typeof__(atomic_load_explicit(koi_p_, memory_order_relaxed)) koi_v_ = (v),                          \
                                                                       koi_o_ = atomic_load_explicit(koi_p_, \
                                                                                         memory_order_relaxed); \
      while (koi_v_ cmp koi_o_ &&                                                                           \
             !atomic_compare_exchange_weak_explicit(koi_p_, &koi_o_, koi_v_, o, memory_order_relaxed)) {   \
      }                                                                                                       \
      koi_o_;                                                                                                \
    })
#  define koi_atomic_fetch_min_explicit(p, v, o) KOI__ATOMIC_MINMAX(p, v, o, <)
#  define koi_atomic_fetch_max_explicit(p, v, o) KOI__ATOMIC_MINMAX(p, v, o, >)
#endif

/* ------------------------------------------------------------- results */
typedef enum koi_result {
  KOI_SUCCESS = 0,
  KOI_NOT_READY,              /* koi_event_query: work still pending */
  KOI_ERROR_INVALID_VALUE,    /* bad argument (null, unknown pointer, misaligned, ...) */
  KOI_ERROR_OUT_OF_MEMORY,    /* allocation failed */
  KOI_ERROR_NO_CONTEXT,       /* no current context on this thread */
  KOI_ERROR_NO_DEVICE,        /* no WebGPU adapter/device could be created */
  KOI_ERROR_LIMIT_EXCEEDED,   /* a device limit was exceeded (buffers per kernel, binding size) */
  KOI_ERROR_UNSUPPORTED,      /* the device lacks a feature the program needs */
  KOI_ERROR_INVALID_KERNEL,   /* kernel WGSL failed to compile or link (a Koi bug) */
  KOI_ERROR_VALIDATION,       /* WebGPU reported a validation error */
  KOI_ERROR_DEVICE_LOST,      /* the device was lost */
  KOI_ERROR_INTERNAL,         /* anything else */
  KOI_ERROR_DEVICE_ASSERT,    /* an assert failed in device code (sticky: see koi_get_last_error) */
  KOI_ERROR_BUFFER_TOO_SMALL  /* koi_host_acquire: buf is too small (or NULL); see *required */
} koi_result;

/* Message describing the most recent failure on the calling thread ("" if none). */
const char *koi_get_error_string(void);
/* Name of a result code, e.g. "KOI_ERROR_INVALID_VALUE". */
const char *koi_result_name(koi_result r);

/* ------------------------------------------------------------- printf and assert */
/* Device code can call printf and assert (from <stdio.h> and <assethe runtime declarations>)
 * in kernels, device functions and fragment shaders (not vertex shaders:
 * WebGPU vertex shaders cannot write to memory).
 *
 * printf's format must be a string literal. It is checked at compile time
 * and stays on the host; the device writes only an id and the values to a
 * buffer, which the host prints at the next synchronizing call
 * (koi_device_synchronize, a device-to-host koi_memcpy, koi_event_wait), in
 * the order the records were written. Conversions: %d %i %u %x %X %o %c with
 * int-sized or smaller values (h and hh allowed), %f %e %g %a and their
 * capitals with float or koi_f16 values, %p with arena pointers (printing
 * the device address), %s with string literals only, and %%; flags, widths
 * and precisions, but not '*'. printf returns nothing usable on the device.
 * When the buffer is full, records are dropped and the runtime reports how
 * many to stderr.
 *
 * A failed assert(cond) prints "file:line: function: device assertion
 * `cond' failed" with the workgroup and thread (or the fragment position)
 * to stderr, and the synchronizing call returns KOI_ERROR_DEVICE_ASSERT.
 * The kernel keeps running, since a GPU cannot stop a dispatch. The error
 * is sticky: launches, draws and synchronizing calls return it until
 * koi_get_last_error reads it. NDEBUG removes asserts, as on the host.
 *
 * On a CPU context (koi_init_host), printf and assert are the host's own:
 * output appears at once and a failed assert aborts. */

/* Sets the size of the current context's printf buffer (default 1 MiB).
 * Pending output is printed first. */
koi_result koi_set_printf_buffer_size(size_t bytes);
/* Returns the current context's sticky error (KOI_ERROR_DEVICE_ASSERT) and
 * clears it, or KOI_SUCCESS. */
koi_result koi_get_last_error(void);

/* ------------------------------------------------------------- inline WGSL */
/* Device code can be written directly in WGSL where C can't express it.
 *
 *   koiw_wgsl("text");  a statement, in any device function, kernel or
 *                      shader body: the text is copied into the generated
 *                      WGSL at that point. $name means the C name `name`:
 *                      a parameter or local (a value: scalar, vector or
 *                      struct), a built-in such as $koi_global_id, a file-scope
 *                      constant or __workgroup__ variable, a type (typedef or
 *                      struct tag), or a device function without pointer
 *                      parameters. A pointer parameter or variable p is
 *                      read and written as $p[i] (32-bit or larger
 *                      elements, not arena pointers). $$ is a literal $.
 *                      Write struct fields
 *                      as in C after a $name ($p.count, $b[i].count,
 *                      $S(1).n, $m.c[0] of a matrix); the WGSL fields are
 *                      named m_<field>, which other WGSL text (and
 *                      koiw_wgsl_file bodies) must use.
 *
 *   koiw_wgsl_file("f.wgsl")  before a kernel or shader declaration: the
 *                      file is its body, found like an #include (next to the
 *                      source file, then the -I directories) and listed in
 *                      dependency files (-MD). It holds module-scope helpers
 *                      (functions, structs, constants) and one function
 *                      `fn main()` whose body becomes the kernel's or
 *                      shader's body; $name works as above. Shaders return
 *                      their output type from main, written with $ (for
 *                      example `fn main() -> $VsOut`). Give helpers names
 *                      that cannot clash with generated code, whose names
 *                      start with koi_ or with one or two letters and an
 *                      underscore (f_, v_, S_, ...): prefixing them with the
 *                      kernel's name works. Put the declaration in one .c
 *                      file (it defines the kernel); other files declare the
 *                      kernel without koiw_wgsl_file.
 *                      Every parameter (except vertex attributes and a
 *                      fragment shader's input) needs koiw_binding. An optional
 *                      C body is what CPU contexts run; without one, launching
 *                      the kernel on a CPU context returns KOI_ERROR_UNSUPPORTED.
 *
 *   koiw_binding(group, binding)  before each parameter of a kernel or
 *                      shader with a koiw_wgsl_file body (and only there:
 *                      elsewhere the compiler binds parameters): binds it at
 *                      that WGSL group and binding, which the file's WGSL
 *                      and the program's own pipelines can rely on. In WGSL
 *                      the parameter is $name:
 *                        T *p (or const T *)  var<storage, read_write> (read)
 *                                             array<T>, bound from p to the
 *                                             end of its allocation; p must be
 *                                             aligned to the device's
 *                                             minStorageBufferOffsetAlignment
 *                                             (256 bytes; allocations are)
 *                        T x (by value)       var<uniform> T
 *                        a texture or sampler its own WGSL type
 *                      The vertex and fragment shaders drawn together must
 *                      use different groups (shaders without koiw_wgsl_file
 *                      use 0-1 for vertex and 2-3 for fragment). Arena
 *                      parameters cannot be bound explicitly.
 *
 * In the host pass koiw_wgsl is a call that fails: on a CPU context the
 * launch returns KOI_ERROR_UNSUPPORTED. The host compiler doesn't see the
 * names used in WGSL text, so a variable used only there needs (void)x;
 * against unused-variable warnings. Use #ifdef __KOI_DEVICE__ to give C
 * code for the host instead:
 *   #ifdef __KOI_DEVICE__
 *     koiw_wgsl("$r = countOneBits($x);");
 *   #else
 *     r = __builtin_popcount(x);
 *   #endif
 */
/* Inline MSL, for Metal code: koim_msl("text") is a statement in __koim_
 * code (or in generic code under #ifdef __KOI_BACKEND_METAL__), copied into
 * the generated MSL 3. $name names parameters and locals (pointers are MSL
 * device pointers: $p[i]), textures and samplers, built-ins, file-scope
 * constants and __workgroup__ variables, types and device functions
 * ($f(x) calls f with Koi's context first). Struct fields are named
 * m_<field> in MSL. */
/* Inline GLSL, for Vulkan code: koiv_glsl("text") is a statement in __koiv_
 * code (or in generic code under #ifdef __KOI_BACKEND_VULKAN__), copied into
 * the generated GLSL 4.60. $name works as in koiw_wgsl, for parameters and
 * locals (values; a pointer p as $p[i], of any element type), built-ins,
 * file-scope constants and __workgroup__ variables, types and device
 * functions without pointer parameters. Struct fields are named m_<field> in
 * GLSL (write $p[i].m_count); vector components are as in GLSL. */
#ifdef __KOI_DEVICE__
__attribute__((koi_device, koi_host)) void __koi_wgsl(const char *text);
__attribute__((koi_device, koi_host)) void __koi_glsl(const char *text);
__attribute__((koi_device, koi_host)) void __koi_msl(const char *text);
#  define koiw_wgsl(text) __koi_wgsl(text)
#  define koiv_glsl(text) __koi_glsl(text)
#  define koim_msl(text) __koi_msl(text)
#  define koiw_wgsl_file(path) __attribute__((koiw_wgsl_file(path)))
#  define koiw_binding(group, binding) __attribute__((koiw_binding(group, binding)))
#else
void koi__wgsl_host(const char *file, int line);
#  define koiw_wgsl(text) koi__wgsl_host(__FILE__, __LINE__)
#  define koiv_glsl(text) koi__wgsl_host(__FILE__, __LINE__)
#  define koim_msl(text) koi__wgsl_host(__FILE__, __LINE__)
#  define koiw_wgsl_file(path)
#  define koiw_binding(group, binding)
#endif

/* ------------------------------------------------------------- contexts */
typedef struct koi_context koi_context;

/* The backends. Each has its own API (koiw_, koiv_, koim_, koigles20_)
 * beside the generic one. */
typedef enum koi_backend {
  KOI_BACKEND_NONE = 0,
  KOI_BACKEND_WEBGPU = 1,
  KOI_BACKEND_VULKAN = 2,
  KOI_BACKEND_CPU = 4, /* the CPU runtime (koi_init_host) */
  KOI_BACKEND_METAL = 8,
  KOI_BACKEND_GLES20 = 16 /* OpenGL ES 2.0 for graphics, the CPU runtime for kernels */
} koi_backend;
/* Makes a context on the first backend in order (a list ending with
 * KOI_BACKEND_NONE) that starts, makes it current on this thread, and
 * optionally returns it. order NULL is the default, native backends first:
 * Vulkan, WebGPU, OpenGL ES 2.0, CPU on Linux; Metal, WebGPU, OpenGL ES 2.0,
 * CPU on macOS; WebGPU, OpenGL ES 2.0 (WebGL 1), CPU on the web. Backends
 * the program wasn't compiled for (koicc --koi-backends) are skipped.
 * KOI_BACKEND=webgpu, vulkan, metal, gles20 or cpu picks one backend
 * instead, without falling back. KOI_ADAPTER selects the device:
 * "high-performance" (default), "low-power", "cpu" (software rendering:
 * lavapipe, llvmpipe) or "host" (the CPU runtime, koi_init_host). */
koi_result koi_init(const koi_backend *order, koi_context **out);
/* The context's backend (ctx NULL: the current context's; KOI_BACKEND_NONE
 * without one). */
koi_backend koi_context_get_backend(koi_context *ctx);
/* "WebGPU", "Vulkan", "Metal", "OpenGL ES 2.0", "CPU". */
const char *koi_backend_name(koi_backend backend);
/* Wraps a device the program created itself. The context does not take
 * ownership of the device. */
koi_result koiw_context_create(WGPUDevice device, koi_context **out);
/* A CPU context: kernels run on the host as their compiled C bodies (one
 * call per invocation, workgroups in parallel on a thread pool natively and
 * one at a time on wasm), and device memory is host memory. Compute only:
 * koiw_draw, textures and samplers return KOI_ERROR_UNSUPPORTED. Kernels can be
 * debugged like any C code. It can be used alongside GPU contexts.
 * koi_init makes one when KOI_ADAPTER=host or KOI_BACKEND=cpu. KOI_HOST_THREADS sets
 * the number of threads (default: one per CPU). */
koi_result koi_init_host(koi_context **out);
/* Makes ctx current on the calling thread (NULL clears it). */
void koi_set_context(koi_context *ctx);
koi_context *koi_get_context(void);
/* Waits for outstanding work and frees the context's resources. */
void koi_context_destroy(koi_context *ctx);
/* The context's WebGPU device, for interoperation with other WebGPU code. */
WGPUDevice koiw_context_get_device(koi_context *ctx);

/* Optional device features. koi_device_has(feature) is 1 if the current
 * context's device has it, and 0 if not (or with no current context). CPU
 * contexts have both: half precision wherever the program compiles, and
 * subgroups of one invocation. */
typedef enum koi_feature {
  KOI_FEATURE_F16 = 1,   /* koi_f16 in device code (WebGPU's shader-f16) */
  KOI_FEATURE_SUBGROUPS  /* the koi_subgroup_* built-ins */
} koi_feature;
int koi_device_has(koi_feature feature);

/* Whether a kernel or shader will run on the current context, before
 * launching or drawing it: KOI_SUCCESS, or the error the launch or draw would
 * return, with its message (koi_get_error_string). It checks that its device
 * code is complete and that the device has what it uses (f16, subgroups);
 * on a CPU context, that it is a kernel with a C body and no textures or
 * samplers. Arguments and limits depend on the call and are not checked.
 *
 *   if (koi_kernel_supported(reduce_subgroups) == KOI_SUCCESS) ... */
#define koi_kernel_supported(kernel)                                \
  (__extension__({                                                 \
    extern const struct koi__kernel *const __koi_kinfo_##kernel;   \
    koi__kernel_supported(__koi_kinfo_##kernel);                   \
  }))
struct koi__kernel;
koi_result koi__kernel_supported(const struct koi__kernel *k);

/* ------------------------------------------------------------- memory */
/* koi_dptr(T) is a pointer to T in device memory: koi_dptr(float) d;
 * Device pointers can be offset, compared and passed to kernels and shaders,
 * but never dereferenced on the host. koicc's device pass checks host code:
 * dereferencing a koi_dptr (*d, d[i], d->field), converting one to a host
 * pointer without a cast, and passing a host pointer to a kernel's or
 * shader's pointer parameter are errors. Device code uses koi_dptr values as
 * ordinary pointers. An explicit cast, (float *)d, is allowed. The type is
 * one unit, so koi_dptr(float) a, b; declares two device pointers. */
#ifdef __KOI_DEVICE__
#  define koi_dptr(T) __typeof__(T __attribute__((noderef)) *)
#else
#  define koi_dptr(T) __typeof__(T *)
#endif
/* Allocates size bytes of device memory: koi_malloc(&d, size), where d is a
 * koi_dptr. */
koi_result koi_malloc(koi_dptr(void) *dptr, size_t size);
#define koi_malloc(dptr, size) koi_malloc((koi_dptr(void) *)(dptr), (size))
/* koi_malloc with flags. KOI_MALLOC_HOST asks for device memory the host
 * can reach directly (see "Memory tiers" below) even where Koi wouldn't
 * choose it: on a discrete GPU, kernels then read and write system RAM over
 * PCIe, which is slower for them but makes host access free. It is a hint:
 * without the HostMappedPointer feature the allocation is an ordinary one. */
enum { KOI_MALLOC_HOST = 1 };
koi_result koi_malloc_flags(koi_dptr(void) *dptr, size_t size, unsigned flags);
#define koi_malloc_flags(dptr, size, flags) koi_malloc_flags((koi_dptr(void) *)(dptr), (size), (flags))
koi_result koi_free(koi_dptr(void) dptr);
/* Copies n bytes. The direction (host to device, device to host, device to
 * device) is inferred from the pointers. Device-to-host copies block until
 * the data has arrived; host-to-device copies return once src has been read. */
koi_result koi_memcpy(koi_dptr(void) dst, koi_dptr(const void) src, size_t n);
koi_result koi_memset(koi_dptr(void) dptr, int value, size_t n);
/* The WebGPU buffer holding device pointer ptr and ptr's byte offset in it,
 * for the program's own WebGPU commands (copies, bind groups, vertex
 * buffers). The buffer stays Koi's: don't destroy it. KOI_ERROR_UNSUPPORTED
 * on CPU contexts. */
koi_result koiw_get_buffer(koi_dptr(const void) ptr, WGPUBuffer *buffer, uint64_t *offset);

#ifdef KOI_VULKAN
/* Vulkan contexts (Linux). koiv_init creates a context on its own Vulkan 1.3
 * instance and device, chosen by KOI_ADAPTER as for WebGPU (lavapipe for
 * "cpu"); koi_init does too when KOI_BACKEND=vulkan.
 * koiv_context_create uses the program's device, which must have Vulkan 1.3
 * with bufferDeviceAddress, timelineSemaphore, scalarBlockLayout, shaderInt8,
 * shaderInt16, shaderInt64 and 8- and 16-bit storage buffer access enabled;
 * Koi uses queue 0 of queue_family, and the program must not use that queue
 * from other threads while Koi does. Kernels run on Vulkan when they were
 * compiled for it (koicc --koi-backends). */
koi_result koiv_init(koi_context **out);
koi_result koiv_context_create(VkInstance instance, VkPhysicalDevice physical_device, VkDevice device,
                               uint32_t queue_family, koi_context **out);
/* The VkBuffer holding device pointer ptr and ptr's offset in it. The buffer
 * stays Koi's. KOI_ERROR_UNSUPPORTED on other contexts. */
koi_result koiv_get_buffer(koi_dptr(const void) ptr, VkBuffer *buffer, VkDeviceSize *offset);
/* The context's VkDevice, or VK_NULL_HANDLE for other contexts. */
VkDevice koiv_context_get_device(koi_context *c);
/* The context's queue and its family (for the program's command pools). */
koi_result koiv_context_get_queue(koi_context *c, VkQueue *queue, uint32_t *family);
/* vkQueueSubmit on the current context's queue, in order with Koi's work
 * (Koi's pending commands are submitted first) and under Koi's queue lock:
 * contexts from koiv_init share their device's queue, so the program must
 * submit to it this way. */
koi_result koiv_queue_submit(uint32_t count, const VkSubmitInfo *submits, VkFence fence);
/* A cooperative-matrix multiply the device runs (subgroup scope): a (MxK)
 * times b (KxN) plus c (MxN), giving result (MxN), with those element
 * types. */
typedef struct koiv_coopmat_shape {
  uint32_t m, n, k;
  VkComponentTypeKHR a, b, c, result;
} koiv_coopmat_shape;
/* The current context's shapes: *count of them into shapes (up to the
 * *count given; shapes may be NULL to just count). Zero where the device
 * lacks the cooperativeMatrix feature. */
koi_result koiv_coopmat_shapes(koiv_coopmat_shape *shapes, uint32_t *count);
#endif

#ifdef KOI_METAL
/* Metal contexts (macOS, Apple silicon). koim_init creates a context on the
 * system's default device; koi_init does too when KOI_BACKEND=metal.
 * koim_context_create uses the program's MTLDevice (an id<MTLDevice>, which
 * must support MTLGPUFamilyMetal3) and, unless queue is NULL, its
 * MTLCommandQueue; Koi retains both. Kernels run on Metal when they were
 * compiled for it (koicc --koi-backends). Handles are Objective-C objects
 * passed as void *. */
koi_result koim_init(koi_context **out);
koi_result koim_context_create(void *device, void *queue, koi_context **out);
/* The context's id<MTLDevice> and id<MTLCommandQueue>, or NULL for other
 * contexts. They stay Koi's. */
void *koim_context_get_device(koi_context *c);
void *koim_context_get_queue(koi_context *c);
/* The id<MTLBuffer> holding device pointer ptr and ptr's offset in it. The
 * buffer stays Koi's. KOI_ERROR_UNSUPPORTED on other contexts. */
koi_result koim_get_buffer(koi_dptr(const void) ptr, void **buffer, uint64_t *offset);
#endif

#ifdef KOI_GLES20
/* OpenGL ES 2.0 contexts. One is a CPU context, whose kernels run on the
 * CPU and whose device memory is host memory, that draws with OpenGL ES
 * 2.0 (koigles20_draw). koigles20_init wraps the EGL context current on
 * this thread, which the program made (with its window surface), or, with
 * none current, creates its own headless one (on an EGL device: a hardware
 * one, or Mesa's software one, llvmpipe, with KOI_ADAPTER=cpu; else Mesa's
 * surfaceless platform or a 1x1 pbuffer; on the web, WebGL 1 on a hidden
 * canvas), which Koi makes
 * current on the thread it draws from. Draws must come from one thread at a
 * time, with the program's context current on it. koi_init does
 * the same when KOI_BACKEND=gles20. Shaders run on OpenGL ES 2.0 when they
 * were compiled for it (koicc --koi-backends), in GLSL ES 1.00. */
koi_result koigles20_init(koi_context **out);
/* The context's EGLDisplay and EGLContext, or NULL for other contexts. */
void *koigles20_context_get_egl_display(koi_context *c);
void *koigles20_context_get_egl_context(koi_context *c);
/* Whether the context's OpenGL ES has an extension ("GL_OES_texture_float"). */
int koigles20_has_extension(const char *name);
#endif

/* Memory tiers. How device memory reaches the host is chosen per context,
 * when it is created; koi_malloc, koi_memcpy, koi_memset and koi_free work
 * the same on every tier:
 *
 *   wrap  Device memory is host memory (Dawn's HostMappedPointer): koi_malloc
 *         commits pages at the device address and the GPU uses them in place.
 *         Copies to and from the host are one memcpy, after waiting for the
 *         GPU work submitted so far. Chosen on devices whose memory is one
 *         heap the host can see, such as Apple silicon.
 *   map   Device-to-host copies map the allocation itself instead of copying
 *         it into a staging buffer (BufferMapExtendedUsages).
 *   copy  Copies go through staging buffers and queue writes. Discrete GPUs,
 *         software adapters (lavapipe) and the browser.
 *
 * KOI_MEMORY=copy, map or wrap forces a tier (KOI_ERROR_UNSUPPORTED from
 * context creation if the device can't); KOI_DEBUG=1 prints the one chosen.
 * CPU contexts need none of this: their device memory is host memory. */

/* Host access to device memory, without a copy where none is needed:
 *
 *   size_t need;
 *   void *p;
 *   koi_result r = koi_host_acquire(d, n, KOI_HOST_READ | KOI_HOST_WRITE, NULL, 0, &p, &need);
 *   void *tmp = NULL;
 *   if (r == KOI_ERROR_BUFFER_TOO_SMALL)
 *     r = koi_host_acquire(d, n, KOI_HOST_READ | KOI_HOST_WRITE, tmp = malloc(need), need, &p, &need);
 *   ... read and write n bytes at p ...
 *   koi_host_release(d, p, n, KOI_HOST_READ | KOI_HOST_WRITE);
 *   free(tmp);
 *
 * Where the host can reach the memory (CPU contexts, the wrap tier,
 * KOI_MALLOC_HOST allocations and Metal contexts), acquire waits for the GPU
 * work submitted so far and sets *out = src (on Metal, the memory's host
 * address) and *required = 0. Elsewhere it sets *required =
 * len and, if buf holds at least len bytes, copies the range into buf
 * (unless flags lacks KOI_HOST_READ) and sets *out = buf; if not (buf NULL
 * asks for the size), it fails with KOI_ERROR_BUFFER_TOO_SMALL. Release
 * copies buf back if KOI_HOST_WRITE is set. Between the two, don't launch
 * kernels or draw with the range: that is a race, which KOI_VALIDATE=1
 * reports at the launch. */
enum { KOI_HOST_READ = 1, KOI_HOST_WRITE = 2 };
koi_result koi_host_acquire(koi_dptr(const void) src, size_t len, unsigned flags, void *buf, size_t buf_len, void **out,
                            size_t *required);
koi_result koi_host_release(koi_dptr(void) src, const void *out, size_t len, unsigned flags);

/* ------------------------------------------------------------- arenas */
/* An arena is an ordinary device allocation (koi_malloc) that device code
 * reads and writes as untyped memory, so it can hold structs that point to
 * each other: linked lists, trees, graphs. A kernel or device function
 * parameter is an arena if it is a void pointer or is marked __arena__:
 *
 *   struct node { int value; struct node *next; };
 *   __compute__ koi_workgroup_size(64, 1, 1)
 *   void walk(__arena__ struct node *head, int *out) { ... head->next ... }
 *
 * Pointers derived from an arena pointer (casts, arithmetic, &p->field) and
 * pointers stored in arena memory are arena pointers too. A pointer read
 * from arena memory points into that arena; a pointer read from anywhere
 * else (a typed buffer such as struct node **heads, a local array or
 * struct) points into the function's only arena, and is an error if the
 * function has several. Pointers stored in memory are device addresses, the
 * same values the host sees, so the host can build structures by writing
 * device pointers into them, and read them back. A field the host writes is
 * declared as a device pointer, struct node { koi_dptr(struct node) next; },
 * so host code can store into it without a cast and can't follow it. A pointer never moves
 * from one arena to another, and null is allowed.
 *
 * Each arena is its own binding of array<u32>: every access is one or more
 * 32-bit words, so stores of single bytes, 16-bit values, a lone koi_f16
 * and matrices are errors, as are atomics (use koi_arena_allocator or a
 * typed buffer). A kernel can take any number of arenas.
 *
 * koi_arena_allocator hands out memory inside an arena from device code. As
 * a kernel parameter it takes two bindings: the arena and its allocation
 * state (two atomic counters). koi_arena_alloc(a, size) returns size bytes
 * rounded up to 16, 16-byte aligned, or NULL when the arena is full. Memory
 * is released all at once with koi_arena_allocator_reset. Allocators are
 * kernel parameters only. */
typedef struct koi_arena_allocator {
  koi_dptr(void) arena;     /* the start of the arena */
  koi_dptr(unsigned) state; /* next and end offsets, owned by the allocator */
} koi_arena_allocator;
/* Makes an allocator for the `size` bytes at `arena` (inside one koi_malloc
 * allocation, 16-byte aligned from its start). Allocates the state. */
koi_result koi_arena_allocator_create(koi_dptr(void) arena, size_t size, koi_arena_allocator *out);
/* Frees everything allocated so far (ordered after earlier launches; a
 * device-side copy, so it can be recorded into a command encoder). */
koi_result koi_arena_allocator_reset(const koi_arena_allocator *a);
/* Bytes handed out so far; waits for earlier launches. */
koi_result koi_arena_allocator_used(const koi_arena_allocator *a, size_t *used);
/* Frees the state (not the arena). */
koi_result koi_arena_allocator_destroy(koi_arena_allocator *a);
#ifdef __KOI_DEVICE__
__attribute__((koi_device)) void *koi_arena_alloc(koi_arena_allocator a, unsigned size);
#else
void *koi_arena_alloc(koi_arena_allocator a, unsigned size);
#endif

/* ------------------------------------------------------------- sync */
/* Blocks until all submitted GPU work has finished. Also reports errors from
 * earlier asynchronous work. */
koi_result koi_device_synchronize(void);

/* Events mark a point in the context's single queue of GPU work. WebGPU has
 * one queue per device, so there are no streams: an event completes when all
 * work submitted before it has finished. */
typedef struct koi_event koi_event;
/* Records an event after all work submitted so far (launches, copies). */
koi_result koi_event_record(koi_event **out);
/* Like koi_memcpy, but a device-to-host copy does not wait: dst is filled in
 * by the time *out completes (koi_event_wait or koi_event_query returns
 * KOI_SUCCESS). dst must stay valid until then. Other directions behave as
 * in koi_memcpy and return an event that completes with the copy. */
koi_result koi_memcpy_async(koi_dptr(void) dst, koi_dptr(const void) src, size_t n, koi_event **out);
/* Blocks until the event completes; returns errors from the work before it. */
koi_result koi_event_wait(koi_event *e);
/* KOI_SUCCESS if complete, KOI_NOT_READY if not, or an error. Never blocks.
 * On wasm, GPU results arrive through the JS event loop: an event only
 * becomes complete after control returns to it (between frames, or in
 * emscripten_sleep), so a loop that only polls never finishes. */
koi_result koi_event_query(koi_event *e);
/* Frees the event. An incomplete event is waited for first. */
void koi_event_destroy(koi_event *e);

/* ------------------------------------------------------------- command encoders */
/* Launches, uploads, device-to-device copies, koi_memset and draws are
 * recorded into the calling thread's pending command encoder (created by
 * the first of them) and submitted together, in program order:
 *
 *   koi_launch(simulate, groups, particles, dt);
 *   koiw_texture_clear(image.view, (WGPUColor){0, 0, 0, 1});
 *   koiw_draw(vs, fs, koiw_draw_config(.color = {{.view = image.view}}, ...), (particles), ());
 *   koi_launch(analyze, groups, image.view, stats);
 *   koi_memcpy(&host_stats, stats, sizeof host_stats); // submits, then reads
 *
 * An upload from host memory submits the pending encoder and then writes
 * with a queue write, so it lands after the work before it and the source
 * can be reused at once (into the program's encoder, it is staged and
 * copied instead).
 * Calls that need submitted work submit the pending encoder first: copies
 * into host memory, koi_device_synchronize, koi_event_record, koi_event_wait,
 * koi_memcpy_async, koi_arena_allocator_used, koi_wait_frame, and uploads or
 * copies whose offset or size is not a multiple of 4 (which read the
 * device). koi_submit submits it explicitly.
 *
 * The pending encoder belongs to the calling thread: another thread sees
 * its work only once it has been submitted, so threads that hand work to
 * each other call koi_submit first. koi_device_synchronize waits for the work
 * submitted so far (the calling thread's pending work included). A
 * thread's pending work is submitted when it exits. Before the program's
 * own queue operations (wgpuQueueSubmit, wgpuQueueWriteBuffer,
 * wgpuSurfacePresent) that must come after Koi's work, call koi_submit, or
 * record into Koi's encoder (koiw_get_command_encoder).
 *
 * On CPU contexts the work runs at once and koi_submit does nothing.
 * Validation errors in Koi's encoder are reported by the next
 * synchronizing call after it is submitted, and device printf output is
 * printed then. */
/* Submits the calling thread's pending command encoder (if any). An error
 * while a render pass or the program's encoder is current. */
koi_result koi_submit(void);
/* Submits automatically once `commands` commands are pending, for the
 * current context; 0 means no limit, the default. KOI_SUBMIT_COMMANDS sets
 * the initial limit. */
koi_result koi_set_submit_limit(uint64_t commands);
/* Makes the program's own command encoder current on this thread (NULL
 * clears it), after submitting the pending one. Koi records into it and
 * never finishes, submits or releases it; each koi_launch gets its own
 * compute pass, ended before koi_launch returns, so the program can record
 * its own commands between Koi calls. While it is current, calls that need
 * submitted work and koi_submit return KOI_ERROR_INVALID_VALUE. Errors in its
 * commands surface when the program finishes and submits it. GPU only. */
koi_result koiw_set_command_encoder(WGPUCommandEncoder encoder);
/* The program's current encoder, or Koi's pending one (created if there is
 * none), for the program's own commands in order with Koi's. Don't finish
 * or release Koi's. NULL on CPU contexts. */
WGPUCommandEncoder koiw_get_command_encoder(void);

/* ------------------------------------------------------------- launch */
/* koi_launch(kernel, groups, args...) launches `kernel` over `groups`
 * workgroups (a koi_dim3) and returns a koi_result without waiting for the
 * kernel to finish. Arguments are converted and type-checked exactly as in a
 * direct call to the kernel. */
void koi__set_launch(koi_dim3 groups);
koi_result koi__take_launch_result(void);
#define koi_launch(kernel, groups, ...)                     \
  (__extension__({                                           \
    extern __typeof__(kernel) __koi_stub_##kernel;          \
    koi__set_launch(groups);                                \
    __koi_stub_##kernel(__VA_ARGS__);                       \
    koi__take_launch_result();                              \
  }))

/* ------------------------------------------------------------- backend APIs
 * Each backend has its own API (koiw_ WebGPU, koiv_ Vulkan; koim_ Metal and
 * koigles20_ OpenGL ES 2.0 to come): a raw layer of native objects and a
 * high-level layer over it. The calls below are the high-level layer's
 * memory and launches: the generic calls, for the current context only when
 * it is that backend's (else KOI_ERROR_INVALID_VALUE), and for kernels only
 * when they were compiled for it (__koiw_compute__ or __compute__ for
 * koiw_launch; else KOI_ERROR_UNSUPPORTED). */
void koi__set_launch_on(koi_dim3 groups, unsigned backend);
#define KOI__LAUNCH_ON(bk, kernel, groups, ...)              \
  (__extension__({                                           \
    extern __typeof__(kernel) __koi_stub_##kernel;          \
    koi__set_launch_on((groups), (bk));                     \
    __koi_stub_##kernel(__VA_ARGS__);                       \
    koi__take_launch_result();                              \
  }))
#define koiw_launch(kernel, groups, ...) KOI__LAUNCH_ON(1u /* KOI__BK_WEBGPU */, kernel, groups, __VA_ARGS__)
#define koiv_launch(kernel, groups, ...) KOI__LAUNCH_ON(2u /* KOI__BK_VULKAN */, kernel, groups, __VA_ARGS__)
#define koim_launch(kernel, groups, ...) KOI__LAUNCH_ON(8u /* KOI__BK_METAL */, kernel, groups, __VA_ARGS__)
/* A WebGPU context (the adapter KOI_ADAPTER selects), whatever KOI_BACKEND says. */
koi_result koiw_init(koi_context **out);
koi_result koiw_malloc(koi_dptr(void) *dptr, size_t size);
koi_result koiw_free(koi_dptr(void) dptr);
koi_result koiw_memcpy(koi_dptr(void) dst, koi_dptr(const void) src, size_t n);
koi_result koiw_memcpy_async(koi_dptr(void) dst, koi_dptr(const void) src, size_t n, koi_event **out);
koi_result koiw_memset(koi_dptr(void) dptr, int value, size_t n);
#define koiw_malloc(dptr, size) koiw_malloc((koi_dptr(void) *)(dptr), (size))
koi_result koiv_malloc(koi_dptr(void) *dptr, size_t size);
koi_result koiv_free(koi_dptr(void) dptr);
koi_result koiv_memcpy(koi_dptr(void) dst, koi_dptr(const void) src, size_t n);
koi_result koiv_memcpy_async(koi_dptr(void) dst, koi_dptr(const void) src, size_t n, koi_event **out);
koi_result koiv_memset(koi_dptr(void) dptr, int value, size_t n);
#define koiv_malloc(dptr, size) koiv_malloc((koi_dptr(void) *)(dptr), (size))
#ifdef KOI_METAL
koi_result koim_malloc(koi_dptr(void) *dptr, size_t size);
koi_result koim_free(koi_dptr(void) dptr);
koi_result koim_memcpy(koi_dptr(void) dst, koi_dptr(const void) src, size_t n);
koi_result koim_memcpy_async(koi_dptr(void) dst, koi_dptr(const void) src, size_t n, koi_event **out);
koi_result koim_memset(koi_dptr(void) dptr, int value, size_t n);
#define koim_malloc(dptr, size) koim_malloc((koi_dptr(void) *)(dptr), (size))
#endif
#ifdef KOI_GLES20
koi_result koigles20_malloc(koi_dptr(void) *dptr, size_t size);
koi_result koigles20_free(koi_dptr(void) dptr);
koi_result koigles20_memcpy(koi_dptr(void) dst, koi_dptr(const void) src, size_t n);
koi_result koigles20_memcpy_async(koi_dptr(void) dst, koi_dptr(const void) src, size_t n, koi_event **out);
koi_result koigles20_memset(koi_dptr(void) dptr, int value, size_t n);
#define koigles20_malloc(dptr, size) koigles20_malloc((koi_dptr(void) *)(dptr), (size))
#endif

/* ------------------------------------------------------------- graphics */
/*
 * Shaders. A __vertex__ function returns the vertex shader's output: a
 * koi_f32_4 clip-space position, or a struct ("varyings") with one
 * koi_f32_4 field marked __position__ and other fields that are
 * interpolated for the fragment shader:
 *
 *   typedef struct {
 *     koi_f32_4 pos __position__;
 *     koi_f32_2 uv;                 (perspective-correct by default)
 *     int id __flat__;                (integers are always flat)
 *   } Varyings;
 *
 * Field attributes: __flat__, __linear__, __perspective__ (interpolation),
 * __centroid__, __sample__ (sampling) and __invariant__ (position only).
 *
 * The first parameter of a __fragment__ function is its input: the vertex
 * shader's return type. In it, the __position__ field holds the fragment's
 * framebuffer position (koi_frag_coord). The fragment shader returns a
 * koi_f32_4 (or int/unsigned vector) for color target 0, a struct with one
 * field per color target in order, or void. Fields marked __frag_depth__
 * (float) and __sample_mask__ (unsigned) write depth and coverage instead.
 *
 * Other parameters of either shader are as for kernels: pointers to device
 * memory (const in vertex shaders, which cannot write memory), values,
 * textures and samplers. Vertex shaders also take vertex attribute records:
 *
 *   __vertex__ Varyings vs(__vertex__ const Vertex *v,
 *                          __instance__ const Instance *inst, const Globals *g);
 *
 * __vertex__ (per vertex) and __instance__ (per instance) parameters are
 * hardware vertex buffers: the host passes a device pointer to an array of
 * records, and in the shader the pointer refers to the current vertex's
 * (or instance's) record (v->pos; indexing and arithmetic are errors). Each
 * field is one attribute with the vertex format of its type (see
 * the graphics section), laid out as on the host. Storage-buffer "vertex
 * pulling" (const Vertex *verts; verts[koi_vertex_index]) works too.
 *
 * Draws render into textures:
 *
 *   koiw_texture_clear(target.view, (WGPUColor){0, 0, 0, 1});
 *   koiw_draw(vs, fs, config, (vertex shader args), (fragment shader args))
 *
 * draws with `config` (a const koiw_draw_config *, usually written
 * koiw_draw_config(.color = {{.view = target.view}}, .vertex_count = 3, ...)),
 * which names the targets: texture views, with their formats, which a
 * koiw_texture's view can leave out. Each argument group is converted and
 * type-checked against its shader's parameters, as in koi_launch; the
 * fragment shader's group leaves out its first (input) parameter, which
 * must have the vertex shader's return type. Pipelines are created on first
 * use of each combination of shaders, target formats, state in the config
 * and pointer aliasing, and cached; koiw_draw_prepare takes the same
 * arguments and only creates the pipeline. koiw_draw_depth_only draws
 * without a fragment shader.
 *
 * Render passes are implicit: draws are recorded into the thread's pending
 * command encoder, and consecutive draws to the same targets share one
 * render pass, which ends at the next draw to other targets or anything
 * else recorded (a launch, a copy, a clear) or submitted. Draws load their
 * targets and store them (unless discarded); a pending clear of a target
 * becomes the next pass's load operation. Read results back with
 * koiw_texture_read or koiw_memcpy_from_texture.
 *
 * For what a pass needs set when it begins (occlusion queries, timestamps,
 * other load operations), begin the pass yourself, make it current with
 * koiw_set_render_pass, and draw with a config without targets.
 *
 * WebGPU tracks resource use per render pass: a buffer written by a fragment
 * shader cannot be read as a vertex buffer, index buffer or read-only
 * storage in the same pass.
 */

/* A color target: a texture view, with its format and sample count (a view
 * of a koiw_texture can leave both out; the runtime then attaches its mip
 * level 0, or the koiw_texture_view's first level, and first layer),
 * resolve_view for a multisampled target, depth_slice for a 3D texture,
 * and discard to drop the contents after the pass instead of storing them.
 * blend NULL means no blending (koiw_blend_alpha, koiw_blend_additive and
 * koiw_blend_premultiplied are presets); write_mask 0 means all channels
 * (KOIW_COLOR_WRITE_NONE writes none). Draws load the target's contents:
 * clear it first with koiw_texture_clear. */
#define KOIW_COLOR_WRITE_NONE 0x100u
typedef struct koiw_color_attachment {
  WGPUTextureView view;
  WGPUTextureFormat format;
  uint32_t sample_count;        /* 0 means 1 */
  WGPUTextureView resolve_view; /* multisample resolve target, or NULL */
  uint32_t depth_slice;
  int discard;
  const WGPUBlendState *blend;
  WGPUColorWriteMask write_mask;
} koiw_color_attachment;
extern const WGPUBlendState koiw_blend_alpha, koiw_blend_additive, koiw_blend_premultiplied;

/* The depth/stencil target, likewise; the read-only flags keep an aspect
 * unchanged (and let shaders sample it in the same pass). Clear it first
 * with koiw_clear_depth. */
typedef struct koiw_depth_stencil_attachment {
  WGPUTextureView view;
  WGPUTextureFormat format;
  uint32_t sample_count;
  int depth_read_only;
  int stencil_read_only;
  int discard;
} koiw_depth_stencil_attachment;

#define KOIW_MAX_COLOR_ATTACHMENTS 8

/* A viewport (width 0: the whole target; min_depth and max_depth both 0
 * mean 0 to 1) and a scissor rectangle (width 0: the whole target). */
typedef struct koiw_viewport {
  float x, y, width, height, min_depth, max_depth;
} koiw_viewport;
typedef struct koiw_scissor {
  uint32_t x, y, width, height;
} koiw_scissor;

/* Clears a color target (a texture view usable as a render attachment) to
 * `color`. The clear is recorded into the pending encoder; when the next
 * recorded command is a draw to the view, it becomes that render pass's
 * load operation, at no extra cost. */
koi_result koiw_texture_clear(WGPUTextureView view, WGPUColor color);
/* Clears a depth/stencil target: the aspects its format has. format may be
 * left out (0) for a view of a koiw_texture. */
koi_result koiw_clear_depth(WGPUTextureView view, WGPUTextureFormat format, float depth, uint32_t stencil);

/* What a render pipeline needs to know about the program's render pass,
 * which WebGPU can't report: its attachments' formats and sample count. */
typedef struct koiw_render_targets {
  WGPUTextureFormat color[KOIW_MAX_COLOR_ATTACHMENTS]; /* used up to the first Undefined */
  WGPUTextureFormat depth_stencil;                   /* or Undefined */
  uint32_t sample_count;                             /* 0 means 1 */
} koiw_render_targets;
/* Makes the program's own render pass current on this thread (NULL clears
 * it): draws whose config has no targets go into it. Koi never ends it.
 * While it is current, launches, copies and calls that need submitted work
 * return KOI_ERROR_INVALID_VALUE. */
koi_result koiw_set_render_pass(WGPURenderPassEncoder pass, const koiw_render_targets *targets);
/* The current render pass (the program's, or Koi's for the latest draws),
 * or NULL. Koi's ends at the next call that records anything else. */
WGPURenderPassEncoder koiw_get_render_pass(void);

/* What to draw, where, and the pipeline state. Zero-initialized fields take
 * WebGPU's defaults (triangle list, counter-clockwise front faces, no
 * culling, depth compare "always" with writes off, no stencil test, all
 * samples).
 *
 *   color[i], depth: the targets (up to the first color target without a
 *     view). Consecutive draws to the same targets share a render pass.
 *     Without targets, the draw goes into the program's render pass
 *     (koiw_set_render_pass), and only color[i].blend and write_mask are used.
 *   vertex_count, instance_count (0 means 1), first_vertex, first_instance
 *   indices: a device pointer to index_count indices of index_format (uint32
 *     by default) makes the draw indexed; base_vertex is added to each
 *   indirect: a device pointer to WebGPU's indirect draw arguments (indexed
 *     if indices is set, which then only supplies the buffer and format)
 *   primitive, depth_stencil, multisample: WebGPU's pipeline state (the
 *     depth_stencil format and multisample count come from the targets; zero
 *     stencil read and write masks and a zero multisample mask mean all
 *     bits; an undefined depth compare means "always")
 *   blend: applies to the color targets without their own that can blend.
 *     Targets the fragment shader has no output for are not written.
 *   viewport, scissor, stencil_reference, blend_constant: the dynamic state
 *     for this draw (zero: the whole target, reference 0, constant 0).
 */
typedef struct koiw_draw_config {
  koiw_color_attachment color[KOIW_MAX_COLOR_ATTACHMENTS];
  koiw_depth_stencil_attachment depth;
  uint32_t vertex_count, instance_count, first_vertex, first_instance;
  koi_dptr(const void) indices;
  WGPUIndexFormat index_format;
  uint32_t index_count;
  int32_t base_vertex;
  koi_dptr(const void) indirect;
  WGPUPrimitiveState primitive;
  WGPUDepthStencilState depth_stencil;
  WGPUMultisampleState multisample;
  const WGPUBlendState *blend;
  koiw_viewport viewport;
  koiw_scissor scissor;
  uint32_t stencil_reference;
  WGPUColor blend_constant;
} koiw_draw_config;
#define koiw_draw_config(...) (&(const koiw_draw_config){__VA_ARGS__})

void koi__draw_start(const koiw_draw_config *config, int mode);
koi_result koi__draw_finish(void);
#define KOI__UNPAREN(...) __VA_ARGS__
#define KOI__FSCALL(f, in, args) KOI__FSCALL2(f, in, KOI__UNPAREN args)
#define KOI__FSCALL2(f, in, ...) f(in __VA_OPT__(,) __VA_ARGS__)
#define KOI__DRAW(mode, vs, fs, config, vargs, fargs)              \
  (__extension__({                                                 \
    extern __typeof__(vs) __koi_stub_##vs;                        \
    extern __typeof__(fs) __koi_stub_##fs;                        \
    static __typeof__(vs vargs) koi_vout_;                        \
    koi__draw_start((config), (mode));                            \
    __koi_stub_##vs vargs;                                        \
    KOI__FSCALL(__koi_stub_##fs, koi_vout_, fargs);             \
    koi__draw_finish();                                           \
  }))
#define koiw_draw(vs, fs, config, vargs, fargs) KOI__DRAW(0, vs, fs, config, vargs, fargs)
#define koiw_draw_prepare(vs, fs, config, vargs, fargs) KOI__DRAW(1, vs, fs, config, vargs, fargs)
#define koiw_draw_depth_only(vs, config, vargs)                    \
  (__extension__({                                                 \
    extern __typeof__(vs) __koi_stub_##vs;                        \
    koi__draw_start((config), 2);                                 \
    __koi_stub_##vs vargs;                                        \
    koi__draw_finish();                                           \
  }))

#ifdef KOI_VULKAN
/* ------------------------------------------------------------- Vulkan API
 * Raw layer: native objects.
 *   Resource parameters are Vulkan handles: koiv_texture2d and the other
 *   koiv_ texture types are VkImageViews and koiv_sampler a VkSampler (or a
 *   raw VkImageView or VkSampler with koi_texture_type and friends). Images
 *   are bound in VK_IMAGE_LAYOUT_GENERAL.
 *   koiv_draw targets are image views (koiv_color_attachment,
 *   koiv_depth_attachment) in the layout given (default GENERAL).
 *   koiv_set_command_buffer and koiv_set_rendering record into the
 *   program's own command buffer and dynamic rendering instance.
 * High-level layer: koiv_texture and samplers, made and freed by Koi (or
 * with the context). A koiv_texture's view as a draw target needs no format
 * or extent. Generic parameters (koi_texture2d, koi_sampler) take
 * koiv_texture_handle and koiv_sampler_handle, until the generic API's own
 * handles. */
typedef VkSampler koiv_sampler, koiv_sampler_nonfiltering, koiv_sampler_comparison;
typedef VkImageView koiv_texture1d, koiv_texture2d, koiv_texture2d_array, koiv_texture3d;
typedef VkImageView koiv_texture_cube, koiv_texture_cube_array, koiv_texture2d_ms, koiv_itexture1d;
typedef VkImageView koiv_itexture2d, koiv_itexture2d_array, koiv_itexture3d, koiv_itexture_cube;
typedef VkImageView koiv_itexture_cube_array, koiv_itexture2d_ms, koiv_utexture1d, koiv_utexture2d;
typedef VkImageView koiv_utexture2d_array, koiv_utexture3d, koiv_utexture_cube, koiv_utexture_cube_array;
typedef VkImageView koiv_utexture2d_ms, koiv_depth_texture2d, koiv_depth_texture2d_array, koiv_depth_texture_cube;
typedef VkImageView koiv_depth_texture_cube_array, koiv_depth_texture2d_ms, koiv_storage_texture1d, koiv_storage_texture2d;
typedef VkImageView koiv_storage_texture2d_array, koiv_storage_texture3d, koiv_istorage_texture1d, koiv_istorage_texture2d;
typedef VkImageView koiv_istorage_texture2d_array, koiv_istorage_texture3d, koiv_ustorage_texture1d, koiv_ustorage_texture2d;
typedef VkImageView koiv_ustorage_texture2d_array, koiv_ustorage_texture3d;

/* -- high-level: textures and samplers */
typedef struct koiv_texture {
  VkImage image;
  VkImageView view;
  VkFormat format;
  uint32_t width, height, layers, mip_levels;
  VkSampleCountFlagBits samples;
  struct koiv__tex *koi_internal;
} koiv_texture;
/* format, width and height are required; layers and mip_levels default to
 * 1, samples to VK_SAMPLE_COUNT_1_BIT, and usage to everything the format
 * supports of sampling, storage, attachment and transfers. The image is in
 * VK_IMAGE_LAYOUT_GENERAL from creation on. */
typedef struct koiv_texture_desc {
  VkFormat format;
  uint32_t width, height, layers, mip_levels;
  VkSampleCountFlagBits samples;
  VkImageUsageFlags usage;
} koiv_texture_desc;
#define koiv_texture_desc(...) (&(const koiv_texture_desc){__VA_ARGS__})
koi_result koiv_texture_create(const koiv_texture_desc *desc, koiv_texture *out);
void koiv_texture_destroy(koiv_texture *texture);
/* Copies a whole mip level of one layer from or to host memory; rows are
 * bytes_per_row apart (0: tightly packed). Reads block, like koi_memcpy. */
koi_result koiv_texture_write(const koiv_texture *texture, uint32_t level, uint32_t layer, const void *src,
                              size_t bytes_per_row);
koi_result koiv_texture_read(const koiv_texture *texture, uint32_t level, uint32_t layer, void *dst,
                             size_t bytes_per_row);
/* Clears every level and layer: color formats with value->color, depth and
 * stencil formats with value->depthStencil (NULL: zero). */
koi_result koiv_texture_clear(const koiv_texture *texture, const VkClearValue *value);
/* The handle for a generic texture parameter (koi_texture2d and so on). */
WGPUTextureView koiv_texture_handle(const koiv_texture *texture);

/* A VkSampler from info (NULL: nearest filtering, clamp to edge). */
koi_result koiv_sampler_create(const VkSamplerCreateInfo *info, koiv_sampler *out);
void koiv_sampler_destroy(koiv_sampler sampler);
/* The handle for a generic sampler parameter (koi_sampler and so on). */
WGPUSampler koiv_sampler_handle(koiv_sampler sampler);

/* -- raw: draws */
#define KOIV_MAX_COLOR_ATTACHMENTS 8
/* A color target. format and samples may be left out (0) for a
 * koiv_texture's view; layout 0 means VK_IMAGE_LAYOUT_GENERAL. Vulkan's
 * zero values mean load, store and no clear. resolve_view, when set,
 * receives the average of a multisampled target. A NULL blend writes all
 * channels unblended. */
typedef struct koiv_color_attachment {
  VkImageView view;
  VkFormat format;
  VkSampleCountFlagBits samples;
  VkImageLayout layout;
  VkAttachmentLoadOp load_op;
  VkAttachmentStoreOp store_op;
  VkClearValue clear_value;
  VkImageView resolve_view;
  VkImageLayout resolve_layout;
  const VkPipelineColorBlendAttachmentState *blend;
} koiv_color_attachment;
/* The depth, depth-stencil or stencil target, likewise. read_only keeps
 * depth unchanged; compare is the depth test (0: VK_COMPARE_OP_LESS); the
 * stencil aspect has its own load and store ops (clear_value.depthStencil
 * holds both clear values). */
typedef struct koiv_depth_attachment {
  VkImageView view;
  VkFormat format;
  VkImageLayout layout;
  VkAttachmentLoadOp load_op;
  VkAttachmentStoreOp store_op;
  VkClearValue clear_value;
  int read_only;
  VkCompareOp compare;
  VkAttachmentLoadOp stencil_load_op;
  VkAttachmentStoreOp stencil_store_op;
} koiv_depth_attachment;
/* What a draw into the program's rendering needs to know about it
 * (koiv_set_rendering). */
typedef struct koiv_render_targets {
  VkFormat color[KOIV_MAX_COLOR_ATTACHMENTS]; /* used up to the first VK_FORMAT_UNDEFINED */
  VkFormat depth;                             /* or VK_FORMAT_UNDEFINED */
  VkSampleCountFlagBits samples;              /* 0 means 1 */
  VkExtent2D extent;                          /* the default viewport and scissor */
} koiv_render_targets;

/* What to draw, where, and the pipeline state; zero fields take the
 * defaults (a triangle list, counter-clockwise front faces as on WebGPU,
 * no culling, the whole target as viewport and scissor).
 *   color[i], depth: the targets (up to the first color target without a
 *     view); none: the program's rendering (koiv_set_rendering)
 *   extent: the render area (0: the first target's, for koiv_texture views)
 *   vertex_count, instance_count (0 means 1), first_vertex, first_instance
 *   indices: a device pointer to index_count indices of index_type
 *     (VK_INDEX_TYPE_UINT16 is 0) makes the draw indexed; base_vertex is
 *     added to each
 *   viewport: y points up in clip space, as on WebGPU (Koi flips it)
 *   stencil_test: enables the stencil test with stencil_front and
 *     stencil_back (VkStencilOpState; their reference is
 *     stencil_reference), on a target with a stencil aspect
 *   blend_constant: for VK_BLEND_FACTOR_CONSTANT_COLOR and friends
 *   indirect: a device pointer to draw_count (0 means 1) packed
 *     VkDrawIndirectCommand records, or VkDrawIndexedIndirectCommand ones
 *     with indices (index_count, instance_count and the rest unused) */
typedef struct koiv_draw_config {
  koiv_color_attachment color[KOIV_MAX_COLOR_ATTACHMENTS];
  koiv_depth_attachment depth;
  VkExtent2D extent;
  uint32_t vertex_count, instance_count, first_vertex, first_instance;
  koi_dptr(const void) indices;
  VkIndexType index_type;
  uint32_t index_count;
  int32_t base_vertex;
  VkPrimitiveTopology topology; /* 0: triangle list (Vulkan's 0 is a point list: KOIV_TOPOLOGY_POINT_LIST) */
  VkCullModeFlags cull_mode;
  VkFrontFace front_face;
  VkViewport viewport; /* zero width: the whole target */
  VkRect2D scissor;    /* zero width: the whole target */
  int stencil_test;
  VkStencilOpState stencil_front, stencil_back;
  uint32_t stencil_reference;
  float blend_constant[4];
  koi_dptr(const void) indirect;
  uint32_t draw_count;
  uint32_t patch_control_points; /* koiv_draw_tess: 0 means the tessellation control shader's input size */
} koiv_draw_config;
#define koiv_draw_config(...) (&(const koiv_draw_config){__VA_ARGS__})
/* .topology for a point list, since a zero topology means a triangle list. */
#define KOIV_TOPOLOGY_POINT_LIST VK_PRIMITIVE_TOPOLOGY_MAX_ENUM
extern const VkPipelineColorBlendAttachmentState koiv_blend_alpha_state, koiv_blend_additive_state,
    koiv_blend_premultiplied_state;
#define koiv_blend_alpha (&koiv_blend_alpha_state)
#define koiv_blend_additive (&koiv_blend_additive_state)
#define koiv_blend_premultiplied (&koiv_blend_premultiplied_state)

/* Makes the program's own command buffer current on this thread (NULL
 * clears it), after submitting Koi's pending work. Koi records launches,
 * draws, clears, device-to-device copies, memsets and uploads of up to
 * 64 KiB into it, with a full memory barrier before each, and never ends
 * or submits it. Calls that need a staging buffer or finished work
 * (downloads, larger uploads, texture writes and reads,
 * koi_device_synchronize) return KOI_ERROR_INVALID_VALUE while it is
 * current; koi_submit submits only Koi's own command buffer. The program
 * submits its own (koiv_queue_submit shares Koi's queue). */
koi_result koiv_set_command_buffer(VkCommandBuffer command_buffer);
/* The program's dynamic rendering instance, begun in its current command
 * buffer (NULL ends Koi's use of it): koiv_draw calls without targets draw
 * into it. Koi records only pipeline, descriptor, push-constant, viewport,
 * scissor and draw commands while it is set. */
koi_result koiv_set_rendering(const koiv_render_targets *targets);

void koiv__draw_start(const koiv_draw_config *config, int mode);
void koiv__draw_mesh_start(const koiv_draw_config *config, koi_dim3 groups);
#define KOIV__DRAW(mode, vs, fs, config, vargs, fargs)             \
  (__extension__({                                                 \
    extern __typeof__(vs) __koi_stub_##vs;                        \
    extern __typeof__(fs) __koi_stub_##fs;                        \
    static __typeof__(vs vargs) koi_vout_;                        \
    koiv__draw_start((config), (mode));                           \
    __koi_stub_##vs vargs;                                        \
    KOI__FSCALL(__koi_stub_##fs, koi_vout_, fargs);             \
    koi__draw_finish();                                           \
  }))
#define koiv_draw(vs, fs, config, vargs, fargs) KOIV__DRAW(0, vs, fs, config, vargs, fargs)
/* Draws with tessellation (patches of the tessellation control shader's
 * input size; the config's topology is ignored), a geometry shader, or
 * both. gout is the type the geometry shader emits, which the fragment
 * shader takes. See "Tessellation and geometry shaders". */
#define KOIV__MID(f, args) KOI__FSCALL(__koi_stub_##f, 0, args)
#define koiv_draw_tess(vs, tcs, tes, fs, config, vargs, tcargs, teargs, fargs) \
  (__extension__({                                                 \
    extern __typeof__(vs) __koi_stub_##vs;                        \
    extern __typeof__(tcs) __koi_stub_##tcs;                      \
    extern __typeof__(tes) __koi_stub_##tes;                      \
    extern __typeof__(fs) __koi_stub_##fs;                        \
    static __typeof__(KOIV__MID(tes, teargs)) koi_vout_;          \
    koiv__draw_start((config), 0);                                \
    __koi_stub_##vs vargs;                                        \
    KOIV__MID(tcs, tcargs);                                       \
    KOIV__MID(tes, teargs);                                       \
    KOI__FSCALL(__koi_stub_##fs, koi_vout_, fargs);             \
    koi__draw_finish();                                           \
  }))
#define koiv_draw_geometry(vs, gs, gout, fs, config, vargs, gargs, fargs) \
  (__extension__({                                                 \
    extern __typeof__(vs) __koi_stub_##vs;                        \
    extern __typeof__(gs) __koi_stub_##gs;                        \
    extern __typeof__(fs) __koi_stub_##fs;                        \
    static gout koi_vout_;                                        \
    koiv__draw_start((config), 0);                                \
    __koi_stub_##vs vargs;                                        \
    KOIV__MID(gs, gargs);                                         \
    KOI__FSCALL(__koi_stub_##fs, koi_vout_, fargs);             \
    koi__draw_finish();                                           \
  }))
/* Mesh shading over a grid of mesh workgroups (a koi_dim3), or of task
 * workgroups that choose the mesh grids. vout is the mesh shader's vertex
 * type, which the fragment shader takes; the config's targets and
 * pipeline state apply, its vertex, index and indirect fields don't. See
 * "Task and mesh shaders". */
#define KOIV__LEAD2(f, args) KOIV__LEAD2_(f, KOI__UNPAREN args)
#define KOIV__LEAD2_(f, ...) f(0, 0 __VA_OPT__(,) __VA_ARGS__)
#define KOIV__LEAD3(f, args) KOIV__LEAD3_(f, KOI__UNPAREN args)
#define KOIV__LEAD3_(f, ...) f(0, 0, 0 __VA_OPT__(,) __VA_ARGS__)
#define koiv_draw_mesh(ms, vout, fs, groups, config, margs, fargs) \
  (__extension__({                                                 \
    extern __typeof__(ms) __koi_stub_##ms;                        \
    extern __typeof__(fs) __koi_stub_##fs;                        \
    static vout koi_vout_;                                        \
    koiv__draw_mesh_start((config), (groups));                    \
    KOIV__LEAD2(__koi_stub_##ms, margs);                          \
    KOI__FSCALL(__koi_stub_##fs, koi_vout_, fargs);             \
    koi__draw_finish();                                           \
  }))
#define koiv_draw_mesh_tasks(ts, ms, vout, fs, groups, config, targs, margs, fargs) \
  (__extension__({                                                 \
    extern __typeof__(ts) __koi_stub_##ts;                        \
    extern __typeof__(ms) __koi_stub_##ms;                        \
    extern __typeof__(fs) __koi_stub_##fs;                        \
    static vout koi_vout_;                                        \
    koiv__draw_mesh_start((config), (groups));                    \
    KOIV__MID(ts, targs);                                         \
    KOIV__LEAD3(__koi_stub_##ms, margs);                          \
    KOI__FSCALL(__koi_stub_##fs, koi_vout_, fargs);             \
    koi__draw_finish();                                           \
  }))
#define koiv_draw_tess_geometry(vs, tcs, tes, gs, gout, fs, config, vargs, tcargs, teargs, gargs, fargs) \
  (__extension__({                                                 \
    extern __typeof__(vs) __koi_stub_##vs;                        \
    extern __typeof__(tcs) __koi_stub_##tcs;                      \
    extern __typeof__(tes) __koi_stub_##tes;                      \
    extern __typeof__(gs) __koi_stub_##gs;                        \
    extern __typeof__(fs) __koi_stub_##fs;                        \
    static gout koi_vout_;                                        \
    koiv__draw_start((config), 0);                                \
    __koi_stub_##vs vargs;                                        \
    KOIV__MID(tcs, tcargs);                                       \
    KOIV__MID(tes, teargs);                                       \
    KOIV__MID(gs, gargs);                                         \
    KOI__FSCALL(__koi_stub_##fs, koi_vout_, fargs);             \
    koi__draw_finish();                                           \
  }))
#define koiv_draw_prepare(vs, fs, config, vargs, fargs) KOIV__DRAW(1, vs, fs, config, vargs, fargs)
#define koiv_draw_depth_only(vs, config, vargs)                    \
  (__extension__({                                                 \
    extern __typeof__(vs) __koi_stub_##vs;                        \
    koiv__draw_start((config), 2);                                \
    __koi_stub_##vs vargs;                                        \
    koi__draw_finish();                                           \
  }))
#endif

/* -------------------------------------------------------------- Metal API
 * Raw layer: native objects, passed as opaque pointers so C programs can
 * hold them.
 *   Resource parameters are Metal objects: koim_texture2d and the other
 *   koim_ texture types are id<MTLTexture> and koim_sampler an
 *   id<MTLSamplerState> (cast from void *, or from id with __bridge-free
 *   casts in Objective-C without ARC).
 *   koim_draw targets are id<MTLTexture>s (koim_color_attachment,
 *   koim_depth_attachment); the pipeline state takes their formats and
 *   sample counts.
 *   koim_set_command_buffer and koim_set_render_encoder record into the
 *   program's own command buffer and render command encoder.
 * High-level layer: koim_texture and samplers, made and freed by Koi.
 * Generic parameters (koi_texture2d, koi_sampler) take koim_texture_handle
 * and koim_sampler_handle, until the generic API's own handles. */
typedef struct koim__sampler *koim_sampler, *koim_sampler_nonfiltering, *koim_sampler_comparison;
typedef struct koim__texture *koim_texture1d, *koim_texture2d, *koim_texture2d_array, *koim_texture3d;
typedef struct koim__texture *koim_texture_cube, *koim_texture_cube_array, *koim_texture2d_ms, *koim_itexture1d;
typedef struct koim__texture *koim_itexture2d, *koim_itexture2d_array, *koim_itexture3d, *koim_itexture_cube;
typedef struct koim__texture *koim_itexture_cube_array, *koim_itexture2d_ms, *koim_utexture1d, *koim_utexture2d;
typedef struct koim__texture *koim_utexture2d_array, *koim_utexture3d, *koim_utexture_cube, *koim_utexture_cube_array;
typedef struct koim__texture *koim_utexture2d_ms, *koim_depth_texture2d, *koim_depth_texture2d_array, *koim_depth_texture_cube;
typedef struct koim__texture *koim_depth_texture_cube_array, *koim_depth_texture2d_ms, *koim_storage_texture1d, *koim_storage_texture2d;
typedef struct koim__texture *koim_storage_texture2d_array, *koim_storage_texture3d, *koim_istorage_texture1d, *koim_istorage_texture2d;
typedef struct koim__texture *koim_istorage_texture2d_array, *koim_istorage_texture3d, *koim_ustorage_texture1d, *koim_ustorage_texture2d;
typedef struct koim__texture *koim_ustorage_texture2d_array, *koim_ustorage_texture3d;

#ifdef KOI_METAL
/* -- high-level: textures and samplers */
typedef struct koim_texture {
  void *texture;        /* id<MTLTexture> */
  unsigned long format; /* MTLPixelFormat */
  uint32_t width, height, layers, mip_levels, samples;
} koim_texture;
/* format (an MTLPixelFormat), width and height are required; layers,
 * mip_levels and samples default to 1. The texture is 2D (2D array with
 * layers > 1, multisampled with samples > 1), in private GPU memory, and
 * usage (MTLTextureUsage) defaults to shader reads, render targets and,
 * for color formats that aren't multisampled, shader writes. */
typedef struct koim_texture_desc {
  unsigned long format;
  uint32_t width, height, layers, mip_levels, samples;
  unsigned long usage;
} koim_texture_desc;
#define koim_texture_desc(...) (&(const koim_texture_desc){__VA_ARGS__})
koi_result koim_texture_create(const koim_texture_desc *desc, koim_texture *out);
void koim_texture_destroy(koim_texture *texture);
/* Copies a whole mip level of one layer from or to host memory; rows are
 * bytes_per_row apart (0: tightly packed). Reads block, like koi_memcpy. */
koi_result koim_texture_write(const koim_texture *texture, uint32_t level, uint32_t layer, const void *src,
                              size_t bytes_per_row);
koi_result koim_texture_read(const koim_texture *texture, uint32_t level, uint32_t layer, void *dst,
                             size_t bytes_per_row);
/* Clears every level and layer: color formats to color, depth and stencil
 * formats to depth and stencil. */
koi_result koim_texture_clear(const koim_texture *texture, const double color[4], double depth, uint32_t stencil);
/* The handle for a generic texture parameter (koi_texture2d and so on). */
WGPUTextureView koim_texture_handle(const koim_texture *texture);

/* An id<MTLSamplerState> from descriptor (an MTLSamplerDescriptor *; NULL:
 * nearest filtering, clamp to edge). */
koi_result koim_sampler_create(const void *descriptor, koim_sampler *out);
void koim_sampler_destroy(koim_sampler sampler);
/* The handle for a generic sampler parameter (koi_sampler and so on). */
WGPUSampler koim_sampler_handle(koim_sampler sampler);

/* -- raw: draws
 * Metal enums whose zero value isn't the default are given with these:
 * KOIM_DONT_CARE for MTLLoadActionDontCare and MTLStoreActionDontCare,
 * KOIM_NEVER for MTLCompareFunctionNever, KOIM_PRIMITIVE_POINT for
 * MTLPrimitiveTypePoint. */
#define KOIM_MAX_COLOR_ATTACHMENTS 8
#define KOIM_DONT_CARE 0x7fffffffUL
#define KOIM_NEVER 0x7fffffffUL
#define KOIM_PRIMITIVE_POINT 0x7fffffffUL
/* Blending of a color target (MTLRenderPipelineColorAttachmentDescriptor):
 * operations are MTLBlendOperation (0: add), factors MTLBlendFactor, and
 * write_mask an MTLColorWriteMask (0: all channels; KOIM_WRITE_NONE: none). */
#define KOIM_WRITE_NONE 0x7fffffffUL
typedef struct koim_blend {
  int enabled;
  unsigned long rgb_op, alpha_op;
  unsigned long src_rgb, dst_rgb, src_alpha, dst_alpha;
  unsigned long write_mask;
} koim_blend;
extern const koim_blend koim_blend_alpha_state, koim_blend_additive_state, koim_blend_premultiplied_state;
#define koim_blend_alpha (&koim_blend_alpha_state)
#define koim_blend_additive (&koim_blend_additive_state)
#define koim_blend_premultiplied (&koim_blend_premultiplied_state)
/* A color target: an id<MTLTexture> at a mip level and slice. Zero actions
 * mean load and store (MTLLoadAction and MTLStoreAction otherwise; Clear
 * uses clear_color). resolve_texture, when set, receives the average of a
 * multisampled target. A NULL blend writes all channels unblended. */
typedef struct koim_color_attachment {
  void *texture;
  uint32_t level, slice;
  unsigned long load_action, store_action;
  double clear_color[4];
  void *resolve_texture;
  const koim_blend *blend;
} koim_color_attachment;
/* The depth, depth-stencil or stencil target, likewise. read_only keeps
 * depth unchanged; compare is the depth test (MTLCompareFunction, 0: less);
 * the stencil aspect has its own actions. */
typedef struct koim_depth_attachment {
  void *texture;
  uint32_t level, slice;
  unsigned long load_action, store_action;
  double clear_depth;
  uint32_t clear_stencil;
  int read_only;
  unsigned long compare;
  unsigned long stencil_load_action, stencil_store_action;
} koim_depth_attachment;
/* One face's stencil test: compare is an MTLCompareFunction (0: always),
 * the operations MTLStencilOperation (0: keep); masks of 0 mean 0xff. */
typedef struct koim_stencil {
  unsigned long compare, fail, depth_fail, pass;
  uint32_t read_mask, write_mask;
} koim_stencil;
typedef struct koim_viewport {
  double x, y, width, height, znear, zfar; /* znear = zfar = 0 means 0 to 1 */
} koim_viewport;
typedef struct koim_scissor {
  uint32_t x, y, width, height;
} koim_scissor;
/* What a draw into the program's render encoder needs to know about its
 * targets (koim_set_render_encoder): MTLPixelFormats. */
typedef struct koim_render_targets {
  unsigned long color[KOIM_MAX_COLOR_ATTACHMENTS]; /* used up to the first 0 */
  unsigned long depth, stencil;                    /* or 0 */
  uint32_t samples;                                /* 0 means 1 */
} koim_render_targets;

/* What to draw, where, and the pipeline state; zero fields take the
 * defaults (triangles, counter-clockwise front faces as on WebGPU, no
 * culling, the whole target as viewport and scissor).
 *   color[i], depth: the targets (up to the first color target without a
 *     texture); none: the program's render encoder (koim_set_render_encoder)
 *   vertex_count, instance_count (0 means 1), first_vertex, first_instance
 *   indices: a device pointer to index_count indices of index_type
 *     (MTLIndexType: 0 is 16-bit) makes the draw indexed; base_vertex is
 *     added to each
 *   primitive_type: MTLPrimitiveType (0: triangles; KOIM_PRIMITIVE_POINT)
 *   stencil_test: enables the stencil test with stencil_front and
 *     stencil_back, on a target with a stencil aspect
 *   indirect: a device pointer to draw_count (0 means 1) packed
 *     MTLDrawPrimitivesIndirectArguments records, or
 *     MTLDrawIndexedPrimitivesIndirectArguments ones with indices */
typedef struct koim_draw_config {
  koim_color_attachment color[KOIM_MAX_COLOR_ATTACHMENTS];
  koim_depth_attachment depth;
  uint32_t vertex_count, instance_count, first_vertex, first_instance;
  koi_dptr(const void) indices;
  unsigned long index_type;
  uint32_t index_count;
  int32_t base_vertex;
  unsigned long primitive_type;
  unsigned long cull_mode; /* MTLCullMode */
  int front_clockwise;     /* clockwise front faces */
  koim_viewport viewport;  /* zero width: the whole target */
  koim_scissor scissor;    /* zero width: the whole target */
  int stencil_test;
  koim_stencil stencil_front, stencil_back;
  uint32_t stencil_reference;
  float blend_constant[4];
  koi_dptr(const void) indirect;
  uint32_t draw_count;
} koim_draw_config;
#define koim_draw_config(...) (&(const koim_draw_config){__VA_ARGS__})

/* Makes the program's own command buffer (an id<MTLCommandBuffer>) current
 * on this thread (NULL clears it), after submitting Koi's pending work.
 * Koi encodes launches, draws, texture clears and writes, device-to-device
 * copies, memsets and uploads into it, each with its own encoder that it
 * ends before returning, and never commits it. Calls that need finished
 * work (downloads, texture reads, koi_device_synchronize) return
 * KOI_ERROR_INVALID_VALUE while it is current. */
koi_result koim_set_command_buffer(void *command_buffer);
/* The program's render command encoder (an id<MTLRenderCommandEncoder>,
 * NULL ends Koi's use of it): koim_draw calls without targets draw into
 * it. Koi sets only pipeline, depth-stencil, resource, viewport, scissor
 * and draw state while it is set. */
koi_result koim_set_render_encoder(void *encoder, const koim_render_targets *targets);

void koim__draw_start(const koim_draw_config *config, int mode);
#define KOIM__DRAW(mode, vs, fs, config, vargs, fargs)             \
  (__extension__({                                                 \
    extern __typeof__(vs) __koi_stub_##vs;                        \
    extern __typeof__(fs) __koi_stub_##fs;                        \
    static __typeof__(vs vargs) koi_vout_;                        \
    koim__draw_start((config), (mode));                           \
    __koi_stub_##vs vargs;                                        \
    KOI__FSCALL(__koi_stub_##fs, koi_vout_, fargs);             \
    koi__draw_finish();                                           \
  }))
/* Draws with a vertex and a fragment shader (generic or __koim_), as
 * koiw_draw. koim_draw_prepare makes the pipeline without drawing. */
#define koim_draw(vs, fs, config, vargs, fargs) KOIM__DRAW(0, vs, fs, config, vargs, fargs)
#define koim_draw_prepare(vs, fs, config, vargs, fargs) KOIM__DRAW(1, vs, fs, config, vargs, fargs)
/* Mesh shading over a grid of mesh workgroups (a koi_dim3), or of object
 * workgroups that choose the mesh grids. vout is the mesh shader's vertex
 * type, which the fragment shader takes; the config's targets and pipeline
 * state apply, its vertex, index and indirect fields don't. See "Object and
 * mesh shaders". */
void koim__draw_mesh_start(const koim_draw_config *config, koi_dim3 groups);
#define KOIM__LEAD(f, args) KOIM__LEAD_(f, KOI__UNPAREN args)
#define KOIM__LEAD_(f, ...) f(0 __VA_OPT__(,) __VA_ARGS__)
#define KOIM__LEAD2(f, args) KOIM__LEAD2_(f, KOI__UNPAREN args)
#define KOIM__LEAD2_(f, ...) f(0, 0 __VA_OPT__(,) __VA_ARGS__)
#define KOIM__LEAD3(f, args) KOIM__LEAD3_(f, KOI__UNPAREN args)
#define KOIM__LEAD3_(f, ...) f(0, 0, 0 __VA_OPT__(,) __VA_ARGS__)
#define koim_draw_mesh(ms, vout, fs, groups, config, margs, fargs) \
  (__extension__({                                                 \
    extern __typeof__(ms) __koi_stub_##ms;                        \
    extern __typeof__(fs) __koi_stub_##fs;                        \
    static vout koi_vout_;                                        \
    koim__draw_mesh_start((config), (groups));                    \
    KOIM__LEAD2(__koi_stub_##ms, margs);                          \
    KOI__FSCALL(__koi_stub_##fs, koi_vout_, fargs);             \
    koi__draw_finish();                                           \
  }))
#define koim_draw_mesh_objects(os, ms, vout, fs, groups, config, oargs, margs, fargs) \
  (__extension__({                                                 \
    extern __typeof__(os) __koi_stub_##os;                        \
    extern __typeof__(ms) __koi_stub_##ms;                        \
    extern __typeof__(fs) __koi_stub_##fs;                        \
    static vout koi_vout_;                                        \
    koim__draw_mesh_start((config), (groups));                    \
    KOIM__LEAD(__koi_stub_##os, oargs);                           \
    KOIM__LEAD3(__koi_stub_##ms, margs);                          \
    KOI__FSCALL(__koi_stub_##fs, koi_vout_, fargs);             \
    koi__draw_finish();                                           \
  }))
/* Runs a __koim_tile__ shader over every tile of the config's targets (or
 * of the program's render encoder, whose pass has the shader's workgroup
 * size as its tile size), after the work before it. */
#define koim_dispatch_tile(ts, config, args)                       \
  (__extension__({                                                 \
    extern __typeof__(ts) __koi_stub_##ts;                        \
    koim__draw_start((config), 3);                                \
    __koi_stub_##ts args;                                         \
    koi__draw_finish();                                           \
  }))
#define koim_draw_depth_only(vs, config, vargs)                    \
  (__extension__({                                                 \
    extern __typeof__(vs) __koi_stub_##vs;                        \
    koim__draw_start((config), 2);                                \
    __koi_stub_##vs vargs;                                        \
    koi__draw_finish();                                           \
  }))
#endif

/* ---- OpenGL ES 2.0 graphics (koigles20_)
 * Shaders: generic ones, and __koigles20_vertex__ and __koigles20_fragment__
 * ones, in the GLSL ES 1.00 subset (see "OpenGL ES 2.0 shaders" in the
 * README): no unsigned integers (they are ints), bitwise operators, while
 * loops, switch, or arrays indexed by anything but constants and for-loop
 * indices. A shader's by-value parameters and the pointers it reads at
 * constant indices are uniforms, set from host memory at each draw;
 * pointers it reads at other indices are float data textures (float
 * elements only; needs OES_texture_float). Its textures are 2D and cube
 * textures, sampled with the state of the one sampler each is used with.
 * There are no compute shaders: kernels run on the CPU.
 *
 * Raw handles: a texture parameter (koigles20_texture2d,
 * koigles20_texture_cube) takes a GL texture name, as
 * koigles20_texture_name(name); a sampler is Koi's
 * (koigles20_sampler_create). */
typedef struct koigles20__texture *koigles20_texture2d, *koigles20_texture_cube;
/* The raw handle of GL texture name. */
#define koigles20_texture_name(name) ((struct koigles20__texture *)(uintptr_t)(name))
typedef struct koigles20__sampler *koigles20_sampler;

#ifdef KOI_GLES20
/* Filters and wrap modes are GL enums; 0 means GL_NEAREST and
 * GL_CLAMP_TO_EDGE (a texture whose size isn't a power of two can only be
 * sampled with GL_CLAMP_TO_EDGE and without mipmaps on OpenGL ES 2.0). */
typedef struct koigles20_sampler_desc {
  unsigned min_filter, mag_filter, wrap_s, wrap_t;
} koigles20_sampler_desc;
#define koigles20_sampler_desc(...) (&(const koigles20_sampler_desc){__VA_ARGS__})
/* desc NULL: nearest filtering, clamp to edge. */
koi_result koigles20_sampler_create(const koigles20_sampler_desc *desc, koigles20_sampler *out);
void koigles20_sampler_destroy(koigles20_sampler sampler);
/* The handle for a generic sampler parameter (koi_sampler). */
WGPUSampler koigles20_sampler_handle(koigles20_sampler sampler);

/* -- high-level: textures
 * format: GL_RGBA (0 means it), GL_RGB, GL_LUMINANCE, GL_LUMINANCE_ALPHA or
 * GL_ALPHA, with type GL_UNSIGNED_BYTE (0 means it), GL_FLOAT
 * (OES_texture_float) or GL_HALF_FLOAT_OES; or a depth or stencil format
 * (GL_DEPTH_COMPONENT16, GL_STENCIL_INDEX8, GL_DEPTH24_STENCIL8_OES), which
 * makes a renderbuffer for a draw's depth attachment. cube: a cube texture
 * (six faces, square). mip_levels defaults to 1. */
typedef struct koigles20_texture_desc {
  unsigned format, type;
  uint32_t width, height, mip_levels;
  int cube;
} koigles20_texture_desc;
#define koigles20_texture_desc(...) (&(const koigles20_texture_desc){__VA_ARGS__})
typedef struct koigles20_texture {
  unsigned texture;      /* the GL texture name (0 for a renderbuffer) */
  unsigned renderbuffer; /* depth and stencil formats: the GL renderbuffer name */
  unsigned format, type;
  uint32_t width, height, mip_levels;
  int cube;
} koigles20_texture;
koi_result koigles20_texture_create(const koigles20_texture_desc *desc, koigles20_texture *out);
void koigles20_texture_destroy(koigles20_texture *texture);
/* Writes a whole mip level of one face (0 for 2D textures; 0 to 5 for +x,
 * -x, +y, -y, +z, -z) from tightly packed rows, top row first. */
koi_result koigles20_texture_write(const koigles20_texture *texture, uint32_t level, uint32_t face, const void *src);
/* Reads level 0 of a GL_RGBA, GL_UNSIGNED_BYTE texture (face 0), top row
 * first. It waits for the draws before it. */
koi_result koigles20_texture_read(const koigles20_texture *texture, uint32_t face, void *dst);
/* Clears every level and face to color (depth and stencil for those formats). */
koi_result koigles20_texture_clear(const koigles20_texture *texture, const double color[4], double depth,
                                   uint32_t stencil);
/* The handle for a generic texture parameter (koi_texture2d, koi_texture_cube). */
WGPUTextureView koigles20_texture_handle(const koigles20_texture *texture);

/* -- raw: draws
 * GL enums whose zero value isn't the default are given with these:
 * KOIGLES20_ZERO for the blend factor GL_ZERO and KOIGLES20_POINTS for the
 * primitive GL_POINTS. */
#define KOIGLES20_MAX_COLOR_ATTACHMENTS 4
#define KOIGLES20_ZERO 0x7fffffffu
#define KOIGLES20_POINTS 0x7fffffffu
#define KOIGLES20_WRITE_NONE 0x7fffffffu
/* Blending, for every color target (OpenGL ES 2.0 has one blend state):
 * equations are GL enums (0: GL_FUNC_ADD), factors too (0: GL_ONE for the
 * sources, GL_ZERO for the destinations), write_mask has bits 1, 2, 4, 8
 * for red, green, blue and alpha (0: all; KOIGLES20_WRITE_NONE: none). */
typedef struct koigles20_blend {
  int enabled;
  unsigned rgb_op, alpha_op;
  unsigned src_rgb, dst_rgb, src_alpha, dst_alpha;
  unsigned write_mask;
} koigles20_blend;
extern const koigles20_blend koigles20_blend_alpha_state, koigles20_blend_additive_state,
    koigles20_blend_premultiplied_state;
#define koigles20_blend_alpha (&koigles20_blend_alpha_state)
#define koigles20_blend_additive (&koigles20_blend_additive_state)
#define koigles20_blend_premultiplied (&koigles20_blend_premultiplied_state)
/* A color target: a GL texture name, at a mip level and, for cube
 * textures, a face (0 to 5). clear clears it to clear_color first.
 * width and height are the level's size; 0 takes it from Koi's own
 * textures (koigles20_texture_create). Several targets need
 * EXT_draw_buffers. */
typedef struct koigles20_color_attachment {
  unsigned texture;
  uint32_t level, face;
  uint32_t width, height;
  int clear;
  double clear_color[4];
} koigles20_color_attachment;
/* The depth and stencil target: a GL renderbuffer. compare is the depth
 * test (a GL enum, 0: GL_LESS); read_only keeps depth unchanged. */
typedef struct koigles20_depth_attachment {
  unsigned renderbuffer;
  int has_stencil;
  int clear;
  double clear_depth;
  uint32_t clear_stencil;
  int read_only;
  unsigned compare;
} koigles20_depth_attachment;
/* A face's stencil test: compare is a GL enum (0: GL_ALWAYS), the
 * operations GL enums (0: GL_KEEP); masks of 0 mean 0xff. */
typedef struct koigles20_stencil {
  unsigned compare, fail, depth_fail, pass;
  uint32_t read_mask, write_mask;
} koigles20_stencil;
typedef struct koigles20_viewport {
  double x, y, width, height, znear, zfar; /* znear = zfar = 0 means 0 to 1 */
} koigles20_viewport;
typedef struct koigles20_scissor {
  uint32_t x, y, width, height;
} koigles20_scissor;
/* What to draw, where, and the state; zero fields take the defaults
 * (triangles, counter-clockwise front faces, no culling, the whole target).
 * Coordinates are WebGPU's: viewports and scissors from the top left,
 * clip-space depth from 0 to 1.
 *   color[i], depth: the targets (up to the first color target without a
 *     texture); none: the program's current framebuffer (the window's
 *     surface when it is framebuffer 0), which color[0].clear and
 *     depth.clear (with its depth and stencil) clear
 *   vertex_count, instance_count (0 means 1; more needs instancing:
 *     ANGLE_instanced_arrays, EXT_instanced_arrays or OpenGL ES 3)
 *   indices: a device pointer to index_count indices of index_type (a GL
 *     enum, 0: GL_UNSIGNED_SHORT; GL_UNSIGNED_INT needs
 *     OES_element_index_uint) makes the draw indexed
 *   primitive: a GL enum (0: GL_TRIANGLES; KOIGLES20_POINTS) */
typedef struct koigles20_draw_config {
  koigles20_color_attachment color[KOIGLES20_MAX_COLOR_ATTACHMENTS];
  koigles20_depth_attachment depth;
  uint32_t vertex_count, instance_count, first_vertex;
  koi_dptr(const void) indices;
  unsigned index_type;
  uint32_t index_count;
  unsigned primitive;
  unsigned cull_mode; /* GL_FRONT, GL_BACK or 0 */
  int front_clockwise;
  const koigles20_blend *blend;
  koigles20_viewport viewport; /* zero width: the whole target */
  koigles20_scissor scissor;   /* zero width: the whole target */
  int stencil_test;
  koigles20_stencil stencil_front, stencil_back;
  uint32_t stencil_reference;
  float blend_constant[4];
} koigles20_draw_config;
#define koigles20_draw_config(...) (&(const koigles20_draw_config){__VA_ARGS__})

void koigles20__draw_start(const koigles20_draw_config *config, int mode);
#define KOIGLES20__DRAW(mode, vs, fs, config, vargs, fargs)        \
  (__extension__({                                                 \
    extern __typeof__(vs) __koi_stub_##vs;                        \
    extern __typeof__(fs) __koi_stub_##fs;                        \
    static __typeof__(vs vargs) koi_vout_;                        \
    koigles20__draw_start((config), (mode));                      \
    __koi_stub_##vs vargs;                                        \
    KOI__FSCALL(__koi_stub_##fs, koi_vout_, fargs);             \
    koi__draw_finish();                                           \
  }))
/* Draws with a vertex and a fragment shader (generic or __koigles20_), as
 * koiw_draw. koigles20_draw_prepare compiles and links them without
 * drawing. */
#define koigles20_draw(vs, fs, config, vargs, fargs) KOIGLES20__DRAW(0, vs, fs, config, vargs, fargs)
#define koigles20_draw_prepare(vs, fs, config, vargs, fargs) KOIGLES20__DRAW(1, vs, fs, config, vargs, fargs)
#define koigles20_draw_depth_only(vs, config, vargs)               \
  (__extension__({                                                 \
    extern __typeof__(vs) __koi_stub_##vs;                        \
    koigles20__draw_start((config), 2);                           \
    __koi_stub_##vs vargs;                                        \
    koi__draw_finish();                                           \
  }))
#endif

/* Textures and samplers.
 *
 * Kernels and shaders take WebGPU's own WGPUTextureView and WGPUSampler
 * (see "Texture and sampler parameters" above), which the program creates
 * with WebGPU (on koiw_context_get_device(koi_get_context())) and releases
 * itself. The functions below
 * add copies between textures and host or device memory, and an opt-in
 * convenience layer, koiw_texture. */

/* Copies between a texture region and memory (host or device, inferred
 * from the pointer, as in koi_memcpy). `texture` names the texture, mip
 * level, origin and aspect, as for wgpuQueueWriteTexture; size may be NULL,
 * and zero width, height or depth (layers) mean "to the edge of the level".
 * Rows are bytes_per_row apart (0: tightly packed, in blocks for compressed
 * formats) and images rows_per_image rows apart (0: tightly packed). For
 * device memory WebGPU requires bytes_per_row to be a multiple of 256.
 * Reads into host memory block, like koi_memcpy. Depth/stencil formats copy
 * the aspect given (depth only or stencil only). */
koi_result koiw_memcpy_to_texture(const WGPUTexelCopyTextureInfo *texture, const WGPUExtent3D *size,
                               koi_dptr(const void) src, size_t bytes_per_row, size_t rows_per_image);
koi_result koiw_memcpy_from_texture(koi_dptr(void) dst, const WGPUTexelCopyTextureInfo *texture, const WGPUExtent3D *size,
                                 size_t bytes_per_row, size_t rows_per_image);

/* Samplers: a WGPUSampler from desc with Koi's defaults. desc may be NULL
 * (nearest filtering, clamp to edge); a zero lodMaxClamp means 32 and a zero
 * maxAnisotropy means 1. Release it with wgpuSamplerRelease. */
koi_result koiw_sampler_create(const WGPUSamplerDescriptor *desc, WGPUSampler *out);

/* koiw_texture: the opt-in convenience layer. A texture and a view of it,
 * both public WebGPU handles: pass `view` to kernels, shaders and render
 * passes and `texture` to WebGPU. Views a koiw_texture hands out are known
 * to the runtime, which
 *   - checks them against the parameter they're passed to (format, sample
 *     type, dimension, multisampling) and names the parameter in errors;
 *   - binds the view of the shape the parameter needs instead (a cube view
 *     of a 6-layer texture, the depth aspect of a depth-stencil texture, a
 *     single mip level for storage textures and render targets);
 *   - lets render-pass attachments leave out their format and sample count.
 * The program owns both handles through the koiw_texture: release them with
 * koiw_texture_destroy (or koi_context_destroy), not with WebGPU. */
typedef struct koiw_texture {
  WGPUTexture texture;
  WGPUTextureView view;
} koiw_texture;

/* Zero fields take defaults: dimension 2D, depth_or_layers, mip_levels and
 * sample_count 1, and usage TextureBinding | CopySrc | CopyDst, plus
 * RenderAttachment and StorageBinding where the format allows them. Any
 * WebGPU texture format can be used; formats that need an adapter feature
 * (compressed formats, for example) fail with KOI_ERROR_UNSUPPORTED where
 * the device lacks it. */
typedef struct koiw_texture_desc {
  WGPUTextureDimension dimension;
  uint32_t width, height, depth_or_layers;
  uint32_t mip_levels, sample_count;
  WGPUTextureFormat format;
  WGPUTextureUsage usage;
  const WGPUTextureFormat *view_formats;
  size_t view_format_count;
  const char *label;
} koiw_texture_desc;
koi_result koiw_texture_create(const koiw_texture_desc *desc, koiw_texture *out);
/* A koiw_texture restricted to some mip levels and layers of `t` (and
 * optionally viewed in another compatible format), usable wherever t is. It
 * shares t's storage and must be destroyed before t. Zero counts mean "the
 * rest". */
typedef struct koiw_texture_view_desc {
  uint32_t base_mip_level, mip_level_count;
  uint32_t base_array_layer, array_layer_count;
  WGPUTextureFormat format;
} koiw_texture_view_desc;
koi_result koiw_texture_view(koiw_texture t, const koiw_texture_view_desc *desc, koiw_texture *out);
koi_result koiw_texture_destroy(koiw_texture t);

/* Copies between a koiw_texture and memory, as koiw_memcpy_to_texture and
 * koiw_memcpy_from_texture. region may be NULL (all of mip level 0); its mip
 * level and z are relative to the texture's first level and layer (for a
 * koiw_texture_view), and zero width, height or depth mean "to the edge". */
typedef struct koiw_texture_region {
  uint32_t mip_level;
  uint32_t x, y, z;
  uint32_t width, height, depth;
  WGPUTextureAspect aspect;
} koiw_texture_region;
koi_result koiw_texture_write(koiw_texture dst, const koiw_texture_region *region, koi_dptr(const void) src, size_t bytes_per_row,
                           size_t rows_per_image);
koi_result koiw_texture_read(koi_dptr(void) dst, koiw_texture src, const koiw_texture_region *region, size_t bytes_per_row,
                          size_t rows_per_image);

/* Waits for the next frame. On the web it waits for the browser's next
 * animation frame (requestAnimationFrame), so that a render loop can be a
 * plain loop in main under JSPI; it also lets queued WebGPU callbacks run.
 * Natively it returns at once: presenting to a window already paces frames. */
koi_result koi_wait_frame(void);

#ifdef __cplusplus
}
#endif

/*
 * ------------------------------------------------------------- internal
 * The interface between code generated by the Koi device pass and the
 * runtime. Not a public API: it changes whenever the generator and
 * runtime change together, guarded by KOI__ABI_VERSION.
 */

#ifdef __cplusplus
extern "C" {
#endif

#define KOI__ABI_VERSION 13
#define KOI__MAX_BINDINGS 64 /* pointer parameters per kernel */
#define KOI__MAX_HANDLES 64  /* texture and sampler parameters per kernel or shader */
#define KOI__MAX_VERTEX_BUFFERS 16

/* Flags on items and kernels. */
enum koi__flags {
  KOI__F16 = 1,              /* uses f16: needs `enable f16;` and the shader-f16 feature */
  KOI__NO_IMMEDIATES = 2,    /* kernel: the argument block cannot be immediates (it has arrays) */
  KOI__UNIFORM_STD = 4,      /* the argument block needs storage layout: immediates, uniform_buffer_standard_layout or a storage buffer */
  KOI__TEMPLATE = 8,         /* item: a function with pointer parameters, instantiated per call (below) */
  KOI__BARRIER = 16,         /* kernel: may reach a barrier (the CPU runtime runs its invocations as fibers) */
  KOI__PRINT = 32,           /* uses device printf or assert: the print buffer (below) */
  KOI__WGSL_BODY = 64,       /* kernel: its body is a .wgsl file with no C body (nothing for CPU contexts) */
  KOI__SUBGROUPS = 128,      /* uses subgroups: needs `enable subgroups;` and the subgroups feature */
  KOI__MEMORY_MODEL = 256,   /* GLSL: acquire/release atomics: the Vulkan memory model */
  KOI__COOPMAT = 512,        /* GLSL: cooperative matrices; "// koi-coopmat: M,N,K,A,B,C,R" lines name the multiplies */
  KOI__WGVAR = 1024,         /* MSL item: a workgroup variable, KOI_WGVAR(type, name, dims), declared by the kernel */
  KOI__ATOMIC64 = 2048,      /* MSL: 64-bit atomics (min and max) */
  KOI__BROKEN = 1u << 30     /* GLSL item or kernel the device pass could not translate: its text is the reason */
};

/* The backends a kernel was compiled for (koi__kernel.backends). */
enum koi__backend { KOI__BK_WEBGPU = 1, KOI__BK_VULKAN = 2, KOI__BK_CPU = 4, KOI__BK_METAL = 8, KOI__BK_GLES20 = 16 };

/* Device printf and assert. A module that uses them declares
 *   @group(G) @binding(KOI__PRINT_BINDING) var<storage, read_write>
 *       koi_print: array<atomic<u32>>;
 * (G = 0 for kernels, 2 for fragment shaders). Words 0-3 are a header: [0]
 * counts the words reserved so far (it can pass the capacity), [1] the
 * records dropped for lack of space. Records follow from word 4, each its
 * format id (koi__fmt.id) and then its values: one word per conversion
 * (integers as is, floats as f32 bits), and sizeof(void *) / 4 words for %p.
 * An assert record has nine values: num_workgroups.x (0 outside kernels),
 * workgroup_id.xyz, local_id.xyz and frag_coord.xy (f32 bits). */
#define KOI__PRINT_BINDING 127
enum koi__fmt_kind { KOI__FMT_PRINTF = 0, KOI__FMT_ASSERT = 1 };
typedef struct koi__fmt {
  unsigned id;       /* FNV-1a hash of kind, file, line and text */
  unsigned kind;     /* koi__fmt_kind */
  const char *text;  /* printf: the format (%s literals substituted); assert: the condition */
  const char *file;
  unsigned line;
  const char *func;  /* assert: the function */
} koi__fmt;

/* Function templates. A device function with pointer parameters is
 * instantiated for each combination of storage its pointers refer to:
 *   "fn $fn{H}$<params>) ..."   the head; H is 1 if <params> is not empty
 *   "$pK$"                      the storage of pointer parameter K
 *   "$aK$"                      that storage as a template argument
 *   "$call{NAME|H|A0|A1...}$<args>)"  a call of template NAME, with the
 *                               argument storages A0.. and its other args
 * A template argument is a module-scope name (used directly), or
 * "F:<type>:<expr>", function-local storage: the instance takes an extra
 * leading parameter pk_K: ptr<function, <type>>, uses (*pk_K) as its
 * storage, and the call passes &(<expr>). Instances are named
 * NAME_<8 hex digits of the FNV-1a hash of the argument kinds>, where a
 * kind is the argument itself for module-scope names and "F:<type>" for
 * local storage, joined with '|'. Kernel bodies use "$bK$" for the storage
 * of pointer parameter K, replaced by the binding. */

/* A named piece of WGSL (a struct, function, constant or workgroup variable)
 * and the names it depends on. */
typedef struct koi__item {
  const char *name;
  const char *deps; /* comma-separated item names, may be "" */
  const char *wgsl;
  unsigned flags;   /* koi__flags */
} koi__item;

/* All items contributed by one object file. */
typedef struct koi__module {
  unsigned abi_version;
  const char *source; /* source file, for messages */
  const koi__item *items;
  unsigned nitems;
  const koi__fmt *fmts; /* printf formats and asserts */
  unsigned nfmts;
  const koi__item *glsl_items; /* GLSL (Vulkan): structs, buffer reference types, functions */
  unsigned nglsl_items;
  const koi__item *msl_items; /* MSL (Metal): structs, constants, functions, workgroup variables */
  unsigned nmsl_items;
} koi__module;

enum koi__param_kind {
  KOI__PARAM_BUFFER = 1,  /* pointer parameter: a device allocation */
  KOI__PARAM_SCALAR = 2,  /* by-value parameter, passed in the argument block */
  KOI__PARAM_TEXTURE = 3, /* sampled texture handle */
  KOI__PARAM_STORAGE_TEXTURE = 4,
  KOI__PARAM_SAMPLER = 5,
  KOI__PARAM_VERTEX = 6,  /* vertex shader attribute record, per vertex */
  KOI__PARAM_INSTANCE = 7 /* ... per instance */
};

enum koi__param_flags {
  KOI__P_CONST = 1,        /* buffer: points to const (may bind read-only) */
  KOI__P_MULTISAMPLED = 2, /* texture */
  KOI__P_COMPARISON = 4,   /* sampler */
  KOI__P_READ = 8,         /* storage texture access */
  KOI__P_WRITE = 16,
  KOI__P_ARENA = 32,       /* buffer: an arena (array<u32>); its slot is followed by the
                             allocation's start address (low, high words) */
  KOI__P_EXPLICIT = 64,    /* bound at (group, binding) by koiw_binding: a buffer from the
                             pointer to the end of its allocation (no argument slot), a
                             value in a uniform buffer of its own (its bytes are in the
                             argument block at offset, after the block's own fields), a
                             handle in its own entry (offset still indexes the handles) */
  KOI__P_FILTERED = 128,   /* float texture: binds as filterable float (else unfilterable) */
  KOI__P_NONFILTERING = 256 /* sampler: binds as non-filtering (else filtering, or comparison) */
};

/* Texture sample kinds (koi__param.sample). */
enum koi__sample_kind { KOI__S_FLOAT = 1, KOI__S_SINT = 2, KOI__S_UINT = 3, KOI__S_DEPTH = 4 };

/* One vertex attribute: a field of an attribute record. */
typedef struct koi__attr {
  const char *format; /* WebGPU vertex format name, e.g. "unorm8x4" */
  unsigned offset;    /* byte offset in the host record */
  unsigned location;  /* @location */
} koi__attr;

typedef struct koi__param {
  const char *name;      /* C parameter name */
  unsigned kind;         /* koi__param_kind */
  const char *wgsl_type; /* buffer: element type; scalar: value type; handle:
                            WGSL type; vertex: record type */
  unsigned size;         /* host sizeof(element) or sizeof(value); vertex: stride */
  unsigned align;        /* host alignment of the element or value */
  unsigned offset;       /* byte offset of this parameter in the argument block
                            (buffer: the slot holding its u32 element offset);
                            handle: its binding; vertex: its buffer slot */
  unsigned flags;        /* koi__param_flags */
  unsigned dim;          /* handle: WGPUTextureViewDimension */
  unsigned sample;       /* texture: koi__sample_kind */
  const char *format;    /* storage texture: texel format name */
  unsigned nattrs;       /* vertex */
  const koi__attr *attrs;
  unsigned group;        /* KOI__P_EXPLICIT: its bind group and binding */
  unsigned binding;
} koi__param;

enum koi__stage { KOI__STAGE_COMPUTE = 0, KOI__STAGE_VERTEX = 1, KOI__STAGE_FRAGMENT = 2,
                  KOI__STAGE_TESS_CONTROL = 3, KOI__STAGE_TESS_EVAL = 4, KOI__STAGE_GEOMETRY = 5,
                  KOI__STAGE_TASK = 6, KOI__STAGE_MESH = 7 /* Vulkan */,
                  KOI__STAGE_TILE = 8 /* Metal */ };

/* A kernel or shader. Bind groups: compute uses group 0 (buffers, then the
 * argument block) and group 1 (handles); vertex shaders groups 0 and 1, and
 * fragment shaders groups 2 and 3. Handle k is koi_h<k> at binding k of its
 * group, declared in handles_decl. Explicitly bound parameters
 * (KOI__P_EXPLICIT) are declared in handles_decl at their own group and
 * binding, which the device pass keeps clear of the groups above (a shader
 * binds all its parameters or none). */
typedef struct koi__kernel {
  unsigned abi_version;
  const char *name;   /* entry point name = C kernel name */
  const char *source; /* source file, for messages */
  const char *deps;      /* comma-separated item names used by the body */
  const char *body;      /* compute: WGSL body of the entry point; shaders: the
                            complete entry point (koi_main) and its helpers.
                            Buffer parameter k is written $bk$ and its element
                            offset koi_args.ok; the runtime substitutes the
                            binding chosen per launch. */
  const char *args_decl; /* WGSL "struct CwArgs {...}" or "" without parameters */
  const char *handles_decl; /* module-scope declarations of the handles */
  unsigned stage;        /* koi__stage */
  const char *io_type;   /* vertex: the WGSL output type; fragment: the input
                            type (they must match when drawn together) */
  unsigned ntargets;     /* fragment: color outputs */
  unsigned wg[3];        /* koi_workgroup_size */
  unsigned nparams;
  const koi__param *params;
  unsigned args_size;    /* bytes in the argument block (multiple of 16) */
  unsigned flags;        /* koi__flags of the body and argument block */
  void **state;          /* runtime-owned per-kernel state (pipeline cache) */
  /* CPU runtime: runs one invocation, calling the kernel's host body with
   * the arguments in `frame` (passed to koi__launch). NULL for shaders and
   * kernels with texture or sampler parameters. */
  void (*host)(const void *frame);
  unsigned backends;     /* koi__backend: the backends it was compiled for */
  const struct koi__kcode *glsl; /* Vulkan, or NULL */
  const struct koi__kcode *msl;  /* Metal, or NULL */
  const struct koi__kcode *gles; /* OpenGL ES 2.0 (shaders), or NULL */
} koi__kernel;

/* A kernel in GLSL (Vulkan). Pointers are 64-bit device addresses. The
 * arguments are push constants: parameter k at byte push[k] (~0u for none),
 * a pointer as its address, a value with its C layout; the print buffer's
 * address is at print_offset (arguments beyond the stage's push-constant
 * range go in an argument block instead: args_block). decls holds the layout and push-constant
 * declarations, body the main function. With KOI__BROKEN, body is why the
 * kernel isn't available on Vulkan. */
typedef struct koi__kcode {
  const char *deps;
  const char *body;
  const char *decls;
  unsigned flags;
  unsigned push_size;
  unsigned print_offset;
  const unsigned *push;
  unsigned args_block; /* nonzero: push[k] are offsets in an argument block of
                          this size, whose address is pushed at print_offset - 8 */
} koi__kcode;

void koi__register_module(const koi__module *m);
/* Where drained printf output and assert/drop messages go (FILE *; NULL
 * restores stdout and stderr). For tests. */
void koi__set_print_streams(void *out, void *err);

/* Called by generated launch stubs. `frame` holds the stub's own arguments
 * for k->host. `ptrs` holds one value per buffer
 * parameter in order (vertex shaders: buffer and attribute parameters, in
 * order); `args` is the argument block with the scalar slots filled in (the
 * runtime fills the offset slots); `handles` one koiw_texture or
 * koi_sampler per handle parameter. The result is collected by
 * koi__take_launch_result(). */
void koi__launch(const koi__kernel *k, void *const *ptrs, const void *args, void *const *handles, const void *frame);
/* Called by shader stubs inside koiw_draw: records the shader's arguments
 * for koi__draw_finish. */
void koi__shader_args(const koi__kernel *k, void *const *ptrs, const void *args, void *const *handles);

#ifdef __cplusplus
}
#endif
/*
 * ------------------------------------------------------------- math
 * <math.h> in device code runs with the accuracy of the device it runs on:
 * Koi asks for no particular precision, and GPU compilers may use faster,
 * less accurate math than WGSL's bounds (Dawn's Metal backend does). The
 * host uses libm as usual. Float versions only; the double ones are errors.
 *   exact          fabsf floorf ceilf truncf rintf nearbyintf fminf fmaxf
 *                  ldexpf frexpf modff copysignf abs, roundf fmodf
 *                  remainderf nextafterf fdimf, and isnan isinf isfinite
 *                  isnormal signbit (bit tests: reliable for values loaded
 *                  from memory)
 *   WGSL built-ins sqrtf sinf cosf sincosf tanf asinf acosf atanf atan2f
 *                  sinhf coshf tanhf asinhf acoshf atanhf expf exp2f logf
 *                  log2f powf. WGSL bounds sinf and cosf only for x in
 *                  [-pi, pi] (reduce large arguments yourself), and powf
 *                  only for x > 0.
 *   formulas       log10f = log2(x) log10(2), log1pf = log(1 + x),
 *                  expm1f = exp(x) - 1, cbrtf = pow(|x|, 1/3) with x's sign,
 *                  hypotf = sqrt(x x + y y): short and fast, with no care
 *                  for cancellation (log1pf, expm1f near 0) or overflow.
 *   errors         erff erfcf tgammaf lgammaf (no WGSL built-in or short
 *                  formula), and fmaf (WebGPU has no guaranteed fused
 *                  multiply-add).
 * C's '/' in device code is WGSL's division, accurate to 2.5 ULP.
 */

/* Device code: the classification macros as Clang built-ins, which the
 * device pass translates to bit tests (some C libraries define them with
 * double or long double arithmetic). */
#ifdef __KOI_DEVICE__
#include <math.h>
#undef isnan
#undef isinf
#undef isfinite
#undef isnormal
#undef signbit
#define isnan(x) __builtin_isnan(x)
#define isinf(x) __builtin_isinf(x)
#define isfinite(x) __builtin_isfinite(x)
#define isnormal(x) __builtin_isnormal(x)
#define signbit(x) __builtin_signbit(x)
#endif

/* macOS has sincosf as __sincosf (<math.h>, an inline function). */
#if defined(__APPLE__) && !defined(sincosf)
#define sincosf __sincosf
#endif

#define KOI__F static inline __host__ __device__

/* ------------------------------------------------------------- exact helpers */
/* WGSL built-ins in device code; exact bit-level C on the host. */
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("abs($0)") float koi__fabsf(float x);
KOI__INTRINSIC("trunc($0)") float koi__truncf(float x);
KOI__INTRINSIC("floor($0)") float koi__floorf(float x);
KOI__INTRINSIC("round($0)") float koi__rintf(float x);
KOI__INTRINSIC("ldexp($0, $1)") float koi__ldexpf(float x, int n);
KOI__INTRINSIC("frexp($0).exp") int koi__frexp_e(float x);
#else
static inline float koi__fabsf(float x) { return koi_u32_as_f32(koi_f32_as_u32(x) & 0x7fffffffu); }
static inline float koi__truncf(float x) {
  unsigned u = koi_f32_as_u32(x);
  int e = (int)((u >> 23) & 0xffu) - 127;
  if (e >= 23) return x;
  if (e < 0) return koi_u32_as_f32(u & 0x80000000u);
  return koi_u32_as_f32(u & ~(0x7fffffu >> e));
}
static inline float koi__floorf(float x) {
  float t = koi__truncf(x);
  return t > x ? t - 1.0f : t;
}
static inline float koi__rintf(float x) { /* ties to even, like WGSL round */
  if (!(koi__fabsf(x) < 8388608.0f)) return x;
  float c = x < 0.0f ? -8388608.0f : 8388608.0f;
  float r = (x + c) - c;
  return r == 0.0f ? x * 0.0f : r;
}
static inline float koi__ldexpf(float x, int n) {
  if (n > 127) { x *= 1.7014118e+38f; n -= 127; if (n > 127) { x *= 1.7014118e+38f; n -= 127; } }
  if (n < -126) { x *= 1.1754944e-38f; n += 126; if (n < -126) { x *= 1.1754944e-38f; n += 126; } }
  if (n > 127) n = 127;
  if (n < -126) n = -126;
  return x * koi_u32_as_f32((unsigned)(n + 127) << 23);
}
static inline int koi__frexp_e(float x) {
  unsigned u = koi_f32_as_u32(x);
  int e = (int)((u >> 23) & 0xffu);
  if (e == 0) {
    if ((u & 0x7fffffffu) == 0) return 0;
    return koi__frexp_e(x * 33554432.0f) - 25; /* subnormal */
  }
  return e - 126;
}
#endif

/* ------------------------------------------------------------- classification */
/* Bit tests: reliable for values loaded from memory; for computed values
 * WebGPU's finite-math rules apply. */
KOI__F int koi__isfinitef(float x) { return (koi_f32_as_u32(x) & 0x7fffffffu) < 0x7f800000u; }

/* ------------------------------------------------------------- exact functions */
/* Rounds half-way cases away from zero, as C's roundf. */
KOI__F float koi__roundf(float x) {
  float t = koi__truncf(x);
  if (koi__fabsf(x - t) >= 0.5f) t += x < 0.0f ? -1.0f : 1.0f;
  return t;
}
KOI__F float koi__fdimf(float x, float y) { return x > y ? x - y : 0.0f; }
KOI__F float koi__nextafterf(float x, float y) {
  if (x == y) return y;
  if (x == 0.0f) return koi_u32_as_f32((koi_f32_as_u32(y) & 0x80000000u) | 1u);
  unsigned u = koi_f32_as_u32(x);
  u = ((x < y) == (x > 0.0f)) ? u + 1u : u - 1u;
  return koi_u32_as_f32(u);
}
/* x - n * y with n = trunc(x / y), computed exactly. */
KOI__F float koi__fmodf(float x, float y) {
  float ax = koi__fabsf(x), ay = koi__fabsf(y);
  if (ay == 0.0f || !koi__isfinitef(x)) return x * 0.0f;
  int ey = koi__frexp_e(ay);
  for (int i = 0; i < 300 && ax >= ay; ++i) {
    float t = koi__ldexpf(ay, koi__frexp_e(ax) - ey);
    if (t > ax) t *= 0.5f;
    ax -= t; /* exact: t <= ax < 2t */
  }
  return x < 0.0f ? -ax : ax;
}
/* x - n * y with n = x / y rounded to nearest, ties to even; exact. */
KOI__F float koi__remainderf(float x, float y) {
  float ay = koi__fabsf(y);
  float r = koi__fmodf(koi__fabsf(x), ay + ay);
  int odd = 0;
  if (r >= ay) {
    r -= ay;
    odd = 1;
  }
  if (r + r > ay || (r + r == ay && odd)) r -= ay;
  return x < 0.0f ? -r : r;
}

/* ------------------------------------------------------------- formulas */
/* <math.h> functions with no WGSL built-in, in device code (see "math"). */
KOI__F float koi__log10f(float x) { return log2f(x) * 0.30102999566398120f; }
KOI__F float koi__log1pf(float x) { return logf(1.0f + x); }
KOI__F float koi__expm1f(float x) { return expf(x) - 1.0f; }
KOI__F float koi__cbrtf(float x) {
  if (x == 0.0f) return x;
  float r = powf(koi__fabsf(x), 1.0f / 3.0f);
  return x < 0.0f ? -r : r;
}
KOI__F float koi__hypotf(float x, float y) { return sqrtf(x * x + y * y); }

#endif /* KOI_H */

/* ================================================================
 * Implementation: the runtime. koicc compiles this part (with
 * KOI_IMPLEMENTATION and _GNU_SOURCE defined) and links it into programs.
 * ================================================================ */
#ifdef KOI_IMPLEMENTATION
#ifndef KOI_IMPLEMENTED
#define KOI_IMPLEMENTED

#if !defined(_GNU_SOURCE) && !defined(__EMSCRIPTEN__)
#  error "the Koi implementation is compiled by koicc, with _GNU_SOURCE defined"
#endif
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#include <emscripten/emscripten.h>
#include <emscripten/fiber.h>
#include <emscripten/heap.h>
#else
#ifdef __ELF__
#include <link.h>
#endif
#ifdef __APPLE__
#include <dlfcn.h>
#include <mach-o/getsect.h>
#endif
#include <sys/mman.h>
#endif
#ifdef KOI_METAL
#  ifndef __OBJC__
#    error "the Koi implementation is Objective-C on macOS: compile it with -x objective-c (koicc does)"
#  endif
#  if __has_feature(objc_arc)
#    error "the Koi implementation manages Objective-C references itself: compile it without -fobjc-arc"
#  endif
#  import <Metal/Metal.h>
#endif

/* ------------------------------------------------------------- runtime
 * Declarations shared by the runtime's sections below. */

#define KOI__SV(s) ((WGPUStringView){(s), WGPU_STRLEN})

/* One device allocation: a fake address range backed by one GPU buffer. */
typedef struct koi__alloc {
  uintptr_t addr;
  size_t size;       /* requested size */
  WGPUBuffer buf;    /* size rounded up to a multiple of 4 */
  size_t wrapped;    /* wrapped host memory: the length committed at addr (0: none) */
  unsigned acquired; /* koi_host_acquire calls not yet released */
  unsigned gen;      /* OpenGL ES 2.0 contexts: when it was last written (koi_context.wgen) */
  struct koigles20__abuf *gl; /* ... and its GL buffers and data textures */
} koi__alloc;

/* Memory tiers (koi_context.memory; see "Memory tiers" in the API). */
enum { KOI__MEM_COPY, KOI__MEM_MAP, KOI__MEM_WRAP };

struct koi_context {
  int host;              /* a CPU context (the cpu section): no WebGPU objects */
  struct koiv__ctx *vk;  /* a Vulkan context (the vulkan section): no WebGPU objects */
  struct koim__ctx *mt;  /* a Metal context (the metal section): no WebGPU objects */
  struct koigles20__ctx *gl; /* an OpenGL ES 2.0 context (the gles20 section): a CPU context that draws */
  unsigned wgen;         /* ... counting writes to its memory (koi__alloc.gen) */
  struct koi__pool *pool; /* its thread pool */
  WGPUInstance instance;
  WGPUAdapter adapter;
  WGPUDevice device;
  WGPUQueue queue;
  int owns_device;
  WGPULimits limits;
  int immediates; /* pass argument blocks as immediates when they fit */
  int f16;        /* the device has shader-f16 */
  int subgroups;  /* the device has subgroups */
  int std_uniform; /* WGSL uniform_buffer_standard_layout is available */
  pthread_mutex_t lock; /* guards everything below and all use of the device */

  /* Device addresses: a reserved, inaccessible range of host address space,
   * handed out in increasing order, so `allocs` stays sorted by address. */
  uintptr_t va_base, va_next, va_end;
  koi__alloc *allocs;
  size_t nallocs, cap_allocs;

  /* Validation errors from asynchronous work are collected through error
   * scopes. The futures are waited for, and the first error reported, at the
   * next synchronizing call. */
  WGPUFuture *pending;
  size_t npending, cap_pending;
  /* Reusable staging buffers for device-to-host copies (MapRead). */
  struct { WGPUBuffer buf; uint64_t size; } staging[8];
  unsigned nstaging;

  koi_result sticky;
  char sticky_msg[1024];
  int lost;
  int destroying;

  /* Command encoders (the koi section): the threads' states holding an
   * encoder for this context, and the automatic submit limit (0: none). */
  struct koi__cmd_state *cmd_states;
  uint64_t submit_commands;

  /* Device printf and assert (the print section). */
  WGPUBuffer print_buf;
  uint64_t print_size;
  int print_dirty;   /* work that may print was submitted since the last drain */
  int assert_failed; /* sticky until koi_get_last_error */
  char assert_msg[1024];

  int float32_filterable; /* r32float etc. can be filtered */
  int memory;        /* KOI__MEM_*: the memory tier */
  int can_wrap;      /* HostMappedPointer: allocations can wrap host memory */
  size_t wrap_align; /* address and size alignment of wrapped memory */
  int busy;          /* work was submitted since the last wait for the queue */
  /* Freed wrapped ranges, decommitted after a wait shows the GPU is done
   * with them. (Dawn's Vulkan backend calls the dispose callback only when
   * the device is destroyed, so it can't be what releases them.) */
  struct { uintptr_t addr; size_t len; } *zombies;
  size_t nzombies, cap_zombies;
  WGPUBindGroupLayout empty_bgl; /* for unused bind groups of render pipelines */
  WGPUBindGroup empty_bg;
  struct koi__texture *textures; /* every koiw_texture, freed with the context */
  /* The registry: koiw_texture views (koi__texture.view) to their textures, an
   * open-addressing table of reg_cap (a power of two) slots. */
  struct koi__texture **reg;
  size_t reg_cap, reg_n;
  int validate; /* KOI_VALIDATE=1: check raw handles against their parameters */
  struct koi__rpipe *rpipes; /* render pipeline cache (the render section) */
};

#ifdef KOI_VULKAN
/* The Vulkan backend (the vulkan section at the end). */
static koi_result koiv__malloc(koi_context *c, void **dptr, size_t size);
static koi_result koiv__free(koi_context *c, void *dptr);
static koi_result koiv__memcpy(koi_context *c, void *dst, const void *src, size_t n);
static koi_result koiv__memset(koi_context *c, void *dptr, int value, size_t n);
static koi_result koiv__host_acquire(koi_context *c, const void *src, size_t len, void *buf, size_t buf_len,
                                     void **out, size_t *required, unsigned flags);
static koi_result koiv__host_release(koi_context *c, void *src, const void *out, size_t len, unsigned flags);
static koi_result koiv__draw(koi_context *c, int mode, const void *cfg);
static koi_result koiv__launch(koi_context *c, const struct koi__kernel *k, void *const *ptrs, const void *args_in,
                               void *const *handles,
                               koi_dim3 g);
static koi_result koiv__synchronize(koi_context *c);
static koi_result koiv__submit(koi_context *c);
static void koiv__free_context(koi_context *c);
static koi_result koiv__event_record(koi_context *c, koi_event *e);
static koi_result koiv__memcpy_async(koi_context *c, void *dst, const void *src, size_t n, koi_event *e);
static koi_result koiv__event_wait(koi_context *c, koi_event *e);
static koi_result koiv__event_query(koi_context *c, koi_event *e);
static koi_result koiv__check(koi_context *c, const struct koi__kernel *k, unsigned *flags, void *set);
static koi_result koiv__set_print_size(koi_context *c, size_t bytes);
static int koiv__alloc_info(koi_context *c, const void *p, size_t *off, size_t *size);
static koi_result koiv__arena_reset(koi_context *c, const void *state);
#endif
#ifdef KOI_METAL
/* The Metal backend (the metal section at the end). */
static koi_result koim__malloc(koi_context *c, void **dptr, size_t size);
static koi_result koim__draw(koi_context *c, int mode, const void *cfg);
static koi_result koim__free(koi_context *c, void *dptr);
static koi_result koim__memcpy(koi_context *c, void *dst, const void *src, size_t n);
static koi_result koim__memset(koi_context *c, void *dptr, int value, size_t n);
static koi_result koim__host_acquire(koi_context *c, const void *src, size_t len, void *buf, size_t buf_len,
                                     void **out, size_t *required, unsigned flags);
static koi_result koim__host_release(koi_context *c, void *src, const void *out, size_t len, unsigned flags);
static koi_result koim__launch(koi_context *c, const struct koi__kernel *k, void *const *ptrs, const void *args_in,
                               void *const *handles, koi_dim3 g);
static koi_result koim__synchronize(koi_context *c);
static koi_result koim__submit_locked(koi_context *c);
static void koim__free_context(koi_context *c);
static koi_result koim__event_record(koi_context *c, koi_event *e);
static koi_result koim__memcpy_async(koi_context *c, void *dst, const void *src, size_t n, koi_event *e);
static koi_result koim__event_wait(koi_context *c, koi_event *e);
static koi_result koim__event_query(koi_context *c, koi_event *e);
static koi_result koim__check(koi_context *c, const struct koi__kernel *k, unsigned *flags, void *set);
static koi_result koim__set_print_size(koi_context *c, size_t bytes);
static int koim__alloc_info(koi_context *c, const void *p, size_t *off, size_t *size);
static koi_result koim__arena_reset(koi_context *c, const void *state);
#endif
#ifdef KOI_GLES20
/* The OpenGL ES 2.0 backend (the gles20 section at the end). */
static koi_result koigles20__draw(koi_context *c, int mode, const void *cfg);
static koi_result koigles20__check(const struct koi__kernel *k);
static void koigles20__destroy(koi_context *c);
static void koigles20__free_abuf(koi_context *c, koi__alloc *a);
#endif

/* ------------------------------------------------------------- textures */
typedef struct koi__view {
  WGPUTextureViewDimension dim;
  WGPUTextureAspect aspect;
  int single_mip;
  WGPUTextureView view;
} koi__view;

/* A koiw_texture: its handles and what the runtime knows about it. */
struct koi__texture {
  struct koi__texture *next;
  koi_context *ctx;
  WGPUTexture tex;
  WGPUTextureView view;          /* the koiw_texture's view (the registry key) */
  int owned;                     /* created by koiw_texture_create (destroyed with it) */
  struct koi__texture *parent;    /* koiw_texture_view */
  int nchildren;
  WGPUTextureFormat format;      /* view format */
  WGPUTextureDimension dim;
  uint32_t width, height, depth_or_layers; /* of mip level 0 of the whole texture */
  uint32_t base_mip, mip_count, base_layer, layer_count, samples;
  WGPUTextureUsage usage;
  koi__view views[8];             /* other views, made for parameters and attachments */
  unsigned nviews;
};

/* Format facts. kind: 'f' filterable float, 'u' unfilterable float, 's'
 * sint, 'i' uint, 'd' depth, 'D' depth-stencil, 'S' stencil. */
typedef struct koi__format {
  WGPUTextureFormat format;
  const char *name;
  unsigned bytes, bw, bh;
  char kind;
  unsigned char renderable, storage;
  unsigned char depth_bytes; /* copyable depth aspect size, 0 if none */
} koi__format;
const koi__format *koi__format_info(WGPUTextureFormat f);
const koi__format *koi__format_by_name(const char *name);
/* A view of t for binding to a parameter or as an attachment. Caller holds
 * the lock. NULL with the error set on failure. */
WGPUTextureView koi__texture_view(koi_context *c, struct koi__texture *t, WGPUTextureViewDimension dim,
                                WGPUTextureAspect aspect, int single_mip);
/* The koiw_texture whose view v is, or NULL for other views. Caller holds the
 * lock. */
struct koi__texture *koi__registry_find(koi_context *c, WGPUTextureView v);
void koi__free_textures(koi_context *c);

/* ------------------------------------------------------------- binding */
/* A kernel's or shader's arguments resolved for one launch or draw. */
typedef struct koi__handle {
  WGPUTextureView view;
  WGPUSampler sampler;
  unsigned type; /* WGPUTextureSampleType or WGPUSamplerBindingType */
} koi__handle;

typedef struct koi__bound_stage {
  const koi__kernel *k;
  unsigned nbind;
  koi__alloc *bound[KOI__MAX_BINDINGS];
  const char *elem_of[KOI__MAX_BINDINGS];
  unsigned binding_of[KOI__MAX_BINDINGS];
  unsigned char readonly[KOI__MAX_BINDINGS];
  unsigned nh;
  koi__handle h[KOI__MAX_HANDLES];
  unsigned nvb;
  struct { WGPUBuffer buf; uint64_t off, size; } vb[KOI__MAX_VERTEX_BUFFERS];
  unsigned nxb;        /* explicitly bound buffers (KOI__P_EXPLICIT) */
  struct { const koi__param *p; WGPUBuffer buf; uint64_t off, size; } xb[KOI__MAX_BINDINGS];
  unsigned nub;        /* uniform buffers made by koi__make_groups */
  WGPUBuffer ub[KOI__MAX_BINDINGS + 1];
  unsigned char *args; /* k->args_size bytes */
  int imm;             /* argument block as immediates */
  int args_storage;    /* else in a read-only storage buffer, not a uniform one */
  char key[512];       /* binding pattern, handle types, immediates */
} koi__bound_stage;

/* Resolves pointer and handle arguments and fills s (args: a buffer of
 * k->args_size bytes). Caller holds the lock. */
koi_result koi__resolve_stage(koi_context *c, const koi__kernel *k, void *const *ptrs, const void *args_in,
                             void *const *handles, int allow_imm, koi__bound_stage *s, unsigned char *args);

/* A compiled kernel or shader for one binding key. */
typedef struct koi__compiled {
  struct koi__compiled *next;
  koi_context *ctx;
  char key[512];
  WGPUShaderModule mod;
  WGPUComputePipeline pipe; /* compute */
  WGPUBindGroupLayout bgl[4]; /* by group (NULL where the stage binds nothing) */
  unsigned ngroups;           /* compute: groups in the pipeline layout */
  int print;                  /* binds the print buffer (KOI__PRINT) */
} koi__compiled;
koi__compiled *koi__get_module(koi_context *c, koi__bound_stage *s, koi_result *r);
/* Bind groups for s by group (NULL where m has no layout); uniform buffers
 * they need are kept in s. koi__release_groups releases both after encoding. */
void koi__make_groups(koi_context *c, koi__bound_stage *s, koi__compiled *m, WGPUBindGroup out[4]);
void koi__release_groups(koi__bound_stage *s, WGPUBindGroup bg[4]);
/* The empty bind group layout and bind group, for gaps between groups. */
void koi__ensure_empty(koi_context *c);

/* Sets this thread's error message and returns r. */
koi_result koi__fail(koi_result r, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
/* Current context or NULL (with the error set). */
koi_context *koi__current(koi_result *r);
/* Blocks until f completes. */
koi_result koi__wait(koi_context *c, WGPUFuture f);
/* Error scopes around asynchronous work. */
void koi__push_scope(koi_context *c);
void koi__pop_scope_async(koi_context *c);
koi_result koi__pop_scope_now(koi_context *c, koi_result on_error, const char *koi__what);
/* Waits for pending scopes; returns and clears the first asynchronous error. */
koi_result koi__flush_errors(koi_context *c);

/* the print section */
void koi__register_fmts(const koi__module *m);
WGPUBuffer koi__print_buffer(koi_context *c);
/* Prints the records in the print buffer; returns KOI_ERROR_DEVICE_ASSERT
 * while an assert failure is sticky. Caller holds the lock. */
koi_result koi__print_drain(koi_context *c);

/* the memory section */
/* Copies n bytes at off of src to dst, waiting. Caller holds the lock. */
koi_result koi__read_bytes(koi_context *c, WGPUBuffer src, uint64_t off, void *dst, size_t n);
koi__alloc *koi__lookup(koi_context *c, const void *p, size_t *offset);
void koi__free_all(koi_context *c);
/* Starts a device-to-host copy of n bytes at off: copies the surrounding
 * 4-aligned range into a staging buffer and requests a mapping. The data
 * starts at *skip in the mapped range. Caller holds the lock. */
WGPUFuture koi__start_read(koi_context *c, WGPUBuffer src, uint64_t off, size_t n, WGPUBuffer *staging,
                         uint64_t *skip, WGPUBufferMapCallbackInfo ci);
/* Returns a staging buffer to the pool (unmapping it first). */
void koi__put_staging(koi_context *c, WGPUBuffer b);
void koi__free_staging(koi_context *c);

/* the devlink section: builds the WGSL module for a kernel or shader and one binding
 * pattern (s). Returns a malloc'ed string or NULL (error set). */
char *koi__link_module(const koi__bound_stage *s);
/* The koi__flags of a kernel and every item it uses. Returns 0 on success
 * (error set otherwise). */
int koi__kernel_flags(const koi__kernel *k, unsigned *flags);

WGPUBuffer koi__get_staging(koi_context *c, uint64_t n);

/* the launch section */
void koi__release_pipelines(koi_context *c);
void koi__set_launch_result(koi_result r);
void koi__dump_wgsl(const koi__kernel *k, const char *key, const char *wgsl);
/* the render section */
void koi__release_render(koi_context *c);
/* Inside koiw_draw (a kernel was passed as a shader): records the error and
 * returns 1. */
int koi__in_draw(const koi__kernel *k);
/* the cpu section: CPU contexts */
koi_result koi__host_launch(koi_context *c, const koi__kernel *k, const void *frame, koi_dim3 g);
koi_result koi__host_malloc(koi_context *c, void **dptr, size_t size);
void koi__host_free_all(koi_context *c);
void koi__host_destroy(koi_context *c);
#ifdef __EMSCRIPTEN__
int koi__js_can_block(void);
#endif
/* the koi section: the thread's pending command encoder and current
 * render pass. Launches, uploads, device copies and draws are recorded into
 * the pending encoder (or the program's, koiw_set_command_encoder); calls that
 * need submitted work submit it first. */
/* What makes two draws' targets the same (compared bytewise). */
typedef struct koi__tkey {
  WGPUTextureView color[KOIW_MAX_COLOR_ATTACHMENTS], resolve[KOIW_MAX_COLOR_ATTACHMENTS];
  uint32_t slice[KOIW_MAX_COLOR_ATTACHMENTS];
  int discard[KOIW_MAX_COLOR_ATTACHMENTS];
  WGPUTextureView depth;
  int depth_ro, stencil_ro, depth_discard;
} koi__tkey;
typedef struct koi__rpass {
  koi_context *ctx;
  WGPURenderPassEncoder pass;
  int begun;                  /* Koi's implicit pass (else the program's) */
  int vp_set, sc_set;         /* a draw set the viewport or scissor */
  koi__tkey key;
  unsigned ncolor;
  WGPUTextureFormat color[KOIW_MAX_COLOR_ATTACHMENTS];
  WGPUTextureFormat depth;
  uint32_t samples;
} koi__rpass;
/* A pending clear (koiw_texture_clear, koiw_clear_depth). */
typedef struct koi__clear {
  WGPUTextureView key, att; /* the view given, and the one attached (both referenced) */
  int depth;
  WGPUColor color;
  float d;
  uint32_t stencil;
  WGPUTextureFormat format;
} koi__clear;
typedef struct koi__cmd_state {
  koi_context *ctx;              /* the context of the encoder and render pass */
  WGPUCommandEncoder enc;       /* Koi's pending encoder, or the program's */
  int program;                  /* enc is the program's */
  WGPUComputePassEncoder cpass; /* a compute pass left open in Koi's encoder */
  koi__rpass *rp;                /* the current render pass */
  koi__clear *clears;            /* pending clears */
  unsigned nclears, cap_clears;
  uint64_t commands;            /* recorded since the last submit */
  struct koi__cmd_state *next;   /* in ctx->cmd_states while enc is set */
} koi__cmd_state;
/* This thread's state is on the heap, found through a thread-local
 * pointer and a pthread key: the key's destructor submits the pending work
 * when the thread exits, and on macOS thread-locals are already cleared by
 * then. */
static _Thread_local koi__cmd_state *koi__cmd_tls;
static pthread_key_t koi__cmd_key;
static pthread_once_t koi__cmd_once = PTHREAD_ONCE_INIT;
static void koi__cmd_thread_exit(void *p);
static void koi__cmd_make_key(void) { pthread_key_create(&koi__cmd_key, koi__cmd_thread_exit); }
static koi__cmd_state *koi__cmd_new(void) {
  koi__cmd_tls = calloc(1, sizeof *koi__cmd_tls);
  if (!koi__cmd_tls) {
    fputs("koi: out of host memory\n", stderr);
    abort();
  }
  pthread_once(&koi__cmd_once, koi__cmd_make_key);
  pthread_setspecific(koi__cmd_key, koi__cmd_tls);
  return koi__cmd_tls;
}
#define koi__cmd (*(koi__cmd_tls ? koi__cmd_tls : koi__cmd_new()))
enum { KOI__CMD_USE, KOI__CMD_RECORD, KOI__CMD_SYNC };
/* Before a call on c (caller holds c's lock). A pending encoder of another
 * context is submitted first. KOI__CMD_RECORD: the call records commands, an
 * error while a render pass is current. KOI__CMD_SYNC: the call needs
 * submitted work: the pending encoder is submitted, and it is an error while
 * a render pass or the program's encoder is current. */
koi_result koi__cmd_prep(koi_context *c, int how, const char *what);
/* The encoder to record into: the program's, or the pending one (created if
 * needed), with its open compute pass ended. Caller holds the lock. */
WGPUCommandEncoder koi__cmd_encoder(koi_context *c);
/* After recording a command: counts it, and submits at the limits. */
void koi__cmd_done(koi_context *c);
void koi__cmd_end_compute(void);
/* Ends Koi's implicit render pass. */
void koi__cmd_end_pass(void);
/* Records the pending clears (the render section). Caller holds the lock. */
void koi__cmd_flush_clears(koi_context *c);
/* The encoder (created if needed), passes left as they are. */
WGPUCommandEncoder koi__cmd_raw_encoder(koi_context *c);
/* Submits this thread's pending encoder of c. Caller holds the lock. */
void koi__cmd_submit(koi_context *c);
/* A copy-source buffer holding n bytes of data (rounded up to 4), filled
 * by a queue write: for copies recorded into the program's encoder. */
WGPUBuffer koi__upload_buffer(koi_context *c, const void *data, uint64_t n);
/* Recorded commands of c may still be unsubmitted (on this or another
 * thread), so freed resources are released without being destroyed. */
static inline int koi__cmd_pending(koi_context *c) {
  return c->cmd_states || (koi__cmd.ctx == c && (koi__cmd.rp || koi__cmd.nclears));
}
/* Drops every thread's encoder and render pass of c (context teardown). */
void koi__cmd_drop_all(koi_context *c);
void koi__submit_limit_from_env(koi_context *c);

/* Submits one command buffer, noting that the queue has work. */
static inline void koi__queue_submit(koi_context *c, WGPUCommandBuffer cb) {
  wgpuQueueSubmit(c->queue, 1, &cb);
  c->busy = 1;
}
/* Waits until submitted work is done if any may be pending; then frees
 * wrapped memory freed before. Caller holds the lock and has submitted its
 * work (koi__cmd_prep(KOI__CMD_SYNC)). */
koi_result koi__queue_idle(koi_context *c);

/* For APIs that need a GPU context. */
#define KOI__NEED_GPU(c, what)                                                                              \
  do {                                                                                                     \
    if ((c)->host) return koi__fail(KOI_ERROR_UNSUPPORTED, "%s is not supported on a CPU context", what);     \
    if ((c)->vk) return koi__fail(KOI_ERROR_UNSUPPORTED, "%s is WebGPU-only (this is a Vulkan context)", what); \
    if ((c)->mt) return koi__fail(KOI_ERROR_UNSUPPORTED, "%s is WebGPU-only (this is a Metal context)", what);  \
  } while (0)

/* ------------------------------------------------------------- runtime: koi
 * errors, contexts and synchronization. */

static _Thread_local char koi__tls_msg[2048];
static _Thread_local koi_context *koi__tls_ctx;

/* ------------------------------------------------------------- errors */
koi_result koi__fail(koi_result r, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(koi__tls_msg, sizeof koi__tls_msg, fmt, ap);
  va_end(ap);
  return r;
}

const char *koi_get_error_string(void) { return koi__tls_msg; }

const char *koi_result_name(koi_result r) {
  switch (r) {
  case KOI_SUCCESS: return "KOI_SUCCESS";
  case KOI_NOT_READY: return "KOI_NOT_READY";
  case KOI_ERROR_INVALID_VALUE: return "KOI_ERROR_INVALID_VALUE";
  case KOI_ERROR_OUT_OF_MEMORY: return "KOI_ERROR_OUT_OF_MEMORY";
  case KOI_ERROR_NO_CONTEXT: return "KOI_ERROR_NO_CONTEXT";
  case KOI_ERROR_NO_DEVICE: return "KOI_ERROR_NO_DEVICE";
  case KOI_ERROR_LIMIT_EXCEEDED: return "KOI_ERROR_LIMIT_EXCEEDED";
  case KOI_ERROR_UNSUPPORTED: return "KOI_ERROR_UNSUPPORTED";
  case KOI_ERROR_INVALID_KERNEL: return "KOI_ERROR_INVALID_KERNEL";
  case KOI_ERROR_VALIDATION: return "KOI_ERROR_VALIDATION";
  case KOI_ERROR_DEVICE_LOST: return "KOI_ERROR_DEVICE_LOST";
  case KOI_ERROR_INTERNAL: return "KOI_ERROR_INTERNAL";
  case KOI_ERROR_DEVICE_ASSERT: return "KOI_ERROR_DEVICE_ASSERT";
  case KOI_ERROR_BUFFER_TOO_SMALL: return "KOI_ERROR_BUFFER_TOO_SMALL";
  }
  return "KOI_ERROR_UNKNOWN";
}

/* ------------------------------------------------------------- waiting */
#ifdef __EMSCRIPTEN__
/* Under JSPI, wasm can only block below an export that JS called through
 * WebAssembly.promising (such as main). koi_jspi.js (linked by koicc)
 * counts active promising calls; blocking with none active would trap with a
 * bare SuspendError, so report it clearly instead. */
EM_JS(int, koi__js_can_block, (void), {
  return typeof koiPromisingDepth === 'undefined' || koiPromisingDepth > 0;
});
#endif

koi_result koi__wait(koi_context *c, WGPUFuture f) {
#ifdef __EMSCRIPTEN__
  if (!koi__js_can_block()) {
    fprintf(stderr, "koi: error: a blocking Koi call (device-to-host copy, synchronize, event wait or first "
                    "launch of a kernel) was made outside main under JSPI, for example in an "
                    "emscripten_set_main_loop callback. Block only below main, or build with -sASYNCIFY.\n");
    abort();
  }
#endif
  WGPUFutureWaitInfo w = {f, 0};
  WGPUWaitStatus s = wgpuInstanceWaitAny(c->instance, 1, &w, UINT64_MAX);
  if (s == WGPUWaitStatus_Success) return KOI_SUCCESS;
  /* An instance created without the TimedWaitAny feature only supports
   * zero timeouts: poll. */
  for (;;) {
    w.completed = 0;
    s = wgpuInstanceWaitAny(c->instance, 1, &w, 0);
    if (s == WGPUWaitStatus_Success) return KOI_SUCCESS;
    if (s != WGPUWaitStatus_TimedOut) return koi__fail(KOI_ERROR_INTERNAL, "wgpuInstanceWaitAny failed (%d)", (int)s);
    sched_yield();
  }
}

static void koi__on_pop(WGPUPopErrorScopeStatus st, WGPUErrorType type, WGPUStringView msg, void *u1, void *u2) {
  koi_context *c = u1;
  if (type == WGPUErrorType_NoError || st != WGPUPopErrorScopeStatus_Success) return;
  if (c->sticky != KOI_SUCCESS) return; /* keep the first error */
  c->sticky = type == WGPUErrorType_OutOfMemory ? KOI_ERROR_OUT_OF_MEMORY : KOI_ERROR_VALIDATION;
  snprintf(c->sticky_msg, sizeof c->sticky_msg, "%.*s", (int)msg.length, msg.data);
  (void)u2;
}

void koi__push_scope(koi_context *c) {
  wgpuDevicePushErrorScope(c->device, WGPUErrorFilter_OutOfMemory);
  wgpuDevicePushErrorScope(c->device, WGPUErrorFilter_Validation);
}

static void koi__pop2(koi_context *c, WGPUFuture out[2]) {
  WGPUPopErrorScopeCallbackInfo ci = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = koi__on_pop;
  ci.userdata1 = c;
  out[0] = wgpuDevicePopErrorScope(c->device, ci);
  out[1] = wgpuDevicePopErrorScope(c->device, ci);
}

void koi__pop_scope_async(koi_context *c) {
  if (c->npending + 2 > c->cap_pending) {
    size_t n = c->cap_pending ? 2 * c->cap_pending : 64;
    WGPUFuture *p = realloc(c->pending, n * sizeof *p);
    if (!p) { /* cannot track: wait now instead */
      WGPUFuture f[2];
      koi__pop2(c, f);
      koi__wait(c, f[0]);
      koi__wait(c, f[1]);
      return;
    }
    c->pending = p;
    c->cap_pending = n;
  }
  koi__pop2(c, c->pending + c->npending);
  c->npending += 2;
}

koi_result koi__flush_errors(koi_context *c) {
  for (size_t i = 0; i < c->npending; ++i) koi__wait(c, c->pending[i]);
  c->npending = 0;
  if (c->lost) return koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  if (c->sticky != KOI_SUCCESS) {
    koi_result r = koi__fail(c->sticky, "%s", c->sticky_msg);
    c->sticky = KOI_SUCCESS;
    return r;
  }
  return KOI_SUCCESS;
}

koi_result koi__pop_scope_now(koi_context *c, koi_result on_error, const char *koi__what) {
  /* Report earlier asynchronous errors first; they happened before this. */
  koi_result r = koi__flush_errors(c);
  WGPUFuture f[2];
  koi__pop2(c, f);
  koi__wait(c, f[0]);
  koi__wait(c, f[1]);
  if (r != KOI_SUCCESS) return r;
  if (c->sticky != KOI_SUCCESS) {
    r = koi__fail(c->sticky == KOI_ERROR_OUT_OF_MEMORY ? KOI_ERROR_OUT_OF_MEMORY : on_error, "%s: %s", koi__what,
                c->sticky_msg);
    c->sticky = KOI_SUCCESS;
  }
  return r;
}

/* ------------------------------------------------------------- contexts */
koi_context *koi__current(koi_result *r) {
  if (!koi__tls_ctx)
    *r = koi__fail(KOI_ERROR_NO_CONTEXT, "no current Koi context on this thread (call koi_init)");
  return koi__tls_ctx;
}

void koi_set_context(koi_context *ctx) { koi__tls_ctx = ctx; }
koi_context *koi_get_context(void) { return koi__tls_ctx; }

static void koi__on_lost(WGPUDevice const *d, WGPUDeviceLostReason reason, WGPUStringView msg, void *u1, void *u2) {
  koi_context *c = u1;
  /* Destroyed counts as lost (someone destroyed the device under us) unless
   * koi_context_destroy is doing it. */
  if (reason == WGPUDeviceLostReason_CallbackCancelled || c->destroying) return;
  c->lost = 1;
  snprintf(c->sticky_msg, sizeof c->sticky_msg, "%.*s", (int)msg.length, msg.data);
  (void)d; (void)u2;
}

#ifdef __EMSCRIPTEN__
/* wasm32: device addresses lie above the largest size linear memory can grow
 * to, where every access traps. */
static int koi__reserve_va(koi_context *c) {
  uint64_t max = ((uint64_t)emscripten_get_heap_max() + 0xffff) & ~(uint64_t)0xffff;
  uint64_t end = 0xffff0000u;
  if (max + ((uint64_t)64 << 20) > end) return 0; /* need at least 64 MiB of addresses */
  c->va_base = c->va_next = (uintptr_t)max;
  c->va_end = (uintptr_t)end;
  return 1;
}
static void koi__release_va(koi_context *c) { (void)c; }
#else
/* Address space for fake device pointers. 1 TiB is far more than any GPU
 * holds; MAP_NORESERVE costs nothing until touched, and it never is. */
#define KOI__VA_SIZE ((uintptr_t)1 << 40)
static int koi__reserve_va(koi_context *c) {
  void *va = mmap(NULL, KOI__VA_SIZE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (va == MAP_FAILED) return 0;
  c->va_base = c->va_next = (uintptr_t)va;
  c->va_end = c->va_base + KOI__VA_SIZE;
  return 1;
}
static void koi__release_va(koi_context *c) { munmap((void *)c->va_base, KOI__VA_SIZE); }
#endif

#ifndef __EMSCRIPTEN__
/* Chooses the memory tier (see "Memory tiers" in the API). */
static koi_result koi__choose_memory(koi_context *c) {
  int map = wgpuDeviceHasFeature(c->device, WGPUFeatureName_BufferMapExtendedUsages);
  int wrap = wgpuDeviceHasFeature(c->device, WGPUFeatureName_HostMappedPointer);
  if (wrap) { /* addresses and sizes: multiples of the page size and the device's alignment */
    WGPUDawnHostMappedPointerLimits hl = WGPU_DAWN_HOST_MAPPED_POINTER_LIMITS_INIT;
    WGPULimits l = WGPU_LIMITS_INIT;
    l.nextInChain = &hl.chain;
    wgpuDeviceGetLimits(c->device, &l);
    size_t page = (size_t)sysconf(_SC_PAGESIZE), a = hl.hostMappedPointerAlignment;
    wrap = a && a != WGPU_LIMIT_U32_UNDEFINED && !(a & (a - 1)) && page && !(page & (page - 1));
    c->wrap_align = a > page ? a : page;
  }
  c->can_wrap = wrap;
  int unified = 0, cpu = 0;
  if (c->adapter) { /* one memory heap, device-local and host-visible */
    WGPUAdapterPropertiesMemoryHeaps mh = WGPU_ADAPTER_PROPERTIES_MEMORY_HEAPS_INIT;
    int heaps = wgpuAdapterHasFeature(c->adapter, WGPUFeatureName_AdapterPropertiesMemoryHeaps);
    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    if (heaps) info.nextInChain = &mh.chain;
    if (wgpuAdapterGetInfo(c->adapter, &info) == WGPUStatus_Success) {
      WGPUHeapProperty both = WGPUHeapProperty_DeviceLocal | WGPUHeapProperty_HostVisible;
      unified = heaps && mh.heapCount == 1 && (mh.heapInfo[0].properties & both) == both;
      cpu = info.adapterType == WGPUAdapterType_CPU;
      if (heaps) wgpuAdapterPropertiesMemoryHeapsFreeMembers(mh);
      wgpuAdapterInfoFreeMembers(info);
    }
  }
  /* Software adapters stay on the copy path unless asked: they gain little,
   * and it is the path the browser takes. */
  c->memory = wrap && unified && !cpu ? KOI__MEM_WRAP : map && !cpu ? KOI__MEM_MAP : KOI__MEM_COPY;
  const char *e = getenv("KOI_MEMORY");
  if (e && *e) {
    if (!strcmp(e, "copy")) c->memory = KOI__MEM_COPY;
    else if (!strcmp(e, "map") && map) c->memory = KOI__MEM_MAP;
    else if (!strcmp(e, "wrap") && wrap) c->memory = KOI__MEM_WRAP;
    else if (!strcmp(e, "map") || !strcmp(e, "wrap"))
      return koi__fail(KOI_ERROR_UNSUPPORTED, "KOI_MEMORY=%s: the device lacks %s", e,
                     !strcmp(e, "map") ? "BufferMapExtendedUsages" : "HostMappedPointer");
    else return koi__fail(KOI_ERROR_INVALID_VALUE, "KOI_MEMORY=%s: expected copy, map or wrap", e);
  }
  if (getenv("KOI_DEBUG"))
    fprintf(stderr, "koi: memory tier: %s\n", c->memory == KOI__MEM_WRAP ? "wrap" : c->memory == KOI__MEM_MAP ? "map" : "copy");
  return KOI_SUCCESS;
}
#endif

static koi_result koi__ctx_finish(koi_context *c, koi_context **out) {
#ifndef __EMSCRIPTEN__
  koi_result mr = koi__choose_memory(c);
  if (mr != KOI_SUCCESS) return mr;
#endif
  if (!koi__reserve_va(c))
    return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "cannot reserve address space for device pointers"
#ifdef __EMSCRIPTEN__
                   " (on wasm32 they live above the maximum memory size; build with -sMAXIMUM_MEMORY of 3GB or less)"
#endif
    );
  c->queue = wgpuDeviceGetQueue(c->device);
  c->limits = (WGPULimits)WGPU_LIMITS_INIT;
  wgpuDeviceGetLimits(c->device, &c->limits);
  c->immediates = wgpuInstanceHasWGSLLanguageFeature(c->instance, WGPUWGSLLanguageFeatureName_ImmediateAddressSpace) &&
                  c->limits.maxImmediateSize != WGPU_LIMIT_U32_UNDEFINED && c->limits.maxImmediateSize >= 16 &&
                  !getenv("KOI_NO_IMMEDIATES");
  c->f16 = wgpuDeviceHasFeature(c->device, WGPUFeatureName_ShaderF16);
  c->subgroups = wgpuDeviceHasFeature(c->device, WGPUFeatureName_Subgroups) && !getenv("KOI_NO_SUBGROUPS");
  c->std_uniform =
      wgpuInstanceHasWGSLLanguageFeature(c->instance, WGPUWGSLLanguageFeatureName_UniformBufferStandardLayout) &&
      !getenv("KOI_NO_STD_UNIFORM");
  c->float32_filterable = wgpuDeviceHasFeature(c->device, WGPUFeatureName_Float32Filterable);
  const char *validate = getenv("KOI_VALIDATE");
  c->validate = validate && *validate && strcmp(validate, "0") != 0;
  koi__submit_limit_from_env(c);
  pthread_mutex_init(&c->lock, NULL);
  koi__tls_ctx = c;
  if (out) *out = c;
  return KOI_SUCCESS;
}

typedef struct {
  int done;
  WGPUAdapter adapter;
  WGPUDevice device;
  char msg[512];
} koi__request;

static void koi__on_adapter(WGPURequestAdapterStatus s, WGPUAdapter a, WGPUStringView m, void *u1, void *u2) {
  koi__request *q = u1;
  q->adapter = s == WGPURequestAdapterStatus_Success ? a : NULL;
  if (!q->adapter) snprintf(q->msg, sizeof q->msg, "%.*s", (int)m.length, m.data);
  (void)u2;
}
static void koi__on_device(WGPURequestDeviceStatus s, WGPUDevice d, WGPUStringView m, void *u1, void *u2) {
  koi__request *q = u1;
  q->device = s == WGPURequestDeviceStatus_Success ? d : NULL;
  if (!q->device) snprintf(q->msg, sizeof q->msg, "%.*s", (int)m.length, m.data);
  (void)u2;
}

/* KOI_ADAPTER=cpu on Linux: the prebuilt Dawn has no SwiftShader fallback
 * adapter, so point the Vulkan loader at Mesa's lavapipe driver instead.
 * Done once per process, before any instance exists. If the user already
 * chose Vulkan drivers, their choice stands. Returns 0 if neither applies. */
static int koi__cpu_by_env;
static void koi__choose_lavapipe(void) {
#if defined(__EMSCRIPTEN__) || defined(__APPLE__)
  return; /* the browser (or node) chooses its own drivers; macOS has no Vulkan */
#endif
  if (getenv("VK_ICD_FILENAMES") || getenv("VK_DRIVER_FILES")) {
    koi__cpu_by_env = 1;
    return;
  }
  static const char *const paths[] = {"/usr/share/vulkan/icd.d/lvp_icd.json",
                                      "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
                                      "/usr/local/share/vulkan/icd.d/lvp_icd.json",
                                      "/etc/vulkan/icd.d/lvp_icd.json", NULL};
  for (int i = 0; paths[i]; ++i)
    if (access(paths[i], R_OK) == 0) {
      setenv("VK_DRIVER_FILES", paths[i], 1);
      koi__cpu_by_env = 1;
      return;
    }
}
static int koi__select_lavapipe(void) {
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, koi__choose_lavapipe);
  return koi__cpu_by_env;
}

/* Serializes device creation and teardown across contexts. The NVIDIA
 * Vulkan driver (620.x) can deadlock when vkDestroyDevice runs concurrently
 * on several threads while Vulkan-using threads exit, and the Vulkan loader
 * can crash in vkGetDeviceProcAddr (or corrupt a mutex) when one thread
 * creates a device while another destroys one. Both are rare and cost
 * nothing to avoid. */
static pthread_mutex_t koi__device_lock = PTHREAD_MUTEX_INITIALIZER;

static koi_result koi__init_default(koi_context **out);
static const char *koi__backend_name(unsigned bk);
static unsigned koi__context_backend(const koi_context *c);
#ifndef __EMSCRIPTEN__
/* Dawn's allow_unsafe_apis toggle, for its native memory features
 * (HostMappedPointer, BufferMapExtendedUsages). Dawn is pinned, so these
 * experimental APIs change only when Koi upgrades it. */
static const char *const koi__toggles[] = {"allow_unsafe_apis"};
#endif

/* The backends the program was compiled for (koicc defines it from
 * --koi-backends when it builds the runtime): koi_init skips the others. */
#ifndef KOI__PROGRAM_BACKENDS
#define KOI__PROGRAM_BACKENDS 0x1f
#endif

static int koi__webgpu_only; /* WebGPU only, whatever KOI_ADAPTER=host says (under koi__device_lock) */
koi_result koiw_init(koi_context **out) {
  pthread_mutex_lock(&koi__device_lock);
  koi__webgpu_only = 1;
  koi_result r = koi__init_default(out);
  koi__webgpu_only = 0;
  pthread_mutex_unlock(&koi__device_lock);
  return r;
}

const char *koi_backend_name(koi_backend b) { return koi__backend_name((unsigned)b); }
static const char *koi__backend_env_name(koi_backend b) {
  return b == KOI_BACKEND_WEBGPU ? "webgpu" : b == KOI_BACKEND_VULKAN ? "vulkan" : b == KOI_BACKEND_METAL ? "metal"
         : b == KOI_BACKEND_GLES20 ? "gles20" : b == KOI_BACKEND_CPU ? "cpu" : "?";
}
/* Whether this build of the runtime has backend b. */
static int koi__built(koi_backend b) {
  switch (b) {
  case KOI_BACKEND_WEBGPU: case KOI_BACKEND_CPU: return 1;
#ifdef KOI_VULKAN
  case KOI_BACKEND_VULKAN: return 1;
#endif
#ifdef KOI_METAL
  case KOI_BACKEND_METAL: return 1;
#endif
#ifdef KOI_GLES20
  case KOI_BACKEND_GLES20: return 1;
#endif
  default: return 0;
  }
}
static koi_result koi__init_one(koi_backend b, koi_context **out) {
  koi_context *c = NULL;
  koi_result r;
  switch (b) {
  case KOI_BACKEND_WEBGPU:
    koi__webgpu_only = 1;
    r = koi__init_default(&c);
    koi__webgpu_only = 0;
    break;
#ifdef KOI_VULKAN
  case KOI_BACKEND_VULKAN: r = koiv_init(&c); break;
#endif
#ifdef KOI_METAL
  case KOI_BACKEND_METAL: r = koim_init(&c); break;
#endif
#ifdef KOI_GLES20
  case KOI_BACKEND_GLES20: r = koigles20_init(&c); break;
#endif
  case KOI_BACKEND_CPU: r = koi_init_host(&c); break;
  default: return koi__fail(KOI_ERROR_UNSUPPORTED, "this build of Koi has no %s backend", koi_backend_name(b));
  }
  if (r == KOI_SUCCESS && out) *out = c;
  return r;
}

koi_result koi_init(const koi_backend *order, koi_context **out) {
  if (out) *out = NULL;
  static const koi_backend dflt[] = {
#ifdef __EMSCRIPTEN__
      KOI_BACKEND_WEBGPU, KOI_BACKEND_GLES20,
#elif defined(__APPLE__)
      KOI_BACKEND_METAL, KOI_BACKEND_WEBGPU, KOI_BACKEND_GLES20,
#else
      KOI_BACKEND_VULKAN, KOI_BACKEND_WEBGPU, KOI_BACKEND_GLES20,
#endif
      KOI_BACKEND_CPU, KOI_BACKEND_NONE};
  const char *env = getenv("KOI_BACKEND"), *sel = getenv("KOI_ADAPTER");
  koi_backend one[2] = {KOI_BACKEND_NONE, KOI_BACKEND_NONE};
  if (sel && *sel && strcasecmp(sel, "high-performance") && strcasecmp(sel, "low-power") && strcasecmp(sel, "cpu") &&
      strcasecmp(sel, "host"))
    return koi__fail(KOI_ERROR_INVALID_VALUE, "KOI_ADAPTER=%s: expected high-performance, low-power, cpu or host", sel);
  if (sel && !strcasecmp(sel, "host")) one[0] = KOI_BACKEND_CPU; /* (the CPU runtime, as before) */
  else if (env && *env) {
    for (unsigned b = 1; b <= KOI_BACKEND_GLES20; b <<= 1)
      if (!strcasecmp(env, koi__backend_env_name((koi_backend)b))) one[0] = (koi_backend)b;
    if (!one[0])
      return koi__fail(KOI_ERROR_INVALID_VALUE, "KOI_BACKEND=%s: expected webgpu, vulkan, metal, gles20 or cpu", env);
    if (!koi__built(one[0]))
      return koi__fail(KOI_ERROR_UNSUPPORTED, "KOI_BACKEND=%s: this build of Koi has no %s backend", env,
                       koi_backend_name(one[0]));
    if (!(KOI__PROGRAM_BACKENDS & (unsigned)one[0]))
      return koi__fail(KOI_ERROR_UNSUPPORTED, "KOI_BACKEND=%s: the program wasn't compiled for %s (koicc --koi-backends)",
                       env, koi_backend_name(one[0]));
  }
  const koi_backend *list = one[0] ? one : order ? order : dflt;
  pthread_mutex_lock(&koi__device_lock);
  koi_result r = KOI_ERROR_NO_DEVICE;
  char why[1024] = "";
  int tried = 0;
  for (const koi_backend *b = list; *b != KOI_BACKEND_NONE; ++b) {
    if (!one[0] && (!koi__built(*b) || !(KOI__PROGRAM_BACKENDS & (unsigned)*b))) continue;
    ++tried;
    if ((r = koi__init_one(*b, out)) == KOI_SUCCESS) break;
    size_t n = strlen(why);
    int m = snprintf(why + n, sizeof why - n, "%s%s: %.300s", n ? "; " : "", koi_backend_name(*b), koi_get_error_string());
    (void)m;
    if (getenv("KOI_DEBUG")) fprintf(stderr, "koi: %s: %s\n", koi_backend_name(*b), koi_get_error_string());
  }
  pthread_mutex_unlock(&koi__device_lock);
  if (r == KOI_SUCCESS) return r;
  if (!tried) return koi__fail(KOI_ERROR_UNSUPPORTED, "koi_init: none of the backends asked for is available");
  return koi__fail(r, "koi_init: no backend could start (%s)", why);
}

koi_backend koi_context_get_backend(koi_context *ctx) {
  if (!ctx) ctx = koi_get_context();
  return ctx ? (koi_backend)koi__context_backend(ctx) : KOI_BACKEND_NONE;
}

static koi_result koi__init_default(koi_context **out) { /* WebGPU */
  WGPURequestAdapterOptions ao = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
  ao.powerPreference = WGPUPowerPreference_HighPerformance;
#ifndef __EMSCRIPTEN__
  WGPUDawnTogglesDescriptor atog = WGPU_DAWN_TOGGLES_DESCRIPTOR_INIT;
  atog.enabledToggleCount = 1;
  atog.enabledToggles = koi__toggles;
  ao.nextInChain = &atog.chain;
#endif
  const char *sel = getenv("KOI_ADAPTER");
  if (sel && *sel) {
    if (!strcasecmp(sel, "low-power")) ao.powerPreference = WGPUPowerPreference_LowPower;
    else if (!strcasecmp(sel, "host") && !koi__webgpu_only) return koi_init_host(out);
    else if (!strcasecmp(sel, "cpu")) {
      if (!koi__select_lavapipe()) ao.forceFallbackAdapter = 1;
    } else if (strcasecmp(sel, "high-performance"))
      return koi__fail(KOI_ERROR_INVALID_VALUE, "KOI_ADAPTER=%s: expected high-performance, low-power, cpu or host", sel);
  }

  koi_context *c = calloc(1, sizeof *c);
  if (!c) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  WGPUInstanceFeatureName feats[] = {WGPUInstanceFeatureName_TimedWaitAny};
  WGPUInstanceDescriptor id = WGPU_INSTANCE_DESCRIPTOR_INIT;
  id.requiredFeatureCount = 1;
  id.requiredFeatures = feats;
  c->instance = wgpuCreateInstance(&id);
  if (!c->instance) {
    free(c);
    return koi__fail(KOI_ERROR_NO_DEVICE, "cannot create a WebGPU instance");
  }
  koi__request q = {0};
  WGPURequestAdapterCallbackInfo ac = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
  ac.mode = WGPUCallbackMode_WaitAnyOnly;
  ac.callback = koi__on_adapter;
  ac.userdata1 = &q;
  koi__wait(c, wgpuInstanceRequestAdapter(c->instance, &ao, ac));
  if (!q.adapter) {
    wgpuInstanceRelease(c->instance);
    free(c);
    return koi__fail(KOI_ERROR_NO_DEVICE, "no WebGPU adapter%s%s", q.msg[0] ? ": " : "", q.msg);
  }
  c->adapter = q.adapter;
  /* Dawn offers its Null backend when nothing else works; it accepts all
   * work and computes nothing. */
  WGPUAdapterInfo ainfo = WGPU_ADAPTER_INFO_INIT;
  wgpuAdapterGetInfo(c->adapter, &ainfo);
  WGPUBackendType backend = ainfo.backendType;
  wgpuAdapterInfoFreeMembers(ainfo);
  if (backend == WGPUBackendType_Null) {
    wgpuAdapterRelease(c->adapter);
    wgpuInstanceRelease(c->instance);
    free(c);
    return koi__fail(KOI_ERROR_NO_DEVICE, "no WebGPU adapter (only Dawn's null backend is available)");
  }

  /* Ask for everything the adapter offers: more storage buffers per kernel,
   * larger bindings and buffers. */
  WGPULimits lim = WGPU_LIMITS_INIT;
  wgpuAdapterGetLimits(c->adapter, &lim);
  lim.nextInChain = NULL;
  WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
  dd.label = KOI__SV("koi");
  dd.requiredLimits = &lim;
  /* Request the optional features Koi programs can use whenever they are
   * offered: f16, texture formats and their capabilities, and draw state. */
  static const WGPUFeatureName want[] = {
      WGPUFeatureName_ShaderF16,          WGPUFeatureName_Depth32FloatStencil8,
      WGPUFeatureName_TextureCompressionBC, WGPUFeatureName_TextureCompressionBCSliced3D,
      WGPUFeatureName_TextureCompressionETC2, WGPUFeatureName_TextureCompressionASTC,
      WGPUFeatureName_TextureCompressionASTCSliced3D, WGPUFeatureName_RG11B10UfloatRenderable,
      WGPUFeatureName_BGRA8UnormStorage,  WGPUFeatureName_Float32Filterable,
      WGPUFeatureName_Float32Blendable,   WGPUFeatureName_TextureFormatsTier1,
      WGPUFeatureName_TextureFormatsTier2, WGPUFeatureName_Unorm16TextureFormats,
      WGPUFeatureName_DepthClipControl,   WGPUFeatureName_IndirectFirstInstance,
      WGPUFeatureName_DualSourceBlending, WGPUFeatureName_ClipDistances, WGPUFeatureName_Subgroups,
#ifndef __EMSCRIPTEN__
      WGPUFeatureName_HostMappedPointer,  WGPUFeatureName_BufferMapExtendedUsages,
#endif
  };
  WGPUFeatureName dfeats[sizeof want / sizeof *want];
  size_t nfeats = 0;
  for (size_t i = 0; i < sizeof want / sizeof *want; ++i)
    if (wgpuAdapterHasFeature(c->adapter, want[i])) dfeats[nfeats++] = want[i];
  dd.requiredFeatureCount = nfeats;
  dd.requiredFeatures = dfeats;
#ifndef __EMSCRIPTEN__
  WGPUDawnTogglesDescriptor dtog = WGPU_DAWN_TOGGLES_DESCRIPTOR_INIT;
  dtog.enabledToggleCount = 1;
  dtog.enabledToggles = koi__toggles;
  dd.nextInChain = &dtog.chain;
#endif
  dd.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
  dd.deviceLostCallbackInfo.callback = koi__on_lost;
  dd.deviceLostCallbackInfo.userdata1 = c;
  WGPURequestDeviceCallbackInfo dc = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
  dc.mode = WGPUCallbackMode_WaitAnyOnly;
  dc.callback = koi__on_device;
  dc.userdata1 = &q;
  koi__wait(c, wgpuAdapterRequestDevice(c->adapter, &dd, dc));
  if (!q.device) {
    wgpuAdapterRelease(c->adapter);
    wgpuInstanceRelease(c->instance);
    free(c);
    return koi__fail(KOI_ERROR_NO_DEVICE, "cannot create a WebGPU device: %s", q.msg);
  }
  c->device = q.device;
  c->owns_device = 1;
  if (getenv("KOI_DEBUG")) {
    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    wgpuAdapterGetInfo(c->adapter, &info);
    fprintf(stderr, "koi: adapter: %.*s (%.*s), backend %d, type %d\n", (int)info.device.length, info.device.data,
            (int)info.description.length, info.description.data, (int)info.backendType, (int)info.adapterType);
    wgpuAdapterInfoFreeMembers(info);
  }
  koi_result r = koi__ctx_finish(c, out);
  if (r != KOI_SUCCESS) {
    wgpuDeviceRelease(c->device);
    wgpuAdapterRelease(c->adapter);
    wgpuInstanceRelease(c->instance);
    free(c);
  }
  return r;
}

koi_result koiw_context_create(WGPUDevice device, koi_context **out) {
  if (!device) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_context_create: device is NULL");
  koi_context *c = calloc(1, sizeof *c);
  if (!c) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  c->device = device;
  wgpuDeviceAddRef(device);
#ifdef __EMSCRIPTEN__
  /* emdawnwebgpu cannot return a device's instance; its futures can be
   * waited on with any instance, so use our own. */
  WGPUInstanceFeatureName feats[] = {WGPUInstanceFeatureName_TimedWaitAny};
  WGPUInstanceDescriptor id = WGPU_INSTANCE_DESCRIPTOR_INIT;
  id.requiredFeatureCount = 1;
  id.requiredFeatures = feats;
  c->instance = wgpuCreateInstance(&id);
#else
  c->adapter = wgpuDeviceGetAdapter(device);
  c->instance = wgpuAdapterGetInstance(c->adapter);
#endif
  koi_result r = koi__ctx_finish(c, out);
  if (r != KOI_SUCCESS) {
    wgpuInstanceRelease(c->instance);
    if (c->adapter) wgpuAdapterRelease(c->adapter);
    wgpuDeviceRelease(c->device);
    free(c);
  }
  return r;
}

WGPUDevice koiw_context_get_device(koi_context *c) { return c ? c->device : NULL; }

void koi_context_destroy(koi_context *c) {
  if (!c) return;
#ifdef KOI_VULKAN
  if (c->vk) {
    if (koi__tls_ctx == c) koi__tls_ctx = NULL;
    koiv__free_context(c);
    return;
  }
#endif
#ifdef KOI_METAL
  if (c->mt) {
    if (koi__tls_ctx == c) koi__tls_ctx = NULL;
    koim__free_context(c);
    return;
  }
#endif
  if (c->host) {
    if (koi__tls_ctx == c) koi__tls_ctx = NULL;
#ifdef KOI_GLES20
    if (c->gl) koigles20__destroy(c);
#endif
    koi__host_destroy(c);
    pthread_mutex_lock(&c->lock);
    koi__free_all(c);
    pthread_mutex_unlock(&c->lock);
    pthread_mutex_destroy(&c->lock);
    free(c);
    return;
  }
  koi_context *prev = koi__tls_ctx;
  koi__tls_ctx = c;
  koi_device_synchronize();
  koi__tls_ctx = prev == c ? NULL : prev;
  pthread_mutex_lock(&koi__device_lock);
  pthread_mutex_lock(&c->lock);
  c->destroying = 1;
  koi__cmd_drop_all(c);
  koi__release_render(c);
  koi__release_pipelines(c);
  koi__free_textures(c);
  koi__free_all(c);
  koi__free_staging(c);
  if (c->print_buf) wgpuBufferRelease(c->print_buf);
  free(c->pending);
  wgpuQueueRelease(c->queue);
  if (c->owns_device) wgpuDeviceDestroy(c->device);
  wgpuDeviceRelease(c->device);
  if (c->adapter) wgpuAdapterRelease(c->adapter);
  wgpuInstanceRelease(c->instance);
  koi__release_va(c); /* and with it every wrapped page */
  free(c->zombies);
  pthread_mutex_unlock(&c->lock);
  pthread_mutex_unlock(&koi__device_lock);
  pthread_mutex_destroy(&c->lock);
  free(c);
}

/* ------------------------------------------------------------- sync */
static void koi__on_done(WGPUQueueWorkDoneStatus s, WGPUStringView m, void *u1, void *u2) {
  (void)s; (void)m; (void)u1; (void)u2;
}

static void koi__reap(koi_context *c, size_t n);
koi_result koi__queue_idle(koi_context *c) {
  if (!c->busy && c->owns_device) return KOI_SUCCESS; /* (a program's device may have its own work) */
  int reap = !koi__cmd_pending(c); /* no recorded command can use a freed buffer */
  size_t nz = c->nzombies;
  WGPUQueueWorkDoneCallbackInfo ci = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = koi__on_done;
  koi_result r = koi__wait(c, wgpuQueueOnSubmittedWorkDone(c->queue, ci));
  if (r != KOI_SUCCESS) return r;
  c->busy = 0;
  if (reap && nz) koi__reap(c, nz);
  return KOI_SUCCESS;
}

koi_result koi_device_synchronize(void) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
#ifdef KOI_VULKAN
  if (c->vk) return koiv__synchronize(c);
#endif
#ifdef KOI_METAL
  if (c->mt) return koim__synchronize(c);
#endif
  pthread_mutex_lock(&c->lock);
  if ((r = koi__cmd_prep(c, KOI__CMD_SYNC, "koi_device_synchronize")) != KOI_SUCCESS) {
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  if (c->host) {
    r = koi__flush_errors(c);
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  c->busy = 1; /* always waits: work may come from outside Koi */
  r = koi__queue_idle(c);
  if (r == KOI_SUCCESS) r = koi__flush_errors(c);
  koi_result pr = koi__print_drain(c); /* printed even after an error */
  if (r == KOI_SUCCESS) r = pr;
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* ------------------------------------------------------------- frames */
#ifdef __EMSCRIPTEN__
EM_ASYNC_JS(void, koi__js_wait_frame, (void), {
  await new Promise(function(r) {
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(function() { r(); });
    else setTimeout(r, 0);
  });
});
#endif

koi_result koi_wait_frame(void) {
  koi_context *fc = koi__tls_ctx;
  if (fc && koi__cmd.ctx == fc) { /* the frame's work is submitted first */
    if (koi__cmd.rp && !koi__cmd.rp->begun)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_wait_frame: the program's render pass is current");
    pthread_mutex_lock(&fc->lock);
    koi__cmd_submit(fc);
    pthread_mutex_unlock(&fc->lock);
  }
#ifdef __EMSCRIPTEN__
  if (!koi__js_can_block()) {
    fprintf(stderr, "koi: error: koi_wait_frame was called outside main under JSPI (for example in an "
                    "emscripten_set_main_loop callback, which is already called once per frame).\n");
    abort();
  }
  koi__js_wait_frame();
#else
  koi_context *c = koi__tls_ctx;
  if (c && !c->host && !c->vk && !c->mt) wgpuInstanceProcessEvents(c->instance);
#endif
  return KOI_SUCCESS;
}

/* ------------------------------------------------------------- command encoders */

static void koi__cmd_unlink(koi__cmd_state *st) {
  for (koi__cmd_state **p = &st->ctx->cmd_states; *p; p = &(*p)->next)
    if (*p == st) {
      *p = st->next;
      break;
    }
  st->next = NULL;
}

/* Releases st's encoder and render pass without submitting. */
static void koi__cmd_release(koi__cmd_state *st) {
  if (!st->ctx) return;
  if (st->cpass) {
    wgpuComputePassEncoderEnd(st->cpass);
    wgpuComputePassEncoderRelease(st->cpass);
  }
  if (st->rp) {
    if (st->rp->begun) wgpuRenderPassEncoderEnd(st->rp->pass);
    wgpuRenderPassEncoderRelease(st->rp->pass);
    free(st->rp);
  }
  for (unsigned i = 0; i < st->nclears; ++i) {
    wgpuTextureViewRelease(st->clears[i].key);
    wgpuTextureViewRelease(st->clears[i].att);
  }
  free(st->clears);
  if (st->enc) {
    koi__cmd_unlink(st);
    wgpuCommandEncoderRelease(st->enc);
  }
  memset(st, 0, sizeof *st);
}

/* A thread's pending work is submitted when it exits. */
static void koi__cmd_thread_exit(void *p) {
  koi__cmd_state *st = p;
  koi_context *c = st->ctx;
  if (c) {
    koi__cmd_tls = st; /* for koi__cmd_submit; it may be cleared already */
    pthread_mutex_lock(&c->lock);
    if (!c->lost) koi__cmd_submit(c); /* runs on the exiting thread */
    koi__cmd_release(st);
    pthread_mutex_unlock(&c->lock);
  }
  koi__cmd_tls = NULL;
  free(st);
}

void koi__submit_limit_from_env(koi_context *c) {
  const char *n = getenv("KOI_SUBMIT_COMMANDS");
  c->submit_commands = n ? strtoull(n, NULL, 0) : 0;
}

void koi__cmd_end_compute(void) {
  if (!koi__cmd.cpass) return;
  wgpuComputePassEncoderEnd(koi__cmd.cpass);
  wgpuComputePassEncoderRelease(koi__cmd.cpass);
  koi__cmd.cpass = NULL;
}

void koi__cmd_end_pass(void) {
  koi__rpass *p = koi__cmd.rp;
  if (!p || !p->begun) return;
  wgpuRenderPassEncoderEnd(p->pass);
  wgpuRenderPassEncoderRelease(p->pass);
  free(p);
  koi__cmd.rp = NULL;
}

void koi__cmd_submit(koi_context *c) {
  if (koi__cmd.ctx != c || koi__cmd.program || (koi__cmd.rp && !koi__cmd.rp->begun)) return;
  koi__cmd_end_pass();
  if (koi__cmd.nclears) koi__cmd_flush_clears(c);
  if (!koi__cmd.enc) {
    koi__cmd.ctx = NULL;
    return;
  }
  koi__cmd_end_compute();
  koi__push_scope(c);
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(koi__cmd.enc, NULL);
  koi__queue_submit(c, cb);
  wgpuCommandBufferRelease(cb);
  koi__pop_scope_async(c);
  koi__cmd_unlink(&koi__cmd);
  wgpuCommandEncoderRelease(koi__cmd.enc);
  memset(&koi__cmd, 0, sizeof koi__cmd);
}

koi_result koi__cmd_prep(koi_context *c, int how, const char *what) {
  koi_context *o = koi__cmd.ctx;
  if (o && o != c) { /* the thread's encoder belongs to another context */
    if ((koi__cmd.rp && !koi__cmd.rp->begun) || koi__cmd.program)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: a render pass or the program's command encoder of another context "
                                              "is current on this thread", what);
    pthread_mutex_lock(&o->lock);
    koi__cmd_submit(o);
    pthread_mutex_unlock(&o->lock);
  }
  if (how == KOI__CMD_USE) return KOI_SUCCESS;
  if (koi__cmd.rp && !koi__cmd.rp->begun)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: the program's render pass is current (end it, and clear it with "
                                            "koiw_set_render_pass(NULL, NULL))", what);
  if (how == KOI__CMD_SYNC) {
    if (koi__cmd.program)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "%s needs submitted work, but the program's command encoder is current: "
                                              "submit it and clear it with koiw_set_command_encoder(NULL) first", what);
    koi__cmd_submit(c);
  }
  return KOI_SUCCESS;
}

WGPUCommandEncoder koi__cmd_encoder(koi_context *c) {
  koi__cmd_end_pass();
  if (koi__cmd.nclears) koi__cmd_flush_clears(c);
  koi__cmd_raw_encoder(c);
  koi__cmd_end_compute();
  return koi__cmd.enc;
}

WGPUCommandEncoder koi__cmd_raw_encoder(koi_context *c) {
  if (!koi__cmd.enc) {
    WGPUCommandEncoderDescriptor d = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
    d.label = KOI__SV("koi command encoder");
    koi__cmd.enc = wgpuDeviceCreateCommandEncoder(c->device, &d);
    koi__cmd.ctx = c;
    koi__cmd.next = c->cmd_states;
    c->cmd_states = &koi__cmd;
  }
  return koi__cmd.enc;
}

void koi__cmd_done(koi_context *c) {
  if (koi__cmd.program) return;
  koi__cmd.commands++;
  if (c->submit_commands && koi__cmd.commands >= c->submit_commands)
    koi__cmd_submit(c); /* (not while the program's render pass is current) */
}

WGPUBuffer koi__upload_buffer(koi_context *c, const void *data, uint64_t n) {
  WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
  d.size = (n + 3) & ~(uint64_t)3;
  if (!d.size) d.size = 4;
  d.usage = WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
  WGPUBuffer b = wgpuDeviceCreateBuffer(c->device, &d);
  if (b && n % 4 == 0) wgpuQueueWriteBuffer(c->queue, b, 0, data, n);
  else if (b) { /* queue writes need a multiple of 4 bytes */
    unsigned char *t = calloc(1, d.size);
    if (t) {
      memcpy(t, data, n);
      wgpuQueueWriteBuffer(c->queue, b, 0, t, d.size);
      free(t);
    }
  }
  return b;
}

void koi__cmd_drop_all(koi_context *c) {
  while (c->cmd_states) koi__cmd_release(c->cmd_states);
  if (koi__cmd.ctx == c) koi__cmd_release(&koi__cmd); /* a render pass without an encoder */
}

koi_result koi_submit(void) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
#ifdef KOI_VULKAN
  if (c->vk) {
    pthread_mutex_lock(&c->lock);
    r = koiv__submit(c);
    pthread_mutex_unlock(&c->lock);
    return r;
  }
#endif
#ifdef KOI_METAL
  if (c->mt) return koim__submit_locked(c);
#endif
  pthread_mutex_lock(&c->lock);
  r = koi__cmd_prep(c, KOI__CMD_USE, "koi_submit");
  if (r == KOI_SUCCESS && koi__cmd.rp && !koi__cmd.rp->begun)
    r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_submit: the program's render pass is current");
  else if (r == KOI_SUCCESS && koi__cmd.program)
    r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_submit: the current command encoder is the program's: finish and submit "
                                         "it yourself, and clear it with koiw_set_command_encoder(NULL)");
  else if (r == KOI_SUCCESS)
    koi__cmd_submit(c);
  pthread_mutex_unlock(&c->lock);
  return r;
}

koi_result koi_set_submit_limit(uint64_t commands) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  c->submit_commands = commands;
  pthread_mutex_unlock(&c->lock);
  return KOI_SUCCESS;
}

koi_result koiw_set_command_encoder(WGPUCommandEncoder enc) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  if (!enc) {
    if (!koi__cmd.program) return KOI_SUCCESS;
    if (koi__cmd.rp && !koi__cmd.rp->begun)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_set_command_encoder: the program's render pass is current");
    c = koi__cmd.ctx;
    pthread_mutex_lock(&c->lock);
    koi__cmd_end_pass();
    if (koi__cmd.nclears) koi__cmd_flush_clears(c); /* into the program's encoder */
    pthread_mutex_unlock(&c->lock);
    pthread_mutex_lock(&c->lock);
    koi__cmd_release(&koi__cmd);
    pthread_mutex_unlock(&c->lock);
    return KOI_SUCCESS;
  }
  KOI__NEED_GPU(c, "koiw_set_command_encoder");
  pthread_mutex_lock(&c->lock);
  r = koi__cmd_prep(c, KOI__CMD_USE, "koiw_set_command_encoder");
  if (r == KOI_SUCCESS && koi__cmd.rp && !koi__cmd.rp->begun)
    r = koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_set_command_encoder: the program's render pass is current");
  else if (r == KOI_SUCCESS && koi__cmd.program)
    r = koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_set_command_encoder: the program's command encoder is already current "
                                         "(clear it with koiw_set_command_encoder(NULL) first)");
  if (r == KOI_SUCCESS) {
    koi__cmd_submit(c); /* Koi's pending work comes first */
    wgpuCommandEncoderAddRef(enc);
    koi__cmd.enc = enc;
    koi__cmd.program = 1;
    koi__cmd.ctx = c;
    koi__cmd.next = c->cmd_states;
    c->cmd_states = &koi__cmd;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

WGPUCommandEncoder koiw_get_command_encoder(void) {
  koi_context *c = koi_get_context();
  if (!c || c->host || c->vk || c->mt) return NULL;
  pthread_mutex_lock(&c->lock);
  WGPUCommandEncoder e = NULL;
  if (koi__cmd_prep(c, KOI__CMD_USE, "koiw_get_command_encoder") == KOI_SUCCESS) {
    if (koi__cmd.rp && !koi__cmd.rp->begun) e = koi__cmd.enc; /* not usable until the program's pass ends */
    else e = koi__cmd_encoder(c);
  }
  pthread_mutex_unlock(&c->lock);
  return e;
}

/* ------------------------------------------------------------- runtime: devlink
 * the registry of WGSL items and device linking.
 *
 * Every object file built by koicc registers its items (structs and device
 * functions) from a constructor. When a kernel is first launched (or a shader
 * first drawn) with a given binding pattern, the items it needs are collected
 * and joined into one WGSL module together with the entry point. */

static pthread_mutex_t koi__registry_lock = PTHREAD_MUTEX_INITIALIZER;
static const koi__module **koi__modules;
static size_t koi__nmodules, koi__cap;

void koi__register_module(const koi__module *m) {
  if (m->abi_version != KOI__ABI_VERSION) {
    fprintf(stderr, "koi: %s was built for runtime ABI %u, this runtime is ABI %u; rebuild it\n", m->source,
            m->abi_version, KOI__ABI_VERSION);
    abort();
  }
  pthread_mutex_lock(&koi__registry_lock);
  if (koi__nmodules == koi__cap) {
    size_t n = koi__cap ? 2 * koi__cap : 64;
    const koi__module **p = realloc(koi__modules, n * sizeof *p);
    if (!p) abort();
    koi__modules = p;
    koi__cap = n;
  }
  koi__modules[koi__nmodules++] = m;
  pthread_mutex_unlock(&koi__registry_lock);
  if (m->nfmts) koi__register_fmts(m);
}

/* ------------------------------------------------------------- strings */
typedef struct {
  char *s;
  size_t n, cap;
  int oom;
} koi__sbuf;

static void koi__sb_put(koi__sbuf *b, const char *s, size_t n) {
  if (b->oom) return;
  if (b->n + n + 1 > b->cap) {
    size_t c = b->cap ? b->cap : 4096;
    while (c < b->n + n + 1) c *= 2;
    char *p = realloc(b->s, c);
    if (!p) {
      b->oom = 1;
      return;
    }
    b->s = p;
    b->cap = c;
  }
  memcpy(b->s + b->n, s, n);
  b->n += n;
  b->s[b->n] = 0;
}
static void koi__sb_puts(koi__sbuf *b, const char *s) { koi__sb_put(b, s, strlen(s)); }
static void koi__sb_printf(koi__sbuf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void koi__sb_printf(koi__sbuf *b, const char *fmt, ...) {
  char tmp[512];
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(tmp, sizeof tmp, fmt, ap);
  va_end(ap);
  if (n <= 0) return;
  if ((size_t)n < sizeof tmp) {
    koi__sb_put(b, tmp, (size_t)n);
    return;
  }
  char *big = malloc((size_t)n + 1); /* longer than tmp: format again */
  if (!big) {
    b->oom = 1;
    return;
  }
  va_start(ap, fmt);
  vsnprintf(big, (size_t)n + 1, fmt, ap);
  va_end(ap);
  koi__sb_put(b, big, (size_t)n);
  free(big);
}

/* ------------------------------------------------------------- linking */
typedef struct {
  const koi__item **items;
  const char **sources;
  size_t n, cap;
} koi__itemset;

/* Finds the item called name[0..len). Identical definitions from different
 * files (structs from a shared header) are merged; different ones are an
 * error. */
static const koi__item *koi__find_item(const char *name, size_t len, const char **source, koi_result *r) {
  const koi__item *found = NULL;
  for (size_t i = 0; i < koi__nmodules; ++i) {
    const koi__module *m = koi__modules[i];
    for (unsigned j = 0; j < m->nitems; ++j) {
      const koi__item *it = &m->items[j];
      if (strlen(it->name) != len || strncmp(it->name, name, len)) continue;
      if (!found) {
        found = it;
        *source = m->source;
      } else if (strcmp(found->wgsl, it->wgsl)) {
        *r = koi__fail(KOI_ERROR_INVALID_KERNEL, "device item %s is defined differently in %s and %s", it->name, *source,
                     m->source);
        return NULL;
      }
    }
  }
  return found;
}

static koi_result koi__closure(const koi__kernel *k, const char *deps, koi__itemset *set) {
  while (deps && *deps) {
    const char *e = strchr(deps, ',');
    size_t len = e ? (size_t)(e - deps) : strlen(deps);
    koi_result r = KOI_SUCCESS;
    const char *src = NULL;
    const koi__item *it = koi__find_item(deps, len, &src, &r);
    if (r != KOI_SUCCESS) return r;
    if (!it)
      return koi__fail(KOI_ERROR_INVALID_KERNEL, "kernel %s: device item %.*s is not registered", k->name, (int)len,
                     deps);
    int seen = 0;
    for (size_t i = 0; i < set->n && !seen; ++i) seen = set->items[i] == it;
    if (!seen) {
      if (set->n == set->cap) {
        size_t n = set->cap ? 2 * set->cap : 32;
        const koi__item **p = realloc(set->items, n * sizeof *p);
        if (!p) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
        set->items = p;
        set->cap = n;
      }
      set->items[set->n++] = it;
      if ((r = koi__closure(k, it->deps, set)) != KOI_SUCCESS) return r;
    }
    deps = e ? e + 1 : NULL;
  }
  return KOI_SUCCESS;
}

static const char *koi__what(const koi__kernel *k);
/* What a kernel or shader needs from the device, given its flags (with its
 * items'): the checks a launch or draw makes before compiling it. */
static koi_result koi__check_flags(koi_context *c, const koi__kernel *k, unsigned flags) {
  if ((flags & KOI__PRINT) && k->stage == KOI__STAGE_VERTEX)
    return koi__fail(KOI_ERROR_UNSUPPORTED, "shader %s uses printf or assert, which vertex shaders cannot (WebGPU vertex "
                                          "shaders cannot write to memory)", k->name);
  if ((flags & KOI__SUBGROUPS) && k->stage == KOI__STAGE_VERTEX)
    return koi__fail(KOI_ERROR_UNSUPPORTED, "shader %s uses subgroups, which vertex shaders cannot", k->name);
  if ((flags & KOI__F16) && !c->f16)
    return koi__fail(KOI_ERROR_UNSUPPORTED, "%s %s uses half precision (f16), but the device lacks shader-f16",
                     koi__what(k), k->name);
  if ((flags & KOI__SUBGROUPS) && !c->subgroups)
    return koi__fail(KOI_ERROR_UNSUPPORTED, "%s %s uses subgroups, but the device lacks the subgroups feature",
                     koi__what(k), k->name);
  return KOI_SUCCESS;
}

int koi__kernel_flags(const koi__kernel *k, unsigned *flags) {
  koi__itemset set = {0};
  pthread_mutex_lock(&koi__registry_lock);
  koi_result r = koi__closure(k, k->deps, &set);
  pthread_mutex_unlock(&koi__registry_lock);
  *flags = k->flags;
  for (size_t i = 0; i < set.n; ++i) *flags |= set.items[i]->flags;
  free(set.items);
  return r == KOI_SUCCESS ? 0 : -1;
}

static koi_result koi__host_check(const koi__kernel *k);
koi_result koi__kernel_supported(const koi__kernel *k) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  if (!k) return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_kernel_supported: no kernel");
#ifdef KOI_VULKAN
  if (c->vk) return koiv__check(c, k, NULL, NULL);
#endif
#ifdef KOI_METAL
  if (c->mt) return koim__check(c, k, NULL, NULL);
#endif
#ifdef KOI_GLES20
  if (c->gl && k->stage != KOI__STAGE_COMPUTE) return koigles20__check(k);
#endif
  if (c->host) return koi__host_check(k);
  if (!(k->backends & KOI__BK_WEBGPU))
    return koi__fail(KOI_ERROR_UNSUPPORTED, "%s %s was not compiled for WebGPU (see koicc --koi-backends)",
                     koi__what(k), k->name);
  unsigned flags;
  if (koi__kernel_flags(k, &flags)) return KOI_ERROR_INVALID_KERNEL;
  return koi__check_flags(c, k, flags);
}

int koi_device_has(koi_feature feature) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return 0;
  switch (feature) {
  case KOI_FEATURE_F16: return c->host || c->f16;
  case KOI_FEATURE_SUBGROUPS: return c->host || c->subgroups;
  }
  return 0;
}

/* ------------------------------------------------------------- templates */
/* See KOI__TEMPLATE in the internal section. */
typedef struct {
  char **names;
  size_t n, cap;
} koi__strset;

static int koi__strset_add(koi__strset *s, const char *name) { /* 1 if added, 0 if present, -1 on OOM */
  for (size_t i = 0; i < s->n; ++i)
    if (!strcmp(s->names[i], name)) return 0;
  if (s->n == s->cap) {
    size_t n = s->cap ? 2 * s->cap : 16;
    char **p = realloc(s->names, n * sizeof *p);
    if (!p) return -1;
    s->names = p;
    s->cap = n;
  }
  if (!(s->names[s->n] = strdup(name))) return -1;
  s->n++;
  return 1;
}

#define KOI__MAX_TARGS 32
typedef struct {
  const char *s[KOI__MAX_TARGS];
  size_t len[KOI__MAX_TARGS];
  unsigned n;
} koi__targs;

/* Is template argument a[0..len) local storage ("F:<type>:<expr>")? Sets
 * the type and expression parts. */
static int koi__targ_local(const char *a, size_t len, const char **ty, size_t *tylen, const char **ex, size_t *exlen) {
  if (len < 2 || a[0] != 'F' || a[1] != ':') return 0;
  const char *c = memchr(a + 2, ':', len - 2);
  if (!c) return 0;
  *ty = a + 2;
  *tylen = (size_t)(c - a - 2);
  *ex = c + 1;
  *exlen = len - (size_t)(c + 1 - a);
  return 1;
}

static void koi__instance_name(koi__sbuf *b, const char *name, size_t nlen, const koi__targs *a) {
  uint32_t h = 2166136261u;
  for (unsigned i = 0; i < a->n; ++i) {
    const char *t, *e;
    size_t tl, el;
    size_t kl = koi__targ_local(a->s[i], a->len[i], &t, &tl, &e, &el) ? tl + 2 : a->len[i];
    if (i) h = (h ^ '|') * 16777619u;
    for (size_t j = 0; j < kl; ++j) h = (h ^ (unsigned char)a->s[i][j]) * 16777619u;
  }
  koi__sb_put(b, name, nlen);
  koi__sb_printf(b, "_%08x", h);
}

static koi_result koi__expand(const koi__kernel *k, koi__sbuf *out, const char *text, const koi__itemset *set, koi__strset *done,
                          koi__sbuf *insts, int depth);

/* Writes the instance of template item `it` for arguments a to insts. */
static koi_result koi__instantiate(const koi__kernel *k, const koi__item *it, const char *iname, const koi__targs *a,
                               const koi__itemset *set, koi__strset *done, koi__sbuf *insts, int depth) {
  koi__sbuf t = {0};
  const char *p = it->wgsl;
  while (*p) {
    const char *d = strchr(p, '$');
    if (!d) {
      koi__sb_puts(&t, p);
      break;
    }
    koi__sb_put(&t, p, (size_t)(d - p));
    if (!strncmp(d, "$fn{", 4) && d[4] && !strncmp(d + 5, "}$", 2)) {
      koi__sb_printf(&t, "%s(", iname);
      unsigned nloc = 0;
      for (unsigned i = 0; i < a->n; ++i) {
        const char *ty, *ex;
        size_t tl, el;
        if (koi__targ_local(a->s[i], a->len[i], &ty, &tl, &ex, &el)) {
          koi__sb_printf(&t, "%spk_%u: ptr<function, ", nloc++ ? ", " : "", i);
          koi__sb_put(&t, ty, tl);
          koi__sb_puts(&t, ">");
        }
      }
      if (nloc && d[4] == '1') koi__sb_puts(&t, ", ");
      p = d + 7;
      continue;
    }
    if ((d[1] == 'p' || d[1] == 'a') && d[2] >= '0' && d[2] <= '9') {
      char *end;
      unsigned long i = strtoul(d + 2, &end, 10);
      if (*end == '$' && i < a->n) {
        const char *ty, *ex;
        size_t tl, el;
        if (!koi__targ_local(a->s[i], a->len[i], &ty, &tl, &ex, &el)) koi__sb_put(&t, a->s[i], a->len[i]);
        else if (d[1] == 'p') koi__sb_printf(&t, "(*pk_%lu)", i);
        else {
          koi__sb_puts(&t, "F:");
          koi__sb_put(&t, ty, tl);
          koi__sb_printf(&t, ":(*pk_%lu)", i);
        }
        p = end + 1;
        continue;
      }
    }
    koi__sb_put(&t, d, 1);
    p = d + 1;
  }
  if (t.oom) {
    free(t.s);
    return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  }
  koi_result r = koi__expand(k, insts, t.s, set, done, insts, depth + 1);
  koi__sb_puts(insts, "\n");
  free(t.s);
  return r;
}

/* Copies text to out, replacing each template call by a call of its
 * instance; new instances go to insts. */
static koi_result koi__expand(const koi__kernel *k, koi__sbuf *out, const char *text, const koi__itemset *set, koi__strset *done,
                          koi__sbuf *insts, int depth) {
  if (depth > 64) return koi__fail(KOI_ERROR_INVALID_KERNEL, "kernel %s: device function templates nest too deeply", k->name);
  koi__sbuf pend = {0}; /* instance text is appended after the caller's, so build it separately */
  const char *p = text;
  koi_result r = KOI_SUCCESS;
  while (r == KOI_SUCCESS) {
    const char *d = strstr(p, "$call{");
    if (!d) {
      koi__sb_puts(out, p);
      break;
    }
    koi__sb_put(out, p, (size_t)(d - p));
    const char *e = strstr(d, "}$");
    if (!e) {
      r = koi__fail(KOI_ERROR_INVALID_KERNEL, "kernel %s: malformed template call", k->name);
      break;
    }
    /* NAME|H|A0|A1... */
    const char *f[KOI__MAX_TARGS + 2];
    size_t fl[KOI__MAX_TARGS + 2];
    unsigned nf = 0;
    for (const char *q = d + 6; q <= e && nf < KOI__MAX_TARGS + 2;) {
      const char *bar = memchr(q, '|', (size_t)(e - q));
      const char *stop = bar ? bar : e;
      f[nf] = q;
      fl[nf++] = (size_t)(stop - q);
      q = stop + 1;
    }
    if (nf < 2) {
      r = koi__fail(KOI_ERROR_INVALID_KERNEL, "kernel %s: malformed template call", k->name);
      break;
    }
    koi__targs a = {.n = nf - 2};
    for (unsigned i = 0; i < a.n; ++i) a.s[i] = f[i + 2], a.len[i] = fl[i + 2];
    const koi__item *it = NULL;
    for (size_t i = 0; i < set->n && !it; ++i)
      if (strlen(set->items[i]->name) == fl[0] && !strncmp(set->items[i]->name, f[0], fl[0])) it = set->items[i];
    if (!it) {
      r = koi__fail(KOI_ERROR_INVALID_KERNEL, "kernel %s: device function %.*s is not registered", k->name, (int)fl[0],
                  f[0]);
      break;
    }
    koi__sbuf nm = {0};
    koi__instance_name(&nm, f[0], fl[0], &a);
    if (nm.oom) {
      r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
      break;
    }
    koi__sb_printf(out, "%s(", nm.s);
    unsigned nloc = 0;
    for (unsigned i = 0; i < a.n; ++i) {
      const char *ty, *ex;
      size_t tl, el;
      if (koi__targ_local(a.s[i], a.len[i], &ty, &tl, &ex, &el)) {
        koi__sb_puts(out, nloc++ ? ", &(" : "&(");
        koi__sb_put(out, ex, el);
        koi__sb_puts(out, ")");
      }
    }
    if (nloc && f[1][0] == '1') koi__sb_puts(out, ", ");
    int added = koi__strset_add(done, nm.s);
    if (added < 0) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    else if (added) r = koi__instantiate(k, it, nm.s, &a, set, done, &pend, depth);
    free(nm.s);
    p = e + 2;
  }
  if (pend.s) koi__sb_puts(insts, pend.s);
  free(pend.s);
  return r;
}

static char *koi__finish_module(const koi__kernel *k, char *m, const koi__itemset *set, const unsigned *binding_of);

/* Must match the device pass's prelude (device/emitter.cpp). */
/* Subgroups (KOI__SUBGROUPS): the extension, the built-ins and how the
 * compute entry point sets them. Subgroup operations may be used in divergent
 * control flow, as in CUDA, so WGSL's subgroup uniformity diagnostic is off.
 * Must match the device pass (Subgroups* in emitter.cpp). */
static const char koi__subgroups_enable[] = "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n";
static const char koi__subgroups_vars[] = "var<private> koi_subgroup_size: u32;\n"
                                          "var<private> koi_subgroup_invocation_id: u32;\n";
static const char koi__subgroups_params[] = ",\n           @builtin(subgroup_size) sgsize: u32,\n"
                                            "           @builtin(subgroup_invocation_id) sginv: u32";
static const char koi__subgroups_set[] = "  koi_subgroup_size = sgsize; koi_subgroup_invocation_id = sginv;\n";

static const char koi__prelude[] =
    "// Generated by the Koi runtime.\n"
    "var<private> koi_global_id: vec3<u32>;\n"
    "var<private> koi_local_id: vec3<u32>;\n"
    "var<private> koi_workgroup_id: vec3<u32>;\n"
    "var<private> koi_num_workgroups: vec3<u32>;\n"
    "var<private> koi_local_index: u32;\n"
    "var<private> koi_vertex_index: u32;\n"
    "var<private> koi_instance_index: u32;\n"
    "var<private> koi_frag_coord: vec4<f32>;\n"
    "var<private> koi_front_facing: bool;\n"
    "var<private> koi_sample_index: u32;\n"
    "var<private> koi_sample_mask: u32;\n\n";

/* Must match the device pass's PrintDecl (device/emitter.cpp). A record of
 * n words is reserved at once; when it does not fit, it is counted as
 * dropped. */
static const char koi__print_decl[] =
    "@group(%u) @binding(%u) var<storage, read_write> koi_print: array<atomic<u32>>;\n"
    "fn koi_print_reserve(n: u32) -> u32 {\n"
    "  let o = atomicAdd(&koi_print[0], n);\n"
    "  if (o + n > arrayLength(&koi_print) - 4u || o + n < o) {\n"
    "    atomicAdd(&koi_print[1], 1u);\n"
    "    return 0xffffffffu;\n"
    "  }\n"
    "  return o + 4u;\n"
    "}\n";

char *koi__link_module(const koi__bound_stage *s) {
  const koi__kernel *k = s->k;
  koi__itemset set = {0};
  pthread_mutex_lock(&koi__registry_lock);
  koi_result r = koi__closure(k, k->deps, &set);
  koi__sbuf b = {0};
  unsigned flags = k->flags;
  if (r == KOI_SUCCESS) {
    for (size_t i = 0; i < set.n; ++i) flags |= set.items[i]->flags;
    if (flags & KOI__F16) koi__sb_puts(&b, "enable f16;\n");
    if (flags & KOI__SUBGROUPS) koi__sb_puts(&b, koi__subgroups_enable);
    koi__sb_puts(&b, koi__prelude);
    if (flags & KOI__SUBGROUPS) koi__sb_puts(&b, koi__subgroups_vars);
    for (size_t i = 0; i < set.n; ++i) {
      if (set.items[i]->flags & KOI__TEMPLATE) continue; /* instantiated where called */
      koi__sb_puts(&b, set.items[i]->wgsl);
      koi__sb_puts(&b, "\n");
    }
  }
  pthread_mutex_unlock(&koi__registry_lock);
  if (r != KOI_SUCCESS) {
    free(set.items);
    free(b.s);
    return NULL;
  }

  unsigned g = k->stage == KOI__STAGE_FRAGMENT ? 2 : 0;
  for (unsigned j = 0; j < s->nbind; ++j)
    koi__sb_printf(&b, "@group(%u) @binding(%u) var<storage, %s> koi_b%u: array<%s>;\n", g, j,
              s->readonly[j] ? "read" : "read_write", j, s->elem_of[j]);
  for (unsigned j = 0; j < s->nbind; ++j) /* arenas: the allocation's address (KOI__P_ARENA) */
    if (!strcmp(s->elem_of[j], "u32")) koi__sb_printf(&b, "var<private> koi_b%u_base: vec2<u32>;\n", j);
  if (k->args_decl[0]) {
    koi__sb_puts(&b, k->args_decl);
    if (s->imm) koi__sb_puts(&b, "var<immediate> koi_args: CwArgs;\n");
    else koi__sb_printf(&b, "@group(%u) @binding(%u) var<%s> koi_args: CwArgs;\n", g, s->nbind,
                   s->args_storage ? "storage, read" : "uniform");
  }
  koi__sb_puts(&b, k->handles_decl);
  if (flags & KOI__PRINT) koi__sb_printf(&b, koi__print_decl, g, KOI__PRINT_BINDING);
  if (k->stage == KOI__STAGE_COMPUTE) {
    koi__sb_printf(&b,
              "\n@compute @workgroup_size(%u, %u, %u)\n"
              "fn koi_main(@builtin(global_invocation_id) gid: vec3<u32>,\n"
              "           @builtin(local_invocation_id) lid: vec3<u32>,\n"
              "           @builtin(workgroup_id) wid: vec3<u32>,\n"
              "           @builtin(num_workgroups) nwg: vec3<u32>,\n"
              "           @builtin(local_invocation_index) lidx: u32%s) {\n"
              "  koi_global_id = gid; koi_local_id = lid; koi_workgroup_id = wid;\n"
              "  koi_num_workgroups = nwg; koi_local_index = lidx;\n%s",
              k->wg[0], k->wg[1], k->wg[2], (flags & KOI__SUBGROUPS) ? koi__subgroups_params : "",
              (flags & KOI__SUBGROUPS) ? koi__subgroups_set : "");
    koi__sb_puts(&b, k->body);
    koi__sb_puts(&b, "}\n");
  } else {
    koi__sb_puts(&b, "\n");
    koi__sb_puts(&b, k->body);
  }
  if (b.oom) {
    free(set.items);
    free(b.s);
    koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  char *m = koi__finish_module(k, b.s, &set, s->binding_of);
  free(set.items);
  return m;
}

/* Expands the templates used by the module text m (items and kernel), then
 * replaces each $bK$ by the binding chosen for buffer param K. */
static char *koi__finish_module(const koi__kernel *k, char *m, const koi__itemset *set, const unsigned *binding_of) {
  koi__sbuf x = {0}, insts = {0};
  koi__strset done = {0};
  koi_result r = koi__expand(k, &x, m, set, &done, &insts, 0);
  for (size_t i = 0; i < done.n; ++i) free(done.names[i]);
  free(done.names);
  free(m);
  if (insts.s) koi__sb_puts(&x, insts.s);
  free(insts.s);
  if (r != KOI_SUCCESS || x.oom) {
    if (x.oom) koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    free(x.s);
    return NULL;
  }
  koi__sbuf b = {0};
  const char *p = x.s;
  while (*p) {
    const char *d = strstr(p, "$b");
    if (!d) {
      koi__sb_puts(&b, p);
      break;
    }
    koi__sb_put(&b, p, (size_t)(d - p));
    char *end;
    unsigned long idx = strtoul(d + 2, &end, 10);
    if (*end != '$') { /* not a placeholder */
      koi__sb_put(&b, d, 2);
      p = d + 2;
      continue;
    }
    koi__sb_printf(&b, "koi_b%u", binding_of[idx]);
    p = end + 1;
  }
  free(x.s);
  if (b.oom) {
    free(b.s);
    koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  return b.s;
}

/* ------------------------------------------------------------- runtime: memory
 * device allocations, fake device pointers and copies. */

#define KOI__ALIGN 256u   /* alignment of device addresses */
#define KOI__GAP 4096u    /* unused space between allocations, so a pointer
                           one past the end never lands in the next one */
/* In the type of x: a uintptr_t mask would truncate 64-bit sizes on wasm32. */
#define KOI__ROUND_UP(x, a) (((x) + (a) - 1) / (a) * (a))

koi__alloc *koi__lookup(koi_context *c, const void *p, size_t *offset) {
  uintptr_t a = (uintptr_t)p;
  if (a < c->va_base || a >= c->va_end) return NULL;
  size_t lo = 0, hi = c->nallocs; /* first alloc with addr > a, minus one */
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (c->allocs[mid].addr <= a) lo = mid + 1;
    else hi = mid;
  }
  if (!lo) return NULL;
  koi__alloc *x = &c->allocs[lo - 1];
  if (a - x->addr > x->size) return NULL; /* one past the end is still "inside" */
  if (offset) *offset = a - x->addr;
  return x;
}

void koi__free_all(koi_context *c) {
  if (c->host) return koi__host_free_all(c);
  for (size_t i = 0; i < c->nallocs; ++i) {
    wgpuBufferDestroy(c->allocs[i].buf);
    wgpuBufferRelease(c->allocs[i].buf);
  }
  free(c->allocs);
  c->allocs = NULL;
  c->nallocs = c->cap_allocs = 0;
}

#ifndef __EMSCRIPTEN__
static void koi__on_dispose(void *u) { (void)u; } /* see koi_context.zombies */

/* Commits len bytes of pages at addr, inside the address reservation, and
 * wraps them as a buffer; NULL if the device refuses. Caller holds the lock. */
static WGPUBuffer koi__wrap(koi_context *c, uintptr_t addr, size_t len) {
  void *p = mmap((void *)addr, len, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) return NULL;
  WGPUBufferHostMappedPointer hp = {{NULL, WGPUSType_BufferHostMappedPointer}, p, koi__on_dispose, NULL};
  WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
  d.nextInChain = &hp.chain;
  d.size = len;
  d.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst | WGPUBufferUsage_Vertex |
            WGPUBufferUsage_Index | WGPUBufferUsage_Indirect;
  koi__push_scope(c);
  WGPUBuffer b = wgpuDeviceCreateBuffer(c->device, &d);
  if (koi__pop_scope_now(c, KOI_ERROR_OUT_OF_MEMORY, "koi_malloc") != KOI_SUCCESS || !b) {
    if (b) wgpuBufferRelease(b);
    mmap(p, len, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    koi__tls_msg[0] = 0; /* not an error: the caller falls back to an ordinary buffer */
    return NULL;
  }
  return b;
}

/* Decommits the first n freed wrapped ranges. Caller holds the lock. */
static void koi__reap(koi_context *c, size_t n) {
  for (size_t i = 0; i < n; ++i)
    mmap((void *)c->zombies[i].addr, c->zombies[i].len, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
         -1, 0);
  memmove(c->zombies, c->zombies + n, (c->nzombies - n) * sizeof *c->zombies);
  c->nzombies -= n;
}
#else
static void koi__reap(koi_context *c, size_t n) { (void)c; (void)n; }
#endif

static koi_result koi__malloc(void **dptr, size_t size, unsigned flags, const char *what);
koi_result (koi_malloc)(void **dptr, size_t size) { return koi__malloc(dptr, size, 0, "koi_malloc"); }
koi_result (koi_malloc_flags)(void **dptr, size_t size, unsigned flags) {
  if (flags & ~(unsigned)KOI_MALLOC_HOST)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_malloc_flags: unknown flags 0x%x", flags & ~(unsigned)KOI_MALLOC_HOST);
  return koi__malloc(dptr, size, flags, "koi_malloc_flags");
}

static koi_result koi__malloc(void **dptr, size_t size, unsigned flags, const char *what) {
  koi_result r = KOI_SUCCESS;
  if (!dptr) return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: dptr is NULL", what);
  *dptr = NULL;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  if (size == 0) size = 1;
  if (c->host) return koi__host_malloc(c, dptr, size);
#ifdef KOI_VULKAN
  if (c->vk) return koiv__malloc(c, dptr, size);
#endif
#ifdef KOI_METAL
  if (c->mt) return koim__malloc(c, dptr, size);
#endif
  uint64_t bytes = KOI__ROUND_UP((uint64_t)size, 4);
  int wrap = c->can_wrap && (c->memory == KOI__MEM_WRAP || (flags & KOI_MALLOC_HOST));
  if (wrap && KOI__ROUND_UP(bytes, (uint64_t)c->wrap_align) > c->limits.maxBufferSize) wrap = 0;
  if (bytes > c->limits.maxBufferSize)
    return koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "koi_malloc: %zu bytes exceeds the device's maximum buffer size (%llu)",
                   size, (unsigned long long)c->limits.maxBufferSize);
  pthread_mutex_lock(&c->lock);
  if (c->lost) {
    pthread_mutex_unlock(&c->lock);
    return koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  }
  uintptr_t addr = c->va_next;
  size_t wlen = 0;
  if (wrap) {
    addr = KOI__ROUND_UP(addr, (uintptr_t)c->wrap_align);
    wlen = (size_t)KOI__ROUND_UP(bytes, (uint64_t)c->wrap_align);
  }
  uintptr_t next = KOI__ROUND_UP(addr + (wlen ? wlen : size) + KOI__GAP, KOI__ALIGN);
  if (next > c->va_end || next < addr) {
    pthread_mutex_unlock(&c->lock);
    return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "koi_malloc: device address space exhausted");
  }
  if (c->nallocs == c->cap_allocs) {
    size_t n = c->cap_allocs ? 2 * c->cap_allocs : 64;
    koi__alloc *p = realloc(c->allocs, n * sizeof *p);
    if (!p) {
      pthread_mutex_unlock(&c->lock);
      return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    }
    c->allocs = p;
    c->cap_allocs = n;
  }
  WGPUBuffer b = NULL;
#ifndef __EMSCRIPTEN__
  if (wrap && !(b = koi__wrap(c, addr, wlen))) wlen = 0;
#endif
  if (!b) {
    WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
    d.size = bytes;
    d.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst | WGPUBufferUsage_Vertex |
              WGPUBufferUsage_Index | WGPUBufferUsage_Indirect;
    if (c->memory == KOI__MEM_MAP) d.usage |= WGPUBufferUsage_MapRead; /* read backs map it directly */
    koi__push_scope(c);
    b = wgpuDeviceCreateBuffer(c->device, &d);
    r = koi__pop_scope_now(c, KOI_ERROR_OUT_OF_MEMORY, what);
    if (r != KOI_SUCCESS || !b) {
      if (b) wgpuBufferRelease(b);
      pthread_mutex_unlock(&c->lock);
      return r != KOI_SUCCESS ? r : koi__fail(KOI_ERROR_OUT_OF_MEMORY, "%s: buffer creation failed", what);
    }
  }
  c->allocs[c->nallocs++] = (koi__alloc){addr, size, b, wlen, 0, 0, NULL};
  c->va_next = next;
  pthread_mutex_unlock(&c->lock);
  *dptr = (void *)addr;
  return KOI_SUCCESS;
}

koi_result koi_free(void *dptr) {
  koi_result r = KOI_SUCCESS;
  if (!dptr) return KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
#ifdef KOI_VULKAN
  if (c->vk) return koiv__free(c, dptr);
#endif
#ifdef KOI_METAL
  if (c->mt) return koim__free(c, dptr);
#endif
  pthread_mutex_lock(&c->lock);
  size_t off;
  koi__alloc *a = koi__lookup(c, dptr, &off);
  if (!a || off != 0) {
    pthread_mutex_unlock(&c->lock);
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_free: %p is not the start of a device allocation", dptr);
  }
  if (c->host) {
#ifdef KOI_GLES20
    if (a->gl) koigles20__free_abuf(c, a);
#endif
    free((void *)a->addr);
  } else { /* WebGPU keeps the buffer alive until queued work using it has finished. */
    if (!koi__cmd_pending(c)) wgpuBufferDestroy(a->buf); /* not while recorded commands may use it */
    wgpuBufferRelease(a->buf);
    if (a->wrapped) { /* its pages are decommitted once the GPU is done with them */
      if (c->nzombies == c->cap_zombies) {
        size_t n = c->cap_zombies ? 2 * c->cap_zombies : 16;
        void *z = realloc(c->zombies, n * sizeof *c->zombies);
        if (z) c->zombies = z, c->cap_zombies = n;
      }
      if (c->nzombies < c->cap_zombies) { /* (else they stay committed until the context goes) */
        c->zombies[c->nzombies].addr = a->addr;
        c->zombies[c->nzombies++].len = a->wrapped;
      }
    }
  }
  size_t i = (size_t)(a - c->allocs);
  memmove(a, a + 1, (c->nallocs - i - 1) * sizeof *a);
  c->nallocs--;
  pthread_mutex_unlock(&c->lock);
  return KOI_SUCCESS;
}

/* ------------------------------------------------------------- copies */
static void koi__on_map(WGPUMapAsyncStatus s, WGPUStringView m, void *u1, void *u2) {
  *(WGPUMapAsyncStatus *)u1 = s;
  (void)m; (void)u2;
}

/* ------------------------------------------------------------- staging */
/* Staging buffers come in power-of-two sizes from 256 bytes and are reused;
 * creating one per copy was a measurable part of a small copy's cost (I2.2). */
static uint64_t koi__size_class(uint64_t n) {
  uint64_t s = 256;
  while (s < n) s <<= 1;
  return s;
}

WGPUBuffer koi__get_staging(koi_context *c, uint64_t n) {
  uint64_t want = koi__size_class(n);
  for (unsigned i = 0; i < c->nstaging; ++i)
    if (c->staging[i].size == want) {
      WGPUBuffer b = c->staging[i].buf;
      c->staging[i] = c->staging[--c->nstaging];
      return b;
    }
  WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
  d.size = want;
  d.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
  return wgpuDeviceCreateBuffer(c->device, &d);
}

void koi__put_staging(koi_context *c, WGPUBuffer b) {
  if (wgpuBufferGetMapState(b) == WGPUBufferMapState_Mapped) wgpuBufferUnmap(b);
  uint64_t size = wgpuBufferGetSize(b);
  unsigned n = sizeof c->staging / sizeof c->staging[0];
  if (c->nstaging < n && size <= ((uint64_t)16 << 20) &&
      wgpuBufferGetMapState(b) == WGPUBufferMapState_Unmapped) {
    c->staging[c->nstaging].buf = b;
    c->staging[c->nstaging].size = size;
    c->nstaging++;
    return;
  }
  wgpuBufferDestroy(b);
  wgpuBufferRelease(b);
}

void koi__free_staging(koi_context *c) {
  for (unsigned i = 0; i < c->nstaging; ++i) {
    wgpuBufferDestroy(c->staging[i].buf);
    wgpuBufferRelease(c->staging[i].buf);
  }
  c->nstaging = 0;
}

WGPUFuture koi__start_read(koi_context *c, WGPUBuffer src, uint64_t off, size_t n, WGPUBuffer *staging,
                         uint64_t *skip, WGPUBufferMapCallbackInfo ci) {
  uint64_t lo = off & ~(uint64_t)3, hi = KOI__ROUND_UP(off + n, 4);
  WGPUBuffer st = koi__get_staging(c, hi - lo);
  WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(c->device, NULL);
  wgpuCommandEncoderCopyBufferToBuffer(e, src, lo, st, 0, hi - lo);
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(e, NULL);
  koi__queue_submit(c, cb);
  wgpuCommandBufferRelease(cb);
  wgpuCommandEncoderRelease(e);
  *staging = st;
  *skip = off - lo;
  return wgpuBufferMapAsync(st, WGPUMapMode_Read, 0, wgpuBufferGetSize(st), ci);
}

/* Blocking read of n bytes at off. Caller holds the lock. */
koi_result koi__read_bytes(koi_context *c, WGPUBuffer src, uint64_t off, void *dst, size_t n) {
  if (!n) return KOI_SUCCESS;
  WGPUMapAsyncStatus ms = 0;
  WGPUBufferMapCallbackInfo ci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = koi__on_map;
  ci.userdata1 = &ms;
  WGPUBuffer st;
  uint64_t skip;
  koi__push_scope(c);
  WGPUFuture f = koi__start_read(c, src, off, n, &st, &skip, ci);
  koi_result r = koi__wait(c, f);
  koi_result r2 = koi__pop_scope_now(c, KOI_ERROR_VALIDATION, "device to host copy");
  if (r == KOI_SUCCESS) r = r2;
  if (r == KOI_SUCCESS && ms != WGPUMapAsyncStatus_Success)
    r = koi__fail(c->lost ? KOI_ERROR_DEVICE_LOST : KOI_ERROR_INTERNAL, "device to host copy: mapping failed (%d)",
                (int)ms);
  if (r == KOI_SUCCESS) {
    const unsigned char *p = wgpuBufferGetConstMappedRange(st, 0, wgpuBufferGetSize(st));
    memcpy(dst, p + skip, n);
  }
  koi__put_staging(c, st);
  return r;
}

/* The map tier's read back: maps the allocation's own buffer (MapRead) and
 * copies out of it. Caller holds the lock, after koi__cmd_prep(KOI__CMD_SYNC). */
static koi_result koi__read_mapped(koi_context *c, WGPUBuffer src, uint64_t off, void *dst, size_t n) {
  uint64_t lo = off & ~(uint64_t)7, hi = KOI__ROUND_UP(off + n, 4);
  WGPUMapAsyncStatus ms = 0;
  WGPUBufferMapCallbackInfo ci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = koi__on_map;
  ci.userdata1 = &ms;
  koi__push_scope(c);
  koi_result r = koi__wait(c, wgpuBufferMapAsync(src, WGPUMapMode_Read, lo, hi - lo, ci));
  koi_result r2 = koi__pop_scope_now(c, KOI_ERROR_VALIDATION, "device to host copy");
  if (r == KOI_SUCCESS) r = r2;
  if (r == KOI_SUCCESS && ms != WGPUMapAsyncStatus_Success)
    r = koi__fail(c->lost ? KOI_ERROR_DEVICE_LOST : KOI_ERROR_INTERNAL, "device to host copy: mapping failed (%d)",
                (int)ms);
  if (r == KOI_SUCCESS) memcpy(dst, (const unsigned char *)wgpuBufferGetConstMappedRange(src, lo, hi - lo) + (off - lo), n);
  if (wgpuBufferGetMapState(src) != WGPUBufferMapState_Unmapped) wgpuBufferUnmap(src);
  return r;
}

/* Writes n bytes at off (4-byte aligned), in order with the work recorded
 * before: a queue write after submitting the pending encoder, or, into the
 * program's encoder (which Koi can't submit), a copy from a staging buffer
 * filled by a queue write. (Staging buffers mapped at creation were seen to
 * lose whole pages of their contents on NVIDIA under Dawn.) */
static void koi__record_write(koi_context *c, WGPUBuffer dst, uint64_t off, const void *src, size_t n) {
  koi__push_scope(c);
  if (koi__cmd.program && koi__cmd.ctx == c) {
    WGPUBuffer up = koi__upload_buffer(c, src, n);
    wgpuCommandEncoderCopyBufferToBuffer(koi__cmd_encoder(c), up, 0, dst, off, n);
    wgpuBufferRelease(up);
  } else {
    koi__cmd_submit(c);
    wgpuQueueWriteBuffer(c->queue, dst, off, src, n);
    c->busy = 1;
  }
  koi__pop_scope_async(c);
}

/* Write n bytes at off. Unaligned edges are merged with the current
 * contents (which submits, then reads them). Caller holds the lock and has
 * called koi__cmd_prep(KOI__CMD_RECORD). */
static koi_result koi__write_bytes(koi_context *c, WGPUBuffer dst, uint64_t off, const void *src, size_t n) {
  if (!n) return KOI_SUCCESS;
  if (off % 4 == 0 && n % 4 == 0) {
    koi__record_write(c, dst, off, src, n);
    return KOI_SUCCESS;
  }
  koi_result r = koi__cmd_prep(c, KOI__CMD_SYNC, "an unaligned copy to device memory");
  if (r != KOI_SUCCESS) return r;
  uint64_t lo = off & ~(uint64_t)3, hi = KOI__ROUND_UP(off + n, 4);
  unsigned char *tmp = malloc(hi - lo);
  if (!tmp) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  r = koi__read_bytes(c, dst, lo, tmp, 4);
  if (r == KOI_SUCCESS && hi - lo > 4) r = koi__read_bytes(c, dst, hi - 4, tmp + (hi - lo - 4), 4);
  if (r == KOI_SUCCESS) {
    memcpy(tmp + (off - lo), src, n);
    koi__record_write(c, dst, lo, tmp, hi - lo);
  }
  free(tmp);
  return r;
}

static koi_result koi__check_range_v(size_t size, size_t off, size_t n, const char *koi__what) {
  if (off > size || n > size - off)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: %zu bytes at offset %zu overruns a %zu-byte allocation", koi__what, n,
                   off, size);
  return KOI_SUCCESS;
}
static koi_result koi__check_range(const koi__alloc *a, size_t off, size_t n, const char *koi__what) {
  return koi__check_range_v(a->size, off, n, koi__what);
}

koi_result koi_memcpy(void *dst, const void *src, size_t n) {
  koi_result r = KOI_SUCCESS;
  if (!n) return KOI_SUCCESS;
  if (!dst || !src) return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_memcpy: NULL pointer");
  koi_context *c = koi__current(&r);
  if (!c) return r;
#ifdef KOI_VULKAN
  if (c->vk) return koiv__memcpy(c, dst, src, n);
#endif
#ifdef KOI_METAL
  if (c->mt) return koim__memcpy(c, dst, src, n);
#endif
  pthread_mutex_lock(&c->lock);
  size_t doff = 0, soff = 0;
  koi__alloc *da = koi__lookup(c, dst, &doff), *sa = koi__lookup(c, src, &soff);
  if (c->lost && (da || sa)) {
    r = koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
    goto out;
  }
  if (da && (r = koi__check_range(da, doff, n, "koi_memcpy (destination)")) != KOI_SUCCESS) goto out;
  if (sa && (r = koi__check_range(sa, soff, n, "koi_memcpy (source)")) != KOI_SUCCESS) goto out;
  if ((da || sa) &&
      (r = koi__cmd_prep(c, da ? KOI__CMD_RECORD : KOI__CMD_SYNC, da ? "koi_memcpy" : "koi_memcpy (device to host)")) !=
          KOI_SUCCESS)
    goto out;
  /* Wrapped memory is copied by the host once the GPU is done with it,
   * unless the program's encoder is current (its work can't be waited for). */
  int direct = !c->host && !(koi__cmd.program && koi__cmd.ctx == c) && (!da || da->wrapped) && (!sa || sa->wrapped) &&
               !(da && sa && doff % 4 == 0 && soff % 4 == 0 && n % 4 == 0); /* (aligned: the GPU copies) */
  if (direct && (da || sa)) {
    koi__cmd_submit(c);
    r = koi__queue_idle(c);
    if (r == KOI_SUCCESS) memmove(dst, src, n);
    if (r == KOI_SUCCESS && sa) r = koi__flush_errors(c); /* a synchronizing call */
    if (sa) {
      koi_result pr = koi__print_drain(c);
      if (r == KOI_SUCCESS) r = pr;
    }
  } else if ((!da && !sa) || c->host) { /* CPU contexts: device memory is host memory */
    memmove(dst, src, n);
    if (da && c->gl) da->gen = ++c->wgen;
  } else if (da && !sa) {
    r = koi__write_bytes(c, da->buf, doff, src, n);
  } else if (!da && sa) {
    r = c->memory == KOI__MEM_MAP && !sa->wrapped ? koi__read_mapped(c, sa->buf, soff, dst, n)
                                                  : koi__read_bytes(c, sa->buf, soff, dst, n);
    if (r == KOI_SUCCESS) r = koi__flush_errors(c); /* a synchronizing call */
    koi_result pr = koi__print_drain(c);
    if (r == KOI_SUCCESS) r = pr;
  } else if (doff % 4 == 0 && soff % 4 == 0 && n % 4 == 0) {
    koi__push_scope(c);
    WGPUCommandEncoder e = koi__cmd_encoder(c);
    wgpuCommandEncoderCopyBufferToBuffer(e, sa->buf, soff, da->buf, doff, n);
    koi__pop_scope_async(c);
    koi__cmd_done(c);
  } else { /* unaligned device to device: through the host, after a submit */
    if ((r = koi__cmd_prep(c, KOI__CMD_SYNC, "an unaligned device to device copy")) != KOI_SUCCESS) goto out;
    void *tmp = malloc(n);
    if (!tmp) {
      r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
      goto out;
    }
    r = koi__read_bytes(c, sa->buf, soff, tmp, n);
    if (r == KOI_SUCCESS) r = koi__write_bytes(c, da->buf, doff, tmp, n);
    free(tmp);
  }
out:
  pthread_mutex_unlock(&c->lock);
  return r;
}

koi_result koi_memset(void *dptr, int value, size_t n) {
  koi_result r = KOI_SUCCESS;
  if (!n) return KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
#ifdef KOI_VULKAN
  if (c->vk) return koiv__memset(c, dptr, value, n);
#endif
#ifdef KOI_METAL
  if (c->mt) return koim__memset(c, dptr, value, n);
#endif
  pthread_mutex_lock(&c->lock);
  size_t off;
  koi__alloc *a = koi__lookup(c, dptr, &off);
  if (!a) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_memset: %p is not a device pointer", dptr);
  else if (c->lost) r = koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if ((r = koi__cmd_prep(c, KOI__CMD_RECORD, "koi_memset")) != KOI_SUCCESS) {
  } else if ((r = koi__check_range(a, off, n, "koi_memset")) == KOI_SUCCESS) {
    if (c->host) {
      memset(dptr, value, n);
      a->gen = ++c->wgen;
    }
    else if (((value & 0xff) || off % 4 || n % 4) && a->wrapped && !(koi__cmd.program && koi__cmd.ctx == c)) {
      koi__cmd_submit(c); /* wrapped memory: set by the host once the GPU is done with it */
      if ((r = koi__queue_idle(c)) == KOI_SUCCESS) memset(dptr, value, n);
    } else if ((value & 0xff) == 0 && off % 4 == 0 && n % 4 == 0) {
      koi__push_scope(c);
      WGPUCommandEncoder e = koi__cmd_encoder(c);
      wgpuCommandEncoderClearBuffer(e, a->buf, off, n);
      koi__pop_scope_async(c);
      koi__cmd_done(c);
    } else {
      void *tmp = malloc(n);
      if (!tmp) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
      else {
        memset(tmp, value, n);
        r = koi__write_bytes(c, a->buf, off, tmp, n);
        free(tmp);
      }
    }
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* ------------------------------------------------------------- host access */
static koi_result koi__host_flags(unsigned flags, const char *what) {
  if (!flags || (flags & ~(unsigned)(KOI_HOST_READ | KOI_HOST_WRITE)))
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: flags must be KOI_HOST_READ, KOI_HOST_WRITE or both (got 0x%x)", what,
                   flags);
  return KOI_SUCCESS;
}

koi_result koi_host_acquire(const void *src, size_t len, unsigned flags, void *buf, size_t buf_len, void **out,
                            size_t *required) {
  koi_result r = KOI_SUCCESS;
  if (required) *required = 0;
  if (!out) return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_host_acquire: out is NULL");
  *out = NULL;
  if ((r = koi__host_flags(flags, "koi_host_acquire")) != KOI_SUCCESS) return r;
  koi_context *c = koi__current(&r);
  if (!c) return r;
#ifdef KOI_VULKAN
  if (c->vk) return koiv__host_acquire(c, src, len, buf, buf_len, out, required, flags);
#endif
#ifdef KOI_METAL
  if (c->mt) return koim__host_acquire(c, src, len, buf, buf_len, out, required, flags);
#endif
  pthread_mutex_lock(&c->lock);
  size_t off;
  koi__alloc *a = koi__lookup(c, src, &off);
  if (!a) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_host_acquire: %p is not a device pointer", src);
  else if ((r = koi__check_range(a, off, len, "koi_host_acquire")) != KOI_SUCCESS) {
  } else if (c->lost) r = koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if (c->host || a->wrapped) { /* in place */
    if (!c->host && (r = koi__cmd_prep(c, KOI__CMD_SYNC, "koi_host_acquire")) == KOI_SUCCESS) r = koi__queue_idle(c);
    if (r == KOI_SUCCESS) {
      a->acquired++;
      a->gen = ++c->wgen; /* (the program may write it) */
      *out = (void *)src;
    }
  } else {
    if (required) *required = len;
    if (!buf || buf_len < len)
      r = koi__fail(KOI_ERROR_BUFFER_TOO_SMALL, "koi_host_acquire: a copy is needed, and buf %s (%zu bytes needed)",
                  buf ? "is too small" : "is NULL", len);
  }
  pthread_mutex_unlock(&c->lock);
  if (r != KOI_SUCCESS || *out) return r;
  if ((flags & KOI_HOST_READ) && (r = koi_memcpy(buf, src, len)) != KOI_SUCCESS) return r;
  pthread_mutex_lock(&c->lock);
  if ((a = koi__lookup(c, src, &off))) a->acquired++;
  pthread_mutex_unlock(&c->lock);
  *out = buf;
  return KOI_SUCCESS;
}

koi_result koi_host_release(void *src, const void *out, size_t len, unsigned flags) {
  koi_result r = KOI_SUCCESS;
  if ((r = koi__host_flags(flags, "koi_host_release")) != KOI_SUCCESS) return r;
  koi_context *c = koi__current(&r);
  if (!c) return r;
#ifdef KOI_VULKAN
  if (c->vk) return koiv__host_release(c, src, out, len, flags);
#endif
#ifdef KOI_METAL
  if (c->mt) return koim__host_release(c, src, out, len, flags);
#endif
  pthread_mutex_lock(&c->lock);
  size_t off;
  koi__alloc *a = koi__lookup(c, src, &off);
  if (!a) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_host_release: %p is not a device pointer", src);
  else if ((r = koi__check_range(a, off, len, "koi_host_release")) != KOI_SUCCESS) {
  } else if (!a->acquired) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_host_release: %p is not acquired", src);
  else a->acquired--;
  pthread_mutex_unlock(&c->lock);
  if (r == KOI_SUCCESS && out != src && (flags & KOI_HOST_WRITE)) {
    if (!out) return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_host_release: out is NULL");
    r = koi_memcpy(src, out, len);
  }
  return r;
}

koi_result koiw_get_buffer(const void *ptr, WGPUBuffer *buffer, uint64_t *offset) {
  koi_result r = KOI_SUCCESS;
  if (!buffer || !offset) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_get_buffer: buffer and offset must not be NULL");
  *buffer = NULL;
  *offset = 0;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  if (c->host || c->vk || c->mt)
    return koi__fail(KOI_ERROR_UNSUPPORTED, "koiw_get_buffer: a %s context has no WebGPU buffers",
                     c->host ? "CPU" : c->vk ? "Vulkan" : "Metal");
  pthread_mutex_lock(&c->lock);
  size_t off;
  koi__alloc *a = koi__lookup(c, ptr, &off);
  if (a) {
    *buffer = a->buf;
    *offset = off;
  }
  pthread_mutex_unlock(&c->lock);
  if (!a) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_get_buffer: %p is not a device pointer", ptr);
  return KOI_SUCCESS;
}

/* ------------------------------------------------------------- runtime: launch
 * argument resolution, the module cache and kernel launches.
 *
 * Kernels and shaders share the binding model: one storage binding per
 * distinct allocation their pointers point into (an "alias pattern"), the
 * argument block (immediates or a uniform buffer) and one binding per
 * texture or sampler. A compiled module is cached per kernel for each
 * binding key: alias pattern, read-only bindings, handle binding types and
 * the argument block's form. */

static _Thread_local koi_dim3 koi__tls_groups;
static _Thread_local koi_result koi__tls_launch_result;

static _Thread_local unsigned koi__tls_launch_bk; /* koiw_launch, koiv_launch: the backend asked for */
void koi__set_launch(koi_dim3 groups) {
  koi__tls_groups = groups;
  koi__tls_launch_bk = 0;
}
void koi__set_launch_on(koi_dim3 groups, unsigned backend) {
  koi__tls_groups = groups;
  koi__tls_launch_bk = backend;
}
static unsigned koi__context_backend(const koi_context *c) {
  return c->gl ? KOI__BK_GLES20 : c->host ? KOI__BK_CPU : c->vk ? KOI__BK_VULKAN : c->mt ? KOI__BK_METAL : KOI__BK_WEBGPU;
}
static const char *koi__backend_name(unsigned bk) {
  return bk == KOI__BK_WEBGPU ? "WebGPU" : bk == KOI__BK_VULKAN ? "Vulkan" : bk == KOI__BK_METAL ? "Metal"
         : bk == KOI__BK_GLES20 ? "OpenGL ES 2.0" : bk == KOI__BK_CPU ? "CPU" : "?";
}
static const char *koi__backend_prefix(unsigned bk) {
  return bk == KOI__BK_WEBGPU ? "koiw" : bk == KOI__BK_METAL ? "koim" : bk == KOI__BK_GLES20 ? "koigles20" : "koiv";
}
/* The current context, if it is backend bk's (for the backend APIs). */
static koi_context *koi__current_on(unsigned bk, const char *what, koi_result *r) {
  koi_context *c = koi__current(r);
  if (c && koi__context_backend(c) != bk) {
    *r = koi__fail(KOI_ERROR_INVALID_VALUE, "%s needs a %s context (the current one is %s)", what,
                   koi__backend_name(bk), koi__backend_name(koi__context_backend(c)));
    return NULL;
  }
  return c;
}
#define KOI__BACKEND_MEMORY(pfx, bk)                                                                          \
  koi_result(pfx##_malloc)(koi_dptr(void) * dptr, size_t size) {                                              \
    koi_result r = KOI_SUCCESS;                                                                               \
    if (!koi__current_on(bk, #pfx "_malloc", &r)) return r;                                                   \
    return koi__malloc(dptr, size, 0, #pfx "_malloc");                                                        \
  }                                                                                                           \
  koi_result pfx##_free(koi_dptr(void) dptr) {                                                                \
    koi_result r = KOI_SUCCESS;                                                                               \
    return koi__current_on(bk, #pfx "_free", &r) ? koi_free(dptr) : r;                                        \
  }                                                                                                           \
  koi_result pfx##_memcpy(koi_dptr(void) dst, koi_dptr(const void) src, size_t n) {                           \
    koi_result r = KOI_SUCCESS;                                                                               \
    return koi__current_on(bk, #pfx "_memcpy", &r) ? koi_memcpy(dst, src, n) : r;                             \
  }                                                                                                           \
  koi_result pfx##_memcpy_async(koi_dptr(void) dst, koi_dptr(const void) src, size_t n, koi_event **out) {    \
    koi_result r = KOI_SUCCESS;                                                                               \
    return koi__current_on(bk, #pfx "_memcpy_async", &r) ? koi_memcpy_async(dst, src, n, out) : r;            \
  }                                                                                                           \
  koi_result pfx##_memset(koi_dptr(void) dptr, int value, size_t n) {                                         \
    koi_result r = KOI_SUCCESS;                                                                               \
    return koi__current_on(bk, #pfx "_memset", &r) ? koi_memset(dptr, value, n) : r;                          \
  }
KOI__BACKEND_MEMORY(koiw, KOI__BK_WEBGPU)
KOI__BACKEND_MEMORY(koiv, KOI__BK_VULKAN)
#ifdef KOI_METAL
KOI__BACKEND_MEMORY(koim, KOI__BK_METAL)
#endif
#ifdef KOI_GLES20
KOI__BACKEND_MEMORY(koigles20, KOI__BK_GLES20)
#endif
void koi__set_launch_result(koi_result r) { koi__tls_launch_result = r; }
koi_result koi__take_launch_result(void) {
  koi_result r = koi__tls_launch_result;
  koi__tls_launch_result = KOI_SUCCESS;
  return r;
}

/* ------------------------------------------------------------- arguments */
static WGPUShaderStage koi__stage_bit(const koi__kernel *k) {
  return k->stage == KOI__STAGE_VERTEX     ? WGPUShaderStage_Vertex
         : k->stage == KOI__STAGE_FRAGMENT ? WGPUShaderStage_Fragment
                                            : WGPUShaderStage_Compute;
}
static const char *koi__what(const koi__kernel *k) { return k->stage == KOI__STAGE_COMPUTE ? "kernel" : "shader"; }
/* The group of the stage's runtime-bound buffers and argument block; its
 * handles are in the next one. */
static unsigned koi__group_base(const koi__kernel *k) { return k->stage == KOI__STAGE_FRAGMENT ? 2 : 0; }

/* The view a texture parameter binds, and its binding's type (from the
 * parameter). A view of a koiw_texture is checked against the parameter and
 * replaced by a view of the shape the parameter needs; other views are
 * bound as they are. */
static koi_result koi__bind_texture(koi_context *c, const koi__kernel *k, const koi__param *p, WGPUTextureView v,
                                  koi__handle *h) {
  if (!v) return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: texture argument '%s' is NULL", koi__what(k), k->name, p->name);
  if (p->kind == KOI__PARAM_STORAGE_TEXTURE) {
    unsigned acc = p->flags & (KOI__P_READ | KOI__P_WRITE);
    h->type = acc == (KOI__P_READ | KOI__P_WRITE) ? WGPUStorageTextureAccess_ReadWrite
              : acc == KOI__P_READ                 ? WGPUStorageTextureAccess_ReadOnly
                                                    : WGPUStorageTextureAccess_WriteOnly;
  } else
    h->type = p->sample == KOI__S_DEPTH  ? WGPUTextureSampleType_Depth
              : p->sample == KOI__S_SINT ? WGPUTextureSampleType_Sint
              : p->sample == KOI__S_UINT ? WGPUTextureSampleType_Uint
              : p->flags & KOI__P_FILTERED ? WGPUTextureSampleType_Float
                                          : WGPUTextureSampleType_UnfilterableFloat;
  struct koi__texture *t = koi__registry_find(c, v);
  h->view = v;
  if (!t) return KOI_SUCCESS;
  const koi__format *f = koi__format_info(t->format);
  char kind = f ? f->kind : 'f';
  int ms = (p->flags & KOI__P_MULTISAMPLED) != 0;
  if (ms != (t->samples > 1))
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a %smultisampled texture", koi__what(k), k->name,
                   p->name, ms ? "" : "non-");
  WGPUTextureAspect aspect = WGPUTextureAspect_All;
  int single = 0;
  if (p->kind == KOI__PARAM_STORAGE_TEXTURE) {
    const koi__format *want = koi__format_by_name(p->format);
    if (want && want->format != t->format)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes %s textures, not %s", koi__what(k), k->name,
                     p->name, p->format, f ? f->name : "this format");
    single = 1;
  } else {
    switch (p->sample) {
    case KOI__S_DEPTH:
      if (kind != 'd' && kind != 'D')
        return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a depth texture", koi__what(k), k->name, p->name);
      aspect = WGPUTextureAspect_DepthOnly;
      break;
    case KOI__S_SINT:
      if (kind != 's')
        return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a signed integer texture", koi__what(k),
                       k->name, p->name);
      break;
    case KOI__S_UINT:
      if (kind == 'S' || kind == 'D') aspect = WGPUTextureAspect_StencilOnly;
      else if (kind != 'i')
        return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes an unsigned integer texture", koi__what(k),
                       k->name, p->name);
      break;
    default:
      if (kind == 's' || kind == 'i' || kind == 'S')
        return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a float texture", koi__what(k), k->name, p->name);
      if (kind == 'd' || kind == 'D') aspect = WGPUTextureAspect_DepthOnly;
      if ((p->flags & KOI__P_FILTERED) && (kind == 'd' || kind == 'D' || (kind == 'u' && !c->float32_filterable)))
        return koi__fail(KOI_ERROR_INVALID_VALUE,
                        "%s %s: parameter '%s' is sampled with a filtering sampler, but %s textures can't be filtered%s "
                        "(sample it with a koi_sampler_nonfiltering, or only load from it)",
                        koi__what(k), k->name, p->name, f ? f->name : "these",
                        kind == 'u' ? " without the float32-filterable feature" : "");
      break;
    }
  }
  h->view = koi__texture_view(c, t, (WGPUTextureViewDimension)p->dim, aspect, single);
  return h->view ? KOI_SUCCESS : KOI_ERROR_VALIDATION;
}

/* KOI_VALIDATE=1: binds one texture or sampler argument on its own and
 * waits for WebGPU's verdict, so that a view or sampler that doesn't fit
 * its parameter is reported with the parameter's name. Caller holds the
 * lock. */
static koi_result koi__validate_handle(koi_context *c, const koi__kernel *k, const koi__param *p, const koi__handle *h) {
  WGPUBindGroupLayoutEntry le = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
  le.binding = 0;
  le.visibility = koi__stage_bit(k);
  WGPUBindGroupEntry be = WGPU_BIND_GROUP_ENTRY_INIT;
  be.binding = 0;
  if (p->kind == KOI__PARAM_SAMPLER) {
    le.sampler.type = (WGPUSamplerBindingType)h->type;
    be.sampler = h->sampler;
  } else if (p->kind == KOI__PARAM_TEXTURE) {
    le.texture.sampleType = (WGPUTextureSampleType)h->type;
    le.texture.viewDimension = (WGPUTextureViewDimension)p->dim;
    le.texture.multisampled = (p->flags & KOI__P_MULTISAMPLED) != 0;
    be.textureView = h->view;
  } else {
    const koi__format *f = koi__format_by_name(p->format);
    le.storageTexture.access = (WGPUStorageTextureAccess)h->type;
    le.storageTexture.format = f ? f->format : WGPUTextureFormat_Undefined;
    le.storageTexture.viewDimension = (WGPUTextureViewDimension)p->dim;
    be.textureView = h->view;
  }
  WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  ld.entryCount = 1;
  ld.entries = &le;
  char what[256];
  snprintf(what, sizeof what, "%s %s: %s argument '%s'", koi__what(k), k->name,
           p->kind == KOI__PARAM_SAMPLER ? "sampler" : "texture", p->name);
  koi__push_scope(c);
  WGPUBindGroupLayout l = wgpuDeviceCreateBindGroupLayout(c->device, &ld);
  WGPUBindGroupDescriptor bd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  bd.layout = l;
  bd.entryCount = 1;
  bd.entries = &be;
  WGPUBindGroup g = wgpuDeviceCreateBindGroup(c->device, &bd);
  koi_result r = koi__pop_scope_now(c, KOI_ERROR_VALIDATION, what);
  if (g) wgpuBindGroupRelease(g);
  if (l) wgpuBindGroupLayoutRelease(l);
  return r;
}

koi_result koi__resolve_stage(koi_context *c, const koi__kernel *k, void *const *ptrs, const void *args_in,
                             void *const *handles, int allow_imm, koi__bound_stage *s, unsigned char *args) {
  memset(s, 0, offsetof(koi__bound_stage, key));
  s->key[0] = 0;
  s->k = k;
  s->args = args;
  if (k->args_size) memcpy(args, args_in, k->args_size);
  int graphics = k->stage != KOI__STAGE_COMPUTE;
  size_t keylen = 0;
  unsigned nbuf = 0, np = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    const koi__param *p = &k->params[i];
    if (p->kind == KOI__PARAM_VERTEX || p->kind == KOI__PARAM_INSTANCE) {
      size_t off;
      koi__alloc *a = koi__lookup(c, ptrs[np], &off);
      if (!a)
        return koi__fail(KOI_ERROR_INVALID_VALUE, "shader %s: vertex attribute argument '%s' (%p) is not a device pointer",
                       k->name, p->name, ptrs[np]);
      if (off % 4)
        return koi__fail(KOI_ERROR_INVALID_VALUE, "shader %s: vertex attribute argument '%s' is not 4-byte aligned",
                       k->name, p->name);
      if (p->offset >= KOI__MAX_VERTEX_BUFFERS)
        return koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "shader %s has more than %d vertex attribute parameters", k->name,
                       KOI__MAX_VERTEX_BUFFERS);
      s->vb[p->offset].buf = a->buf;
      s->vb[p->offset].off = off;
      s->vb[p->offset].size = a->size - off;
      if (p->offset + 1 > s->nvb) s->nvb = p->offset + 1;
      ++np;
      continue;
    }
    if (p->kind != KOI__PARAM_BUFFER) continue;
    if (p->flags & KOI__P_EXPLICIT) { /* its own binding, from the pointer to the end of the allocation */
      size_t off;
      koi__alloc *a = koi__lookup(c, ptrs[np], &off);
      uint32_t align = c->host ? 256 : c->limits.minStorageBufferOffsetAlignment; /* the same on CPU contexts */
      if (!a)
        return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: argument '%s' (%p) is not a device pointer", koi__what(k),
                        k->name, p->name, ptrs[np]);
      if (off % align)
        return koi__fail(KOI_ERROR_INVALID_VALUE,
                        "%s %s: argument '%s' has koiw_binding, so it must be %u-byte aligned in its allocation (it is "
                        "at byte %zu)", koi__what(k), k->name, p->name, align, off);
      if (off % p->size || off >= a->size)
        return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: argument '%s' is %s", koi__what(k), k->name, p->name,
                        off >= a->size ? "at the end of its allocation" : "not aligned to its element type");
      if (a->size - off > c->limits.maxStorageBufferBindingSize)
        return koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "%s %s: argument '%s' binds %zu bytes; the device can bind at most %llu",
                        koi__what(k), k->name, p->name, a->size - off,
                        (unsigned long long)c->limits.maxStorageBufferBindingSize);
      s->xb[s->nxb].p = p;
      s->xb[s->nxb].buf = a->buf;
      s->xb[s->nxb].off = off;
      s->xb[s->nxb].size = a->size - off;
      ++s->nxb;
      ++np;
      continue;
    }
    if (nbuf >= KOI__MAX_BINDINGS)
      return koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "%s %s has more than %d pointer parameters", koi__what(k), k->name,
                     KOI__MAX_BINDINGS);
    size_t off;
    koi__alloc *a = koi__lookup(c, ptrs[np], &off);
    if (!a)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: argument '%s' (%p) is not a device pointer", koi__what(k), k->name,
                     p->name, ptrs[np]);
    if (off % p->size)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: argument '%s' is not aligned to its %u-byte element type", koi__what(k),
                     k->name, p->name, p->size);
    if (c->validate && a->acquired)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: argument '%s' points into memory acquired with koi_host_acquire and "
                                              "not released (a race)", koi__what(k), k->name, p->name);
    unsigned j = 0;
    while (j < s->nbind && s->bound[j] != a) ++j;
    if (j == s->nbind) {
      if (a->size > c->limits.maxStorageBufferBindingSize)
        return koi__fail(KOI_ERROR_LIMIT_EXCEEDED,
                       "%s %s: argument '%s' points into a %zu-byte allocation; the device can bind at most %llu bytes",
                       koi__what(k), k->name, p->name, a->size, (unsigned long long)c->limits.maxStorageBufferBindingSize);
      s->bound[j] = a;
      s->elem_of[j] = p->wgsl_type;
      s->readonly[j] = graphics; /* cleared below by a pointer to non-const */
      ++s->nbind;
    } else if (strcmp(s->elem_of[j], p->wgsl_type)) {
      return koi__fail(KOI_ERROR_INVALID_VALUE,
                     "%s %s: argument '%s' points into the same allocation as another argument with a different "
                     "element type (%s vs %s)",
                     koi__what(k), k->name, p->name, p->wgsl_type, s->elem_of[j]);
    }
    if (!(p->flags & KOI__P_CONST)) s->readonly[j] = 0;
    s->binding_of[nbuf] = j;
    uint32_t eoff = (uint32_t)(off / p->size);
    memcpy(args + p->offset, &eoff, 4);
    if (p->flags & KOI__P_ARENA) { /* the allocation's start address, to convert stored pointers */
      uint64_t base = (uint64_t)a->addr;
      uint32_t w[2] = {(uint32_t)base, (uint32_t)(base >> 32)};
      memcpy(args + p->offset + 4, w, 8);
    }
    ++nbuf;
    ++np;
  }
  if (s->nbind + s->nxb > c->limits.maxStorageBuffersPerShaderStage)
    return koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "%s %s uses %u distinct buffers; the device allows %u per %s", koi__what(k),
                   k->name, s->nbind + s->nxb, c->limits.maxStorageBuffersPerShaderStage, k->stage ? "stage" : "kernel");
  for (unsigned b = 0; b < nbuf; ++b)
    keylen += snprintf(s->key + keylen, sizeof s->key - keylen, "%s%u%s", b ? "," : "", s->binding_of[b],
                       s->readonly[s->binding_of[b]] ? "r" : "");
  if (!nbuf) keylen = snprintf(s->key, sizeof s->key, "none");

  /* Handles. */
  unsigned nh = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    const koi__param *p = &k->params[i];
    if (p->kind != KOI__PARAM_TEXTURE && p->kind != KOI__PARAM_STORAGE_TEXTURE && p->kind != KOI__PARAM_SAMPLER)
      continue;
    koi__handle *h = &s->h[p->offset];
    if (p->kind == KOI__PARAM_SAMPLER) {
      WGPUSampler sm = handles[nh];
      if (!sm) return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: sampler argument '%s' is NULL", koi__what(k), k->name, p->name);
      h->sampler = sm;
      h->type = p->flags & KOI__P_COMPARISON      ? WGPUSamplerBindingType_Comparison
                : p->flags & KOI__P_NONFILTERING ? WGPUSamplerBindingType_NonFiltering
                                                 : WGPUSamplerBindingType_Filtering;
    } else {
      koi_result r = koi__bind_texture(c, k, p, handles[nh], h);
      if (r != KOI_SUCCESS) return r;
    }
    if (c->validate) {
      koi_result r = koi__validate_handle(c, k, p, h);
      if (r != KOI_SUCCESS) return r;
    }
    if (p->offset + 1 > s->nh) s->nh = p->offset + 1;
    keylen += snprintf(s->key + keylen, sizeof s->key - keylen, "%s%u", nh ? "," : "|", h->type);
    ++nh;
  }
  /* Argument block: immediates when supported and it fits, else a uniform
   * buffer. A struct or array passed by value needs the uniform buffer to
   * have storage layout; without uniform_buffer_standard_layout (Firefox)
   * the block goes in a read-only storage buffer instead. Each needs its
   * own module. */
  s->imm = allow_imm && k->args_decl[0] && c->immediates && k->args_size <= c->limits.maxImmediateSize &&
           !(k->flags & KOI__NO_IMMEDIATES);
  s->args_storage = !s->imm && (k->flags & KOI__UNIFORM_STD) && !c->std_uniform;
  if (keylen + 3 < sizeof s->key) strcat(s->key, s->imm ? ".i" : s->args_storage ? ".s" : ".u");
  return KOI_SUCCESS;
}

/* ------------------------------------------------------------- module cache */
typedef struct koi__kstate {
  struct koi__kstate *next_state; /* list of all kernel states, for cleanup */
  koi__compiled *modules;
} koi__kstate;

static pthread_mutex_t koi__module_lock = PTHREAD_MUTEX_INITIALIZER;
static koi__kstate *koi__states;

void koi__release_pipelines(koi_context *c) {
  pthread_mutex_lock(&koi__module_lock);
  for (koi__kstate *s = koi__states; s; s = s->next_state) {
    koi__compiled **pp = &s->modules;
    while (*pp) {
      koi__compiled *m = *pp;
      if (m->ctx != c) {
        pp = &m->next;
        continue;
      }
      *pp = m->next;
      if (m->pipe) wgpuComputePipelineRelease(m->pipe);
      if (m->mod) wgpuShaderModuleRelease(m->mod);
      for (int i = 0; i < 4; ++i)
        if (m->bgl[i]) wgpuBindGroupLayoutRelease(m->bgl[i]);
      free(m);
    }
  }
  pthread_mutex_unlock(&koi__module_lock);
}

void koi__dump_wgsl(const koi__kernel *k, const char *key, const char *wgsl) {
  const char *dir = getenv("KOI_DUMP_WGSL");
  if (!dir || !*dir) return;
  char path[1024];
  snprintf(path, sizeof path, "%s/%s.%s.wgsl", dir, k->name, key);
  for (char *q = path + strlen(dir) + 1; *q; ++q)
    if (*q == ',' || *q == '|') *q = '_';
    else if (*q == '.' && strcmp(q, ".wgsl")) *q = '-';
  FILE *f = fopen(path, "w");
  if (!f) return;
  fputs(wgsl, f);
  fclose(f);
}

static void koi__release_module(koi__compiled *m) {
  if (m->pipe) wgpuComputePipelineRelease(m->pipe);
  if (m->mod) wgpuShaderModuleRelease(m->mod);
  for (int i = 0; i < 4; ++i)
    if (m->bgl[i]) wgpuBindGroupLayoutRelease(m->bgl[i]);
  free(m);
}

/* Appends the compiler's error messages to the error string. Some
 * implementations (Firefox) leave them out of the validation error. */
static void koi__on_compilation_info(WGPUCompilationInfoRequestStatus status, const WGPUCompilationInfo *info,
                                void *ud1, void *ud2) {
  (void)ud2;
  if (status != WGPUCompilationInfoRequestStatus_Success || !info) return;
  char *buf = ud1;
  size_t len = strlen(buf);
  for (size_t i = 0; i < info->messageCount && len + 1 < 1024; ++i) {
    const WGPUCompilationMessage *msg = &info->messages[i];
    if (msg->type != WGPUCompilationMessageType_Error || !msg->message.data) continue;
    char text[512];
    snprintf(text, sizeof text, "%.*s",
             (int)(msg->message.length == WGPU_STRLEN ? strlen(msg->message.data) : msg->message.length),
             msg->message.data);
    if (strstr(koi_get_error_string(), text)) continue; /* already in the validation error */
    len += snprintf(buf + len, 1024 - len, "\n  line %llu: %s", (unsigned long long)msg->lineNum, text);
    if (len >= 1024) len = 1023;
  }
}

static void koi__add_compilation_info(koi_context *c, WGPUShaderModule mod) {
  if (!mod) return;
  char buf[1024] = "";
  WGPUCompilationInfoCallbackInfo ci = WGPU_COMPILATION_INFO_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = koi__on_compilation_info;
  ci.userdata1 = buf;
  koi__wait(c, wgpuShaderModuleGetCompilationInfo(mod, ci));
  if (buf[0]) {
    char err[2048];
    snprintf(err, sizeof err, "%s%s", koi_get_error_string(), buf);
    koi__fail(KOI_ERROR_INVALID_KERNEL, "%s", err);
  }
}

/* Finds or creates the module (and for kernels the pipeline). Caller holds
 * the context lock. */
koi__compiled *koi__get_module(koi_context *c, koi__bound_stage *s, koi_result *r) {
  const koi__kernel *k = s->k;
  pthread_mutex_lock(&koi__module_lock);
  koi__kstate *st = *k->state;
  if (!st) {
    st = calloc(1, sizeof *st);
    if (!st) {
      pthread_mutex_unlock(&koi__module_lock);
      *r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
      return NULL;
    }
    st->next_state = koi__states;
    koi__states = st;
    *k->state = st;
  }
  for (koi__compiled *m = st->modules; m; m = m->next)
    if (m->ctx == c && !strcmp(m->key, s->key)) {
      pthread_mutex_unlock(&koi__module_lock);
      return m;
    }
  pthread_mutex_unlock(&koi__module_lock);

  unsigned flags;
  if (koi__kernel_flags(k, &flags)) {
    *r = KOI_ERROR_INVALID_KERNEL;
    return NULL;
  }
  if ((*r = koi__check_flags(c, k, flags)) != KOI_SUCCESS) return NULL;
  if ((flags & KOI__PRINT) && s->nbind + 1 > c->limits.maxStorageBuffersPerShaderStage) {
    *r = koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "%s %s uses %u distinct buffers and printf's; the device allows %u per %s",
                  koi__what(k), k->name, s->nbind, c->limits.maxStorageBuffersPerShaderStage,
                  k->stage ? "stage" : "kernel");
    return NULL;
  }
  char *wgsl = koi__link_module(s);
  if (!wgsl) {
    *r = KOI_ERROR_INVALID_KERNEL;
    return NULL;
  }
  koi__dump_wgsl(k, s->key, wgsl);
  koi__compiled *m = calloc(1, sizeof *m);
  if (!m) {
    free(wgsl);
    *r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  m->ctx = c;
  m->print = (flags & KOI__PRINT) != 0;
  snprintf(m->key, sizeof m->key, "%s", s->key);

  /* Explicit layouts, by group: every buffer binding plus the argument
   * block, whether or not the body uses them; every handle; and the
   * parameters with koiw_binding at their own group and binding. */
  WGPUShaderStage vis = koi__stage_bit(k);
  WGPUBindGroupLayoutEntry *e = malloc((KOI__MAX_BINDINGS + KOI__MAX_HANDLES + 2) * sizeof *e);
  if (!e) {
    free(wgsl);
    free(m);
    *r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  unsigned base = koi__group_base(k);
  koi__push_scope(c);
  for (unsigned g = 0; g < 4; ++g) {
    unsigned ne = 0;
    if (g == base) {
      for (unsigned j = 0; j < s->nbind; ++j) {
        WGPUBindGroupLayoutEntry x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        x.binding = j;
        x.visibility = vis;
        x.buffer.type = s->readonly[j] ? WGPUBufferBindingType_ReadOnlyStorage : WGPUBufferBindingType_Storage;
        e[ne++] = x;
      }
      if (k->args_decl[0] && !s->imm) {
        WGPUBindGroupLayoutEntry x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        x.binding = s->nbind;
        x.visibility = vis;
        x.buffer.type = s->args_storage ? WGPUBufferBindingType_ReadOnlyStorage : WGPUBufferBindingType_Uniform;
        e[ne++] = x;
      }
      if (m->print) {
        WGPUBindGroupLayoutEntry x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        x.binding = KOI__PRINT_BINDING;
        x.visibility = vis;
        x.buffer.type = WGPUBufferBindingType_Storage;
        e[ne++] = x;
      }
    }
    for (unsigned i = 0; i < k->nparams; ++i) {
      const koi__param *p = &k->params[i];
      int x_ = (p->flags & KOI__P_EXPLICIT) != 0;
      if (x_ ? p->group != g : g != base + 1) continue;
      WGPUBindGroupLayoutEntry x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
      x.binding = x_ ? p->binding : p->offset;
      x.visibility = vis;
      int handle = p->kind == KOI__PARAM_TEXTURE || p->kind == KOI__PARAM_STORAGE_TEXTURE || p->kind == KOI__PARAM_SAMPLER;
      const koi__handle *h = handle ? &s->h[p->offset] : NULL;
      if (p->kind == KOI__PARAM_SAMPLER) {
        x.sampler.type = (WGPUSamplerBindingType)h->type;
      } else if (p->kind == KOI__PARAM_TEXTURE) {
        x.texture.sampleType = (WGPUTextureSampleType)h->type;
        x.texture.viewDimension = (WGPUTextureViewDimension)p->dim;
        x.texture.multisampled = (p->flags & KOI__P_MULTISAMPLED) != 0;
      } else if (p->kind == KOI__PARAM_STORAGE_TEXTURE) {
        const koi__format *f = koi__format_by_name(p->format);
        x.storageTexture.access = (WGPUStorageTextureAccess)h->type;
        x.storageTexture.format = f ? f->format : WGPUTextureFormat_Undefined;
        x.storageTexture.viewDimension = (WGPUTextureViewDimension)p->dim;
      } else if (x_ && p->kind == KOI__PARAM_BUFFER) {
        x.buffer.type = (p->flags & KOI__P_CONST) || k->stage == KOI__STAGE_VERTEX ? WGPUBufferBindingType_ReadOnlyStorage
                                                                                 : WGPUBufferBindingType_Storage;
      } else if (x_ && p->kind == KOI__PARAM_SCALAR) {
        x.buffer.type = WGPUBufferBindingType_Uniform;
      } else continue;
      e[ne++] = x;
    }
    if (ne || (g == 0 && k->stage == KOI__STAGE_COMPUTE)) {
      WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
      ld.entryCount = ne;
      ld.entries = e;
      m->bgl[g] = wgpuDeviceCreateBindGroupLayout(c->device, &ld);
      m->ngroups = g + 1;
    }
  }
  free(e);
  WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
  src.code = KOI__SV(wgsl);
  WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  md.nextInChain = &src.chain;
  md.label = KOI__SV(k->name);
  m->mod = wgpuDeviceCreateShaderModule(c->device, &md);
  if (k->stage == KOI__STAGE_COMPUTE) {
    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    WGPUBindGroupLayout bgl[4];
    koi__ensure_empty(c);
    for (unsigned g = 0; g < m->ngroups; ++g) bgl[g] = m->bgl[g] ? m->bgl[g] : c->empty_bgl;
    pld.bindGroupLayoutCount = m->ngroups;
    pld.bindGroupLayouts = bgl;
    if (s->imm) pld.immediateSize = k->args_size;
    WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(c->device, &pld);
    WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    pd.label = KOI__SV(k->name);
    pd.layout = pl;
    pd.compute.module = m->mod;
    pd.compute.entryPoint = KOI__SV("koi_main");
    m->pipe = wgpuDeviceCreateComputePipeline(c->device, &pd);
    wgpuPipelineLayoutRelease(pl);
  }
  char msg[256];
  snprintf(msg, sizeof msg, "%s %s (%s): WGSL module rejected", koi__what(k), k->name, k->source);
  *r = koi__pop_scope_now(c, KOI_ERROR_INVALID_KERNEL, msg);
  if (*r == KOI_ERROR_INVALID_KERNEL) koi__add_compilation_info(c, m->mod);
  if (k->stage == KOI__STAGE_COMPUTE) {
    wgpuShaderModuleRelease(m->mod);
    m->mod = NULL;
  }
  free(wgsl);
  if (*r != KOI_SUCCESS) {
    koi__release_module(m);
    return NULL;
  }
  pthread_mutex_lock(&koi__module_lock);
  m->next = st->modules;
  st->modules = m;
  pthread_mutex_unlock(&koi__module_lock);
  return m;
}

static WGPUBuffer koi__uniform(koi_context *c, koi__bound_stage *s, const void *data, size_t size, int storage) {
  WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
  bd.size = (size + 15) / 16 * 16;
  bd.usage = (storage ? WGPUBufferUsage_Storage : WGPUBufferUsage_Uniform) | WGPUBufferUsage_CopyDst;
  WGPUBuffer b = wgpuDeviceCreateBuffer(c->device, &bd);
  wgpuQueueWriteBuffer(c->queue, b, 0, data, (size + 3) / 4 * 4);
  s->ub[s->nub++] = b;
  return b;
}

void koi__make_groups(koi_context *c, koi__bound_stage *s, koi__compiled *m, WGPUBindGroup out[4]) {
  const koi__kernel *k = s->k;
  WGPUBindGroupEntry e[KOI__MAX_BINDINGS + KOI__MAX_HANDLES + 2];
  unsigned base = koi__group_base(k);
  s->nub = 0;
  for (unsigned g = 0; g < 4; ++g) {
    unsigned ne = 0;
    out[g] = NULL;
    if (!m->bgl[g]) continue;
    if (g == base) {
      for (unsigned j = 0; j < s->nbind; ++j) {
        WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT;
        x.binding = j;
        x.buffer = s->bound[j]->buf;
        x.size = WGPU_WHOLE_SIZE;
        e[ne++] = x;
      }
      if (k->args_decl[0] && !s->imm) {
        WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT;
        x.binding = s->nbind;
        x.buffer = koi__uniform(c, s, s->args, k->args_size, s->args_storage);
        x.size = WGPU_WHOLE_SIZE;
        e[ne++] = x;
      }
      if (m->print) {
        WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT;
        x.binding = KOI__PRINT_BINDING;
        x.buffer = koi__print_buffer(c);
        x.size = WGPU_WHOLE_SIZE;
        e[ne++] = x;
        c->print_dirty = 1;
      }
    }
    unsigned xb = 0;
    for (unsigned i = 0; i < k->nparams; ++i) {
      const koi__param *p = &k->params[i];
      int x_ = (p->flags & KOI__P_EXPLICIT) != 0;
      int handle = p->kind == KOI__PARAM_TEXTURE || p->kind == KOI__PARAM_STORAGE_TEXTURE || p->kind == KOI__PARAM_SAMPLER;
      if (x_ && p->kind == KOI__PARAM_BUFFER) ++xb;
      if (x_ ? p->group != g : (g != base + 1 || !handle)) continue;
      WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT;
      x.binding = x_ ? p->binding : p->offset;
      if (handle) {
        if (s->h[p->offset].sampler) x.sampler = s->h[p->offset].sampler;
        else x.textureView = s->h[p->offset].view;
      } else if (p->kind == KOI__PARAM_BUFFER) {
        x.buffer = s->xb[xb - 1].buf;
        x.offset = s->xb[xb - 1].off;
        x.size = s->xb[xb - 1].size;
      } else if (p->kind == KOI__PARAM_SCALAR) {
        x.buffer = koi__uniform(c, s, s->args + p->offset, p->size, 0);
        x.size = WGPU_WHOLE_SIZE;
      } else continue;
      e[ne++] = x;
    }
    WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    bgd.layout = m->bgl[g];
    bgd.entryCount = ne;
    bgd.entries = e;
    out[g] = wgpuDeviceCreateBindGroup(c->device, &bgd);
  }
}

void koi__release_groups(koi__bound_stage *s, WGPUBindGroup bg[4]) {
  for (int g = 0; g < 4; ++g)
    if (bg[g]) wgpuBindGroupRelease(bg[g]);
  for (unsigned i = 0; i < s->nub; ++i) wgpuBufferRelease(s->ub[i]);
  s->nub = 0;
}

/* ------------------------------------------------------------- launch */
static koi_result koi__launch_kernel(koi_context *c, const koi__kernel *k, void *const *ptrs, const void *args_in,
                          void *const *handles, const void *frame) {
  koi_dim3 g = koi__tls_groups;
#ifdef KOI_VULKAN
  if (c->vk) return koiv__launch(c, k, ptrs, args_in, handles, g);
#endif
#ifdef KOI_METAL
  if (c->mt) return koim__launch(c, k, ptrs, args_in, handles, g);
#endif
  if (!c->host && !(k->backends & KOI__BK_WEBGPU))
    return koi__fail(KOI_ERROR_UNSUPPORTED, "%s %s was not compiled for WebGPU (see koicc --koi-backends)",
                     koi__what(k), k->name);
  if (c->lost) return koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  if (c->assert_failed) return koi__fail(KOI_ERROR_DEVICE_ASSERT, "%s (koi_get_last_error clears it)", c->assert_msg);
  if (k->stage != KOI__STAGE_COMPUTE)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s is a shader; draw it with koiw_draw", k->name);
  koi_result cr = koi__cmd_prep(c, KOI__CMD_RECORD, "kernel launch");
  if (cr != KOI_SUCCESS) return cr;
  unsigned maxg = c->limits.maxComputeWorkgroupsPerDimension;
  if (g.x > maxg || g.y > maxg || g.z > maxg)
    return koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "kernel %s: grid (%u, %u, %u) exceeds the device limit of %u workgroups per dimension",
                   k->name, g.x, g.y, g.z, maxg);
  if (c->host && !k->host) return koi__host_launch(c, k, frame, g); /* reports why */
  koi__bound_stage *s = malloc(sizeof *s);
  unsigned char *args = malloc(k->args_size ? k->args_size : 1);
  koi_result r = s && args ? KOI_SUCCESS : koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  if (r == KOI_SUCCESS) r = koi__resolve_stage(c, k, ptrs, args_in, handles, 1, s, args);
  if (c->host) { /* the arguments are checked as for a GPU; the kernel runs now */
    if (r == KOI_SUCCESS && c->gl) { /* OpenGL ES 2.0: the memory it may write is uploaded again */
      unsigned np = 0;
      for (unsigned i = 0; i < k->nparams; ++i) {
        const koi__param *q = &k->params[i];
        if (q->kind != KOI__PARAM_BUFFER) continue;
        size_t off;
        koi__alloc *a = (q->flags & KOI__P_CONST) ? NULL : koi__lookup(c, ptrs[np], &off);
        if (a) a->gen = ++c->wgen;
        ++np;
      }
    }
    free(s);
    free(args);
    return r == KOI_SUCCESS ? koi__host_launch(c, k, frame, g) : r;
  }
  koi__compiled *m = NULL;
  if (r == KOI_SUCCESS) m = koi__get_module(c, s, &r);
  if (m && g.x && g.y && g.z) { /* an empty grid does nothing */
    koi__push_scope(c);
    WGPUBindGroup bg[4];
    koi__make_groups(c, s, m, bg);
    /* In Koi's pending encoder consecutive launches share one
     * compute pass; in the program's each launch has its own. */
    int keep = !koi__cmd.program;
    WGPUComputePassEncoder pass = koi__cmd.cpass; /* NULL in the program's encoder */
    if (!pass || koi__cmd.ctx != c) {
      pass = wgpuCommandEncoderBeginComputePass(koi__cmd_encoder(c), NULL);
      if (keep) koi__cmd.cpass = pass;
    }
    wgpuComputePassEncoderSetPipeline(pass, m->pipe);
    for (unsigned g = 0; g < m->ngroups; ++g)
      wgpuComputePassEncoderSetBindGroup(pass, g, bg[g] ? bg[g] : c->empty_bg, 0, NULL);
    if (s->imm) wgpuComputePassEncoderSetImmediates(pass, 0, args, k->args_size);
    wgpuComputePassEncoderDispatchWorkgroups(pass, g.x, g.y, g.z);
    if (!keep) {
      wgpuComputePassEncoderEnd(pass);
      wgpuComputePassEncoderRelease(pass);
    }
    koi__release_groups(s, bg);
    koi__pop_scope_async(c);
    koi__cmd_done(c);
  }
  free(s);
  free(args);
  return r;
}

void koi__launch(const koi__kernel *k, void *const *ptrs, const void *args, void *const *handles, const void *frame) {
  if (koi__in_draw(k)) return;
  koi_result r = KOI_SUCCESS;
  unsigned bk = koi__tls_launch_bk;
  koi__tls_launch_bk = 0;
  koi_context *c = bk ? koi__current_on(bk, bk == KOI__BK_WEBGPU ? "koiw_launch" : "koiv_launch", &r) : koi__current(&r);
  if (c && bk && !(k->backends & bk)) {
    r = koi__fail(KOI_ERROR_UNSUPPORTED, "kernel %s isn't %s code (declare it __%s_compute__ or __compute__)", k->name,
                  koi__backend_name(bk), koi__backend_prefix(bk));
    c = NULL;
  }
  if (c) {
    pthread_mutex_lock(&c->lock);
    r = koi__launch_kernel(c, k, ptrs, args, handles, frame);
    pthread_mutex_unlock(&c->lock);
  }
  koi__tls_launch_result = r;
}

/* ------------------------------------------------------------- runtime: event
 * events and asynchronous device-to-host copies. */

struct koi_event {
  koi_context *ctx;
  WGPUFuture future;
  int done;      /* the future's callback has run */
  int finished;  /* results delivered; `result` is final */
  koi_result result;
  /* asynchronous device-to-host copy */
  WGPUBuffer staging;
  uint64_t skip;
  void *dst;
  size_t n;
  WGPUMapAsyncStatus map_status;
  uint64_t vk_value;      /* Vulkan: the submission it waits for */
  struct koiv__event *vk; /* Vulkan: an asynchronous device-to-host copy */
  void *mt;               /* Metal: the id<MTLCommandBuffer> it waits for (retained) */
  const void *mt_src;     /* Metal: an asynchronous device-to-host copy's source */
};

static void koi__on_work_done(WGPUQueueWorkDoneStatus s, WGPUStringView m, void *u1, void *u2) {
  ((koi_event *)u1)->done = 1;
  (void)s; (void)m; (void)u2;
}
static void koi__on_mapped(WGPUMapAsyncStatus s, WGPUStringView m, void *u1, void *u2) {
  koi_event *e = u1;
  e->map_status = s;
  e->done = 1;
  (void)m; (void)u2;
}

static koi_result koi__new_event(koi_context *c, koi_event **out, koi_event **e) {
  if (!out) return koi__fail(KOI_ERROR_INVALID_VALUE, "event pointer is NULL");
  *out = NULL;
  *e = calloc(1, sizeof **e);
  if (!*e) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  (*e)->ctx = c;
  return KOI_SUCCESS;
}

/* Records a work-done event. Caller holds the lock. */
static void koi__record(koi_context *c, koi_event *e) {
  if (c->host) { /* CPU contexts finish all work before returning */
    e->done = 1;
    return;
  }
  WGPUQueueWorkDoneCallbackInfo ci = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = koi__on_work_done;
  ci.userdata1 = e;
  e->future = wgpuQueueOnSubmittedWorkDone(c->queue, ci);
}

koi_result koi_event_record(koi_event **out) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  koi_event *e;
  if ((r = koi__new_event(c, out, &e)) != KOI_SUCCESS) return r;
#ifdef KOI_VULKAN
  if (c->vk) {
    if ((r = koiv__event_record(c, e)) != KOI_SUCCESS) {
      free(e);
      return r;
    }
    *out = e;
    return KOI_SUCCESS;
  }
#endif
#ifdef KOI_METAL
  if (c->mt) {
    if ((r = koim__event_record(c, e)) != KOI_SUCCESS) {
      free(e);
      return r;
    }
    *out = e;
    return KOI_SUCCESS;
  }
#endif
  pthread_mutex_lock(&c->lock);
  r = koi__cmd_prep(c, KOI__CMD_SYNC, "koi_event_record");
  if (r == KOI_SUCCESS) koi__record(c, e);
  pthread_mutex_unlock(&c->lock);
  if (r != KOI_SUCCESS) {
    free(e);
    *out = NULL;
    return r;
  }
  *out = e;
  return KOI_SUCCESS;
}

koi_result koi_memcpy_async(void *dst, const void *src, size_t n, koi_event **out) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  if (!dst || !src) return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_memcpy_async: NULL pointer");
  koi_event *e;
  if ((r = koi__new_event(c, out, &e)) != KOI_SUCCESS) return r;
#ifdef KOI_VULKAN
  if (c->vk) {
    if ((r = koiv__memcpy_async(c, dst, src, n, e)) != KOI_SUCCESS) {
      free(e);
      return r;
    }
    *out = e;
    return KOI_SUCCESS;
  }
#endif
#ifdef KOI_METAL
  if (c->mt) {
    if ((r = koim__memcpy_async(c, dst, src, n, e)) != KOI_SUCCESS) {
      free(e);
      return r;
    }
    *out = e;
    return KOI_SUCCESS;
  }
#endif
  pthread_mutex_lock(&c->lock);
  size_t soff, doff;
  koi__alloc *sa = koi__lookup(c, src, &soff), *da = koi__lookup(c, dst, &doff);
  /* The event needs the copy submitted. */
  r = koi__cmd_prep(c, KOI__CMD_SYNC, "koi_memcpy_async");
  if (r != KOI_SUCCESS) {
    pthread_mutex_unlock(&c->lock);
  } else if (sa && !da && n && !c->host) {
    if (soff > sa->size || n > sa->size - soff) {
      r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_memcpy_async: %zu bytes at offset %zu overruns a %zu-byte allocation",
                  n, soff, sa->size);
    } else {
      WGPUBufferMapCallbackInfo ci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
      ci.mode = WGPUCallbackMode_WaitAnyOnly;
      ci.callback = koi__on_mapped;
      ci.userdata1 = e;
      e->dst = dst;
      e->n = n;
      koi__push_scope(c);
      e->future = koi__start_read(c, sa->buf, soff, n, &e->staging, &e->skip, ci);
      koi__pop_scope_async(c);
    }
    pthread_mutex_unlock(&c->lock);
  } else {
    /* Other directions are already asynchronous on the GPU side (or a host
     * copy); the event completes when the copy has. */
    pthread_mutex_unlock(&c->lock);
    r = koi_memcpy(dst, src, n);
    if (r == KOI_SUCCESS) {
      pthread_mutex_lock(&c->lock);
      koi__cmd_submit(c);
      koi__record(c, e);
      pthread_mutex_unlock(&c->lock);
    }
  }
  if (r != KOI_SUCCESS) {
    free(e);
    return r;
  }
  *out = e;
  return KOI_SUCCESS;
}

/* Delivers the results of a completed event. Caller holds the lock. */
static koi_result koi__finish(koi_event *e) {
  koi_context *c = e->ctx;
  if (e->finished) return e->result;
  koi_result r = KOI_SUCCESS;
  if (e->staging) {
    if (e->map_status == WGPUMapAsyncStatus_Success) {
      const unsigned char *p = wgpuBufferGetConstMappedRange(e->staging, 0, wgpuBufferGetSize(e->staging));
      memcpy(e->dst, p + e->skip, e->n);
    } else
      r = koi__fail(c->lost ? KOI_ERROR_DEVICE_LOST : KOI_ERROR_INTERNAL, "asynchronous copy: mapping failed (%d)",
                  (int)e->map_status);
    koi__put_staging(c, e->staging);
    e->staging = NULL;
  }
  koi_result r2 = koi__flush_errors(c), r3 = c->host ? KOI_SUCCESS : koi__print_drain(c);
  if (r2 == KOI_SUCCESS) r2 = r3;
  e->result = r != KOI_SUCCESS ? r : r2;
  e->finished = 1;
  return e->result;
}

koi_result koi_event_wait(koi_event *e) {
  if (!e) return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_event_wait: event is NULL");
  koi_context *c = e->ctx;
#ifdef KOI_VULKAN
  if (c->vk) return koiv__event_wait(c, e);
#endif
#ifdef KOI_METAL
  if (c->mt) return koim__event_wait(c, e);
#endif
  pthread_mutex_lock(&c->lock);
  koi_result r = koi__cmd_prep(c, KOI__CMD_SYNC, "koi_event_wait");
  if (r == KOI_SUCCESS && !e->done) r = koi__wait(c, e->future);
  if (r == KOI_SUCCESS) r = koi__finish(e);
  pthread_mutex_unlock(&c->lock);
  return r;
}

koi_result koi_event_query(koi_event *e) {
  if (!e) return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_event_query: event is NULL");
  koi_context *c = e->ctx;
#ifdef KOI_VULKAN
  if (c->vk) return koiv__event_query(c, e);
#endif
#ifdef KOI_METAL
  if (c->mt) return koim__event_query(c, e);
#endif
  pthread_mutex_lock(&c->lock);
  koi_result r = KOI_SUCCESS;
  if (!e->done) {
    WGPUFutureWaitInfo w = {e->future, 0};
    WGPUWaitStatus s = wgpuInstanceWaitAny(c->instance, 1, &w, 0);
    if (s == WGPUWaitStatus_TimedOut) r = KOI_NOT_READY;
    else if (s != WGPUWaitStatus_Success) r = koi__fail(KOI_ERROR_INTERNAL, "wgpuInstanceWaitAny failed (%d)", (int)s);
  }
  if (r == KOI_SUCCESS) r = koi__finish(e);
  pthread_mutex_unlock(&c->lock);
  return r;
}

void koi_event_destroy(koi_event *e) {
  if (!e) return;
  if (!e->finished) koi_event_wait(e);
  free(e);
}

/* ------------------------------------------------------------- runtime: texture
 * textures, samplers and texture copies. */

#define KOI__ROUND_UP(x, a) (((x) + (a) - 1) / (a) * (a))

/* ------------------------------------------------------------- formats */
/* Every WebGPU texture format with a fixed block layout. renderable and
 * storage are the core (featureless) capabilities, used for default usages;
 * names are WebGPU's (WGSL texel format names for storage formats). */
#define KOI__FMT(e, n, b, bw, bh, k, r, s, d) {WGPUTextureFormat_##e, n, b, bw, bh, k, r, s, d}
#define KOI__FMT_F(e, n, b, bw, bh) KOI__FMT(e, n, b, bw, bh, 'f', 0, 0, 0)
static const koi__format koi__formats[] = {
    KOI__FMT(R8Unorm, "r8unorm", 1, 1, 1, 'f', 1, 0, 0),
    KOI__FMT(R8Snorm, "r8snorm", 1, 1, 1, 'f', 0, 0, 0),
    KOI__FMT(R8Uint, "r8uint", 1, 1, 1, 'i', 1, 0, 0),
    KOI__FMT(R8Sint, "r8sint", 1, 1, 1, 's', 1, 0, 0),
    KOI__FMT(R16Unorm, "r16unorm", 2, 1, 1, 'f', 0, 0, 0),
    KOI__FMT(R16Snorm, "r16snorm", 2, 1, 1, 'f', 0, 0, 0),
    KOI__FMT(R16Uint, "r16uint", 2, 1, 1, 'i', 1, 0, 0),
    KOI__FMT(R16Sint, "r16sint", 2, 1, 1, 's', 1, 0, 0),
    KOI__FMT(R16Float, "r16float", 2, 1, 1, 'f', 1, 0, 0),
    KOI__FMT(RG8Unorm, "rg8unorm", 2, 1, 1, 'f', 1, 0, 0),
    KOI__FMT(RG8Snorm, "rg8snorm", 2, 1, 1, 'f', 0, 0, 0),
    KOI__FMT(RG8Uint, "rg8uint", 2, 1, 1, 'i', 1, 0, 0),
    KOI__FMT(RG8Sint, "rg8sint", 2, 1, 1, 's', 1, 0, 0),
    KOI__FMT(R32Float, "r32float", 4, 1, 1, 'u', 1, 1, 0),
    KOI__FMT(R32Uint, "r32uint", 4, 1, 1, 'i', 1, 1, 0),
    KOI__FMT(R32Sint, "r32sint", 4, 1, 1, 's', 1, 1, 0),
    KOI__FMT(RG16Unorm, "rg16unorm", 4, 1, 1, 'f', 0, 0, 0),
    KOI__FMT(RG16Snorm, "rg16snorm", 4, 1, 1, 'f', 0, 0, 0),
    KOI__FMT(RG16Uint, "rg16uint", 4, 1, 1, 'i', 1, 0, 0),
    KOI__FMT(RG16Sint, "rg16sint", 4, 1, 1, 's', 1, 0, 0),
    KOI__FMT(RG16Float, "rg16float", 4, 1, 1, 'f', 1, 0, 0),
    KOI__FMT(RGBA8Unorm, "rgba8unorm", 4, 1, 1, 'f', 1, 1, 0),
    KOI__FMT(RGBA8UnormSrgb, "rgba8unorm-srgb", 4, 1, 1, 'f', 1, 0, 0),
    KOI__FMT(RGBA8Snorm, "rgba8snorm", 4, 1, 1, 'f', 0, 1, 0),
    KOI__FMT(RGBA8Uint, "rgba8uint", 4, 1, 1, 'i', 1, 1, 0),
    KOI__FMT(RGBA8Sint, "rgba8sint", 4, 1, 1, 's', 1, 1, 0),
    KOI__FMT(BGRA8Unorm, "bgra8unorm", 4, 1, 1, 'f', 1, 0, 0),
    KOI__FMT(BGRA8UnormSrgb, "bgra8unorm-srgb", 4, 1, 1, 'f', 1, 0, 0),
    KOI__FMT(RGB10A2Uint, "rgb10a2uint", 4, 1, 1, 'i', 1, 0, 0),
    KOI__FMT(RGB10A2Unorm, "rgb10a2unorm", 4, 1, 1, 'f', 1, 0, 0),
    KOI__FMT(RG11B10Ufloat, "rg11b10ufloat", 4, 1, 1, 'f', 0, 0, 0),
    KOI__FMT(RGB9E5Ufloat, "rgb9e5ufloat", 4, 1, 1, 'f', 0, 0, 0),
    KOI__FMT(RG32Float, "rg32float", 8, 1, 1, 'u', 1, 1, 0),
    KOI__FMT(RG32Uint, "rg32uint", 8, 1, 1, 'i', 1, 1, 0),
    KOI__FMT(RG32Sint, "rg32sint", 8, 1, 1, 's', 1, 1, 0),
    KOI__FMT(RGBA16Unorm, "rgba16unorm", 8, 1, 1, 'f', 0, 0, 0),
    KOI__FMT(RGBA16Snorm, "rgba16snorm", 8, 1, 1, 'f', 0, 0, 0),
    KOI__FMT(RGBA16Uint, "rgba16uint", 8, 1, 1, 'i', 1, 1, 0),
    KOI__FMT(RGBA16Sint, "rgba16sint", 8, 1, 1, 's', 1, 1, 0),
    KOI__FMT(RGBA16Float, "rgba16float", 8, 1, 1, 'f', 1, 1, 0),
    KOI__FMT(RGBA32Float, "rgba32float", 16, 1, 1, 'u', 1, 1, 0),
    KOI__FMT(RGBA32Uint, "rgba32uint", 16, 1, 1, 'i', 1, 1, 0),
    KOI__FMT(RGBA32Sint, "rgba32sint", 16, 1, 1, 's', 1, 1, 0),
    KOI__FMT(Stencil8, "stencil8", 1, 1, 1, 'S', 1, 0, 0),
    KOI__FMT(Depth16Unorm, "depth16unorm", 2, 1, 1, 'd', 1, 0, 2),
    KOI__FMT(Depth24Plus, "depth24plus", 4, 1, 1, 'd', 1, 0, 0),
    KOI__FMT(Depth24PlusStencil8, "depth24plus-stencil8", 4, 1, 1, 'D', 1, 0, 0),
    KOI__FMT(Depth32Float, "depth32float", 4, 1, 1, 'd', 1, 0, 4),
    KOI__FMT(Depth32FloatStencil8, "depth32float-stencil8", 5, 1, 1, 'D', 1, 0, 4),
    KOI__FMT_F(BC1RGBAUnorm, "bc1-rgba-unorm", 8, 4, 4),
    KOI__FMT_F(BC1RGBAUnormSrgb, "bc1-rgba-unorm-srgb", 8, 4, 4),
    KOI__FMT_F(BC2RGBAUnorm, "bc2-rgba-unorm", 16, 4, 4),
    KOI__FMT_F(BC2RGBAUnormSrgb, "bc2-rgba-unorm-srgb", 16, 4, 4),
    KOI__FMT_F(BC3RGBAUnorm, "bc3-rgba-unorm", 16, 4, 4),
    KOI__FMT_F(BC3RGBAUnormSrgb, "bc3-rgba-unorm-srgb", 16, 4, 4),
    KOI__FMT_F(BC4RUnorm, "bc4-r-unorm", 8, 4, 4),
    KOI__FMT_F(BC4RSnorm, "bc4-r-snorm", 8, 4, 4),
    KOI__FMT_F(BC5RGUnorm, "bc5-rg-unorm", 16, 4, 4),
    KOI__FMT_F(BC5RGSnorm, "bc5-rg-snorm", 16, 4, 4),
    KOI__FMT_F(BC6HRGBUfloat, "bc6h-rgb-ufloat", 16, 4, 4),
    KOI__FMT_F(BC6HRGBFloat, "bc6h-rgb-float", 16, 4, 4),
    KOI__FMT_F(BC7RGBAUnorm, "bc7-rgba-unorm", 16, 4, 4),
    KOI__FMT_F(BC7RGBAUnormSrgb, "bc7-rgba-unorm-srgb", 16, 4, 4),
    KOI__FMT_F(ETC2RGB8Unorm, "etc2-rgb8unorm", 8, 4, 4),
    KOI__FMT_F(ETC2RGB8UnormSrgb, "etc2-rgb8unorm-srgb", 8, 4, 4),
    KOI__FMT_F(ETC2RGB8A1Unorm, "etc2-rgb8a1unorm", 8, 4, 4),
    KOI__FMT_F(ETC2RGB8A1UnormSrgb, "etc2-rgb8a1unorm-srgb", 8, 4, 4),
    KOI__FMT_F(ETC2RGBA8Unorm, "etc2-rgba8unorm", 16, 4, 4),
    KOI__FMT_F(ETC2RGBA8UnormSrgb, "etc2-rgba8unorm-srgb", 16, 4, 4),
    KOI__FMT_F(EACR11Unorm, "eac-r11unorm", 8, 4, 4),
    KOI__FMT_F(EACR11Snorm, "eac-r11snorm", 8, 4, 4),
    KOI__FMT_F(EACRG11Unorm, "eac-rg11unorm", 16, 4, 4),
    KOI__FMT_F(EACRG11Snorm, "eac-rg11snorm", 16, 4, 4),
    KOI__FMT_F(ASTC4x4Unorm, "astc-4x4-unorm", 16, 4, 4),
    KOI__FMT_F(ASTC4x4UnormSrgb, "astc-4x4-unorm-srgb", 16, 4, 4),
    KOI__FMT_F(ASTC5x4Unorm, "astc-5x4-unorm", 16, 5, 4),
    KOI__FMT_F(ASTC5x4UnormSrgb, "astc-5x4-unorm-srgb", 16, 5, 4),
    KOI__FMT_F(ASTC5x5Unorm, "astc-5x5-unorm", 16, 5, 5),
    KOI__FMT_F(ASTC5x5UnormSrgb, "astc-5x5-unorm-srgb", 16, 5, 5),
    KOI__FMT_F(ASTC6x5Unorm, "astc-6x5-unorm", 16, 6, 5),
    KOI__FMT_F(ASTC6x5UnormSrgb, "astc-6x5-unorm-srgb", 16, 6, 5),
    KOI__FMT_F(ASTC6x6Unorm, "astc-6x6-unorm", 16, 6, 6),
    KOI__FMT_F(ASTC6x6UnormSrgb, "astc-6x6-unorm-srgb", 16, 6, 6),
    KOI__FMT_F(ASTC8x5Unorm, "astc-8x5-unorm", 16, 8, 5),
    KOI__FMT_F(ASTC8x5UnormSrgb, "astc-8x5-unorm-srgb", 16, 8, 5),
    KOI__FMT_F(ASTC8x6Unorm, "astc-8x6-unorm", 16, 8, 6),
    KOI__FMT_F(ASTC8x6UnormSrgb, "astc-8x6-unorm-srgb", 16, 8, 6),
    KOI__FMT_F(ASTC8x8Unorm, "astc-8x8-unorm", 16, 8, 8),
    KOI__FMT_F(ASTC8x8UnormSrgb, "astc-8x8-unorm-srgb", 16, 8, 8),
    KOI__FMT_F(ASTC10x5Unorm, "astc-10x5-unorm", 16, 10, 5),
    KOI__FMT_F(ASTC10x5UnormSrgb, "astc-10x5-unorm-srgb", 16, 10, 5),
    KOI__FMT_F(ASTC10x6Unorm, "astc-10x6-unorm", 16, 10, 6),
    KOI__FMT_F(ASTC10x6UnormSrgb, "astc-10x6-unorm-srgb", 16, 10, 6),
    KOI__FMT_F(ASTC10x8Unorm, "astc-10x8-unorm", 16, 10, 8),
    KOI__FMT_F(ASTC10x8UnormSrgb, "astc-10x8-unorm-srgb", 16, 10, 8),
    KOI__FMT_F(ASTC10x10Unorm, "astc-10x10-unorm", 16, 10, 10),
    KOI__FMT_F(ASTC10x10UnormSrgb, "astc-10x10-unorm-srgb", 16, 10, 10),
    KOI__FMT_F(ASTC12x10Unorm, "astc-12x10-unorm", 16, 12, 10),
    KOI__FMT_F(ASTC12x10UnormSrgb, "astc-12x10-unorm-srgb", 16, 12, 10),
    KOI__FMT_F(ASTC12x12Unorm, "astc-12x12-unorm", 16, 12, 12),
    KOI__FMT_F(ASTC12x12UnormSrgb, "astc-12x12-unorm-srgb", 16, 12, 12),
};
#undef KOI__FMT
#undef KOI__FMT_F

const koi__format *koi__format_info(WGPUTextureFormat f) {
  for (size_t i = 0; i < sizeof koi__formats / sizeof *koi__formats; ++i)
    if (koi__formats[i].format == f) return &koi__formats[i];
  return NULL;
}
const koi__format *koi__format_by_name(const char *name) {
  if (!name || !*name) return NULL;
  for (size_t i = 0; i < sizeof koi__formats / sizeof *koi__formats; ++i)
    if (!strcmp(koi__formats[i].name, name)) return &koi__formats[i];
  return NULL;
}

/* The device feature a format needs, or 0. */
static WGPUFeatureName koi__format_feature(WGPUTextureFormat f) {
  if (f >= WGPUTextureFormat_BC1RGBAUnorm && f <= WGPUTextureFormat_BC7RGBAUnormSrgb)
    return WGPUFeatureName_TextureCompressionBC;
  if (f >= WGPUTextureFormat_ETC2RGB8Unorm && f <= WGPUTextureFormat_EACRG11Snorm)
    return WGPUFeatureName_TextureCompressionETC2;
  if (f >= WGPUTextureFormat_ASTC4x4Unorm && f <= WGPUTextureFormat_ASTC12x12UnormSrgb)
    return WGPUFeatureName_TextureCompressionASTC;
  if (f == WGPUTextureFormat_Depth32FloatStencil8) return WGPUFeatureName_Depth32FloatStencil8;
  switch (f) {
  case WGPUTextureFormat_R16Unorm: case WGPUTextureFormat_RG16Unorm: case WGPUTextureFormat_RGBA16Unorm:
  case WGPUTextureFormat_R16Snorm: case WGPUTextureFormat_RG16Snorm: case WGPUTextureFormat_RGBA16Snorm:
    return WGPUFeatureName_TextureFormatsTier1;
  default: return (WGPUFeatureName)0;
  }
}

static int koi__format_supported(koi_context *c, WGPUTextureFormat f, const char **feat) {
  WGPUFeatureName need = koi__format_feature(f);
  if (!need || wgpuDeviceHasFeature(c->device, need)) return 1;
  if (need == WGPUFeatureName_TextureFormatsTier1 &&
      (f == WGPUTextureFormat_R16Unorm || f == WGPUTextureFormat_RG16Unorm || f == WGPUTextureFormat_RGBA16Unorm) &&
      wgpuDeviceHasFeature(c->device, WGPUFeatureName_Unorm16TextureFormats))
    return 1;
  *feat = need == WGPUFeatureName_TextureCompressionBC     ? "texture-compression-bc"
          : need == WGPUFeatureName_TextureCompressionETC2 ? "texture-compression-etc2"
          : need == WGPUFeatureName_TextureCompressionASTC ? "texture-compression-astc"
          : need == WGPUFeatureName_Depth32FloatStencil8   ? "depth32float-stencil8"
                                                           : "texture-formats-tier1";
  return 0;
}

static const char *koi__fmt_name(WGPUTextureFormat f) {
  const koi__format *i = koi__format_info(f);
  return i ? i->name : "this format";
}

/* ------------------------------------------------------------- registry */
static size_t koi__reg_slot(WGPUTextureView v, size_t cap) {
  uint64_t x = (uint64_t)(uintptr_t)v;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return (size_t)x & (cap - 1);
}

static void koi__reg_put(struct koi__texture **tab, size_t cap, struct koi__texture *t) {
  size_t i = koi__reg_slot(t->view, cap);
  while (tab[i]) i = (i + 1) & (cap - 1);
  tab[i] = t;
}

struct koi__texture *koi__registry_find(koi_context *c, WGPUTextureView v) {
  if (!v || !c->reg_n) return NULL;
  for (size_t i = koi__reg_slot(v, c->reg_cap);; i = (i + 1) & (c->reg_cap - 1)) {
    if (!c->reg[i]) return NULL;
    if (c->reg[i]->view == v) return c->reg[i];
  }
}

static int koi__registry_add(koi_context *c, struct koi__texture *t) {
  if ((c->reg_n + 1) * 2 > c->reg_cap) {
    size_t cap = c->reg_cap ? c->reg_cap * 2 : 64;
    struct koi__texture **tab = calloc(cap, sizeof *tab);
    if (!tab) return 0;
    for (size_t i = 0; i < c->reg_cap; ++i)
      if (c->reg[i]) koi__reg_put(tab, cap, c->reg[i]);
    free(c->reg);
    c->reg = tab;
    c->reg_cap = cap;
  }
  koi__reg_put(c->reg, c->reg_cap, t);
  c->reg_n++;
  return 1;
}

static void koi__registry_remove(koi_context *c, struct koi__texture *t) {
  if (!c->reg_n) return;
  size_t m = c->reg_cap - 1, i = koi__reg_slot(t->view, c->reg_cap);
  while (c->reg[i] && c->reg[i] != t) i = (i + 1) & m;
  if (!c->reg[i]) return;
  c->reg[i] = NULL;
  c->reg_n--;
  /* Reinsert the rest of the cluster, so lookups don't stop at the gap. */
  for (size_t j = (i + 1) & m; c->reg[j]; j = (j + 1) & m) {
    struct koi__texture *x = c->reg[j];
    c->reg[j] = NULL;
    koi__reg_put(c->reg, c->reg_cap, x);
  }
}

/* ------------------------------------------------------------- textures */
/* Releases t; destroys an owned texture at once unless recorded commands may
 * still use it (`pending`), when WebGPU frees it after the work is done. */
static void koi__release_texture(struct koi__texture *t, int pending) {
  for (unsigned i = 0; i < t->nviews; ++i) wgpuTextureViewRelease(t->views[i].view);
  if (t->view) wgpuTextureViewRelease(t->view);
  if (t->owned && !pending) wgpuTextureDestroy(t->tex);
  wgpuTextureRelease(t->tex);
  free(t);
}

/* Makes t's own view (all its mip levels and layers) and registers it.
 * Caller holds the lock. */
static koi_result koi__publish_texture(koi_context *c, struct koi__texture *t, const char *koi__what) {
  WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
  vd.format = t->format;
  vd.dimension = t->dim == WGPUTextureDimension_1D   ? WGPUTextureViewDimension_1D
                 : t->dim == WGPUTextureDimension_3D ? WGPUTextureViewDimension_3D
                 : t->layer_count > 1                ? WGPUTextureViewDimension_2DArray
                                                     : WGPUTextureViewDimension_2D;
  vd.baseMipLevel = t->base_mip;
  vd.mipLevelCount = t->mip_count;
  vd.baseArrayLayer = t->base_layer;
  vd.arrayLayerCount = t->layer_count;
  koi__push_scope(c);
  t->view = wgpuTextureCreateView(t->tex, &vd);
  koi_result r = koi__pop_scope_now(c, KOI_ERROR_VALIDATION, koi__what);
  if (r == KOI_SUCCESS && !koi__registry_add(c, t)) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  if (r != KOI_SUCCESS) return r;
  t->next = c->textures;
  c->textures = t;
  return KOI_SUCCESS;
}

koi_result koiw_texture_create(const koiw_texture_desc *d, koiw_texture *out) {
  koi_result r = KOI_SUCCESS;
  if (out) *out = (koiw_texture){0};
  koi_context *c = koi__current(&r);
  if (!c) return r;
  KOI__NEED_GPU(c, "textures");
  if (!d || !out) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_texture_create: desc and out must not be NULL");
  if (!d->width) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_texture_create: width is 0");
  const char *feat = NULL;
  pthread_mutex_lock(&c->lock);
  if (!koi__format_supported(c, d->format, &feat)) {
    pthread_mutex_unlock(&c->lock);
    return koi__fail(KOI_ERROR_UNSUPPORTED, "koiw_texture_create: %s needs the %s feature, which the device lacks",
                   koi__fmt_name(d->format), feat);
  }
  const koi__format *f = koi__format_info(d->format);
  WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
  td.label = KOI__SV(d->label ? d->label : "koi texture");
  td.dimension = d->dimension ? d->dimension : WGPUTextureDimension_2D;
  td.size.width = d->width;
  td.size.height = td.dimension == WGPUTextureDimension_1D ? 1 : d->height ? d->height : 1;
  td.size.depthOrArrayLayers = d->depth_or_layers ? d->depth_or_layers : 1;
  td.mipLevelCount = d->mip_levels ? d->mip_levels : 1;
  td.sampleCount = d->sample_count ? d->sample_count : 1;
  td.format = d->format;
  td.viewFormatCount = d->view_format_count;
  td.viewFormats = d->view_formats;
  td.usage = d->usage;
  if (!td.usage) {
    if (td.sampleCount > 1) td.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_RenderAttachment;
    else {
      td.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopySrc | WGPUTextureUsage_CopyDst;
      if (f && f->renderable && td.dimension != WGPUTextureDimension_1D) td.usage |= WGPUTextureUsage_RenderAttachment;
      if (f && (f->storage || (d->format == WGPUTextureFormat_BGRA8Unorm &&
                               wgpuDeviceHasFeature(c->device, WGPUFeatureName_BGRA8UnormStorage))))
        td.usage |= WGPUTextureUsage_StorageBinding;
    }
  }
  struct koi__texture *t = calloc(1, sizeof *t);
  if (!t) {
    pthread_mutex_unlock(&c->lock);
    return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  }
  koi__push_scope(c);
  t->tex = wgpuDeviceCreateTexture(c->device, &td);
  r = koi__pop_scope_now(c, KOI_ERROR_VALIDATION, "koiw_texture_create");
  if (r != KOI_SUCCESS) {
    if (t->tex) wgpuTextureRelease(t->tex);
    free(t);
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  t->ctx = c;
  t->owned = 1;
  t->format = td.format;
  t->dim = td.dimension;
  t->width = td.size.width;
  t->height = td.size.height;
  t->depth_or_layers = td.size.depthOrArrayLayers;
  t->mip_count = td.mipLevelCount;
  t->layer_count = td.dimension == WGPUTextureDimension_3D ? 1 : td.size.depthOrArrayLayers;
  t->samples = td.sampleCount;
  t->usage = td.usage;
  r = koi__publish_texture(c, t, "koiw_texture_create");
  if (r != KOI_SUCCESS) {
    koi__release_texture(t, 0);
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  pthread_mutex_unlock(&c->lock);
  out->texture = t->tex;
  out->view = t->view;
  return KOI_SUCCESS;
}

/* The koiw_texture behind t in the current context. Locks the context on
 * success. */
static koi_result koi__find_texture(koiw_texture t, koi_context **cp, struct koi__texture **out, const char *koi__what) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  if (!t.view) return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: the texture is empty (its view is NULL)", koi__what);
  pthread_mutex_lock(&c->lock);
  struct koi__texture *x = koi__registry_find(c, t.view);
  if (!x) {
    pthread_mutex_unlock(&c->lock);
    return koi__fail(KOI_ERROR_INVALID_VALUE,
                    "%s: not a koiw_texture of the current context (or already destroyed); for other textures use "
                    "the WebGPU handles directly", koi__what);
  }
  *cp = c;
  *out = x;
  return KOI_SUCCESS;
}

koi_result koiw_texture_view(koiw_texture pt, const koiw_texture_view_desc *d, koiw_texture *out) {
  if (!out) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_texture_view: out must not be NULL");
  *out = (koiw_texture){0};
  koi_context *c = NULL;
  struct koi__texture *p = NULL;
  koi_result r = koi__find_texture(pt, &c, &p, "koiw_texture_view");
  if (r != KOI_SUCCESS) return r;
  koiw_texture_view_desc z = {0};
  if (!d) d = &z;
  if (d->base_mip_level >= p->mip_count || (d->mip_level_count && d->mip_level_count > p->mip_count - d->base_mip_level))
    r = koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_texture_view: mip levels %u+%u exceed the texture's %u", d->base_mip_level,
                 d->mip_level_count, p->mip_count);
  else if (d->base_array_layer >= p->layer_count ||
           (d->array_layer_count && d->array_layer_count > p->layer_count - d->base_array_layer))
    r = koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_texture_view: layers %u+%u exceed the texture's %u", d->base_array_layer,
                 d->array_layer_count, p->layer_count);
  struct koi__texture *t = r == KOI_SUCCESS ? calloc(1, sizeof *t) : NULL;
  if (r == KOI_SUCCESS && !t) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  if (r != KOI_SUCCESS) {
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  *t = *p;
  t->next = NULL;
  t->view = NULL;
  t->nviews = 0;
  t->nchildren = 0;
  t->owned = 0;
  t->parent = p;
  wgpuTextureAddRef(t->tex);
  t->base_mip = p->base_mip + d->base_mip_level;
  t->mip_count = d->mip_level_count ? d->mip_level_count : p->mip_count - d->base_mip_level;
  t->base_layer = p->base_layer + d->base_array_layer;
  t->layer_count = d->array_layer_count ? d->array_layer_count : p->layer_count - d->base_array_layer;
  if (d->format) t->format = d->format;
  r = koi__publish_texture(c, t, "koiw_texture_view");
  if (r != KOI_SUCCESS) {
    koi__release_texture(t, 0);
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  p->nchildren++;
  pthread_mutex_unlock(&c->lock);
  out->texture = t->tex;
  out->view = t->view;
  return KOI_SUCCESS;
}

koi_result koiw_texture_destroy(koiw_texture tt) {
  if (!tt.view && !tt.texture) return KOI_SUCCESS;
  koi_context *c = NULL;
  struct koi__texture *t = NULL;
  koi_result r = koi__find_texture(tt, &c, &t, "koiw_texture_destroy");
  if (r != KOI_SUCCESS) return r;
  if (t->nchildren) {
    pthread_mutex_unlock(&c->lock);
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_texture_destroy: the texture still has %d view(s); destroy them first",
                   t->nchildren);
  }
  struct koi__texture **pp = &c->textures;
  while (*pp && *pp != t) pp = &(*pp)->next;
  if (*pp) *pp = t->next;
  koi__registry_remove(c, t);
  if (t->parent) t->parent->nchildren--;
  koi__release_texture(t, koi__cmd_pending(c));
  pthread_mutex_unlock(&c->lock);
  return KOI_SUCCESS;
}

void koi__free_textures(koi_context *c) {
  while (c->textures) {
    struct koi__texture *t = c->textures;
    c->textures = t->next;
    koi__release_texture(t, 0);
  }
  free(c->reg);
  c->reg = NULL;
  c->reg_cap = c->reg_n = 0;
}

WGPUTextureView koi__texture_view(koi_context *c, struct koi__texture *t, WGPUTextureViewDimension dim,
                                WGPUTextureAspect aspect, int single_mip) {
  if (!dim) {
    dim = t->dim == WGPUTextureDimension_1D   ? WGPUTextureViewDimension_1D
          : t->dim == WGPUTextureDimension_3D ? WGPUTextureViewDimension_3D
                                              : WGPUTextureViewDimension_2D;
  }
  for (unsigned i = 0; i < t->nviews; ++i)
    if (t->views[i].dim == dim && t->views[i].aspect == aspect && t->views[i].single_mip == single_mip)
      return t->views[i].view;
  WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
  vd.format = aspect == WGPUTextureAspect_All ? t->format : WGPUTextureFormat_Undefined;
  vd.dimension = dim;
  vd.baseMipLevel = t->base_mip;
  vd.mipLevelCount = single_mip ? 1 : t->mip_count;
  vd.baseArrayLayer = t->base_layer;
  vd.arrayLayerCount = dim == WGPUTextureViewDimension_2D || dim == WGPUTextureViewDimension_1D ||
                               dim == WGPUTextureViewDimension_3D
                           ? 1
                       : dim == WGPUTextureViewDimension_Cube ? 6
                                                              : t->layer_count;
  vd.aspect = aspect;
  koi__push_scope(c);
  WGPUTextureView v = wgpuTextureCreateView(t->tex, &vd);
  koi__pop_scope_async(c);
  if (t->nviews < sizeof t->views / sizeof *t->views) {
    koi__view *x = &t->views[t->nviews++];
    x->dim = dim;
    x->aspect = aspect;
    x->single_mip = single_mip;
    x->view = v;
  } else {
    /* Rarely more than a few kinds per texture: drop the oldest (bind
     * groups and passes that use it hold their own references). */
    wgpuTextureViewRelease(t->views[0].view);
    memmove(t->views, t->views + 1, (t->nviews - 1) * sizeof *t->views);
    koi__view *x = &t->views[t->nviews - 1];
    x->dim = dim;
    x->aspect = aspect;
    x->single_mip = single_mip;
    x->view = v;
  }
  return v;
}

/* ------------------------------------------------------------- copies */
typedef struct {
  WGPUTexelCopyTextureInfo tex;
  WGPUExtent3D size;
  uint32_t tight_bpr, rows, layers; /* bytes per block row, block rows, images */
} koi__copy;

/* Plans a copy of size (NULL or zero fields: to the edge of the level) at
 * ti, from what WebGPU reports about the texture. */
static koi_result koi__plan_copy(const WGPUTexelCopyTextureInfo *ti, const WGPUExtent3D *size, koi__copy *cp,
                               const char *koi__what) {
  if (!ti || !ti->texture) return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: the texture must not be NULL", koi__what);
  WGPUTexture tx = ti->texture;
  const koi__format *f = koi__format_info(wgpuTextureGetFormat(tx));
  if (!f) return koi__fail(KOI_ERROR_UNSUPPORTED, "%s: copies of this texture format are not supported", koi__what);
  if (wgpuTextureGetSampleCount(tx) > 1)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: multisampled textures cannot be copied", koi__what);
  uint32_t mips = wgpuTextureGetMipLevelCount(tx);
  if (ti->mipLevel >= mips)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: mip level %u, but the texture has %u", koi__what, ti->mipLevel, mips);
  unsigned bytes = f->bytes;
  if (f->kind == 'D' || f->kind == 'd' || f->kind == 'S') {
    WGPUTextureAspect a = ti->aspect;
    if (a == WGPUTextureAspect_All || a == WGPUTextureAspect_Undefined)
      a = f->kind == 'd' ? WGPUTextureAspect_DepthOnly : f->kind == 'S' ? WGPUTextureAspect_StencilOnly : a;
    if (a == WGPUTextureAspect_DepthOnly) bytes = f->depth_bytes;
    else if (a == WGPUTextureAspect_StencilOnly) bytes = 1;
    else return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: give the aspect (depth or stencil) to copy of %s", koi__what, f->name);
    if (!bytes) return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: the depth of %s cannot be copied", koi__what, f->name);
  }
  WGPUTextureDimension dim = wgpuTextureGetDimension(tx);
  unsigned lvl = ti->mipLevel;
  uint32_t w = wgpuTextureGetWidth(tx) >> lvl, h = dim == WGPUTextureDimension_1D ? 1 : wgpuTextureGetHeight(tx) >> lvl,
           d = dim == WGPUTextureDimension_3D ? wgpuTextureGetDepthOrArrayLayers(tx) >> lvl
                                              : wgpuTextureGetDepthOrArrayLayers(tx);
  if (!w) w = 1;
  if (!h) h = 1;
  if (!d) d = 1;
  /* Compressed levels are copied in whole blocks. */
  w = KOI__ROUND_UP(w, f->bw);
  h = KOI__ROUND_UP(h, f->bh);
  const WGPUOrigin3D *o = &ti->origin;
  if (o->x >= w || o->y >= h || o->z >= d)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: origin (%u, %u, %u) is outside the %ux%ux%u level", koi__what, o->x,
                   o->y, o->z, w, h, d);
  cp->size.width = size && size->width ? size->width : w - o->x;
  cp->size.height = size && size->height ? size->height : h - o->y;
  cp->size.depthOrArrayLayers = size && size->depthOrArrayLayers ? size->depthOrArrayLayers : d - o->z;
  cp->tex = *ti;
  if (!cp->tex.aspect) cp->tex.aspect = WGPUTextureAspect_All;
  cp->tight_bpr = (cp->size.width + f->bw - 1) / f->bw * bytes;
  cp->rows = (cp->size.height + f->bh - 1) / f->bh;
  cp->layers = cp->size.depthOrArrayLayers;
  return KOI_SUCCESS;
}

/* A koiw_texture region as a WebGPU copy location and size (zeros: to the
 * edge of the level, and of the texture's layers). */
static koi_result koi__region_copy(const struct koi__texture *t, const koiw_texture_region *rg, WGPUTexelCopyTextureInfo *ti,
                                 WGPUExtent3D *sz, const char *koi__what) {
  koiw_texture_region z = {0};
  if (!rg) rg = &z;
  if (rg->mip_level >= t->mip_count)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: mip level %u, but the texture has %u", koi__what, rg->mip_level,
                    t->mip_count);
  int is3d = t->dim == WGPUTextureDimension_3D;
  if (!is3d && rg->z >= t->layer_count)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: layer %u, but the texture has %u", koi__what, rg->z, t->layer_count);
  *ti = (WGPUTexelCopyTextureInfo)WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  ti->texture = t->tex;
  ti->mipLevel = t->base_mip + rg->mip_level;
  ti->origin.x = rg->x;
  ti->origin.y = rg->y;
  ti->origin.z = rg->z + (is3d ? 0 : t->base_layer);
  ti->aspect = rg->aspect ? rg->aspect : WGPUTextureAspect_All;
  sz->width = rg->width;
  sz->height = rg->height;
  sz->depthOrArrayLayers = rg->depth ? rg->depth : is3d ? 0 : t->layer_count - rg->z;
  return KOI_SUCCESS;
}

/* Bytes spanned by a copy with the given layout. */
static uint64_t koi__span(const koi__copy *cp, uint64_t bpr, uint64_t rpi) {
  if (!cp->rows || !cp->layers || !cp->tight_bpr) return 0;
  return bpr * rpi * (cp->layers - 1) + bpr * (cp->rows - 1) + cp->tight_bpr;
}

static koi_result koi__copy_to(koi_context *c, const WGPUTexelCopyTextureInfo *ti, const WGPUExtent3D *size,
                             const void *src, size_t bytes_per_row, size_t rows_per_image, const char *koi__what) {
  if (!src) return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: the source must not be NULL", koi__what);
  koi__copy cp;
  koi_result r = koi__plan_copy(ti, size, &cp, koi__what);
  if (r != KOI_SUCCESS) return r;
  uint64_t bpr = bytes_per_row ? bytes_per_row : cp.tight_bpr, rpi = rows_per_image ? rows_per_image : cp.rows;
  if (bpr < cp.tight_bpr || rpi < cp.rows)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: rows of %llu bytes / images of %llu rows are too small for the region",
                   koi__what, (unsigned long long)bpr, (unsigned long long)rpi);
  WGPUTexelCopyBufferLayout lay = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
  lay.bytesPerRow = (uint32_t)bpr;
  lay.rowsPerImage = (uint32_t)rpi;
  pthread_mutex_lock(&c->lock);
  size_t off;
  koi__alloc *a = koi__lookup(c, src, &off);
  if ((r = koi__cmd_prep(c, KOI__CMD_RECORD, koi__what)) != KOI_SUCCESS) {
  } else if (a) {
    if (bpr % 256 && cp.rows * cp.layers > 1)
      r = koi__fail(KOI_ERROR_INVALID_VALUE, "%s: copies from device memory need bytes_per_row to be a multiple of 256 "
                                            "(it is %llu)", koi__what, (unsigned long long)bpr);
    else if (off + koi__span(&cp, bpr, rpi) > a->size)
      r = koi__fail(KOI_ERROR_INVALID_VALUE, "%s: the region overruns the source allocation", koi__what);
    else {
      WGPUTexelCopyBufferInfo bi = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
      bi.buffer = a->buf;
      bi.layout = lay;
      bi.layout.offset = off;
      koi__push_scope(c);
      WGPUCommandEncoder e = koi__cmd_encoder(c);
      wgpuCommandEncoderCopyBufferToTexture(e, &bi, &cp.tex, &cp.size);
      koi__pop_scope_async(c);
      koi__cmd_done(c);
    }
  } else if (!koi__cmd.program) { /* a queue write after the work before it */
    koi__push_scope(c);
    koi__cmd_submit(c);
    wgpuQueueWriteTexture(c->queue, &cp.tex, src, koi__span(&cp, bpr, rpi), &lay, &cp.size);
    koi__pop_scope_async(c);
  } else { /* the program's encoder: staged with rows padded to 256, then copied */
    uint32_t pbpr = KOI__ROUND_UP(cp.tight_bpr, 256);
    uint64_t n = (uint64_t)pbpr * cp.rows * cp.layers;
    unsigned char *tmp = n ? calloc(1, n) : NULL;
    if (n && !tmp) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    else if (n) {
      const unsigned char *in = src;
      for (uint32_t z = 0; z < cp.layers; ++z)
        for (uint32_t y = 0; y < cp.rows; ++y)
          memcpy(tmp + ((uint64_t)z * cp.rows + y) * pbpr, in + z * rpi * bpr + y * bpr, cp.tight_bpr);
      koi__push_scope(c);
      WGPUBuffer up = koi__upload_buffer(c, tmp, n);
      WGPUTexelCopyBufferInfo bi = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
      bi.buffer = up;
      bi.layout.bytesPerRow = pbpr;
      bi.layout.rowsPerImage = cp.rows;
      WGPUCommandEncoder e = koi__cmd_encoder(c);
      wgpuCommandEncoderCopyBufferToTexture(e, &bi, &cp.tex, &cp.size);
      wgpuBufferRelease(up);
      koi__pop_scope_async(c);
      free(tmp);
    }
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

static void koi__on_texture_map(WGPUMapAsyncStatus s, WGPUStringView m, void *u1, void *u2) {
  *(WGPUMapAsyncStatus *)u1 = s;
  (void)m; (void)u2;
}

static koi_result koi__copy_from(koi_context *c, void *dst, const WGPUTexelCopyTextureInfo *ti, const WGPUExtent3D *size,
                               size_t bytes_per_row, size_t rows_per_image, const char *koi__what) {
  if (!dst) return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: the destination must not be NULL", koi__what);
  koi__copy cp;
  koi_result r = koi__plan_copy(ti, size, &cp, koi__what);
  if (r != KOI_SUCCESS) return r;
  uint64_t bpr = bytes_per_row ? bytes_per_row : cp.tight_bpr, rpi = rows_per_image ? rows_per_image : cp.rows;
  if (bpr < cp.tight_bpr || rpi < cp.rows)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: rows of %llu bytes / images of %llu rows are too small for the region",
                   koi__what, (unsigned long long)bpr, (unsigned long long)rpi);
  pthread_mutex_lock(&c->lock);
  size_t off;
  koi__alloc *a = koi__lookup(c, dst, &off);
  WGPUTexelCopyBufferInfo bi = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
  if ((r = koi__cmd_prep(c, a ? KOI__CMD_RECORD : KOI__CMD_SYNC, koi__what)) != KOI_SUCCESS) {
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  if (a) {
    if (bpr % 256 && cp.rows * cp.layers > 1)
      r = koi__fail(KOI_ERROR_INVALID_VALUE, "%s: copies to device memory need bytes_per_row to be a multiple of 256 "
                                            "(it is %llu)", koi__what, (unsigned long long)bpr);
    else if (off % 4)
      r = koi__fail(KOI_ERROR_INVALID_VALUE, "%s: the destination must be 4-byte aligned", koi__what);
    else if (off + koi__span(&cp, bpr, rpi) > a->size)
      r = koi__fail(KOI_ERROR_INVALID_VALUE, "%s: the region overruns the destination allocation", koi__what);
    else {
      bi.buffer = a->buf;
      bi.layout.offset = off;
      bi.layout.bytesPerRow = (uint32_t)bpr;
      bi.layout.rowsPerImage = (uint32_t)rpi;
      koi__push_scope(c);
      WGPUCommandEncoder e = koi__cmd_encoder(c);
      wgpuCommandEncoderCopyTextureToBuffer(e, &cp.tex, &bi, &cp.size);
      koi__pop_scope_async(c);
      koi__cmd_done(c);
    }
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  /* To host memory: through a staging buffer with rows padded to 256. */
  uint32_t pbpr = KOI__ROUND_UP(cp.tight_bpr, 256);
  uint64_t n = (uint64_t)pbpr * cp.rows * cp.layers;
  if (!n) {
    pthread_mutex_unlock(&c->lock);
    return KOI_SUCCESS;
  }
  WGPUBuffer st = koi__get_staging(c, n);
  bi.buffer = st;
  bi.layout.bytesPerRow = pbpr;
  bi.layout.rowsPerImage = cp.rows;
  koi__push_scope(c);
  WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(c->device, NULL);
  wgpuCommandEncoderCopyTextureToBuffer(e, &cp.tex, &bi, &cp.size);
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(e, NULL);
  koi__queue_submit(c, cb);
  wgpuCommandBufferRelease(cb);
  wgpuCommandEncoderRelease(e);
  WGPUMapAsyncStatus ms = 0;
  WGPUBufferMapCallbackInfo ci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = koi__on_texture_map;
  ci.userdata1 = &ms;
  r = koi__wait(c, wgpuBufferMapAsync(st, WGPUMapMode_Read, 0, wgpuBufferGetSize(st), ci));
  koi_result r2 = koi__pop_scope_now(c, KOI_ERROR_VALIDATION, koi__what);
  if (r == KOI_SUCCESS) r = r2;
  if (r == KOI_SUCCESS && ms != WGPUMapAsyncStatus_Success)
    r = koi__fail(c->lost ? KOI_ERROR_DEVICE_LOST : KOI_ERROR_INTERNAL, "%s: mapping failed (%d)", koi__what, (int)ms);
  if (r == KOI_SUCCESS) {
    const unsigned char *p = wgpuBufferGetConstMappedRange(st, 0, wgpuBufferGetSize(st));
    unsigned char *o = dst;
    for (uint32_t z = 0; z < cp.layers; ++z)
      for (uint32_t y = 0; y < cp.rows; ++y)
        memcpy(o + z * rpi * bpr + y * bpr, p + ((uint64_t)z * cp.rows + y) * pbpr, cp.tight_bpr);
  }
  koi__put_staging(c, st);
  pthread_mutex_unlock(&c->lock);
  return r;
}

koi_result koiw_memcpy_to_texture(const WGPUTexelCopyTextureInfo *texture, const WGPUExtent3D *size, const void *src,
                               size_t bytes_per_row, size_t rows_per_image) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  KOI__NEED_GPU(c, "textures");
  return koi__copy_to(c, texture, size, src, bytes_per_row, rows_per_image, "koiw_memcpy_to_texture");
}

koi_result koiw_memcpy_from_texture(void *dst, const WGPUTexelCopyTextureInfo *texture, const WGPUExtent3D *size,
                                 size_t bytes_per_row, size_t rows_per_image) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  KOI__NEED_GPU(c, "textures");
  return koi__copy_from(c, dst, texture, size, bytes_per_row, rows_per_image, "koiw_memcpy_from_texture");
}

koi_result koiw_texture_write(koiw_texture dst, const koiw_texture_region *region, const void *src, size_t bytes_per_row,
                           size_t rows_per_image) {
  static const char koi__what[] = "koiw_texture_write";
  koi_context *c = NULL;
  struct koi__texture *t = NULL;
  koi_result r = koi__find_texture(dst, &c, &t, koi__what);
  if (r != KOI_SUCCESS) return r;
  WGPUTexelCopyTextureInfo ti;
  WGPUExtent3D sz;
  r = koi__region_copy(t, region, &ti, &sz, koi__what);
  pthread_mutex_unlock(&c->lock);
  return r == KOI_SUCCESS ? koi__copy_to(c, &ti, &sz, src, bytes_per_row, rows_per_image, koi__what) : r;
}

koi_result koiw_texture_read(void *dst, koiw_texture src, const koiw_texture_region *region, size_t bytes_per_row,
                          size_t rows_per_image) {
  static const char koi__what[] = "koiw_texture_read";
  koi_context *c = NULL;
  struct koi__texture *t = NULL;
  koi_result r = koi__find_texture(src, &c, &t, koi__what);
  if (r != KOI_SUCCESS) return r;
  WGPUTexelCopyTextureInfo ti;
  WGPUExtent3D sz;
  r = koi__region_copy(t, region, &ti, &sz, koi__what);
  pthread_mutex_unlock(&c->lock);
  return r == KOI_SUCCESS ? koi__copy_from(c, dst, &ti, &sz, bytes_per_row, rows_per_image, koi__what) : r;
}

/* ------------------------------------------------------------- samplers */
koi_result koiw_sampler_create(const WGPUSamplerDescriptor *desc, WGPUSampler *out) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  KOI__NEED_GPU(c, "samplers");
  if (!out) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_sampler_create: out must not be NULL");
  *out = NULL;
  WGPUSamplerDescriptor d = WGPU_SAMPLER_DESCRIPTOR_INIT;
  if (desc) d = *desc;
  if (d.lodMaxClamp == 0 && d.lodMinClamp == 0) d.lodMaxClamp = 32;
  if (!d.maxAnisotropy) d.maxAnisotropy = 1;
  pthread_mutex_lock(&c->lock);
  koi__push_scope(c);
  WGPUSampler s = wgpuDeviceCreateSampler(c->device, &d);
  r = koi__pop_scope_now(c, KOI_ERROR_VALIDATION, "koiw_sampler_create");
  pthread_mutex_unlock(&c->lock);
  if (r != KOI_SUCCESS) {
    if (s) wgpuSamplerRelease(s);
    return r;
  }
  *out = s;
  return KOI_SUCCESS;
}

/* ------------------------------------------------------------- runtime: render
 * render passes, render pipelines and draws.
 *
 * koiw_draw expands to calls of the two shaders' stubs between
 * koi__draw_start and koi__draw_finish. Each stub hands its converted
 * arguments to koi__shader_args; koi__draw_finish resolves them like a
 * launch's, finds or creates the render pipeline for the shaders' modules,
 * the current render pass's formats and the config's state, and records
 * the draw into that pass. */

/* ------------------------------------------------------------- passes */
const WGPUBlendState koiw_blend_alpha = {
    .color = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_SrcAlpha,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha},
    .alpha = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha}};
const WGPUBlendState koiw_blend_additive = {
    .color = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One, .dstFactor = WGPUBlendFactor_One},
    .alpha = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One, .dstFactor = WGPUBlendFactor_One}};
const WGPUBlendState koiw_blend_premultiplied = {
    .color = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha},
    .alpha = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha}};

static int koi__has_depth(WGPUTextureFormat f) {
  const koi__format *i = koi__format_info(f);
  return i && (i->kind == 'd' || i->kind == 'D');
}
static int koi__has_stencil(WGPUTextureFormat f) {
  const koi__format *i = koi__format_info(f);
  return i && (i->kind == 'S' || i->kind == 'D');
}

/* Formats, sample count and key of a config's targets, and their
 * attachments (loaded and stored or discarded) when ca is not NULL. */
static koi_result koi__pass_formats(koi_context *c, const koiw_draw_config *d, koi__rpass *p,
                                WGPURenderPassColorAttachment *ca, WGPURenderPassDepthStencilAttachment *da,
                                const char *koi__what) {
  memset(p, 0, sizeof *p);
  for (unsigned i = 0; i < KOIW_MAX_COLOR_ATTACHMENTS; ++i) {
    const koiw_color_attachment *a = &d->color[i];
    if (!a->view) break;
    struct koi__texture *t = koi__registry_find(c, a->view);
    uint32_t s;
    if (t) {
      if (a->format && a->format != t->format)
        return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: color target %u is %s, not the format given", koi__what, i,
                        koi__fmt_name(t->format));
      p->color[i] = t->format;
      s = t->samples;
    } else {
      if (!a->format)
        return koi__fail(KOI_ERROR_INVALID_VALUE,
                        "%s: color target %u needs its format (only a koiw_texture's view can leave it out)",
                        koi__what, i);
      p->color[i] = a->format;
      s = a->sample_count ? a->sample_count : 1;
    }
    if (p->samples && s != p->samples)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: targets have different sample counts (%u and %u)", koi__what,
                     p->samples, s);
    p->samples = s;
    p->key.color[i] = a->view;
    p->key.resolve[i] = a->resolve_view;
    p->key.slice[i] = a->depth_slice;
    p->key.discard[i] = a->discard != 0;
    if (ca) {
      WGPURenderPassColorAttachment x = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
      x.view = t ? koi__texture_view(c, t, 0, WGPUTextureAspect_All, 1) : a->view;
      if (t ? t->dim == WGPUTextureDimension_3D : a->depth_slice != 0) x.depthSlice = a->depth_slice;
      struct koi__texture *rt = koi__registry_find(c, a->resolve_view);
      x.resolveTarget = rt ? koi__texture_view(c, rt, 0, WGPUTextureAspect_All, 1) : a->resolve_view;
      x.loadOp = WGPULoadOp_Load;
      x.storeOp = a->discard ? WGPUStoreOp_Discard : WGPUStoreOp_Store;
      ca[i] = x;
    }
    p->ncolor = i + 1;
  }
  p->depth = WGPUTextureFormat_Undefined;
  const koiw_depth_stencil_attachment *a = &d->depth;
  if (a->view) {
    struct koi__texture *t = koi__registry_find(c, a->view);
    uint32_t s;
    if (t) {
      if (a->format && a->format != t->format)
        return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: the depth/stencil target is %s, not the format given", koi__what,
                        koi__fmt_name(t->format));
      p->depth = t->format;
      s = t->samples;
    } else {
      if (!a->format)
        return koi__fail(KOI_ERROR_INVALID_VALUE,
                        "%s: the depth/stencil target needs its format (only a koiw_texture's view can leave it out)",
                        koi__what);
      p->depth = a->format;
      s = a->sample_count ? a->sample_count : 1;
    }
    if (p->samples && s != p->samples)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: targets have different sample counts (%u and %u)", koi__what,
                     p->samples, s);
    p->samples = s;
    p->key.depth = a->view;
    p->key.depth_ro = a->depth_read_only != 0;
    p->key.stencil_ro = a->stencil_read_only != 0;
    p->key.depth_discard = a->discard != 0;
    if (da) {
      WGPURenderPassDepthStencilAttachment x = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
      x.view = t ? koi__texture_view(c, t, 0, WGPUTextureAspect_All, 1) : a->view;
      x.depthClearValue = 0; /* (the default, NaN, is rejected by the wasm bindings even when unused) */
      WGPUStoreOp st = a->discard ? WGPUStoreOp_Discard : WGPUStoreOp_Store;
      if (koi__has_depth(p->depth) || !koi__format_info(p->depth)) {
        x.depthReadOnly = a->depth_read_only != 0;
        if (!a->depth_read_only) {
          x.depthLoadOp = WGPULoadOp_Load;
          x.depthStoreOp = st;
        }
      }
      if (koi__has_stencil(p->depth)) {
        x.stencilReadOnly = a->stencil_read_only != 0;
        if (!a->stencil_read_only) {
          x.stencilLoadOp = WGPULoadOp_Load;
          x.stencilStoreOp = st;
        }
      }
      *da = x;
    }
  }
  if (!p->samples) p->samples = 1;
  return KOI_SUCCESS;
}

/* ------------------------------------------------------------- clears */
static koi__clear *koi__find_clear(WGPUTextureView key, int depth) {
  for (unsigned i = 0; i < koi__cmd.nclears; ++i)
    if (koi__cmd.clears[i].key == key && koi__cmd.clears[i].depth == depth) return &koi__cmd.clears[i];
  return NULL;
}
static void koi__drop_clear(koi__clear *x) {
  wgpuTextureViewRelease(x->key);
  wgpuTextureViewRelease(x->att);
  *x = koi__cmd.clears[--koi__cmd.nclears];
}

void koi__cmd_flush_clears(koi_context *c) {
  WGPUCommandEncoder e = koi__cmd_raw_encoder(c);
  koi__cmd_end_compute();
  for (unsigned i = 0; i < koi__cmd.nclears; ++i) {
    koi__clear *x = &koi__cmd.clears[i];
    WGPURenderPassDescriptor rd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
    WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
    WGPURenderPassDepthStencilAttachment da = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
    rd.label = KOI__SV("koi clear");
    if (x->depth) {
      da.view = x->att;
      da.depthClearValue = 0;
      if (koi__has_depth(x->format)) {
        da.depthLoadOp = WGPULoadOp_Clear;
        da.depthStoreOp = WGPUStoreOp_Store;
        da.depthClearValue = x->d;
      }
      if (koi__has_stencil(x->format)) {
        da.stencilLoadOp = WGPULoadOp_Clear;
        da.stencilStoreOp = WGPUStoreOp_Store;
        da.stencilClearValue = x->stencil;
      }
      rd.depthStencilAttachment = &da;
    } else {
      ca.view = x->att;
      ca.loadOp = WGPULoadOp_Clear;
      ca.storeOp = WGPUStoreOp_Store;
      ca.clearValue = x->color;
      rd.colorAttachmentCount = 1;
      rd.colorAttachments = &ca;
    }
    koi__push_scope(c);
    WGPURenderPassEncoder pe = wgpuCommandEncoderBeginRenderPass(e, &rd);
    wgpuRenderPassEncoderEnd(pe);
    wgpuRenderPassEncoderRelease(pe);
    koi__pop_scope_async(c);
    wgpuTextureViewRelease(x->key);
    wgpuTextureViewRelease(x->att);
  }
  koi__cmd.nclears = 0;
}

static koi_result koi__add_clear(WGPUTextureView view, WGPUTextureFormat format, int depth, WGPUColor color, float d,
                               uint32_t stencil, const char *what) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  KOI__NEED_GPU(c, what);
  if (!view) return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: view is NULL", what);
  pthread_mutex_lock(&c->lock);
  struct koi__texture *t = koi__registry_find(c, view);
  if (c->lost) r = koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if ((r = koi__cmd_prep(c, KOI__CMD_RECORD, what)) != KOI_SUCCESS) {
  } else if (t && format && format != t->format)
    r = koi__fail(KOI_ERROR_INVALID_VALUE, "%s: the view is %s, not the format given", what, koi__fmt_name(t->format));
  else if (depth && !t && !format)
    r = koi__fail(KOI_ERROR_INVALID_VALUE, "%s: the view needs its format (only a koiw_texture's view can leave it out)",
                 what);
  else if (depth && !koi__has_depth(t ? t->format : format) && !koi__has_stencil(t ? t->format : format))
    r = koi__fail(KOI_ERROR_INVALID_VALUE, "%s: %s is not a depth or stencil format", what,
                 koi__fmt_name(t ? t->format : format));
  if (r == KOI_SUCCESS) {
    koi__cmd_end_pass(); /* after the draws before it */
    koi__clear *x = koi__find_clear(view, depth);
    if (x) koi__drop_clear(x); /* the later clear wins */
    if (koi__cmd.nclears == koi__cmd.cap_clears) {
      unsigned n = koi__cmd.cap_clears ? 2 * koi__cmd.cap_clears : 4;
      koi__clear *p = realloc(koi__cmd.clears, n * sizeof *p);
      if (!p) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
      else {
        koi__cmd.clears = p;
        koi__cmd.cap_clears = n;
      }
    }
  }
  if (r == KOI_SUCCESS) {
    koi__clear *x = &koi__cmd.clears[koi__cmd.nclears++];
    x->key = view;
    x->att = t ? koi__texture_view(c, t, 0, WGPUTextureAspect_All, 1) : view;
    wgpuTextureViewAddRef(x->key);
    wgpuTextureViewAddRef(x->att);
    x->depth = depth;
    x->color = color;
    x->d = d;
    x->stencil = stencil;
    x->format = t ? t->format : format;
    koi__cmd.ctx = c;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

koi_result koiw_texture_clear(WGPUTextureView view, WGPUColor color) {
  return koi__add_clear(view, 0, 0, color, 0, 0, "koiw_texture_clear");
}
koi_result koiw_clear_depth(WGPUTextureView view, WGPUTextureFormat format, float depth, uint32_t stencil) {
  return koi__add_clear(view, format, 1, (WGPUColor){0, 0, 0, 0}, depth, stencil, "koiw_clear_depth");
}

/* ------------------------------------------------------------- implicit passes */
/* The render pass for a draw to t's targets (attachments ca, da): Koi's
 * current one when it has the same targets (and no dynamic state the draw
 * resets), else a new one in the pending encoder, with pending clears of
 * its targets as load operations. Caller holds the lock. */
static WGPURenderPassEncoder koi__implicit_pass(koi_context *c, const koi__rpass *t, WGPURenderPassColorAttachment *ca,
                                              WGPURenderPassDepthStencilAttachment *da, const koiw_draw_config *cfg) {
  koi__rpass *p = koi__cmd.rp;
  int vp = cfg->viewport.width > 0, sc = cfg->scissor.width > 0;
  if (p && p->begun && !memcmp(&p->key, &t->key, sizeof t->key) && !(p->vp_set && !vp) && !(p->sc_set && !sc))
    return p->pass;
  koi__cmd_end_pass();
  for (unsigned i = 0; i < t->ncolor; ++i) {
    koi__clear *x = koi__find_clear(t->key.color[i], 0);
    if (!x) continue;
    ca[i].loadOp = WGPULoadOp_Clear;
    ca[i].clearValue = x->color;
    koi__drop_clear(x);
  }
  koi__clear *x = t->key.depth ? koi__find_clear(t->key.depth, 1) : NULL;
  if (x) {
    if (da->depthLoadOp == WGPULoadOp_Load) {
      da->depthLoadOp = WGPULoadOp_Clear;
      da->depthClearValue = x->d;
    }
    if (da->stencilLoadOp == WGPULoadOp_Load) {
      da->stencilLoadOp = WGPULoadOp_Clear;
      da->stencilClearValue = x->stencil;
    }
    koi__drop_clear(x);
  }
  WGPUCommandEncoder e = koi__cmd_encoder(c); /* records the other clears first */
  p = malloc(sizeof *p);
  *p = *t;
  p->ctx = c;
  p->begun = 1;
  WGPURenderPassDescriptor rd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
  rd.label = KOI__SV("koi render pass");
  rd.colorAttachmentCount = t->ncolor;
  rd.colorAttachments = ca;
  rd.depthStencilAttachment = t->key.depth ? da : NULL;
  p->pass = wgpuCommandEncoderBeginRenderPass(e, &rd);
  koi__cmd.rp = p;
  return p->pass;
}

koi_result koiw_set_render_pass(WGPURenderPassEncoder pass, const koiw_render_targets *t) {
  koi_result r = KOI_SUCCESS;
  if (!pass) {
    koi__rpass *p = koi__cmd.rp;
    if (!p || p->begun) return KOI_SUCCESS;
    wgpuRenderPassEncoderRelease(p->pass);
    free(p);
    koi__cmd.rp = NULL;
    if (!koi__cmd.enc && !koi__cmd.nclears) koi__cmd.ctx = NULL;
    return KOI_SUCCESS;
  }
  koi_context *c = koi__current(&r);
  if (!c) return r;
  KOI__NEED_GPU(c, "render passes");
  if (!t) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_set_render_pass: targets must not be NULL");
  pthread_mutex_lock(&c->lock);
  r = koi__cmd_prep(c, KOI__CMD_RECORD, "koiw_set_render_pass");
  if (r == KOI_SUCCESS && koi__cmd.nclears)
    r = koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_set_render_pass: clears are pending; record them before beginning your "
                                         "pass (koi_submit, or koiw_get_command_encoder)");
  if (r == KOI_SUCCESS) koi__cmd_end_pass();
  pthread_mutex_unlock(&c->lock);
  if (r != KOI_SUCCESS) return r;
  koi__rpass *p = calloc(1, sizeof *p);
  if (!p) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  while (p->ncolor < KOIW_MAX_COLOR_ATTACHMENTS && t->color[p->ncolor] != WGPUTextureFormat_Undefined) {
    p->color[p->ncolor] = t->color[p->ncolor];
    ++p->ncolor;
  }
  p->depth = t->depth_stencil;
  p->samples = t->sample_count ? t->sample_count : 1;
  if (!p->ncolor && !p->depth) {
    free(p);
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_set_render_pass: the targets have no formats");
  }
  p->ctx = c;
  wgpuRenderPassEncoderAddRef(pass);
  p->pass = pass;
  koi__cmd.ctx = c;
  koi__cmd.rp = p;
  return KOI_SUCCESS;
}

WGPURenderPassEncoder koiw_get_render_pass(void) { return koi__cmd.rp ? koi__cmd.rp->pass : NULL; }

/* ------------------------------------------------------------- pipelines */
/* Everything a render pipeline depends on, compared bytewise (built from a
 * zeroed struct, chain pointers cleared). Modules stand for their shader
 * and binding key: they live as long as the context. */
typedef struct {
  koi__compiled *vm, *fm;
  unsigned ncolor;
  WGPUTextureFormat color[KOIW_MAX_COLOR_ATTACHMENTS];
  WGPUTextureFormat depth;
  uint32_t samples;
  WGPUPrimitiveState prim;
  WGPUDepthStencilState ds;
  WGPUMultisampleState ms;
  int blended[KOIW_MAX_COLOR_ATTACHMENTS];
  WGPUBlendState blend[KOIW_MAX_COLOR_ATTACHMENTS];
  WGPUColorWriteMask mask[KOIW_MAX_COLOR_ATTACHMENTS];
} koi__pkey;

typedef struct koi__rpipe {
  struct koi__rpipe *next;
  koi__pkey key;
  WGPURenderPipeline pipe;
} koi__rpipe;

void koi__release_render(koi_context *c) {
  while (c->rpipes) {
    koi__rpipe *p = c->rpipes;
    c->rpipes = p->next;
    wgpuRenderPipelineRelease(p->pipe);
    free(p);
  }
  if (c->empty_bg) wgpuBindGroupRelease(c->empty_bg);
  if (c->empty_bgl) wgpuBindGroupLayoutRelease(c->empty_bgl);
  c->empty_bg = NULL;
  c->empty_bgl = NULL;
}

/* Bind groups in a draw's pipeline layout. */
static unsigned koi__draw_groups(const koi__compiled *vm, const koi__compiled *fm) {
  unsigned n = 0;
  for (unsigned g = 0; g < 4; ++g)
    if (vm->bgl[g] || (fm && fm->bgl[g])) n = g + 1;
  return n;
}

void koi__ensure_empty(koi_context *c) {
  if (c->empty_bgl) return;
  WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  c->empty_bgl = wgpuDeviceCreateBindGroupLayout(c->device, &ld);
  WGPUBindGroupDescriptor bd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  bd.layout = c->empty_bgl;
  c->empty_bg = wgpuDeviceCreateBindGroup(c->device, &bd);
}

/* Vertex formats by name, in WGPUVertexFormat order from Uint8 (1). */
static const char *const koi__vformats[] = {
    "uint8",   "uint8x2",   "uint8x4",   "sint8",     "sint8x2",   "sint8x4",   "unorm8",    "unorm8x2",
    "unorm8x4", "snorm8",   "snorm8x2",  "snorm8x4",  "uint16",    "uint16x2",  "uint16x4",  "sint16",
    "sint16x2", "sint16x4", "unorm16",   "unorm16x2", "unorm16x4", "snorm16",   "snorm16x2", "snorm16x4",
    "float16", "float16x2", "float16x4", "float32",   "float32x2", "float32x3", "float32x4", "uint32",
    "uint32x2", "uint32x3", "uint32x4",  "sint32",    "sint32x2",  "sint32x3",  "sint32x4",  "unorm10_10_10_2",
    "unorm8x4_bgra", "snorm10_10_10_2"};
static WGPUVertexFormat koi__vertex_format(const char *name) {
  for (unsigned i = 0; i < sizeof koi__vformats / sizeof *koi__vformats; ++i)
    if (!strcmp(koi__vformats[i], name)) return (WGPUVertexFormat)(i + 1);
  return (WGPUVertexFormat)0;
}

#ifdef __EMSCRIPTEN__
/* Browsers that predate a vertex format throw a TypeError from
 * createRenderPipeline (Firefox 162: snorm10-10-10-2). Probe each format
 * once with a throwaway pipeline inside an error scope. */
EM_JS(int, koi__js_vertex_format_ok, (WGPUDevice dev, const char *name), {
  var d = WebGPU.getJsObject(dev);
  var ok = 1;
  d.pushErrorScope("validation");
  try {
    d.createRenderPipeline({layout: "auto", vertex: {module: d.createShaderModule({code: ""}), buffers: [
      {arrayStride: 16, attributes: [{format: UTF8ToString(name), offset: 0, shaderLocation: 0}]}]}});
  } catch (e) {
    ok = 0;
  }
  d.popErrorScope();
  return ok;
});
static int koi__vertex_format_ok(koi_context *c, WGPUVertexFormat f) {
  static signed char known[sizeof koi__vformats / sizeof *koi__vformats];
  if (f < 1 || f > sizeof known) return 1;
  if (!known[f - 1]) {
    char js[32];
    snprintf(js, sizeof js, "%s", koi__vformats[f - 1]);
    for (char *q = js; *q; ++q)
      if (*q == '_') *q = '-';
    known[f - 1] = koi__js_vertex_format_ok(c->device, js) ? 1 : -1;
  }
  return known[f - 1] > 0;
}
#else
static int koi__vertex_format_ok(koi_context *c, WGPUVertexFormat f) {
  (void)c, (void)f;
  return 1;
}
#endif

static int koi__blendable(koi_context *c, WGPUTextureFormat f) {
  const koi__format *i = koi__format_info(f);
  if (!i) return 1;
  return i->kind == 'f' || (i->kind == 'u' && wgpuDeviceHasFeature(c->device, WGPUFeatureName_Float32Blendable));
}

static WGPURenderPipeline koi__get_render_pipeline(koi_context *c, koi__rpass *pass, const koiw_draw_config *cfg,
                                              koi__bound_stage *vs, koi__compiled *vm, koi__bound_stage *fs, koi__compiled *fm,
                                              koi_result *r) {
  koi__pkey key;
  memset(&key, 0, sizeof key);
  key.vm = vm;
  key.fm = fm;
  key.ncolor = fm ? pass->ncolor : 0;
  for (unsigned i = 0; i < key.ncolor; ++i) key.color[i] = pass->color[i];
  key.depth = pass->depth;
  key.samples = pass->samples;
  key.prim = cfg->primitive;
  key.prim.nextInChain = NULL;
  if (pass->depth) {
    key.ds = cfg->depth_stencil;
    key.ds.nextInChain = NULL;
    key.ds.format = pass->depth;
    if (!koi__has_depth(pass->depth)) {
      key.ds.depthWriteEnabled = WGPUOptionalBool_Undefined;
      key.ds.depthCompare = WGPUCompareFunction_Undefined;
    } else if (!key.ds.depthCompare) key.ds.depthCompare = WGPUCompareFunction_Always;
    if (!key.ds.stencilReadMask) key.ds.stencilReadMask = 0xFFFFFFFF;
    if (!key.ds.stencilWriteMask) key.ds.stencilWriteMask = 0xFFFFFFFF;
  }
  key.ms = cfg->multisample;
  key.ms.nextInChain = NULL;
  key.ms.count = pass->samples;
  if (!key.ms.mask) key.ms.mask = 0xFFFFFFFF;
  const koi__kernel *fk = fs ? fs->k : NULL;
  for (unsigned i = 0; i < key.ncolor; ++i) {
    const WGPUBlendState *b = cfg->color[i].blend;
    if (!b && cfg->blend && koi__blendable(c, pass->color[i])) b = cfg->blend;
    if (b) {
      key.blended[i] = 1;
      key.blend[i] = *b;
    }
    WGPUColorWriteMask m = cfg->color[i].write_mask;
    key.mask[i] = i >= fk->ntargets || m == KOIW_COLOR_WRITE_NONE ? WGPUColorWriteMask_None
                  : m ? m
                      : WGPUColorWriteMask_All;
  }
  for (koi__rpipe *p = c->rpipes; p; p = p->next)
    if (!memcmp(&p->key, &key, sizeof key)) return p->pipe;

  /* Layout: each stage's groups (vertex 0-1 and fragment 2-3, or those
   * chosen with koiw_binding), which koi__draw checked are disjoint. */
  koi__ensure_empty(c);
  WGPUBindGroupLayout bgl[4];
  unsigned ngroups = koi__draw_groups(vm, fm);
  for (unsigned g = 0; g < 4; ++g)
    bgl[g] = vm->bgl[g] ? vm->bgl[g] : fm && fm->bgl[g] ? fm->bgl[g] : c->empty_bgl;
  WGPUVertexBufferLayout vbl[KOI__MAX_VERTEX_BUFFERS];
  WGPUVertexAttribute va[64];
  unsigned nva = 0, nvb = 0;
  memset(vbl, 0, sizeof vbl);
  const koi__kernel *vk = vs->k;
  for (unsigned i = 0; i < vk->nparams; ++i) {
    const koi__param *p = &vk->params[i];
    if (p->kind != KOI__PARAM_VERTEX && p->kind != KOI__PARAM_INSTANCE) continue;
    WGPUVertexBufferLayout *l = &vbl[p->offset];
    l->stepMode = p->kind == KOI__PARAM_INSTANCE ? WGPUVertexStepMode_Instance : WGPUVertexStepMode_Vertex;
    l->arrayStride = p->size;
    l->attributes = va + nva;
    for (unsigned j = 0; j < p->nattrs; ++j) {
      if (nva == sizeof va / sizeof *va) {
        *r = koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "shader %s has too many vertex attributes", vk->name);
        return NULL;
      }
      WGPUVertexAttribute *a = &va[nva++];
      memset(a, 0, sizeof *a);
      a->format = koi__vertex_format(p->attrs[j].format);
      if (!koi__vertex_format_ok(c, a->format)) {
        *r = koi__fail(KOI_ERROR_UNSUPPORTED, "shader %s: vertex format %s is not supported here", vk->name,
                     p->attrs[j].format);
        return NULL;
      }
      a->offset = p->attrs[j].offset;
      a->shaderLocation = p->attrs[j].location;
      l->attributeCount++;
    }
    if (p->offset + 1 > nvb) nvb = p->offset + 1;
  }
  koi__push_scope(c);
  WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
  pld.bindGroupLayoutCount = ngroups;
  pld.bindGroupLayouts = bgl;
  WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(c->device, &pld);
  WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
  char label[256];
  snprintf(label, sizeof label, "%s/%s", vk->name, fk ? fk->name : "-");
  pd.label = KOI__SV(label);
  pd.layout = pl;
  pd.vertex.module = vm->mod;
  pd.vertex.entryPoint = KOI__SV("koi_main");
  pd.vertex.bufferCount = nvb;
  pd.vertex.buffers = vbl;
  pd.primitive = key.prim;
  pd.depthStencil = pass->depth ? &key.ds : NULL;
  pd.multisample = key.ms;
  WGPUColorTargetState ct[KOIW_MAX_COLOR_ATTACHMENTS];
  WGPUFragmentState fst = WGPU_FRAGMENT_STATE_INIT;
  if (fm) {
    for (unsigned i = 0; i < key.ncolor; ++i) {
      WGPUColorTargetState x = WGPU_COLOR_TARGET_STATE_INIT;
      x.format = key.color[i];
      x.blend = key.blended[i] ? &key.blend[i] : NULL;
      x.writeMask = key.mask[i];
      ct[i] = x;
    }
    fst.module = fm->mod;
    fst.entryPoint = KOI__SV("koi_main");
    fst.targetCount = key.ncolor;
    fst.targets = ct;
    pd.fragment = &fst;
  }
  WGPURenderPipeline pipe = wgpuDeviceCreateRenderPipeline(c->device, &pd);
  wgpuPipelineLayoutRelease(pl);
  char msg[512];
  snprintf(msg, sizeof msg, "koiw_draw %s", label);
  *r = koi__pop_scope_now(c, KOI_ERROR_VALIDATION, msg);
  if (*r != KOI_SUCCESS) {
    if (pipe) wgpuRenderPipelineRelease(pipe);
    return NULL;
  }
  koi__rpipe *e = malloc(sizeof *e);
  if (!e) {
    wgpuRenderPipelineRelease(pipe);
    *r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  e->key = key;
  e->pipe = pipe;
  e->next = c->rpipes;
  c->rpipes = e;
  return pipe;
}

/* ------------------------------------------------------------- draws */
typedef struct {
  const koi__kernel *k;
  void *ptrs[KOI__MAX_BINDINGS + KOI__MAX_VERTEX_BUFFERS];
  void *handles[KOI__MAX_HANDLES];
  unsigned char *args;
} koi__shader_call;

static _Thread_local struct {
  int active, mode, n;
  const koiw_draw_config *cfg;
  const void *vcfg; /* koiv_draw, koim_draw: its config */
  int vk;           /* koiv_draw */
  int mt;           /* koim_draw */
  int gl;           /* koigles20_draw */
  koi__shader_call call[5]; /* vertex, [tessellation control, evaluation,] [geometry,] fragment */
  koi_result err;
} koi__tls_draw;

void koi__draw_start(const koiw_draw_config *config, int mode) {
  koi__tls_draw.active = 1;
  koi__tls_draw.mode = mode;
  koi__tls_draw.n = 0;
  koi__tls_draw.cfg = config;
  koi__tls_draw.vk = 0;
  koi__tls_draw.mt = 0;
  koi__tls_draw.gl = 0;
  koi__tls_draw.err = KOI_SUCCESS;
}
#ifdef KOI_VULKAN
static _Thread_local struct {
  int on; /* the draw is koiv_draw_mesh's */
  koi_dim3 groups;
} koiv__tls_mesh;
void koiv__draw_start(const koiv_draw_config *config, int mode) {
  koi__draw_start(NULL, mode);
  koi__tls_draw.vk = 1;
  koi__tls_draw.vcfg = config;
  koiv__tls_mesh.on = 0;
}
void koiv__draw_mesh_start(const koiv_draw_config *config, koi_dim3 groups) {
  koiv__draw_start(config, 0);
  koiv__tls_mesh.on = 1;
  koiv__tls_mesh.groups = groups;
}
#endif

int koi__in_draw(const koi__kernel *k) {
  if (!koi__tls_draw.active) return 0;
  if (koi__tls_draw.err == KOI_SUCCESS)
    koi__tls_draw.err = koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_draw: %s is a kernel, not a shader", k->name);
  return 1;
}

void koi__shader_args(const koi__kernel *k, void *const *ptrs, const void *args, void *const *handles) {
  if (!koi__tls_draw.active) {
    koi__set_launch_result(koi__fail(KOI_ERROR_INVALID_VALUE, "%s is a shader; draw it with koiw_draw", k->name));
    return;
  }
  if (koi__tls_draw.err != KOI_SUCCESS) return;
  if (koi__tls_draw.n >= 5) {
    koi__tls_draw.err = koi__fail(KOI_ERROR_INTERNAL, "koiw_draw: too many shaders");
    return;
  }
  koi__shader_call *s = &koi__tls_draw.call[koi__tls_draw.n++];
  s->k = k;
  unsigned np = 0, nh = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    unsigned kind = k->params[i].kind;
    if (kind == KOI__PARAM_BUFFER || kind == KOI__PARAM_VERTEX || kind == KOI__PARAM_INSTANCE) {
      if (np < sizeof s->ptrs / sizeof *s->ptrs) s->ptrs[np] = ptrs[np];
      ++np;
    } else if (kind == KOI__PARAM_TEXTURE || kind == KOI__PARAM_STORAGE_TEXTURE || kind == KOI__PARAM_SAMPLER) {
      if (nh < KOI__MAX_HANDLES) s->handles[nh] = handles[nh];
      ++nh;
    }
  }
  free(s->args);
  s->args = malloc(k->args_size ? k->args_size : 1);
  if (!s->args) {
    koi__tls_draw.err = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    return;
  }
  if (k->args_size) memcpy(s->args, args, k->args_size);
}

static void koi__set_groups(koi_context *c, WGPURenderPassEncoder pe, koi__bound_stage *vs, koi__compiled *vm,
                           koi__bound_stage *fs, koi__compiled *fm) {
  WGPUBindGroup bv[4], bf[4] = {NULL, NULL, NULL, NULL};
  koi__make_groups(c, vs, vm, bv);
  if (fs) koi__make_groups(c, fs, fm, bf);
  unsigned n = koi__draw_groups(vm, fm);
  for (unsigned g = 0; g < n; ++g)
    wgpuRenderPassEncoderSetBindGroup(pe, g, bv[g] ? bv[g] : bf[g] ? bf[g] : c->empty_bg, 0, NULL);
  koi__release_groups(vs, bv);
  if (fs) koi__release_groups(fs, bf);
}

/* pass: the target formats; ca, da: the attachments of an implicit pass
 * (NULL: the program's pass). */
static koi_result koi__draw(koi_context *c, int mode, koi__rpass *pass, WGPURenderPassColorAttachment *ca,
                          WGPURenderPassDepthStencilAttachment *da, const koiw_draw_config *cfg) {
  if (c->lost) return koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  if (c->assert_failed) return koi__fail(KOI_ERROR_DEVICE_ASSERT, "%s (koi_get_last_error clears it)", c->assert_msg);
  int nshaders = mode == 2 ? 1 : 2;
  if (koi__tls_draw.n != nshaders) return koi__fail(KOI_ERROR_INTERNAL, "koiw_draw: shader arguments missing");
  const koi__kernel *vk = koi__tls_draw.call[0].k, *fk = mode == 2 ? NULL : koi__tls_draw.call[1].k;
  if (vk->stage != KOI__STAGE_VERTEX)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_draw: %s is not a __vertex__ shader", vk->name);
  if (fk && fk->stage != KOI__STAGE_FRAGMENT)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_draw: %s is not a __fragment__ shader", fk->name);
  if (fk && strcmp(vk->io_type, fk->io_type))
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_draw: %s outputs %s, but %s takes %s", vk->name, vk->io_type,
                   fk->name, fk->io_type);
  koi__bound_stage *st = malloc(2 * sizeof *st);
  if (!st) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  koi__bound_stage *vs = &st[0], *fs = fk ? &st[1] : NULL;
  unsigned char *vargs = malloc(vk->args_size + 1), *fargs = malloc((fk ? fk->args_size : 0) + 1);
  koi_result r = vargs && fargs ? KOI_SUCCESS : koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  koi__compiled *vm = NULL, *fm = NULL;
  if (r == KOI_SUCCESS)
    r = koi__resolve_stage(c, vk, koi__tls_draw.call[0].ptrs, koi__tls_draw.call[0].args, koi__tls_draw.call[0].handles, 0, vs, vargs);
  if (r == KOI_SUCCESS && fk)
    r = koi__resolve_stage(c, fk, koi__tls_draw.call[1].ptrs, koi__tls_draw.call[1].args, koi__tls_draw.call[1].handles, 0, fs, fargs);
  if (r == KOI_SUCCESS) vm = koi__get_module(c, vs, &r);
  if (r == KOI_SUCCESS && fk) fm = koi__get_module(c, fs, &r);
  for (unsigned g = 0; r == KOI_SUCCESS && fm && g < 4; ++g)
    if (vm->bgl[g] && fm->bgl[g])
      r = koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_draw: %s and %s both use bind group %u (choose other groups with "
                   "koiw_binding)", vk->name, fk->name, g);
  WGPURenderPipeline pipe = NULL;
  if (r == KOI_SUCCESS) pipe = koi__get_render_pipeline(c, pass, cfg, vs, vm, fs, fm, &r);
  /* Index and indirect buffers. */
  koi__alloc *ia = NULL, *ind = NULL;
  size_t ioff = 0, indoff = 0;
  WGPUIndexFormat ifmt = cfg->index_format ? cfg->index_format : WGPUIndexFormat_Uint32;
  if (r == KOI_SUCCESS && cfg->indices) {
    ia = koi__lookup(c, cfg->indices, &ioff);
    if (!ia) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_draw: indices (%p) is not a device pointer", cfg->indices);
    else if (ioff % (ifmt == WGPUIndexFormat_Uint16 ? 2 : 4))
      r = koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_draw: indices is not aligned to its index format");
  }
  if (r == KOI_SUCCESS && cfg->indirect) {
    ind = koi__lookup(c, cfg->indirect, &indoff);
    if (!ind) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_draw: indirect (%p) is not a device pointer", cfg->indirect);
    else if (indoff % 4) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_draw: indirect is not 4-byte aligned");
  }
  if (r == KOI_SUCCESS && mode != 1) {
    koi__push_scope(c);
    WGPURenderPassEncoder pe = ca ? koi__implicit_pass(c, pass, ca, da, cfg) : koi__cmd.rp->pass;
    const koiw_viewport *v = &cfg->viewport;
    if (v->width > 0) {
      int dz = v->min_depth == 0 && v->max_depth == 0;
      wgpuRenderPassEncoderSetViewport(pe, v->x, v->y, v->width, v->height, dz ? 0 : v->min_depth, dz ? 1 : v->max_depth);
      if (ca) koi__cmd.rp->vp_set = 1;
    }
    if (cfg->scissor.width > 0) {
      wgpuRenderPassEncoderSetScissorRect(pe, cfg->scissor.x, cfg->scissor.y, cfg->scissor.width, cfg->scissor.height);
      if (ca) koi__cmd.rp->sc_set = 1;
    }
    WGPUColor bc = cfg->blend_constant;
    if (ca || cfg->stencil_reference) wgpuRenderPassEncoderSetStencilReference(pe, cfg->stencil_reference);
    if (ca || bc.r || bc.g || bc.b || bc.a) wgpuRenderPassEncoderSetBlendConstant(pe, &bc);
    wgpuRenderPassEncoderSetPipeline(pe, pipe);
    koi__set_groups(c, pe, vs, vm, fs, fm);
    for (unsigned i = 0; i < vs->nvb; ++i)
      if (vs->vb[i].buf) wgpuRenderPassEncoderSetVertexBuffer(pe, i, vs->vb[i].buf, vs->vb[i].off, WGPU_WHOLE_SIZE);
    uint32_t inst = cfg->instance_count ? cfg->instance_count : 1;
    if (ia) wgpuRenderPassEncoderSetIndexBuffer(pe, ia->buf, ifmt, ioff, WGPU_WHOLE_SIZE);
    if (ind) {
      if (ia) wgpuRenderPassEncoderDrawIndexedIndirect(pe, ind->buf, indoff);
      else wgpuRenderPassEncoderDrawIndirect(pe, ind->buf, indoff);
    } else if (ia) {
      wgpuRenderPassEncoderDrawIndexed(pe, cfg->index_count, inst, 0, cfg->base_vertex, cfg->first_instance);
    } else {
      wgpuRenderPassEncoderDraw(pe, cfg->vertex_count, inst, cfg->first_vertex, cfg->first_instance);
    }
    koi__pop_scope_async(c);
  }
  free(vargs);
  free(fargs);
  free(st);
  return r;
}

koi_result koi__draw_finish(void) {
  int mode = koi__tls_draw.mode;
  const koiw_draw_config *cfg = koi__tls_draw.cfg;
  koi_result r = koi__tls_draw.err;
  koi__tls_draw.active = 0;
  if (r != KOI_SUCCESS) return r;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  if (koi__tls_draw.vk) {
#ifdef KOI_VULKAN
    if (c->vk) {
      pthread_mutex_lock(&c->lock);
      r = koiv__draw(c, mode, koi__tls_draw.vcfg);
      pthread_mutex_unlock(&c->lock);
      return r;
    }
#endif
    return koi__fail(KOI_ERROR_UNSUPPORTED, "koiv_draw needs a Vulkan context");
  }
  if (koi__tls_draw.mt) {
#ifdef KOI_METAL
    if (c->mt) {
      pthread_mutex_lock(&c->lock);
      r = koim__draw(c, mode, koi__tls_draw.vcfg);
      pthread_mutex_unlock(&c->lock);
      return r;
    }
#endif
    return koi__fail(KOI_ERROR_UNSUPPORTED, "koim_draw needs a Metal context");
  }
  if (koi__tls_draw.gl) {
#ifdef KOI_GLES20
    if (c->gl) {
      pthread_mutex_lock(&c->lock);
      r = koigles20__draw(c, mode, koi__tls_draw.vcfg);
      pthread_mutex_unlock(&c->lock);
      return r;
    }
#endif
    return koi__fail(KOI_ERROR_UNSUPPORTED, "koigles20_draw needs an OpenGL ES 2.0 context");
  }
  if (c->gl) return koi__fail(KOI_ERROR_UNSUPPORTED, "koiw_draw is WebGPU-only (this is an OpenGL ES 2.0 context; use "
                              "koigles20_draw)");
  if (c->host) return koi__fail(KOI_ERROR_UNSUPPORTED, "koiw_draw is not supported on a CPU context");
  if (c->vk) return koi__fail(KOI_ERROR_UNSUPPORTED, "koiw_draw is WebGPU-only (this is a Vulkan context; use koiv_draw)");
  if (c->mt) return koi__fail(KOI_ERROR_UNSUPPORTED, "koiw_draw is WebGPU-only (this is a Metal context)");
  koiw_draw_config zero;
  if (!cfg) {
    memset(&zero, 0, sizeof zero);
    cfg = &zero;
  }
  int targets = cfg->color[0].view || cfg->depth.view;
  koi__rpass t;
  WGPURenderPassColorAttachment ca[KOIW_MAX_COLOR_ATTACHMENTS];
  WGPURenderPassDepthStencilAttachment da;
  pthread_mutex_lock(&c->lock);
  if ((r = koi__cmd_prep(c, KOI__CMD_USE, "koiw_draw")) != KOI_SUCCESS) {
  } else if (targets) {
    if (koi__cmd.rp && !koi__cmd.rp->begun)
      r = koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_draw: the program's render pass is current, so the config can't name "
                                           "targets");
    else if ((r = koi__pass_formats(c, cfg, &t, ca, &da, "koiw_draw")) == KOI_SUCCESS)
      r = koi__draw(c, mode, &t, ca, &da, cfg);
  } else if (!koi__cmd.rp || koi__cmd.rp->begun) {
    r = koi__fail(KOI_ERROR_INVALID_VALUE, "koiw_draw: the config names no targets (.color, .depth) and no render pass of "
                                         "the program is current (koiw_set_render_pass)");
  } else {
    r = koi__draw(c, mode, koi__cmd.rp, NULL, NULL, cfg);
  }
  if (r == KOI_SUCCESS && mode != 1 && targets) koi__cmd_done(c);
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* ------------------------------------------------------------- runtime: arena
 * koi_arena_allocator: allocation inside an arena from device code.
 *
 * The state is a 16-byte device allocation of four u32 words: the next free
 * byte and the end of the arena, as offsets from the start of the arena's
 * allocation (what device code's arena pointers hold), and the start offset
 * for koi_arena_allocator_reset. Device code allocates with one atomicAdd
 * on the first word (see koi_arena_alloc in device/emitter.cpp). */

koi_result koi_arena_allocator_create(void *arena, size_t size, koi_arena_allocator *out) {
  koi_result r = KOI_SUCCESS;
  if (!out) return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_arena_allocator_create: out is NULL");
  memset(out, 0, sizeof *out);
  koi_context *c = koi__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  size_t off = 0;
  koi__alloc *a = koi__lookup(c, arena, &off);
  size_t asize = a ? a->size : 0;
#ifdef KOI_VULKAN
  if (c->vk && koiv__alloc_info(c, arena, &off, &asize)) a = (koi__alloc *)1; /* (only tested for NULL) */
#endif
#ifdef KOI_METAL
  if (c->mt && koim__alloc_info(c, arena, &off, &asize)) a = (koi__alloc *)1;
#endif
  pthread_mutex_unlock(&c->lock);
  if (!a) return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_arena_allocator_create: %p is not a device pointer", arena);
  if (off % 16) return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_arena_allocator_create: the arena must be 16-byte aligned");
  if (size > asize - off)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_arena_allocator_create: %zu bytes at offset %zu overrun a %zu-byte allocation",
                   size, off, asize);
  if (off + size > 0xfffffff0u)
    return koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "koi_arena_allocator_create: arenas are limited to 4 GiB");
  unsigned *state;
  if ((r = koi_malloc((void **)&state, 16)) != KOI_SUCCESS) return r;
  uint32_t init[4] = {(uint32_t)off, (uint32_t)(off + size), (uint32_t)off, 0};
  if ((r = koi_memcpy(state, init, sizeof init)) != KOI_SUCCESS) {
    koi_free(state);
    return r;
  }
  out->arena = arena;
  out->state = state;
  return KOI_SUCCESS;
}

koi_result koi_arena_allocator_reset(const koi_arena_allocator *a) {
  if (!a || !a->state) return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_arena_allocator_reset: no allocator");
  /* A device-side copy of the start word over the next-free word, so it can
   * be recorded; WebGPU can't copy within one buffer, so through a scratch
   * buffer. */
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
#ifdef KOI_VULKAN
  if (c->vk) return koiv__arena_reset(c, a->state);
#endif
#ifdef KOI_METAL
  if (c->mt) return koim__arena_reset(c, a->state);
#endif
  pthread_mutex_lock(&c->lock);
  size_t off;
  koi__alloc *s = koi__lookup(c, a->state, &off);
  if ((r = koi__cmd_prep(c, KOI__CMD_RECORD, "koi_arena_allocator_reset")) != KOI_SUCCESS) {
  } else if (!s) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_arena_allocator_reset: the allocator's state was freed");
  else if (c->lost) r = koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if (c->host) a->state[0] = a->state[2];
  else {
    koi__push_scope(c);
    WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
    d.size = 4;
    d.usage = WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
    WGPUBuffer t = wgpuDeviceCreateBuffer(c->device, &d);
    WGPUCommandEncoder e = koi__cmd_encoder(c);
    wgpuCommandEncoderCopyBufferToBuffer(e, s->buf, off + 8, t, 0, 4);
    wgpuCommandEncoderCopyBufferToBuffer(e, t, 0, s->buf, off, 4);
    wgpuBufferRelease(t);
    koi__pop_scope_async(c);
    koi__cmd_done(c);
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

koi_result koi_arena_allocator_used(const koi_arena_allocator *a, size_t *used) {
  if (!a || !a->state || !used) return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_arena_allocator_used: NULL argument");
  uint32_t s[4];
  koi_result r = koi_memcpy(s, a->state, sizeof s);
  if (r != KOI_SUCCESS) return r;
  /* Failed allocations still advance the counter. */
  *used = (size_t)((s[0] < s[1] ? s[0] : s[1]) - s[2]);
  return KOI_SUCCESS;
}

koi_result koi_arena_allocator_destroy(koi_arena_allocator *a) {
  if (!a) return KOI_SUCCESS;
  koi_result r = koi_free(a->state);
  a->state = NULL;
  a->arena = NULL;
  return r;
}

/* The host body of koi_arena_alloc, which kernels run on CPU contexts
 * (where the state is host memory), like the device version. */
void *koi_arena_alloc(koi_arena_allocator a, unsigned size) {
  if (!a.state) return NULL;
  unsigned sz = (size + 15u) & ~15u;
  unsigned o = __atomic_fetch_add(&a.state[0], sz, __ATOMIC_RELAXED);
  unsigned end = __atomic_load_n(&a.state[1], __ATOMIC_RELAXED);
  if (o > end || sz > end - o) return NULL;
  return (char *)a.arena - a.state[2] + o;
}

/* ------------------------------------------------------------- runtime: cpu
 * the CPU runtime: contexts whose kernels run on the host.
 *
 * A launch calls the kernel's host body (koi__kernel.host, a thunk in the
 * launch stub) once per invocation, with the built-ins set in thread-local
 * variables (the builtins section). Launches are synchronous: they finish before
 * koi_launch returns, so copies, events and synchronization need no queue.
 *
 * Workgroups run in parallel on a thread pool natively and one at a time on
 * wasm. Invocations of a workgroup run one after another, unless the kernel
 * may reach a barrier (KOI__BARRIER): then each invocation is a fiber, and a
 * barrier switches to the next one. Fibers are ucontext natively and
 * Emscripten fibers under Asyncify. Under JSPI, where Emscripten fibers do
 * not work, each invocation is its own call into wasm through
 * WebAssembly.promising (koi__jspi_invocation), with its own C stack, and a
 * barrier awaits a promise that is resolved when all have arrived.
 *
 * Under Asyncify, a fiber switch unwinds the C stack up to the JS that
 * called into wasm. If that were main, Emscripten would lose main's return
 * and never exit, so a launch with barriers sleeps (main unwinds as for any
 * blocking call) and JS runs its workgroups through another export,
 * koi__asyncify_run, before waking main.
 *
 * __workgroup__ variables are thread-local in the host pass, all in the
 * section koi_wg (koi.h), so a workgroup starts them at zero as on a GPU by
 * clearing that section: directly on wasm, and natively in this thread's
 * copy of the TLS block, found with dl_iterate_phdr (ELF) or from an anchor
 * variable in the section (Mach-O). */

void koi__set_invocation(const unsigned wg[3], const unsigned wid[3], const unsigned nwg[3], unsigned lidx);

#define KOI__FIBER_STACK (256 * 1024)

typedef struct koi__job {
  const koi__kernel *k;
  const void *frame;
  unsigned g[3], total;
  unsigned next; /* next workgroup (atomic) */
} koi__job;

/* ------------------------------------------------------------- fibers */
#ifndef __EMSCRIPTEN__
/* ---- BEGIN GENERATED minicoro: tools/gen-minicoro.py writes this region; do not edit ---- */
/* minicoro, https://github.com/edubart/minicoro at 02dad0f8b7cb
 * (Eduardo Bart; public domain or MIT No Attribution, below), with its
 * names prefixed koi__. */
#define KOI__MCO_API static __attribute__((unused))
#define KOI__MCO_NO_DEBUG
#define KOI__MINICORO_IMPL
#ifndef KOI__MINICORO_H
#define KOI__MINICORO_H

#ifdef __cplusplus
extern "C" {
#endif

/* Public API qualifier. */
#ifndef KOI__MCO_API
#define KOI__MCO_API extern
#endif

/* Size of coroutine storage buffer. */
#ifndef KOI__MCO_DEFAULT_STORAGE_SIZE
#define KOI__MCO_DEFAULT_STORAGE_SIZE 1024
#endif

#include <stddef.h> /* for size_t */

/* ---------------------------------------------------------------------------------------------- */

/* Coroutine states. */
typedef enum koi__mco_state {
  KOI__MCO_DEAD = 0,  /* The coroutine has finished normally or was uninitialized before finishing. */
  KOI__MCO_NORMAL,    /* The coroutine is active but not running (that is, it has resumed another coroutine). */
  KOI__MCO_RUNNING,   /* The coroutine is active and running. */
  KOI__MCO_SUSPENDED  /* The coroutine is suspended (in a call to yield, or it has not started running yet). */
} koi__mco_state;

/* Coroutine result codes. */
typedef enum koi__mco_result {
  KOI__MCO_SUCCESS = 0,
  KOI__MCO_GENERIC_ERROR,
  KOI__MCO_INVALID_POINTER,
  KOI__MCO_INVALID_COROUTINE,
  KOI__MCO_NOT_SUSPENDED,
  KOI__MCO_NOT_RUNNING,
  KOI__MCO_MAKE_CONTEXT_ERROR,
  KOI__MCO_SWITCH_CONTEXT_ERROR,
  KOI__MCO_NOT_ENOUGH_SPACE,
  KOI__MCO_OUT_OF_MEMORY,
  KOI__MCO_INVALID_ARGUMENTS,
  KOI__MCO_INVALID_OPERATION,
  KOI__MCO_STACK_OVERFLOW
} koi__mco_result;

/* Coroutine structure. */
typedef struct koi__mco_coro koi__mco_coro;
struct koi__mco_coro {
  void* context;
  koi__mco_state state;
  void (*func)(koi__mco_coro* co);
  koi__mco_coro* prev_co;
  void* user_data;
  size_t coro_size;
  void* allocator_data;
  void (*dealloc_cb)(void* ptr, size_t size, void* allocator_data);
  void* stack_base; /* Stack base address, can be used to scan memory in a garbage collector. */
  size_t stack_size;
  unsigned char* storage;
  size_t bytes_stored;
  size_t storage_size;
  void* asan_prev_stack; /* Used by address sanitizer. */
  void* tsan_prev_fiber; /* Used by thread sanitizer. */
  void* tsan_fiber; /* Used by thread sanitizer. */
  size_t magic_number; /* Used to check stack overflow. */
};

/* Structure used to initialize a coroutine. */
typedef struct koi__mco_desc {
  void (*func)(koi__mco_coro* co); /* Entry point function for the coroutine. */
  void* user_data;            /* Coroutine user data, can be get with `koi__mco_get_user_data`. */
  /* Custom allocation interface. */
  void* (*alloc_cb)(size_t size, void* allocator_data); /* Custom allocation function. */
  void  (*dealloc_cb)(void* ptr, size_t size, void* allocator_data);     /* Custom deallocation function. */
  void* allocator_data;       /* User data pointer passed to `alloc`/`dealloc` allocation functions. */
  size_t storage_size;        /* Coroutine storage size, to be used with the storage APIs. */
  /* These must be initialized only through `koi__mco_init_desc`. */
  size_t coro_size;           /* Coroutine structure size. */
  size_t stack_size;          /* Coroutine stack size. */
} koi__mco_desc;

/* Coroutine functions. */
KOI__MCO_API koi__mco_desc koi__mco_desc_init(void (*func)(koi__mco_coro* co), size_t stack_size);  /* Initialize description of a coroutine. When stack size is 0 then KOI__MCO_DEFAULT_STACK_SIZE is used. */
KOI__MCO_API koi__mco_result koi__mco_init(koi__mco_coro* co, koi__mco_desc* desc);                      /* Initialize the coroutine. */
KOI__MCO_API koi__mco_result koi__mco_uninit(koi__mco_coro* co);                                    /* Uninitialize the coroutine, may fail if it's not dead or suspended. */
KOI__MCO_API koi__mco_result koi__mco_create(koi__mco_coro** out_co, koi__mco_desc* desc);               /* Allocates and initializes a new coroutine. */
KOI__MCO_API koi__mco_result koi__mco_destroy(koi__mco_coro* co);                                   /* Uninitialize and deallocate the coroutine, may fail if it's not dead or suspended. */
KOI__MCO_API koi__mco_result koi__mco_resume(koi__mco_coro* co);                                    /* Starts or continues the execution of the coroutine. */
KOI__MCO_API koi__mco_result koi__mco_yield(koi__mco_coro* co);                                     /* Suspends the execution of a coroutine. */
KOI__MCO_API koi__mco_state koi__mco_status(koi__mco_coro* co);                                     /* Returns the status of the coroutine. */
KOI__MCO_API void* koi__mco_get_user_data(koi__mco_coro* co);                                  /* Get coroutine user data supplied on coroutine creation. */

/* Storage interface functions, used to pass values between yield and resume. */
KOI__MCO_API koi__mco_result koi__mco_push(koi__mco_coro* co, const void* src, size_t len); /* Push bytes to the coroutine storage. Use to send values between yield and resume. */
KOI__MCO_API koi__mco_result koi__mco_pop(koi__mco_coro* co, void* dest, size_t len);       /* Pop bytes from the coroutine storage. Use to get values between yield and resume. */
KOI__MCO_API koi__mco_result koi__mco_peek(koi__mco_coro* co, void* dest, size_t len);      /* Like `koi__mco_pop` but it does not consumes the storage. */
KOI__MCO_API size_t koi__mco_get_bytes_stored(koi__mco_coro* co);                      /* Get the available bytes that can be retrieved with a `koi__mco_pop`. */
KOI__MCO_API size_t koi__mco_get_storage_size(koi__mco_coro* co);                      /* Get the total storage size. */

/* Misc functions. */
KOI__MCO_API koi__mco_coro* koi__mco_running(void);                        /* Returns the running coroutine for the current thread. */
KOI__MCO_API const char* koi__mco_result_description(koi__mco_result res); /* Get the description of a result. */

#ifdef __cplusplus
}
#endif

#endif /* KOI__MINICORO_H */

#ifdef KOI__MINICORO_IMPL

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------------------------------------- */

/* Minimum stack size when creating a coroutine. */
#ifndef KOI__MCO_MIN_STACK_SIZE
#define KOI__MCO_MIN_STACK_SIZE 32768
#endif

/* Default stack size when creating a coroutine. */
#ifndef KOI__MCO_DEFAULT_STACK_SIZE
/* Use multiples of 64KB minus 8KB, because 8KB is reserved for coroutine internal structures. */
#ifdef KOI__MCO_USE_VMEM_ALLOCATOR
#define KOI__MCO_DEFAULT_STACK_SIZE 2040*1024 /* 2040KB, nearly the same stack size of a thread in x86_64 Linux. */
#else
#define KOI__MCO_DEFAULT_STACK_SIZE 56*1024 /* 56KB */
#endif
#endif

/* Number used only to assist checking for stack overflows. */
#define KOI__MCO_MAGIC_NUMBER 0x7E3CB1A9

/* Detect implementation based on OS, arch and compiler. */
#if !defined(KOI__MCO_USE_UCONTEXT) && !defined(KOI__MCO_USE_FIBERS) && !defined(KOI__MCO_USE_ASM) && !defined(KOI__MCO_USE_ASYNCIFY)
  #if defined(_WIN32)
    #if (defined(__GNUC__) && defined(__x86_64__)) || (defined(_MSC_VER) && defined(_M_X64))
      #define KOI__MCO_USE_ASM
    #else
      #define KOI__MCO_USE_FIBERS
    #endif
  #elif defined(__CYGWIN__) /* MSYS */
    #define KOI__MCO_USE_UCONTEXT
  #elif defined(__EMSCRIPTEN__)
    #define KOI__MCO_USE_FIBERS
  #elif defined(__wasm__)
    #define KOI__MCO_USE_ASYNCIFY
  #else
    #if __GNUC__ >= 3 /* Assembly extension supported. */
      #if defined(__x86_64__) || \
          defined(__i386) || defined(__i386__) || \
          defined(__ARM_EABI__) || defined(__aarch64__) || \
          defined(__riscv)
        #define KOI__MCO_USE_ASM
      #else
        #define KOI__MCO_USE_UCONTEXT
      #endif
    #else
      #define KOI__MCO_USE_UCONTEXT
    #endif
  #endif
#endif

#define KOI__MCO__UNUSED(x) (void)(x)

#if !defined(KOI__MCO_NO_DEBUG) && !defined(NDEBUG) && !defined(KOI__MCO_DEBUG)
#define KOI__MCO_DEBUG
#endif

#ifndef KOI__MCO_LOG
  #ifdef KOI__MCO_DEBUG
    #include <stdio.h>
    #define KOI__MCO_LOG(s) puts(s)
  #else
    #define KOI__MCO_LOG(s)
  #endif
#endif

#ifndef KOI__MCO_ASSERT
  #ifdef KOI__MCO_DEBUG
    #include <assert.h>
    #define KOI__MCO_ASSERT(c) assert(c)
  #else
    #define KOI__MCO_ASSERT(c)
  #endif
#endif

#ifndef KOI__MCO_THREAD_LOCAL
  #ifdef KOI__MCO_NO_MULTITHREAD
    #define KOI__MCO_THREAD_LOCAL
  #else
    #ifdef thread_local
      #define KOI__MCO_THREAD_LOCAL thread_local
    #elif __STDC_VERSION__ >= 201112 && !defined(__STDC_NO_THREADS__)
      #define KOI__MCO_THREAD_LOCAL _Thread_local
    #elif defined(_WIN32) && (defined(_MSC_VER) || defined(__ICL) ||  defined(__DMC__) ||  defined(__BORLANDC__))
      #define KOI__MCO_THREAD_LOCAL __declspec(thread)
    #elif defined(__GNUC__) || defined(__SUNPRO_C) || defined(__xlC__)
      #define KOI__MCO_THREAD_LOCAL __thread
    #else /* No thread local support, `koi__mco_running` will be thread unsafe. */
      #define KOI__MCO_THREAD_LOCAL
      #define KOI__MCO_NO_MULTITHREAD
    #endif
  #endif
#endif

#ifndef KOI__MCO_FORCE_INLINE
  #ifdef _MSC_VER
    #define KOI__MCO_FORCE_INLINE __forceinline
  #elif defined(__GNUC__)
    #if defined(__STRICT_ANSI__)
      #define KOI__MCO_FORCE_INLINE __inline__ __attribute__((always_inline))
    #else
      #define KOI__MCO_FORCE_INLINE inline __attribute__((always_inline))
    #endif
  #elif defined(__BORLANDC__) || defined(__DMC__) || defined(__SC__) || defined(__WATCOMC__) || defined(__LCC__) ||  defined(__DECC)
    #define KOI__MCO_FORCE_INLINE __inline
  #else /* No inline support. */
    #define KOI__MCO_FORCE_INLINE
  #endif
#endif

#ifndef KOI__MCO_NO_INLINE
  #ifdef __GNUC__
    #define KOI__MCO_NO_INLINE __attribute__((noinline))
  #elif defined(_MSC_VER)
    #define KOI__MCO_NO_INLINE __declspec(noinline)
  #else
    #define KOI__MCO_NO_INLINE
  #endif
#endif

#if defined(_WIN32) && (defined(KOI__MCO_USE_FIBERS) || defined(KOI__MCO_USE_VMEM_ALLOCATOR))
  #ifndef _WIN32_WINNT
    #define _WIN32_WINNT 0x0400
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#endif

#ifndef KOI__MCO_NO_DEFAULT_ALLOCATOR
  #if defined(KOI__MCO_USE_VMEM_ALLOCATOR) && defined(_WIN32)
    static void* koi__mco_alloc(size_t size, void* allocator_data) {
      KOI__MCO__UNUSED(allocator_data);
      return VirtualAlloc(NULL, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    }
    static void koi__mco_dealloc(void* ptr, size_t size, void* allocator_data) {
      KOI__MCO__UNUSED(allocator_data);
      KOI__MCO__UNUSED(size);
      int res = VirtualFree(ptr, 0, MEM_RELEASE);
      KOI__MCO__UNUSED(res);
      KOI__MCO_ASSERT(res != 0);
    }
  #elif defined(KOI__MCO_USE_VMEM_ALLOCATOR) /* POSIX virtual memory allocator */
    #include <sys/mman.h>
    static void* koi__mco_alloc(size_t size, void* allocator_data) {
      KOI__MCO__UNUSED(allocator_data);
      void *ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      return ptr != MAP_FAILED ? ptr : NULL;
    }
    static void koi__mco_dealloc(void* ptr, size_t size, void* allocator_data) {
      KOI__MCO__UNUSED(allocator_data);
      int res = munmap(ptr, size);
      KOI__MCO__UNUSED(res);
      KOI__MCO_ASSERT(res == 0);
    }
  #else /* C allocator */
    #ifndef KOI__MCO_ALLOC
      #include <stdlib.h>
      /* We use calloc() so we give a chance for the OS to reserve virtual memory without really using physical memory,
         calloc() also has the nice property of initializing the stack to zeros. */
      #define KOI__MCO_ALLOC(size) calloc(1, size)
      #define KOI__MCO_DEALLOC(ptr, size) free(ptr)
    #endif
    static void* koi__mco_alloc(size_t size, void* allocator_data) {
      KOI__MCO__UNUSED(allocator_data);
      return KOI__MCO_ALLOC(size);
    }
    static void koi__mco_dealloc(void* ptr, size_t size, void* allocator_data) {
      KOI__MCO__UNUSED(size);
      KOI__MCO__UNUSED(allocator_data);
      KOI__MCO_DEALLOC(ptr, size);
    }
  #endif /* KOI__MCO_USE_VMEM_ALLOCATOR */
#endif /* KOI__MCO_NO_DEFAULT_ALLOCATOR */

#if defined(__has_feature)
  #if __has_feature(address_sanitizer)
    #define KOI__MCO__USE_ASAN
  #endif
  #if __has_feature(thread_sanitizer)
    #define KOI__MCO__USE_TSAN
  #endif
#endif
#if defined(__SANITIZE_ADDRESS__)
  #define KOI__MCO__USE_ASAN
#endif
#if defined(__SANITIZE_THREAD__)
  #define KOI__MCO__USE_TSAN
#endif
#ifdef KOI__MCO__USE_ASAN
void __sanitizer_start_switch_fiber(void** fake_stack_save, const void *bottom, size_t size);
void __sanitizer_finish_switch_fiber(void* fake_stack_save, const void **bottom_old, size_t *size_old);
#endif
#ifdef KOI__MCO__USE_TSAN
void* __tsan_get_current_fiber(void);
void* __tsan_create_fiber(unsigned flags);
void __tsan_destroy_fiber(void* fiber);
void __tsan_switch_to_fiber(void* fiber, unsigned flags);
#endif

#include <string.h> /* For memcpy and memset. */

/* Utility for aligning addresses. */
static KOI__MCO_FORCE_INLINE size_t koi__mco__align_forward(size_t addr, size_t align) {
  return (addr + (align-1)) & ~(align-1);
}

/* Variable holding the current running coroutine per thread. */
static KOI__MCO_THREAD_LOCAL koi__mco_coro* koi__mco_current_co = NULL;

static KOI__MCO_FORCE_INLINE void koi__mco__prepare_jumpin(koi__mco_coro* co) {
  /* Set the old coroutine to normal state and update it. */
  koi__mco_coro* prev_co = koi__mco_running(); /* Must access through `koi__mco_running`. */
  KOI__MCO_ASSERT(co->prev_co == NULL);
  co->prev_co = prev_co;
  if(prev_co) {
    KOI__MCO_ASSERT(prev_co->state == KOI__MCO_RUNNING);
    prev_co->state = KOI__MCO_NORMAL;
  }
  koi__mco_current_co = co;
#ifdef KOI__MCO__USE_ASAN
  if(prev_co) {
    void* bottom_old = NULL;
    size_t size_old = 0;
    __sanitizer_finish_switch_fiber(prev_co->asan_prev_stack, (const void**)&bottom_old, &size_old);
    prev_co->asan_prev_stack = NULL;
  }
  __sanitizer_start_switch_fiber(&co->asan_prev_stack, co->stack_base, co->stack_size);
#endif
#ifdef KOI__MCO__USE_TSAN
  co->tsan_prev_fiber = __tsan_get_current_fiber();
  __tsan_switch_to_fiber(co->tsan_fiber, 0);
#endif
}

static KOI__MCO_FORCE_INLINE void koi__mco__prepare_jumpout(koi__mco_coro* co) {
  /* Switch back to the previous running coroutine. */
  /* KOI__MCO_ASSERT(koi__mco_running() == co); */
  koi__mco_coro* prev_co = co->prev_co;
  co->prev_co = NULL;
  if(prev_co) {
    /* KOI__MCO_ASSERT(prev_co->state == KOI__MCO_NORMAL); */
    prev_co->state = KOI__MCO_RUNNING;
  }
  koi__mco_current_co = prev_co;
#ifdef KOI__MCO__USE_ASAN
  void* bottom_old = NULL;
  size_t size_old = 0;
  __sanitizer_finish_switch_fiber(co->asan_prev_stack, (const void**)&bottom_old, &size_old);
  co->asan_prev_stack = NULL;
  if(prev_co) {
    __sanitizer_start_switch_fiber(&prev_co->asan_prev_stack, bottom_old, size_old);
  }
#endif
#ifdef KOI__MCO__USE_TSAN
  void* tsan_prev_fiber = co->tsan_prev_fiber;
  co->tsan_prev_fiber = NULL;
  __tsan_switch_to_fiber(tsan_prev_fiber, 0);
#endif
}

static void koi__mco__jumpin(koi__mco_coro* co);
static void koi__mco__jumpout(koi__mco_coro* co);

static KOI__MCO_NO_INLINE void koi__mco__main(koi__mco_coro* co) {
  co->func(co); /* Run the coroutine function. */
  co->state = KOI__MCO_DEAD; /* Coroutine finished successfully, set state to dead. */
  koi__mco__jumpout(co); /* Jump back to the old context .*/
}

/* ---------------------------------------------------------------------------------------------- */

#if defined(KOI__MCO_USE_UCONTEXT) || defined(KOI__MCO_USE_ASM)

/*
Some of the following assembly code is taken from LuaCoco by Mike Pall.
See https://coco.luajit.org/index.html

MIT license

Copyright (C) 2004-2016 Mike Pall. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*/

#ifdef KOI__MCO_USE_ASM

#if defined(__x86_64__) || defined(_M_X64)

#ifdef _WIN32

typedef struct koi__mco__ctxbuf {
  void *rip, *rsp, *rbp, *rbx, *r12, *r13, *r14, *r15, *rdi, *rsi;
  void* xmm[20]; /* xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14, xmm15 */
  void* fiber_storage;
  void* dealloc_stack;
  void* stack_limit;
  void* stack_base;
} koi__mco__ctxbuf;

#if defined(__GNUC__)
#define KOI__MCO__ASM_BLOB __attribute__((section(".text")))
#elif defined(_MSC_VER)
#define KOI__MCO__ASM_BLOB __declspec(allocate(".text"))
#pragma section(".text")
#endif

KOI__MCO__ASM_BLOB static unsigned char koi__mco__wrap_main_code[] = {
  0x4c, 0x89, 0xe9,                                       /* mov    %r13,%rcx */
  0x41, 0xff, 0xe4,                                       /* jmpq   *%r12 */
  0xc3,                                                   /* retq */
  0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90    /* nop */
};

KOI__MCO__ASM_BLOB static unsigned char koi__mco__switch_code[] = {
  0x48, 0x8d, 0x05, 0x3e, 0x01, 0x00, 0x00,              /* lea    0x13e(%rip),%rax    */
  0x48, 0x89, 0x01,                                      /* mov    %rax,(%rcx)         */
  0x48, 0x89, 0x61, 0x08,                                /* mov    %rsp,0x8(%rcx)      */
  0x48, 0x89, 0x69, 0x10,                                /* mov    %rbp,0x10(%rcx)     */
  0x48, 0x89, 0x59, 0x18,                                /* mov    %rbx,0x18(%rcx)     */
  0x4c, 0x89, 0x61, 0x20,                                /* mov    %r12,0x20(%rcx)     */
  0x4c, 0x89, 0x69, 0x28,                                /* mov    %r13,0x28(%rcx)     */
  0x4c, 0x89, 0x71, 0x30,                                /* mov    %r14,0x30(%rcx)     */
  0x4c, 0x89, 0x79, 0x38,                                /* mov    %r15,0x38(%rcx)     */
  0x48, 0x89, 0x79, 0x40,                                /* mov    %rdi,0x40(%rcx)     */
  0x48, 0x89, 0x71, 0x48,                                /* mov    %rsi,0x48(%rcx)     */
  0x0f, 0x11, 0x71, 0x50,                                /* movups %xmm6,0x50(%rcx)    */
  0x0f, 0x11, 0x79, 0x60,                                /* movups %xmm7,0x60(%rcx)    */
  0x44, 0x0f, 0x11, 0x41, 0x70,                          /* movups %xmm8,0x70(%rcx)    */
  0x44, 0x0f, 0x11, 0x89, 0x80, 0x00, 0x00, 0x00,        /* movups %xmm9,0x80(%rcx)    */
  0x44, 0x0f, 0x11, 0x91, 0x90, 0x00, 0x00, 0x00,        /* movups %xmm10,0x90(%rcx)   */
  0x44, 0x0f, 0x11, 0x99, 0xa0, 0x00, 0x00, 0x00,        /* movups %xmm11,0xa0(%rcx)   */
  0x44, 0x0f, 0x11, 0xa1, 0xb0, 0x00, 0x00, 0x00,        /* movups %xmm12,0xb0(%rcx)   */
  0x44, 0x0f, 0x11, 0xa9, 0xc0, 0x00, 0x00, 0x00,        /* movups %xmm13,0xc0(%rcx)   */
  0x44, 0x0f, 0x11, 0xb1, 0xd0, 0x00, 0x00, 0x00,        /* movups %xmm14,0xd0(%rcx)   */
  0x44, 0x0f, 0x11, 0xb9, 0xe0, 0x00, 0x00, 0x00,        /* movups %xmm15,0xe0(%rcx)   */
  0x65, 0x4c, 0x8b, 0x14, 0x25, 0x30, 0x00, 0x00, 0x00,  /* mov    %gs:0x30,%r10       */
  0x49, 0x8b, 0x42, 0x20,                                /* mov    0x20(%r10),%rax     */
  0x48, 0x89, 0x81, 0xf0, 0x00, 0x00, 0x00,              /* mov    %rax,0xf0(%rcx)     */
  0x49, 0x8b, 0x82, 0x78, 0x14, 0x00, 0x00,              /* mov    0x1478(%r10),%rax   */
  0x48, 0x89, 0x81, 0xf8, 0x00, 0x00, 0x00,              /* mov    %rax,0xf8(%rcx)     */
  0x49, 0x8b, 0x42, 0x10,                                /* mov    0x10(%r10),%rax     */
  0x48, 0x89, 0x81, 0x00, 0x01, 0x00, 0x00,              /* mov    %rax,0x100(%rcx)    */
  0x49, 0x8b, 0x42, 0x08,                                /* mov    0x8(%r10),%rax      */
  0x48, 0x89, 0x81, 0x08, 0x01, 0x00, 0x00,              /* mov    %rax,0x108(%rcx)    */
  0x48, 0x8b, 0x82, 0x08, 0x01, 0x00, 0x00,              /* mov    0x108(%rdx),%rax    */
  0x49, 0x89, 0x42, 0x08,                                /* mov    %rax,0x8(%r10)      */
  0x48, 0x8b, 0x82, 0x00, 0x01, 0x00, 0x00,              /* mov    0x100(%rdx),%rax    */
  0x49, 0x89, 0x42, 0x10,                                /* mov    %rax,0x10(%r10)     */
  0x48, 0x8b, 0x82, 0xf8, 0x00, 0x00, 0x00,              /* mov    0xf8(%rdx),%rax     */
  0x49, 0x89, 0x82, 0x78, 0x14, 0x00, 0x00,              /* mov    %rax,0x1478(%r10)   */
  0x48, 0x8b, 0x82, 0xf0, 0x00, 0x00, 0x00,              /* mov    0xf0(%rdx),%rax     */
  0x49, 0x89, 0x42, 0x20,                                /* mov    %rax,0x20(%r10)     */
  0x44, 0x0f, 0x10, 0xba, 0xe0, 0x00, 0x00, 0x00,        /* movups 0xe0(%rdx),%xmm15   */
  0x44, 0x0f, 0x10, 0xb2, 0xd0, 0x00, 0x00, 0x00,        /* movups 0xd0(%rdx),%xmm14   */
  0x44, 0x0f, 0x10, 0xaa, 0xc0, 0x00, 0x00, 0x00,        /* movups 0xc0(%rdx),%xmm13   */
  0x44, 0x0f, 0x10, 0xa2, 0xb0, 0x00, 0x00, 0x00,        /* movups 0xb0(%rdx),%xmm12   */
  0x44, 0x0f, 0x10, 0x9a, 0xa0, 0x00, 0x00, 0x00,        /* movups 0xa0(%rdx),%xmm11   */
  0x44, 0x0f, 0x10, 0x92, 0x90, 0x00, 0x00, 0x00,        /* movups 0x90(%rdx),%xmm10   */
  0x44, 0x0f, 0x10, 0x8a, 0x80, 0x00, 0x00, 0x00,        /* movups 0x80(%rdx),%xmm9    */
  0x44, 0x0f, 0x10, 0x42, 0x70,                          /* movups 0x70(%rdx),%xmm8    */
  0x0f, 0x10, 0x7a, 0x60,                                /* movups 0x60(%rdx),%xmm7    */
  0x0f, 0x10, 0x72, 0x50,                                /* movups 0x50(%rdx),%xmm6    */
  0x48, 0x8b, 0x72, 0x48,                                /* mov    0x48(%rdx),%rsi     */
  0x48, 0x8b, 0x7a, 0x40,                                /* mov    0x40(%rdx),%rdi     */
  0x4c, 0x8b, 0x7a, 0x38,                                /* mov    0x38(%rdx),%r15     */
  0x4c, 0x8b, 0x72, 0x30,                                /* mov    0x30(%rdx),%r14     */
  0x4c, 0x8b, 0x6a, 0x28,                                /* mov    0x28(%rdx),%r13     */
  0x4c, 0x8b, 0x62, 0x20,                                /* mov    0x20(%rdx),%r12     */
  0x48, 0x8b, 0x5a, 0x18,                                /* mov    0x18(%rdx),%rbx     */
  0x48, 0x8b, 0x6a, 0x10,                                /* mov    0x10(%rdx),%rbp     */
  0x48, 0x8b, 0x62, 0x08,                                /* mov    0x8(%rdx),%rsp      */
  0xff, 0x22,                                            /* jmpq   *(%rdx)             */
  0xc3,                                                  /* retq                       */
  0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,        /* nop                        */
  0x90, 0x90,                                            /* nop                        */
};

void (*koi__mco__wrap_main)(void) = (void(*)(void))(void*)koi__mco__wrap_main_code;
void (*koi__mco__switch)(koi__mco__ctxbuf* from, koi__mco__ctxbuf* to) = (void(*)(koi__mco__ctxbuf* from, koi__mco__ctxbuf* to))(void*)koi__mco__switch_code;

static koi__mco_result koi__mco__makectx(koi__mco_coro* co, koi__mco__ctxbuf* ctx, void* stack_base, size_t stack_size) {
  stack_size = stack_size - 32; /* Reserve 32 bytes for the shadow space. */
  void** stack_high_ptr = (void**)((size_t)stack_base + stack_size - sizeof(size_t));
  stack_high_ptr[0] = (void*)(0xdeaddeaddeaddead);  /* Dummy return address. */
  ctx->rip = (void*)(koi__mco__wrap_main);
  ctx->rsp = (void*)(stack_high_ptr);
  ctx->r12 = (void*)(koi__mco__main);
  ctx->r13 = (void*)(co);
  void* stack_top = (void*)((size_t)stack_base + stack_size);
  ctx->stack_base = stack_top;
  ctx->stack_limit = stack_base;
  ctx->dealloc_stack = stack_base;
  return KOI__MCO_SUCCESS;
}

#else /* not _WIN32 */

typedef struct koi__mco__ctxbuf {
  void *rip, *rsp, *rbp, *rbx, *r12, *r13, *r14, *r15;
} koi__mco__ctxbuf;

void koi__mco__wrap_main(void);
int koi__mco__switch(koi__mco__ctxbuf* from, koi__mco__ctxbuf* to);

__asm__(
  ".text\n"
#ifdef __MACH__ /* Mac OS X assembler */
  ".globl _koi__mco__wrap_main\n"
  "_koi__mco__wrap_main:\n"
#else /* Linux assembler */
  ".globl koi__mco__wrap_main\n"
  ".type koi__mco__wrap_main @function\n"
  ".hidden koi__mco__wrap_main\n"
  "koi__mco__wrap_main:\n"
#endif
  "  movq %r13, %rdi\n"
  "  jmpq *%r12\n"
#ifndef __MACH__
  ".size koi__mco__wrap_main, .-koi__mco__wrap_main\n"
#endif
);

__asm__(
  ".text\n"
#ifdef __MACH__ /* Mac OS assembler */
  ".globl _koi__mco__switch\n"
  "_koi__mco__switch:\n"
#else /* Linux assembler */
  ".globl koi__mco__switch\n"
  ".type koi__mco__switch @function\n"
  ".hidden koi__mco__switch\n"
  "koi__mco__switch:\n"
#endif
  "  leaq 0x3d(%rip), %rax\n"
  "  movq %rax, (%rdi)\n"
  "  movq %rsp, 8(%rdi)\n"
  "  movq %rbp, 16(%rdi)\n"
  "  movq %rbx, 24(%rdi)\n"
  "  movq %r12, 32(%rdi)\n"
  "  movq %r13, 40(%rdi)\n"
  "  movq %r14, 48(%rdi)\n"
  "  movq %r15, 56(%rdi)\n"
  "  movq 56(%rsi), %r15\n"
  "  movq 48(%rsi), %r14\n"
  "  movq 40(%rsi), %r13\n"
  "  movq 32(%rsi), %r12\n"
  "  movq 24(%rsi), %rbx\n"
  "  movq 16(%rsi), %rbp\n"
  "  movq 8(%rsi), %rsp\n"
  "  jmpq *(%rsi)\n"
  "  ret\n"
#ifndef __MACH__
  ".size koi__mco__switch, .-koi__mco__switch\n"
#endif
);

static koi__mco_result koi__mco__makectx(koi__mco_coro* co, koi__mco__ctxbuf* ctx, void* stack_base, size_t stack_size) {
  stack_size = stack_size - 128; /* Reserve 128 bytes for the Red Zone space (System V AMD64 ABI). */
  void** stack_high_ptr = (void**)((size_t)stack_base + stack_size - sizeof(size_t));
  stack_high_ptr[0] = (void*)(0xdeaddeaddeaddead);  /* Dummy return address. */
  ctx->rip = (void*)(koi__mco__wrap_main);
  ctx->rsp = (void*)(stack_high_ptr);
  ctx->r12 = (void*)(koi__mco__main);
  ctx->r13 = (void*)(co);
  return KOI__MCO_SUCCESS;
}

#endif /* not _WIN32 */

#elif defined(__riscv)

typedef struct koi__mco__ctxbuf {
  void* s[12]; /* s0-s11 */
  void* ra;
  void* pc;
  void* sp;
#ifdef __riscv_flen
#if __riscv_flen == 64
  double fs[12]; /* fs0-fs11 */
#elif __riscv_flen == 32
  float fs[12]; /* fs0-fs11 */
#endif
#endif /* __riscv_flen */
} koi__mco__ctxbuf;

void koi__mco__wrap_main(void);
int koi__mco__switch(koi__mco__ctxbuf* from, koi__mco__ctxbuf* to);

__asm__(
  ".text\n"
  ".globl koi__mco__wrap_main\n"
  ".type koi__mco__wrap_main @function\n"
  ".hidden koi__mco__wrap_main\n"
  "koi__mco__wrap_main:\n"
  "  mv a0, s0\n"
  "  jr s1\n"
  ".size koi__mco__wrap_main, .-koi__mco__wrap_main\n"
);

__asm__(
  ".text\n"
  ".globl koi__mco__switch\n"
  ".type koi__mco__switch @function\n"
  ".hidden koi__mco__switch\n"
  "koi__mco__switch:\n"
  #if __riscv_xlen == 64
    "  sd s0, 0x00(a0)\n"
    "  sd s1, 0x08(a0)\n"
    "  sd s2, 0x10(a0)\n"
    "  sd s3, 0x18(a0)\n"
    "  sd s4, 0x20(a0)\n"
    "  sd s5, 0x28(a0)\n"
    "  sd s6, 0x30(a0)\n"
    "  sd s7, 0x38(a0)\n"
    "  sd s8, 0x40(a0)\n"
    "  sd s9, 0x48(a0)\n"
    "  sd s10, 0x50(a0)\n"
    "  sd s11, 0x58(a0)\n"
    "  sd ra, 0x60(a0)\n"
    "  sd ra, 0x68(a0)\n" /* pc */
    "  sd sp, 0x70(a0)\n"
    #ifdef __riscv_flen
    #if __riscv_flen == 64
    "  fsd fs0, 0x78(a0)\n"
    "  fsd fs1, 0x80(a0)\n"
    "  fsd fs2, 0x88(a0)\n"
    "  fsd fs3, 0x90(a0)\n"
    "  fsd fs4, 0x98(a0)\n"
    "  fsd fs5, 0xa0(a0)\n"
    "  fsd fs6, 0xa8(a0)\n"
    "  fsd fs7, 0xb0(a0)\n"
    "  fsd fs8, 0xb8(a0)\n"
    "  fsd fs9, 0xc0(a0)\n"
    "  fsd fs10, 0xc8(a0)\n"
    "  fsd fs11, 0xd0(a0)\n"
    "  fld fs0, 0x78(a1)\n"
    "  fld fs1, 0x80(a1)\n"
    "  fld fs2, 0x88(a1)\n"
    "  fld fs3, 0x90(a1)\n"
    "  fld fs4, 0x98(a1)\n"
    "  fld fs5, 0xa0(a1)\n"
    "  fld fs6, 0xa8(a1)\n"
    "  fld fs7, 0xb0(a1)\n"
    "  fld fs8, 0xb8(a1)\n"
    "  fld fs9, 0xc0(a1)\n"
    "  fld fs10, 0xc8(a1)\n"
    "  fld fs11, 0xd0(a1)\n"
    #else
    #error "Unsupported RISC-V FLEN"
    #endif
    #endif /* __riscv_flen */
    "  ld s0, 0x00(a1)\n"
    "  ld s1, 0x08(a1)\n"
    "  ld s2, 0x10(a1)\n"
    "  ld s3, 0x18(a1)\n"
    "  ld s4, 0x20(a1)\n"
    "  ld s5, 0x28(a1)\n"
    "  ld s6, 0x30(a1)\n"
    "  ld s7, 0x38(a1)\n"
    "  ld s8, 0x40(a1)\n"
    "  ld s9, 0x48(a1)\n"
    "  ld s10, 0x50(a1)\n"
    "  ld s11, 0x58(a1)\n"
    "  ld ra, 0x60(a1)\n"
    "  ld a2, 0x68(a1)\n" /* pc */
    "  ld sp, 0x70(a1)\n"
    "  jr a2\n"
  #elif __riscv_xlen == 32
    "  sw s0, 0x00(a0)\n"
    "  sw s1, 0x04(a0)\n"
    "  sw s2, 0x08(a0)\n"
    "  sw s3, 0x0c(a0)\n"
    "  sw s4, 0x10(a0)\n"
    "  sw s5, 0x14(a0)\n"
    "  sw s6, 0x18(a0)\n"
    "  sw s7, 0x1c(a0)\n"
    "  sw s8, 0x20(a0)\n"
    "  sw s9, 0x24(a0)\n"
    "  sw s10, 0x28(a0)\n"
    "  sw s11, 0x2c(a0)\n"
    "  sw ra, 0x30(a0)\n"
    "  sw ra, 0x34(a0)\n" /* pc */
    "  sw sp, 0x38(a0)\n"
    #ifdef __riscv_flen
    #if __riscv_flen == 64
    "  fsd fs0, 0x3c(a0)\n"
    "  fsd fs1, 0x44(a0)\n"
    "  fsd fs2, 0x4c(a0)\n"
    "  fsd fs3, 0x54(a0)\n"
    "  fsd fs4, 0x5c(a0)\n"
    "  fsd fs5, 0x64(a0)\n"
    "  fsd fs6, 0x6c(a0)\n"
    "  fsd fs7, 0x74(a0)\n"
    "  fsd fs8, 0x7c(a0)\n"
    "  fsd fs9, 0x84(a0)\n"
    "  fsd fs10, 0x8c(a0)\n"
    "  fsd fs11, 0x94(a0)\n"
    "  fld fs0, 0x3c(a1)\n"
    "  fld fs1, 0x44(a1)\n"
    "  fld fs2, 0x4c(a1)\n"
    "  fld fs3, 0x54(a1)\n"
    "  fld fs4, 0x5c(a1)\n"
    "  fld fs5, 0x64(a1)\n"
    "  fld fs6, 0x6c(a1)\n"
    "  fld fs7, 0x74(a1)\n"
    "  fld fs8, 0x7c(a1)\n"
    "  fld fs9, 0x84(a1)\n"
    "  fld fs10, 0x8c(a1)\n"
    "  fld fs11, 0x94(a1)\n"
    #elif __riscv_flen == 32
    "  fsw fs0, 0x3c(a0)\n"
    "  fsw fs1, 0x40(a0)\n"
    "  fsw fs2, 0x44(a0)\n"
    "  fsw fs3, 0x48(a0)\n"
    "  fsw fs4, 0x4c(a0)\n"
    "  fsw fs5, 0x50(a0)\n"
    "  fsw fs6, 0x54(a0)\n"
    "  fsw fs7, 0x58(a0)\n"
    "  fsw fs8, 0x5c(a0)\n"
    "  fsw fs9, 0x60(a0)\n"
    "  fsw fs10, 0x64(a0)\n"
    "  fsw fs11, 0x68(a0)\n"
    "  flw fs0, 0x3c(a1)\n"
    "  flw fs1, 0x40(a1)\n"
    "  flw fs2, 0x44(a1)\n"
    "  flw fs3, 0x48(a1)\n"
    "  flw fs4, 0x4c(a1)\n"
    "  flw fs5, 0x50(a1)\n"
    "  flw fs6, 0x54(a1)\n"
    "  flw fs7, 0x58(a1)\n"
    "  flw fs8, 0x5c(a1)\n"
    "  flw fs9, 0x60(a1)\n"
    "  flw fs10, 0x64(a1)\n"
    "  flw fs11, 0x68(a1)\n"
    #else
    #error "Unsupported RISC-V FLEN"
    #endif
    #endif /* __riscv_flen */
    "  lw s0, 0x00(a1)\n"
    "  lw s1, 0x04(a1)\n"
    "  lw s2, 0x08(a1)\n"
    "  lw s3, 0x0c(a1)\n"
    "  lw s4, 0x10(a1)\n"
    "  lw s5, 0x14(a1)\n"
    "  lw s6, 0x18(a1)\n"
    "  lw s7, 0x1c(a1)\n"
    "  lw s8, 0x20(a1)\n"
    "  lw s9, 0x24(a1)\n"
    "  lw s10, 0x28(a1)\n"
    "  lw s11, 0x2c(a1)\n"
    "  lw ra, 0x30(a1)\n"
    "  lw a2, 0x34(a1)\n" /* pc */
    "  lw sp, 0x38(a1)\n"
    "  jr a2\n"
  #else
    #error "Unsupported RISC-V XLEN"
  #endif /* __riscv_xlen */
  ".size koi__mco__switch, .-koi__mco__switch\n"
);

static koi__mco_result koi__mco__makectx(koi__mco_coro* co, koi__mco__ctxbuf* ctx, void* stack_base, size_t stack_size) {
  ctx->s[0] = (void*)(co);
  ctx->s[1] = (void*)(koi__mco__main);
  ctx->pc = (void*)(koi__mco__wrap_main);
#if __riscv_xlen == 64
  ctx->ra = (void*)(0xdeaddeaddeaddead);
#elif __riscv_xlen == 32
  ctx->ra = (void*)(0xdeaddead);
#endif
  ctx->sp = (void*)((size_t)stack_base + stack_size);
  return KOI__MCO_SUCCESS;
}

#elif defined(__i386) || defined(__i386__)

typedef struct koi__mco__ctxbuf {
  void *eip, *esp, *ebp, *ebx, *esi, *edi;
} koi__mco__ctxbuf;

void koi__mco__switch(koi__mco__ctxbuf* from, koi__mco__ctxbuf* to);

__asm__(
#ifdef __DJGPP__ /* DOS compiler */
  "_koi__mco__switch:\n"
#else
  ".text\n"
  ".globl koi__mco__switch\n"
  ".type koi__mco__switch @function\n"
  ".hidden koi__mco__switch\n"
  "koi__mco__switch:\n"
#endif
  "  call 1f\n"
  "  1:\n"
  "  popl %ecx\n"
  "  addl $(2f-1b), %ecx\n"
  "  movl 4(%esp), %eax\n"
  "  movl 8(%esp), %edx\n"
  "  movl %ecx, (%eax)\n"
  "  movl %esp, 4(%eax)\n"
  "  movl %ebp, 8(%eax)\n"
  "  movl %ebx, 12(%eax)\n"
  "  movl %esi, 16(%eax)\n"
  "  movl %edi, 20(%eax)\n"
  "  movl 20(%edx), %edi\n"
  "  movl 16(%edx), %esi\n"
  "  movl 12(%edx), %ebx\n"
  "  movl 8(%edx), %ebp\n"
  "  movl 4(%edx), %esp\n"
  "  jmp *(%edx)\n"
  "  2:\n"
  "  ret\n"
#ifndef __DJGPP__
  ".size koi__mco__switch, .-koi__mco__switch\n"
#endif
);

static koi__mco_result koi__mco__makectx(koi__mco_coro* co, koi__mco__ctxbuf* ctx, void* stack_base, size_t stack_size) {
  void** stack_high_ptr = (void**)((size_t)stack_base + stack_size - 16 - 1*sizeof(size_t));
  stack_high_ptr[0] = (void*)(0xdeaddead);  /* Dummy return address. */
  stack_high_ptr[1] = (void*)(co);
  ctx->eip = (void*)(koi__mco__main);
  ctx->esp = (void*)(stack_high_ptr);
  return KOI__MCO_SUCCESS;
}

#elif defined(__ARM_EABI__)

typedef struct koi__mco__ctxbuf {
#ifndef __SOFTFP__
  void* f[16];
#endif
  void *d[4]; /* d8-d15 */
  void *r[4]; /* r4-r11 */
  void *lr;
  void *sp;
} koi__mco__ctxbuf;

void koi__mco__wrap_main(void);
int koi__mco__switch(koi__mco__ctxbuf* from, koi__mco__ctxbuf* to);

__asm__(
  ".text\n"
#ifdef __APPLE__
  ".globl _koi__mco__switch\n"
  "_koi__mco__switch:\n"
#else
  ".globl koi__mco__switch\n"
  ".type koi__mco__switch #function\n"
  ".hidden koi__mco__switch\n"
  "koi__mco__switch:\n"
#endif
#ifndef __SOFTFP__
  "  vstmia r0!, {d8-d15}\n"
#endif
  "  stmia r0, {r4-r11, lr}\n"
  "  str sp, [r0, #9*4]\n"
#ifndef __SOFTFP__
  "  vldmia r1!, {d8-d15}\n"
#endif
  "  ldr sp, [r1, #9*4]\n"
  "  ldmia r1, {r4-r11, pc}\n"
#ifndef __APPLE__
  ".size koi__mco__switch, .-koi__mco__switch\n"
#endif
);

__asm__(
  ".text\n"
#ifdef __APPLE__
  ".globl _koi__mco__wrap_main\n"
  "_koi__mco__wrap_main:\n"
#else
  ".globl koi__mco__wrap_main\n"
  ".type koi__mco__wrap_main #function\n"
  ".hidden koi__mco__wrap_main\n"
  "koi__mco__wrap_main:\n"
#endif
  "  mov r0, r4\n"
  "  mov ip, r5\n"
  "  mov lr, r6\n"
  "  bx ip\n"
#ifndef __APPLE__
  ".size koi__mco__wrap_main, .-koi__mco__wrap_main\n"
#endif
);

static koi__mco_result koi__mco__makectx(koi__mco_coro* co, koi__mco__ctxbuf* ctx, void* stack_base, size_t stack_size) {
  ctx->d[0] = (void*)(co);
  ctx->d[1] = (void*)(koi__mco__main);
  ctx->d[2] = (void*)(0xdeaddead); /* Dummy return address. */
  ctx->lr = (void*)(koi__mco__wrap_main);
  ctx->sp = (void*)((size_t)stack_base + stack_size);
  return KOI__MCO_SUCCESS;
}

#elif defined(__aarch64__)

typedef struct koi__mco__ctxbuf {
  void *x[12]; /* x19-x30 */
  void *sp;
  void *lr;
  void *d[8]; /* d8-d15 */
} koi__mco__ctxbuf;

void koi__mco__wrap_main(void);
int koi__mco__switch(koi__mco__ctxbuf* from, koi__mco__ctxbuf* to);

__asm__(
  ".text\n"
#ifdef __APPLE__
  ".globl _koi__mco__switch\n"
  "_koi__mco__switch:\n"
#else
  ".globl koi__mco__switch\n"
  ".type koi__mco__switch #function\n"
  ".hidden koi__mco__switch\n"
  "koi__mco__switch:\n"
#endif

  "  mov x10, sp\n"
  "  mov x11, x30\n"
  "  stp x19, x20, [x0, #(0*16)]\n"
  "  stp x21, x22, [x0, #(1*16)]\n"
  "  stp d8, d9, [x0, #(7*16)]\n"
  "  stp x23, x24, [x0, #(2*16)]\n"
  "  stp d10, d11, [x0, #(8*16)]\n"
  "  stp x25, x26, [x0, #(3*16)]\n"
  "  stp d12, d13, [x0, #(9*16)]\n"
  "  stp x27, x28, [x0, #(4*16)]\n"
  "  stp d14, d15, [x0, #(10*16)]\n"
  "  stp x29, x30, [x0, #(5*16)]\n"
  "  stp x10, x11, [x0, #(6*16)]\n"
  "  ldp x19, x20, [x1, #(0*16)]\n"
  "  ldp x21, x22, [x1, #(1*16)]\n"
  "  ldp d8, d9, [x1, #(7*16)]\n"
  "  ldp x23, x24, [x1, #(2*16)]\n"
  "  ldp d10, d11, [x1, #(8*16)]\n"
  "  ldp x25, x26, [x1, #(3*16)]\n"
  "  ldp d12, d13, [x1, #(9*16)]\n"
  "  ldp x27, x28, [x1, #(4*16)]\n"
  "  ldp d14, d15, [x1, #(10*16)]\n"
  "  ldp x29, x30, [x1, #(5*16)]\n"
  "  ldp x10, x11, [x1, #(6*16)]\n"
  "  mov sp, x10\n"
  "  br x11\n"
#ifndef __APPLE__
  ".size koi__mco__switch, .-koi__mco__switch\n"
#endif
);

__asm__(
  ".text\n"
#ifdef __APPLE__
  ".globl _koi__mco__wrap_main\n"
  "_koi__mco__wrap_main:\n"
#else
  ".globl koi__mco__wrap_main\n"
  ".type koi__mco__wrap_main #function\n"
  ".hidden koi__mco__wrap_main\n"
  "koi__mco__wrap_main:\n"
#endif
  "  mov x0, x19\n"
  "  mov x30, x21\n"
  "  br x20\n"
#ifndef __APPLE__
  ".size koi__mco__wrap_main, .-koi__mco__wrap_main\n"
#endif
);

static koi__mco_result koi__mco__makectx(koi__mco_coro* co, koi__mco__ctxbuf* ctx, void* stack_base, size_t stack_size) {
  ctx->x[0] = (void*)(co);
  ctx->x[1] = (void*)(koi__mco__main);
  ctx->x[2] = (void*)(0xdeaddeaddeaddead); /* Dummy return address. */
  ctx->sp = (void*)((size_t)stack_base + stack_size);
  ctx->lr = (void*)(koi__mco__wrap_main);
  return KOI__MCO_SUCCESS;
}

#else

#error "Unsupported architecture for assembly method."

#endif /* ARCH */

#elif defined(KOI__MCO_USE_UCONTEXT)

#include <ucontext.h>

typedef ucontext_t koi__mco__ctxbuf;

#if defined(_LP64) || defined(__LP64__)
static void koi__mco__wrap_main(unsigned int lo, unsigned int hi) {
  koi__mco_coro* co = (koi__mco_coro*)(((size_t)lo) | (((size_t)hi) << 32)); /* Extract coroutine pointer. */
  koi__mco__main(co);
}
#else
static void koi__mco__wrap_main(unsigned int lo) {
  koi__mco_coro* co = (koi__mco_coro*)((size_t)lo); /* Extract coroutine pointer. */
  koi__mco__main(co);
}
#endif

static KOI__MCO_FORCE_INLINE void koi__mco__switch(koi__mco__ctxbuf* from, koi__mco__ctxbuf* to) {
  int res = swapcontext(from, to);
  KOI__MCO__UNUSED(res);
  KOI__MCO_ASSERT(res == 0);
}

static koi__mco_result koi__mco__makectx(koi__mco_coro* co, koi__mco__ctxbuf* ctx, void* stack_base, size_t stack_size) {
  /* Initialize ucontext. */
  if(getcontext(ctx) != 0) {
    KOI__MCO_LOG("failed to get ucontext");
    return KOI__MCO_MAKE_CONTEXT_ERROR;
  }
  ctx->uc_link = NULL;  /* We never exit from koi__mco__wrap_main. */
  ctx->uc_stack.ss_sp = stack_base;
  ctx->uc_stack.ss_size = stack_size;
  unsigned int lo = (unsigned int)((size_t)co);
#if defined(_LP64) || defined(__LP64__)
  unsigned int hi = (unsigned int)(((size_t)co)>>32);
  makecontext(ctx, (void (*)(void))koi__mco__wrap_main, 2, lo, hi);
#else
  makecontext(ctx, (void (*)(void))koi__mco__wrap_main, 1, lo);
#endif
  return KOI__MCO_SUCCESS;
}

#endif /* defined(KOI__MCO_USE_UCONTEXT) */

#ifdef KOI__MCO_USE_VALGRIND
#include <valgrind/valgrind.h>
#endif

typedef struct koi__mco__context {
#ifdef KOI__MCO_USE_VALGRIND
  unsigned int valgrind_stack_id;
#endif
  koi__mco__ctxbuf ctx;
  koi__mco__ctxbuf back_ctx;
} koi__mco__context;

static void koi__mco__jumpin(koi__mco_coro* co) {
  koi__mco__context* context = (koi__mco__context*)co->context;
  koi__mco__prepare_jumpin(co);
  koi__mco__switch(&context->back_ctx, &context->ctx); /* Do the context switch. */
}

static void koi__mco__jumpout(koi__mco_coro* co) {
  koi__mco__context* context = (koi__mco__context*)co->context;
  koi__mco__prepare_jumpout(co);
  koi__mco__switch(&context->ctx, &context->back_ctx); /* Do the context switch. */
}

static koi__mco_result koi__mco__create_context(koi__mco_coro* co, koi__mco_desc* desc) {
  /* Determine the context and stack address. */
  size_t co_addr = (size_t)co;
  size_t context_addr = koi__mco__align_forward(co_addr + sizeof(koi__mco_coro), 16);
  size_t storage_addr = koi__mco__align_forward(context_addr + sizeof(koi__mco__context), 16);
  size_t stack_addr = koi__mco__align_forward(storage_addr + desc->storage_size, 16);
  /* Initialize context. */
  koi__mco__context* context = (koi__mco__context*)context_addr;
  memset(context, 0, sizeof(koi__mco__context));
  /* Initialize storage. */
  unsigned char* storage = (unsigned char*)storage_addr;
  /* Initialize stack. */
  void *stack_base = (void*)stack_addr;
  size_t stack_size = desc->stack_size;
  /* Make the context. */
  koi__mco_result res = koi__mco__makectx(co, &context->ctx, stack_base, stack_size);
  if(res != KOI__MCO_SUCCESS) {
    return res;
  }
#ifdef KOI__MCO_USE_VALGRIND
  context->valgrind_stack_id = VALGRIND_STACK_REGISTER(stack_addr, stack_addr + stack_size);
#endif
  co->context = context;
  co->stack_base = stack_base;
  co->stack_size = stack_size;
  co->storage = storage;
  co->storage_size = desc->storage_size;
  return KOI__MCO_SUCCESS;
}

static void koi__mco__destroy_context(koi__mco_coro* co) {
#ifdef KOI__MCO_USE_VALGRIND
  koi__mco__context* context = (koi__mco__context*)co->context;
  if(context && context->valgrind_stack_id != 0) {
    VALGRIND_STACK_DEREGISTER(context->valgrind_stack_id);
    context->valgrind_stack_id = 0;
  }
#else
  KOI__MCO__UNUSED(co);
#endif
}

static KOI__MCO_FORCE_INLINE void koi__mco__init_desc_sizes(koi__mco_desc* desc, size_t stack_size) {
  desc->coro_size = koi__mco__align_forward(sizeof(koi__mco_coro), 16) +
                    koi__mco__align_forward(sizeof(koi__mco__context), 16) +
                    koi__mco__align_forward(desc->storage_size, 16) +
                    stack_size + 16;
  desc->stack_size = stack_size; /* This is just a hint, it won't be the real one. */
}

#endif /* defined(KOI__MCO_USE_UCONTEXT) || defined(KOI__MCO_USE_ASM) */

/* ---------------------------------------------------------------------------------------------- */

#ifdef KOI__MCO_USE_FIBERS

#ifdef _WIN32

typedef struct koi__mco__context {
  void* fib;
  void* back_fib;
} koi__mco__context;

static void koi__mco__jumpin(koi__mco_coro* co) {
  void *cur_fib = GetCurrentFiber();
  if(!cur_fib || cur_fib == (void*)0x1e00) { /* See http://blogs.msdn.com/oldnewthing/archive/2004/12/31/344799.aspx */
    cur_fib = ConvertThreadToFiber(NULL);
  }
  KOI__MCO_ASSERT(cur_fib != NULL);
  koi__mco__context* context = (koi__mco__context*)co->context;
  context->back_fib = cur_fib;
  koi__mco__prepare_jumpin(co);
  SwitchToFiber(context->fib);
}

static void CALLBACK koi__mco__wrap_main(void* co) {
  koi__mco__main((koi__mco_coro*)co);
}

static void koi__mco__jumpout(koi__mco_coro* co) {
  koi__mco__context* context = (koi__mco__context*)co->context;
  void* back_fib = context->back_fib;
  KOI__MCO_ASSERT(back_fib != NULL);
  context->back_fib = NULL;
  koi__mco__prepare_jumpout(co);
  SwitchToFiber(back_fib);
}

/* Reverse engineered Fiber struct, used to get stack base. */
typedef struct koi__mco__fiber {
  LPVOID param;                /* fiber param */
  void* except;                /* saved exception handlers list */
  void* stack_base;            /* top of fiber stack */
  void* stack_limit;           /* fiber stack low-water mark */
  void* stack_allocation;      /* base of the fiber stack allocation */
  CONTEXT context;             /* fiber context */
  DWORD flags;                 /* fiber flags */
  LPFIBER_START_ROUTINE start; /* start routine */
  void **fls_slots;            /* fiber storage slots */
} koi__mco__fiber;

static koi__mco_result koi__mco__create_context(koi__mco_coro* co, koi__mco_desc* desc) {
  /* Determine the context address. */
  size_t co_addr = (size_t)co;
  size_t context_addr = koi__mco__align_forward(co_addr + sizeof(koi__mco_coro), 16);
  size_t storage_addr = koi__mco__align_forward(context_addr + sizeof(koi__mco__context), 16);
  /* Initialize context. */
  koi__mco__context* context = (koi__mco__context*)context_addr;
  memset(context, 0, sizeof(koi__mco__context));
  /* Initialize storage. */
  unsigned char* storage = (unsigned char*)storage_addr;
  /* Create the fiber. */
  koi__mco__fiber* fib = (koi__mco__fiber*)CreateFiberEx(desc->stack_size, desc->stack_size, FIBER_FLAG_FLOAT_SWITCH, koi__mco__wrap_main, co);
  if(!fib) {
    KOI__MCO_LOG("failed to create fiber");
    return KOI__MCO_MAKE_CONTEXT_ERROR;
  }
  context->fib = fib;
  co->context = context;
  co->stack_base = (void*)((size_t)fib->stack_base - desc->stack_size);
  co->stack_size = desc->stack_size;
  co->storage = storage;
  co->storage_size = desc->storage_size;
  return KOI__MCO_SUCCESS;
}

static void koi__mco__destroy_context(koi__mco_coro* co) {
  koi__mco__context* context = (koi__mco__context*)co->context;
  if(context && context->fib) {
    DeleteFiber(context->fib);
    context->fib = NULL;
  }
}

static KOI__MCO_FORCE_INLINE void koi__mco__init_desc_sizes(koi__mco_desc* desc, size_t stack_size) {
  desc->coro_size = koi__mco__align_forward(sizeof(koi__mco_coro), 16) +
                    koi__mco__align_forward(sizeof(koi__mco__context), 16) +
                    koi__mco__align_forward(desc->storage_size, 16) +
                    16;
  desc->stack_size = stack_size;
}

#elif defined(__EMSCRIPTEN__)

#include <emscripten/fiber.h>

#ifndef KOI__MCO_ASYNCFY_STACK_SIZE
#define KOI__MCO_ASYNCFY_STACK_SIZE 16384
#endif

typedef struct koi__mco__context {
  emscripten_fiber_t fib;
  emscripten_fiber_t* back_fib;
} koi__mco__context;

static emscripten_fiber_t* running_fib = NULL;
static unsigned char main_asyncify_stack[KOI__MCO_ASYNCFY_STACK_SIZE];
static emscripten_fiber_t main_fib;

static void koi__mco__wrap_main(void* co) {
  koi__mco__main((koi__mco_coro*)co);
}

static void koi__mco__jumpin(koi__mco_coro* co) {
  koi__mco__context* context = (koi__mco__context*)co->context;
  emscripten_fiber_t* back_fib = running_fib;
  if(!back_fib) {
    back_fib = &main_fib;
    emscripten_fiber_init_from_current_context(back_fib, main_asyncify_stack, KOI__MCO_ASYNCFY_STACK_SIZE);
  }
  running_fib = &context->fib;
  context->back_fib = back_fib;
  koi__mco__prepare_jumpin(co);
  emscripten_fiber_swap(back_fib, &context->fib); /* Do the context switch. */
}

static void koi__mco__jumpout(koi__mco_coro* co) {
  koi__mco__context* context = (koi__mco__context*)co->context;
  running_fib = context->back_fib;
  koi__mco__prepare_jumpout(co);
  emscripten_fiber_swap(&context->fib, context->back_fib); /* Do the context switch. */
}

static koi__mco_result koi__mco__create_context(koi__mco_coro* co, koi__mco_desc* desc) {
  if(emscripten_has_asyncify() != 1) {
    KOI__MCO_LOG("failed to create fiber because ASYNCIFY is not enabled");
    return KOI__MCO_MAKE_CONTEXT_ERROR;
  }
  /* Determine the context address. */
  size_t co_addr = (size_t)co;
  size_t context_addr = koi__mco__align_forward(co_addr + sizeof(koi__mco_coro), 16);
  size_t storage_addr = koi__mco__align_forward(context_addr + sizeof(koi__mco__context), 16);
  size_t stack_addr = koi__mco__align_forward(storage_addr + desc->storage_size, 16);
  size_t asyncify_stack_addr = koi__mco__align_forward(stack_addr + desc->stack_size, 16);
  /* Initialize context. */
  koi__mco__context* context = (koi__mco__context*)context_addr;
  memset(context, 0, sizeof(koi__mco__context));
  /* Initialize storage. */
  unsigned char* storage = (unsigned char*)storage_addr;
  /* Initialize stack. */
  void *stack_base = (void*)stack_addr;
  size_t stack_size = asyncify_stack_addr - stack_addr;
  void *asyncify_stack_base = (void*)asyncify_stack_addr;
  size_t asyncify_stack_size = co_addr + desc->coro_size - asyncify_stack_addr;
  /* Create the fiber. */
  emscripten_fiber_init(&context->fib, koi__mco__wrap_main, co, stack_base, stack_size, asyncify_stack_base, asyncify_stack_size);
  co->context = context;
  co->stack_base = stack_base;
  co->stack_size = stack_size;
  co->storage = storage;
  co->storage_size = desc->storage_size;
  return KOI__MCO_SUCCESS;
}

static void koi__mco__destroy_context(koi__mco_coro* co) {
  /* Nothing to do. */
  KOI__MCO__UNUSED(co);
}

static KOI__MCO_FORCE_INLINE void koi__mco__init_desc_sizes(koi__mco_desc* desc, size_t stack_size) {
  desc->coro_size = koi__mco__align_forward(sizeof(koi__mco_coro), 16) +
                    koi__mco__align_forward(sizeof(koi__mco__context), 16) +
                    koi__mco__align_forward(desc->storage_size, 16) +
                    koi__mco__align_forward(stack_size, 16) +
                    koi__mco__align_forward(KOI__MCO_ASYNCFY_STACK_SIZE, 16) +
                    16;
  desc->stack_size = stack_size; /* This is just a hint, it won't be the real one. */
}

#else

#error "Unsupported architecture for fibers method."

#endif

#endif /* KOI__MCO_USE_FIBERS */

/* ---------------------------------------------------------------------------------------------- */

#ifdef KOI__MCO_USE_ASYNCIFY

typedef struct _asyncify_stack_region {
  void* start;
  void* limit;
} _asyncify_stack_region;

typedef struct koi__mco__context {
  int rewind_id;
  _asyncify_stack_region stack_region;
} koi__mco__context;

__attribute__((import_module("asyncify"), import_name("start_unwind"))) void _asyncify_start_unwind(void*);
__attribute__((import_module("asyncify"), import_name("stop_unwind")))  void _asyncify_stop_unwind();
__attribute__((import_module("asyncify"), import_name("start_rewind"))) void _asyncify_start_rewind(void*);
__attribute__((import_module("asyncify"), import_name("stop_rewind")))  void _asyncify_stop_rewind();

KOI__MCO_NO_INLINE void koi__mco__jumpin(koi__mco_coro* co) {
  koi__mco__context* context = (koi__mco__context*)co->context;
  koi__mco__prepare_jumpin(co);
  if(context->rewind_id > 0) { /* Begin rewinding until last yield point. */
    _asyncify_start_rewind(&context->stack_region);
  }
  koi__mco__main(co); /* Run the coroutine function. */
  _asyncify_stop_unwind(); /* Stop saving coroutine stack. */
}

static KOI__MCO_NO_INLINE void koi__mco__finish_jumpout(koi__mco_coro* co, volatile int rewind_id) {
  koi__mco__context* context = (koi__mco__context*)co->context;
  int next_rewind_id = context->rewind_id + 1;
  if(rewind_id == next_rewind_id) { /* Begins unwinding the stack (save locals and call stack to rewind later) */
    koi__mco__prepare_jumpout(co);
    context->rewind_id = next_rewind_id;
    _asyncify_start_unwind(&context->stack_region);
  } else if(rewind_id == context->rewind_id) { /* Continue from yield point. */
    _asyncify_stop_rewind();
  }
  /* Otherwise, we should be rewinding, let it continue... */
}

KOI__MCO_NO_INLINE void koi__mco__jumpout(koi__mco_coro* co) {
  koi__mco__context* context = (koi__mco__context*)co->context;
  /*
  Save rewind point into a local, that should be restored when rewinding.
  That is "rewind_id != co->rewind_id + 1" may be true when rewinding.
  Use volatile here just to be safe from compiler optimizing this out.
  */
  volatile int rewind_id = context->rewind_id + 1;
  koi__mco__finish_jumpout(co, rewind_id);
}

static koi__mco_result koi__mco__create_context(koi__mco_coro* co, koi__mco_desc* desc) {
  /* Determine the context address. */
  size_t co_addr = (size_t)co;
  size_t context_addr = koi__mco__align_forward(co_addr + sizeof(koi__mco_coro), 16);
  size_t storage_addr = koi__mco__align_forward(context_addr + sizeof(koi__mco__context), 16);
  size_t stack_addr = koi__mco__align_forward(storage_addr + desc->storage_size, 16);
  /* Initialize context. */
  koi__mco__context* context = (koi__mco__context*)context_addr;
  memset(context, 0, sizeof(koi__mco__context));
  /* Initialize storage. */
  unsigned char* storage = (unsigned char*)storage_addr;
  /* Initialize stack. */
  void *stack_base = (void*)stack_addr;
  size_t stack_size = desc->stack_size;
  context->stack_region.start = stack_base;
  context->stack_region.limit = (void*)((size_t)stack_base + stack_size);
  co->context = context;
  co->stack_base = stack_base;
  co->stack_size = stack_size;
  co->storage = storage;
  co->storage_size = desc->storage_size;
  return KOI__MCO_SUCCESS;
}

static void koi__mco__destroy_context(koi__mco_coro* co) {
  /* Nothing to do. */
  KOI__MCO__UNUSED(co);
}

static KOI__MCO_FORCE_INLINE void koi__mco__init_desc_sizes(koi__mco_desc* desc, size_t stack_size) {
  desc->coro_size = koi__mco__align_forward(sizeof(koi__mco_coro), 16) +
                    koi__mco__align_forward(sizeof(koi__mco__context), 16) +
                    koi__mco__align_forward(desc->storage_size, 16) +
                    koi__mco__align_forward(stack_size, 16) +
                    16;
  desc->stack_size = stack_size; /* This is just a hint, it won't be the real one. */
}

#endif /* KOI__MCO_USE_ASYNCIFY */

/* ---------------------------------------------------------------------------------------------- */

koi__mco_desc koi__mco_desc_init(void (*func)(koi__mco_coro* co), size_t stack_size) {
  if(stack_size != 0) {
    /* Stack size should be at least `KOI__MCO_MIN_STACK_SIZE`. */
    if(stack_size < KOI__MCO_MIN_STACK_SIZE) {
      stack_size = KOI__MCO_MIN_STACK_SIZE;
    }
  } else {
    stack_size = KOI__MCO_DEFAULT_STACK_SIZE;
  }
  stack_size = koi__mco__align_forward(stack_size, 16); /* Stack size should be aligned to 16 bytes. */
  koi__mco_desc desc;
  memset(&desc, 0, sizeof(koi__mco_desc));
#ifndef KOI__MCO_NO_DEFAULT_ALLOCATOR
  /* Set default allocators. */
  desc.alloc_cb = koi__mco_alloc;
  desc.dealloc_cb = koi__mco_dealloc;
#endif
  desc.func = func;
  desc.storage_size = KOI__MCO_DEFAULT_STORAGE_SIZE;
  koi__mco__init_desc_sizes(&desc, stack_size);
  return desc;
}

static koi__mco_result koi__mco__validate_desc(koi__mco_desc* desc) {
  if(!desc) {
    KOI__MCO_LOG("coroutine description is NULL");
    return KOI__MCO_INVALID_ARGUMENTS;
  }
  if(!desc->func) {
    KOI__MCO_LOG("coroutine function in invalid");
    return KOI__MCO_INVALID_ARGUMENTS;
  }
  if(desc->stack_size < KOI__MCO_MIN_STACK_SIZE) {
    KOI__MCO_LOG("coroutine stack size is too small");
    return KOI__MCO_INVALID_ARGUMENTS;
  }
  if(desc->coro_size < sizeof(koi__mco_coro)) {
    KOI__MCO_LOG("coroutine size is invalid");
    return KOI__MCO_INVALID_ARGUMENTS;
  }
  return KOI__MCO_SUCCESS;
}

koi__mco_result koi__mco_init(koi__mco_coro* co, koi__mco_desc* desc) {
  if(!co) {
    KOI__MCO_LOG("attempt to initialize an invalid coroutine");
    return KOI__MCO_INVALID_COROUTINE;
  }
  memset(co, 0, sizeof(koi__mco_coro));
  /* Validate coroutine description. */
  koi__mco_result res = koi__mco__validate_desc(desc);
  if(res != KOI__MCO_SUCCESS)
    return res;
  /* Create the coroutine. */
  res = koi__mco__create_context(co, desc);
  if(res != KOI__MCO_SUCCESS)
    return res;
  co->state = KOI__MCO_SUSPENDED; /* We initialize in suspended state. */
  co->dealloc_cb = desc->dealloc_cb;
  co->coro_size = desc->coro_size;
  co->allocator_data = desc->allocator_data;
  co->func = desc->func;
  co->user_data = desc->user_data;
#ifdef KOI__MCO__USE_TSAN
  co->tsan_fiber = __tsan_create_fiber(0);
#endif
  co->magic_number = KOI__MCO_MAGIC_NUMBER;
  return KOI__MCO_SUCCESS;
}

koi__mco_result koi__mco_uninit(koi__mco_coro* co) {
  if(!co) {
    KOI__MCO_LOG("attempt to uninitialize an invalid coroutine");
    return KOI__MCO_INVALID_COROUTINE;
  }
  /* Cannot uninitialize while running. */
  if(!(co->state == KOI__MCO_SUSPENDED || co->state == KOI__MCO_DEAD)) {
    KOI__MCO_LOG("attempt to uninitialize a coroutine that is not dead or suspended");
    return KOI__MCO_INVALID_OPERATION;
  }
  /* The coroutine is now dead and cannot be used anymore. */
  co->state = KOI__MCO_DEAD;
#ifdef KOI__MCO__USE_TSAN
  if(co->tsan_fiber != NULL) {
    __tsan_destroy_fiber(co->tsan_fiber);
    co->tsan_fiber = NULL;
  }
#endif
  koi__mco__destroy_context(co);
  return KOI__MCO_SUCCESS;
}

koi__mco_result koi__mco_create(koi__mco_coro** out_co, koi__mco_desc* desc) {
  /* Validate input. */
  if(!out_co) {
    KOI__MCO_LOG("coroutine output pointer is NULL");
    return KOI__MCO_INVALID_POINTER;
  }
  if(!desc || !desc->alloc_cb || !desc->dealloc_cb) {
    *out_co = NULL;
    KOI__MCO_LOG("coroutine allocator description is not set");
    return KOI__MCO_INVALID_ARGUMENTS;
  }
  /* Allocate the coroutine. */
  koi__mco_coro* co = (koi__mco_coro*)desc->alloc_cb(desc->coro_size, desc->allocator_data);
  if(!co) {
    KOI__MCO_LOG("coroutine allocation failed");
    *out_co = NULL;
    return KOI__MCO_OUT_OF_MEMORY;
  }
  /* Initialize the coroutine. */
  koi__mco_result res = koi__mco_init(co, desc);
  if(res != KOI__MCO_SUCCESS) {
    desc->dealloc_cb(co, desc->coro_size, desc->allocator_data);
    *out_co = NULL;
    return res;
  }
  *out_co = co;
  return KOI__MCO_SUCCESS;
}

koi__mco_result koi__mco_destroy(koi__mco_coro* co) {
  if(!co) {
    KOI__MCO_LOG("attempt to destroy an invalid coroutine");
    return KOI__MCO_INVALID_COROUTINE;
  }
  /* Uninitialize the coroutine first. */
  koi__mco_result res = koi__mco_uninit(co);
  if(res != KOI__MCO_SUCCESS)
    return res;
  /* Free the coroutine. */
  if(!co->dealloc_cb) {
    KOI__MCO_LOG("attempt destroy a coroutine that has no free callback");
    return KOI__MCO_INVALID_POINTER;
  }
  co->dealloc_cb(co, co->coro_size, co->allocator_data);
  return KOI__MCO_SUCCESS;
}

koi__mco_result koi__mco_resume(koi__mco_coro* co) {
  if(!co) {
    KOI__MCO_LOG("attempt to resume an invalid coroutine");
    return KOI__MCO_INVALID_COROUTINE;
  }
  if(co->state != KOI__MCO_SUSPENDED) { /* Can only resume coroutines that are suspended. */
    KOI__MCO_LOG("attempt to resume a coroutine that is not suspended");
    return KOI__MCO_NOT_SUSPENDED;
  }
  co->state = KOI__MCO_RUNNING; /* The coroutine is now running. */
  koi__mco__jumpin(co);
  return KOI__MCO_SUCCESS;
}

koi__mco_result koi__mco_yield(koi__mco_coro* co) {
  if(!co) {
    KOI__MCO_LOG("attempt to yield an invalid coroutine");
    return KOI__MCO_INVALID_COROUTINE;
  }
#ifdef KOI__MCO_USE_ASYNCIFY
  /* Asyncify already checks for stack overflow. */
#else
  /* This check happens when the stack overflow already happened, but better later than never. */
  volatile size_t dummy;
  size_t stack_addr = (size_t)&dummy;
  size_t stack_min = (size_t)co->stack_base;
  size_t stack_max = stack_min + co->stack_size;
  if(co->magic_number != KOI__MCO_MAGIC_NUMBER || stack_addr < stack_min || stack_addr > stack_max) { /* Stack overflow. */
    KOI__MCO_LOG("coroutine stack overflow, try increasing the stack size");
    return KOI__MCO_STACK_OVERFLOW;
  }
#endif
  if(co->state != KOI__MCO_RUNNING) {  /* Can only yield coroutines that are running. */
    KOI__MCO_LOG("attempt to yield a coroutine that is not running");
    return KOI__MCO_NOT_RUNNING;
  }
  co->state = KOI__MCO_SUSPENDED; /* The coroutine is now suspended. */
  koi__mco__jumpout(co);
  return KOI__MCO_SUCCESS;
}

koi__mco_state koi__mco_status(koi__mco_coro* co) {
  if(co != NULL) {
    return co->state;
  }
  return KOI__MCO_DEAD;
}

void* koi__mco_get_user_data(koi__mco_coro* co) {
  if(co != NULL) {
    return co->user_data;
  }
  return NULL;
}

koi__mco_result koi__mco_push(koi__mco_coro* co, const void* src, size_t len) {
  if(!co) {
    KOI__MCO_LOG("attempt to use an invalid coroutine");
    return KOI__MCO_INVALID_COROUTINE;
  } else if(len > 0) {
    size_t bytes_stored = co->bytes_stored + len;
    if(bytes_stored > co->storage_size) {
      KOI__MCO_LOG("attempt to push too many bytes into coroutine storage");
      return KOI__MCO_NOT_ENOUGH_SPACE;
    }
    if(!src) {
      KOI__MCO_LOG("attempt push a null pointer into coroutine storage");
      return KOI__MCO_INVALID_POINTER;
    }
    memcpy(&co->storage[co->bytes_stored], src, len);
    co->bytes_stored = bytes_stored;
  }
  return KOI__MCO_SUCCESS;
}

koi__mco_result koi__mco_pop(koi__mco_coro* co, void* dest, size_t len) {
  if(!co) {
    KOI__MCO_LOG("attempt to use an invalid coroutine");
    return KOI__MCO_INVALID_COROUTINE;
  } else if(len > 0) {
    if(len > co->bytes_stored) {
      KOI__MCO_LOG("attempt to pop too many bytes from coroutine storage");
      return KOI__MCO_NOT_ENOUGH_SPACE;
    }
    size_t bytes_stored = co->bytes_stored - len;
    if(dest) {
      memcpy(dest, &co->storage[bytes_stored], len);
    }
    co->bytes_stored = bytes_stored;
#ifdef KOI__MCO_ZERO_MEMORY
    /* Clear garbage in the discarded storage. */
    memset(&co->storage[bytes_stored], 0, len);
#endif
  }
  return KOI__MCO_SUCCESS;
}

koi__mco_result koi__mco_peek(koi__mco_coro* co, void* dest, size_t len) {
  if(!co) {
    KOI__MCO_LOG("attempt to use an invalid coroutine");
    return KOI__MCO_INVALID_COROUTINE;
  } else if(len > 0) {
    if(len > co->bytes_stored) {
      KOI__MCO_LOG("attempt to peek too many bytes from coroutine storage");
      return KOI__MCO_NOT_ENOUGH_SPACE;
    }
    if(!dest) {
      KOI__MCO_LOG("attempt peek into a null pointer");
      return KOI__MCO_INVALID_POINTER;
    }
    memcpy(dest, &co->storage[co->bytes_stored - len], len);
  }
  return KOI__MCO_SUCCESS;
}

size_t koi__mco_get_bytes_stored(koi__mco_coro* co) {
  if(co == NULL) {
    return 0;
  }
  return co->bytes_stored;
}

size_t koi__mco_get_storage_size(koi__mco_coro* co) {
  if(co == NULL) {
    return 0;
  }
  return co->storage_size;
}

#ifdef KOI__MCO_NO_MULTITHREAD
koi__mco_coro* koi__mco_running(void) {
  return koi__mco_current_co;
}
#else
static KOI__MCO_NO_INLINE koi__mco_coro* koi__mco__running(void) {
  return koi__mco_current_co;
}
koi__mco_coro* koi__mco_running(void) {
  /*
  Compilers aggressively optimize the use of TLS by caching loads.
  Since fiber code can migrate between threads it’s possible for the load to be stale.
  To prevent this from happening we avoid inline functions.
  */
  koi__mco_coro* (*volatile func)(void) = koi__mco__running;
  return func();
}
#endif

const char* koi__mco_result_description(koi__mco_result res) {
  switch(res) {
    case KOI__MCO_SUCCESS:
      return "No error";
    case KOI__MCO_GENERIC_ERROR:
      return "Generic error";
    case KOI__MCO_INVALID_POINTER:
      return "Invalid pointer";
    case KOI__MCO_INVALID_COROUTINE:
      return "Invalid coroutine";
    case KOI__MCO_NOT_SUSPENDED:
      return "Coroutine not suspended";
    case KOI__MCO_NOT_RUNNING:
      return "Coroutine not running";
    case KOI__MCO_MAKE_CONTEXT_ERROR:
      return "Make context error";
    case KOI__MCO_SWITCH_CONTEXT_ERROR:
      return "Switch context error";
    case KOI__MCO_NOT_ENOUGH_SPACE:
      return "Not enough space";
    case KOI__MCO_OUT_OF_MEMORY:
      return "Out of memory";
    case KOI__MCO_INVALID_ARGUMENTS:
      return "Invalid arguments";
    case KOI__MCO_INVALID_OPERATION:
      return "Invalid operation";
    case KOI__MCO_STACK_OVERFLOW:
      return "Stack overflow";
  }
  return "Unknown error";
}

#ifdef __cplusplus
}
#endif

#endif /* KOI__MINICORO_IMPL */

/*
This software is available as a choice of the following licenses. Choose
whichever you prefer.

===============================================================================
ALTERNATIVE 1 - Public Domain (www.unlicense.org)
===============================================================================
This is free and unencumbered software released into the public domain.

Anyone is free to copy, modify, publish, use, compile, sell, or distribute this
software, either in source code form or as a compiled binary, for any purpose,
commercial or non-commercial, and by any means.

In jurisdictions that recognize copyright laws, the author or authors of this
software dedicate any and all copyright interest in the software to the public
domain. We make this dedication for the benefit of the public at large and to
the detriment of our heirs and successors. We intend this dedication to be an
overt act of relinquishment in perpetuity of all present and future rights to
this software under copyright law.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

For more information, please refer to <http://unlicense.org/>

===============================================================================
ALTERNATIVE 2 - MIT No Attribution
===============================================================================
Copyright (c) 2021-2023 Eduardo Bart (https://github.com/edubart/minicoro)

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
/* ---- END GENERATED minicoro ---- */
#endif

typedef struct koi__sched {
  const koi__job *job;
  unsigned wid[3], n, cur;
  unsigned char *finished;
  char *stacks; /* n stacks of KOI__FIBER_STACK bytes */
  unsigned cap;
#ifdef __EMSCRIPTEN__
  emscripten_fiber_t main, *f;
  char *astacks; /* Asyncify stacks */
  char main_astack[16384];
#else
  char *coros; /* n minicoro coroutines of coro_size bytes, stacks included */
  size_t coro_size;
#endif
} koi__sched;

static _Thread_local koi__sched *koi__cur_sched;
#ifdef __EMSCRIPTEN__
static void koi__jspi_barrier(void);
#endif

static int koi__sched_reserve(koi__sched *s, unsigned n) {
  if (n <= s->cap) return 1;
  free(s->finished);
  s->finished = calloc(n, 1);
  s->cap = n;
#ifdef __EMSCRIPTEN__
  free(s->astacks);
  s->astacks = malloc((size_t)n * 16384);
  s->stacks = malloc((size_t)n * KOI__FIBER_STACK);
  s->f = calloc(n, sizeof *s->f);
  if (!s->astacks || !s->stacks || !s->f) s->cap = 0;
#else
  free(s->coros);
  s->coro_size = koi__mco_desc_init(NULL, KOI__FIBER_STACK).coro_size;
  s->coros = malloc((size_t)n * s->coro_size);
  if (!s->coros) s->cap = 0;
#endif
  if (!s->finished) s->cap = 0;
  return s->cap != 0;
}

static __attribute__((unused)) void koi__sched_free(koi__sched *s) {
  if (!s) return;
  free(s->finished);
#ifdef __EMSCRIPTEN__
  free(s->stacks);
  free(s->f);
  free(s->astacks);
#else
  free(s->coros);
#endif
  free(s);
}

#ifdef __EMSCRIPTEN__
static void koi__fiber_entry(void *arg) {
  koi__sched *s = arg;
  unsigned me = s->cur;
  s->job->k->host(s->job->frame);
  s->finished[me] = 1;
  emscripten_fiber_swap(&s->f[me], &s->main); /* never resumed */
}
#else
static koi__mco_coro *koi__fiber(koi__sched *s, unsigned i) { return (koi__mco_coro *)(s->coros + (size_t)i * s->coro_size); }

static void koi__fiber_entry(koi__mco_coro *co) {
  koi__sched *s = co->user_data;
  unsigned me = s->cur;
  s->job->k->host(s->job->frame);
  s->finished[me] = 1; /* returns to koi__mco_resume */
}
#endif

void koi__host_barrier(void) {
  koi__sched *s = koi__cur_sched;
#ifdef __EMSCRIPTEN__
  if (!s) return koi__jspi_barrier();
#endif
  if (!s) return; /* not in a fiber: plain host code */
#ifdef __EMSCRIPTEN__
  emscripten_fiber_swap(&s->f[s->cur], &s->main);
#else
  koi__mco_yield(koi__fiber(s, s->cur));
#endif
}

/* Runs the n invocations of one workgroup as fibers, round by round: each
 * round resumes every unfinished invocation until its next barrier. */
static koi_result koi__run_fibers(koi__sched **sp, const koi__job *j, const unsigned wid[3], unsigned n) {
  if (!*sp && !(*sp = calloc(1, sizeof **sp))) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  koi__sched *s = *sp;
  if (!koi__sched_reserve(s, n)) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory for fiber stacks");
  s->job = j;
  memcpy(s->wid, wid, sizeof s->wid);
  s->n = n;
#ifdef __EMSCRIPTEN__
  emscripten_fiber_init_from_current_context(&s->main, s->main_astack, sizeof s->main_astack);
#endif
  for (unsigned i = 0; i < n; ++i) {
    s->finished[i] = 0;
#ifdef __EMSCRIPTEN__
    emscripten_fiber_init(&s->f[i], koi__fiber_entry, s, s->stacks + (size_t)i * KOI__FIBER_STACK, KOI__FIBER_STACK,
                          s->astacks + (size_t)i * 16384, 16384);
#else
    koi__mco_desc d = koi__mco_desc_init(koi__fiber_entry, KOI__FIBER_STACK);
    d.user_data = s;
    if (koi__mco_init(koi__fiber(s, i), &d) != KOI__MCO_SUCCESS) {
      while (i--) koi__mco_uninit(koi__fiber(s, i));
      return koi__fail(KOI_ERROR_INTERNAL, "cannot create a fiber");
    }
#endif
  }
  koi__sched *prev = koi__cur_sched;
  koi__cur_sched = s;
  for (unsigned alive = n; alive;) {
    for (unsigned i = 0; i < n; ++i) {
      if (s->finished[i]) continue;
      s->cur = i;
      koi__set_invocation(j->k->wg, wid, j->g, i);
#ifdef __EMSCRIPTEN__
      emscripten_fiber_swap(&s->main, &s->f[i]);
#else
      koi__mco_resume(koi__fiber(s, i));
#endif
      if (s->finished[i]) --alive;
    }
  }
#ifndef __EMSCRIPTEN__
  for (unsigned i = 0; i < n; ++i) koi__mco_uninit(koi__fiber(s, i));
#endif
  koi__cur_sched = prev;
  return KOI_SUCCESS;
}

/* ------------------------------------------------------------- JSPI */
#ifdef __EMSCRIPTEN__
EM_JS_DEPS(koi__cpu_deps, "$stackSave,$stackRestore,$runtimeKeepaliveCounter,$runtimeKeepalivePop");

/* Asyncify builds have Asyncify.State; JSPI builds do not. (koi_jspi.js's
 * koiPromisingDepth is not set yet while main runs.) */
EM_JS(int, koi__js_is_jspi, (void), { return typeof Asyncify === 'undefined' || !Asyncify.State ? 1 : 0; });

static const koi__job *koi__jspi_job; /* while a workgroup runs under JSPI */
static unsigned koi__jspi_wid[3];
static unsigned koi__jspi_me; /* the invocation running now */

/* One invocation; called from JS through WebAssembly.promising (koicc adds
 * it to -sJSPI_EXPORTS), on the C stack JS set up for it. */
EMSCRIPTEN_KEEPALIVE void koi__jspi_invocation(unsigned i);
EMSCRIPTEN_KEEPALIVE void koi__jspi_invocation(unsigned i) {
  koi__jspi_me = i;
  koi__set_invocation(koi__jspi_job->k->wg, koi__jspi_wid, koi__jspi_job->g, i);
  koi__jspi_job->k->host(koi__jspi_job->frame);
}

EM_ASYNC_JS(void, koi__js_jspi_barrier, (unsigned i), {
  var sp = stackSave();
  await new Promise((resolve) => {
    Module.koiBarrierWait.push(resolve);
    Module.koiBarrierRelease();
  });
  stackRestore(sp);
});

EM_ASYNC_JS(int, koi__js_jspi_group, (unsigned n, unsigned stacks, unsigned size), {
  var sp = stackSave();
  Module.koiBarrierWait = [];
  Module.koiBarrierAlive = n;
  Module.koiBarrierRelease = () => {
    var w = Module.koiBarrierWait;
    if (w.length && w.length >= Module.koiBarrierAlive) {
      Module.koiBarrierWait = [];
      w.forEach((f) => f());
    }
  };
  var run = Module['_koi__jspi_invocation'];
  var all = [];
  try {
    for (var i = 0; i < n; ++i) {
      stackRestore(stacks + (i + 1) * size);
      all.push(Promise.resolve(run(i)).finally(() => {
        Module.koiBarrierAlive--;
        Module.koiBarrierRelease();
      }));
    }
    await Promise.all(all);
  } finally {
    stackRestore(sp);
  }
  return 0;
});

/* Asyncify: the workgroups of a launch with barriers (see the top). */
static const koi__job *koi__async_job;
static koi_result koi__async_r;
static koi_result koi__run_group(const koi__job *j, unsigned gi);

EMSCRIPTEN_KEEPALIVE void koi__asyncify_run(void);
EMSCRIPTEN_KEEPALIVE void koi__asyncify_run(void) {
  koi_result r = KOI_SUCCESS;
  for (unsigned gi = 0; gi < koi__async_job->total && r == KOI_SUCCESS; ++gi) r = koi__run_group(koi__async_job, gi);
  koi__async_r = r;
}

/* The fiber code uses Asyncify.currData, which holds main's sleep, so it is
 * saved; and fiber switches keep the runtime alive (Asyncify.maybeStopUnwind)
 * for a rewind that the fiber code does itself, which is undone. */
EM_ASYNC_JS(void, koi__js_asyncify_run, (void), {
  await null; /* let main finish unwinding */
  var keep = runtimeKeepaliveCounter, data = Asyncify.currData;
  try {
    Module['_koi__asyncify_run']();
  } finally {
    Asyncify.currData = data;
    while (runtimeKeepaliveCounter > keep) runtimeKeepalivePop();
  }
});

/* A barrier: wait for the others, then become this invocation again. */
static void koi__jspi_barrier(void) {
  if (!koi__jspi_job) return;
  unsigned me = koi__jspi_me;
  koi__js_jspi_barrier(me);
  koi__jspi_me = me;
  koi__set_invocation(koi__jspi_job->k->wg, koi__jspi_wid, koi__jspi_job->g, me);
}

static char *koi__jspi_stacks;
static unsigned koi__jspi_cap;

static koi_result koi__run_jspi(const koi__job *j, const unsigned wid[3], unsigned n) {
  if (n > koi__jspi_cap) {
    free(koi__jspi_stacks);
    koi__jspi_stacks = malloc((size_t)n * KOI__FIBER_STACK);
    koi__jspi_cap = koi__jspi_stacks ? n : 0;
    if (!koi__jspi_stacks) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory for invocation stacks");
  }
  koi__jspi_job = j;
  memcpy(koi__jspi_wid, wid, sizeof koi__jspi_wid);
  koi__js_jspi_group(n, (unsigned)(uintptr_t)koi__jspi_stacks, KOI__FIBER_STACK);
  koi__jspi_job = NULL;
  return KOI_SUCCESS;
}
#endif

/* ------------------------------------------------------------- workgroups */
static _Thread_local koi__sched *koi__tls_sched; /* this thread's fibers, reused */

/* ------------------------------------------------- workgroup memory */
#if defined(__ELF__) || defined(__EMSCRIPTEN__)
/* Weak: a program may have no __workgroup__ variables. */
extern char __start_koi_wg[] __attribute__((weak)), __stop_koi_wg[] __attribute__((weak));
#ifdef __EMSCRIPTEN__
static void koi__wg_clear(void) {
  if ((char *)__start_koi_wg != (char *)__stop_koi_wg) memset(__start_koi_wg, 0, (size_t)(__stop_koi_wg - __start_koi_wg));
}
#else
static _Thread_local char *koi__wg_mem; /* this thread's copy of koi_wg */
static _Thread_local int koi__wg_found;

static int koi__wg_find(struct dl_phdr_info *info, size_t size, void *data) {
  (void)size, (void)data;
  for (int i = 0; i < info->dlpi_phnum; ++i) {
    const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
    if (ph->p_type != PT_TLS) continue;
    char *tmpl = (char *)(info->dlpi_addr + ph->p_vaddr);
    if (__start_koi_wg < tmpl || __stop_koi_wg > tmpl + ph->p_memsz || !info->dlpi_tls_data) continue;
    koi__wg_mem = (char *)info->dlpi_tls_data + (__start_koi_wg - tmpl);
    return 1;
  }
  return 0;
}

static void koi__wg_clear(void) {
  if ((char *)__start_koi_wg == (char *)__stop_koi_wg) return; /* pointers: gcc -Warray-compare */
  if (!koi__wg_found) {
    dl_iterate_phdr(koi__wg_find, NULL);
    koi__wg_found = 1;
  }
  if (koi__wg_mem) memset(koi__wg_mem, 0, (size_t)(__stop_koi_wg - __start_koi_wg));
}
#endif
#elif defined(__APPLE__)
/* Mach-O keeps a thread-local section's template (getsectiondata) and gives
 * each thread a copy laid out the same way. The anchor's address on this
 * thread, minus its offset in the template ($tlv$init is its template
 * symbol), is this thread's copy of the section. */
_Thread_local __attribute__((section("__DATA,__koi_wg,thread_local_zerofill"), used, visibility("hidden"))) char koi__wg_anchor;
extern char koi__wg_anchor_init __asm__("_koi__wg_anchor$tlv$init") __attribute__((visibility("hidden")));
static _Thread_local char *koi__wg_mem; /* this thread's copy of __koi_wg */
static _Thread_local size_t koi__wg_size;

static void koi__wg_clear(void) {
  if (!koi__wg_mem) {
    Dl_info di;
    unsigned long n = 0;
    char *tmpl = dladdr(&koi__wg_anchor_init, &di)
                     ? (char *)getsectiondata((const struct mach_header_64 *)di.dli_fbase, "__DATA", "__koi_wg", &n)
                     : NULL;
    if (!tmpl) return;
    koi__wg_mem = &koi__wg_anchor - (&koi__wg_anchor_init - tmpl);
    koi__wg_size = n;
  }
  memset(koi__wg_mem, 0, koi__wg_size);
}
#else
static void koi__wg_clear(void) {} /* other object formats: not cleared */
#endif

static koi_result koi__run_group(const koi__job *j, unsigned gi) {
  const koi__kernel *k = j->k;
  koi__wg_clear();
  unsigned wid[3] = {gi % j->g[0], gi / j->g[0] % j->g[1], gi / (j->g[0] * j->g[1])};
  unsigned n = k->wg[0] * k->wg[1] * k->wg[2];
  if (!(k->flags & KOI__BARRIER)) {
    for (unsigned i = 0; i < n; ++i) {
      koi__set_invocation(k->wg, wid, j->g, i);
      k->host(j->frame);
    }
    return KOI_SUCCESS;
  }
#ifdef __EMSCRIPTEN__
  if (koi__js_is_jspi()) return koi__run_jspi(j, wid, n);
#endif
  return koi__run_fibers(&koi__tls_sched, j, wid, n);
}

#ifndef __EMSCRIPTEN__
/* The thread pool of a CPU context. The launching thread works too. */
struct koi__pool {
  pthread_t *threads;
  unsigned n;
  pthread_mutex_t m;
  pthread_cond_t go, done;
  koi__job *job;
  unsigned gen, busy;
  int quit;
  koi_result err;
};

static void koi__work(struct koi__pool *p, koi__job *j) {
  unsigned gi;
  while ((gi = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED)) < j->total) {
    koi_result r = koi__run_group(j, gi);
    if (r != KOI_SUCCESS && p) {
      pthread_mutex_lock(&p->m);
      if (p->err == KOI_SUCCESS) p->err = r;
      pthread_mutex_unlock(&p->m);
    }
  }
}

static void *koi__worker(void *arg) {
  struct koi__pool *p = arg;
  unsigned seen = 0;
  pthread_mutex_lock(&p->m);
  for (;;) {
    while (!p->quit && p->gen == seen) pthread_cond_wait(&p->go, &p->m);
    if (p->quit) break;
    seen = p->gen;
    koi__job *j = p->job;
    pthread_mutex_unlock(&p->m);
    koi__work(p, j);
    pthread_mutex_lock(&p->m);
    if (--p->busy == 0) pthread_cond_signal(&p->done);
  }
  pthread_mutex_unlock(&p->m);
  koi__sched_free(koi__tls_sched);
  koi__tls_sched = NULL;
  return NULL;
}

static unsigned koi__host_threads(void) {
  const char *e = getenv("KOI_HOST_THREADS");
  long n = e && *e ? strtol(e, NULL, 10) : sysconf(_SC_NPROCESSORS_ONLN);
  return n < 1 ? 1 : n > 256 ? 256 : (unsigned)n;
}

static struct koi__pool *koi__pool_create(unsigned nthreads) {
  struct koi__pool *p = calloc(1, sizeof *p);
  if (!p) return NULL;
  pthread_mutex_init(&p->m, NULL);
  pthread_cond_init(&p->go, NULL);
  pthread_cond_init(&p->done, NULL);
  p->threads = calloc(nthreads, sizeof *p->threads);
  for (unsigned i = 0; p->threads && i < nthreads; ++i) {
    if (pthread_create(&p->threads[p->n], NULL, koi__worker, p)) break;
    ++p->n;
  }
  return p;
}

static void koi__pool_destroy(struct koi__pool *p) {
  if (!p) return;
  pthread_mutex_lock(&p->m);
  p->quit = 1;
  pthread_cond_broadcast(&p->go);
  pthread_mutex_unlock(&p->m);
  for (unsigned i = 0; i < p->n; ++i) pthread_join(p->threads[i], NULL);
  free(p->threads);
  pthread_mutex_destroy(&p->m);
  pthread_cond_destroy(&p->go);
  pthread_cond_destroy(&p->done);
  free(p);
}
#endif

/* koiw_wgsl reached in the host pass (koi.h): the first place, per launch. */
static atomic_int koi__wgsl_hit;
static const char *koi__wgsl_file;
static int koi__wgsl_line;

void koi__wgsl_host(const char *file, int line) {
  int z = 0;
  if (atomic_compare_exchange_strong(&koi__wgsl_hit, &z, 1)) {
    koi__wgsl_file = file;
    koi__wgsl_line = line;
  }
}

static koi_result koi__host_run(koi_context *c, const koi__kernel *k, const void *frame, koi_dim3 g);

/* What a CPU context needs of a kernel: a C body, without textures or samplers. */
static koi_result koi__host_check(const koi__kernel *k) {
  if (k->stage != KOI__STAGE_COMPUTE)
    return koi__fail(KOI_ERROR_UNSUPPORTED, "shader %s: CPU contexts cannot draw", k->name);
  if (!k->host && !(k->backends & KOI__BK_CPU) && !(k->flags & KOI__WGSL_BODY))
    return koi__fail(KOI_ERROR_UNSUPPORTED, "kernel %s was not compiled for the CPU backend (see koicc --koi-backends)",
                     k->name);
  if (!k->host && (k->flags & KOI__WGSL_BODY))
    return koi__fail(KOI_ERROR_UNSUPPORTED, "kernel %s has a WGSL body (koiw_wgsl_file) and no C body, which CPU contexts "
                    "need", k->name);
  if (!k->host)
    return koi__fail(KOI_ERROR_UNSUPPORTED, "kernel %s uses textures or samplers, which CPU contexts do not support",
                   k->name);
  return KOI_SUCCESS;
}

koi_result koi__host_launch(koi_context *c, const koi__kernel *k, const void *frame, koi_dim3 g) {
  koi_result hr = koi__host_check(k);
  if (hr != KOI_SUCCESS) return hr;
  atomic_store(&koi__wgsl_hit, 0);
  koi_result r = koi__host_run(c, k, frame, g);
  if (atomic_load(&koi__wgsl_hit) && r == KOI_SUCCESS)
    r = koi__fail(KOI_ERROR_UNSUPPORTED, "kernel %s reached inline device code (koiw_wgsl or koiv_glsl at %s:%d), which CPU contexts cannot run "
                 "(give C code under #ifndef __KOI_DEVICE__)", k->name, koi__wgsl_file, koi__wgsl_line);
  return r;
}

static koi_result koi__host_run(koi_context *c, const koi__kernel *k, const void *frame, koi_dim3 g) {
  koi__job j = {k, frame, {g.x, g.y, g.z}, 0, 0};
  uint64_t total = (uint64_t)g.x * g.y * g.z;
  if (!total) return KOI_SUCCESS;
  if (total > 0xffffffffu) return koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "kernel %s: too many workgroups", k->name);
  j.total = (unsigned)total;
  koi_result r = KOI_SUCCESS;
#ifdef __EMSCRIPTEN__
  if ((k->flags & KOI__BARRIER) && koi__js_is_jspi() && !koi__js_can_block())
    return koi__fail(KOI_ERROR_UNSUPPORTED, "kernel %s has barriers, which a CPU context under JSPI runs only below "
                                         "main (build with -sASYNCIFY to launch it elsewhere)", k->name);
  if ((k->flags & KOI__BARRIER) && !koi__js_is_jspi()) {
    koi__async_job = &j;
    koi__async_r = (koi_result)-1;
    koi__js_asyncify_run();
    koi__async_job = NULL;
    if (koi__async_r == (koi_result)-1) return koi__fail(KOI_ERROR_INTERNAL, "kernel %s did not run", k->name);
    return koi__async_r;
  }
  for (unsigned gi = 0; gi < j.total && r == KOI_SUCCESS; ++gi) r = koi__run_group(&j, gi);
#else
  struct koi__pool *p = c->pool;
  if (j.total == 1 || !p || !p->n) { /* on this thread: easy to follow in a debugger */
    for (unsigned gi = 0; gi < j.total && r == KOI_SUCCESS; ++gi) r = koi__run_group(&j, gi);
    return r;
  }
  pthread_mutex_lock(&p->m);
  p->job = &j;
  p->busy = p->n;
  p->err = KOI_SUCCESS;
  ++p->gen;
  pthread_cond_broadcast(&p->go);
  pthread_mutex_unlock(&p->m);
  koi__work(p, &j);
  pthread_mutex_lock(&p->m);
  while (p->busy) pthread_cond_wait(&p->done, &p->m);
  r = p->err;
  pthread_mutex_unlock(&p->m);
#endif
  return r;
}

/* ------------------------------------------------------------- contexts */
koi_result koi_init_host(koi_context **out) {
  koi_context *c = calloc(1, sizeof *c);
  if (!c) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  c->host = 1;
  c->va_base = 0;
  c->va_end = UINTPTR_MAX;
  /* WebGPU's limits where Koi checks them, so programs behave the same. */
  c->limits = (WGPULimits)WGPU_LIMITS_INIT;
  c->limits.maxBufferSize = (uint64_t)SIZE_MAX / 2;
  c->limits.maxStorageBufferBindingSize = 0xfffffff0u;
  c->limits.maxStorageBuffersPerShaderStage = KOI__MAX_BINDINGS;
  c->limits.maxComputeWorkgroupsPerDimension = 65535;
  c->limits.maxImmediateSize = 0;
  pthread_mutex_init(&c->lock, NULL);
#ifndef __EMSCRIPTEN__
  unsigned n = koi__host_threads();
  if (n > 1) c->pool = koi__pool_create(n - 1);
#endif
  if (getenv("KOI_DEBUG")) fprintf(stderr, "koi: adapter: host (CPU runtime)\n");
  koi_set_context(c);
  if (out) *out = c;
  return KOI_SUCCESS;
}

void koi__host_destroy(koi_context *c) {
#ifndef __EMSCRIPTEN__
  koi__pool_destroy(c->pool);
#endif
  c->pool = NULL;
}

/* ------------------------------------------------------------- memory */
/* Device memory is host memory, zeroed like WebGPU buffers. Allocations get
 * 256 bytes of slack, so a pointer one past the end never lands in the next
 * allocation. `allocs` is kept sorted by address. */
koi_result koi__host_malloc(koi_context *c, void **dptr, size_t size) {
  if (size > c->limits.maxBufferSize)
    return koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "koi_malloc: %zu bytes exceeds the maximum buffer size", size);
  size_t bytes = (size + 256) / 256 * 256;
  void *p = aligned_alloc(256, bytes);
  if (!p) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "koi_malloc: out of host memory (%zu bytes)", size);
  memset(p, 0, bytes);
  pthread_mutex_lock(&c->lock);
  if (c->nallocs == c->cap_allocs) {
    size_t n = c->cap_allocs ? 2 * c->cap_allocs : 64;
    koi__alloc *a = realloc(c->allocs, n * sizeof *a);
    if (!a) {
      pthread_mutex_unlock(&c->lock);
      free(p);
      return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    }
    c->allocs = a;
    c->cap_allocs = n;
  }
  size_t i = c->nallocs;
  while (i && c->allocs[i - 1].addr > (uintptr_t)p) --i;
  memmove(c->allocs + i + 1, c->allocs + i, (c->nallocs - i) * sizeof *c->allocs);
  c->allocs[i] = (koi__alloc){(uintptr_t)p, size, NULL, 0, 0, 0, NULL};
  c->nallocs++;
  pthread_mutex_unlock(&c->lock);
  *dptr = p;
  return KOI_SUCCESS;
}

void koi__host_free_all(koi_context *c) {
  for (size_t i = 0; i < c->nallocs; ++i) free((void *)c->allocs[i].addr);
  free(c->allocs);
  c->allocs = NULL;
  c->nallocs = c->cap_allocs = 0;
}

/* ------------------------------------------------------------- runtime: builtins
 * the device built-ins on the host (koi_global_id, ...): the
 * CPU runtime sets them before each invocation. */
_Thread_local koi_u32_3 __koi_builtin_global_id;
_Thread_local koi_u32_3 __koi_builtin_local_id;
_Thread_local koi_u32_3 __koi_builtin_workgroup_id;
_Thread_local koi_u32_3 __koi_builtin_num_workgroups;
_Thread_local unsigned __koi_builtin_local_index;
_Thread_local unsigned __koi_builtin_vertex_index;
_Thread_local unsigned __koi_builtin_instance_index;
_Thread_local koi_f32_4 __koi_builtin_frag_coord;
_Thread_local _Bool __koi_builtin_front_facing;
_Thread_local unsigned __koi_builtin_sample_index;
_Thread_local unsigned __koi_builtin_sample_mask;
_Thread_local unsigned __koi_builtin_subgroup_size = 1; /* CPU contexts: subgroups of one invocation */
_Thread_local unsigned __koi_builtin_subgroup_invocation_id;
_Thread_local unsigned __koi_builtin_invocation_id;
_Thread_local unsigned __koi_builtin_primitive_id;
_Thread_local koi_f32_3 __koi_builtin_tess_coord;

void koi__set_invocation(const unsigned wg[3], const unsigned wid[3], const unsigned nwg[3], unsigned lidx);
void koi__set_invocation(const unsigned wg[3], const unsigned wid[3], const unsigned nwg[3], unsigned lidx) {
  unsigned lx = lidx % wg[0], ly = lidx / wg[0] % wg[1], lz = lidx / (wg[0] * wg[1]);
  __koi_builtin_local_id = (koi_u32_3){lx, ly, lz};
  __koi_builtin_workgroup_id = (koi_u32_3){wid[0], wid[1], wid[2]};
  __koi_builtin_num_workgroups = (koi_u32_3){nwg[0], nwg[1], nwg[2]};
  __koi_builtin_global_id = (koi_u32_3){wid[0] * wg[0] + lx, wid[1] * wg[1] + ly, wid[2] * wg[2] + lz};
  __koi_builtin_local_index = lidx;
}

/* ------------------------------------------------------------- runtime: print
 * device printf and assert (see "printf and assert" in koi.h and
 * KOI__PRINT in the internal section).
 *
 * Each object file registers its formats with its module. Kernels and
 * fragment shaders that print bind the context's print buffer; the
 * synchronizing calls drain it: read the header, read the records, clear
 * the header, and format each record with the host's printf. */

#define KOI__PRINT_DEFAULT (1u << 20)

static FILE *koi__out, *koi__err;
void koi__set_print_streams(void *out, void *err) {
  koi__out = out;
  koi__err = err;
}
#define KOI__OUT (koi__out ? koi__out : stdout)
#define KOI__ERR (koi__err ? koi__err : stderr)

static pthread_mutex_t koi__fmt_lock = PTHREAD_MUTEX_INITIALIZER;
static const koi__fmt **koi__fmts; /* sorted by id */
static size_t koi__nfmts, koi__cap_fmts;

static int koi__same_fmt(const koi__fmt *a, const koi__fmt *b) {
  return a->kind == b->kind && a->line == b->line && !strcmp(a->text, b->text) && !strcmp(a->file, b->file);
}

void koi__register_fmts(const koi__module *m) {
  pthread_mutex_lock(&koi__fmt_lock);
  for (unsigned i = 0; i < m->nfmts; ++i) {
    const koi__fmt *f = &m->fmts[i];
    size_t lo = 0, hi = koi__nfmts;
    while (lo < hi) {
      size_t mid = (lo + hi) / 2;
      if (koi__fmts[mid]->id < f->id) lo = mid + 1;
      else hi = mid;
    }
    if (lo < koi__nfmts && koi__fmts[lo]->id == f->id) {
      if (!koi__same_fmt(koi__fmts[lo], f)) /* a header included twice gives the same format; this is a collision */
        fprintf(stderr, "koi: printf formats at %s:%u and %s:%u have the same id; the second prints as the first\n",
                koi__fmts[lo]->file, koi__fmts[lo]->line, f->file, f->line);
      continue;
    }
    if (koi__nfmts == koi__cap_fmts) {
      size_t n = koi__cap_fmts ? 2 * koi__cap_fmts : 64;
      const koi__fmt **p = realloc(koi__fmts, n * sizeof *p);
      if (!p) abort();
      koi__fmts = p;
      koi__cap_fmts = n;
    }
    memmove(koi__fmts + lo + 1, koi__fmts + lo, (koi__nfmts - lo) * sizeof *koi__fmts);
    koi__fmts[lo] = f;
    ++koi__nfmts;
  }
  pthread_mutex_unlock(&koi__fmt_lock);
}

static const koi__fmt *koi__find_fmt(unsigned id) {
  pthread_mutex_lock(&koi__fmt_lock);
  size_t lo = 0, hi = koi__nfmts;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (koi__fmts[mid]->id < id) lo = mid + 1;
    else hi = mid;
  }
  const koi__fmt *f = lo < koi__nfmts && koi__fmts[lo]->id == id ? koi__fmts[lo] : NULL;
  pthread_mutex_unlock(&koi__fmt_lock);
  return f;
}

/* ------------------------------------------------------------- formatting */
static float koi__f32(uint32_t w) {
  float f;
  memcpy(&f, &w, 4);
  return f;
}

/* Formats one printf record's values (w[0..n)) with fmt into out. Returns
 * the number of words used, or -1 if the record is shorter than fmt says. */
static long koi__print_record(FILE *out, const char *fmt, const uint32_t *w, size_t n) {
  size_t used = 0;
  for (const char *p = fmt; *p;) {
    if (*p != '%') {
      const char *q = strchr(p, '%');
      size_t len = q ? (size_t)(q - p) : strlen(p);
      fwrite(p, 1, len, out);
      p += len;
      continue;
    }
    if (p[1] == '%') {
      fputc('%', out);
      p += 2;
      continue;
    }
    char spec[32];
    size_t sl = 0;
    const char *q = p;
    while (*q && !strchr("diuoxXcfFeEgGaAp", *q) && sl < sizeof spec - 2) spec[sl++] = *q++;
    if (!*q) break; /* the device pass checked the format; cannot happen */
    char conv = *q++;
    spec[sl++] = conv;
    spec[sl] = 0;
    p = q;
    if (conv == 'p') {
      size_t k = sizeof(void *) / 4;
      if (used + k > n) return -1;
      uint64_t a = w[used];
      if (k == 2) a |= (uint64_t)w[used + 1] << 32;
      used += k;
      fprintf(out, spec, (void *)(uintptr_t)a);
      continue;
    }
    if (used + 1 > n) return -1;
    uint32_t v = w[used++];
    if (strchr("fFeEgGaA", conv)) fprintf(out, spec, (double)koi__f32(v));
    else if (strchr("dic", conv)) fprintf(out, spec, (int)v);
    else fprintf(out, spec, (unsigned)v);
  }
  return (long)used;
}

/* Words of values a record of format f has. */
static size_t koi__record_words(const koi__fmt *f) {
  if (f->kind == KOI__FMT_ASSERT) return 9;
  size_t n = 0;
  for (const char *p = f->text; *p; ++p) {
    if (*p != '%') continue;
    if (p[1] == '%') {
      ++p;
      continue;
    }
    while (*p && !strchr("diuoxXcfFeEgGaAp", *p)) ++p;
    if (!*p) break;
    n += *p == 'p' ? sizeof(void *) / 4 : 1;
  }
  return n;
}

static void koi__assert_record(koi_context *c, const koi__fmt *f, const uint32_t *w) {
  char where[160];
  if (w[0]) snprintf(where, sizeof where, "workgroup (%u, %u, %u), thread (%u, %u, %u)", w[1], w[2], w[3], w[4], w[5], w[6]);
  else snprintf(where, sizeof where, "fragment at (%g, %g)", (double)koi__f32(w[7]), (double)koi__f32(w[8]));
  char msg[1024];
  snprintf(msg, sizeof msg, "%s:%u: %s: device assertion `%s' failed (%s)", f->file, f->line, f->func, f->text, where);
  fprintf(KOI__ERR, "%s\n", msg);
  if (!c->assert_failed) {
    c->assert_failed = 1;
    snprintf(c->assert_msg, sizeof c->assert_msg, "%s", msg);
  }
}

/* ------------------------------------------------------------- buffer */
WGPUBuffer koi__print_buffer(koi_context *c) {
  if (c->print_buf) return c->print_buf;
  if (!c->print_size) c->print_size = KOI__PRINT_DEFAULT;
  if (c->print_size > c->limits.maxStorageBufferBindingSize) c->print_size = c->limits.maxStorageBufferBindingSize & ~(uint64_t)3;
  WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
  bd.label = KOI__SV("koi printf buffer");
  bd.size = c->print_size;
  bd.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
  c->print_buf = wgpuDeviceCreateBuffer(c->device, &bd);
  return c->print_buf;
}

koi_result koi__print_drain(koi_context *c) {
  koi_result r = KOI_SUCCESS;
  if (c->print_buf && c->print_dirty && !c->lost) {
    c->print_dirty = 0;
    uint32_t h[4];
    r = koi__read_bytes(c, c->print_buf, 0, h, sizeof h);
    size_t cap = (size_t)(c->print_size / 4) - 4, used = h[0] < cap ? h[0] : cap;
    uint32_t *w = NULL;
    if (r == KOI_SUCCESS && used) {
      if (!(w = malloc(used * 4))) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
      else r = koi__read_bytes(c, c->print_buf, 16, w, used * 4);
    }
    static const uint32_t zero[2] = {0, 0};
    wgpuQueueWriteBuffer(c->queue, c->print_buf, 0, zero, sizeof zero);
    if (r == KOI_SUCCESS) {
      for (size_t i = 0; i < used;) {
        const koi__fmt *f = koi__find_fmt(w[i]);
        if (!f) {
          fprintf(KOI__ERR, "koi: unknown printf record %08x; the rest of the printf output is lost\n", w[i]);
          break;
        }
        size_t n = koi__record_words(f);
        if (i + 1 + n > used) break;
        if (f->kind == KOI__FMT_ASSERT) koi__assert_record(c, f, w + i + 1);
        else koi__print_record(KOI__OUT, f->text, w + i + 1, n);
        i += 1 + n;
      }
      fflush(KOI__OUT);
      if (h[1])
        fprintf(KOI__ERR, "koi: %u printf record%s dropped: the printf buffer (%llu bytes) is full; see "
                        "koi_set_printf_buffer_size\n",
                h[1], h[1] == 1 ? " was" : "s were", (unsigned long long)c->print_size);
    }
    free(w);
  }
  if (r == KOI_SUCCESS && c->assert_failed) r = koi__fail(KOI_ERROR_DEVICE_ASSERT, "%s", c->assert_msg);
  return r;
}

koi_result koi_set_printf_buffer_size(size_t bytes) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  if (bytes < 64) return koi__fail(KOI_ERROR_INVALID_VALUE, "koi_set_printf_buffer_size: %zu bytes is too small", bytes);
#ifdef KOI_VULKAN
  if (c->vk) return koiv__set_print_size(c, bytes);
#endif
#ifdef KOI_METAL
  if (c->mt) return koim__set_print_size(c, bytes);
#endif
  pthread_mutex_lock(&c->lock);
  if (!c->host && bytes > c->limits.maxStorageBufferBindingSize)
    r = koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "koi_set_printf_buffer_size: the device binds at most %llu bytes",
                 (unsigned long long)c->limits.maxStorageBufferBindingSize);
  else {
    if (c->print_buf) {
      koi__print_drain(c); /* an assert stays sticky; the size still changes */
      wgpuBufferRelease(c->print_buf);
      c->print_buf = NULL;
    }
    c->print_size = (bytes + 3) & ~(size_t)3;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

koi_result koi_get_last_error(void) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  if (c->assert_failed) {
    r = koi__fail(KOI_ERROR_DEVICE_ASSERT, "%s", c->assert_msg);
    c->assert_failed = 0;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* ------------------------------------------------------------- runtime: vulkan
 * The Vulkan backend (Linux). Kernels are GLSL from the device pass,
 * assembled per kernel from the registered items and compiled with glslang
 * on first launch. A Koi pointer is the allocation's buffer device address,
 * so kernels use pointers as they are, and pointers stored in memory work.
 *
 * Work is recorded into one command buffer, with a full memory barrier
 * between commands, and submitted when the program synchronizes; a timeline
 * semaphore counts submissions, so freed buffers and staging memory are
 * released once the GPU is past them. */
#ifdef KOI_VULKAN

#include <dlfcn.h>
#include <glslang/Include/glslang_c_interface.h>
#include <glslang/Public/resource_limits_c.h>
#include <sys/stat.h>

#define KOIV__FNS(X)                                                                                                   \
  X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties)                                \
  X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceFeatures2) X(vkGetPhysicalDeviceQueueFamilyProperties)       \
  X(vkGetPhysicalDeviceMemoryProperties) X(vkEnumerateDeviceExtensionProperties) X(vkCreateDevice)                    \
  X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkDeviceWaitIdle) X(vkCreateBuffer) X(vkDestroyBuffer)                      \
  X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory)           \
  X(vkUnmapMemory) X(vkGetBufferDeviceAddress) X(vkCreateCommandPool) X(vkDestroyCommandPool)                          \
  X(vkAllocateCommandBuffers) X(vkFreeCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer)                    \
  X(vkResetCommandBuffer) X(vkQueueSubmit) X(vkCreateSemaphore) X(vkDestroySemaphore) X(vkWaitSemaphores)              \
  X(vkGetSemaphoreCounterValue) X(vkCmdCopyBuffer) X(vkCmdFillBuffer) X(vkCmdPipelineBarrier) X(vkCmdBindPipeline)     \
  X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCmdUpdateBuffer) X(vkCreateShaderModule) X(vkDestroyShaderModule)                              \
  X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) X(vkCreateComputePipelines) X(vkDestroyPipeline)                \
  X(vkCreatePipelineCache) X(vkDestroyPipelineCache) X(vkGetPipelineCacheData) X(vkCreateImage) X(vkDestroyImage)   \
  X(vkGetImageMemoryRequirements) X(vkBindImageMemory) X(vkCreateImageView) X(vkDestroyImageView) X(vkCreateSampler)  \
  X(vkDestroySampler) X(vkCmdCopyBufferToImage) X(vkCmdCopyImageToBuffer) X(vkCmdClearColorImage)                      \
  X(vkCmdClearDepthStencilImage) X(vkGetPhysicalDeviceFormatProperties) X(vkCreateGraphicsPipelines)                   \
  X(vkCmdBeginRendering) X(vkCmdEndRendering) X(vkCmdSetViewport) X(vkCmdSetScissor) X(vkCmdBindVertexBuffers)         \
  X(vkCmdBindIndexBuffer) X(vkCmdDraw) X(vkCmdDrawIndexed) X(vkCreateDescriptorSetLayout)                              \
  X(vkDestroyDescriptorSetLayout) X(vkGetDeviceProcAddr) X(vkCmdDrawIndirect) X(vkCmdDrawIndexedIndirect)              \
  X(vkCmdSetStencilReference) X(vkCmdSetBlendConstants)

typedef struct koiv__fns {
#define KOIV__DECL(n) PFN_##n n;
  KOIV__FNS(KOIV__DECL)
#undef KOIV__DECL
} koiv__fns;

static void *koiv__lib;
static PFN_vkGetInstanceProcAddr koiv__gipa;

/* Loads libvulkan once. */
static koi_result koiv__load(void) {
  static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
  pthread_mutex_lock(&m);
  if (!koiv__lib) {
    koiv__lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!koiv__lib) koiv__lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (koiv__lib) koiv__gipa = (PFN_vkGetInstanceProcAddr)dlsym(koiv__lib, "vkGetInstanceProcAddr");
  }
  pthread_mutex_unlock(&m);
  if (!koiv__gipa) return koi__fail(KOI_ERROR_NO_DEVICE, "Vulkan: cannot load libvulkan.so.1");
  return KOI_SUCCESS;
}

/* One allocation (or the print buffer). */
typedef struct koiv__buf {
  uint64_t addr;  /* buffer device address = the Koi pointer */
  size_t size;    /* requested size */
  VkBuffer buf;
  VkDeviceMemory mem;
  unsigned char *map; /* host mapping, or NULL */
  size_t reserved;    /* bytes of host address space reserved at addr (0: none) */
  unsigned acquired;  /* koi_host_acquire calls not yet released */
} koiv__buf;

typedef struct koiv__pipe {
  struct koiv__pipe *next;
  const koi__kernel *k;
  VkDescriptorSetLayout dsl; /* textures and samplers (push descriptors), or none */
  VkPipelineLayout layout;
  VkPipeline pipe;
  unsigned flags; /* koi__flags of the kernel and its items */
} koiv__pipe;

struct koiv__ctx {
  koiv__fns f;
  VkInstance inst;
  VkPhysicalDevice pd;
  VkDevice dev;
  VkQueue queue;
  uint32_t qf;
  int owns; /* created the instance and device */
  VkPhysicalDeviceProperties props;
  VkPhysicalDeviceMemoryProperties mp;
  uint32_t mt_device, mt_upload, mt_readback; /* memory types */
  int mapped;      /* allocations are host-visible and mapped (unified memory) */
  int f64, i64_atomics, f32_atomics, multi_draw_indirect, memory_model, tessellation, geometry, mesh_shader, task_shader;
  PFN_vkCmdDrawMeshTasksEXT vkCmdDrawMeshTasksEXT;
  int mesh_ext; /* VK_EXT_mesh_shader is enabled (Koi's own devices) */
  int coopmat_ext; /* VK_KHR_cooperative_matrix is enabled (Koi's own devices) */
  koiv_coopmat_shape *coopmat_shapes; /* the device's subgroup-scope shapes */
  uint32_t ncoopmat;
  VkCommandPool pool;
  VkCommandBuffer cb; /* recording, or NULL */
  unsigned ncmds;     /* commands in cb */
  VkSemaphore sem;    /* timeline: value n = submission n has finished */
  uint64_t submitted;
  struct { VkCommandBuffer cb; uint64_t value; } *inflight;
  size_t ninflight, cap_inflight;
  struct { VkBuffer buf; VkDeviceMemory mem; uint64_t value; size_t reserved; uint64_t addr; } *garbage;
  size_t ngarbage, cap_garbage;
  koiv__buf *allocs; /* sorted by addr */
  size_t nallocs, cap_allocs;
  koiv__buf print;
  koiv__buf null_page; /* lavapipe: what NULL loads read instead (see koiv__prelude_head) */
  struct koiv__stage { koiv__buf b; uint32_t mt; uint64_t value; } stages[8]; /* staging, reused */
  int nstages;
  koiv__buf args; /* argument blocks (koi__kcode.args_block), filled from args_used */
  size_t args_used;
  int koi_device;       /* made by koiv_init (Koi chose its extensions) */
  int push_descriptors; /* VK_KHR_push_descriptor is enabled */
  PFN_vkCmdPushDescriptorSetKHR vkCmdPushDescriptorSetKHR;
  struct koiv__tex *texs;    /* textures of this context */
  struct koiv__smp *smps;    /* samplers of this context */
  struct koiv__gpipe *gpipes; /* graphics pipelines */
  VkPipelineCache cache;
  char cache_path[512];
  size_t cache_loaded; /* bytes read from disk */
  koiv__pipe *pipes;
};

#define KOIV__CHECK(call, what)                                                                                         \
  do {                                                                                                                 \
    VkResult koiv__vr = (call);                                                                                        \
    if (koiv__vr != VK_SUCCESS) return koiv__error(koiv__vr, what);                                                    \
  } while (0)

static koi_result koiv__error(VkResult vr, const char *what) {
  koi_result r = vr == VK_ERROR_OUT_OF_DEVICE_MEMORY || vr == VK_ERROR_OUT_OF_HOST_MEMORY ? KOI_ERROR_OUT_OF_MEMORY
                 : vr == VK_ERROR_DEVICE_LOST                                              ? KOI_ERROR_DEVICE_LOST
                 : vr == VK_ERROR_INCOMPATIBLE_DRIVER || vr == VK_ERROR_INITIALIZATION_FAILED ||
                         vr == VK_ERROR_LAYER_NOT_PRESENT || vr == VK_ERROR_EXTENSION_NOT_PRESENT ||
                         vr == VK_ERROR_FEATURE_NOT_PRESENT
                     ? KOI_ERROR_NO_DEVICE
                     : KOI_ERROR_INTERNAL;
  return koi__fail(r, "Vulkan: %s failed (VkResult %d)", what, (int)vr);
}

/* ---- submission */

static uint64_t koiv__completed(struct koiv__ctx *v) {
  uint64_t x = 0;
  v->f.vkGetSemaphoreCounterValue(v->dev, v->sem, &x);
  return x;
}

/* Releases what the GPU is done with. */
static void koiv__collect(struct koiv__ctx *v) {
  uint64_t done = koiv__completed(v);
  size_t j = 0;
  for (size_t i = 0; i < v->ngarbage; ++i) {
    if (v->garbage[i].value <= done) {
      if (v->garbage[i].buf) v->f.vkDestroyBuffer(v->dev, v->garbage[i].buf, NULL);
      if (v->garbage[i].mem) v->f.vkFreeMemory(v->dev, v->garbage[i].mem, NULL);
      if (v->garbage[i].reserved) munmap((void *)(uintptr_t)v->garbage[i].addr, v->garbage[i].reserved);
    } else
      v->garbage[j++] = v->garbage[i];
  }
  v->ngarbage = j;
}

/* Frees buf and mem once the work recorded so far has finished. */
static void koiv__discard(struct koiv__ctx *v, VkBuffer buf, VkDeviceMemory mem, uint64_t addr, size_t reserved) {
  uint64_t value = v->submitted + (v->cb ? 1 : 0);
  if (value <= koiv__completed(v)) {
    if (buf) v->f.vkDestroyBuffer(v->dev, buf, NULL);
    if (mem) v->f.vkFreeMemory(v->dev, mem, NULL);
    if (reserved) munmap((void *)(uintptr_t)addr, reserved);
    return;
  }
  if (v->ngarbage == v->cap_garbage) {
    size_t n = v->cap_garbage ? 2 * v->cap_garbage : 64;
    void *p = realloc(v->garbage, n * sizeof *v->garbage);
    if (!p) { /* (leaks rather than freeing in-use memory) */
      return;
    }
    v->garbage = p;
    v->cap_garbage = n;
  }
  v->garbage[v->ngarbage].buf = buf;
  v->garbage[v->ngarbage].mem = mem;
  v->garbage[v->ngarbage].value = value;
  v->garbage[v->ngarbage].addr = addr;
  v->garbage[v->ngarbage++].reserved = reserved;
}

/* The program's command buffer and rendering (koiv_set_command_buffer,
 * koiv_set_rendering), per thread. */
static _Thread_local struct {
  struct koiv__ctx *v;
  VkCommandBuffer cb;
  int rendering;
  koiv_render_targets rt;
} koiv__tls_prog;
static VkCommandBuffer koiv__prog(const struct koiv__ctx *v) {
  return koiv__tls_prog.v == v ? koiv__tls_prog.cb : VK_NULL_HANDLE;
}
static koi_result koiv__prog_fail(const char *what) {
  return koi__fail(KOI_ERROR_INVALID_VALUE, "%s needs %s while the program's command buffer is current "
                   "(koiv_set_command_buffer)", what, "finished work or a staging buffer");
}

static void koiv__barrier(struct koiv__ctx *v, VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
  VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_MEMORY_WRITE_BIT, dst_access};
  v->f.vkCmdPipelineBarrier(v->cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, dst_stage, 0, 1, &b, 0, NULL, 0, NULL);
}

/* The command buffer to record the next command into, after a barrier
 * ordering it after the previous one. */
static koi_result koiv__cmd(struct koiv__ctx *v, VkCommandBuffer *out) {
  VkCommandBuffer prog = koiv__prog(v);
  if (prog) { /* (the program may have recorded anything since) */
    VkMemoryBarrier b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_MEMORY_WRITE_BIT,
                         VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    if (!koiv__tls_prog.rendering)
      v->f.vkCmdPipelineBarrier(prog, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &b,
                                0, NULL, 0, NULL);
    *out = prog;
    return KOI_SUCCESS;
  }
  if (!v->cb) {
    VkCommandBuffer cb = NULL;
    uint64_t done = koiv__completed(v);
    for (size_t i = 0; i < v->ninflight; ++i)
      if (v->inflight[i].value <= done) { /* reuse a finished one */
        cb = v->inflight[i].cb;
        v->inflight[i] = v->inflight[--v->ninflight];
        v->f.vkResetCommandBuffer(cb, 0);
        break;
      }
    if (!cb) {
      VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, v->pool,
                                        VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
      KOIV__CHECK(v->f.vkAllocateCommandBuffers(v->dev, &ai, &cb), "vkAllocateCommandBuffers");
    }
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                   VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL};
    VkResult vr = v->f.vkBeginCommandBuffer(cb, &bi);
    if (vr != VK_SUCCESS) {
      v->f.vkFreeCommandBuffers(v->dev, v->pool, 1, &cb);
      return koiv__error(vr, "vkBeginCommandBuffer");
    }
    v->cb = cb;
    v->ncmds = 0;
  } else
    koiv__barrier(v, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
  v->ncmds++;
  *out = v->cb;
  return KOI_SUCCESS;
}

/* The queue: contexts koiv_init makes share a device, and so its queue. */
static pthread_mutex_t koiv__queue_lock = PTHREAD_MUTEX_INITIALIZER;

/* Submits the recorded commands. */
static koi_result koiv__submit(koi_context *c) {
  struct koiv__ctx *v = c->vk;
  if (!v->cb) return KOI_SUCCESS;
  koiv__barrier(v, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT);
  VkCommandBuffer cb = v->cb;
  v->cb = NULL;
  VkResult vr = v->f.vkEndCommandBuffer(cb);
  if (vr != VK_SUCCESS) return koiv__error(vr, "vkEndCommandBuffer");
  uint64_t value = v->submitted + 1;
  VkTimelineSemaphoreSubmitInfo ts = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, 0, NULL, 1, &value};
  VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, &ts, 0, NULL, NULL, 1, &cb, 1, &v->sem};
  pthread_mutex_lock(&koiv__queue_lock);
  vr = v->f.vkQueueSubmit(v->queue, 1, &si, VK_NULL_HANDLE);
  pthread_mutex_unlock(&koiv__queue_lock);
  if (vr != VK_SUCCESS) {
    if (vr == VK_ERROR_DEVICE_LOST) {
      c->lost = 1;
      snprintf(c->sticky_msg, sizeof c->sticky_msg, "Vulkan device lost");
    }
    return koiv__error(vr, "vkQueueSubmit");
  }
  v->submitted = value;
  c->busy = 1;
  if (v->ninflight == v->cap_inflight) {
    size_t n = v->cap_inflight ? 2 * v->cap_inflight : 16;
    void *p = realloc(v->inflight, n * sizeof *v->inflight);
    if (!p) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    v->inflight = p;
    v->cap_inflight = n;
  }
  v->inflight[v->ninflight].cb = cb;
  v->inflight[v->ninflight++].value = value;
  return KOI_SUCCESS;
}

/* Waits for submission `value`. */
static koi_result koiv__wait_value(koi_context *c, uint64_t value) {
  struct koiv__ctx *v = c->vk;
  VkSemaphoreWaitInfo wi = {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, NULL, 0, 1, &v->sem, &value};
  VkResult vr = v->f.vkWaitSemaphores(v->dev, &wi, UINT64_MAX);
  if (vr != VK_SUCCESS) {
    if (vr == VK_ERROR_DEVICE_LOST) {
      c->lost = 1;
      snprintf(c->sticky_msg, sizeof c->sticky_msg, "Vulkan device lost");
    }
    return koiv__error(vr, "vkWaitSemaphores");
  }
  koiv__collect(v);
  return KOI_SUCCESS;
}

/* Submits and waits for all work. */
static koi_result koiv__idle(koi_context *c) {
  if (koiv__prog(c->vk)) return koiv__prog_fail("this call");
  koi_result r = koiv__submit(c);
  if (r == KOI_SUCCESS) r = koiv__wait_value(c, c->vk->submitted);
  if (r == KOI_SUCCESS) c->busy = 0;
  return r;
}

/* ---- buffers */

static int koiv__memtype(struct koiv__ctx *v, uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
  for (uint32_t i = 0; i < v->mp.memoryTypeCount; ++i)
    if ((bits & (1u << i)) && (v->mp.memoryTypes[i].propertyFlags & want) == want &&
        !(v->mp.memoryTypes[i].propertyFlags & avoid))
      return (int)i;
  return -1;
}

/* A buffer of size bytes in memory type mt (mapped if host-visible). */
static koi_result koiv__buffer(struct koiv__ctx *v, size_t size, uint32_t mt, int address, koiv__buf *b) {
  memset(b, 0, sizeof *b);
  b->size = size;
  VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = size ? (size + 3) & ~(size_t)3 : 4;
  bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (address)
    bi.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  KOIV__CHECK(v->f.vkCreateBuffer(v->dev, &bi, NULL, &b->buf), "vkCreateBuffer");
  VkMemoryRequirements req;
  v->f.vkGetBufferMemoryRequirements(v->dev, b->buf, &req);
  if (!(req.memoryTypeBits & (1u << mt))) { /* (types are the same for all buffers in practice) */
    int t = koiv__memtype(v, req.memoryTypeBits, v->mp.memoryTypes[mt].propertyFlags, 0);
    if (t < 0) {
      v->f.vkDestroyBuffer(v->dev, b->buf, NULL);
      return koi__fail(KOI_ERROR_INTERNAL, "Vulkan: no memory type for a buffer");
    }
    mt = (uint32_t)t;
  }
  VkMemoryAllocateFlagsInfo fi = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL,
                                  VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
  VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, address ? &fi : NULL, req.size, mt};
  VkResult vr = v->f.vkAllocateMemory(v->dev, &ai, NULL, &b->mem);
  if (vr == VK_SUCCESS) vr = v->f.vkBindBufferMemory(v->dev, b->buf, b->mem, 0);
  if (vr == VK_SUCCESS && (v->mp.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
    void *p = NULL;
    vr = v->f.vkMapMemory(v->dev, b->mem, 0, VK_WHOLE_SIZE, 0, &p);
    b->map = p;
  }
  if (vr != VK_SUCCESS) {
    v->f.vkDestroyBuffer(v->dev, b->buf, NULL);
    if (b->mem) v->f.vkFreeMemory(v->dev, b->mem, NULL);
    memset(b, 0, sizeof *b);
    return koiv__error(vr, "vkAllocateMemory");
  }
  if (address) {
    VkBufferDeviceAddressInfo di = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, b->buf};
    b->addr = v->f.vkGetBufferDeviceAddress(v->dev, &di);
  }
  return KOI_SUCCESS;
}

static koiv__buf *koiv__lookup(struct koiv__ctx *v, const void *p, size_t *offset) {
  uint64_t a = (uint64_t)(uintptr_t)p;
  size_t lo = 0, hi = v->nallocs;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (v->allocs[mid].addr <= a) lo = mid + 1;
    else hi = mid;
  }
  if (!lo) return NULL;
  koiv__buf *x = &v->allocs[lo - 1];
  if (a - x->addr > x->size) return NULL;
  if (offset) *offset = (size_t)(a - x->addr);
  return x;
}

/* A staging buffer of at least n bytes in memory type mt that no pending
 * work uses, from the context's cache (vkAllocateMemory is slow); give it
 * back with koiv__stage_done once the copy using it is recorded. NULL with
 * the error set. */
static struct koiv__stage *koiv__stage(struct koiv__ctx *v, size_t n, uint32_t mt, koi_result *r) {
  if (koiv__prog(v)) {
    *r = koiv__prog_fail("this copy");
    return NULL;
  }
  uint64_t done = koiv__completed(v);
  struct koiv__stage *best = NULL, *idle = NULL;
  for (int i = 0; i < v->nstages; ++i) {
    struct koiv__stage *s = &v->stages[i];
    if (s->value > done) continue;
    if (s->mt == mt && s->b.size >= n && (!best || s->b.size < best->b.size)) best = s;
    if (!idle || s->b.size < idle->b.size) idle = s;
  }
  if (best) return best;
  struct koiv__stage *s = v->nstages < (int)(sizeof v->stages / sizeof *v->stages) ? &v->stages[v->nstages] : idle;
  if (!s) return NULL; /* all busy: the caller makes a one-off buffer */
  if (s->b.buf) {
    v->f.vkDestroyBuffer(v->dev, s->b.buf, NULL);
    v->f.vkFreeMemory(v->dev, s->b.mem, NULL);
  } else
    v->nstages++;
  memset(s, 0, sizeof *s);
  size_t size = 65536;
  while (size < n) size *= 2;
  if ((*r = koiv__buffer(v, size, mt, 0, &s->b)) != KOI_SUCCESS) {
    *s = v->stages[--v->nstages];
    memset(&v->stages[v->nstages], 0, sizeof *s);
    return NULL;
  }
  s->mt = mt;
  return s;
}

static void koiv__stage_done(struct koiv__ctx *v, struct koiv__stage *s) { s->value = v->submitted + (v->cb ? 1 : 0); }

static koi_result koiv__malloc(koi_context *c, void **dptr, size_t size) {
  struct koiv__ctx *v = c->vk;
  if (size > v->props.limits.maxStorageBufferRange && size > ((size_t)1 << 32) - 4)
    return koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "koi_malloc: %zu bytes is too large for one Vulkan buffer", size);
  pthread_mutex_lock(&c->lock);
  koi_result r = KOI_SUCCESS;
  if (v->nallocs == v->cap_allocs) {
    size_t n = v->cap_allocs ? 2 * v->cap_allocs : 64;
    koiv__buf *p = realloc(v->allocs, n * sizeof *p);
    if (!p) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    else v->allocs = p, v->cap_allocs = n;
  }
  koiv__buf b;
  if (r == KOI_SUCCESS) r = koiv__buffer(v, size, v->mt_device, 1, &b);
  if (r != KOI_SUCCESS) {
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  /* Reserve the range in the host's address space, so no host pointer can
   * equal a device pointer. (Where the driver already maps it, as lavapipe
   * does with host memory, it is reserved already.) */
  size_t pg = (size_t)sysconf(_SC_PAGESIZE);
  if (b.addr % pg == 0) {
    size_t len = (b.size + 4 + pg - 1) / pg * pg;
    void *m = mmap((void *)(uintptr_t)b.addr, len, PROT_NONE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
    if (m == (void *)(uintptr_t)b.addr) b.reserved = len;
    else if (m != MAP_FAILED) munmap(m, len); /* (an old kernel ignoring the flag) */
  }
  size_t lo = 0, hi = v->nallocs;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (v->allocs[mid].addr < b.addr) lo = mid + 1;
    else hi = mid;
  }
  memmove(v->allocs + lo + 1, v->allocs + lo, (v->nallocs - lo) * sizeof *v->allocs);
  v->allocs[lo] = b;
  v->nallocs++;
  pthread_mutex_unlock(&c->lock);
  *dptr = (void *)(uintptr_t)b.addr;
  return KOI_SUCCESS;
}

static koi_result koiv__free(koi_context *c, void *dptr) {
  struct koiv__ctx *v = c->vk;
  pthread_mutex_lock(&c->lock);
  size_t off;
  koiv__buf *a = koiv__lookup(v, dptr, &off);
  koi_result r = KOI_SUCCESS;
  if (!a || off) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_free: %p is not the start of a device allocation", dptr);
  else {
    if (a->map) v->f.vkUnmapMemory(v->dev, a->mem);
    koiv__discard(v, a->buf, a->mem, a->addr, a->reserved);
    size_t i = (size_t)(a - v->allocs);
    memmove(a, a + 1, (v->nallocs - i - 1) * sizeof *a);
    v->nallocs--;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* ---- copies (caller holds the lock) */

/* Writes n bytes at offset off of a, after the work recorded so far. */
static koi_result koiv__write(koi_context *c, koiv__buf *a, size_t off, const void *src, size_t n) {
  struct koiv__ctx *v = c->vk;
  koi_result r;
  int small = n <= 65536 && n % 4 == 0 && off % 4 == 0;
  if (koiv__prog(v) && !small) return koiv__prog_fail("an upload over 64 KiB (or unaligned)");
  if (a->map && !koiv__prog(v)) { /* the GPU must be done with what it was doing */
    if (v->cb || c->busy) {
      if ((r = koiv__idle(c)) != KOI_SUCCESS) return r;
    }
    memcpy(a->map + off, src, n);
    return KOI_SUCCESS;
  }
  VkCommandBuffer cb;
  if ((r = koiv__cmd(v, &cb)) != KOI_SUCCESS) return r;
  if (small) { /* inline in the command buffer */
    v->f.vkCmdUpdateBuffer(cb, a->buf, off, n, src);
    return KOI_SUCCESS;
  }
  r = KOI_SUCCESS;
  struct koiv__stage *st = koiv__stage(v, n, v->mt_upload, &r);
  if (r != KOI_SUCCESS) return r;
  koiv__buf s;
  if (st) s = st->b;
  else if ((r = koiv__buffer(v, n, v->mt_upload, 0, &s)) != KOI_SUCCESS) return r;
  memcpy(s.map, src, n);
  VkBufferCopy rg = {0, off, n};
  v->f.vkCmdCopyBuffer(cb, s.buf, a->buf, 1, &rg);
  if (st) koiv__stage_done(v, st);
  else koiv__discard(v, s.buf, s.mem, 0, 0);
  return KOI_SUCCESS;
}

/* Reads n bytes at offset off of a, after all work so far. */
static koi_result koiv__read(koi_context *c, koiv__buf *a, size_t off, void *dst, size_t n) {
  struct koiv__ctx *v = c->vk;
  koi_result r;
  if (a->map) {
    if ((r = koiv__idle(c)) != KOI_SUCCESS) return r;
    memcpy(dst, a->map + off, n);
    return KOI_SUCCESS;
  }
  r = KOI_SUCCESS;
  struct koiv__stage *st = koiv__stage(v, n, v->mt_readback, &r);
  if (r != KOI_SUCCESS) return r;
  koiv__buf s;
  if (st) s = st->b;
  else if ((r = koiv__buffer(v, n, v->mt_readback, 0, &s)) != KOI_SUCCESS) return r;
  VkCommandBuffer cb;
  if ((r = koiv__cmd(v, &cb)) == KOI_SUCCESS) {
    VkBufferCopy rg = {off, 0, n};
    v->f.vkCmdCopyBuffer(cb, a->buf, s.buf, 1, &rg);
    if (st) koiv__stage_done(v, st);
    r = koiv__idle(c);
  }
  if (r == KOI_SUCCESS) memcpy(dst, s.map, n);
  if (!st) {
    v->f.vkDestroyBuffer(v->dev, s.buf, NULL);
    v->f.vkFreeMemory(v->dev, s.mem, NULL);
  }
  return r;
}

static koi_result koiv__print_drain(koi_context *c);

static koi_result koiv__memcpy(koi_context *c, void *dst, const void *src, size_t n) {
  struct koiv__ctx *v = c->vk;
  pthread_mutex_lock(&c->lock);
  size_t doff = 0, soff = 0;
  koiv__buf *da = koiv__lookup(v, dst, &doff), *sa = koiv__lookup(v, src, &soff);
  koi_result r = KOI_SUCCESS;
  if (c->lost && (da || sa)) r = koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if (da && (r = koi__check_range_v(da->size, doff, n, "koi_memcpy (destination)")) != KOI_SUCCESS) {
  } else if (sa && (r = koi__check_range_v(sa->size, soff, n, "koi_memcpy (source)")) != KOI_SUCCESS) {
  } else if (!da && !sa)
    memmove(dst, src, n);
  else if (da && !sa)
    r = koiv__write(c, da, doff, src, n);
  else if (!da && sa) {
    r = koiv__read(c, sa, soff, dst, n);
    koi_result pr = koiv__print_drain(c);
    if (r == KOI_SUCCESS) r = pr;
  } else {
    VkCommandBuffer cb;
    if ((r = koiv__cmd(v, &cb)) == KOI_SUCCESS) {
      VkBufferCopy rg = {soff, doff, n};
      v->f.vkCmdCopyBuffer(cb, sa->buf, da->buf, 1, &rg);
    }
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

static koi_result koiv__memset(koi_context *c, void *dptr, int value, size_t n) {
  struct koiv__ctx *v = c->vk;
  pthread_mutex_lock(&c->lock);
  size_t off;
  koiv__buf *a = koiv__lookup(v, dptr, &off);
  koi_result r = KOI_SUCCESS;
  if (!a) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_memset: %p is not a device pointer", dptr);
  else if (c->lost) r = koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if ((r = koi__check_range_v(a->size, off, n, "koi_memset")) != KOI_SUCCESS) {
  } else if (off % 4 == 0 && (n % 4 == 0 || off + n == a->size)) {
    VkCommandBuffer cb;
    if ((r = koiv__cmd(v, &cb)) == KOI_SUCCESS) {
      uint32_t b = (uint32_t)(value & 0xff);
      v->f.vkCmdFillBuffer(cb, a->buf, off, n % 4 ? VK_WHOLE_SIZE : n, b | b << 8 | b << 16 | b << 24);
    }
  } else {
    void *tmp = malloc(n);
    if (!tmp) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    else {
      memset(tmp, value, n);
      r = koiv__write(c, a, off, tmp, n);
      free(tmp);
    }
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

static koi_result koiv__host_acquire(koi_context *c, const void *src, size_t len, void *buf, size_t buf_len,
                                     void **out, size_t *required, unsigned flags) {
  struct koiv__ctx *v = c->vk;
  pthread_mutex_lock(&c->lock);
  size_t off;
  koiv__buf *a = koiv__lookup(v, src, &off);
  koi_result r = KOI_SUCCESS;
  if (!a) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_host_acquire: %p is not a device pointer", src);
  else if ((r = koi__check_range_v(a->size, off, len, "koi_host_acquire")) != KOI_SUCCESS) {
  } else if (c->lost) r = koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if (a->map) { /* in place */
    if ((r = koiv__idle(c)) == KOI_SUCCESS) {
      a->acquired++;
      *out = a->map + off;
    }
  } else {
    if (required) *required = len;
    if (!buf || buf_len < len)
      r = koi__fail(KOI_ERROR_BUFFER_TOO_SMALL, "koi_host_acquire: a copy is needed, and buf %s (%zu bytes needed)",
                    buf ? "is too small" : "is NULL", len);
    else if (!(flags & KOI_HOST_READ) || (r = koiv__read(c, a, off, buf, len)) == KOI_SUCCESS) {
      a->acquired++;
      *out = buf;
    }
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

static koi_result koiv__host_release(koi_context *c, void *src, const void *out, size_t len, unsigned flags) {
  struct koiv__ctx *v = c->vk;
  pthread_mutex_lock(&c->lock);
  size_t off;
  koiv__buf *a = koiv__lookup(v, src, &off);
  koi_result r = KOI_SUCCESS;
  if (!a) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_host_release: %p is not a device pointer", src);
  else if ((r = koi__check_range_v(a->size, off, len, "koi_host_release")) != KOI_SUCCESS) {
  } else if (!a->acquired) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_host_release: %p is not acquired", src);
  else {
    a->acquired--;
    if (out != a->map + off && (flags & KOI_HOST_WRITE)) {
      if (!out) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_host_release: out is NULL");
      else r = koiv__write(c, a, off, out, len);
    }
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* ---- printf */

static koi_result koiv__print_buffer(koi_context *c) {
  struct koiv__ctx *v = c->vk;
  if (v->print.buf) return KOI_SUCCESS;
  if (!c->print_size) c->print_size = KOI__PRINT_DEFAULT;
  uint32_t mt = v->mt_device;
  int t = koiv__memtype(v, ~0u, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
  if (t >= 0) mt = (uint32_t)t; /* read back directly */
  koi_result r = koiv__buffer(v, c->print_size, mt, 1, &v->print);
  if (r != KOI_SUCCESS) return r;
  uint32_t h[4] = {0, 0, (uint32_t)(c->print_size / 4) - 4, 0};
  if (v->print.map) memcpy(v->print.map, h, sizeof h);
  else {
    VkCommandBuffer cb;
    if ((r = koiv__cmd(v, &cb)) != KOI_SUCCESS) return r;
    v->f.vkCmdFillBuffer(cb, v->print.buf, 0, 8, 0);
    koiv__buf s;
    if ((r = koiv__buffer(v, 16, v->mt_upload, 0, &s)) != KOI_SUCCESS) return r;
    memcpy(s.map, h, 16);
    VkBufferCopy rg = {0, 0, 16};
    koiv__barrier(v, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    v->f.vkCmdCopyBuffer(cb, s.buf, v->print.buf, 1, &rg);
    koiv__discard(v, s.buf, s.mem, 0, 0);
  }
  return KOI_SUCCESS;
}

static void koiv__free_print(struct koiv__ctx *v) {
  if (!v->print.buf) return;
  if (v->print.map) v->f.vkUnmapMemory(v->dev, v->print.mem);
  v->f.vkDestroyBuffer(v->dev, v->print.buf, NULL);
  v->f.vkFreeMemory(v->dev, v->print.mem, NULL);
  memset(&v->print, 0, sizeof v->print);
}

/* Prints the records written so far (after all work has finished). */
static koi_result koiv__print_drain(koi_context *c) {
  struct koiv__ctx *v = c->vk;
  koi_result r = KOI_SUCCESS;
  if (v->print.buf && c->print_dirty && !c->lost) {
    if ((r = koiv__idle(c)) != KOI_SUCCESS) return r;
    c->print_dirty = 0;
    uint32_t h[4];
    if ((r = koiv__read(c, &v->print, 0, h, sizeof h)) != KOI_SUCCESS) return r;
    size_t cap = (size_t)(c->print_size / 4) - 4, used = h[0] < cap ? h[0] : cap;
    uint32_t *w = NULL;
    if (used) {
      if (!(w = malloc(used * 4))) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
      else r = koiv__read(c, &v->print, 16, w, used * 4);
    }
    static const uint32_t zero[2] = {0, 0};
    koi_result wr = koiv__write(c, &v->print, 0, zero, sizeof zero);
    if (r == KOI_SUCCESS) r = wr;
    if (r == KOI_SUCCESS) {
      for (size_t i = 0; i < used;) {
        const koi__fmt *f = koi__find_fmt(w[i]);
        if (!f) {
          fprintf(KOI__ERR, "koi: unknown printf record %08x; the rest of the printf output is lost\n", w[i]);
          break;
        }
        size_t n = koi__record_words(f);
        if (i + 1 + n > used) break;
        if (f->kind == KOI__FMT_ASSERT) koi__assert_record(c, f, w + i + 1);
        else koi__print_record(KOI__OUT, f->text, w + i + 1, n);
        i += 1 + n;
      }
      fflush(KOI__OUT);
      if (h[1])
        fprintf(KOI__ERR, "koi: %u printf record%s dropped: the printf buffer (%llu bytes) is full; see "
                          "koi_set_printf_buffer_size\n",
                h[1], h[1] == 1 ? " was" : "s were", (unsigned long long)c->print_size);
    }
    free(w);
  }
  if (r == KOI_SUCCESS && c->assert_failed) r = koi__fail(KOI_ERROR_DEVICE_ASSERT, "%s", c->assert_msg);
  return r;
}

/* ---- kernels */

/* lavapipe (Mesa 26) loads from the first active lane's address when an
 * address is uniform, even when no lane is active, so a loop that ends on a
 * NULL pointer loads through NULL and faults. Addresses therefore pass through
 * koi_addr, which on lavapipe moves the lowest 64 KiB (NULL plus a field
 * offset) into a zeroed buffer; elsewhere it is the identity. */
#define KOIV__NULL_PAGE (2 * 65536)
static const char koiv__prelude_head[] =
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
static const char koiv__prelude[] =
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
    /* 8- and 16-bit atomics: op on the low `bits` bits at byte address a,
     * by compare-and-swap on the word holding them; returns the old value.
     * op: 0 add, 1 sub, 2 and, 3 or, 4 xor, 5 exchange, 6 min, 7 max,
     * 8 compare-exchange (with cmp), 9 load, 10 signed min, 11 signed max. */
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
    "uint koi_extract_bits(uint e, uint o, uint c) { return bitfieldExtract(e, int(o), int(c)); }\n"
    "int koi_extract_bits(int e, uint o, uint c) { return bitfieldExtract(e, int(o), int(c)); }\n"
    "uvec2 koi_extract_bits(uvec2 e, uint o, uint c) { return bitfieldExtract(e, int(o), int(c)); }\n"
    "uvec3 koi_extract_bits(uvec3 e, uint o, uint c) { return bitfieldExtract(e, int(o), int(c)); }\n"
    "uvec4 koi_extract_bits(uvec4 e, uint o, uint c) { return bitfieldExtract(e, int(o), int(c)); }\n"
    "uint koi_insert_bits(uint e, uint n, uint o, uint c) { return bitfieldInsert(e, n, int(o), int(c)); }\n"
    "int koi_insert_bits(int e, int n, uint o, uint c) { return bitfieldInsert(e, n, int(o), int(c)); }\n"
    "#define koi_select(f, t, c) ((c) ? (t) : (f))\n"
    "#define koi_saturate(x) clamp((x), 0.0, 1.0)\n";

static const char koiv__subgroup_ext[] =
    "#extension GL_KHR_shader_subgroup_basic : require\n"
    "#extension GL_KHR_shader_subgroup_vote : enable\n"
    "#extension GL_KHR_shader_subgroup_arithmetic : enable\n"
    "#extension GL_KHR_shader_subgroup_ballot : enable\n"
    "#extension GL_KHR_shader_subgroup_shuffle : enable\n"
    "#extension GL_KHR_shader_subgroup_shuffle_relative : enable\n"
    "#extension GL_KHR_shader_subgroup_quad : enable\n";

/* After the push constants (KOI_PRINT_ADDR). Words 0-3 are the header; [2]
 * is the capacity in words. */
static const char koiv__print_fns[] =
    "uint koi_print_reserve(uint n) {\n"
    "  uint o = atomicAdd(KOI_PW(KOI_PRINT_ADDR).v, n);\n"
    "  if (o + n > KOI_PW(KOI_PRINT_ADDR + 8ul).v || o + n < o) { atomicAdd(KOI_PW(KOI_PRINT_ADDR + 4ul).v, 1u); "
    "return 0xffffffffu; }\n"
    "  return 4u + o;\n"
    "}\n"
    "void koi_print_word(uint i, uint v) { KOI_PW(KOI_PRINT_ADDR + uint64_t(i) * 4ul).v = v; }\n";

static const koi__item *koiv__find_item(const char *name, size_t len, const char **source, koi_result *r) {
  const koi__item *found = NULL;
  for (size_t i = 0; i < koi__nmodules; ++i) {
    const koi__module *m = koi__modules[i];
    for (unsigned j = 0; j < m->nglsl_items; ++j) {
      const koi__item *it = &m->glsl_items[j];
      if (strlen(it->name) != len || strncmp(it->name, name, len)) continue;
      if (!found) {
        found = it;
        *source = m->source;
      } else if (strcmp(found->wgsl, it->wgsl)) {
        *r = koi__fail(KOI_ERROR_INVALID_KERNEL, "device item %s is defined differently in %s and %s (Vulkan)",
                       it->name, *source, m->source);
        return NULL;
      }
    }
  }
  return found;
}

/* The items reachable from deps, dependencies first (GLSL declares before
 * use). */
static koi_result koiv__closure(const koi__kernel *k, const char *deps, koi__itemset *set, int depth) {
  if (depth > 256) return koi__fail(KOI_ERROR_INVALID_KERNEL, "kernel %s: device items nest too deeply", k->name);
  while (deps && *deps) {
    const char *e = strchr(deps, ',');
    size_t len = e ? (size_t)(e - deps) : strlen(deps);
    koi_result r = KOI_SUCCESS;
    const char *src = NULL;
    const koi__item *it = koiv__find_item(deps, len, &src, &r);
    if (r != KOI_SUCCESS) return r;
    if (!it)
      return koi__fail(KOI_ERROR_INVALID_KERNEL, "kernel %s: device item %.*s is not registered (Vulkan)", k->name,
                       (int)len, deps);
    int seen = 0;
    for (size_t i = 0; i < set->n && !seen; ++i) seen = set->items[i] == it;
    if (!seen) {
      if (it->flags & KOI__BROKEN)
        return koi__fail(KOI_ERROR_UNSUPPORTED, "kernel %s is not available on Vulkan: %s", k->name, it->wgsl);
      if ((r = koiv__closure(k, it->deps, set, depth + 1)) != KOI_SUCCESS) return r;
      for (size_t i = 0; i < set->n && !seen; ++i) seen = set->items[i] == it; /* (a diamond) */
      if (seen) goto next;
      if (set->n == set->cap) {
        size_t n = set->cap ? 2 * set->cap : 32;
        const koi__item **p = realloc(set->items, n * sizeof *p);
        if (!p) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
        set->items = p;
        set->cap = n;
      }
      set->items[set->n++] = it;
    }
  next:
    deps = e ? e + 1 : NULL;
  }
  return KOI_SUCCESS;
}

/* Why k can't run on Vulkan, as an error, or KOI_SUCCESS; *flags gets the
 * koi__flags of k and its items. */
static koi_result koiv__check(koi_context *c, const koi__kernel *k, unsigned *flags, void *set_) {
  koi__itemset *set = set_;
  if (!(k->backends & KOI__BK_VULKAN)) {
    if (k->glsl && (k->glsl->flags & KOI__BROKEN))
      return koi__fail(KOI_ERROR_UNSUPPORTED, "%s %s is not available on Vulkan: %s", koi__what(k), k->name,
                       k->glsl->body);
    return koi__fail(KOI_ERROR_UNSUPPORTED, "%s %s was not compiled for Vulkan (see koicc --koi-backends)",
                     koi__what(k), k->name);
  }
  koi__itemset local = {0};
  if (!set) set = &local;
  pthread_mutex_lock(&koi__registry_lock);
  koi_result r = koiv__closure(k, k->glsl->deps, set, 0);
  pthread_mutex_unlock(&koi__registry_lock);
  unsigned f = k->glsl->flags;
  for (size_t i = 0; i < set->n; ++i) f |= set->items[i]->flags;
  if (set == &local) free(local.items);
  if (flags) *flags = f;
  if (r == KOI_SUCCESS) r = koi__check_flags(c, k, f);
  return r;
}

void koiv__dump(const koi__kernel *k, const char *src) {
  const char *dir = getenv("KOI_DUMP_GLSL");
  if (!dir || !*dir) return;
  char path[1024];
  snprintf(path, sizeof path, "%s/%s.%s", dir, k->name,
           k->stage == KOI__STAGE_VERTEX ? "vert" : k->stage == KOI__STAGE_FRAGMENT ? "frag"
           : k->stage == KOI__STAGE_TESS_CONTROL ? "tesc" : k->stage == KOI__STAGE_TESS_EVAL ? "tese"
           : k->stage == KOI__STAGE_GEOMETRY ? "geom" : k->stage == KOI__STAGE_TASK ? "task"
           : k->stage == KOI__STAGE_MESH ? "mesh" : "comp");
  FILE *f = fopen(path, "w");
  if (!f) return;
  fputs(src, f);
  fclose(f);
}

static pthread_mutex_t koiv__glslang_lock = PTHREAD_MUTEX_INITIALIZER;

/* GLSL to SPIR-V; NULL with the error set. */
static uint32_t *koiv__compile(const koi__kernel *k, const char *src, size_t *nwords, glslang_stage_t stage) {
  static int init;
  pthread_mutex_lock(&koiv__glslang_lock);
  if (!init) init = glslang_initialize_process();
  glslang_input_t in = {0};
  in.language = GLSLANG_SOURCE_GLSL;
  in.stage = stage;
  in.client = GLSLANG_CLIENT_VULKAN;
  in.client_version = GLSLANG_TARGET_VULKAN_1_3;
  in.target_language = GLSLANG_TARGET_SPV;
  in.target_language_version = GLSLANG_TARGET_SPV_1_6;
  in.code = src;
  in.default_version = 460;
  in.default_profile = GLSLANG_NO_PROFILE;
  in.messages = GLSLANG_MSG_DEFAULT_BIT | GLSLANG_MSG_SPV_RULES_BIT | GLSLANG_MSG_VULKAN_RULES_BIT;
  in.resource = glslang_default_resource();
  uint32_t *out = NULL;
  glslang_shader_t *sh = glslang_shader_create(&in);
  glslang_program_t *p = NULL;
  if (!glslang_shader_preprocess(sh, &in) || !glslang_shader_parse(sh, &in)) {
    koi__fail(KOI_ERROR_INVALID_KERNEL, "kernel %s: GLSL compile failed (a Koi bug; KOI_DUMP_GLSL=dir saves it):\n%s",
              k->name, glslang_shader_get_info_log(sh));
    goto done;
  }
  p = glslang_program_create();
  glslang_program_add_shader(p, sh);
  if (!glslang_program_link(p, GLSLANG_MSG_SPV_RULES_BIT | GLSLANG_MSG_VULKAN_RULES_BIT)) {
    koi__fail(KOI_ERROR_INVALID_KERNEL, "kernel %s: GLSL link failed: %s", k->name, glslang_program_get_info_log(p));
    goto done;
  }
  glslang_program_SPIRV_generate(p, stage);
  *nwords = glslang_program_SPIRV_get_size(p);
  out = malloc(*nwords * 4);
  if (!out) koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  else glslang_program_SPIRV_get(p, out);
done:
  if (p) glslang_program_delete(p);
  glslang_shader_delete(sh);
  pthread_mutex_unlock(&koiv__glslang_lock);
  return out;
}

static int koiv__cache_dir(char *dir, size_t size);

/* SPIR-V for src: from the on-disk cache, named by the source's hash, or
 * compiled and saved there (glslang takes about 0.1 s per kernel). */
static uint32_t *koiv__spirv(const koi__kernel *k, const char *src, size_t *nwords, glslang_stage_t stage) {
  char dir[400], path[480];
  uint64_t h = 0xcbf29ce484222325ull; /* FNV-1a */
  for (const char *p = "glslang-16.7/koi-abi-12/"; *p; ++p) h = (h ^ (unsigned char)*p) * 0x100000001b3ull;
  for (const char *p = src; *p; ++p) h = (h ^ (unsigned char)*p) * 0x100000001b3ull;
  h = (h ^ (unsigned)stage) * 0x100000001b3ull;
  int cached = koiv__cache_dir(dir, sizeof dir);
  if (cached) {
    snprintf(path, sizeof path, "%s/spirv-%016llx.spv", dir, (unsigned long long)h);
    FILE *f = fopen(path, "rb");
    if (f) {
      fseek(f, 0, SEEK_END);
      long len = ftell(f);
      fseek(f, 0, SEEK_SET);
      uint32_t *w = len >= 20 && len % 4 == 0 ? malloc((size_t)len) : NULL;
      int ok = w && fread(w, 1, (size_t)len, f) == (size_t)len && w[0] == 0x07230203u;
      fclose(f);
      if (ok) {
        *nwords = (size_t)len / 4;
        return w;
      }
      free(w);
    }
  }
  uint32_t *spv = koiv__compile(k, src, nwords, stage);
  if (spv && cached) {
    char tmp[520];
    snprintf(tmp, sizeof tmp, "%s.%d.%lx", path, (int)getpid(), (unsigned long)(uintptr_t)spv);
    FILE *f = fopen(tmp, "wb");
    if (f) {
      int ok = fwrite(spv, 4, *nwords, f) == *nwords;
      if (fclose(f) == 0 && ok) rename(tmp, path);
      else remove(tmp);
    }
  }
  return spv;
}

/* Each cooperative-matrix multiply in src ("// koi-coopmat: M,N,K,A,B,C,R"
 * lines) must be one of the device's shapes. */
static VkComponentTypeKHR koiv__ctype(const char *s) {
  return !strncmp(s, "f16", 3)   ? VK_COMPONENT_TYPE_FLOAT16_KHR
         : !strncmp(s, "f32", 3) ? VK_COMPONENT_TYPE_FLOAT32_KHR
         : !strncmp(s, "i8", 2)  ? VK_COMPONENT_TYPE_SINT8_KHR
         : !strncmp(s, "u8", 2)  ? VK_COMPONENT_TYPE_UINT8_KHR
         : !strncmp(s, "i32", 3) ? VK_COMPONENT_TYPE_SINT32_KHR
         : !strncmp(s, "u32", 3) ? VK_COMPONENT_TYPE_UINT32_KHR
                                 : VK_COMPONENT_TYPE_MAX_ENUM_KHR;
}
static koi_result koiv__check_coopmat(struct koiv__ctx *v, const koi__kernel *k, const char *src) {
  if (!v->coopmat_ext)
    return koi__fail(KOI_ERROR_UNSUPPORTED, "%s %s uses cooperative matrices, which the Vulkan device lacks "
                     "(VK_KHR_cooperative_matrix)", koi__what(k), k->name);
  for (const char *p = src; (p = strstr(p, "// koi-coopmat: ")) != NULL;) {
    p += 16;
    unsigned m, n, kk;
    char t[4][8];
    if (sscanf(p, "%u,%u,%u,%7[a-z0-9],%7[a-z0-9],%7[a-z0-9],%7[a-z0-9]", &m, &n, &kk, t[0], t[1], t[2], t[3]) != 7)
      continue;
    int ok = 0;
    for (uint32_t i = 0; i < v->ncoopmat && !ok; ++i) {
      const koiv_coopmat_shape *s = &v->coopmat_shapes[i];
      ok = s->m == m && s->n == n && s->k == kk && s->a == koiv__ctype(t[0]) && s->b == koiv__ctype(t[1]) &&
           s->c == koiv__ctype(t[2]) && s->result == koiv__ctype(t[3]);
    }
    if (!ok)
      return koi__fail(KOI_ERROR_UNSUPPORTED, "%s %s multiplies %ux%ux%u cooperative matrices of %s and %s into %s "
                       "(plus %s), which the Vulkan device doesn't (koiv_coopmat_shapes lists what it does)",
                       koi__what(k), k->name, m, n, kk, t[0], t[1], t[3], t[2]);
  }
  return KOI_SUCCESS;
}

/* The shader module of kernel or shader k (its GLSL assembled with its
 * items and compiled, or from the SPIR-V cache), or VK_NULL_HANDLE with *r
 * set; *flags gets its koi__flags. */
static VkShaderModule koiv__module(koi_context *c, const koi__kernel *k, unsigned *flags, koi_result *r) {
  struct koiv__ctx *v = c->vk;
  koi__itemset set = {0};
  *flags = 0;
  if ((*r = koiv__check(c, k, flags, &set)) != KOI_SUCCESS) {
    free(set.items);
    return VK_NULL_HANDLE;
  }
  if ((*flags & KOI__MEMORY_MODEL) && !v->memory_model) {
    *r = koi__fail(KOI_ERROR_UNSUPPORTED, "%s %s uses acquire or release atomics, which need the device's "
                   "vulkanMemoryModel feature (Vulkan)", koi__what(k), k->name);
    free(set.items);
    return VK_NULL_HANDLE;
  }
  if (k->glsl->push_size > v->props.limits.maxPushConstantsSize) {
    *r = koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "%s %s: its arguments take %u bytes; the device's push constants "
                   "hold %u (Vulkan)", koi__what(k), k->name, k->glsl->push_size, v->props.limits.maxPushConstantsSize);
    free(set.items);
    return VK_NULL_HANDLE;
  }
  koi__sbuf b = {0};
  koi__sb_puts(&b, koiv__prelude_head);
  if (*flags & KOI__MEMORY_MODEL)
    koi__sb_puts(&b, "#pragma use_vulkan_memory_model\n#extension GL_KHR_memory_scope_semantics : require\n"
                     "#define KOI_NONPRIVATE nonprivate\n");
  else
    koi__sb_puts(&b, "#define KOI_NONPRIVATE\n");
  if (v->null_page.addr) {
    char d[128];
    snprintf(d, sizeof d, "uint64_t koi_addr(uint64_t p) { return p >= 65536ul ? p : p + 0x%llxul; }\n",
             (unsigned long long)v->null_page.addr);
    koi__sb_puts(&b, d);
  } else {
    koi__sb_puts(&b, "#define koi_addr(p) (p)\n");
  }
  koi__sb_puts(&b, koiv__prelude);
  if (*flags & KOI__SUBGROUPS) koi__sb_puts(&b, koiv__subgroup_ext);
  if (*flags & KOI__COOPMAT)
    koi__sb_puts(&b, "#extension GL_KHR_cooperative_matrix : require\n#extension GL_KHR_memory_scope_semantics : require\n");
  if (v->i64_atomics) koi__sb_puts(&b, "#extension GL_EXT_shader_atomic_int64 : enable\n");
  if (v->f32_atomics) koi__sb_puts(&b, "#extension GL_EXT_shader_atomic_float : enable\n");
  for (size_t i = 0; i < set.n; ++i) koi__sb_puts(&b, set.items[i]->wgsl);
  free(set.items);
  koi__sb_puts(&b, k->glsl->decls);
  koi__sb_puts(&b, koiv__print_fns);
  koi__sb_puts(&b, k->glsl->body);
  if (!b.oom && (*flags & KOI__COOPMAT) && (*r = koiv__check_coopmat(v, k, b.s)) != KOI_SUCCESS) {
    free(b.s);
    return VK_NULL_HANDLE;
  }
  if (b.oom) {
    free(b.s);
    *r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    return VK_NULL_HANDLE;
  }
  koiv__dump(k, b.s);
  glslang_stage_t st = k->stage == KOI__STAGE_VERTEX         ? GLSLANG_STAGE_VERTEX
                       : k->stage == KOI__STAGE_FRAGMENT     ? GLSLANG_STAGE_FRAGMENT
                       : k->stage == KOI__STAGE_TESS_CONTROL ? GLSLANG_STAGE_TESSCONTROL
                       : k->stage == KOI__STAGE_TESS_EVAL    ? GLSLANG_STAGE_TESSEVALUATION
                       : k->stage == KOI__STAGE_GEOMETRY     ? GLSLANG_STAGE_GEOMETRY
                       : k->stage == KOI__STAGE_TASK         ? GLSLANG_STAGE_TASK
                       : k->stage == KOI__STAGE_MESH         ? GLSLANG_STAGE_MESH
                                                             : GLSLANG_STAGE_COMPUTE;
  size_t nwords = 0;
  uint32_t *spv = koiv__spirv(k, b.s, &nwords, st);
  free(b.s);
  if (!spv) {
    *r = KOI_ERROR_INVALID_KERNEL;
    return VK_NULL_HANDLE;
  }
  VkShaderModule mod = VK_NULL_HANDLE;
  VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, nwords * 4, spv};
  VkResult vr = v->f.vkCreateShaderModule(v->dev, &mi, NULL, &mod);
  free(spv);
  if (vr != VK_SUCCESS) *r = koiv__error(vr, "vkCreateShaderModule");
  return mod;
}

/* The descriptor bindings of k's textures and samplers (binding base + its
 * handle index) for stage st. */
static unsigned koiv__bindings(const koi__kernel *k, unsigned base, VkShaderStageFlags st,
                               VkDescriptorSetLayoutBinding *b, unsigned n) {
  for (unsigned i = 0; k && i < k->nparams; ++i) {
    const koi__param *q = &k->params[i];
    VkDescriptorType t;
    if (q->kind == KOI__PARAM_TEXTURE) t = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    else if (q->kind == KOI__PARAM_STORAGE_TEXTURE) t = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    else if (q->kind == KOI__PARAM_SAMPLER) t = VK_DESCRIPTOR_TYPE_SAMPLER;
    else continue;
    VkDescriptorSetLayoutBinding x = {base + q->offset, t, 1, st, NULL};
    b[n++] = x;
  }
  return n;
}

/* A pipeline layout for k1 (and k2): push descriptors for their textures and
 * samplers, and one push-constant range over both stages. */
static koi_result koiv__layout(struct koiv__ctx *v, const koi__kernel *k1, VkShaderStageFlags s1, const koi__kernel *k2,
                               VkShaderStageFlags s2, VkDescriptorSetLayout *dsl, VkPipelineLayout *layout) {
  VkDescriptorSetLayoutBinding b[2 * KOI__MAX_HANDLES];
  unsigned n = koiv__bindings(k1, 0, s1, b, 0);
  n = koiv__bindings(k2, 16, s2, b, n);
  *dsl = VK_NULL_HANDLE;
  if (n) {
    if (!v->push_descriptors)
      return koi__fail(KOI_ERROR_UNSUPPORTED, "%s %s: texture and sampler parameters need VK_KHR_push_descriptor, "
                       "which the Vulkan device lacks (or doesn't enable)", koi__what(k1), k1->name);
    VkDescriptorSetLayoutCreateInfo di = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL,
                                          VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, n, b};
    KOIV__CHECK(v->f.vkCreateDescriptorSetLayout(v->dev, &di, NULL, dsl), "vkCreateDescriptorSetLayout");
  }
  unsigned size = k1->glsl->push_size;
  if (k2 && k2->glsl->push_size > size) size = k2->glsl->push_size;
  VkPushConstantRange pr = {s1 | s2, 0, (size + 3) & ~3u};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, n ? 1u : 0u, dsl, 1, &pr};
  VkResult vr = v->f.vkCreatePipelineLayout(v->dev, &li, NULL, layout);
  if (vr != VK_SUCCESS) {
    if (*dsl) v->f.vkDestroyDescriptorSetLayout(v->dev, *dsl, NULL);
    *dsl = VK_NULL_HANDLE;
    return koiv__error(vr, "vkCreatePipelineLayout");
  }
  return KOI_SUCCESS;
}

static koiv__pipe *koiv__pipeline(koi_context *c, const koi__kernel *k, koi_result *r) {
  struct koiv__ctx *v = c->vk;
  for (koiv__pipe *p = v->pipes; p; p = p->next)
    if (p->k == k) return p;
  unsigned flags = 0;
  VkShaderModule mod = koiv__module(c, k, &flags, r);
  if (!mod) return NULL;
  koiv__pipe *p = calloc(1, sizeof *p);
  VkResult vr = VK_SUCCESS;
  if (!p) *r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  else *r = koiv__layout(v, k, VK_SHADER_STAGE_COMPUTE_BIT, NULL, 0, &p->dsl, &p->layout);
  if (*r == KOI_SUCCESS) {
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.layout = p->layout;
    vr = v->f.vkCreateComputePipelines(v->dev, v->cache, 1, &ci, NULL, &p->pipe);
    if (vr != VK_SUCCESS) *r = koiv__error(vr, "creating a compute pipeline");
  }
  v->f.vkDestroyShaderModule(v->dev, mod, NULL);
  if (*r != KOI_SUCCESS) {
    if (p && p->layout) v->f.vkDestroyPipelineLayout(v->dev, p->layout, NULL);
    if (p && p->dsl) v->f.vkDestroyDescriptorSetLayout(v->dev, p->dsl, NULL);
    free(p);
    return NULL;
  }
  p->k = k;
  p->flags = flags;
  p->next = v->pipes;
  v->pipes = p;
  return p;
}

/* Writes k's pointer and scalar arguments into push constants pc. */
static koi_result koiv__push(koi_context *c, const koi__kernel *k, void *const *ptrs, const void *args_in,
                             unsigned char *pc) {
  struct koiv__ctx *v = c->vk;
  const unsigned char *args = args_in;
  unsigned np = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    const koi__param *q = &k->params[i];
    unsigned at = k->glsl->push[i];
    if (q->kind == KOI__PARAM_BUFFER) {
      void *ptr = ptrs[np++];
      size_t off;
      if (ptr && !koiv__lookup(v, ptr, &off))
        return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: argument %s (%p) is not a device pointer", koi__what(k),
                         k->name, q->name, ptr);
      if (q->align > 1 && (uintptr_t)ptr % q->align)
        return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: argument '%s' is not aligned to its %u-byte element type",
                         koi__what(k), k->name, q->name, q->align);
      uint64_t a = (uint64_t)(uintptr_t)ptr;
      if (at != ~0u) memcpy(pc + at, &a, 8);
    } else if (q->kind == KOI__PARAM_VERTEX || q->kind == KOI__PARAM_INSTANCE) {
      ++np; /* (bound as a vertex buffer) */
    } else if (q->kind == KOI__PARAM_SCALAR) {
      if (at != ~0u) memcpy(pc + at, args + q->offset, q->size);
    }
  }
  return KOI_SUCCESS;
}

/* Writes k's arguments: into push constants pc, or into an argument block
 * (host-visible memory, freed once the work recorded so far finishes) whose
 * address goes in pc. */
static koi_result koiv__push_args(koi_context *c, const koi__kernel *k, void *const *ptrs, const void *args_in,
                                  unsigned char *pc) {
  struct koiv__ctx *v = c->vk;
  unsigned n = k->glsl->args_block;
  if (!n) return koiv__push(c, k, ptrs, args_in, pc);
  if (koiv__prog(v))
    return koi__fail(KOI_ERROR_UNSUPPORTED, "%s %s: arguments beyond push constants need Koi's own command buffer "
                     "(koiv_set_command_buffer is current)", koi__what(k), k->name);
  if (!v->args.buf || v->args_used + n > v->args.size) {
    if (v->args.buf) koiv__discard(v, v->args.buf, v->args.mem, 0, 0);
    size_t size = n > 65536 ? n : 65536;
    koi_result r = koiv__buffer(v, size, v->mt_upload, 1, &v->args);
    if (r != KOI_SUCCESS) return r;
    if (!v->args.map) return koi__fail(KOI_ERROR_INTERNAL, "Vulkan: argument memory is not host-visible");
    v->args_used = 0;
  }
  unsigned char *blk = v->args.map + v->args_used;
  memset(blk, 0, n);
  koi_result r = koiv__push(c, k, ptrs, args_in, blk);
  if (r != KOI_SUCCESS) return r;
  uint64_t a = v->args.addr + v->args_used;
  memcpy(pc + k->glsl->print_offset - 8, &a, 8);
  v->args_used += (n + 15) & ~(size_t)15;
  return KOI_SUCCESS;
}

struct koiv__tex;
static koi_result koiv__handle_writes(const koi__kernel *k, void *const *handles, unsigned base,
                                      VkWriteDescriptorSet *w, VkDescriptorImageInfo *ii, unsigned *n) {
  /* On Vulkan every texture argument is a VkImageView and every sampler a
   * VkSampler: the koiv_ types, and koiv_texture_handle and
   * koiv_sampler_handle for the generic ones. */
  unsigned nh = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    const koi__param *q = &k->params[i];
    if (q->kind != KOI__PARAM_TEXTURE && q->kind != KOI__PARAM_STORAGE_TEXTURE && q->kind != KOI__PARAM_SAMPLER)
      continue;
    void *h = handles[nh++];
    if (!h)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: argument '%s' is NULL", koi__what(k), k->name, q->name);
    VkDescriptorImageInfo x = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorType t;
    if (q->kind == KOI__PARAM_SAMPLER) {
      x.sampler = (VkSampler)h;
      t = VK_DESCRIPTOR_TYPE_SAMPLER;
    } else {
      x.imageView = (VkImageView)h;
      t = q->kind == KOI__PARAM_TEXTURE ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
    ii[*n] = x;
    VkWriteDescriptorSet wr = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, VK_NULL_HANDLE, base + q->offset, 0, 1, t,
                               &ii[*n], NULL, NULL};
    w[*n] = wr;
    ++*n;
  }
  return KOI_SUCCESS;
}

static koi_result koiv__launch(koi_context *c, const koi__kernel *k, void *const *ptrs, const void *args_in,
                               void *const *handles, koi_dim3 g) {
  struct koiv__ctx *v = c->vk;
  if (c->lost) return koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  if (c->assert_failed) return koi__fail(KOI_ERROR_DEVICE_ASSERT, "%s (koi_get_last_error clears it)", c->assert_msg);
  if (k->stage != KOI__STAGE_COMPUTE)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s is a shader; draw it with koiv_draw", k->name);
  const uint32_t *maxg = v->props.limits.maxComputeWorkGroupCount;
  if (g.x > maxg[0] || g.y > maxg[1] || g.z > maxg[2])
    return koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "kernel %s: grid (%u, %u, %u) exceeds the device limit of (%u, %u, %u) "
                     "workgroups", k->name, g.x, g.y, g.z, maxg[0], maxg[1], maxg[2]);
  koi_result r = KOI_SUCCESS;
  koiv__pipe *p = koiv__pipeline(c, k, &r);
  if (!p) return r;
  unsigned char pc[256] = {0};
  if ((r = koiv__push_args(c, k, ptrs, args_in, pc)) != KOI_SUCCESS) return r;
  VkWriteDescriptorSet w[KOI__MAX_HANDLES];
  VkDescriptorImageInfo ii[KOI__MAX_HANDLES];
  unsigned nw = 0;
  if (p->dsl && (r = koiv__handle_writes(k, handles, 0, w, ii, &nw)) != KOI_SUCCESS) return r;
  if (p->flags & KOI__PRINT) {
    if ((r = koiv__print_buffer(c)) != KOI_SUCCESS) return r;
    memcpy(pc + k->glsl->print_offset, &v->print.addr, 8);
    c->print_dirty = 1;
  }
  if (!g.x || !g.y || !g.z) return KOI_SUCCESS;
  VkCommandBuffer cb;
  if ((r = koiv__cmd(v, &cb)) != KOI_SUCCESS) return r;
  v->f.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
  if (nw) v->vkCmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, nw, w);
  v->f.vkCmdPushConstants(cb, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, (k->glsl->push_size + 3) & ~3u, pc);
  v->f.vkCmdDispatch(cb, g.x, g.y, g.z);
  if (c->submit_commands && v->ncmds >= c->submit_commands) r = koiv__submit(c);
  return r;
}

/* ---- sync and events */

static koi_result koiv__synchronize(koi_context *c) {
  pthread_mutex_lock(&c->lock);
  koi_result r = koiv__idle(c);
  koi_result pr = koiv__print_drain(c);
  if (r == KOI_SUCCESS) r = pr;
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* Event state on Vulkan: the submission it waits for, and an asynchronous
 * device-to-host copy's staging buffer. */
typedef struct koiv__event {
  uint64_t value;
  koiv__buf staging;
  const unsigned char *src; /* mapped source */
  void *dst;
  size_t n;
} koiv__event;


static koi_result koiv__event_record(koi_context *c, koi_event *e) {
  pthread_mutex_lock(&c->lock);
  koi_result r = koiv__submit(c);
  e->vk_value = c->vk->submitted;
  pthread_mutex_unlock(&c->lock);
  return r;
}

static koi_result koiv__memcpy_async(koi_context *c, void *dst, const void *src, size_t n, koi_event *e) {
  struct koiv__ctx *v = c->vk;
  pthread_mutex_lock(&c->lock);
  size_t soff, doff;
  koiv__buf *sa = koiv__lookup(v, src, &soff), *da = koiv__lookup(v, dst, &doff);
  koi_result r = KOI_SUCCESS;
  if (sa && !da && n) {
    koiv__event *x = calloc(1, sizeof *x);
    VkCommandBuffer cb;
    if (!x) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    else if ((r = koi__check_range_v(sa->size, soff, n, "koi_memcpy_async")) != KOI_SUCCESS) {
    } else if (sa->map) { /* copied by the host when the work before it is done */
      x->src = sa->map + soff;
      r = koiv__submit(c);
    } else if ((r = koiv__buffer(v, n, v->mt_readback, 0, &x->staging)) == KOI_SUCCESS &&
               (r = koiv__cmd(v, &cb)) == KOI_SUCCESS) {
      VkBufferCopy rg = {soff, 0, n};
      v->f.vkCmdCopyBuffer(cb, sa->buf, x->staging.buf, 1, &rg);
      r = koiv__submit(c);
    }
    if (r == KOI_SUCCESS) {
      x->dst = dst;
      x->n = n;
      x->value = v->submitted;
      e->vk = x;
      e->vk_value = v->submitted;
    } else if (x) {
      if (x->staging.buf) {
        v->f.vkDestroyBuffer(v->dev, x->staging.buf, NULL);
        v->f.vkFreeMemory(v->dev, x->staging.mem, NULL);
      }
      free(x);
    }
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  pthread_mutex_unlock(&c->lock);
  if ((r = koiv__memcpy(c, dst, src, n)) != KOI_SUCCESS) return r;
  return koiv__event_record(c, e);
}

/* Delivers a completed event's results. Caller holds the lock. */
static koi_result koiv__event_finish(koi_context *c, koi_event *e) {
  if (e->finished) return e->result;
  koiv__collect(c->vk);
  koiv__event *x = e->vk;
  if (x) {
    if (x->src) memcpy(x->dst, x->src, x->n);
    else if (x->staging.buf) {
      memcpy(x->dst, x->staging.map, x->n);
      c->vk->f.vkDestroyBuffer(c->vk->dev, x->staging.buf, NULL);
      c->vk->f.vkFreeMemory(c->vk->dev, x->staging.mem, NULL);
    }
    free(x);
    e->vk = NULL;
  }
  e->result = koiv__print_drain(c);
  e->finished = 1;
  return e->result;
}

static koi_result koiv__event_wait(koi_context *c, koi_event *e) {
  pthread_mutex_lock(&c->lock);
  koi_result r = e->finished ? KOI_SUCCESS : koiv__wait_value(c, e->vk_value);
  if (r == KOI_SUCCESS) r = koiv__event_finish(c, e);
  pthread_mutex_unlock(&c->lock);
  return r;
}

static koi_result koiv__event_query(koi_context *c, koi_event *e) {
  pthread_mutex_lock(&c->lock);
  koi_result r = KOI_SUCCESS;
  if (!e->finished && koiv__completed(c->vk) < e->vk_value) r = KOI_NOT_READY;
  else r = koiv__event_finish(c, e);
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* ---- the pipeline cache on disk */

/* Koi's cache directory, made if missing; 0 if there is none (or
 * KOI_NO_PIPELINE_CACHE is set). */
static int koiv__cache_dir(char *dir, size_t size) {
  const char *x = getenv("XDG_CACHE_HOME"), *h = getenv("HOME");
  if (getenv("KOI_NO_PIPELINE_CACHE")) return 0;
  if (x && *x) snprintf(dir, size, "%s/koi", x);
  else if (h && *h) snprintf(dir, size, "%s/.cache/koi", h);
  else return 0;
  mkdir(dir, 0755);
  return 1;
}

static void koiv__cache_path(struct koiv__ctx *v) {
  char dir[400];
  if (!koiv__cache_dir(dir, sizeof dir)) return;
  snprintf(v->cache_path, sizeof v->cache_path, "%s/vulkan-%04x-%04x-%08x.bin", dir, v->props.vendorID,
           v->props.deviceID, v->props.driverVersion);
}

static void koiv__cache_create(struct koiv__ctx *v) {
  koiv__cache_path(v);
  void *data = NULL;
  size_t n = 0;
  FILE *f = v->cache_path[0] ? fopen(v->cache_path, "rb") : NULL;
  if (f) {
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (len > 0 && (data = malloc((size_t)len)) && fread(data, 1, (size_t)len, f) == (size_t)len) n = (size_t)len;
    fclose(f);
  }
  VkPipelineCacheCreateInfo ci = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, NULL, 0, n, data};
  if (v->f.vkCreatePipelineCache(v->dev, &ci, NULL, &v->cache) != VK_SUCCESS) {
    ci.initialDataSize = 0; /* a stale or foreign file */
    ci.pInitialData = NULL;
    n = 0;
    if (v->f.vkCreatePipelineCache(v->dev, &ci, NULL, &v->cache) != VK_SUCCESS) v->cache = VK_NULL_HANDLE;
  }
  v->cache_loaded = n;
  free(data);
}

static void koiv__cache_save(struct koiv__ctx *v) {
  if (!v->cache || !v->cache_path[0]) return;
  size_t n = 0;
  if (v->f.vkGetPipelineCacheData(v->dev, v->cache, &n, NULL) != VK_SUCCESS || !n || n == v->cache_loaded) return;
  void *data = malloc(n);
  if (data && v->f.vkGetPipelineCacheData(v->dev, v->cache, &n, data) == VK_SUCCESS) {
    char tmp[600];
    snprintf(tmp, sizeof tmp, "%s.%d.%lx", v->cache_path, (int)getpid(), (unsigned long)(uintptr_t)v);
    FILE *f = fopen(tmp, "wb");
    if (f) {
      int ok = fwrite(data, 1, n, f) == n;
      if (fclose(f) == 0 && ok) rename(tmp, v->cache_path);
      else remove(tmp);
    }
  }
  free(data);
}

/* ---- contexts */

static void koiv__free_graphics(koi_context *c);
static void koiv__destroy(koi_context *c) {
  struct koiv__ctx *v = c->vk;
  if (!v) return;
  free(v->coopmat_shapes);
  v->coopmat_shapes = NULL;
  if (v->dev) {
    if (koiv__idle(c) != KOI_SUCCESS) v->f.vkDeviceWaitIdle(v->dev); /* (lost: nothing is running) */
    koiv__collect(v);
    for (koiv__pipe *p = v->pipes, *n; p; p = n) {
      n = p->next;
      v->f.vkDestroyPipeline(v->dev, p->pipe, NULL);
      v->f.vkDestroyPipelineLayout(v->dev, p->layout, NULL);
      if (p->dsl) v->f.vkDestroyDescriptorSetLayout(v->dev, p->dsl, NULL);
      free(p);
    }
    koiv__free_graphics(c);
    for (size_t i = 0; i < v->nallocs; ++i) {
      v->f.vkDestroyBuffer(v->dev, v->allocs[i].buf, NULL);
      v->f.vkFreeMemory(v->dev, v->allocs[i].mem, NULL);
      if (v->allocs[i].reserved) munmap((void *)(uintptr_t)v->allocs[i].addr, v->allocs[i].reserved);
    }
    koiv__free_print(v);
    for (int i = 0; i < v->nstages; ++i) {
      v->f.vkDestroyBuffer(v->dev, v->stages[i].b.buf, NULL);
      v->f.vkFreeMemory(v->dev, v->stages[i].b.mem, NULL);
    }
    if (v->null_page.buf) {
      v->f.vkDestroyBuffer(v->dev, v->null_page.buf, NULL);
      v->f.vkFreeMemory(v->dev, v->null_page.mem, NULL);
    }
    if (v->args.buf) {
      v->f.vkDestroyBuffer(v->dev, v->args.buf, NULL);
      v->f.vkFreeMemory(v->dev, v->args.mem, NULL);
    }
    koiv__cache_save(v);
    if (v->cache) v->f.vkDestroyPipelineCache(v->dev, v->cache, NULL);
    if (v->sem) v->f.vkDestroySemaphore(v->dev, v->sem, NULL);
    if (v->pool) v->f.vkDestroyCommandPool(v->dev, v->pool, NULL);
    if (v->owns) v->f.vkDestroyDevice(v->dev, NULL);
  }
  if (v->owns && v->inst) v->f.vkDestroyInstance(v->inst, NULL);
  free(v->allocs);
  free(v->garbage);
  free(v->inflight);
  free(v);
  c->vk = NULL;
}

static void koiv__load_fns(struct koiv__ctx *v) {
#define KOIV__LOAD(n) v->f.n = (PFN_##n)koiv__gipa(v->inst, #n);
  KOIV__FNS(KOIV__LOAD)
#undef KOIV__LOAD
}

/* The physical device has extension name. */
static int koiv__has_ext(struct koiv__ctx *v, const char *name) {
  uint32_t n = 0;
  if (v->f.vkEnumerateDeviceExtensionProperties(v->pd, NULL, &n, NULL) != VK_SUCCESS || !n) return 0;
  VkExtensionProperties *e = malloc(n * sizeof *e);
  int found = 0;
  if (e && v->f.vkEnumerateDeviceExtensionProperties(v->pd, NULL, &n, e) == VK_SUCCESS)
    for (uint32_t i = 0; i < n && !found; ++i) found = !strcmp(e[i].extensionName, name);
  free(e);
  return found;
}

/* Finishes a context for v's device: memory types, features, the command
 * pool, the semaphore and the pipeline cache. */
static koi_result koiv__finish(koi_context *c, struct koiv__ctx *v, koi_context **out) {
  v->f.vkGetPhysicalDeviceProperties(v->pd, &v->props);
  v->f.vkGetPhysicalDeviceMemoryProperties(v->pd, &v->mp);
  v->f.vkGetDeviceQueue(v->dev, v->qf, 0, &v->queue);
  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
  VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &af};
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
  v->f.vkGetPhysicalDeviceFeatures2(v->pd, &f2);
  VkPhysicalDeviceSubgroupProperties sp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sp};
  v->f.vkGetPhysicalDeviceProperties2(v->pd, &p2);
  c->f16 = f12.shaderFloat16 && f11.storageBuffer16BitAccess && !getenv("KOI_NO_F16");
  c->subgroups = (sp.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                 (sp.supportedOperations & (VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                            VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT)) ==
                     (VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                      VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT) &&
                 !getenv("KOI_NO_SUBGROUPS");
  v->f64 = f2.features.shaderFloat64;
  v->multi_draw_indirect = f2.features.multiDrawIndirect;
  v->tessellation = f2.features.tessellationShader;
  v->geometry = f2.features.geometryShader;
  v->vkCmdDrawMeshTasksEXT =
      v->mesh_ext ? (PFN_vkCmdDrawMeshTasksEXT)v->f.vkGetDeviceProcAddr(v->dev, "vkCmdDrawMeshTasksEXT") : NULL;
  if (v->coopmat_ext) {
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR gp =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)koiv__gipa(
            v->inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    uint32_t n = 0;
    if (gp && gp(v->pd, &n, NULL) == VK_SUCCESS && n) {
      VkCooperativeMatrixPropertiesKHR *cp = calloc(n, sizeof *cp);
      v->coopmat_shapes = calloc(n, sizeof *v->coopmat_shapes);
      for (uint32_t i = 0; cp && i < n; ++i) cp[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
      if (cp && v->coopmat_shapes && gp(v->pd, &n, cp) == VK_SUCCESS)
        for (uint32_t i = 0; i < n; ++i)
          if (cp[i].scope == VK_SCOPE_SUBGROUP_KHR && !cp[i].saturatingAccumulation) {
            koiv_coopmat_shape s = {cp[i].MSize, cp[i].NSize, cp[i].KSize, cp[i].AType, cp[i].BType, cp[i].CType,
                                    cp[i].ResultType};
            v->coopmat_shapes[v->ncoopmat++] = s;
          }
      free(cp);
    }
  }
  if (v->vkCmdDrawMeshTasksEXT) {
    VkPhysicalDeviceMeshShaderFeaturesEXT mf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    VkPhysicalDeviceFeatures2 m2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &mf};
    v->f.vkGetPhysicalDeviceFeatures2(v->pd, &m2);
    v->mesh_shader = mf.meshShader;
    v->task_shader = mf.taskShader;
  }
  v->memory_model = f12.vulkanMemoryModel;
  v->i64_atomics = f12.shaderBufferInt64Atomics;
  v->f32_atomics = af.shaderBufferFloat32AtomicAdd;
  /* Memory: device-local for allocations; mapped when the largest
   * device-local heap is also host-visible (unified memory). */
  int best = -1;
  for (uint32_t i = 0; i < v->mp.memoryHeapCount; ++i)
    if ((v->mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
        (best < 0 || v->mp.memoryHeaps[i].size > v->mp.memoryHeaps[best].size))
      best = (int)i;
  int dev = -1, mapped = -1;
  for (uint32_t i = 0; i < v->mp.memoryTypeCount; ++i) {
    VkMemoryPropertyFlags fl = v->mp.memoryTypes[i].propertyFlags;
    if ((int)v->mp.memoryTypes[i].heapIndex != best || !(fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) continue;
    if (dev < 0) dev = (int)i;
    if (mapped < 0 && (fl & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && (fl & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
      mapped = (int)i;
  }
  const char *mem = getenv("KOI_MEMORY");
  if (mapped >= 0 && !(mem && !strcmp(mem, "copy"))) dev = mapped, v->mapped = 1;
  int up = koiv__memtype(v, ~0u, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
  int rb = koiv__memtype(v, ~0u, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                     VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
  if (rb < 0) rb = up;
  if (dev < 0 || up < 0) return koi__fail(KOI_ERROR_NO_DEVICE, "Vulkan: the device has no usable memory types");
  v->mt_device = (uint32_t)dev;
  v->mt_upload = (uint32_t)up;
  v->mt_readback = (uint32_t)rb;
  c->memory = v->mapped ? KOI__MEM_MAP : KOI__MEM_COPY;
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
                                VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, v->qf};
  KOIV__CHECK(v->f.vkCreateCommandPool(v->dev, &pi, NULL, &v->pool), "vkCreateCommandPool");
  VkSemaphoreTypeCreateInfo st = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, NULL, VK_SEMAPHORE_TYPE_TIMELINE, 0};
  VkSemaphoreCreateInfo si = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &st, 0};
  KOIV__CHECK(v->f.vkCreateSemaphore(v->dev, &si, NULL, &v->sem), "vkCreateSemaphore");
  koiv__cache_create(v);
  if (v->koi_device && koiv__has_ext(v, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) {
    v->vkCmdPushDescriptorSetKHR =
        (PFN_vkCmdPushDescriptorSetKHR)v->f.vkGetDeviceProcAddr(v->dev, "vkCmdPushDescriptorSetKHR");
    v->push_descriptors = v->vkCmdPushDescriptorSetKHR != NULL;
  }
  if (v->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && v->props.vendorID == 0x10005 /* Mesa */) {
    koi_result r = koiv__buffer(v, KOIV__NULL_PAGE, v->mt_device, 1, &v->null_page);
    if (r != KOI_SUCCESS) return r;
    if (v->null_page.map) memset(v->null_page.map, 0, KOIV__NULL_PAGE);
  }
  if (getenv("KOI_DEBUG"))
    fprintf(stderr, "koi: adapter: %s (Vulkan %u.%u, %s memory)\n", v->props.deviceName,
            VK_API_VERSION_MAJOR(v->props.apiVersion), VK_API_VERSION_MINOR(v->props.apiVersion),
            v->mapped ? "mapped" : "staged");
  koi__submit_limit_from_env(c);
  *out = c;
  koi__tls_ctx = c;
  return KOI_SUCCESS;
}

static koi_context *koiv__new_context(void) {
  koi_context *c = calloc(1, sizeof *c);
  struct koiv__ctx *v = c ? calloc(1, sizeof *v) : NULL;
  if (!v) {
    free(c);
    return NULL;
  }
  c->vk = v;
  pthread_mutex_init(&c->lock, NULL);
  return c;
}

static void koiv__free_context(koi_context *c) {
  koiv__destroy(c);
  pthread_mutex_destroy(&c->lock);
  free(c);
}

/* The devices koiv_init made, one per adapter choice, shared by its contexts
 * and kept until the process exits: destroying a device while another thread
 * exits deadlocks NVIDIA's driver (620), and a device is costly to make. */
static struct koiv__shared {
  int key;
  VkInstance inst;
  VkPhysicalDevice pd;
  VkDevice dev;
  uint32_t qf;
} koiv__shared[8];
static int koiv__nshared;
static pthread_mutex_t koiv__shared_lock = PTHREAD_MUTEX_INITIALIZER;

static koi_result koiv__init_locked(koi_context **out);

koi_result koiv_init(koi_context **out) {
  if (!out) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_init: out is NULL");
  *out = NULL;
  koi_result r = koiv__load();
  if (r != KOI_SUCCESS) return r;
  pthread_mutex_lock(&koiv__shared_lock);
  r = koiv__init_locked(out);
  pthread_mutex_unlock(&koiv__shared_lock);
  return r;
}

static koi_result koiv__init_locked(koi_context **out) {
  koi_result r;
  /* KOI_ADAPTER: high-performance (discrete first), low-power (integrated
   * first) or cpu (lavapipe). */
  const char *sel = getenv("KOI_ADAPTER");
  int want_cpu = sel && !strcasecmp(sel, "cpu"), low = sel && !strcasecmp(sel, "low-power");
  if (sel && *sel && !want_cpu && !low && strcasecmp(sel, "high-performance"))
    return koi__fail(KOI_ERROR_INVALID_VALUE, "KOI_ADAPTER=%s: expected high-performance, low-power, cpu or host", sel);
  int key = want_cpu | low << 1 | (getenv("KOI_VULKAN_VALIDATION") != NULL) << 2;
  for (int i = 0; i < koiv__nshared; ++i)
    if (koiv__shared[i].key == key) {
      koi_context *c = koiv__new_context();
      if (!c) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
      struct koiv__ctx *v = c->vk;
      v->inst = koiv__shared[i].inst;
      v->pd = koiv__shared[i].pd;
      v->dev = koiv__shared[i].dev;
      v->qf = koiv__shared[i].qf;
      v->koi_device = 1;
      koiv__load_fns(v);
      if ((r = koiv__finish(c, v, out)) != KOI_SUCCESS) koiv__free_context(c);
      return r;
    }
  PFN_vkCreateInstance create = (PFN_vkCreateInstance)koiv__gipa(NULL, "vkCreateInstance");
  PFN_vkEnumerateInstanceVersion version =
      (PFN_vkEnumerateInstanceVersion)koiv__gipa(NULL, "vkEnumerateInstanceVersion");
  uint32_t ver = 0;
  if (!create || !version || version(&ver) != VK_SUCCESS || ver < VK_API_VERSION_1_3)
    return koi__fail(KOI_ERROR_NO_DEVICE, "Vulkan: Vulkan 1.3 is not available");
  koi_context *c = koiv__new_context();
  if (!c) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  struct koiv__ctx *v = c->vk;
  v->owns = 1;
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "koi", 1, "koi", 1, VK_API_VERSION_1_3};
  VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app};
  const char *layer = "VK_LAYER_KHRONOS_validation";
  if (getenv("KOI_VULKAN_VALIDATION")) {
    ii.enabledLayerCount = 1;
    ii.ppEnabledLayerNames = &layer;
  }
  VkResult vr = create(&ii, NULL, &v->inst);
  if (vr != VK_SUCCESS) {
    koiv__free_context(c);
    return koiv__error(vr, "vkCreateInstance");
  }
  koiv__load_fns(v);
  uint32_t n = 0;
  v->f.vkEnumeratePhysicalDevices(v->inst, &n, NULL);
  VkPhysicalDevice pds[16];
  if (n > 16) n = 16;
  v->f.vkEnumeratePhysicalDevices(v->inst, &n, pds);
  int best = -1, best_score = -1;
  for (uint32_t i = 0; i < n; ++i) {
    VkPhysicalDeviceProperties p;
    v->f.vkGetPhysicalDeviceProperties(pds[i], &p);
    if (p.apiVersion < VK_API_VERSION_1_3) continue;
    int s = 0;
    switch (p.deviceType) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: s = want_cpu ? 1 : low ? 3 : 4; break;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: s = want_cpu ? 1 : low ? 4 : 3; break;
    case VK_PHYSICAL_DEVICE_TYPE_CPU: s = want_cpu ? 5 : 0; break;
    default: s = 1; break;
    }
    if (s > best_score) best = (int)i, best_score = s;
  }
  if (best < 0 || (want_cpu && best_score != 5)) {
    koiv__free_context(c);
    return koi__fail(KOI_ERROR_NO_DEVICE, want_cpu ? "Vulkan: no CPU device (lavapipe)" : "Vulkan: no Vulkan 1.3 device");
  }
  v->pd = pds[best];
  uint32_t nq = 0;
  v->f.vkGetPhysicalDeviceQueueFamilyProperties(v->pd, &nq, NULL);
  VkQueueFamilyProperties qp[32];
  if (nq > 32) nq = 32;
  v->f.vkGetPhysicalDeviceQueueFamilyProperties(v->pd, &nq, qp);
  v->qf = ~0u;
  for (uint32_t i = 0; i < nq && v->qf == ~0u; ++i)
    if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) v->qf = i;
  /* Features: what the device has of what Koi uses. */
  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT haf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
  VkPhysicalDeviceVulkan13Features h13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &haf};
  VkPhysicalDeviceVulkan12Features h12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &h13};
  VkPhysicalDeviceVulkan11Features h11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &h12};
  VkPhysicalDeviceFeatures2 h2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &h11};
  v->f.vkGetPhysicalDeviceFeatures2(v->pd, &h2);
  if (v->qf == ~0u || !h12.bufferDeviceAddress || !h12.timelineSemaphore || !h2.features.shaderInt64 ||
      !h12.storageBuffer8BitAccess || !h11.storageBuffer16BitAccess || !h12.shaderInt8 || !h2.features.shaderInt16 ||
      !h12.scalarBlockLayout || !h13.shaderZeroInitializeWorkgroupMemory) {
    koiv__free_context(c);
    return koi__fail(KOI_ERROR_NO_DEVICE, "Vulkan: the device lacks features Koi needs (buffer device addresses, "
                     "timeline semaphores, 8-, 16- and 64-bit integers)");
  }
  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT eaf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
  eaf.shaderBufferFloat32AtomicAdd = haf.shaderBufferFloat32AtomicAdd;
  eaf.shaderBufferFloat32Atomics = haf.shaderBufferFloat32Atomics;
  VkPhysicalDeviceVulkan13Features e13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, NULL};
  e13.synchronization2 = h13.synchronization2;
  e13.dynamicRendering = h13.dynamicRendering;
  e13.maintenance4 = h13.maintenance4;
  e13.shaderZeroInitializeWorkgroupMemory = 1;
  VkPhysicalDeviceVulkan12Features e12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &e13};
  e12.bufferDeviceAddress = 1;
  e12.timelineSemaphore = 1;
  e12.storageBuffer8BitAccess = 1;
  e12.uniformAndStorageBuffer8BitAccess = h12.uniformAndStorageBuffer8BitAccess;
  e12.storagePushConstant8 = h12.storagePushConstant8;
  e12.shaderInt8 = 1;
  e12.shaderFloat16 = h12.shaderFloat16;
  e12.shaderBufferInt64Atomics = h12.shaderBufferInt64Atomics;
  e12.shaderSharedInt64Atomics = h12.shaderSharedInt64Atomics;
  e12.scalarBlockLayout = 1;
  e12.vulkanMemoryModel = h12.vulkanMemoryModel;
  e12.vulkanMemoryModelDeviceScope = h12.vulkanMemoryModelDeviceScope;
  e12.hostQueryReset = h12.hostQueryReset;
  VkPhysicalDeviceVulkan11Features e11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &e12};
  e11.storageBuffer16BitAccess = 1;
  e11.uniformAndStorageBuffer16BitAccess = h11.uniformAndStorageBuffer16BitAccess;
  e11.storagePushConstant16 = h11.storagePushConstant16;
  if (haf.shaderBufferFloat32AtomicAdd) e12.pNext = &eaf, eaf.pNext = NULL, e13.pNext = &eaf;
  VkPhysicalDeviceFeatures2 e2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &e11};
  e2.features.shaderInt64 = 1;
  e2.features.shaderInt16 = 1;
  e2.features.shaderFloat64 = h2.features.shaderFloat64;
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, v->qf, 1, &prio};
  e2.features.fragmentStoresAndAtomics = h2.features.fragmentStoresAndAtomics;
  e2.features.independentBlend = h2.features.independentBlend;
  e2.features.samplerAnisotropy = h2.features.samplerAnisotropy;
  e2.features.imageCubeArray = h2.features.imageCubeArray;
  e2.features.shaderImageGatherExtended = h2.features.shaderImageGatherExtended;
  e2.features.sampleRateShading = h2.features.sampleRateShading;
  e2.features.multiDrawIndirect = h2.features.multiDrawIndirect;
  e2.features.tessellationShader = h2.features.tessellationShader;
  e2.features.geometryShader = h2.features.geometryShader;
  VkPhysicalDeviceMeshShaderFeaturesEXT hmf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
  VkPhysicalDeviceMeshShaderFeaturesEXT emf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
  int mesh = koiv__has_ext(v, VK_EXT_MESH_SHADER_EXTENSION_NAME);
  if (mesh) {
    VkPhysicalDeviceFeatures2 q2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &hmf};
    v->f.vkGetPhysicalDeviceFeatures2(v->pd, &q2);
    mesh = hmf.meshShader;
  }
  if (mesh) { /* (its multiview and primitive-shading-rate features stay off) */
    emf.meshShader = 1;
    emf.taskShader = hmf.taskShader;
    emf.pNext = e2.pNext;
    e2.pNext = &emf;
  }
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR hcm = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR ecm = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  int coopmat = koiv__has_ext(v, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) && !getenv("KOI_NO_COOPMAT");
  if (coopmat) {
    VkPhysicalDeviceFeatures2 q2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &hcm};
    v->f.vkGetPhysicalDeviceFeatures2(v->pd, &q2);
    coopmat = hcm.cooperativeMatrix;
  }
  if (coopmat) {
    ecm.cooperativeMatrix = 1;
    ecm.pNext = e2.pNext;
    e2.pNext = &ecm;
  }
  const char *exts[4];
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &e2, 0, 1, &qi};
  if (coopmat) exts[di.enabledExtensionCount++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
  v->coopmat_ext = coopmat;
  if (mesh) exts[di.enabledExtensionCount++] = VK_EXT_MESH_SHADER_EXTENSION_NAME;
  v->mesh_ext = mesh;
  if (haf.shaderBufferFloat32AtomicAdd) exts[di.enabledExtensionCount++] = "VK_EXT_shader_atomic_float";
  if (koiv__has_ext(v, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME))
    exts[di.enabledExtensionCount++] = VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME;
  di.ppEnabledExtensionNames = exts;
  v->koi_device = 1;
  vr = v->f.vkCreateDevice(v->pd, &di, NULL, &v->dev);
  if (vr != VK_SUCCESS) {
    koiv__free_context(c);
    return koiv__error(vr, "vkCreateDevice");
  }
  if (koiv__nshared < (int)(sizeof koiv__shared / sizeof *koiv__shared)) {
    koiv__shared[koiv__nshared++] = (struct koiv__shared){key, v->inst, v->pd, v->dev, v->qf};
    v->owns = 0;
  }
  if ((r = koiv__finish(c, v, out)) != KOI_SUCCESS) koiv__free_context(c);
  return r;
}

koi_result koiv_context_create(VkInstance instance, VkPhysicalDevice physical_device, VkDevice device,
                               uint32_t queue_family, koi_context **out) {
  if (!out) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_context_create: out is NULL");
  *out = NULL;
  if (!instance || !physical_device || !device)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_context_create: instance, physical_device and device are needed");
  koi_result r = koiv__load();
  if (r != KOI_SUCCESS) return r;
  koi_context *c = koiv__new_context();
  if (!c) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  struct koiv__ctx *v = c->vk;
  v->inst = instance;
  v->pd = physical_device;
  v->dev = device;
  v->qf = queue_family;
  koiv__load_fns(v);
  if ((r = koiv__finish(c, v, out)) != KOI_SUCCESS) koiv__free_context(c);
  return r;
}

koi_result koiv_get_buffer(const void *ptr, VkBuffer *buffer, VkDeviceSize *offset) {
  koi_result r = KOI_SUCCESS;
  if (!buffer || !offset) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_get_buffer: buffer and offset must not be NULL");
  *buffer = VK_NULL_HANDLE;
  *offset = 0;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  if (!c->vk) return koi__fail(KOI_ERROR_UNSUPPORTED, "koiv_get_buffer: the current context is not a Vulkan context");
  pthread_mutex_lock(&c->lock);
  size_t off;
  koiv__buf *a = koiv__lookup(c->vk, ptr, &off);
  if (a) {
    *buffer = a->buf;
    *offset = off;
  }
  pthread_mutex_unlock(&c->lock);
  if (!a) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_get_buffer: %p is not a device pointer", ptr);
  return KOI_SUCCESS;
}

VkDevice koiv_context_get_device(koi_context *c) { return c && c->vk ? c->vk->dev : VK_NULL_HANDLE; }
koi_result koiv_coopmat_shapes(koiv_coopmat_shape *shapes, uint32_t *count) {
  koi_result r = KOI_SUCCESS;
  if (!count) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_coopmat_shapes: count is NULL");
  koi_context *c = koi__current_on(KOI__BK_VULKAN, "koiv_coopmat_shapes", &r);
  if (!c) return r;
  struct koiv__ctx *v = c->vk;
  uint32_t n = v->coopmat_ext ? v->ncoopmat : 0;
  if (shapes) {
    if (*count < n) n = *count;
    memcpy(shapes, v->coopmat_shapes, n * sizeof *shapes);
  }
  *count = n;
  return KOI_SUCCESS;
}
koi_result koiv_context_get_queue(koi_context *c, VkQueue *queue, uint32_t *family) {
  if (!c || !c->vk) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_context_get_queue needs a Vulkan context");
  if (queue) *queue = c->vk->queue;
  if (family) *family = c->vk->qf;
  return KOI_SUCCESS;
}
koi_result koiv_queue_submit(uint32_t count, const VkSubmitInfo *submits, VkFence fence) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current_on(KOI__BK_VULKAN, "koiv_queue_submit", &r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  if ((r = koiv__submit(c)) == KOI_SUCCESS) {
    pthread_mutex_lock(&koiv__queue_lock);
    VkResult vr = c->vk->f.vkQueueSubmit(c->vk->queue, count, submits, fence);
    pthread_mutex_unlock(&koiv__queue_lock);
    if (vr != VK_SUCCESS) r = koiv__error(vr, "vkQueueSubmit");
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

static koi_result koiv__set_print_size(koi_context *c, size_t bytes) {
  pthread_mutex_lock(&c->lock);
  if (c->vk->print.buf) {
    koiv__print_drain(c); /* an assert stays sticky; the size still changes */
    koiv__idle(c);
    koiv__free_print(c->vk);
  }
  c->print_size = (bytes + 3) & ~(size_t)3;
  pthread_mutex_unlock(&c->lock);
  return KOI_SUCCESS;
}

/* Caller holds the lock. */
static int koiv__alloc_info(koi_context *c, const void *p, size_t *off, size_t *size) {
  koiv__buf *a = koiv__lookup(c->vk, p, off);
  if (a) *size = a->size;
  return a != NULL;
}

static koi_result koiv__arena_reset(koi_context *c, const void *state) {
  struct koiv__ctx *v = c->vk;
  pthread_mutex_lock(&c->lock);
  size_t off;
  koiv__buf *s = koiv__lookup(v, state, &off);
  koi_result r = KOI_SUCCESS;
  VkCommandBuffer cb;
  if (!s) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_arena_allocator_reset: the allocator's state was freed");
  else if (c->lost) r = koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if ((r = koiv__cmd(v, &cb)) == KOI_SUCCESS) {
    VkBufferCopy rg = {off + 8, off, 4}; /* the start word over the next-free word */
    v->f.vkCmdCopyBuffer(cb, s->buf, s->buf, 1, &rg);
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}


/* ---- graphics: textures, samplers, draws */

#define KOIV__TEX_MAGIC 0x4b565458u /* "KVTX" */
struct koiv__tex {
  uint32_t magic;
  koi_context *ctx;
  VkImage image;
  VkDeviceMemory mem;
  VkImageView view;
  VkFormat format;
  VkImageAspectFlags aspect;
  uint32_t width, height, layers, levels;
  VkSampleCountFlagBits samples;
  struct koiv__tex *next;
};
struct koiv__smp { /* a sampler koiv_sampler_create made */
  VkSampler sampler;
  struct koiv__smp *next;
};
static struct koiv__tex *koiv__tex_of(const void *h) {
  const struct koiv__tex *t = h;
  return t && t->magic == KOIV__TEX_MAGIC ? (struct koiv__tex *)t : NULL;
}
/* Bytes per texel of the formats koiv_texture_write and _read copy (0:
 * others). */
static unsigned koiv__texel_size(VkFormat f) {
  switch (f) {
  case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT: return 1;
  case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
  case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
  case VK_FORMAT_D16_UNORM: return 2;
  case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_R8G8B8A8_SNORM:
  case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_B8G8R8A8_UNORM:
  case VK_FORMAT_B8G8R8A8_SRGB: case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT:
  case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
  case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_B10G11R11_UFLOAT_PACK32: case VK_FORMAT_D32_SFLOAT:
  case VK_FORMAT_X8_D24_UNORM_PACK32: return 4;
  case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_UINT:
  case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R32G32_UINT:
  case VK_FORMAT_R32G32_SINT: return 8;
  case VK_FORMAT_R32G32B32A32_SFLOAT: case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT: return 16;
  default: return 0;
  }
}
static VkImageAspectFlags koiv__aspect(VkFormat f) {
  switch (f) {
  case VK_FORMAT_D16_UNORM: case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_X8_D24_UNORM_PACK32: return VK_IMAGE_ASPECT_DEPTH_BIT;
  case VK_FORMAT_D16_UNORM_S8_UINT: case VK_FORMAT_D24_UNORM_S8_UINT: case VK_FORMAT_D32_SFLOAT_S8_UINT:
    return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
  case VK_FORMAT_S8_UINT: return VK_IMAGE_ASPECT_STENCIL_BIT;
  default: return VK_IMAGE_ASPECT_COLOR_BIT;
  }
}

static void koiv__tex_free(struct koiv__ctx *v, struct koiv__tex *t) {
  if (t->view) v->f.vkDestroyImageView(v->dev, t->view, NULL);
  if (t->image) v->f.vkDestroyImage(v->dev, t->image, NULL);
  if (t->mem) v->f.vkFreeMemory(v->dev, t->mem, NULL);
  t->magic = 0;
  free(t);
}

koi_result koiv_texture_create(const koiv_texture_desc *d, koiv_texture *out) {
  koi_result r = KOI_SUCCESS;
  if (!d || !out) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_texture_create: desc and out are needed");
  memset(out, 0, sizeof *out);
  koi_context *c = koi__current(&r);
  if (!c) return r;
  if (!c->vk) return koi__fail(KOI_ERROR_UNSUPPORTED, "koiv_texture_create needs a Vulkan context");
  struct koiv__ctx *v = c->vk;
  if (!d->format || !d->width || !d->height)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_texture_create: format, width and height are needed");
  VkFormatProperties fp;
  v->f.vkGetPhysicalDeviceFormatProperties(v->pd, d->format, &fp);
  VkFormatFeatureFlags ff = fp.optimalTilingFeatures;
  VkImageAspectFlags aspect = koiv__aspect(d->format);
  VkImageUsageFlags usage = d->usage;
  if (!usage) {
    usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (ff & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if ((ff & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) && (!d->samples || d->samples == VK_SAMPLE_COUNT_1_BIT))
      usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (ff & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (ff & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
  }
  if (!ff) return koi__fail(KOI_ERROR_UNSUPPORTED, "koiv_texture_create: the device doesn't support format %d", (int)d->format);
  struct koiv__tex *t = calloc(1, sizeof *t);
  if (!t) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  t->magic = KOIV__TEX_MAGIC;
  t->ctx = c;
  t->format = d->format;
  t->aspect = aspect;
  t->width = d->width;
  t->height = d->height;
  t->layers = d->layers ? d->layers : 1;
  t->levels = d->mip_levels ? d->mip_levels : 1;
  t->samples = d->samples ? d->samples : VK_SAMPLE_COUNT_1_BIT;
  VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = d->format;
  ci.extent.width = d->width;
  ci.extent.height = d->height;
  ci.extent.depth = 1;
  ci.mipLevels = t->levels;
  ci.arrayLayers = t->layers;
  ci.samples = t->samples;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = usage;
  ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  pthread_mutex_lock(&c->lock);
  VkResult vr = v->f.vkCreateImage(v->dev, &ci, NULL, &t->image);
  if (vr == VK_SUCCESS) {
    VkMemoryRequirements req;
    v->f.vkGetImageMemoryRequirements(v->dev, t->image, &req);
    int mt = koiv__memtype(v, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    if (mt < 0) mt = koiv__memtype(v, req.memoryTypeBits, 0, 0);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size, (uint32_t)mt};
    vr = mt < 0 ? VK_ERROR_OUT_OF_DEVICE_MEMORY : v->f.vkAllocateMemory(v->dev, &ai, NULL, &t->mem);
    if (vr == VK_SUCCESS) vr = v->f.vkBindImageMemory(v->dev, t->image, t->mem, 0);
  }
  if (vr == VK_SUCCESS) {
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = t->image;
    vi.viewType = t->layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    vi.format = d->format;
    vi.subresourceRange.aspectMask = aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT : aspect;
    vi.subresourceRange.levelCount = t->levels;
    vi.subresourceRange.layerCount = t->layers;
    vr = v->f.vkCreateImageView(v->dev, &vi, NULL, &t->view);
  }
  VkCommandBuffer cb;
  if (vr != VK_SUCCESS) r = koiv__error(vr, "koiv_texture_create");
  else if ((r = koiv__cmd(v, &cb)) == KOI_SUCCESS) { /* into the general layout, for good */
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0,
                              VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, t->image,
                              {aspect, 0, t->levels, 0, t->layers}};
    v->f.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0,
                              NULL, 1, &b);
  }
  if (r != KOI_SUCCESS) {
    koiv__tex_free(v, t);
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  t->next = v->texs;
  v->texs = t;
  pthread_mutex_unlock(&c->lock);
  out->image = t->image;
  out->view = t->view;
  out->format = t->format;
  out->width = t->width;
  out->height = t->height;
  out->layers = t->layers;
  out->mip_levels = t->levels;
  out->samples = t->samples;
  out->koi_internal = t;
  return KOI_SUCCESS;
}

void koiv_texture_destroy(koiv_texture *texture) {
  struct koiv__tex *t = texture ? koiv__tex_of(texture->koi_internal) : NULL;
  if (!t) return;
  koi_context *c = t->ctx;
  struct koiv__ctx *v = c->vk;
  pthread_mutex_lock(&c->lock);
  for (struct koiv__tex **pp = &v->texs; *pp; pp = &(*pp)->next)
    if (*pp == t) {
      *pp = t->next;
      break;
    }
  koiv__idle(c); /* (work using it may be pending) */
  koiv__tex_free(v, t);
  pthread_mutex_unlock(&c->lock);
  memset(texture, 0, sizeof *texture);
}

WGPUTextureView koiv_texture_handle(const koiv_texture *texture) {
  return texture ? (WGPUTextureView)(void *)texture->view : NULL;
}

/* A texture of the current Vulkan context, for the texture functions. */
static struct koiv__tex *koiv__texture(const koiv_texture *texture, const char *what, koi_context **cp, koi_result *r) {
  struct koiv__tex *t = texture ? koiv__tex_of(texture->koi_internal) : NULL;
  koi_context *c = koi__current(r);
  if (!c) return NULL;
  if (!t || t->ctx != c) {
    *r = koi__fail(KOI_ERROR_INVALID_VALUE, "%s: not a texture of the current context (koiv_texture_create)", what);
    return NULL;
  }
  *cp = c;
  return t;
}

static koi_result koiv__texture_copy(const koiv_texture *texture, uint32_t level, uint32_t layer, void *host,
                                     size_t bytes_per_row, int to_texture) {
  const char *what = to_texture ? "koiv_texture_write" : "koiv_texture_read";
  koi_result r = KOI_SUCCESS;
  koi_context *c;
  struct koiv__tex *t = koiv__texture(texture, what, &c, &r);
  if (!t) return r;
  struct koiv__ctx *v = c->vk;
  unsigned ts = koiv__texel_size(t->format);
  if (!ts) return koi__fail(KOI_ERROR_UNSUPPORTED, "%s: format %d is not supported", what, (int)t->format);
  if (level >= t->levels || layer >= t->layers || t->samples != VK_SAMPLE_COUNT_1_BIT)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: level %u or layer %u is out of range (or the texture is "
                     "multisampled)", what, level, layer);
  uint32_t w = t->width >> level ? t->width >> level : 1, h = t->height >> level ? t->height >> level : 1;
  size_t row = (size_t)w * ts, pitch = bytes_per_row ? bytes_per_row : row, n = row * h;
  if (pitch < row) return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: bytes_per_row is less than a row", what);
  pthread_mutex_lock(&c->lock);
  struct koiv__stage *st = koiv__stage(v, n, to_texture ? v->mt_upload : v->mt_readback, &r);
  koiv__buf s;
  VkCommandBuffer cb;
  if (r == KOI_SUCCESS && st) s = st->b;
  else if (r == KOI_SUCCESS) r = koiv__buffer(v, n, to_texture ? v->mt_upload : v->mt_readback, 0, &s);
  if (r == KOI_SUCCESS && to_texture)
    for (uint32_t y = 0; y < h; ++y) memcpy(s.map + y * row, (const unsigned char *)host + y * pitch, row);
  if (r == KOI_SUCCESS && (r = koiv__cmd(v, &cb)) == KOI_SUCCESS) {
    VkImageAspectFlags a = t->aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT : t->aspect;
    VkBufferImageCopy rg = {0, 0, 0, {a, level, layer, 1}, {0, 0, 0}, {w, h, 1}};
    if (to_texture) v->f.vkCmdCopyBufferToImage(cb, s.buf, t->image, VK_IMAGE_LAYOUT_GENERAL, 1, &rg);
    else v->f.vkCmdCopyImageToBuffer(cb, t->image, VK_IMAGE_LAYOUT_GENERAL, s.buf, 1, &rg);
    if (st) koiv__stage_done(v, st);
    if (!to_texture && (r = koiv__idle(c)) == KOI_SUCCESS)
      for (uint32_t y = 0; y < h; ++y) memcpy((unsigned char *)host + y * pitch, s.map + y * row, row);
  }
  if (r == KOI_SUCCESS && !st) {
    if (to_texture) koiv__discard(v, s.buf, s.mem, 0, 0);
    else {
      v->f.vkDestroyBuffer(v->dev, s.buf, NULL);
      v->f.vkFreeMemory(v->dev, s.mem, NULL);
    }
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}
koi_result koiv_texture_write(const koiv_texture *texture, uint32_t level, uint32_t layer, const void *src,
                              size_t bytes_per_row) {
  if (!src) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_texture_write: src is NULL");
  return koiv__texture_copy(texture, level, layer, (void *)src, bytes_per_row, 1);
}
koi_result koiv_texture_read(const koiv_texture *texture, uint32_t level, uint32_t layer, void *dst,
                             size_t bytes_per_row) {
  if (!dst) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_texture_read: dst is NULL");
  return koiv__texture_copy(texture, level, layer, dst, bytes_per_row, 0);
}

koi_result koiv_texture_clear(const koiv_texture *texture, const VkClearValue *value) {
  koi_result r = KOI_SUCCESS;
  koi_context *c;
  struct koiv__tex *t = koiv__texture(texture, "koiv_texture_clear", &c, &r);
  if (!t) return r;
  struct koiv__ctx *v = c->vk;
  VkClearValue zero;
  memset(&zero, 0, sizeof zero);
  if (!value) value = &zero;
  pthread_mutex_lock(&c->lock);
  VkCommandBuffer cb;
  if ((r = koiv__cmd(v, &cb)) == KOI_SUCCESS) {
    VkImageSubresourceRange rg = {t->aspect, 0, t->levels, 0, t->layers};
    if (t->aspect & VK_IMAGE_ASPECT_COLOR_BIT)
      v->f.vkCmdClearColorImage(cb, t->image, VK_IMAGE_LAYOUT_GENERAL, &value->color, 1, &rg);
    else
      v->f.vkCmdClearDepthStencilImage(cb, t->image, VK_IMAGE_LAYOUT_GENERAL, &value->depthStencil, 1, &rg);
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

koi_result koiv_sampler_create(const VkSamplerCreateInfo *info, koiv_sampler *out) {
  koi_result r = KOI_SUCCESS;
  if (!out) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_sampler_create: out is NULL");
  *out = VK_NULL_HANDLE;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  if (!c->vk) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_sampler_create needs a Vulkan context");
  struct koiv__ctx *v = c->vk;
  VkSamplerCreateInfo d = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  if (info) d = *info;
  else {
    d.addressModeU = d.addressModeV = d.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    d.maxLod = VK_LOD_CLAMP_NONE;
  }
  struct koiv__smp *s = calloc(1, sizeof *s);
  if (!s) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  VkResult vr = v->f.vkCreateSampler(v->dev, &d, NULL, &s->sampler);
  if (vr != VK_SUCCESS) {
    free(s);
    return koiv__error(vr, "vkCreateSampler");
  }
  pthread_mutex_lock(&c->lock);
  s->next = v->smps;
  v->smps = s;
  pthread_mutex_unlock(&c->lock);
  *out = s->sampler;
  return KOI_SUCCESS;
}
void koiv_sampler_destroy(koiv_sampler sampler) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = sampler ? koi__current(&r) : NULL;
  if (!c || !c->vk) return;
  struct koiv__ctx *v = c->vk;
  pthread_mutex_lock(&c->lock);
  for (struct koiv__smp **pp = &v->smps; *pp; pp = &(*pp)->next)
    if ((*pp)->sampler == sampler) {
      struct koiv__smp *s = *pp;
      *pp = s->next;
      koiv__idle(c); /* (work using it may be pending) */
      v->f.vkDestroySampler(v->dev, s->sampler, NULL);
      free(s);
      break;
    }
  pthread_mutex_unlock(&c->lock);
}
WGPUSampler koiv_sampler_handle(koiv_sampler sampler) { return (WGPUSampler)(void *)sampler; }

const VkPipelineColorBlendAttachmentState koiv_blend_alpha_state = {
    VK_TRUE, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE,
    VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, 0xf};
const VkPipelineColorBlendAttachmentState koiv_blend_additive_state = {
    VK_TRUE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE,
    VK_BLEND_OP_ADD, 0xf};
const VkPipelineColorBlendAttachmentState koiv_blend_premultiplied_state = {
    VK_TRUE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE,
    VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, 0xf};

/* A graphics pipeline, for one combination of shaders, targets and state. */
typedef struct koiv__gkey {
  const koi__kernel *vs, *fs;
  const koi__kernel *tcs, *tes, *gs; /* or NULL */
  const koi__kernel *ts, *ms;        /* mesh pipelines: task (or NULL) and mesh; vs is NULL */
  uint32_t patch;                    /* tessellation: control points per patch */
  VkFormat color[KOIV_MAX_COLOR_ATTACHMENTS], depth;
  uint32_t ncolor;
  VkSampleCountFlagBits samples;
  VkPrimitiveTopology topology;
  VkCullModeFlags cull;
  VkFrontFace front;
  VkCompareOp depth_compare;
  uint32_t depth_write, stencil_test;
  VkStencilOpState stencil_front, stencil_back; /* (reference 0: it is dynamic) */
  VkPipelineColorBlendAttachmentState blend[KOIV_MAX_COLOR_ATTACHMENTS];
} koiv__gkey;
typedef struct koiv__gpipe {
  struct koiv__gpipe *next;
  koiv__gkey key;
  VkDescriptorSetLayout dsl;
  VkPipelineLayout layout;
  VkPipeline pipe;
  unsigned flags;
} koiv__gpipe;

static void koiv__free_graphics(koi_context *c) {
  struct koiv__ctx *v = c->vk;
  for (koiv__gpipe *p = v->gpipes, *n; p; p = n) {
    n = p->next;
    v->f.vkDestroyPipeline(v->dev, p->pipe, NULL);
    v->f.vkDestroyPipelineLayout(v->dev, p->layout, NULL);
    if (p->dsl) v->f.vkDestroyDescriptorSetLayout(v->dev, p->dsl, NULL);
    free(p);
  }
  v->gpipes = NULL;
  for (struct koiv__tex *t = v->texs, *n; t; t = n) {
    n = t->next;
    koiv__tex_free(v, t);
  }
  v->texs = NULL;
  for (struct koiv__smp *s = v->smps, *n; s; s = n) {
    n = s->next;
    v->f.vkDestroySampler(v->dev, s->sampler, NULL);
    free(s);
  }
  v->smps = NULL;
}

static VkFormat koiv__vertex_format(const char *f) {
  static const struct { const char *name; VkFormat vk; } m[] = {
      {"uint8", VK_FORMAT_R8_UINT}, {"uint8x2", VK_FORMAT_R8G8_UINT}, {"uint8x4", VK_FORMAT_R8G8B8A8_UINT},
      {"sint8", VK_FORMAT_R8_SINT}, {"sint8x2", VK_FORMAT_R8G8_SINT}, {"sint8x4", VK_FORMAT_R8G8B8A8_SINT},
      {"unorm8", VK_FORMAT_R8_UNORM}, {"unorm8x2", VK_FORMAT_R8G8_UNORM}, {"unorm8x4", VK_FORMAT_R8G8B8A8_UNORM},
      {"snorm8", VK_FORMAT_R8_SNORM}, {"snorm8x2", VK_FORMAT_R8G8_SNORM}, {"snorm8x4", VK_FORMAT_R8G8B8A8_SNORM},
      {"uint16", VK_FORMAT_R16_UINT}, {"uint16x2", VK_FORMAT_R16G16_UINT}, {"uint16x4", VK_FORMAT_R16G16B16A16_UINT},
      {"sint16", VK_FORMAT_R16_SINT}, {"sint16x2", VK_FORMAT_R16G16_SINT}, {"sint16x4", VK_FORMAT_R16G16B16A16_SINT},
      {"unorm16", VK_FORMAT_R16_UNORM}, {"unorm16x2", VK_FORMAT_R16G16_UNORM},
      {"unorm16x4", VK_FORMAT_R16G16B16A16_UNORM}, {"snorm16", VK_FORMAT_R16_SNORM},
      {"snorm16x2", VK_FORMAT_R16G16_SNORM}, {"snorm16x4", VK_FORMAT_R16G16B16A16_SNORM},
      {"float16", VK_FORMAT_R16_SFLOAT}, {"float16x2", VK_FORMAT_R16G16_SFLOAT},
      {"float16x4", VK_FORMAT_R16G16B16A16_SFLOAT}, {"float32", VK_FORMAT_R32_SFLOAT},
      {"float32x2", VK_FORMAT_R32G32_SFLOAT}, {"float32x3", VK_FORMAT_R32G32B32_SFLOAT},
      {"float32x4", VK_FORMAT_R32G32B32A32_SFLOAT}, {"uint32", VK_FORMAT_R32_UINT},
      {"uint32x2", VK_FORMAT_R32G32_UINT}, {"uint32x3", VK_FORMAT_R32G32B32_UINT},
      {"uint32x4", VK_FORMAT_R32G32B32A32_UINT}, {"sint32", VK_FORMAT_R32_SINT}, {"sint32x2", VK_FORMAT_R32G32_SINT},
      {"sint32x3", VK_FORMAT_R32G32B32_SINT}, {"sint32x4", VK_FORMAT_R32G32B32A32_SINT},
      {"unorm10_10_10_2", VK_FORMAT_A2B10G10R10_UNORM_PACK32}, {"unorm8x4_bgra", VK_FORMAT_B8G8R8A8_UNORM},
  };
  for (size_t i = 0; i < sizeof m / sizeof *m; ++i)
    if (!strcmp(m[i].name, f)) return m[i].vk;
  return VK_FORMAT_UNDEFINED;
}

/* Graphics stages, in the order a draw records their shaders (task, mesh;
 * or vertex, tessellation, geometry; then fragment): descriptor binding bases
 * for textures and samplers, and argument bindings for the stages whose
 * arguments are in a storage buffer (task, tessellation and geometry). */
enum { KOIV__S_TASK, KOIV__S_MESH, KOIV__S_VERTEX, KOIV__S_TESC, KOIV__S_TESE, KOIV__S_GEOM, KOIV__S_FRAG,
       KOIV__NSTAGES };
static const VkShaderStageFlagBits koiv__stage_bit[KOIV__NSTAGES] = {
    VK_SHADER_STAGE_TASK_BIT_EXT, VK_SHADER_STAGE_MESH_BIT_EXT, VK_SHADER_STAGE_VERTEX_BIT,
    VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, VK_SHADER_STAGE_GEOMETRY_BIT,
    VK_SHADER_STAGE_FRAGMENT_BIT};
static const unsigned koiv__stage_base[KOIV__NSTAGES] = {80, 0, 0, 32, 48, 64, 16};
static const unsigned koiv__stage_args[KOIV__NSTAGES] = {123, 0, 0, 120, 121, 122, 0};
static const unsigned koiv__stage_kind[KOIV__NSTAGES] = {KOI__STAGE_TASK, KOI__STAGE_MESH, KOI__STAGE_VERTEX,
                                                         KOI__STAGE_TESS_CONTROL, KOI__STAGE_TESS_EVAL,
                                                         KOI__STAGE_GEOMETRY, KOI__STAGE_FRAGMENT};
static void koiv__stages(const koiv__gkey *key, const koi__kernel *ks[KOIV__NSTAGES]) {
  ks[KOIV__S_TASK] = key->ts, ks[KOIV__S_MESH] = key->ms, ks[KOIV__S_VERTEX] = key->vs, ks[KOIV__S_TESC] = key->tcs,
  ks[KOIV__S_TESE] = key->tes, ks[KOIV__S_GEOM] = key->gs, ks[KOIV__S_FRAG] = key->fs;
}

/* A graphics pipeline's layout: push descriptors for every stage's textures
 * and samplers and the middle stages' arguments, and one push-constant range
 * for the vertex and fragment shaders. */
static koi_result koiv__glayout(struct koiv__ctx *v, const koiv__gkey *key, VkDescriptorSetLayout *dsl,
                                VkPipelineLayout *layout) {
  const koi__kernel *ks[KOIV__NSTAGES];
  koiv__stages(key, ks);
  VkDescriptorSetLayoutBinding b[KOIV__NSTAGES * (KOI__MAX_HANDLES + 1)];
  unsigned n = 0, size = 0;
  for (int s = 0; s < KOIV__NSTAGES; ++s) {
    if (!ks[s]) continue;
    n = koiv__bindings(ks[s], koiv__stage_base[s], koiv__stage_bit[s], b, n);
    if (koiv__stage_args[s]) {
      VkDescriptorSetLayoutBinding x = {koiv__stage_args[s], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, koiv__stage_bit[s],
                                        NULL};
      b[n++] = x;
    } else if (ks[s]->glsl->push_size > size) {
      size = ks[s]->glsl->push_size;
    }
  }
  *dsl = VK_NULL_HANDLE;
  if (n) {
    if (!v->push_descriptors)
      return koi__fail(KOI_ERROR_UNSUPPORTED, "shader %s: texture and sampler parameters, and tessellation and "
                       "geometry shaders, need VK_KHR_push_descriptor, which the Vulkan device lacks (or doesn't "
                       "enable)", (key->vs ? key->vs : key->ms)->name);
    VkDescriptorSetLayoutCreateInfo di = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL,
                                          VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, n, b};
    KOIV__CHECK(v->f.vkCreateDescriptorSetLayout(v->dev, &di, NULL, dsl), "vkCreateDescriptorSetLayout");
  }
  VkPushConstantRange pr = {(key->ms ? VK_SHADER_STAGE_MESH_BIT_EXT : VK_SHADER_STAGE_VERTEX_BIT) |
                                (key->fs ? VK_SHADER_STAGE_FRAGMENT_BIT : 0),
                            0, (size + 3) & ~3u};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, n ? 1u : 0u, dsl, 1, &pr};
  VkResult vr = v->f.vkCreatePipelineLayout(v->dev, &li, NULL, layout);
  if (vr != VK_SUCCESS) {
    if (*dsl) v->f.vkDestroyDescriptorSetLayout(v->dev, *dsl, NULL);
    *dsl = VK_NULL_HANDLE;
    return koiv__error(vr, "vkCreatePipelineLayout");
  }
  return KOI_SUCCESS;
}

static koiv__gpipe *koiv__gpipeline(koi_context *c, const koiv__gkey *key, koi_result *r) {
  struct koiv__ctx *v = c->vk;
  for (koiv__gpipe *p = v->gpipes; p; p = p->next)
    if (!memcmp(&p->key, key, sizeof *key)) return p;
  const koi__kernel *ks[KOIV__NSTAGES];
  koiv__stages(key, ks);
  VkShaderModule mods[KOIV__NSTAGES] = {0};
  VkPipelineShaderStageCreateInfo st[KOIV__NSTAGES];
  uint32_t nst = 0;
  unsigned flags = 0;
  *r = KOI_SUCCESS;
  for (int s = 0; s < KOIV__NSTAGES && *r == KOI_SUCCESS; ++s) {
    if (!ks[s]) continue;
    unsigned f = 0;
    if (!(mods[s] = koiv__module(c, ks[s], &f, r))) break;
    flags |= f;
    VkPipelineShaderStageCreateInfo x = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
                                         koiv__stage_bit[s], mods[s], "main", NULL};
    st[nst++] = x;
  }
  koiv__gpipe *p = NULL;
  if (*r == KOI_SUCCESS && !(p = calloc(1, sizeof *p))) *r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  if (*r == KOI_SUCCESS) *r = koiv__glayout(v, key, &p->dsl, &p->layout);
  if (*r == KOI_SUCCESS) {
    VkVertexInputBindingDescription vb[16];
    VkVertexInputAttributeDescription va[32];
    uint32_t nvb = 0, nva = 0;
    for (unsigned i = 0; key->vs && i < key->vs->nparams; ++i) {
      const koi__param *q = &key->vs->params[i];
      if (q->kind != KOI__PARAM_VERTEX && q->kind != KOI__PARAM_INSTANCE) continue;
      if (nvb == 16) break;
      VkVertexInputBindingDescription b = {q->offset, q->size,
                                           q->kind == KOI__PARAM_INSTANCE ? VK_VERTEX_INPUT_RATE_INSTANCE
                                                                          : VK_VERTEX_INPUT_RATE_VERTEX};
      vb[nvb++] = b;
      for (unsigned a = 0; a < q->nattrs && nva < 32; ++a) {
        VkFormat f = koiv__vertex_format(q->attrs[a].format);
        if (!f) {
          *r = koi__fail(KOI_ERROR_UNSUPPORTED, "shader %s: vertex format %s is not supported on Vulkan", key->vs->name,
                         q->attrs[a].format);
          break;
        }
        VkVertexInputAttributeDescription x = {q->attrs[a].location, q->offset, f, q->attrs[a].offset};
        va[nva++] = x;
      }
    }
    VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, NULL, 0,
                                               nvb, vb, nva, va};
    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0,
                                                 key->topology, VK_FALSE};
    VkPipelineTessellationStateCreateInfo ts = {VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO, NULL, 0,
                                                key->patch};
    VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, NULL, 1,
                                            NULL};
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = key->cull;
    rs.frontFace = key->front;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = key->samples;
    VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    int has_depth = (koiv__aspect(key->depth) & VK_IMAGE_ASPECT_DEPTH_BIT) && key->depth != VK_FORMAT_UNDEFINED;
    ds.depthTestEnable = has_depth;
    ds.depthWriteEnable = has_depth && key->depth_write;
    ds.depthCompareOp = key->depth_compare;
    ds.stencilTestEnable = key->stencil_test;
    ds.front = key->stencil_front;
    ds.back = key->stencil_back;
    VkPipelineColorBlendStateCreateInfo cbs = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, NULL, 0,
                                               VK_FALSE, VK_LOGIC_OP_COPY, key->ncolor, key->blend, {0, 0, 0, 0}};
    VkDynamicState dyn[4] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
                             VK_DYNAMIC_STATE_BLEND_CONSTANTS};
    VkPipelineDynamicStateCreateInfo dy = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, 4, dyn};
    VkPipelineRenderingCreateInfo ri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, key->ncolor,
                                        key->color, has_depth ? key->depth : VK_FORMAT_UNDEFINED,
                                        VK_FORMAT_UNDEFINED};
    if (koiv__aspect(key->depth) & VK_IMAGE_ASPECT_STENCIL_BIT) ri.stencilAttachmentFormat = key->depth;
    VkGraphicsPipelineCreateInfo gi = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gi.pNext = &ri;
    gi.stageCount = nst;
    gi.pStages = st;
    gi.pVertexInputState = key->ms ? NULL : &vi; /* (mesh pipelines have no vertex input) */
    gi.pInputAssemblyState = key->ms ? NULL : &ia;
    if (key->tcs) gi.pTessellationState = &ts;
    gi.pViewportState = &vp;
    gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms;
    gi.pDepthStencilState = &ds;
    gi.pColorBlendState = &cbs;
    gi.pDynamicState = &dy;
    gi.layout = p->layout;
    if (*r == KOI_SUCCESS) {
      VkResult vr = v->f.vkCreateGraphicsPipelines(v->dev, v->cache, 1, &gi, NULL, &p->pipe);
      if (vr != VK_SUCCESS) *r = koiv__error(vr, "creating a graphics pipeline");
    }
  }
  for (int s = 0; s < KOIV__NSTAGES; ++s)
    if (mods[s]) v->f.vkDestroyShaderModule(v->dev, mods[s], NULL);
  if (*r != KOI_SUCCESS) {
    if (p && p->layout) v->f.vkDestroyPipelineLayout(v->dev, p->layout, NULL);
    if (p && p->dsl) v->f.vkDestroyDescriptorSetLayout(v->dev, p->dsl, NULL);
    free(p);
    return NULL;
  }
  p->key = *key;
  p->flags = flags;
  p->next = v->gpipes;
  v->gpipes = p;
  return p;
}

koi_result koiv_set_command_buffer(VkCommandBuffer command_buffer) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current_on(KOI__BK_VULKAN, "koiv_set_command_buffer", &r);
  if (!c) return r;
  struct koiv__ctx *v = c->vk;
  pthread_mutex_lock(&c->lock);
  if (command_buffer && !koiv__prog(v)) r = koiv__submit(c); /* Koi's pending work first */
  if (r == KOI_SUCCESS) {
    koiv__tls_prog.v = command_buffer ? v : NULL;
    koiv__tls_prog.cb = command_buffer;
    koiv__tls_prog.rendering = 0;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

koi_result koiv_set_rendering(const koiv_render_targets *targets) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current_on(KOI__BK_VULKAN, "koiv_set_rendering", &r);
  if (!c) return r;
  if (!targets) {
    koiv__tls_prog.rendering = 0;
    return KOI_SUCCESS;
  }
  if (!koiv__prog(c->vk))
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_set_rendering: make the command buffer current first "
                     "(koiv_set_command_buffer)");
  if (!targets->extent.width || !targets->extent.height)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_set_rendering: targets->extent is needed");
  koiv__tls_prog.rt = *targets;
  koiv__tls_prog.rendering = 1;
  return KOI_SUCCESS;
}

/* The Koi texture whose view is `view`, if any. */
static struct koiv__tex *koiv__tex_by_view(struct koiv__ctx *v, VkImageView view) {
  for (struct koiv__tex *t = v->texs; t; t = t->next)
    if (t->view == view) return t;
  return NULL;
}

/* A tessellation or geometry shader's arguments, written into a storage
 * buffer range (in the argument chunk, freed once the work recorded so far
 * finishes), with the print buffer's address if print. */
static koi_result koiv__stage_args_block(koi_context *c, koi__shader_call *s, int print, VkDescriptorBufferInfo *out) {
  struct koiv__ctx *v = c->vk;
  const koi__kernel *k = s->k;
  if (koiv__prog(v))
    return koi__fail(KOI_ERROR_UNSUPPORTED, "shader %s: tessellation and geometry shaders need Koi's own command "
                     "buffer (koiv_set_command_buffer is current)", k->name);
  size_t al = v->props.limits.minStorageBufferOffsetAlignment, n = (k->glsl->push_size + 15) & ~(size_t)15;
  if (al < 16) al = 16;
  if (!n) n = 16;
  size_t at = (v->args_used + al - 1) / al * al;
  if (!v->args.buf || at + n > v->args.size) {
    if (v->args.buf) koiv__discard(v, v->args.buf, v->args.mem, 0, 0);
    koi_result r = koiv__buffer(v, 65536, v->mt_upload, 1, &v->args);
    if (r != KOI_SUCCESS) return r;
    if (!v->args.map) return koi__fail(KOI_ERROR_INTERNAL, "Vulkan: argument memory is not host-visible");
    at = 0;
  }
  unsigned char *blk = v->args.map + at;
  memset(blk, 0, n);
  koi_result r = koiv__push(c, k, s->ptrs, s->args, blk);
  if (r != KOI_SUCCESS) return r;
  if (print) memcpy(blk + k->glsl->print_offset, &v->print.addr, 8);
  out->buffer = v->args.buf;
  out->offset = at;
  out->range = n;
  v->args_used = at + n;
  return KOI_SUCCESS;
}

static koi_result koiv__draw(koi_context *c, int mode, const void *cfg_) {
  struct koiv__ctx *v = c->vk;
  koiv_draw_config zero;
  memset(&zero, 0, sizeof zero);
  const koiv_draw_config *cfg = cfg_ ? cfg_ : &zero;
  int n = koi__tls_draw.n;
  /* The calls by stage, in the order the draw macros make them. */
  koi__shader_call *sc[KOIV__NSTAGES] = {0};
  int bad = 0;
  for (int i = 0, s = 0; i < n; ++i) {
    while (s < KOIV__NSTAGES && koi__tls_draw.call[i].k->stage != koiv__stage_kind[s]) ++s;
    if (s == KOIV__NSTAGES) bad = 1;
    else sc[s++] = &koi__tls_draw.call[i];
  }
  koi__shader_call *vs = sc[KOIV__S_VERTEX], *ms = sc[KOIV__S_MESH], *fs = sc[KOIV__S_FRAG];
  koi__shader_call *tcs = sc[KOIV__S_TESC], *tes = sc[KOIV__S_TESE];
  int mesh = koiv__tls_mesh.on;
  if (mesh ? bad || !ms || !fs || vs : bad || !vs || ms || sc[KOIV__S_TASK] || (!fs && mode != 2) || !tcs != !tes)
    return koi__fail(KOI_ERROR_INVALID_VALUE, mesh ? "koiv_draw_mesh: expected [a task shader,] a mesh shader and a "
                     "fragment shader" : "koiv_draw: expected a vertex shader, [tessellation control and evaluation "
                     "shaders,] [a geometry shader,] and a fragment shader");
  if (c->lost) return koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  if (tcs && !v->tessellation)
    return koi__fail(KOI_ERROR_UNSUPPORTED, "koiv_draw_tess: the Vulkan device has no tessellationShader feature");
  if (sc[KOIV__S_GEOM] && !v->geometry)
    return koi__fail(KOI_ERROR_UNSUPPORTED, "koiv_draw_geometry: the Vulkan device has no geometryShader feature");
  if (ms && !v->mesh_shader)
    return koi__fail(KOI_ERROR_UNSUPPORTED, "koiv_draw_mesh: the Vulkan device has no meshShader feature "
                     "(VK_EXT_mesh_shader)");
  if (sc[KOIV__S_TASK] && !v->task_shader)
    return koi__fail(KOI_ERROR_UNSUPPORTED, "koiv_draw_mesh_tasks: the Vulkan device has no taskShader feature");
  if (tcs && tes->k->wg[0] != tcs->k->wg[0])
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_draw_tess: %s makes patches of %u control points but %s takes %u",
                     tcs->k->name, tcs->k->wg[0], tes->k->name, tes->k->wg[0]);
  koiv__gkey key;
  memset(&key, 0, sizeof key);
  key.vs = vs ? vs->k : NULL;
  key.fs = fs ? fs->k : NULL;
  key.tcs = tcs ? tcs->k : NULL;
  key.tes = tes ? tes->k : NULL;
  key.gs = sc[KOIV__S_GEOM] ? sc[KOIV__S_GEOM]->k : NULL;
  key.ts = sc[KOIV__S_TASK] ? sc[KOIV__S_TASK]->k : NULL;
  key.ms = ms ? ms->k : NULL;
  koi__shader_call *ps = vs ? vs : ms; /* the stage with push constants, with the fragment shader */
  if (key.tcs) key.patch = cfg->patch_control_points ? cfg->patch_control_points : key.tcs->wg[0];
  key.samples = VK_SAMPLE_COUNT_1_BIT;
  VkExtent2D ext = cfg->extent;
  int own = cfg->color[0].view || cfg->depth.view; /* else the program's rendering */
  if (own) {
    for (unsigned i = 0; i < KOIV_MAX_COLOR_ATTACHMENTS && cfg->color[i].view; ++i) {
      const koiv_color_attachment *a = &cfg->color[i];
      struct koiv__tex *t = koiv__tex_by_view(v, a->view);
      key.color[i] = a->format ? a->format : t ? t->format : VK_FORMAT_UNDEFINED;
      if (!key.color[i])
        return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_draw: color target %u needs its format (not a koiv_texture's "
                         "view)", i);
      key.samples = a->samples ? a->samples : t ? t->samples : VK_SAMPLE_COUNT_1_BIT;
      if (!ext.width && t) ext.width = t->width, ext.height = t->height;
      key.ncolor = i + 1;
    }
    if (cfg->depth.view) {
      struct koiv__tex *t = koiv__tex_by_view(v, cfg->depth.view);
      key.depth = cfg->depth.format ? cfg->depth.format : t ? t->format : VK_FORMAT_UNDEFINED;
      if (!key.depth || koiv__aspect(key.depth) == VK_IMAGE_ASPECT_COLOR_BIT)
        return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_draw: the depth target needs a depth or stencil format");
      if (!key.ncolor) key.samples = t ? t->samples : VK_SAMPLE_COUNT_1_BIT;
      if (!ext.width && t) ext.width = t->width, ext.height = t->height;
    }
    if (!ext.width || !ext.height)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_draw: .extent is needed for targets that aren't koiv_texture "
                       "views");
  } else {
    if (!koiv__prog(v) || !koiv__tls_prog.rendering)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_draw: the config names no targets (.color, .depth) and the "
                       "program's rendering isn't set (koiv_set_rendering)");
    const koiv_render_targets *rt = &koiv__tls_prog.rt;
    for (unsigned i = 0; i < KOIV_MAX_COLOR_ATTACHMENTS && rt->color[i]; ++i) key.color[key.ncolor++] = rt->color[i];
    key.depth = rt->depth;
    key.samples = rt->samples ? rt->samples : VK_SAMPLE_COUNT_1_BIT;
    if (!ext.width) ext = rt->extent;
  }
  for (unsigned i = 0; i < key.ncolor; ++i) {
    if (own && cfg->color[i].blend) key.blend[i] = *cfg->color[i].blend;
    else key.blend[i].colorWriteMask = 0xf;
  }
  if (key.depth) {
    key.depth_compare = cfg->depth.compare ? cfg->depth.compare : VK_COMPARE_OP_LESS;
    key.depth_write = !cfg->depth.read_only;
  }
  if (cfg->stencil_test) {
    if (!(koiv__aspect(key.depth) & VK_IMAGE_ASPECT_STENCIL_BIT))
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_draw: stencil_test needs a target with a stencil aspect");
    key.stencil_test = 1;
    key.stencil_front = cfg->stencil_front;
    key.stencil_back = cfg->stencil_back;
    key.stencil_front.reference = key.stencil_back.reference = 0;
  }
  if (fs && fs->k->ntargets > key.ncolor)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_draw: shader %s writes %u color targets but there are %u",
                     fs->k->name, fs->k->ntargets, key.ncolor);
  for (uint32_t i = fs ? fs->k->ntargets : 0; i < key.ncolor; ++i) /* targets the shader doesn't write: kept */
    memset(&key.blend[i], 0, sizeof key.blend[i]);
  key.topology = key.tcs ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST
                 : cfg->topology == KOIV_TOPOLOGY_POINT_LIST ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                 : cfg->topology ? cfg->topology : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; /* 0 is a point list */
  key.cull = cfg->cull_mode;
  key.front = cfg->front_face;
  koi_result r = KOI_SUCCESS;
  koiv__gpipe *p = koiv__gpipeline(c, &key, &r);
  if (!p || mode == 1) return r;
  unsigned char pc[256] = {0};
  if ((r = koiv__push_args(c, ps->k, ps->ptrs, ps->args, pc)) != KOI_SUCCESS) return r;
  if (fs && (r = koiv__push_args(c, fs->k, fs->ptrs, fs->args, pc)) != KOI_SUCCESS) return r;
  VkWriteDescriptorSet wr[KOIV__NSTAGES * (KOI__MAX_HANDLES + 1)];
  VkDescriptorImageInfo ii[KOIV__NSTAGES * KOI__MAX_HANDLES];
  VkDescriptorBufferInfo bi[KOIV__NSTAGES];
  unsigned nw = 0, nii = 0;
  if (p->flags & KOI__PRINT) {
    if ((r = koiv__print_buffer(c)) != KOI_SUCCESS) return r;
    memcpy(pc + ps->k->glsl->print_offset, &v->print.addr, 8);
    if (fs) memcpy(pc + fs->k->glsl->print_offset, &v->print.addr, 8);
    c->print_dirty = 1;
  }
  for (int s = 0; s < KOIV__NSTAGES; ++s) {
    if (!sc[s]) continue;
    if (p->dsl) {
      unsigned m = 0;
      if ((r = koiv__handle_writes(sc[s]->k, sc[s]->handles, koiv__stage_base[s], wr + nw, ii + nii, &m)) !=
          KOI_SUCCESS)
        return r;
      nw += m;
      nii += m;
    }
    if (koiv__stage_args[s]) { /* a middle stage's arguments: a storage buffer */
      if ((r = koiv__stage_args_block(c, sc[s], (p->flags & KOI__PRINT) != 0, &bi[s])) != KOI_SUCCESS) return r;
      VkWriteDescriptorSet x = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, VK_NULL_HANDLE, koiv__stage_args[s], 0,
                                1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[s], NULL};
      wr[nw++] = x;
    }
  }
  VkBuffer vbuf[16] = {0};
  VkDeviceSize voff[16] = {0};
  uint32_t nvb = 0;
  unsigned np = 0;
  for (unsigned i = 0; vs && i < vs->k->nparams; ++i) {
    const koi__param *q = &vs->k->params[i];
    if (q->kind == KOI__PARAM_BUFFER) ++np;
    if (q->kind != KOI__PARAM_VERTEX && q->kind != KOI__PARAM_INSTANCE) continue;
    void *ptr = vs->ptrs[np++];
    size_t off;
    koiv__buf *a = ptr ? koiv__lookup(v, ptr, &off) : NULL;
    if (!a) return koi__fail(KOI_ERROR_INVALID_VALUE, "shader %s: vertex attribute argument %s is not a device pointer",
                             vs->k->name, q->name);
    if (q->offset < 16) {
      vbuf[q->offset] = a->buf;
      voff[q->offset] = off;
      if (q->offset + 1 > nvb) nvb = q->offset + 1;
    }
  }
  if (ms && (cfg->indices || cfg->indirect))
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_draw_mesh: mesh draws take no indices or indirect records");
  koiv__buf *ib = NULL;
  size_t ioff = 0;
  if (cfg->indices && !(ib = koiv__lookup(v, (void *)cfg->indices, &ioff)))
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_draw: indices is not a device pointer");
  koiv__buf *indb = NULL;
  size_t indoff = 0;
  if (cfg->indirect) {
    if (!(indb = koiv__lookup(v, (void *)cfg->indirect, &indoff)))
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_draw: indirect is not a device pointer");
    if (indoff % 4) return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_draw: indirect is not 4-byte aligned");
    uint32_t nd = cfg->draw_count ? cfg->draw_count : 1;
    if (nd > 1 && !v->multi_draw_indirect)
      return koi__fail(KOI_ERROR_UNSUPPORTED, "koiv_draw: the device has no multiDrawIndirect (draw_count %u)", nd);
    size_t rec = ib ? sizeof(VkDrawIndexedIndirectCommand) : sizeof(VkDrawIndirectCommand);
    if (indoff + nd * rec > indb->size)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koiv_draw: indirect holds fewer than %u records", nd);
  }
  VkCommandBuffer cb;
  if ((r = koiv__cmd(v, &cb)) != KOI_SUCCESS) return r;
  if (own) {
    VkRenderingAttachmentInfo ca[KOIV_MAX_COLOR_ATTACHMENTS], da, sa;
    for (uint32_t i = 0; i < key.ncolor; ++i) {
      const koiv_color_attachment *a = &cfg->color[i];
      VkRenderingAttachmentInfo x = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
      x.imageView = a->view;
      x.imageLayout = a->layout ? a->layout : VK_IMAGE_LAYOUT_GENERAL;
      if (a->resolve_view) {
        x.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        x.resolveImageView = a->resolve_view;
        x.resolveImageLayout = a->resolve_layout ? a->resolve_layout : VK_IMAGE_LAYOUT_GENERAL;
      }
      x.loadOp = a->load_op;
      x.storeOp = a->store_op;
      x.clearValue = a->clear_value;
      ca[i] = x;
    }
    VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea.extent = ext;
    ri.layerCount = 1;
    ri.colorAttachmentCount = key.ncolor;
    ri.pColorAttachments = ca;
    if (cfg->depth.view) {
      VkRenderingAttachmentInfo x = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
      x.imageView = cfg->depth.view;
      x.imageLayout = cfg->depth.layout ? cfg->depth.layout : VK_IMAGE_LAYOUT_GENERAL;
      x.loadOp = cfg->depth.load_op;
      x.storeOp = cfg->depth.store_op;
      x.clearValue = cfg->depth.clear_value;
      da = x;
      if (koiv__aspect(key.depth) & VK_IMAGE_ASPECT_DEPTH_BIT) ri.pDepthAttachment = &da;
      if (koiv__aspect(key.depth) & VK_IMAGE_ASPECT_STENCIL_BIT) {
        sa = x;
        sa.loadOp = cfg->depth.stencil_load_op;
        sa.storeOp = cfg->depth.stencil_store_op;
        ri.pStencilAttachment = &sa;
      }
    }
    v->f.vkCmdBeginRendering(cb, &ri);
  }
  /* y up in clip space, as WebGPU: a viewport of negative height */
  VkViewport vpt = cfg->viewport;
  if (vpt.width == 0.0f) {
    vpt.x = 0.0f;
    vpt.y = 0.0f;
    vpt.width = (float)ext.width;
    vpt.height = (float)ext.height;
    vpt.minDepth = 0.0f;
    vpt.maxDepth = 1.0f;
  }
  vpt.y += vpt.height;
  vpt.height = -vpt.height;
  v->f.vkCmdSetViewport(cb, 0, 1, &vpt);
  VkRect2D scis = cfg->scissor;
  if (!scis.extent.width) {
    scis.offset.x = scis.offset.y = 0;
    scis.extent = ext;
  }
  v->f.vkCmdSetScissor(cb, 0, 1, &scis);
  v->f.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p->pipe);
  v->f.vkCmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_AND_BACK, cfg->stencil_reference);
  v->f.vkCmdSetBlendConstants(cb, cfg->blend_constant);
  if (nw) v->vkCmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p->layout, 0, nw, wr);
  unsigned psize = ps->k->glsl->push_size;
  if (fs && fs->k->glsl->push_size > psize) psize = fs->k->glsl->push_size;
  v->f.vkCmdPushConstants(cb, p->layout,
                          (ms ? VK_SHADER_STAGE_MESH_BIT_EXT : VK_SHADER_STAGE_VERTEX_BIT) |
                              (fs ? VK_SHADER_STAGE_FRAGMENT_BIT : 0),
                          0, (psize + 3) & ~3u, pc);
  for (uint32_t i = 0; i < nvb; ++i)
    if (vbuf[i]) v->f.vkCmdBindVertexBuffers(cb, i, 1, &vbuf[i], &voff[i]);
  uint32_t inst = cfg->instance_count ? cfg->instance_count : 1;
  uint32_t nd = cfg->draw_count ? cfg->draw_count : 1;
  if (ib) v->f.vkCmdBindIndexBuffer(cb, ib->buf, ioff, cfg->index_type);
  if (ms)
    v->vkCmdDrawMeshTasksEXT(cb, koiv__tls_mesh.groups.x, koiv__tls_mesh.groups.y, koiv__tls_mesh.groups.z);
  else if (indb && ib)
    v->f.vkCmdDrawIndexedIndirect(cb, indb->buf, indoff, nd, sizeof(VkDrawIndexedIndirectCommand));
  else if (indb)
    v->f.vkCmdDrawIndirect(cb, indb->buf, indoff, nd, sizeof(VkDrawIndirectCommand));
  else if (ib)
    v->f.vkCmdDrawIndexed(cb, cfg->index_count, inst, 0, cfg->base_vertex, cfg->first_instance);
  else
    v->f.vkCmdDraw(cb, cfg->vertex_count, inst, cfg->first_vertex, cfg->first_instance);
  if (own) v->f.vkCmdEndRendering(cb);
  if (c->submit_commands && v->ncmds >= c->submit_commands) r = koiv__submit(c);
  return r;
}

#endif /* KOI_VULKAN */

#ifdef KOI_METAL
/* ================================================================
 * The Metal backend (macOS, Apple silicon). Objective-C, without ARC:
 * objects are retained and released by hand.
 *
 * Device pointers are the buffers' GPU addresses (MTLBuffer.gpuAddress,
 * Metal 3), as on Vulkan: kernels take them in their argument struct and
 * dereference them directly. Every allocation is MTLStorageModeShared, so
 * the host reaches it through `contents` once the GPU is done with it.
 * Commands go into one command buffer, with one compute encoder open at a
 * time; each compute encoder declares every allocation (useResources), so
 * the kernels can reach any of them (I24.1). Each kernel is its own MSL
 * library, compiled at run time with newLibraryWithSource. */

typedef struct koim__buf {
  id<MTLBuffer> buf;
  uint64_t addr;
  size_t size;
  unsigned char *map;
  int acquired;
  size_t reserved; /* host address range reserved at addr (bytes), or 0 */
} koim__buf;

typedef struct koim__pipe {
  const koi__kernel *k;
  id<MTLFunction> fn;               /* koi_main */
  id<MTLComputePipelineState> pso; /* kernels */
  unsigned flags;
  struct koim__pipe *next;
} koim__pipe;

struct koim__ctx {
  id<MTLDevice> dev;
  id<MTLCommandQueue> queue;
  int owns_queue;
  koim__buf *allocs; /* sorted by address */
  size_t nallocs, cap_allocs;
  id<MTLCommandBuffer> cb;            /* being recorded, or nil */
  id<MTLComputeCommandEncoder> enc;   /* open in enc_cb (cb or the program's), or nil */
  id<MTLCommandBuffer> enc_cb;
  id<MTLCommandBuffer> last;          /* the last one committed */
  uint64_t ncmds;
  koim__buf print;
  koim__pipe *pipes;
  struct koim__rpipe *rpipes;         /* render pipelines */
  struct koim__ds *dss;               /* depth-stencil states */
  uint64_t alloc_gen;                 /* changes when an allocation is made or freed */
  int apple_family; /* the highest MTLGPUFamilyAppleN the device supports */
  int msl32;        /* MSL 3.2 (atomic_thread_fence) */
};

static koi_result koim__nserror(NSError *e, const char *what) {
  return koi__fail(KOI_ERROR_INTERNAL, "Metal: %s failed: %s", what,
                   e ? [[e localizedDescription] UTF8String] : "unknown error");
}

static koim__buf *koim__lookup(struct koim__ctx *m, const void *p, size_t *offset) {
  uint64_t a = (uint64_t)(uintptr_t)p;
  size_t lo = 0, hi = m->nallocs;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (m->allocs[mid].addr <= a) lo = mid + 1;
    else hi = mid;
  }
  if (!lo) return NULL;
  koim__buf *x = &m->allocs[lo - 1];
  if (a - x->addr > x->size) return NULL;
  if (offset) *offset = (size_t)(a - x->addr);
  return x;
}

/* ---- commands (caller holds the lock) */

static koi_result koim__check_cb(koi_context *c, id<MTLCommandBuffer> cb) {
  if (!cb || [cb status] != MTLCommandBufferStatusError) return KOI_SUCCESS;
  NSError *e = [cb error];
  const char *msg = e ? [[e localizedDescription] UTF8String] : "unknown error";
  long code = e ? (long)[e code] : 0;
  if (code == MTLCommandBufferErrorPageFault || code == MTLCommandBufferErrorTimeout ||
      code == MTLCommandBufferErrorDeviceRemoved || code == MTLCommandBufferErrorAccessRevoked) {
    c->lost = 1;
    snprintf(c->sticky_msg, sizeof c->sticky_msg, "Metal: %s", msg);
    return koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  }
  return koi__fail(KOI_ERROR_INTERNAL, "Metal command buffer failed: %s", msg);
}

static void koim__end_encoder(struct koim__ctx *m) {
  if (!m->enc) return;
  [m->enc endEncoding];
  [m->enc release];
  m->enc = nil;
}

/* The program's command buffer and render encoder on this thread
 * (koim_set_command_buffer, koim_set_render_encoder). */
static _Thread_local struct {
  struct koim__ctx *m;
  id<MTLCommandBuffer> cb;
  struct koim__ctx *rm;
  id<MTLRenderCommandEncoder> renc;
  koim_render_targets rt;
  uint64_t gen; /* m->alloc_gen when renc last declared the allocations */
} koim__tls_prog;
static int koim__prog(struct koim__ctx *m) { return koim__tls_prog.cb && koim__tls_prog.m == m; }
/* The GPU has no work of Koi's that host access must wait for. */
static int koim__quiet(koi_context *c) { return !c->mt->cb && !c->busy && !koim__prog(c->mt); }

static id<MTLCommandBuffer> koim__cb(struct koim__ctx *m) {
  if (koim__prog(m)) return koim__tls_prog.cb;
  if (!m->cb) {
    m->cb = [[m->queue commandBufferWithUnretainedReferences] retain];
    m->ncmds = 0;
  }
  return m->cb;
}

/* The compute encoder to record a dispatch into. */
static id<MTLComputeCommandEncoder> koim__enc(struct koim__ctx *m) {
  id<MTLCommandBuffer> cb = koim__cb(m);
  if (m->enc && m->enc_cb != cb) koim__end_encoder(m);
  if (m->enc) return m->enc;
  m->enc = [[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial] retain];
  m->enc_cb = cb;
  if (m->nallocs || m->print.buf) {
    id<MTLResource> *rs = malloc((m->nallocs + 1) * sizeof *rs);
    if (rs) {
      size_t n = 0;
      for (size_t i = 0; i < m->nallocs; ++i) rs[n++] = m->allocs[i].buf;
      if (m->print.buf) rs[n++] = m->print.buf;
      [m->enc useResources:rs count:n usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      free(rs);
    }
  }
  return m->enc;
}

static id<MTLBlitCommandEncoder> koim__blit(struct koim__ctx *m) {
  koim__end_encoder(m);
  return [koim__cb(m) blitCommandEncoder];
}

static koi_result koim__submit(koi_context *c) {
  struct koim__ctx *m = c->mt;
  koim__end_encoder(m);
  if (!m->cb) return KOI_SUCCESS;
  [m->cb commit];
  if (m->last) [m->last release];
  m->last = m->cb;
  m->cb = nil;
  c->busy = 1;
  return KOI_SUCCESS;
}

/* Submits and waits for all work. */
static koi_result koim__idle(koi_context *c) {
  struct koim__ctx *m = c->mt;
  if (koim__prog(m))
    return koi__fail(KOI_ERROR_INVALID_VALUE, "this call waits for finished work, but the program's command buffer "
                     "is current (koim_set_command_buffer)");
  koi_result r = koim__submit(c);
  if (r != KOI_SUCCESS) return r;
  if (m->last) {
    [m->last waitUntilCompleted];
    r = koim__check_cb(c, m->last);
    [m->last release];
    m->last = nil;
  }
  c->busy = 0;
  return r;
}

/* ---- memory */

static koi_result koim__buffer(struct koim__ctx *m, size_t size, koim__buf *b) {
  memset(b, 0, sizeof *b);
  id<MTLBuffer> buf = [m->dev newBufferWithLength:(size ? size : 4)
                                          options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked];
  if (!buf) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "Metal: out of device memory (%zu bytes)", size);
  b->buf = buf;
  b->addr = [buf gpuAddress];
  b->size = size;
  b->map = [buf contents];
  return KOI_SUCCESS;
}

static koi_result koim__malloc(koi_context *c, void **dptr, size_t size) {
  struct koim__ctx *m = c->mt;
  if (size > [m->dev maxBufferLength])
    return koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "koi_malloc: %zu bytes is more than a Metal buffer holds (%llu)", size,
                     (unsigned long long)[m->dev maxBufferLength]);
  pthread_mutex_lock(&c->lock);
  koi_result r = KOI_SUCCESS;
  if (m->nallocs == m->cap_allocs) {
    size_t n = m->cap_allocs ? 2 * m->cap_allocs : 64;
    koim__buf *p = realloc(m->allocs, n * sizeof *p);
    if (!p) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    else m->allocs = p, m->cap_allocs = n;
  }
  koim__buf b;
  if (r == KOI_SUCCESS) r = koim__buffer(m, size, &b);
  if (r != KOI_SUCCESS) {
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  /* Reserve the range in the host's address space where it is free, so no
   * host pointer can equal a device pointer. */
  size_t pg = (size_t)sysconf(_SC_PAGESIZE);
  if (b.addr % pg == 0) {
    size_t len = (b.size + 4 + pg - 1) / pg * pg;
    void *x = mmap((void *)(uintptr_t)b.addr, len, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (x == (void *)(uintptr_t)b.addr) b.reserved = len;
    else if (x != MAP_FAILED) munmap(x, len);
  }
  size_t lo = 0, hi = m->nallocs;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (m->allocs[mid].addr < b.addr) lo = mid + 1;
    else hi = mid;
  }
  memmove(m->allocs + lo + 1, m->allocs + lo, (m->nallocs - lo) * sizeof *m->allocs);
  m->allocs[lo] = b;
  m->nallocs++;
  m->alloc_gen++;
  if (m->enc) [m->enc useResource:b.buf usage:MTLResourceUsageRead | MTLResourceUsageWrite];
  pthread_mutex_unlock(&c->lock);
  *dptr = (void *)(uintptr_t)b.addr;
  return KOI_SUCCESS;
}

static koi_result koim__free(koi_context *c, void *dptr) {
  struct koim__ctx *m = c->mt;
  pthread_mutex_lock(&c->lock);
  size_t off;
  koim__buf *a = koim__lookup(m, dptr, &off);
  koi_result r = KOI_SUCCESS;
  if (!a || off) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_free: %p is not the start of a device allocation", dptr);
  else {
    /* Work recorded or running may still use it: Metal keeps a buffer alive
     * while a committed command buffer references it, but this one is
     * unretained, so wait if anything is pending. */
    if ((m->cb || c->busy) && !koim__prog(m)) r = koim__idle(c);
    if (a->reserved) munmap((void *)(uintptr_t)a->addr, a->reserved);
    m->alloc_gen++;
    [a->buf release];
    size_t i = (size_t)(a - m->allocs);
    memmove(a, a + 1, (m->nallocs - i - 1) * sizeof *a);
    m->nallocs--;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* Writes n bytes at offset off of a, after the work recorded so far: in
 * place when the GPU is idle, else staged and copied in order. */
static koi_result koim__write(koi_context *c, koim__buf *a, size_t off, const void *src, size_t n) {
  struct koim__ctx *m = c->mt;
  if (koim__quiet(c)) {
    memcpy(a->map + off, src, n);
    return KOI_SUCCESS;
  }
  if (m->last && !m->cb && !koim__prog(m) && [m->last status] >= MTLCommandBufferStatusCompleted) {
    koi_result r = koim__check_cb(c, m->last);
    [m->last release];
    m->last = nil;
    c->busy = 0;
    if (r != KOI_SUCCESS) return r;
    memcpy(a->map + off, src, n);
    return KOI_SUCCESS;
  }
  id<MTLBuffer> s = [m->dev newBufferWithBytes:src length:n options:MTLResourceStorageModeShared];
  if (!s) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "Metal: out of memory for a %zu-byte upload", n);
  id<MTLBlitCommandEncoder> b = koim__blit(m);
  [b copyFromBuffer:s sourceOffset:0 toBuffer:a->buf destinationOffset:off size:n];
  [b endEncoding];
  /* (the command buffer doesn't retain s: release it once it completes) */
  [koim__cb(m) addCompletedHandler:^(id<MTLCommandBuffer> cb) {
    (void)cb;
    [s release];
  }];
  m->ncmds++;
  return KOI_SUCCESS;
}

static koi_result koim__print_drain(koi_context *c);

static koi_result koim__memcpy(koi_context *c, void *dst, const void *src, size_t n) {
  struct koim__ctx *m = c->mt;
  pthread_mutex_lock(&c->lock);
  size_t doff = 0, soff = 0;
  koim__buf *da = koim__lookup(m, dst, &doff), *sa = koim__lookup(m, src, &soff);
  koi_result r = KOI_SUCCESS;
  if (c->lost && (da || sa)) r = koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if (da && (r = koi__check_range_v(da->size, doff, n, "koi_memcpy (destination)")) != KOI_SUCCESS) {
  } else if (sa && (r = koi__check_range_v(sa->size, soff, n, "koi_memcpy (source)")) != KOI_SUCCESS) {
  } else if (!da && !sa)
    memmove(dst, src, n);
  else if (da && !sa)
    r = koim__write(c, da, doff, src, n);
  else if (!da && sa) {
    if ((r = koim__idle(c)) == KOI_SUCCESS) memcpy(dst, sa->map + soff, n);
    koi_result pr = koim__print_drain(c);
    if (r == KOI_SUCCESS) r = pr;
  } else if (n) {
    id<MTLBlitCommandEncoder> b = koim__blit(m);
    [b copyFromBuffer:sa->buf sourceOffset:soff toBuffer:da->buf destinationOffset:doff size:n];
    [b endEncoding];
    m->ncmds++;
  }
  pthread_mutex_unlock(&c->lock);
  if (r == KOI_SUCCESS && c->submit_commands && m->ncmds >= c->submit_commands) {
    pthread_mutex_lock(&c->lock);
    r = koim__submit(c);
    pthread_mutex_unlock(&c->lock);
  }
  return r;
}

static koi_result koim__memset(koi_context *c, void *dptr, int value, size_t n) {
  struct koim__ctx *m = c->mt;
  pthread_mutex_lock(&c->lock);
  size_t off;
  koim__buf *a = koim__lookup(m, dptr, &off);
  koi_result r = KOI_SUCCESS;
  if (!a) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_memset: %p is not a device pointer", dptr);
  else if (c->lost) r = koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if ((r = koi__check_range_v(a->size, off, n, "koi_memset")) != KOI_SUCCESS) {
  } else if (koim__quiet(c)) {
    memset(a->map + off, value, n);
  } else if (n) {
    id<MTLBlitCommandEncoder> b = koim__blit(m);
    [b fillBuffer:a->buf range:NSMakeRange(off, n) value:(uint8_t)value];
    [b endEncoding];
    m->ncmds++;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* Allocations are shared memory: koi_host_acquire returns the memory itself. */
static koi_result koim__host_acquire(koi_context *c, const void *src, size_t len, void *buf, size_t buf_len,
                                     void **out, size_t *required, unsigned flags) {
  struct koim__ctx *m = c->mt;
  (void)buf, (void)buf_len, (void)flags;
  if (required) *required = 0;
  pthread_mutex_lock(&c->lock);
  size_t off;
  koim__buf *a = koim__lookup(m, src, &off);
  koi_result r = KOI_SUCCESS;
  if (!a) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_host_acquire: %p is not a device pointer", src);
  else if ((r = koi__check_range_v(a->size, off, len, "koi_host_acquire")) != KOI_SUCCESS) {
  } else if (c->lost) r = koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if ((r = koim__idle(c)) == KOI_SUCCESS) {
    a->acquired++;
    *out = a->map + off;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

static koi_result koim__host_release(koi_context *c, void *src, const void *out, size_t len, unsigned flags) {
  struct koim__ctx *m = c->mt;
  pthread_mutex_lock(&c->lock);
  size_t off;
  koim__buf *a = koim__lookup(m, src, &off);
  koi_result r = KOI_SUCCESS;
  if (!a) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_host_release: %p is not a device pointer", src);
  else if ((r = koi__check_range_v(a->size, off, len, "koi_host_release")) != KOI_SUCCESS) {
  } else if (!a->acquired) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_host_release: %p is not acquired", src);
  else {
    a->acquired--;
    if (out != a->map + off && (flags & KOI_HOST_WRITE)) {
      if (!out) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_host_release: out is NULL");
      else r = koim__write(c, a, off, out, len);
    }
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

static int koim__alloc_info(koi_context *c, const void *p, size_t *off, size_t *size) {
  koim__buf *a = koim__lookup(c->mt, p, off);
  if (a) *size = a->size;
  return a != NULL;
}

static koi_result koim__arena_reset(koi_context *c, const void *state) {
  /* The start word (state[2]) over the next-free word (state[0]), in order
   * with the work before it: a blit copy within the buffer. */
  struct koim__ctx *m = c->mt;
  pthread_mutex_lock(&c->lock);
  size_t off;
  koim__buf *s = koim__lookup(m, state, &off);
  koi_result r = KOI_SUCCESS;
  if (!s) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koi_arena_allocator_reset: the allocator's state was freed");
  else if (koim__quiet(c)) {
    memcpy(s->map + off, s->map + off + 8, 4);
  } else {
    id<MTLBlitCommandEncoder> b = koim__blit(m);
    [b copyFromBuffer:s->buf sourceOffset:off + 8 toBuffer:s->buf destinationOffset:off size:4];
    [b endEncoding];
    m->ncmds++;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* ---- printf */

static koi_result koim__print_buffer(koi_context *c) {
  struct koim__ctx *m = c->mt;
  if (m->print.buf) return KOI_SUCCESS;
  if (!c->print_size) c->print_size = KOI__PRINT_DEFAULT;
  koi_result r = koim__buffer(m, c->print_size, &m->print);
  if (r != KOI_SUCCESS) return r;
  uint32_t h[4] = {0, 0, (uint32_t)(c->print_size / 4) - 4, 0};
  memcpy(m->print.map, h, sizeof h);
  m->alloc_gen++;
  if (m->enc) [m->enc useResource:m->print.buf usage:MTLResourceUsageRead | MTLResourceUsageWrite];
  return KOI_SUCCESS;
}

static void koim__free_print(struct koim__ctx *m) {
  if (!m->print.buf) return;
  [m->print.buf release];
  memset(&m->print, 0, sizeof m->print);
}

/* Prints the records written so far (caller holds the lock). */
static koi_result koim__print_drain(koi_context *c) {
  struct koim__ctx *m = c->mt;
  koi_result r = KOI_SUCCESS;
  if (m->print.buf && c->print_dirty && !c->lost) {
    if ((r = koim__idle(c)) != KOI_SUCCESS) return r;
    c->print_dirty = 0;
    uint32_t h[4];
    memcpy(h, m->print.map, sizeof h);
    size_t cap = (size_t)(c->print_size / 4) - 4, used = h[0] < cap ? h[0] : cap;
    const uint32_t *w = (const uint32_t *)(m->print.map + 16);
    for (size_t i = 0; i < used;) {
      const koi__fmt *f = koi__find_fmt(w[i]);
      if (!f) {
        fprintf(KOI__ERR, "koi: unknown printf record %08x; the rest of the printf output is lost\n", w[i]);
        break;
      }
      size_t n = koi__record_words(f);
      if (i + 1 + n > used) break;
      if (f->kind == KOI__FMT_ASSERT) koi__assert_record(c, f, w + i + 1);
      else koi__print_record(KOI__OUT, f->text, w + i + 1, n);
      i += 1 + n;
    }
    fflush(KOI__OUT);
    if (h[1])
      fprintf(KOI__ERR, "koi: %u printf record%s dropped: the printf buffer (%llu bytes) is full; see "
                        "koi_set_printf_buffer_size\n",
              h[1], h[1] == 1 ? " was" : "s were", (unsigned long long)c->print_size);
    memset(m->print.map, 0, 8);
  }
  if (r == KOI_SUCCESS && c->assert_failed) r = koi__fail(KOI_ERROR_DEVICE_ASSERT, "%s", c->assert_msg);
  return r;
}

static koi_result koim__set_print_size(koi_context *c, size_t bytes) {
  pthread_mutex_lock(&c->lock);
  koi_result r = koim__idle(c);
  if (r == KOI_SUCCESS) r = koim__print_drain(c);
  if (c->mt->print.buf) koim__free_print(c->mt);
  c->print_size = bytes & ~(size_t)3;
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* ---- kernels */

/* Helpers the MSL emitter's output uses (device/msl.cpp). */
static const char koim__prelude[] =
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "#define KOI_INF as_type<float>(0x7f800000u)\n"
    "#define KOI_NAN as_type<float>(0x7fc00000u)\n"
    "template <class T, class U> device T *koi_pcast(device U *p) { return (device T *)p; }\n"
    "template <class T, class U> constant T *koi_pcast(constant U *p) { return (constant T *)p; }\n"
    "template <class T, class U> thread T *koi_pcast(thread U *p) { return (thread T *)p; }\n"
    "template <class T, class U> threadgroup T *koi_pcast(threadgroup U *p) { return (threadgroup T *)p; }\n"
    "template <class U> ulong koi_paddr(device U *p) { return reinterpret_cast<ulong>(p); }\n"
    "template <class U> ulong koi_paddr(constant U *p) { return reinterpret_cast<ulong>(p); }\n"
    "template <class U> ulong koi_paddr(thread U *p) { return 0ul; }\n"
    "template <class U> ulong koi_paddr(threadgroup U *p) { return 0ul; }\n"
    "inline ulong koi_paddr(ulong p) { return p; }\n"
    /* atomics on plain memory (relaxed) */
    "template <class T> device atomic<T> *koi_at(device T *p) { return (device atomic<T> *)p; }\n"
    "template <class T> threadgroup atomic<T> *koi_at(threadgroup T *p) { return (threadgroup atomic<T> *)p; }\n"
    "#define KOI_RLX memory_order_relaxed\n"
    "template <class P> auto koi_atomic_load(P p) { return atomic_load_explicit(koi_at(p), KOI_RLX); }\n"
    "template <class P, class T> void koi_atomic_store(P p, T v) { atomic_store_explicit(koi_at(p), v, KOI_RLX); }\n"
    "template <class P, class T> T koi_atomic_exchange(P p, T v) { return atomic_exchange_explicit(koi_at(p), v, KOI_RLX); }\n"
    "template <class P, class T> T koi_atomic_add(P p, T v) { return atomic_fetch_add_explicit(koi_at(p), v, KOI_RLX); }\n"
    "template <class P, class T> T koi_atomic_sub(P p, T v) { return atomic_fetch_sub_explicit(koi_at(p), v, KOI_RLX); }\n"
    "template <class P, class T> T koi_atomic_and(P p, T v) { return atomic_fetch_and_explicit(koi_at(p), v, KOI_RLX); }\n"
    "template <class P, class T> T koi_atomic_or(P p, T v) { return atomic_fetch_or_explicit(koi_at(p), v, KOI_RLX); }\n"
    "template <class P, class T> T koi_atomic_xor(P p, T v) { return atomic_fetch_xor_explicit(koi_at(p), v, KOI_RLX); }\n"
    "template <class P, class T> T koi_atomic_min(P p, T v) { return atomic_fetch_min_explicit(koi_at(p), v, KOI_RLX); }\n"
    "template <class P, class T> T koi_atomic_max(P p, T v) { return atomic_fetch_max_explicit(koi_at(p), v, KOI_RLX); }\n"
    "template <class P, class E, class T> bool koi_atomic_cas(P p, E e, T d) {\n"
    "  T x = *e, want = x;\n"
    "  bool ok;\n"
    "  do ok = atomic_compare_exchange_weak_explicit(koi_at(p), &x, d, KOI_RLX, KOI_RLX);\n"
    "  while (!ok && x == want);\n"
    "  if (!ok) *e = x;\n"
    "  return ok;\n"
    "}\n"
    /* 64-bit: min and max are atomic (Apple8 and later); loads and stores are plain */
    "inline ulong koi_atomic_load(device ulong *p) { return *(device volatile ulong *)p; }\n"
    "inline long koi_atomic_load(device long *p) { return *(device volatile long *)p; }\n"
    "inline void koi_atomic_store(device ulong *p, ulong v) { *(device volatile ulong *)p = v; }\n"
    "inline void koi_atomic_store(device long *p, long v) { *(device volatile long *)p = v; }\n"
    "inline ulong koi_atomic_min(device ulong *p, ulong v) { atomic_min_explicit((device atomic_ulong *)p, v, KOI_RLX); return 0ul; }\n"
    "inline ulong koi_atomic_max(device ulong *p, ulong v) { atomic_max_explicit((device atomic_ulong *)p, v, KOI_RLX); return 0ul; }\n"
    /* 8- and 16-bit: compare-and-swap on the word holding them. op: 0 add,
     * 1 sub, 2 and, 3 or, 4 xor, 5 exchange, 6 min, 7 max, 8
     * compare-exchange (with cmp), 9 load, 10 signed min, 11 signed max. */
    "template <class T> uint koi_small_op(device T *p, uint op, uint v, uint cmp) {\n"
    "  ulong a = reinterpret_cast<ulong>(p);\n"
    "  device atomic_uint *w = reinterpret_cast<device atomic_uint *>(a & ~3ul);\n"
    "  uint bits = uint(sizeof(T)) * 8u, sh = uint(a & 3ul) * 8u, lm = (1u << bits) - 1u, m = lm << sh;\n"
    "  uint old = atomic_load_explicit(w, KOI_RLX);\n"
    "  if (op == 9u) return (old & m) >> sh;\n"
    "  for (;;) {\n"
    "    uint ov = (old & m) >> sh, nv = ov;\n"
    "    int so = extract_bits(int(ov), 0u, bits), sv = extract_bits(int(v), 0u, bits);\n"
    "    switch (op) {\n"
    "    case 0u: nv = ov + v; break;\n"
    "    case 1u: nv = ov - v; break;\n"
    "    case 2u: nv = ov & v; break;\n"
    "    case 3u: nv = ov | v; break;\n"
    "    case 4u: nv = ov ^ v; break;\n"
    "    case 5u: nv = v; break;\n"
    "    case 6u: nv = min(ov, v & lm); break;\n"
    "    case 7u: nv = max(ov, v & lm); break;\n"
    "    case 8u: nv = ov == cmp ? v : ov; break;\n"
    "    case 10u: nv = uint(min(so, sv)); break;\n"
    "    case 11u: nv = uint(max(so, sv)); break;\n"
    "    }\n"
    "    uint nw = (old & ~m) | ((nv << sh) & m);\n"
    "    if (nw == old) return ov;\n"
    "    if (atomic_compare_exchange_weak_explicit(w, &old, nw, KOI_RLX, KOI_RLX)) return ov;\n"
    "  }\n"
    "}\n"
    "template <class T> bool koi_signed_t() { return T(-1) < T(0); }\n"
    "template <class T> T koi_atomic_small_load(device T *p) { return T(koi_small_op(p, 9u, 0u, 0u)); }\n"
    "template <class T, class V> void koi_atomic_small_store(device T *p, V v) { koi_small_op(p, 5u, uint(v), 0u); }\n"
    "template <class T, class V> T koi_atomic_small_exchange(device T *p, V v) { return T(koi_small_op(p, 5u, uint(v), 0u)); }\n"
    "template <class T, class V> T koi_atomic_small_add(device T *p, V v) { return T(koi_small_op(p, 0u, uint(v), 0u)); }\n"
    "template <class T, class V> T koi_atomic_small_sub(device T *p, V v) { return T(koi_small_op(p, 1u, uint(v), 0u)); }\n"
    "template <class T, class V> T koi_atomic_small_and(device T *p, V v) { return T(koi_small_op(p, 2u, uint(v), 0u)); }\n"
    "template <class T, class V> T koi_atomic_small_or(device T *p, V v) { return T(koi_small_op(p, 3u, uint(v), 0u)); }\n"
    "template <class T, class V> T koi_atomic_small_xor(device T *p, V v) { return T(koi_small_op(p, 4u, uint(v), 0u)); }\n"
    "template <class T, class V> T koi_atomic_small_min(device T *p, V v) {\n"
    "  return T(koi_small_op(p, koi_signed_t<T>() ? 10u : 6u, uint(v), 0u));\n}\n"
    "template <class T, class V> T koi_atomic_small_max(device T *p, V v) {\n"
    "  return T(koi_small_op(p, koi_signed_t<T>() ? 11u : 7u, uint(v), 0u));\n}\n"
    "template <class T, class E, class V> bool koi_atomic_small_cas(device T *p, E e, V d) {\n"
    "  uint lm = (1u << (uint(sizeof(T)) * 8u)) - 1u, x = uint(*e) & lm;\n"
    "  uint old = koi_small_op(p, 8u, uint(d), x);\n"
    "  if (old != x) *e = T(old);\n"
    "  return old == x;\n"
    "}\n"
    "#if __METAL_VERSION__ >= 320\n"
    "inline void koi_fence() {\n"
    "  atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_device);\n"
    "}\n"
    "inline void koi_acquire() { koi_fence(); }\n"
    "inline void koi_release() { koi_fence(); }\n"
    "template <class T> T koi_acquired(T v) { koi_fence(); return v; }\n"
    "#endif\n"
    /* math */
    "template <class P> float koi_frexp(float x, P e) { int t; float r = frexp(x, t); *e = t; return r; }\n"
    "template <class P> float koi_modf(float x, P i) { float t; float r = modf(x, t); *i = t; return r; }\n"
    "template <class P, class Q> void koi_sincos(float x, P s, Q c) { *s = sin(x); *c = cos(x); }\n"
    "inline int koi_frexp_e(float x) { int e; frexp(x, e); return e; }\n"
    "inline uint koi_bits_u32(float x) { return as_type<uint>(x); }\n"
    "inline uint koi_bits_u32(int x) { return uint(x); }\n"
    "inline uint koi_bits_u32(uint x) { return x; }\n"
    "inline int koi_bits_i32(float x) { return as_type<int>(x); }\n"
    "inline int koi_bits_i32(uint x) { return int(x); }\n"
    "inline int koi_bits_i32(int x) { return x; }\n"
    "inline float koi_bits_f32(uint x) { return as_type<float>(x); }\n"
    "inline float koi_bits_f32(int x) { return as_type<float>(x); }\n"
    "inline float koi_bits_f32(float x) { return x; }\n"
    "template <class T> auto koi_dot(T a, T b) { return dot(a, b); }\n"
    "inline int koi_dot(int2 a, int2 b) { return a.x * b.x + a.y * b.y; }\n"
    "inline int koi_dot(int3 a, int3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }\n"
    "inline int koi_dot(int4 a, int4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }\n"
    "inline uint koi_dot(uint2 a, uint2 b) { return a.x * b.x + a.y * b.y; }\n"
    "inline uint koi_dot(uint3 a, uint3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }\n"
    "inline uint koi_dot(uint4 a, uint4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }\n"
    "template <class T> T koi_extract_bits(T e, uint o, uint c) { return extract_bits(e, o, c); }\n"
    "template <class T> T koi_insert_bits(T e, T n, uint o, uint c) { return insert_bits(e, n, o, c); }\n"
    "inline uint koi_first_leading_bit(uint x) { return x == 0u ? 0xffffffffu : 31u - clz(x); }\n"
    "inline int koi_first_leading_bit(int x) { uint u = x < 0 ? ~uint(x) : uint(x); return u == 0u ? -1 : int(31u - clz(u)); }\n"
    "inline uint koi_first_trailing_bit(uint x) { return x == 0u ? 0xffffffffu : ctz(x); }\n"
    "inline int koi_first_trailing_bit(int x) { return x == 0 ? -1 : int(ctz(uint(x))); }\n"
    "inline uint koi_pack_half2(float2 v) { return as_type<uint>(half2(v)); }\n"
    "inline float2 koi_unpack_half2(uint u) { return float2(as_type<half2>(u)); }\n"
    "inline uint4 koi_ballot(bool b) {\n"
    "  ulong m = static_cast<ulong>(static_cast<simd_vote::vote_t>(simd_ballot(b)));\n"
    "  return uint4(uint(m), uint(m >> 32), 0u, 0u);\n"
    "}\n"
    /* printf: words 0-3 of the buffer are the header; [2] is the capacity */
    "inline uint koi_print_reserve(device uint *pb, uint n) {\n"
    "  device atomic_uint *a = (device atomic_uint *)pb;\n"
    "  uint o = atomic_fetch_add_explicit(a, n, KOI_RLX);\n"
    "  if (o + n > pb[2] || o + n < o) { atomic_fetch_add_explicit(a + 1, 1u, KOI_RLX); return 0xffffffffu; }\n"
    "  return 4u + o;\n"
    "}\n"
    "template <class A> device void *koi_arena_alloc(A a, uint size) {\n"
    "  device uint *st = (device uint *)a.m_state;\n"
    "  if (!st) return nullptr;\n"
    "  uint sz = (size + 15u) & ~15u;\n"
    "  uint o = atomic_fetch_add_explicit((device atomic_uint *)st, sz, KOI_RLX);\n"
    "  uint e = atomic_load_explicit((device atomic_uint *)(st + 1), KOI_RLX);\n"
    "  if (o > e || sz > e - o) return nullptr;\n"
    "  return (device void *)((device uchar *)a.m_arena - st[2] + o);\n"
    "}\n"
    /* textureGather: the component is a constant in MSL */
    "#define KOI_GATHER(N, ...) \\\n"
    "  switch (k) { \\\n"
    "  case 1: return t.gather(__VA_ARGS__ component::y); \\\n"
    "  case 2: return t.gather(__VA_ARGS__ component::z); \\\n"
    "  case 3: return t.gather(__VA_ARGS__ component::w); \\\n"
    "  default: return t.gather(__VA_ARGS__ component::x); }\n"
    "template <class T, class S, class C> auto koi_gather(T t, S s, C c, int k) { KOI_GATHER(0, s, c, int2(0),) }\n"
    "template <class T, class S, class C> auto koi_gather_a(T t, S s, C c, uint l, int k) { KOI_GATHER(0, s, c, l, int2(0),) }\n"
    "template <class T, class S, class C> auto koi_gather_c(T t, S s, C c, int k) { KOI_GATHER(0, s, c,) }\n"
    "template <class T, class S, class C> auto koi_gather_ca(T t, S s, C c, uint l, int k) { KOI_GATHER(0, s, c, l,) }\n"
    "template <class C> inline void koi_emit_mesh_tasks(thread C &c, uint x, uint y, uint z) {\n"
    "  if (c.lidx == 0u) c.mgp->set_threadgroups_per_grid(uint3(x, y, z));\n"
    "}\n"
    "inline void koi_tg_zero(threadgroup uchar *p, uint n, uint i, uint step) {\n"
    "  for (uint k = i; k < n; k += step) p[k] = 0;\n"
    "}\n";

static const koi__item *koim__find_item(const char *name, size_t len, const char **source, koi_result *r) {
  const koi__item *found = NULL;
  for (size_t i = 0; i < koi__nmodules; ++i) {
    const koi__module *md = koi__modules[i];
    for (unsigned j = 0; j < md->nmsl_items; ++j) {
      const koi__item *it = &md->msl_items[j];
      if (strlen(it->name) != len || strncmp(it->name, name, len)) continue;
      if (!found) {
        found = it;
        *source = md->source;
      } else if (strcmp(found->wgsl, it->wgsl)) {
        *r = koi__fail(KOI_ERROR_INVALID_KERNEL, "device item %s is defined differently in %s and %s (Metal)",
                       it->name, *source, md->source);
        return NULL;
      }
    }
  }
  return found;
}

/* The items reachable from deps, dependencies first. */
static koi_result koim__closure(const koi__kernel *k, const char *deps, koi__itemset *set, int depth) {
  if (depth > 256) return koi__fail(KOI_ERROR_INVALID_KERNEL, "kernel %s: device items nest too deeply", k->name);
  while (deps && *deps) {
    const char *e = strchr(deps, ',');
    size_t len = e ? (size_t)(e - deps) : strlen(deps);
    koi_result r = KOI_SUCCESS;
    const char *src = NULL;
    const koi__item *it = koim__find_item(deps, len, &src, &r);
    if (r != KOI_SUCCESS) return r;
    if (!it)
      return koi__fail(KOI_ERROR_INVALID_KERNEL, "kernel %s: device item %.*s is not registered (Metal)", k->name,
                       (int)len, deps);
    int seen = 0;
    for (size_t i = 0; i < set->n && !seen; ++i) seen = set->items[i] == it;
    if (!seen) {
      if (it->flags & KOI__BROKEN)
        return koi__fail(KOI_ERROR_UNSUPPORTED, "kernel %s is not available on Metal: %s", k->name, it->wgsl);
      if ((r = koim__closure(k, it->deps, set, depth + 1)) != KOI_SUCCESS) return r;
      for (size_t i = 0; i < set->n && !seen; ++i) seen = set->items[i] == it; /* (a diamond) */
      if (seen) goto next;
      if (set->n == set->cap) {
        size_t n = set->cap ? 2 * set->cap : 16;
        const koi__item **p = realloc(set->items, n * sizeof *p);
        if (!p) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
        set->items = p;
        set->cap = n;
      }
      set->items[set->n++] = it;
    }
  next:
    deps = e ? e + 1 : NULL;
  }
  return KOI_SUCCESS;
}

/* Why k can't run on Metal, as an error, or KOI_SUCCESS; *flags gets the
 * koi__flags of k and its items. */
static koi_result koim__check(koi_context *c, const koi__kernel *k, unsigned *flags, void *set_) {
  koi__itemset *set = set_;
  if (!(k->backends & KOI__BK_METAL) || !k->msl) {
    if (k->msl && (k->msl->flags & KOI__BROKEN))
      return koi__fail(KOI_ERROR_UNSUPPORTED, "%s %s is not available on Metal: %s", koi__what(k), k->name,
                       k->msl->body);
    return koi__fail(KOI_ERROR_UNSUPPORTED, "%s %s was not compiled for Metal (see koicc --koi-backends)",
                     koi__what(k), k->name);
  }
  koi__itemset local = {0};
  if (!set) set = &local;
  pthread_mutex_lock(&koi__registry_lock);
  koi_result r = koim__closure(k, k->msl->deps, set, 0);
  pthread_mutex_unlock(&koi__registry_lock);
  unsigned f = k->msl->flags;
  for (size_t i = 0; i < set->n; ++i) f |= set->items[i]->flags;
  if (set == &local) free(local.items);
  if (flags) *flags = f;
  if (r == KOI_SUCCESS) r = koi__check_flags(c, k, f);
  if (r == KOI_SUCCESS && (f & KOI__MEMORY_MODEL) && !c->mt->msl32)
    r = koi__fail(KOI_ERROR_UNSUPPORTED, "%s %s uses acquire or release atomics or fences, which need MSL 3.2 "
                  "(macOS 15)", koi__what(k), k->name);
  if (r == KOI_SUCCESS && (f & KOI__ATOMIC64) && c->mt->apple_family < 8)
    r = koi__fail(KOI_ERROR_UNSUPPORTED, "%s %s uses 64-bit atomics, which need an Apple8 GPU (M2) or later",
                  koi__what(k), k->name);
  return r;
}

static void koim__dump(const koi__kernel *k, const char *src) {
  const char *dir = getenv("KOI_DUMP_MSL");
  if (!dir || !*dir) return;
  char path[1024];
  snprintf(path, sizeof path, "%s/%s.metal", dir, k->name);
  FILE *f = fopen(path, "w");
  if (!f) return;
  fputs(src, f);
  fclose(f);
}

/* The MSL of kernel k: the prelude, its items and its code. NULL with *r set. */
static char *koim__source(koi_context *c, const koi__kernel *k, unsigned *flags, koi_result *r) {
  koi__itemset set = {0};
  *flags = 0;
  if ((*r = koim__check(c, k, flags, &set)) != KOI_SUCCESS) {
    free(set.items);
    return NULL;
  }
  koi__sbuf b = {0};
  koi__sb_puts(&b, koim__prelude);
  /* the workgroup variables, for KoiC and the kernel */
  int wg = 0;
  koi__sb_puts(&b, "#define KOI_WG_LIST");
  for (size_t i = 0; i < set.n; ++i)
    if (set.items[i]->flags & KOI__WGVAR) {
      koi__sb_puts(&b, " ");
      for (const char *p = set.items[i]->wgsl; *p; ++p)
        if (*p != '\n') {
          char ch[2] = {*p, 0};
          koi__sb_puts(&b, ch);
        }
      wg = 1;
    }
  koi__sb_puts(&b, wg ? "\n#define KOI_WG_BARRIER threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                      : "\n#define KOI_WG_BARRIER\n");
  for (size_t i = 0; i < set.n; ++i)
    if (!(set.items[i]->flags & KOI__WGVAR)) koi__sb_puts(&b, set.items[i]->wgsl);
  free(set.items);
  koi__sb_puts(&b, k->msl->decls);
  koi__sb_puts(&b, k->msl->body);
  if (b.oom) {
    free(b.s);
    *r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  koim__dump(k, b.s);
  return b.s;
}

static koim__pipe *koim__pipeline(koi_context *c, const koi__kernel *k, koi_result *r) {
  struct koim__ctx *m = c->mt;
  for (koim__pipe *p = m->pipes; p; p = p->next)
    if (p->k == k) return p;
  unsigned flags = 0;
  char *src = koim__source(c, k, &flags, r);
  if (!src) return NULL;
  koim__pipe *p = NULL;
  @autoreleasepool {
    MTLCompileOptions *o = [[MTLCompileOptions alloc] init];
    o.languageVersion = (flags & KOI__MEMORY_MODEL) ? MTLLanguageVersion3_2 : MTLLanguageVersion3_0;
    /* Fast math without the no-NaN and no-infinity assumptions. */
    if (@available(macOS 15.0, *)) o.mathMode = MTLMathModeRelaxed;
    else o.fastMathEnabled = NO;
    NSError *err = nil;
    id<MTLLibrary> lib = [m->dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:o error:&err];
    [o release];
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"koi_main"] : nil;
    id<MTLComputePipelineState> pso = nil;
    int shader = k->stage != KOI__STAGE_COMPUTE;
    if (!lib)
      *r = koi__fail(KOI_ERROR_INVALID_KERNEL, "%s %s: MSL compile failed (a Koi bug; KOI_DUMP_MSL=dir saves it):\n%s",
                     koi__what(k), k->name, err ? [[err localizedDescription] UTF8String] : "?");
    else if (!fn)
      *r = koi__fail(KOI_ERROR_INTERNAL, "kernel %s: the MSL library has no koi_main", k->name);
    else if (shader) {
    } else if (!(pso = [m->dev newComputePipelineStateWithFunction:fn error:&err]))
      *r = koim__nserror(err, "newComputePipelineStateWithFunction");
    else if ((NSUInteger)k->wg[0] * k->wg[1] * k->wg[2] > [pso maxTotalThreadsPerThreadgroup]) {
      *r = koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "kernel %s: its workgroup has %u invocations; on this device it can "
                     "have at most %lu (Metal)", k->name, k->wg[0] * k->wg[1] * k->wg[2],
                     (unsigned long)[pso maxTotalThreadsPerThreadgroup]);
      [pso release];
      pso = nil;
    }
    [lib release];
    if (!pso && !(shader && fn)) [fn release];
    else {
      p = calloc(1, sizeof *p);
      if (!p) {
        [pso release];
        [fn release];
        *r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
      } else {
        p->k = k;
        p->fn = fn;
        p->pso = pso;
        p->flags = flags;
        p->next = m->pipes;
        m->pipes = p;
      }
    }
  }
  free(src);
  return p;
}

/* Writes k's arguments into its argument struct pc (k->msl->push_size bytes). */
static koi_result koim__args(koi_context *c, const koi__kernel *k, void *const *ptrs, const void *args_in,
                             unsigned char *pc) {
  struct koim__ctx *m = c->mt;
  const unsigned char *args = args_in;
  unsigned np = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    const koi__param *q = &k->params[i];
    unsigned at = k->msl->push[i];
    if (q->kind == KOI__PARAM_BUFFER) {
      void *ptr = ptrs[np++];
      if (ptr && !koim__lookup(m, ptr, NULL))
        return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: argument %s (%p) is not a device pointer", koi__what(k),
                         k->name, q->name, ptr);
      if (q->align > 1 && (uintptr_t)ptr % q->align)
        return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: argument '%s' is not aligned to its %u-byte element type",
                         koi__what(k), k->name, q->name, q->align);
      uint64_t a = (uint64_t)(uintptr_t)ptr;
      if (at != ~0u) memcpy(pc + at, &a, 8);
    } else if (q->kind == KOI__PARAM_VERTEX || q->kind == KOI__PARAM_INSTANCE) {
      ++np;
    } else if (q->kind == KOI__PARAM_SCALAR) {
      if (at != ~0u) memcpy(pc + at, args + q->offset, q->size);
    }
  }
  return KOI_SUCCESS;
}

static koi_result koim__bind_handles(const koi__kernel *k, void *const *handles, id enc, int stage);
static koi_result koim__launch(koi_context *c, const koi__kernel *k, void *const *ptrs, const void *args_in,
                               void *const *handles, koi_dim3 g) {
  struct koim__ctx *m = c->mt;
  if (c->lost) return koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  if (c->assert_failed) return koi__fail(KOI_ERROR_DEVICE_ASSERT, "%s (koi_get_last_error clears it)", c->assert_msg);
  if (k->stage != KOI__STAGE_COMPUTE)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s is a shader; draw it with koim_draw", k->name);
  /* (the caller holds the lock) */
  /* At most 2^31 - 1 workgroups in each dimension (as desktop Vulkan), and
   * thread_position_in_grid is 32-bit. */
  if (g.x > 0x7fffffffu || g.y > 0x7fffffffu || g.z > 0x7fffffffu || (uint64_t)g.x * k->wg[0] > 0xffffffffu ||
      (uint64_t)g.y * k->wg[1] > 0xffffffffu || (uint64_t)g.z * k->wg[2] > 0xffffffffu)
    return koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "kernel %s: grid (%u, %u, %u) exceeds the device limit of 2^31 - 1 "
                     "workgroups and 2^32 - 1 invocations in each dimension (Metal)", k->name, g.x, g.y, g.z);
  koi_result r = KOI_SUCCESS;
  koim__pipe *p = koim__pipeline(c, k, &r);
  unsigned char stack[512], *pc = stack;
  unsigned n = p ? k->msl->push_size : 0;
  if (p && n > sizeof stack && !(pc = calloc(1, n))) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  if (p && r == KOI_SUCCESS) {
    if (pc == stack) memset(stack, 0, sizeof stack);
    r = koim__args(c, k, ptrs, args_in, pc);
  }
  if (p && r == KOI_SUCCESS && (p->flags & KOI__PRINT) && (r = koim__print_buffer(c)) == KOI_SUCCESS) {
    memcpy(pc + k->msl->print_offset, &m->print.addr, 8);
    c->print_dirty = 1;
  }
  if (p && r == KOI_SUCCESS && g.x && g.y && g.z) {
    id<MTLComputeCommandEncoder> e = koim__enc(m);
    [e setComputePipelineState:p->pso];
    if (n <= 4096) [e setBytes:pc length:n atIndex:0];
    else {
      id<MTLBuffer> ab = [m->dev newBufferWithBytes:pc length:n options:MTLResourceStorageModeShared];
      if (!ab) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "Metal: out of memory for arguments");
      else {
        [e setBuffer:ab offset:0 atIndex:0];
        [koim__cb(m) addCompletedHandler:^(id<MTLCommandBuffer> cb) {
          (void)cb;
          [ab release];
        }];
      }
    }
    if (r == KOI_SUCCESS) r = koim__bind_handles(k, handles, e, 0);
    if (r == KOI_SUCCESS) {
      [e dispatchThreadgroups:MTLSizeMake(g.x, g.y, g.z) threadsPerThreadgroup:MTLSizeMake(k->wg[0], k->wg[1], k->wg[2])];
      m->ncmds++;
      if (koim__prog(m)) koim__end_encoder(m);
      else if (c->submit_commands && m->ncmds >= c->submit_commands) r = koim__submit(c);
    }
  }
  if (pc != stack) free(pc);
  return r;
}

/* ---- sync and events */

static koi_result koim__synchronize(koi_context *c) {
  pthread_mutex_lock(&c->lock);
  koi_result r = koim__idle(c);
  koi_result pr = koim__print_drain(c);
  if (r == KOI_SUCCESS) r = pr;
  pthread_mutex_unlock(&c->lock);
  return r;
}

static koi_result koim__submit_locked(koi_context *c) {
  pthread_mutex_lock(&c->lock);
  koi_result r = koim__submit(c);
  pthread_mutex_unlock(&c->lock);
  return r;
}

static koi_result koim__event_record(koi_context *c, koi_event *e) {
  pthread_mutex_lock(&c->lock);
  koi_result r = koim__submit(c);
  if (r == KOI_SUCCESS && c->mt->last) e->mt = [c->mt->last retain];
  pthread_mutex_unlock(&c->lock);
  return r;
}

static koi_result koim__memcpy_async(koi_context *c, void *dst, const void *src, size_t n, koi_event *e) {
  /* A device-to-host copy is the host's copy of shared memory, made when the
   * work before it is done: at koi_event_wait (or query). */
  struct koim__ctx *m = c->mt;
  pthread_mutex_lock(&c->lock);
  size_t soff, doff;
  koim__buf *sa = koim__lookup(m, src, &soff), *da = koim__lookup(m, dst, &doff);
  if (sa && !da && n) {
    koi_result r = koi__check_range_v(sa->size, soff, n, "koi_memcpy_async");
    if (r == KOI_SUCCESS) r = koim__submit(c);
    if (r == KOI_SUCCESS) {
      if (m->last) e->mt = [m->last retain];
      e->dst = dst;
      e->n = n;
      e->mt_src = sa->map + soff;
    }
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  pthread_mutex_unlock(&c->lock);
  koi_result r = koim__memcpy(c, dst, src, n);
  if (r != KOI_SUCCESS) return r;
  return koim__event_record(c, e);
}

/* Delivers a completed event's results. Caller holds the lock. */
static koi_result koim__event_finish(koi_context *c, koi_event *e) {
  if (e->finished) return e->result;
  koi_result r = KOI_SUCCESS;
  if (e->mt) {
    id<MTLCommandBuffer> cb = e->mt;
    r = koim__check_cb(c, cb);
    [cb release];
    e->mt = NULL;
  }
  if (r == KOI_SUCCESS && e->mt_src) memcpy(e->dst, e->mt_src, e->n);
  koi_result pr = koim__print_drain(c);
  e->result = r != KOI_SUCCESS ? r : pr;
  e->finished = 1;
  return e->result;
}

static koi_result koim__event_wait(koi_context *c, koi_event *e) {
  if (e->mt) [(id<MTLCommandBuffer>)e->mt waitUntilCompleted];
  pthread_mutex_lock(&c->lock);
  koi_result r = koim__event_finish(c, e);
  pthread_mutex_unlock(&c->lock);
  return r;
}

static koi_result koim__event_query(koi_context *c, koi_event *e) {
  if (!e->finished && e->mt && [(id<MTLCommandBuffer>)e->mt status] < MTLCommandBufferStatusCompleted)
    return KOI_NOT_READY;
  pthread_mutex_lock(&c->lock);
  koi_result r = koim__event_finish(c, e);
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* ---- textures and samplers in kernels and shaders */

/* Binds k's texture and sampler arguments to encoder enc: stage 0 compute,
 * 1 vertex, 2 fragment. Textures and samplers are numbered in parameter
 * order, each from 0 (as the MSL emitter numbers them). */
static koi_result koim__bind_handles(const koi__kernel *k, void *const *handles, id enc, int stage) {
  unsigned nh = 0, nt = 0, ns = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    const koi__param *q = &k->params[i];
    int smp = q->kind == KOI__PARAM_SAMPLER;
    if (!smp && q->kind != KOI__PARAM_TEXTURE && q->kind != KOI__PARAM_STORAGE_TEXTURE) continue;
    void *h = nh < KOI__MAX_HANDLES ? handles[nh] : NULL;
    ++nh;
    if (!h)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "%s %s: %s argument %s is NULL", koi__what(k), k->name,
                       smp ? "sampler" : "texture", q->name);
    if (smp) {
      id<MTLSamplerState> x = (id<MTLSamplerState>)h;
      if (stage == 0) [(id<MTLComputeCommandEncoder>)enc setSamplerState:x atIndex:ns];
      else if (stage == 1) [(id<MTLRenderCommandEncoder>)enc setVertexSamplerState:x atIndex:ns];
      else if (stage == 3) [(id<MTLRenderCommandEncoder>)enc setObjectSamplerState:x atIndex:ns];
      else if (stage == 4) [(id<MTLRenderCommandEncoder>)enc setMeshSamplerState:x atIndex:ns];
      else if (stage == 5) [(id<MTLRenderCommandEncoder>)enc setTileSamplerState:x atIndex:ns];
      else [(id<MTLRenderCommandEncoder>)enc setFragmentSamplerState:x atIndex:ns];
      ++ns;
    } else {
      id<MTLTexture> x = (id<MTLTexture>)h;
      if (stage == 0) [(id<MTLComputeCommandEncoder>)enc setTexture:x atIndex:nt];
      else if (stage == 1) [(id<MTLRenderCommandEncoder>)enc setVertexTexture:x atIndex:nt];
      else if (stage == 3) [(id<MTLRenderCommandEncoder>)enc setObjectTexture:x atIndex:nt];
      else if (stage == 4) [(id<MTLRenderCommandEncoder>)enc setMeshTexture:x atIndex:nt];
      else if (stage == 5) [(id<MTLRenderCommandEncoder>)enc setTileTexture:x atIndex:nt];
      else [(id<MTLRenderCommandEncoder>)enc setFragmentTexture:x atIndex:nt];
      ++nt;
    }
  }
  return KOI_SUCCESS;
}

static int koim__has_depth(MTLPixelFormat f) {
  return f == MTLPixelFormatDepth16Unorm || f == MTLPixelFormatDepth32Float ||
         f == MTLPixelFormatDepth32Float_Stencil8 || f == (MTLPixelFormat)255 /* Depth24Unorm_Stencil8 */;
}
static int koim__has_stencil(MTLPixelFormat f) {
  return f == MTLPixelFormatStencil8 || f == MTLPixelFormatDepth32Float_Stencil8 ||
         f == MTLPixelFormatX32_Stencil8 || f == (MTLPixelFormat)255 || f == (MTLPixelFormat)262 /* X24_Stencil8 */;
}
/* Bytes per texel of the formats koim_texture_write and _read copy (the
 * depth aspect of depth-stencil ones), or 0. */
static unsigned koim__texel_bytes(MTLPixelFormat f) {
  switch (f) {
  case MTLPixelFormatR8Unorm: case MTLPixelFormatR8Snorm: case MTLPixelFormatR8Uint: case MTLPixelFormatR8Sint:
  case MTLPixelFormatStencil8: case MTLPixelFormatA8Unorm:
    return 1;
  case MTLPixelFormatR16Unorm: case MTLPixelFormatR16Snorm: case MTLPixelFormatR16Uint: case MTLPixelFormatR16Sint:
  case MTLPixelFormatR16Float: case MTLPixelFormatRG8Unorm: case MTLPixelFormatRG8Snorm: case MTLPixelFormatRG8Uint:
  case MTLPixelFormatRG8Sint: case MTLPixelFormatDepth16Unorm:
    return 2;
  case MTLPixelFormatR32Uint: case MTLPixelFormatR32Sint: case MTLPixelFormatR32Float: case MTLPixelFormatRG16Unorm:
  case MTLPixelFormatRG16Snorm: case MTLPixelFormatRG16Uint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRG16Float:
  case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB: case MTLPixelFormatRGBA8Snorm:
  case MTLPixelFormatRGBA8Uint: case MTLPixelFormatRGBA8Sint: case MTLPixelFormatBGRA8Unorm:
  case MTLPixelFormatBGRA8Unorm_sRGB: case MTLPixelFormatRGB10A2Unorm: case MTLPixelFormatRGB10A2Uint:
  case MTLPixelFormatRG11B10Float: case MTLPixelFormatRGB9E5Float: case MTLPixelFormatDepth32Float:
  case MTLPixelFormatDepth32Float_Stencil8:
    return 4;
  case MTLPixelFormatRG32Uint: case MTLPixelFormatRG32Sint: case MTLPixelFormatRG32Float:
  case MTLPixelFormatRGBA16Unorm: case MTLPixelFormatRGBA16Snorm: case MTLPixelFormatRGBA16Uint:
  case MTLPixelFormatRGBA16Sint: case MTLPixelFormatRGBA16Float:
    return 8;
  case MTLPixelFormatRGBA32Uint: case MTLPixelFormatRGBA32Sint: case MTLPixelFormatRGBA32Float:
    return 16;
  default:
    return 0;
  }
}

/* The MTLVertexFormat of a WebGPU vertex format name, or Invalid. */
static MTLVertexFormat koim__vertex_format(const char *n) {
  static const struct { const char *name; MTLVertexFormat f; } map[] = {
      {"uint8", MTLVertexFormatUChar},           {"uint8x2", MTLVertexFormatUChar2},
      {"uint8x4", MTLVertexFormatUChar4},        {"sint8", MTLVertexFormatChar},
      {"sint8x2", MTLVertexFormatChar2},         {"sint8x4", MTLVertexFormatChar4},
      {"unorm8", MTLVertexFormatUCharNormalized}, {"unorm8x2", MTLVertexFormatUChar2Normalized},
      {"unorm8x4", MTLVertexFormatUChar4Normalized}, {"snorm8", MTLVertexFormatCharNormalized},
      {"snorm8x2", MTLVertexFormatChar2Normalized}, {"snorm8x4", MTLVertexFormatChar4Normalized},
      {"uint16", MTLVertexFormatUShort},         {"uint16x2", MTLVertexFormatUShort2},
      {"uint16x4", MTLVertexFormatUShort4},      {"sint16", MTLVertexFormatShort},
      {"sint16x2", MTLVertexFormatShort2},       {"sint16x4", MTLVertexFormatShort4},
      {"unorm16", MTLVertexFormatUShortNormalized}, {"unorm16x2", MTLVertexFormatUShort2Normalized},
      {"unorm16x4", MTLVertexFormatUShort4Normalized}, {"snorm16", MTLVertexFormatShortNormalized},
      {"snorm16x2", MTLVertexFormatShort2Normalized}, {"snorm16x4", MTLVertexFormatShort4Normalized},
      {"float16", MTLVertexFormatHalf},          {"float16x2", MTLVertexFormatHalf2},
      {"float16x4", MTLVertexFormatHalf4},       {"float32", MTLVertexFormatFloat},
      {"float32x2", MTLVertexFormatFloat2},      {"float32x3", MTLVertexFormatFloat3},
      {"float32x4", MTLVertexFormatFloat4},      {"uint32", MTLVertexFormatUInt},
      {"uint32x2", MTLVertexFormatUInt2},        {"uint32x3", MTLVertexFormatUInt3},
      {"uint32x4", MTLVertexFormatUInt4},        {"sint32", MTLVertexFormatInt},
      {"sint32x2", MTLVertexFormatInt2},         {"sint32x3", MTLVertexFormatInt3},
      {"sint32x4", MTLVertexFormatInt4},         {"unorm10_10_10_2", MTLVertexFormatUInt1010102Normalized},
      {"snorm10_10_10_2", MTLVertexFormatInt1010102Normalized}, {"unorm8x4_bgra", MTLVertexFormatUChar4Normalized_BGRA},
  };
  char b[32];
  size_t i = 0;
  for (; n[i] && i + 1 < sizeof b; ++i) b[i] = n[i] == '-' ? '_' : n[i];
  b[i] = 0;
  for (size_t j = 0; j < sizeof map / sizeof *map; ++j)
    if (!strcmp(map[j].name, b)) return map[j].f;
  return MTLVertexFormatInvalid;
}

/* ---- draws */

const koim_blend koim_blend_alpha_state = {1, MTLBlendOperationAdd, MTLBlendOperationAdd, MTLBlendFactorSourceAlpha,
                                           MTLBlendFactorOneMinusSourceAlpha, MTLBlendFactorOne,
                                           MTLBlendFactorOneMinusSourceAlpha, 0};
const koim_blend koim_blend_additive_state = {1, MTLBlendOperationAdd, MTLBlendOperationAdd, MTLBlendFactorOne,
                                              MTLBlendFactorOne, MTLBlendFactorOne, MTLBlendFactorOne, 0};
const koim_blend koim_blend_premultiplied_state = {1, MTLBlendOperationAdd, MTLBlendOperationAdd, MTLBlendFactorOne,
                                                   MTLBlendFactorOneMinusSourceAlpha, MTLBlendFactorOne,
                                                   MTLBlendFactorOneMinusSourceAlpha, 0};

/* A render pipeline, for one combination of shaders, target formats and
 * blending. */
typedef struct koim__rkey {
  const koi__kernel *vs, *fs, *os; /* vs: the vertex or mesh shader; os: the object shader */
  unsigned long color[KOIM_MAX_COLOR_ATTACHMENTS];
  unsigned ncolor;
  unsigned long depth, stencil;
  uint32_t samples;
  koim_blend blend[KOIM_MAX_COLOR_ATTACHMENTS];
} koim__rkey;
typedef struct koim__rpipe {
  koim__rkey key;
  id<MTLRenderPipelineState> pso;
  unsigned flags;
  unsigned tgmem; /* tile shaders: their threadgroup memory */
  struct koim__rpipe *next;
} koim__rpipe;
typedef struct koim__dskey {
  unsigned long compare;
  int write, stencil;
  koim_stencil front, back;
} koim__dskey;
typedef struct koim__ds {
  koim__dskey key;
  id<MTLDepthStencilState> ds;
  struct koim__ds *next;
} koim__ds;

static void koim__free_graphics(struct koim__ctx *m) {
  for (koim__rpipe *p = m->rpipes, *n; p; p = n) {
    n = p->next;
    [p->pso release];
    free(p);
  }
  for (koim__ds *p = m->dss, *n; p; p = n) {
    n = p->next;
    [p->ds release];
    free(p);
  }
  m->rpipes = NULL;
  m->dss = NULL;
}

static koim__rpipe *koim__render_pipeline(koi_context *c, const koim__rkey *key, koi_result *r) {
  struct koim__ctx *m = c->mt;
  for (koim__rpipe *p = m->rpipes; p; p = p->next)
    if (!memcmp(&p->key, key, sizeof *key)) return p;
  koim__pipe *vp = koim__pipeline(c, key->vs, r), *fp = NULL, *op = NULL;
  if (!vp) return NULL;
  if (key->fs && !(fp = koim__pipeline(c, key->fs, r))) return NULL;
  if (key->os && !(op = koim__pipeline(c, key->os, r))) return NULL;
  int mesh = key->vs->stage == KOI__STAGE_MESH, tile = key->vs->stage == KOI__STAGE_TILE;
  koim__rpipe *p = NULL;
  if (tile) {
    @autoreleasepool {
      MTLTileRenderPipelineDescriptor *td = [[MTLTileRenderPipelineDescriptor alloc] init];
      td.tileFunction = vp->fn;
      td.rasterSampleCount = key->samples;
      td.threadgroupSizeMatchesTileSize = NO;
      for (unsigned i = 0; i < key->ncolor; ++i) td.colorAttachments[i].pixelFormat = (MTLPixelFormat)key->color[i];
      NSError *err = nil;
      MTLRenderPipelineReflection *refl = nil;
      id<MTLRenderPipelineState> pso = [m->dev newRenderPipelineStateWithTileDescriptor:td
                                                                               options:MTLPipelineOptionBindingInfo
                                                                            reflection:&refl error:&err];
      unsigned tgmem = 0;
      for (id<MTLBinding> b in refl.tileBindings)
        if (b.type == MTLBindingTypeThreadgroupMemory)
          tgmem = (unsigned)((id<MTLThreadgroupBinding>)b).threadgroupMemoryDataSize;
      [td release];
      if (!pso)
        *r = koi__fail(KOI_ERROR_INVALID_VALUE, "koim_dispatch_tile: %s doesn't make a Metal tile pipeline for these "
                       "targets: %s", key->vs->name, err ? [[err localizedDescription] UTF8String] : "unknown error");
      else if (!(p = calloc(1, sizeof *p))) {
        [pso release];
        *r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
      } else {
        p->key = *key;
        p->pso = pso;
        p->flags = vp->flags;
        p->tgmem = (tgmem + 15) & ~15u;
        p->next = m->rpipes;
        m->rpipes = p;
      }
    }
    return p;
  }
  @autoreleasepool {
    MTLRenderPipelineDescriptor *d = mesh ? nil : [[MTLRenderPipelineDescriptor alloc] init];
    MTLMeshRenderPipelineDescriptor *md = mesh ? [[MTLMeshRenderPipelineDescriptor alloc] init] : nil;
    MTLRenderPipelineColorAttachmentDescriptorArray *cas = mesh ? md.colorAttachments : d.colorAttachments;
    if (mesh) {
      md.objectFunction = op ? op->fn : nil;
      md.meshFunction = vp->fn;
      md.fragmentFunction = fp ? fp->fn : nil;
    } else {
      d.vertexFunction = vp->fn;
      d.fragmentFunction = fp ? fp->fn : nil;
    }
    /* Vertex attribute records: buffer 1 + their slot. */
    const koi__kernel *vk = key->vs;
    MTLVertexDescriptor *vd = nil;
    for (unsigned i = 0; i < vk->nparams && *r == KOI_SUCCESS; ++i) {
      const koi__param *q = &vk->params[i];
      if (q->kind != KOI__PARAM_VERTEX && q->kind != KOI__PARAM_INSTANCE) continue;
      if (!vd) vd = [MTLVertexDescriptor vertexDescriptor];
      if (q->offset + 1 >= 31) {
        *r = koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "shader %s: too many vertex attribute records (Metal)", vk->name);
        break;
      }
      MTLVertexBufferLayoutDescriptor *l = vd.layouts[q->offset + 1];
      l.stride = q->size;
      l.stepFunction = q->kind == KOI__PARAM_INSTANCE ? MTLVertexStepFunctionPerInstance : MTLVertexStepFunctionPerVertex;
      l.stepRate = 1;
      for (unsigned a = 0; a < q->nattrs; ++a) {
        MTLVertexFormat f = koim__vertex_format(q->attrs[a].format);
        if (f == MTLVertexFormatInvalid) {
          *r = koi__fail(KOI_ERROR_UNSUPPORTED, "shader %s: vertex format %s is not supported on Metal", vk->name,
                         q->attrs[a].format);
          break;
        }
        MTLVertexAttributeDescriptor *x = vd.attributes[q->attrs[a].location];
        x.format = f;
        x.offset = q->attrs[a].offset;
        x.bufferIndex = q->offset + 1;
      }
    }
    if (vd) d.vertexDescriptor = vd;
    unsigned nt = key->fs ? key->fs->ntargets : 0;
    for (unsigned i = 0; i < key->ncolor; ++i) {
      MTLRenderPipelineColorAttachmentDescriptor *ca = cas[i];
      const koim_blend *b = &key->blend[i];
      ca.pixelFormat = (MTLPixelFormat)key->color[i];
      ca.blendingEnabled = b->enabled != 0;
      ca.rgbBlendOperation = (MTLBlendOperation)b->rgb_op;
      ca.alphaBlendOperation = (MTLBlendOperation)b->alpha_op;
      ca.sourceRGBBlendFactor = (MTLBlendFactor)b->src_rgb;
      ca.destinationRGBBlendFactor = (MTLBlendFactor)b->dst_rgb;
      ca.sourceAlphaBlendFactor = (MTLBlendFactor)b->src_alpha;
      ca.destinationAlphaBlendFactor = (MTLBlendFactor)b->dst_alpha;
      ca.writeMask = i >= nt || b->write_mask == KOIM_WRITE_NONE ? MTLColorWriteMaskNone
                     : b->write_mask ? (MTLColorWriteMask)b->write_mask : MTLColorWriteMaskAll;
    }
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = nil;
    if (mesh) {
      md.depthAttachmentPixelFormat = (MTLPixelFormat)key->depth;
      md.stencilAttachmentPixelFormat = (MTLPixelFormat)key->stencil;
      md.rasterSampleCount = key->samples;
      if (*r == KOI_SUCCESS)
        pso = [m->dev newRenderPipelineStateWithMeshDescriptor:md options:MTLPipelineOptionNone reflection:nil
                                                         error:&err];
    } else {
      d.depthAttachmentPixelFormat = (MTLPixelFormat)key->depth;
      d.stencilAttachmentPixelFormat = (MTLPixelFormat)key->stencil;
      d.rasterSampleCount = key->samples;
      if (*r == KOI_SUCCESS) pso = [m->dev newRenderPipelineStateWithDescriptor:d error:&err];
    }
    if (*r == KOI_SUCCESS && !pso)
      *r = koi__fail(KOI_ERROR_INVALID_VALUE, "koim_draw: %s and %s don't make a Metal render pipeline for these "
                     "targets: %s", vk->name, key->fs ? key->fs->name : "(no fragment shader)",
                     err ? [[err localizedDescription] UTF8String] : "unknown error");
    [d release];
    [md release];
    if (pso && !(p = calloc(1, sizeof *p))) {
      [pso release];
      *r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    } else if (pso) {
      p->key = *key;
      p->pso = pso;
      p->flags = vp->flags | (fp ? fp->flags : 0) | (op ? op->flags : 0);
      p->next = m->rpipes;
      m->rpipes = p;
    }
  }
  return p;
}

static MTLCompareFunction koim__compare(unsigned long f, MTLCompareFunction zero) {
  return f == KOIM_NEVER ? MTLCompareFunctionNever : f ? (MTLCompareFunction)f : zero;
}
static MTLStencilDescriptor *koim__stencil_desc(const koim_stencil *s) {
  MTLStencilDescriptor *d = [[[MTLStencilDescriptor alloc] init] autorelease];
  d.stencilCompareFunction = koim__compare(s->compare, MTLCompareFunctionAlways);
  d.stencilFailureOperation = (MTLStencilOperation)s->fail;
  d.depthFailureOperation = (MTLStencilOperation)s->depth_fail;
  d.depthStencilPassOperation = (MTLStencilOperation)s->pass;
  d.readMask = s->read_mask ? s->read_mask : 0xff;
  d.writeMask = s->write_mask ? s->write_mask : 0xff;
  return d;
}
static id<MTLDepthStencilState> koim__depth_stencil(struct koim__ctx *m, const koim__dskey *key, koi_result *r) {
  for (koim__ds *p = m->dss; p; p = p->next)
    if (!memcmp(&p->key, key, sizeof *key)) return p->ds;
  id<MTLDepthStencilState> ds = nil;
  @autoreleasepool {
    MTLDepthStencilDescriptor *d = [[MTLDepthStencilDescriptor alloc] init];
    d.depthCompareFunction = (MTLCompareFunction)key->compare;
    d.depthWriteEnabled = key->write != 0;
    if (key->stencil) {
      d.frontFaceStencil = koim__stencil_desc(&key->front);
      d.backFaceStencil = koim__stencil_desc(&key->back);
    }
    ds = [m->dev newDepthStencilStateWithDescriptor:d];
    [d release];
  }
  koim__ds *p = ds ? calloc(1, sizeof *p) : NULL;
  if (!p) {
    [ds release];
    *r = koi__fail(ds ? KOI_ERROR_OUT_OF_MEMORY : KOI_ERROR_INTERNAL, "koim_draw: no depth-stencil state");
    return nil;
  }
  p->key = *key;
  p->ds = ds;
  p->next = m->dss;
  m->dss = p;
  return ds;
}

/* Declares every allocation (and the print buffer) to a render encoder. */
static void koim__use_all(struct koim__ctx *m, id<MTLRenderCommandEncoder> e) {
  if (!m->nallocs && !m->print.buf) return;
  id<MTLResource> *rs = malloc((m->nallocs + 1) * sizeof *rs);
  if (!rs) return;
  size_t n = 0;
  for (size_t i = 0; i < m->nallocs; ++i) rs[n++] = m->allocs[i].buf;
  if (m->print.buf) rs[n++] = m->print.buf;
  [e useResources:rs count:n usage:MTLResourceUsageRead | MTLResourceUsageWrite
           stages:MTLRenderStageVertex | MTLRenderStageFragment | MTLRenderStageObject | MTLRenderStageMesh |
                  MTLRenderStageTile];
  free(rs);
}

/* Sets one stage's argument struct at buffer 0. */
/* stage: 0 vertex, 1 fragment, 2 object, 3 mesh, 4 tile */
static koi_result koim__stage_args(koi_context *c, koi__shader_call *s, unsigned flags, id<MTLRenderCommandEncoder> e,
                                   int stage) {
  struct koim__ctx *m = c->mt;
  const koi__kernel *k = s->k;
  unsigned n = k->msl->push_size;
  unsigned char stack[512], *pc = n > sizeof stack ? calloc(1, n) : stack;
  if (!pc) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  if (pc == stack) memset(stack, 0, sizeof stack);
  koi_result r = koim__args(c, k, s->ptrs, s->args, pc);
  if (r == KOI_SUCCESS && (flags & KOI__PRINT)) memcpy(pc + k->msl->print_offset, &m->print.addr, 8);
  if (r == KOI_SUCCESS) {
    if (n <= 4096) {
      if (stage == 1) [e setFragmentBytes:pc length:n atIndex:0];
      else if (stage == 2) [e setObjectBytes:pc length:n atIndex:0];
      else if (stage == 3) [e setMeshBytes:pc length:n atIndex:0];
      else if (stage == 4) [e setTileBytes:pc length:n atIndex:0];
      else [e setVertexBytes:pc length:n atIndex:0];
    } else {
      id<MTLBuffer> ab = [m->dev newBufferWithBytes:pc length:n options:MTLResourceStorageModeShared];
      if (!ab) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "Metal: out of memory for arguments");
      else {
        if (stage == 1) [e setFragmentBuffer:ab offset:0 atIndex:0];
        else if (stage == 2) [e setObjectBuffer:ab offset:0 atIndex:0];
        else if (stage == 3) [e setMeshBuffer:ab offset:0 atIndex:0];
        else if (stage == 4) [e setTileBuffer:ab offset:0 atIndex:0];
        else [e setVertexBuffer:ab offset:0 atIndex:0];
        [koim__cb(m) addCompletedHandler:^(id<MTLCommandBuffer> cb) {
          (void)cb;
          [ab release];
        }];
      }
    }
  }
  if (r == KOI_SUCCESS) r = koim__bind_handles(k, s->handles, e, stage + 1);
  if (pc != stack) free(pc);
  return r;
}

static MTLLoadAction koim__load(unsigned long a) {
  return a == 0 ? MTLLoadActionLoad : a == KOIM_DONT_CARE ? MTLLoadActionDontCare : (MTLLoadAction)a;
}
static MTLStoreAction koim__store(unsigned long a, int resolve) {
  MTLStoreAction s = a == 0 ? MTLStoreActionStore : a == KOIM_DONT_CARE ? MTLStoreActionDontCare : (MTLStoreAction)a;
  if (resolve && s == MTLStoreActionStore) s = MTLStoreActionStoreAndMultisampleResolve;
  if (resolve && s == MTLStoreActionDontCare) s = MTLStoreActionMultisampleResolve;
  return s;
}

static _Thread_local struct {
  int on; /* the draw is koim_draw_mesh's */
  koi_dim3 groups;
} koim__tls_mesh;
void koim__draw_start(const koim_draw_config *config, int mode) {
  koi__draw_start(NULL, mode);
  koi__tls_draw.mt = 1;
  koi__tls_draw.vcfg = config;
  koim__tls_mesh.on = 0;
}
void koim__draw_mesh_start(const koim_draw_config *config, koi_dim3 groups) {
  koim__draw_start(config, 0);
  koim__tls_mesh.on = 1;
  koim__tls_mesh.groups = groups;
}

/* A draw: the shaders' calls are in koi__tls_draw (caller holds the lock). */
static koi_result koim__draw(koi_context *c, int mode, const void *cfg_) {
  struct koim__ctx *m = c->mt;
  koim_draw_config zero;
  memset(&zero, 0, sizeof zero);
  const koim_draw_config *cfg = cfg_ ? cfg_ : &zero;
  int n = koi__tls_draw.n, mesh = koim__tls_mesh.on;
  koi__shader_call *os = mesh && n == 3 ? &koi__tls_draw.call[0] : NULL;
  koi__shader_call *vs = n > (os ? 1 : 0) ? &koi__tls_draw.call[os ? 1 : 0] : NULL;
  koi__shader_call *fs = n > (os ? 2 : 1) ? &koi__tls_draw.call[os ? 2 : 1] : NULL;
  if (mesh) {
    if (!vs || vs->k->stage != KOI__STAGE_MESH || !fs || fs->k->stage != KOI__STAGE_FRAGMENT ||
        (os && os->k->stage != KOI__STAGE_TASK) || n > 3)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_draw_mesh: expected [an object shader,] a mesh shader and a "
                       "fragment shader");
    if (![m->dev supportsFamily:MTLGPUFamilyApple7] && ![m->dev supportsFamily:MTLGPUFamilyMac2])
      return koi__fail(KOI_ERROR_UNSUPPORTED, "koim_draw_mesh: the Metal device has no mesh shaders (Apple7 or Mac2)");
    if (cfg->indices || cfg->indirect)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_draw_mesh: mesh draws take no indices or indirect records");
  } else if (mode == 3) {
    if (!vs || vs->k->stage != KOI__STAGE_TILE || n > 1)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_dispatch_tile: expected a tile shader (__koim_tile__)");
    if (![m->dev supportsFamily:MTLGPUFamilyApple4])
      return koi__fail(KOI_ERROR_UNSUPPORTED, "koim_dispatch_tile: the Metal device has no tile shaders (Apple4)");
  } else if (!vs || vs->k->stage != KOI__STAGE_VERTEX || (fs && fs->k->stage != KOI__STAGE_FRAGMENT) ||
             (!fs && mode != 2) || n > 2)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_draw: expected a vertex shader and a fragment shader");
  if (c->lost) return koi__fail(KOI_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  if (c->assert_failed) return koi__fail(KOI_ERROR_DEVICE_ASSERT, "%s (koi_get_last_error clears it)", c->assert_msg);
  koi_result r = koim__check(c, vs->k, NULL, NULL);
  if (r == KOI_SUCCESS && fs) r = koim__check(c, fs->k, NULL, NULL);
  if (r == KOI_SUCCESS && os) r = koim__check(c, os->k, NULL, NULL);
  if (r != KOI_SUCCESS) return r;
  koim__rkey key;
  memset(&key, 0, sizeof key);
  key.vs = vs->k;
  key.fs = fs ? fs->k : NULL;
  key.os = os ? os->k : NULL;
  key.samples = 1;
  int own = cfg->color[0].texture || cfg->depth.texture; /* else the program's render encoder */
  id<MTLTexture> dt = (id<MTLTexture>)cfg->depth.texture;
  if (own) {
    for (unsigned i = 0; i < KOIM_MAX_COLOR_ATTACHMENTS && cfg->color[i].texture; ++i) {
      id<MTLTexture> t = (id<MTLTexture>)cfg->color[i].texture;
      key.color[i] = [t pixelFormat];
      key.samples = (uint32_t)[t sampleCount];
      key.ncolor = i + 1;
      if (cfg->color[i].blend) key.blend[i] = *cfg->color[i].blend;
    }
    if (dt) {
      MTLPixelFormat f = [dt pixelFormat];
      if (!koim__has_depth(f) && !koim__has_stencil(f))
        return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_draw: the depth target needs a depth or stencil format");
      if (koim__has_depth(f)) key.depth = f;
      if (koim__has_stencil(f)) key.stencil = f;
      if (!key.ncolor) key.samples = (uint32_t)[dt sampleCount];
    }
  } else {
    if (!koim__tls_prog.renc || koim__tls_prog.rm != m)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_draw: the config names no targets (.color, .depth) and the "
                       "program's render encoder isn't set (koim_set_render_encoder)");
    const koim_render_targets *rt = &koim__tls_prog.rt;
    for (unsigned i = 0; i < KOIM_MAX_COLOR_ATTACHMENTS && rt->color[i]; ++i) key.color[key.ncolor++] = rt->color[i];
    key.depth = koim__has_depth((MTLPixelFormat)rt->depth) ? rt->depth : 0;
    key.stencil = rt->stencil ? rt->stencil : koim__has_stencil((MTLPixelFormat)rt->depth) ? rt->depth : 0;
    key.samples = rt->samples ? rt->samples : 1;
  }
  if (fs && fs->k->ntargets > key.ncolor)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_draw: shader %s writes %u color targets but there are %u",
                     fs->k->name, fs->k->ntargets, key.ncolor);
  if (cfg->stencil_test && !key.stencil)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_draw: stencil_test needs a target with a stencil aspect");
  koim__rpipe *p = koim__render_pipeline(c, &key, &r);
  if (!p) return r;
  id<MTLDepthStencilState> ds = nil;
  if ((key.depth || key.stencil) && mode != 3) {
    koim__dskey dk;
    memset(&dk, 0, sizeof dk);
    dk.compare = key.depth ? koim__compare(cfg->depth.compare, MTLCompareFunctionLess) : MTLCompareFunctionAlways;
    dk.write = key.depth && !cfg->depth.read_only;
    if (cfg->stencil_test) {
      dk.stencil = 1;
      dk.front = cfg->stencil_front;
      dk.back = cfg->stencil_back;
    }
    if (!(ds = koim__depth_stencil(m, &dk, &r))) return r;
  }
  if (mode == 1) return KOI_SUCCESS;
  const unsigned *twg = vs->k->wg;
  if (mode == 3 && !(twg[2] == 1 && ((twg[0] == 16 && twg[1] == 16) || (twg[0] == 32 && (twg[1] == 16 || twg[1] == 32)))))
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_dispatch_tile: %s's workgroup size is its tile size: (16, 16, 1), "
                     "(32, 16, 1) or (32, 32, 1)", vs->k->name);
  /* Vertex buffers, indices and indirect records. */
  id<MTLBuffer> vbuf[31] = {nil};
  NSUInteger voff[31] = {0};
  unsigned np = 0;
  for (unsigned i = 0; i < vs->k->nparams; ++i) {
    const koi__param *q = &vs->k->params[i];
    if (q->kind == KOI__PARAM_BUFFER) ++np;
    if (q->kind != KOI__PARAM_VERTEX && q->kind != KOI__PARAM_INSTANCE) continue;
    void *ptr = vs->ptrs[np++];
    size_t off;
    koim__buf *a = ptr ? koim__lookup(m, ptr, &off) : NULL;
    if (!a) return koi__fail(KOI_ERROR_INVALID_VALUE, "shader %s: vertex attribute argument %s is not a device pointer",
                             vs->k->name, q->name);
    if (q->offset + 1 < 31) vbuf[q->offset + 1] = a->buf, voff[q->offset + 1] = off;
  }
  koim__buf *ib = NULL, *indb = NULL;
  size_t ioff = 0, indoff = 0;
  MTLIndexType it = (MTLIndexType)cfg->index_type;
  if (cfg->indices) {
    if (!(ib = koim__lookup(m, cfg->indices, &ioff)))
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_draw: indices is not a device pointer");
    if (ioff % (it == MTLIndexTypeUInt16 ? 2 : 4))
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_draw: indices is not aligned to its index type");
  }
  uint32_t nd = cfg->draw_count ? cfg->draw_count : 1;
  if (cfg->indirect) {
    if (!(indb = koim__lookup(m, cfg->indirect, &indoff)))
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_draw: indirect is not a device pointer");
    if (indoff % 4) return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_draw: indirect is not 4-byte aligned");
    size_t rec = ib ? 20 : 16;
    if (indoff + nd * rec > indb->size)
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_draw: indirect holds fewer than %u records", nd);
  }
  if ((p->flags & KOI__PRINT) && (r = koim__print_buffer(c)) != KOI_SUCCESS) return r;
  if (p->flags & KOI__PRINT) c->print_dirty = 1;
  id<MTLRenderCommandEncoder> e;
  if (own) {
    koim__end_encoder(m);
    @autoreleasepool {
      MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
      for (unsigned i = 0; i < key.ncolor; ++i) {
        const koim_color_attachment *a = &cfg->color[i];
        MTLRenderPassColorAttachmentDescriptor *x = rp.colorAttachments[i];
        x.texture = (id<MTLTexture>)a->texture;
        x.level = a->level;
        x.slice = a->slice;
        x.loadAction = koim__load(a->load_action);
        x.storeAction = koim__store(a->store_action, a->resolve_texture != NULL);
        x.clearColor = MTLClearColorMake(a->clear_color[0], a->clear_color[1], a->clear_color[2], a->clear_color[3]);
        if (a->resolve_texture) x.resolveTexture = (id<MTLTexture>)a->resolve_texture;
      }
      if (key.depth) {
        MTLRenderPassDepthAttachmentDescriptor *x = rp.depthAttachment;
        x.texture = dt;
        x.level = cfg->depth.level;
        x.slice = cfg->depth.slice;
        x.loadAction = koim__load(cfg->depth.load_action);
        x.storeAction = koim__store(cfg->depth.store_action, 0);
        x.clearDepth = cfg->depth.clear_depth;
      }
      if (key.stencil) {
        MTLRenderPassStencilAttachmentDescriptor *x = rp.stencilAttachment;
        x.texture = dt;
        x.level = cfg->depth.level;
        x.slice = cfg->depth.slice;
        x.loadAction = koim__load(cfg->depth.stencil_load_action);
        x.storeAction = koim__store(cfg->depth.stencil_store_action, 0);
        x.clearStencil = cfg->depth.clear_stencil;
      }
      if (mode == 3) rp.tileWidth = twg[0], rp.tileHeight = twg[1], rp.threadgroupMemoryLength = p->tgmem;
      e = [[koim__cb(m) renderCommandEncoderWithDescriptor:rp] retain];
    }
    if (!e) return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_draw: Metal could not begin a render pass on these targets");
    koim__use_all(m, e);
  } else {
    e = koim__tls_prog.renc;
    if (mode == 3 && (twg[0] > [e tileWidth] || twg[1] > [e tileHeight]))
      return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_dispatch_tile: %s's workgroup size (%ux%u) is larger than the "
                       "pass's tiles (%lux%lu)", vs->k->name, twg[0], twg[1], (unsigned long)[e tileWidth],
                       (unsigned long)[e tileHeight]);
    if (koim__tls_prog.gen != m->alloc_gen) {
      koim__use_all(m, e);
      koim__tls_prog.gen = m->alloc_gen;
    }
  }
  [e setRenderPipelineState:p->pso];
  if (ds) [e setDepthStencilState:ds];
  const koim_viewport *v = &cfg->viewport;
  if (v->width > 0) {
    MTLViewport mv = {v->x, v->y, v->width, v->height, v->znear, v->znear == 0 && v->zfar == 0 ? 1.0 : v->zfar};
    [e setViewport:mv];
  }
  if (cfg->scissor.width > 0) {
    MTLScissorRect sr = {cfg->scissor.x, cfg->scissor.y, cfg->scissor.width, cfg->scissor.height};
    [e setScissorRect:sr];
  }
  [e setCullMode:(MTLCullMode)cfg->cull_mode];
  [e setFrontFacingWinding:cfg->front_clockwise ? MTLWindingClockwise : MTLWindingCounterClockwise];
  if (key.stencil) [e setStencilReferenceValue:cfg->stencil_reference];
  [e setBlendColorRed:cfg->blend_constant[0] green:cfg->blend_constant[1] blue:cfg->blend_constant[2]
                alpha:cfg->blend_constant[3]];
  r = koim__stage_args(c, vs, p->flags, e, mode == 3 ? 4 : mesh ? 3 : 0);
  if (r == KOI_SUCCESS && fs) r = koim__stage_args(c, fs, p->flags, e, 1);
  if (r == KOI_SUCCESS && os) r = koim__stage_args(c, os, p->flags, e, 2);
  for (unsigned i = 1; r == KOI_SUCCESS && i < 31; ++i)
    if (vbuf[i]) [e setVertexBuffer:vbuf[i] offset:voff[i] atIndex:i];
  if (r == KOI_SUCCESS) {
    MTLPrimitiveType pt = cfg->primitive_type == KOIM_PRIMITIVE_POINT ? MTLPrimitiveTypePoint
                          : cfg->primitive_type ? (MTLPrimitiveType)cfg->primitive_type : MTLPrimitiveTypeTriangle;
    uint32_t inst = cfg->instance_count ? cfg->instance_count : 1;
    if (mode == 3) {
      if (p->tgmem) [e setThreadgroupMemoryLength:p->tgmem offset:0 atIndex:0];
      [e dispatchThreadsPerTile:MTLSizeMake(twg[0], twg[1], 1)];
    } else if (mesh) {
      koi_dim3 g = koim__tls_mesh.groups;
      const unsigned *ow = os ? os->k->wg : NULL, *mw = vs->k->wg;
      [e drawMeshThreadgroups:MTLSizeMake(g.x, g.y, g.z)
          threadsPerObjectThreadgroup:ow ? MTLSizeMake(ow[0], ow[1], ow[2]) : MTLSizeMake(1, 1, 1)
            threadsPerMeshThreadgroup:MTLSizeMake(mw[0], mw[1], mw[2])];
    } else if (indb && ib)
      for (uint32_t d = 0; d < nd; ++d)
        [e drawIndexedPrimitives:pt indexType:it indexBuffer:ib->buf indexBufferOffset:ioff
                  indirectBuffer:indb->buf indirectBufferOffset:indoff + d * 20];
    else if (indb)
      for (uint32_t d = 0; d < nd; ++d)
        [e drawPrimitives:pt indirectBuffer:indb->buf indirectBufferOffset:indoff + d * 16];
    else if (ib)
      [e drawIndexedPrimitives:pt indexCount:cfg->index_count indexType:it indexBuffer:ib->buf indexBufferOffset:ioff
                 instanceCount:inst baseVertex:cfg->base_vertex baseInstance:cfg->first_instance];
    else
      [e drawPrimitives:pt vertexStart:cfg->first_vertex vertexCount:cfg->vertex_count instanceCount:inst
           baseInstance:cfg->first_instance];
  }
  if (own) {
    [e endEncoding];
    [e release];
    m->ncmds++;
    if (r == KOI_SUCCESS && !koim__prog(m) && c->submit_commands && m->ncmds >= c->submit_commands)
      r = koim__submit(c);
  }
  return r;
}

/* ---- the program's command buffer and render encoder */

koi_result koim_set_command_buffer(void *command_buffer) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  if (!c->mt) return koi__fail(KOI_ERROR_UNSUPPORTED, "koim_set_command_buffer needs a Metal context");
  struct koim__ctx *m = c->mt;
  pthread_mutex_lock(&c->lock);
  koim__end_encoder(m);
  if (command_buffer && !koim__prog(m)) r = koim__submit(c); /* Koi's work first */
  if (koim__tls_prog.cb) [koim__tls_prog.cb release];
  koim__tls_prog.cb = nil;
  koim__tls_prog.m = NULL;
  if (command_buffer && r == KOI_SUCCESS) {
    koim__tls_prog.cb = [(id<MTLCommandBuffer>)command_buffer retain];
    koim__tls_prog.m = m;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

koi_result koim_set_render_encoder(void *encoder, const koim_render_targets *targets) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  if (!c->mt) return koi__fail(KOI_ERROR_UNSUPPORTED, "koim_set_render_encoder needs a Metal context");
  if (encoder && !targets)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_set_render_encoder: targets describes the encoder's targets");
  if (koim__tls_prog.renc) [koim__tls_prog.renc release];
  memset(&koim__tls_prog.rt, 0, sizeof koim__tls_prog.rt);
  koim__tls_prog.renc = nil;
  koim__tls_prog.rm = NULL;
  if (encoder) {
    koim__tls_prog.renc = [(id<MTLRenderCommandEncoder>)encoder retain];
    koim__tls_prog.rm = c->mt;
    koim__tls_prog.rt = *targets;
    koim__tls_prog.gen = ~(uint64_t)0;
  }
  return KOI_SUCCESS;
}

/* ---- koim_texture and samplers */

static koi_context *koim__ctx_for(const char *what, koi_result *r) {
  koi_context *c = koi__current(r);
  if (c && !c->mt) {
    *r = koi__fail(KOI_ERROR_UNSUPPORTED, "%s needs a Metal context", what);
    return NULL;
  }
  return c;
}

koi_result koim_texture_create(const koim_texture_desc *d, koim_texture *out) {
  koi_result r = KOI_SUCCESS;
  if (!d || !out) return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_texture_create: desc and out are needed");
  memset(out, 0, sizeof *out);
  koi_context *c = koim__ctx_for("koim_texture_create", &r);
  if (!c) return r;
  if (!d->format || !d->width || !d->height)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_texture_create: format, width and height are needed");
  uint32_t layers = d->layers ? d->layers : 1, mips = d->mip_levels ? d->mip_levels : 1, samples = d->samples ? d->samples : 1;
  MTLPixelFormat f = (MTLPixelFormat)d->format;
  int ds = koim__has_depth(f) || koim__has_stencil(f);
  id<MTLTexture> t = nil;
  @autoreleasepool {
    MTLTextureDescriptor *td = [[MTLTextureDescriptor alloc] init];
    td.textureType = samples > 1 ? (layers > 1 ? MTLTextureType2DMultisampleArray : MTLTextureType2DMultisample)
                     : layers > 1 ? MTLTextureType2DArray : MTLTextureType2D;
    td.pixelFormat = f;
    td.width = d->width;
    td.height = d->height;
    td.arrayLength = layers;
    td.mipmapLevelCount = mips;
    td.sampleCount = samples;
    td.storageMode = MTLStorageModePrivate;
    td.usage = d->usage ? (MTLTextureUsage)d->usage
                        : MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget |
                              (!ds && samples == 1 ? MTLTextureUsageShaderWrite : 0);
    t = [c->mt->dev newTextureWithDescriptor:td];
    [td release];
  }
  if (!t)
    return koi__fail(KOI_ERROR_UNSUPPORTED, "koim_texture_create: Metal can't make a %ux%u texture of format %lu "
                     "(%u layers, %u levels, %u samples)", d->width, d->height, d->format, layers, mips, samples);
  out->texture = t;
  out->format = d->format;
  out->width = d->width;
  out->height = d->height;
  out->layers = layers;
  out->mip_levels = mips;
  out->samples = samples;
  return KOI_SUCCESS;
}

/* Waits for Koi's work that may use an object about to be released (the
 * command buffers don't retain what they use). */
static void koim__before_release(void) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koi__current(&r);
  if (!c || !c->mt) return;
  pthread_mutex_lock(&c->lock);
  if ((c->mt->cb || c->busy) && !koim__prog(c->mt)) koim__idle(c);
  pthread_mutex_unlock(&c->lock);
}

void koim_texture_destroy(koim_texture *texture) {
  if (!texture || !texture->texture) return;
  koim__before_release();
  [(id<MTLTexture>)texture->texture release];
  memset(texture, 0, sizeof *texture);
}

static koi_result koim__texture_check(const koim_texture *t, uint32_t level, uint32_t layer, const char *what,
                                      unsigned *bpp) {
  if (!t || !t->texture) return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: no texture", what);
  if (level >= t->mip_levels || layer >= t->layers)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: level %u, layer %u is outside the texture", what, level, layer);
  if (t->samples > 1) return koi__fail(KOI_ERROR_INVALID_VALUE, "%s: multisampled textures can't be copied", what);
  *bpp = koim__texel_bytes((MTLPixelFormat)t->format);
  if (!*bpp) return koi__fail(KOI_ERROR_UNSUPPORTED, "%s: format %lu can't be copied by Koi", what, t->format);
  return KOI_SUCCESS;
}

koi_result koim_texture_write(const koim_texture *t, uint32_t level, uint32_t layer, const void *src,
                              size_t bytes_per_row) {
  koi_result r = KOI_SUCCESS;
  unsigned bpp;
  koi_context *c = koim__ctx_for("koim_texture_write", &r);
  if (!c) return r;
  if ((r = koim__texture_check(t, level, layer, "koim_texture_write", &bpp)) != KOI_SUCCESS) return r;
  struct koim__ctx *m = c->mt;
  uint32_t w = t->width >> level ? t->width >> level : 1, h = t->height >> level ? t->height >> level : 1;
  size_t row = (size_t)w * bpp, pitch = bytes_per_row ? bytes_per_row : row;
  if (pitch < row) return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_texture_write: bytes_per_row is less than a row");
  pthread_mutex_lock(&c->lock);
  id<MTLBuffer> s = [m->dev newBufferWithLength:row * h options:MTLResourceStorageModeShared];
  if (!s) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "Metal: out of memory for a texture upload");
  else {
    for (uint32_t y = 0; y < h; ++y) memcpy((unsigned char *)[s contents] + y * row, (const unsigned char *)src + y * pitch, row);
    id<MTLBlitCommandEncoder> b = koim__blit(m);
    MTLPixelFormat f = (MTLPixelFormat)t->format;
    [b copyFromBuffer:s sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:row * h sourceSize:MTLSizeMake(w, h, 1)
            toTexture:(id<MTLTexture>)t->texture destinationSlice:layer destinationLevel:level
        destinationOrigin:MTLOriginMake(0, 0, 0)
                  options:f == MTLPixelFormatDepth32Float_Stencil8 ? MTLBlitOptionDepthFromDepthStencil
                                                                    : MTLBlitOptionNone];
    [b endEncoding];
    [koim__cb(m) addCompletedHandler:^(id<MTLCommandBuffer> cb) {
      (void)cb;
      [s release];
    }];
    m->ncmds++;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

koi_result koim_texture_read(const koim_texture *t, uint32_t level, uint32_t layer, void *dst, size_t bytes_per_row) {
  koi_result r = KOI_SUCCESS;
  unsigned bpp;
  koi_context *c = koim__ctx_for("koim_texture_read", &r);
  if (!c) return r;
  if ((r = koim__texture_check(t, level, layer, "koim_texture_read", &bpp)) != KOI_SUCCESS) return r;
  struct koim__ctx *m = c->mt;
  uint32_t w = t->width >> level ? t->width >> level : 1, h = t->height >> level ? t->height >> level : 1;
  size_t row = (size_t)w * bpp, pitch = bytes_per_row ? bytes_per_row : row;
  if (pitch < row) return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_texture_read: bytes_per_row is less than a row");
  pthread_mutex_lock(&c->lock);
  if (koim__prog(m)) {
    pthread_mutex_unlock(&c->lock);
    return koim__idle(c); /* (the error) */
  }
  id<MTLBuffer> s = [m->dev newBufferWithLength:row * h options:MTLResourceStorageModeShared];
  if (!s) r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "Metal: out of memory for a texture read");
  else {
    id<MTLBlitCommandEncoder> b = koim__blit(m);
    MTLPixelFormat f = (MTLPixelFormat)t->format;
    [b copyFromTexture:(id<MTLTexture>)t->texture sourceSlice:layer sourceLevel:level sourceOrigin:MTLOriginMake(0, 0, 0)
            sourceSize:MTLSizeMake(w, h, 1) toBuffer:s destinationOffset:0 destinationBytesPerRow:row
        destinationBytesPerImage:row * h
                  options:f == MTLPixelFormatDepth32Float_Stencil8 ? MTLBlitOptionDepthFromDepthStencil
                                                                    : MTLBlitOptionNone];
    [b endEncoding];
    m->ncmds++;
    if ((r = koim__idle(c)) == KOI_SUCCESS)
      for (uint32_t y = 0; y < h; ++y) memcpy((unsigned char *)dst + y * pitch, (unsigned char *)[s contents] + y * row, row);
    [s release];
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

koi_result koim_texture_clear(const koim_texture *t, const double color[4], double depth, uint32_t stencil) {
  koi_result r = KOI_SUCCESS;
  koi_context *c = koim__ctx_for("koim_texture_clear", &r);
  if (!c) return r;
  if (!t || !t->texture) return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_texture_clear: no texture");
  struct koim__ctx *m = c->mt;
  MTLPixelFormat f = (MTLPixelFormat)t->format;
  int hd = koim__has_depth(f), hs = koim__has_stencil(f);
  pthread_mutex_lock(&c->lock);
  koim__end_encoder(m);
  for (uint32_t l = 0; l < t->mip_levels; ++l)
    for (uint32_t s = 0; s < t->layers; ++s) {
      @autoreleasepool {
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        if (hd || hs) {
          if (hd) {
            rp.depthAttachment.texture = (id<MTLTexture>)t->texture;
            rp.depthAttachment.level = l;
            rp.depthAttachment.slice = s;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionStore;
            rp.depthAttachment.clearDepth = depth;
          }
          if (hs) {
            rp.stencilAttachment.texture = (id<MTLTexture>)t->texture;
            rp.stencilAttachment.level = l;
            rp.stencilAttachment.slice = s;
            rp.stencilAttachment.loadAction = MTLLoadActionClear;
            rp.stencilAttachment.storeAction = MTLStoreActionStore;
            rp.stencilAttachment.clearStencil = stencil;
          }
        } else {
          MTLRenderPassColorAttachmentDescriptor *x = rp.colorAttachments[0];
          x.texture = (id<MTLTexture>)t->texture;
          x.level = l;
          x.slice = s;
          x.loadAction = MTLLoadActionClear;
          x.storeAction = MTLStoreActionStore;
          x.clearColor = color ? MTLClearColorMake(color[0], color[1], color[2], color[3]) : MTLClearColorMake(0, 0, 0, 0);
        }
        id<MTLRenderCommandEncoder> e = [koim__cb(m) renderCommandEncoderWithDescriptor:rp];
        if (!e) r = koi__fail(KOI_ERROR_INVALID_VALUE, "koim_texture_clear: the texture can't be a render target");
        else [e endEncoding];
      }
    }
  m->ncmds++;
  pthread_mutex_unlock(&c->lock);
  return r;
}

WGPUTextureView koim_texture_handle(const koim_texture *texture) {
  return texture ? (WGPUTextureView)texture->texture : NULL;
}

koi_result koim_sampler_create(const void *descriptor, koim_sampler *out) {
  koi_result r = KOI_SUCCESS;
  if (!out) return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_sampler_create: out is NULL");
  *out = NULL;
  koi_context *c = koim__ctx_for("koim_sampler_create", &r);
  if (!c) return r;
  id<MTLSamplerState> s = nil;
  @autoreleasepool {
    MTLSamplerDescriptor *d = (MTLSamplerDescriptor *)descriptor;
    if (!d) d = [[[MTLSamplerDescriptor alloc] init] autorelease];
    s = [c->mt->dev newSamplerStateWithDescriptor:d];
  }
  if (!s) return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_sampler_create: Metal made no sampler from the descriptor");
  *out = (koim_sampler)s;
  return KOI_SUCCESS;
}

void koim_sampler_destroy(koim_sampler sampler) {
  if (!sampler) return;
  koim__before_release();
  [(id<MTLSamplerState>)sampler release];
}

WGPUSampler koim_sampler_handle(koim_sampler sampler) { return (WGPUSampler)sampler; }

/* ---- contexts */

static void koim__destroy(koi_context *c) {
  struct koim__ctx *m = c->mt;
  if (!m) return;
  koim__idle(c);
  for (koim__pipe *p = m->pipes, *n; p; p = n) {
    n = p->next;
    [p->pso release];
    [p->fn release];
    free(p);
  }
  koim__free_graphics(m);
  for (size_t i = 0; i < m->nallocs; ++i) {
    if (m->allocs[i].reserved) munmap((void *)(uintptr_t)m->allocs[i].addr, m->allocs[i].reserved);
    [m->allocs[i].buf release];
  }
  koim__free_print(m);
  [m->queue release];
  [m->dev release];
  free(m->allocs);
  free(m);
  c->mt = NULL;
}

static void koim__free_context(koi_context *c) {
  koim__destroy(c);
  pthread_mutex_destroy(&c->lock);
  free(c);
}

static koi_result koim__new(id<MTLDevice> dev, id<MTLCommandQueue> queue, koi_context **out) {
  koi_context *c = calloc(1, sizeof *c);
  struct koim__ctx *m = c ? calloc(1, sizeof *m) : NULL;
  if (!m) {
    free(c);
    return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  }
  c->mt = m;
  pthread_mutex_init(&c->lock, NULL);
  m->dev = [dev retain];
  if (queue) m->queue = [queue retain];
  else {
    m->queue = [dev newCommandQueue];
    m->owns_queue = 1;
  }
  if (!m->queue) {
    koim__free_context(c);
    return koi__fail(KOI_ERROR_NO_DEVICE, "Metal: newCommandQueue failed");
  }
  if (![dev supportsFamily:MTLGPUFamilyMetal3]) {
    koim__free_context(c);
    return koi__fail(KOI_ERROR_NO_DEVICE, "Metal: %s does not support Metal 3", [[dev name] UTF8String]);
  }
  static const MTLGPUFamily fam[] = {MTLGPUFamilyApple9, MTLGPUFamilyApple8, MTLGPUFamilyApple7};
  for (int i = 0; i < 3 && !m->apple_family; ++i)
    if ([dev supportsFamily:fam[i]]) m->apple_family = 9 - i;
  if (@available(macOS 15.0, *)) m->msl32 = 1;
  c->f16 = !getenv("KOI_NO_F16");
  c->subgroups = !getenv("KOI_NO_SUBGROUPS");
  c->memory = KOI__MEM_MAP;
  if (getenv("KOI_DEBUG"))
    fprintf(stderr, "koi: adapter: %s (Metal, Apple%d)\n", [[dev name] UTF8String], m->apple_family);
  koi__submit_limit_from_env(c);
  *out = c;
  koi__tls_ctx = c;
  return KOI_SUCCESS;
}

koi_result koim_init(koi_context **out) {
  if (!out) return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_init: out is NULL");
  *out = NULL;
  /* KOI_ADAPTER: high-performance (the system default) or low-power (an
   * integrated GPU where a Mac has two); Metal has no CPU device. */
  const char *sel = getenv("KOI_ADAPTER");
  int low = sel && !strcasecmp(sel, "low-power");
  if (sel && !strcasecmp(sel, "cpu"))
    return koi__fail(KOI_ERROR_NO_DEVICE, "KOI_ADAPTER=cpu: Metal has no CPU device (KOI_BACKEND=cpu runs on the CPU)");
  if (sel && *sel && !low && strcasecmp(sel, "high-performance"))
    return koi__fail(KOI_ERROR_INVALID_VALUE, "KOI_ADAPTER=%s: expected high-performance, low-power, cpu or host", sel);
  koi_result r;
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (low) {
      NSArray<id<MTLDevice>> *all = MTLCopyAllDevices();
      for (id<MTLDevice> d in all)
        if ([d isLowPower]) {
          [dev release];
          dev = [d retain];
          break;
        }
      [all release];
    }
    if (!dev) return koi__fail(KOI_ERROR_NO_DEVICE, "Metal: no device");
    r = koim__new(dev, nil, out);
    [dev release];
  }
  return r;
}

koi_result koim_context_create(void *device, void *queue, koi_context **out) {
  if (!out || !device) return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_context_create: device and out must not be NULL");
  *out = NULL;
  return koim__new((id<MTLDevice>)device, (id<MTLCommandQueue>)queue, out);
}

void *koim_context_get_device(koi_context *c) { return c && c->mt ? (void *)c->mt->dev : NULL; }
void *koim_context_get_queue(koi_context *c) { return c && c->mt ? (void *)c->mt->queue : NULL; }

koi_result koim_get_buffer(const void *ptr, void **buffer, uint64_t *offset) {
  koi_result r = KOI_SUCCESS;
  if (!buffer || !offset) return koi__fail(KOI_ERROR_INVALID_VALUE, "koim_get_buffer: buffer and offset must not be NULL");
  *buffer = NULL;
  *offset = 0;
  koi_context *c = koi__current(&r);
  if (!c) return r;
  if (!c->mt) return koi__fail(KOI_ERROR_UNSUPPORTED, "koim_get_buffer: the current context is not a Metal context");
  pthread_mutex_lock(&c->lock);
  size_t off;
  koim__buf *a = koim__lookup(c->mt, ptr, &off);
  if (a) *buffer = (void *)a->buf, *offset = off;
  else r = koi__fail(KOI_ERROR_INVALID_VALUE, "koim_get_buffer: %p is not a device pointer", ptr);
  pthread_mutex_unlock(&c->lock);
  return r;
}

#endif /* KOI_METAL */

#ifdef KOI_GLES20
/* ------------------------------------------------------------- gles20
 * OpenGL ES 2.0 contexts: a CPU context (kernels run on the CPU, device
 * memory is host memory) that draws with OpenGL ES 2.0. EGL and OpenGL ES
 * are loaded at run time, without their headers: the constants and
 * prototypes Koi uses are below. A shader's code is the device pass's GLSL
 * ES 1.00 (koi__kernel.gles): its body is the whole source, and its decls
 * the binding records, one per line, that say what to set at each draw:
 *   U <param> <offset> <type> <colstride> <uniform>  a uniform leaf (f, v2-v4,
 *       i, i2-i4, b, m2-m4) at offset in the parameter's value (by-value
 *       parameters) or in the memory it points to (pointers)
 *   D <param> <elem size> <texels per elem> <sampler>  a data texture: the
 *       memory from the pointer to the end of its allocation, as RGBA32F
 *       texels, each element starting a texel; <sampler>_size is its size
 *   T <param> <sampler param|-1> <2|c> <uniform>  a texture and the sampler
 *       whose state it gets
 *   I vid | I iid   the koi_avid and koi_aiid attributes: the vertex and
 *       instance index as floats (OpenGL ES 2.0 has neither built-in)
 *   N   instancing; F   koi_frag_coord (the koi_fcy uniform); B   several
 *       color outputs (EXT_draw_buffers)
 * Attribute records are ka_<location>, bound to those locations before
 * linking. Device memory reaches GL as buffers (vertex and index data) and
 * data textures, made on first use and uploaded again when the allocation
 * was written since (koi__alloc.gen: copies, sets, koi_host_acquire, and
 * launches through non-const pointer parameters). */

enum {
  KOIGLES20__DEPTH_BUFFER_BIT = 0x0100, KOIGLES20__STENCIL_BUFFER_BIT = 0x0400, KOIGLES20__COLOR_BUFFER_BIT = 0x4000,
  KOIGLES20__POINTS = 0, KOIGLES20__TRIANGLES = 4, KOIGLES20__ONE = 1, KOIGLES20__FUNC_ADD = 0x8006,
  KOIGLES20__ARRAY_BUFFER = 0x8892, KOIGLES20__ELEMENT_ARRAY_BUFFER = 0x8893, KOIGLES20__STATIC_DRAW = 0x88E4,
  KOIGLES20__FRONT = 0x0404, KOIGLES20__BACK = 0x0405, KOIGLES20__FRONT_AND_BACK = 0x0408, KOIGLES20__TEXTURE_2D = 0x0DE1, KOIGLES20__CULL_FACE = 0x0B44,
  KOIGLES20__BLEND = 0x0BE2, KOIGLES20__STENCIL_TEST = 0x0B90, KOIGLES20__DEPTH_TEST = 0x0B71,
  KOIGLES20__SCISSOR_TEST = 0x0C11, KOIGLES20__CW = 0x0900, KOIGLES20__CCW = 0x0901, KOIGLES20__VIEWPORT = 0x0BA2,
  KOIGLES20__UNPACK_ALIGNMENT = 0x0CF5, KOIGLES20__PACK_ALIGNMENT = 0x0D05, KOIGLES20__MAX_TEXTURE_SIZE = 0x0D33,
  KOIGLES20__MAX_VERTEX_ATTRIBS = 0x8869, KOIGLES20__MAX_VERTEX_TEXTURE_IMAGE_UNITS = 0x8B4C,
  KOIGLES20__MAX_COMBINED_TEXTURE_IMAGE_UNITS = 0x8B4D, KOIGLES20__MAX_TEXTURE_IMAGE_UNITS = 0x8872,
  KOIGLES20__BYTE = 0x1400, KOIGLES20__UNSIGNED_BYTE = 0x1401, KOIGLES20__SHORT = 0x1402,
  KOIGLES20__UNSIGNED_SHORT = 0x1403, KOIGLES20__UNSIGNED_INT = 0x1405, KOIGLES20__FLOAT = 0x1406,
  KOIGLES20__HALF_FLOAT_OES = 0x8D61, KOIGLES20__ALPHA = 0x1906, KOIGLES20__RGB = 0x1907, KOIGLES20__RGBA = 0x1908,
  KOIGLES20__LUMINANCE = 0x1909, KOIGLES20__LUMINANCE_ALPHA = 0x190A, KOIGLES20__VERSION = 0x1F02,
  KOIGLES20__RENDERER = 0x1F01, KOIGLES20__EXTENSIONS = 0x1F03, KOIGLES20__NEAREST = 0x2600,
  KOIGLES20__TEXTURE_MAG_FILTER = 0x2800, KOIGLES20__TEXTURE_MIN_FILTER = 0x2801, KOIGLES20__TEXTURE_WRAP_S = 0x2802,
  KOIGLES20__TEXTURE_WRAP_T = 0x2803, KOIGLES20__TEXTURE0 = 0x84C0, KOIGLES20__TEXTURE_CUBE_MAP = 0x8513,
  KOIGLES20__TEXTURE_CUBE_MAP_POSITIVE_X = 0x8515, KOIGLES20__CLAMP_TO_EDGE = 0x812F,
  KOIGLES20__FRAGMENT_SHADER = 0x8B30, KOIGLES20__VERTEX_SHADER = 0x8B31, KOIGLES20__COMPILE_STATUS = 0x8B81,
  KOIGLES20__LINK_STATUS = 0x8B82, KOIGLES20__INFO_LOG_LENGTH = 0x8B84, KOIGLES20__FRAMEBUFFER = 0x8D40,
  KOIGLES20__RENDERBUFFER = 0x8D41, KOIGLES20__FRAMEBUFFER_COMPLETE = 0x8CD5, KOIGLES20__COLOR_ATTACHMENT0 = 0x8CE0,
  KOIGLES20__DEPTH_ATTACHMENT = 0x8D00, KOIGLES20__STENCIL_ATTACHMENT = 0x8D20,
  KOIGLES20__FRAMEBUFFER_BINDING = 0x8CA6, KOIGLES20__DEPTH_COMPONENT16 = 0x81A5, KOIGLES20__STENCIL_INDEX8 = 0x8D48,
  KOIGLES20__DEPTH24_STENCIL8_OES = 0x88F0, KOIGLES20__LESS = 0x0201, KOIGLES20__ALWAYS = 0x0207,
  KOIGLES20__KEEP = 0x1E00, KOIGLES20__ZERO = 0, KOIGLES20__NONE = 0
};
/* EGL */
enum {
  KOIGLES20__EGL_SURFACE_TYPE = 0x3033, KOIGLES20__EGL_PBUFFER_BIT = 0x0001, KOIGLES20__EGL_RENDERABLE_TYPE = 0x3040,
  KOIGLES20__EGL_OPENGL_ES2_BIT = 0x0004, KOIGLES20__EGL_RED_SIZE = 0x3024, KOIGLES20__EGL_GREEN_SIZE = 0x3023,
  KOIGLES20__EGL_BLUE_SIZE = 0x3022, KOIGLES20__EGL_ALPHA_SIZE = 0x3021, KOIGLES20__EGL_NONE = 0x3038,
  KOIGLES20__EGL_WIDTH = 0x3057, KOIGLES20__EGL_HEIGHT = 0x3056, KOIGLES20__EGL_CONTEXT_CLIENT_VERSION = 0x3098,
  KOIGLES20__EGL_OPENGL_ES_API = 0x30A0, KOIGLES20__EGL_PLATFORM_SURFACELESS_MESA = 0x31DD,
  KOIGLES20__EGL_EXTENSIONS = 0x3055, KOIGLES20__EGL_DRAW = 0x3059, KOIGLES20__EGL_PLATFORM_DEVICE_EXT = 0x313F
};

#define KOIGLES20__FNS(X)                                                                                     \
  X(void, glActiveTexture, (unsigned))                                                                        \
  X(void, glAttachShader, (unsigned, unsigned))                                                               \
  X(void, glBindAttribLocation, (unsigned, unsigned, const char *))                                           \
  X(void, glBindBuffer, (unsigned, unsigned))                                                                 \
  X(void, glBindFramebuffer, (unsigned, unsigned))                                                            \
  X(void, glBindRenderbuffer, (unsigned, unsigned))                                                           \
  X(void, glBindTexture, (unsigned, unsigned))                                                                \
  X(void, glBlendColor, (float, float, float, float))                                                         \
  X(void, glBlendEquationSeparate, (unsigned, unsigned))                                                      \
  X(void, glBlendFuncSeparate, (unsigned, unsigned, unsigned, unsigned))                                      \
  X(void, glBufferData, (unsigned, intptr_t, const void *, unsigned))                                         \
  X(unsigned, glCheckFramebufferStatus, (unsigned))                                                           \
  X(void, glClear, (unsigned))                                                                                \
  X(void, glClearColor, (float, float, float, float))                                                         \
  X(void, glClearDepthf, (float))                                                                             \
  X(void, glClearStencil, (int))                                                                              \
  X(void, glColorMask, (unsigned char, unsigned char, unsigned char, unsigned char))                          \
  X(void, glCompileShader, (unsigned))                                                                        \
  X(unsigned, glCreateProgram, (void))                                                                        \
  X(unsigned, glCreateShader, (unsigned))                                                                     \
  X(void, glCullFace, (unsigned))                                                                             \
  X(void, glDeleteBuffers, (int, const unsigned *))                                                           \
  X(void, glDeleteFramebuffers, (int, const unsigned *))                                                      \
  X(void, glDeleteProgram, (unsigned))                                                                        \
  X(void, glDeleteRenderbuffers, (int, const unsigned *))                                                     \
  X(void, glDeleteShader, (unsigned))                                                                         \
  X(void, glDeleteTextures, (int, const unsigned *))                                                          \
  X(void, glDepthFunc, (unsigned))                                                                            \
  X(void, glDepthMask, (unsigned char))                                                                       \
  X(void, glDepthRangef, (float, float))                                                                      \
  X(void, glDisable, (unsigned))                                                                              \
  X(void, glDisableVertexAttribArray, (unsigned))                                                             \
  X(void, glDrawArrays, (unsigned, int, int))                                                                 \
  X(void, glDrawElements, (unsigned, int, unsigned, const void *))                                            \
  X(void, glEnable, (unsigned))                                                                               \
  X(void, glEnableVertexAttribArray, (unsigned))                                                              \
  X(void, glFinish, (void))                                                                                   \
  X(void, glFramebufferRenderbuffer, (unsigned, unsigned, unsigned, unsigned))                                \
  X(void, glFramebufferTexture2D, (unsigned, unsigned, unsigned, unsigned, int))                              \
  X(void, glFrontFace, (unsigned))                                                                            \
  X(void, glGenBuffers, (int, unsigned *))                                                                    \
  X(void, glGenFramebuffers, (int, unsigned *))                                                               \
  X(void, glGenRenderbuffers, (int, unsigned *))                                                              \
  X(void, glGenTextures, (int, unsigned *))                                                                   \
  X(int, glGetAttribLocation, (unsigned, const char *))                                                       \
  X(unsigned, glGetError, (void))                                                                             \
  X(void, glGetIntegerv, (unsigned, int *))                                                                   \
  X(void, glGetProgramInfoLog, (unsigned, int, int *, char *))                                                \
  X(void, glGetProgramiv, (unsigned, unsigned, int *))                                                        \
  X(void, glGetShaderInfoLog, (unsigned, int, int *, char *))                                                 \
  X(void, glGetShaderiv, (unsigned, unsigned, int *))                                                         \
  X(const unsigned char *, glGetString, (unsigned))                                                           \
  X(int, glGetUniformLocation, (unsigned, const char *))                                                      \
  X(void, glLinkProgram, (unsigned))                                                                          \
  X(void, glPixelStorei, (unsigned, int))                                                                     \
  X(void, glReadPixels, (int, int, int, int, unsigned, unsigned, void *))                                     \
  X(void, glRenderbufferStorage, (unsigned, unsigned, int, int))                                              \
  X(void, glScissor, (int, int, int, int))                                                                    \
  X(void, glShaderSource, (unsigned, int, const char *const *, const int *))                                  \
  X(void, glStencilFuncSeparate, (unsigned, unsigned, int, unsigned))                                         \
  X(void, glStencilMaskSeparate, (unsigned, unsigned))                                                        \
  X(void, glStencilOpSeparate, (unsigned, unsigned, unsigned, unsigned))                                      \
  X(void, glTexImage2D, (unsigned, int, int, int, int, int, unsigned, unsigned, const void *))                \
  X(void, glTexParameteri, (unsigned, unsigned, int))                                                         \
  X(void, glTexSubImage2D, (unsigned, int, int, int, int, int, unsigned, unsigned, const void *))             \
  X(void, glUniform1i, (int, int))                                                                            \
  X(void, glUniform1fv, (int, int, const float *))                                                            \
  X(void, glUniform2fv, (int, int, const float *))                                                            \
  X(void, glUniform3fv, (int, int, const float *))                                                            \
  X(void, glUniform4fv, (int, int, const float *))                                                            \
  X(void, glUniform1iv, (int, int, const int *))                                                              \
  X(void, glUniform2iv, (int, int, const int *))                                                              \
  X(void, glUniform3iv, (int, int, const int *))                                                              \
  X(void, glUniform4iv, (int, int, const int *))                                                              \
  X(void, glUniformMatrix2fv, (int, int, unsigned char, const float *))                                       \
  X(void, glUniformMatrix3fv, (int, int, unsigned char, const float *))                                       \
  X(void, glUniformMatrix4fv, (int, int, unsigned char, const float *))                                       \
  X(void, glUseProgram, (unsigned))                                                                           \
  X(void, glVertexAttribPointer, (unsigned, int, unsigned, unsigned char, int, const void *))                 \
  X(void, glViewport, (int, int, int, int))
#define KOIGLES20__EGL_FNS(X)                                                                                 \
  X(void *, eglGetProcAddress, (const char *))                                                                \
  X(void *, eglGetCurrentContext, (void))                                                                     \
  X(void *, eglGetCurrentDisplay, (void))                                                                     \
  X(void *, eglGetCurrentSurface, (int32_t))                                                                  \
  X(void *, eglGetDisplay, (void *))                                                                          \
  X(unsigned, eglInitialize, (void *, int32_t *, int32_t *))                                                  \
  X(unsigned, eglBindAPI, (unsigned))                                                                         \
  X(unsigned, eglChooseConfig, (void *, const int32_t *, void **, int32_t, int32_t *))                        \
  X(void *, eglCreateContext, (void *, void *, void *, const int32_t *))                                      \
  X(void *, eglCreatePbufferSurface, (void *, void *, const int32_t *))                                       \
  X(unsigned, eglMakeCurrent, (void *, void *, void *, void *))                                               \
  X(unsigned, eglDestroyContext, (void *, void *))                                                            \
  X(unsigned, eglDestroySurface, (void *, void *))                                                            \
  X(unsigned, eglTerminate, (void *))                                                                         \
  X(const char *, eglQueryString, (void *, int32_t))                                                          \
  X(int32_t, eglGetError, (void))                                                                             \
  X(unsigned, eglQuerySurface, (void *, void *, int32_t, int32_t *))

struct koigles20__fns {
#define KOIGLES20__X(r, n, a) r (*n) a;
  KOIGLES20__FNS(KOIGLES20__X)
  KOIGLES20__EGL_FNS(KOIGLES20__X)
#undef KOIGLES20__X
  /* extensions (or OpenGL ES 3), when present */
  void *(*eglGetPlatformDisplayEXT)(unsigned, void *, const int32_t *);
  unsigned (*eglQueryDevicesEXT)(int32_t, void **, int32_t *);
  const char *(*eglQueryDeviceStringEXT)(void *, int32_t);
  void (*glDrawBuffersEXT)(int, const unsigned *);
  void (*glVertexAttribDivisor)(unsigned, unsigned);
  void (*glDrawArraysInstanced)(unsigned, int, int, int);
  void (*glDrawElementsInstanced)(unsigned, int, unsigned, const void *, int);
};
static struct koigles20__fns koigles20__gl;
static void *koigles20__libegl, *koigles20__libgl;
static pthread_mutex_t koigles20__load_lock = PTHREAD_MUTEX_INITIALIZER;
static int koigles20__loaded;

#ifdef __EMSCRIPTEN__
/* WebGL 1 through Emscripten's GL functions and its html5 WebGL contexts,
 * in place of EGL: a context is an EMSCRIPTEN_WEBGL_CONTEXT_HANDLE. (The
 * GL functions' wasm signatures are the ones above: every argument is an
 * i32 or an f32.) */
#include <GLES2/gl2.h>
#include <emscripten/html5_webgl.h>
#include <webgl/webgl1_ext.h>
static void *koigles20__web_proc(const char *n) {
  if (!strcmp(n, "glDrawBuffersEXT")) return (void *)&glDrawBuffersWEBGL;
  if (!strcmp(n, "glVertexAttribDivisorANGLE")) return (void *)&glVertexAttribDivisorANGLE;
  if (!strcmp(n, "glDrawArraysInstancedANGLE")) return (void *)&glDrawArraysInstancedANGLE;
  if (!strcmp(n, "glDrawElementsInstancedANGLE")) return (void *)&glDrawElementsInstancedANGLE;
  return NULL;
}
static void *koigles20__web_current(void) { return (void *)(intptr_t)emscripten_webgl_get_current_context(); }
static void *koigles20__web_display(void) { return (void *)1; }
static void *koigles20__web_surface(int32_t which) { return (void)which, NULL; }
static unsigned koigles20__web_make_current(void *d, void *s, void *s2, void *ctx) {
  (void)d, (void)s, (void)s2;
  return emscripten_webgl_make_context_current((EMSCRIPTEN_WEBGL_CONTEXT_HANDLE)(intptr_t)ctx) ==
         EMSCRIPTEN_RESULT_SUCCESS;
}
static unsigned koigles20__web_destroy_context(void *d, void *ctx) {
  (void)d;
  return emscripten_webgl_destroy_context((EMSCRIPTEN_WEBGL_CONTEXT_HANDLE)(intptr_t)ctx) == EMSCRIPTEN_RESULT_SUCCESS;
}
static unsigned koigles20__web_destroy_surface(void *d, void *s) { return (void)d, (void)s, 1; }
static int32_t koigles20__web_error(void) { return 0; }
/* A hidden canvas for Koi's own context (0: no document, as in Node). */
EM_JS(int, koigles20__web_canvas, (void), {
  if (typeof document === 'undefined') return 0;
  if (!document.getElementById('koi-gles20')) {
    var c = document.createElement('canvas');
    c.id = 'koi-gles20';
    c.width = 1;
    c.height = 1;
    c.style.display = 'none';
    (document.body || document.documentElement).appendChild(c);
  }
  return 1;
});
#endif

static koi_result koigles20__load(void) {
  pthread_mutex_lock(&koigles20__load_lock);
  koi_result r = KOI_SUCCESS;
  if (koigles20__loaded) goto done;
#ifdef __EMSCRIPTEN__
  {
    struct koigles20__fns *g = &koigles20__gl;
#define KOIGLES20__X(rt, n, a) *(void **)&g->n = (void *)&n;
    KOIGLES20__FNS(KOIGLES20__X)
#undef KOIGLES20__X
    g->eglGetProcAddress = koigles20__web_proc;
    g->eglGetCurrentContext = koigles20__web_current;
    g->eglGetCurrentDisplay = koigles20__web_display;
    g->eglGetCurrentSurface = koigles20__web_surface;
    g->eglMakeCurrent = koigles20__web_make_current;
    g->eglDestroyContext = koigles20__web_destroy_context;
    g->eglDestroySurface = koigles20__web_destroy_surface;
    g->eglGetError = koigles20__web_error;
    koigles20__loaded = 1;
  }
#else
#ifdef __APPLE__
  /* ANGLE: from KOI_ANGLE_DIR, next to the program, or on the library path */
  const char *dir = getenv("KOI_ANGLE_DIR");
  char pe[1024], pg[1024];
  snprintf(pe, sizeof pe, "%s/libEGL.dylib", dir && *dir ? dir : ".");
  snprintf(pg, sizeof pg, "%s/libGLESv2.dylib", dir && *dir ? dir : ".");
  if (!dir || !(koigles20__libgl = dlopen(pg, RTLD_NOW | RTLD_LOCAL))) koigles20__libgl = dlopen("libGLESv2.dylib", RTLD_NOW | RTLD_LOCAL);
  if (!dir || !(koigles20__libegl = dlopen(pe, RTLD_NOW | RTLD_LOCAL))) koigles20__libegl = dlopen("libEGL.dylib", RTLD_NOW | RTLD_LOCAL);
#else
  koigles20__libegl = dlopen("libEGL.so.1", RTLD_NOW | RTLD_LOCAL);
  koigles20__libgl = dlopen("libGLESv2.so.2", RTLD_NOW | RTLD_LOCAL);
#endif
  if (!koigles20__libegl || !koigles20__libgl) {
    r = koi__fail(KOI_ERROR_NO_DEVICE, "OpenGL ES 2.0: can't load %s (%s)", !koigles20__libegl ? "libEGL" : "libGLESv2",
                  dlerror());
    goto done;
  }
  struct koigles20__fns *g = &koigles20__gl;
#define KOIGLES20__X(rt, n, a)                                                                  \
  if (!(*(void **)&g->n = dlsym(koigles20__libegl, #n))) {                                       \
    r = koi__fail(KOI_ERROR_NO_DEVICE, "OpenGL ES 2.0: libEGL has no %s", #n);                    \
    goto done;                                                                                    \
  }
  KOIGLES20__EGL_FNS(KOIGLES20__X)
#undef KOIGLES20__X
#define KOIGLES20__X(rt, n, a)                                                                  \
  if (!(*(void **)&g->n = dlsym(koigles20__libgl, #n)) && !(*(void **)&g->n = g->eglGetProcAddress(#n))) { \
    r = koi__fail(KOI_ERROR_NO_DEVICE, "OpenGL ES 2.0: libGLESv2 has no %s", #n);                 \
    goto done;                                                                                    \
  }
  KOIGLES20__FNS(KOIGLES20__X)
#undef KOIGLES20__X
  *(void **)&g->eglGetPlatformDisplayEXT = g->eglGetProcAddress("eglGetPlatformDisplayEXT");
  *(void **)&g->eglQueryDevicesEXT = g->eglGetProcAddress("eglQueryDevicesEXT");
  *(void **)&g->eglQueryDeviceStringEXT = g->eglGetProcAddress("eglQueryDeviceStringEXT");
  koigles20__loaded = 1;
#endif /* __EMSCRIPTEN__ */
done:
  pthread_mutex_unlock(&koigles20__load_lock);
  return r;
}

/* Per-context state. */
typedef struct koigles20__rec {
  char kind, type[3];
  unsigned param, off, colstride, size, kt;
  int loc, loc_size, unit;
  int cube;
  int sampler; /* T: the sampler parameter, or -1 */
} koigles20__rec;
typedef struct koigles20__prog {
  const koi__kernel *vk, *fk;
  unsigned prog;
  koigles20__rec *recs[2];
  unsigned nrecs[2];
  int loc_flip, loc_fcy;
  int vid_loc, iid_loc; /* attribute locations, or -1 */
  int instanced, draw_buffers;
  struct koigles20__prog *next;
} koigles20__prog;
typedef struct koigles20__dtex { /* a data texture of an allocation */
  size_t off;
  unsigned size, kt;
  unsigned tex, gen, w, h;
  struct koigles20__dtex *next;
} koigles20__dtex;
struct koigles20__abuf { /* an allocation's GL objects */
  unsigned vbo, vgen, ibo, igen;
  int vvalid, ivalid;
  koigles20__dtex *dtex;
};
typedef struct koigles20__tinfo { /* a texture or renderbuffer Koi made */
  unsigned name, rb;
  uint32_t w, h;
  unsigned fmt;
} koigles20__tinfo;
typedef struct koigles20__fbo {
  unsigned key[KOIGLES20_MAX_COLOR_ATTACHMENTS * 3 + 2];
  unsigned fbo;
} koigles20__fbo;
struct koigles20__sampler {
  unsigned min, mag, wrap_s, wrap_t;
};
struct koigles20__ctx {
  void *dpy, *ctx, *surf;
  int owned;          /* Koi made the context (and makes it current when it draws) */
  int owns_display;
  char exts[4096];    /* GL_EXTENSIONS */
  int max_tex, max_attribs, max_vunits, max_units;
  int has_float, has_draw_buffers, has_uint, has_depth24, debug;
  unsigned float_internal; /* RGBA float textures' internal format */
  koigles20__prog *progs;
  koigles20__tinfo *tinfo;
  size_t ntinfo, cap_tinfo;
  koigles20__fbo fbos[16];
  unsigned nfbos, next_fbo;
  unsigned idx_buf, idx_cap; /* koi_avid: floats 0, 1, ... */
  unsigned inst_buf, inst_cap;
  unsigned empty_fs; /* depth-only draws' fragment shader */
};

static int koigles20__ext(const struct koigles20__ctx *gl, const char *name) {
  size_t n = strlen(name);
  for (const char *p = gl->exts; (p = strstr(p, name)); p += n)
    if ((p == gl->exts || p[-1] == ' ') && (p[n] == ' ' || p[n] == 0)) return 1;
  return 0;
}

/* Makes the context's GL context current on this thread (Koi's own), or
 * checks that it is (the program's). */
static koi_result koigles20__current(koi_context *c) {
  struct koigles20__ctx *gl = c->gl;
  const struct koigles20__fns *g = &koigles20__gl;
  if (g->eglGetCurrentContext() == gl->ctx) return KOI_SUCCESS;
  if (!gl->owned)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "OpenGL ES 2.0: the program's EGL context is not current on this thread");
  if (!g->eglMakeCurrent(gl->dpy, gl->surf, gl->surf, gl->ctx))
    return koi__fail(KOI_ERROR_INTERNAL, "OpenGL ES 2.0: eglMakeCurrent failed (0x%x; is the context current on "
                     "another thread?)", (unsigned)g->eglGetError());
  return KOI_SUCCESS;
}

#ifdef __EMSCRIPTEN__
/* WebGL 1 on a hidden canvas of Koi's own, with WebGL's extensions on. */
static koi_result koigles20__create_headless(struct koigles20__ctx *gl) {
  if (!koigles20__web_canvas()) return koi__fail(KOI_ERROR_NO_DEVICE, "OpenGL ES 2.0: WebGL needs a browser (no document)");
  EmscriptenWebGLContextAttributes a;
  emscripten_webgl_init_context_attributes(&a);
  a.majorVersion = 1, a.minorVersion = 0;
  a.alpha = 1, a.depth = 0, a.stencil = 0, a.antialias = 0, a.premultipliedAlpha = 0;
  a.enableExtensionsByDefault = 1;
  EMSCRIPTEN_WEBGL_CONTEXT_HANDLE h = emscripten_webgl_create_context("#koi-gles20", &a);
  if (h <= 0) return koi__fail(KOI_ERROR_NO_DEVICE, "OpenGL ES 2.0: no WebGL 1 context (%d)", (int)h);
  gl->dpy = (void *)1;
  gl->ctx = (void *)(intptr_t)h;
  gl->owned = 1;
  if (emscripten_webgl_make_context_current(h) != EMSCRIPTEN_RESULT_SUCCESS)
    return koi__fail(KOI_ERROR_NO_DEVICE, "OpenGL ES 2.0: can't make the WebGL context current");
  return KOI_SUCCESS;
}
#else
static koi_result koigles20__create_headless(struct koigles20__ctx *gl) {
  const struct koigles20__fns *g = &koigles20__gl;
  const char *cx = g->eglQueryString(NULL, KOIGLES20__EGL_EXTENSIONS);
  void *dpy = NULL;
  int32_t maj, min;
  /* An EGL device: with KOI_ADAPTER=cpu a software one (Mesa's llvmpipe),
   * else a hardware one, else any. (GLVND would otherwise take the first
   * vendor's.) */
  const char *sel = getenv("KOI_ADAPTER");
  int cpu = sel && !strcasecmp(sel, "cpu");
  if (cx && strstr(cx, "EGL_EXT_platform_device") && g->eglQueryDevicesEXT && g->eglQueryDeviceStringEXT &&
      g->eglGetPlatformDisplayEXT) {
    void *devs[16];
    int32_t nd = 0;
    if (g->eglQueryDevicesEXT(16, devs, &nd))
      for (int pass = 0; pass < 2 && !dpy; ++pass)
        for (int32_t i = 0; i < nd && !dpy; ++i) {
          const char *de = g->eglQueryDeviceStringEXT(devs[i], KOIGLES20__EGL_EXTENSIONS);
          int sw = de && strstr(de, "EGL_MESA_device_software") != NULL;
          if (pass == 0 && sw != cpu) continue;
          if (pass == 1 && cpu) break; /* (no software device: fails below) */
          void *d = g->eglGetPlatformDisplayEXT(KOIGLES20__EGL_PLATFORM_DEVICE_EXT, devs[i], NULL);
          if (d && g->eglInitialize(d, &maj, &min)) dpy = d;
        }
    if (cpu && !dpy) return koi__fail(KOI_ERROR_NO_DEVICE, "OpenGL ES 2.0: no software EGL device (KOI_ADAPTER=cpu)");
  }
  if (!dpy && cx && strstr(cx, "EGL_MESA_platform_surfaceless") && g->eglGetPlatformDisplayEXT)
    dpy = g->eglGetPlatformDisplayEXT(KOIGLES20__EGL_PLATFORM_SURFACELESS_MESA, NULL, NULL);
  if (!dpy || !g->eglInitialize(dpy, &maj, &min)) {
    dpy = g->eglGetDisplay(NULL);
    if (!dpy || !g->eglInitialize(dpy, &maj, &min))
      return koi__fail(KOI_ERROR_NO_DEVICE, "OpenGL ES 2.0: no EGL display (0x%x)", (unsigned)g->eglGetError());
  }
  gl->dpy = dpy;
  gl->owns_display = 1;
  g->eglBindAPI(KOIGLES20__EGL_OPENGL_ES_API);
  int32_t pb[] = {KOIGLES20__EGL_RENDERABLE_TYPE, KOIGLES20__EGL_OPENGL_ES2_BIT, KOIGLES20__EGL_SURFACE_TYPE,
                  KOIGLES20__EGL_PBUFFER_BIT, KOIGLES20__EGL_NONE};
  int32_t any[] = {KOIGLES20__EGL_RENDERABLE_TYPE, KOIGLES20__EGL_OPENGL_ES2_BIT, KOIGLES20__EGL_NONE};
  void *cfg = NULL;
  int32_t n = 0;
  int pbuffer = g->eglChooseConfig(dpy, pb, &cfg, 1, &n) && n > 0;
  if (!pbuffer && (!g->eglChooseConfig(dpy, any, &cfg, 1, &n) || n < 1))
    return koi__fail(KOI_ERROR_NO_DEVICE, "OpenGL ES 2.0: no EGL config for OpenGL ES 2.0");
  int32_t ca[] = {KOIGLES20__EGL_CONTEXT_CLIENT_VERSION, 2, KOIGLES20__EGL_NONE};
  gl->ctx = g->eglCreateContext(dpy, cfg, NULL, ca);
  if (!gl->ctx) return koi__fail(KOI_ERROR_NO_DEVICE, "OpenGL ES 2.0: eglCreateContext failed (0x%x)", (unsigned)g->eglGetError());
  if (pbuffer) {
    int32_t sa[] = {KOIGLES20__EGL_WIDTH, 1, KOIGLES20__EGL_HEIGHT, 1, KOIGLES20__EGL_NONE};
    gl->surf = g->eglCreatePbufferSurface(dpy, cfg, sa);
  }
  gl->owned = 1;
  if (!g->eglMakeCurrent(dpy, gl->surf, gl->surf, gl->ctx))
    return koi__fail(KOI_ERROR_NO_DEVICE, "OpenGL ES 2.0: eglMakeCurrent failed (0x%x)", (unsigned)g->eglGetError());
  return KOI_SUCCESS;
}
#endif

static void koigles20__release(struct koigles20__ctx *gl) {
  const struct koigles20__fns *g = &koigles20__gl;
  if (gl->owned) {
    if (g->eglGetCurrentContext() == gl->ctx) g->eglMakeCurrent(gl->dpy, NULL, NULL, NULL);
    if (gl->surf) g->eglDestroySurface(gl->dpy, gl->surf);
    if (gl->ctx) g->eglDestroyContext(gl->dpy, gl->ctx);
  }
  free(gl->tinfo);
  free(gl);
}

koi_result koigles20_init(koi_context **out) {
  if (out) *out = NULL;
  koi_result r = koigles20__load();
  if (r != KOI_SUCCESS) return r;
  const struct koigles20__fns *g = &koigles20__gl;
  struct koigles20__ctx *gl = calloc(1, sizeof *gl);
  if (!gl) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  if (g->eglGetCurrentContext()) {
    gl->dpy = g->eglGetCurrentDisplay();
    gl->ctx = g->eglGetCurrentContext();
    gl->surf = g->eglGetCurrentSurface(KOIGLES20__EGL_DRAW);
  } else if ((r = koigles20__create_headless(gl)) != KOI_SUCCESS) {
    koigles20__release(gl);
    return r;
  }
#ifdef __EMSCRIPTEN__
  if (!gl->owned) /* the program's context: the extensions Koi uses */
    for (const char *const *x = (const char *const[]){"OES_texture_float", "ANGLE_instanced_arrays", "WEBGL_draw_buffers",
                                                        "EXT_frag_depth", "OES_element_index_uint",
                                                        "OES_standard_derivatives", NULL};
         *x; ++x)
      emscripten_webgl_enable_extension((EMSCRIPTEN_WEBGL_CONTEXT_HANDLE)(intptr_t)gl->ctx, *x);
#endif
  const char *e = (const char *)g->glGetString(KOIGLES20__EXTENSIONS);
  snprintf(gl->exts, sizeof gl->exts, "%s", e ? e : "");
  const char *ver = (const char *)g->glGetString(KOIGLES20__VERSION);
  int es3 = ver && strncmp(ver, "OpenGL ES ", 10) == 0 && ver[10] >= '3';
  g->glGetIntegerv(KOIGLES20__MAX_TEXTURE_SIZE, &gl->max_tex);
  g->glGetIntegerv(KOIGLES20__MAX_VERTEX_ATTRIBS, &gl->max_attribs);
  g->glGetIntegerv(KOIGLES20__MAX_VERTEX_TEXTURE_IMAGE_UNITS, &gl->max_vunits);
  g->glGetIntegerv(KOIGLES20__MAX_COMBINED_TEXTURE_IMAGE_UNITS, &gl->max_units);
  gl->has_float = koigles20__ext(gl, "GL_OES_texture_float") || es3;
  gl->float_internal = es3 ? 0x8814u /* GL_RGBA32F */ : KOIGLES20__RGBA;
  gl->has_draw_buffers = koigles20__ext(gl, "GL_EXT_draw_buffers") || koigles20__ext(gl, "GL_WEBGL_draw_buffers");
  gl->has_uint = koigles20__ext(gl, "GL_OES_element_index_uint") || es3;
  gl->has_depth24 = koigles20__ext(gl, "GL_OES_packed_depth_stencil") || es3;
  gl->debug = getenv("KOI_DEBUG") != NULL;
  struct koigles20__fns *gm = &koigles20__gl;
  *(void **)&gm->glDrawBuffersEXT = g->eglGetProcAddress("glDrawBuffersEXT");
  const char *inst = koigles20__ext(gl, "GL_ANGLE_instanced_arrays") ? "ANGLE"
                     : koigles20__ext(gl, "GL_EXT_instanced_arrays") ? "EXT" : es3 ? "" : NULL;
  if (inst) {
    char n[64];
    snprintf(n, sizeof n, "glVertexAttribDivisor%s", inst);
    *(void **)&gm->glVertexAttribDivisor = g->eglGetProcAddress(n);
    snprintf(n, sizeof n, "glDrawArraysInstanced%s", inst);
    *(void **)&gm->glDrawArraysInstanced = g->eglGetProcAddress(n);
    snprintf(n, sizeof n, "glDrawElementsInstanced%s", inst);
    *(void **)&gm->glDrawElementsInstanced = g->eglGetProcAddress(n);
  }
  koi_context *c;
  if ((r = koi_init_host(&c)) != KOI_SUCCESS) {
    koigles20__release(gl);
    return r;
  }
  c->gl = gl;
  if (getenv("KOI_DEBUG"))
    fprintf(stderr, "koi: OpenGL ES 2.0: %s (%s)%s\n", (const char *)g->glGetString(KOIGLES20__RENDERER), ver ? ver : "?",
            gl->owned ? ", headless" : "");
  if (out) *out = c;
  return KOI_SUCCESS;
}

void *koigles20_context_get_egl_display(koi_context *c) { return c && c->gl ? c->gl->dpy : NULL; }
void *koigles20_context_get_egl_context(koi_context *c) { return c && c->gl ? c->gl->ctx : NULL; }
int koigles20_has_extension(const char *name) {
  koi_result r;
  koi_context *c = koi__current(&r);
  return c && c->gl && name && koigles20__ext(c->gl, name);
}

static void koigles20__free_abuf(koi_context *c, koi__alloc *a) {
  struct koigles20__abuf *b = a->gl;
  a->gl = NULL;
  const struct koigles20__fns *g = &koigles20__gl;
  int cur = koigles20__current(c) == KOI_SUCCESS; /* (else the GL objects go with the context) */
  if (cur && b->vbo) g->glDeleteBuffers(1, &b->vbo);
  if (cur && b->ibo) g->glDeleteBuffers(1, &b->ibo);
  for (koigles20__dtex *d = b->dtex, *n; d; d = n) {
    n = d->next;
    if (cur) g->glDeleteTextures(1, &d->tex);
    free(d);
  }
  free(b);
}

static void koigles20__destroy(koi_context *c) {
  struct koigles20__ctx *gl = c->gl;
  const struct koigles20__fns *g = &koigles20__gl;
  int cur = koigles20__current(c) == KOI_SUCCESS;
  for (size_t i = 0; i < c->nallocs; ++i)
    if (c->allocs[i].gl) koigles20__free_abuf(c, &c->allocs[i]);
  for (koigles20__prog *p = gl->progs, *n; p; p = n) {
    n = p->next;
    if (cur) g->glDeleteProgram(p->prog);
    free(p->recs[0]);
    free(p->recs[1]);
    free(p);
  }
  for (unsigned i = 0; cur && i < gl->nfbos; ++i) g->glDeleteFramebuffers(1, &gl->fbos[i].fbo);
  if (cur && gl->idx_buf) g->glDeleteBuffers(1, &gl->idx_buf);
  if (cur && gl->inst_buf) g->glDeleteBuffers(1, &gl->inst_buf);
  if (cur && gl->empty_fs) g->glDeleteShader(gl->empty_fs);
  c->gl = NULL;
  koigles20__release(gl);
}

/* ---- shaders and programs */
static const koi__kcode *koigles20__code(const koi__kernel *k, koi_result *r) {
  if (!k->gles) {
    *r = koi__fail(KOI_ERROR_UNSUPPORTED, "shader %s was not compiled for OpenGL ES 2.0 (see koicc --koi-backends)",
                   k->name);
    return NULL;
  }
  if (k->gles->flags & KOI__BROKEN) {
    *r = koi__fail(KOI_ERROR_UNSUPPORTED, "shader %s is not available on OpenGL ES 2.0: %s", k->name, k->gles->body);
    return NULL;
  }
  return k->gles;
}
static koi_result koigles20__check(const koi__kernel *k) {
  koi_result r = KOI_SUCCESS;
  koigles20__code(k, &r);
  return r;
}

static unsigned koigles20__shader(unsigned type, const char *src, const char *name, koi_result *r) {
  const struct koigles20__fns *g = &koigles20__gl;
  unsigned s = g->glCreateShader(type);
  g->glShaderSource(s, 1, &src, NULL);
  g->glCompileShader(s);
  int ok = 0;
  g->glGetShaderiv(s, KOIGLES20__COMPILE_STATUS, &ok);
  if (!ok) {
    char log[2048] = "";
    g->glGetShaderInfoLog(s, sizeof log, NULL, log);
    *r = koi__fail(KOI_ERROR_INVALID_KERNEL, "shader %s: GLSL ES compilation failed: %s", name, log);
    if (getenv("KOI_DEBUG")) fprintf(stderr, "%s\n", src);
    g->glDeleteShader(s);
    return 0;
  }
  return s;
}


/* Parses a shader's binding records and finds their uniforms in prog. */
static koi_result koigles20__parse(const koi__kernel *k, unsigned prog, koigles20__rec **out, unsigned *n, int *inst,
                                   int *db) {
  const struct koigles20__fns *g = &koigles20__gl;
  unsigned cap = 0;
  *out = NULL;
  *n = 0;
  for (const char *p = k->gles->decls; p && *p;) {
    const char *e = strchr(p, '\n');
    size_t len = e ? (size_t)(e - p) : strlen(p);
    char line[512], name[440], t[8];
    if (len >= sizeof line) return koi__fail(KOI_ERROR_INTERNAL, "shader %s: binding record too long", k->name);
    memcpy(line, p, len);
    line[len] = 0;
    p = e ? e + 1 : p + len;
    if (line[0] == 'N') *inst = 1;
    if (line[0] == 'B') *db = 1;
    if (line[0] != 'U' && line[0] != 'D' && line[0] != 'T') continue;
    if (*n == cap) {
      cap = cap ? 2 * cap : 16;
      koigles20__rec *x = realloc(*out, cap * sizeof *x);
      if (!x) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
      *out = x;
    }
    koigles20__rec *rc = &(*out)[*n];
    memset(rc, 0, sizeof *rc);
    rc->kind = line[0];
    rc->loc = rc->loc_size = rc->unit = rc->sampler = -1;
    int ok;
    if (line[0] == 'U') ok = sscanf(line, "U %u %u %7s %u %439s", &rc->param, &rc->off, t, &rc->colstride, name) == 5;
    else if (line[0] == 'D') ok = sscanf(line, "D %u %u %u %439s", &rc->param, &rc->size, &rc->kt, name) == 4;
    else ok = sscanf(line, "T %u %d %7s %439s", &rc->param, &rc->sampler, t, name) == 4;
    if (!ok || rc->param >= k->nparams || (rc->sampler >= 0 && (unsigned)rc->sampler >= k->nparams))
      return koi__fail(KOI_ERROR_INTERNAL, "shader %s: bad binding record '%s'", k->name, line);
    if (line[0] == 'U') memcpy(rc->type, t, 2), rc->type[2] = 0;
    if (line[0] == 'T') rc->cube = t[0] == 'c';
    rc->loc = g->glGetUniformLocation(prog, name);
    if (line[0] == 'D') {
      char sz[460];
      snprintf(sz, sizeof sz, "%s_size", name);
      rc->loc_size = g->glGetUniformLocation(prog, sz);
    }
    ++*n;
  }
  return KOI_SUCCESS;
}

/* The program for a vertex and a fragment shader (NULL: depth only). */
static koigles20__prog *koigles20__program(koi_context *c, const koi__kernel *vk, const koi__kernel *fk, koi_result *r) {
  struct koigles20__ctx *gl = c->gl;
  const struct koigles20__fns *g = &koigles20__gl;
  for (koigles20__prog *p = gl->progs; p; p = p->next)
    if (p->vk == vk && p->fk == fk) return p;
  const koi__kcode *vc = koigles20__code(vk, r), *fc = fk ? koigles20__code(fk, r) : NULL;
  if (!vc || (fk && !fc)) return NULL;
  koigles20__prog *p = calloc(1, sizeof *p);
  if (!p) {
    *r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  p->vk = vk;
  p->fk = fk;
  unsigned vs = koigles20__shader(KOIGLES20__VERTEX_SHADER, vc->body, vk->name, r), fs = 0;
  if (vs && fc) fs = koigles20__shader(KOIGLES20__FRAGMENT_SHADER, fc->body, fk->name, r);
  else if (vs) {
    if (!gl->empty_fs)
      gl->empty_fs = koigles20__shader(KOIGLES20__FRAGMENT_SHADER, "#version 100\nprecision mediump float;\nvoid main() "
                                       "{ gl_FragColor = vec4(0.0); }\n", "(depth only)", r);
    fs = gl->empty_fs;
  }
  if (!vs || !fs) {
    if (vs) g->glDeleteShader(vs);
    if (fs && fs != gl->empty_fs) g->glDeleteShader(fs);
    free(p);
    return NULL;
  }
  p->prog = g->glCreateProgram();
  g->glAttachShader(p->prog, vs);
  g->glAttachShader(p->prog, fs);
  /* attribute records at their locations, then the index attributes */
  unsigned maxloc = 0;
  for (unsigned i = 0; i < vk->nparams; ++i)
    for (unsigned a = 0; a < vk->params[i].nattrs; ++a) {
      char n[32];
      unsigned loc = vk->params[i].attrs[a].location;
      snprintf(n, sizeof n, "ka_%u", loc);
      g->glBindAttribLocation(p->prog, loc, n);
      if (loc + 1 > maxloc) maxloc = loc + 1;
    }
  g->glBindAttribLocation(p->prog, maxloc, "koi_avid");
  g->glBindAttribLocation(p->prog, maxloc + 1, "koi_aiid");
  g->glLinkProgram(p->prog);
  g->glDeleteShader(vs);
  if (fs != gl->empty_fs) g->glDeleteShader(fs);
  int ok = 0;
  g->glGetProgramiv(p->prog, KOIGLES20__LINK_STATUS, &ok);
  if (!ok) {
    char log[2048] = "";
    g->glGetProgramInfoLog(p->prog, sizeof log, NULL, log);
    *r = koi__fail(KOI_ERROR_INVALID_KERNEL, "shaders %s and %s: GLSL ES linking failed: %s", vk->name,
                   fk ? fk->name : "(depth only)", log);
    g->glDeleteProgram(p->prog);
    free(p);
    return NULL;
  }
  if ((int)maxloc + 2 > gl->max_attribs) {
    *r = koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "shader %s: more vertex attributes than the device's %d", vk->name,
                   gl->max_attribs);
    g->glDeleteProgram(p->prog);
    free(p);
    return NULL;
  }
  p->vid_loc = g->glGetAttribLocation(p->prog, "koi_avid");
  p->iid_loc = g->glGetAttribLocation(p->prog, "koi_aiid");
  p->loc_flip = g->glGetUniformLocation(p->prog, "koi_flip");
  p->loc_fcy = g->glGetUniformLocation(p->prog, "koi_fcy");
  *r = koigles20__parse(vk, p->prog, &p->recs[0], &p->nrecs[0], &p->instanced, &p->draw_buffers);
  if (*r == KOI_SUCCESS && fk) *r = koigles20__parse(fk, p->prog, &p->recs[1], &p->nrecs[1], &p->instanced, &p->draw_buffers);
  /* texture units: the vertex shader's, then the fragment shader's */
  int unit = 0, vunits = 0;
  g->glUseProgram(p->prog);
  for (int st = 0; st < 2 && *r == KOI_SUCCESS; ++st)
    for (unsigned i = 0; i < p->nrecs[st]; ++i) {
      koigles20__rec *rc = &p->recs[st][i];
      if (rc->kind == 'U') continue;
      rc->unit = unit++;
      if (!st) ++vunits;
      if (rc->loc >= 0) g->glUniform1i(rc->loc, rc->unit);
    }
  if (*r == KOI_SUCCESS && (unit > gl->max_units || vunits > gl->max_vunits))
    *r = koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "shaders %s and %s: %d textures (%d in the vertex shader), but the device "
                   "has %d (%d in vertex shaders)", vk->name, fk ? fk->name : "-", unit, vunits, gl->max_units,
                   gl->max_vunits);
  if (*r == KOI_SUCCESS && p->draw_buffers && !(gl->has_draw_buffers && koigles20__gl.glDrawBuffersEXT))
    *r = koi__fail(KOI_ERROR_UNSUPPORTED, "shader %s writes several targets, which needs EXT_draw_buffers", fk->name);
  if (*r != KOI_SUCCESS) {
    g->glDeleteProgram(p->prog);
    free(p->recs[0]);
    free(p->recs[1]);
    free(p);
    return NULL;
  }
  p->next = gl->progs;
  gl->progs = p;
  return p;
}

/* Where parameter i's argument is: its ordinal among the pointers or the handles. */
static unsigned koigles20__ord(const koi__kernel *k, unsigned i, int handles) {
  unsigned n = 0;
  for (unsigned j = 0; j < i; ++j) {
    unsigned kd = k->params[j].kind;
    int h = kd == KOI__PARAM_TEXTURE || kd == KOI__PARAM_STORAGE_TEXTURE || kd == KOI__PARAM_SAMPLER;
    int pt = kd == KOI__PARAM_BUFFER || kd == KOI__PARAM_VERTEX || kd == KOI__PARAM_INSTANCE;
    if (handles ? h : pt) ++n;
  }
  return n;
}

static struct koigles20__abuf *koigles20__abuf(koi__alloc *a, koi_result *r) {
  if (!a->gl && !(a->gl = calloc(1, sizeof *a->gl))) *r = koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  return a->gl;
}

/* The bytes of parameter i's value (by-value) or of the memory it points
 * to, from offset off, n of them. */
static const unsigned char *koigles20__bytes(koi_context *c, const koi__kernel *k, const koi__shader_call *s, unsigned i,
                                             size_t off, size_t n, koi_result *r) {
  const koi__param *q = &k->params[i];
  if (q->kind == KOI__PARAM_SCALAR) {
    if (off + n > q->size) {
      *r = koi__fail(KOI_ERROR_INTERNAL, "shader %s: uniform outside parameter %s", k->name, q->name);
      return NULL;
    }
    return s->args + q->offset + off;
  }
  const unsigned char *p = s->ptrs[koigles20__ord(k, i, 0)];
  size_t ao;
  koi__alloc *a = koi__lookup(c, p, &ao);
  if (!a) {
    *r = koi__fail(KOI_ERROR_INVALID_VALUE, "shader %s: %s (%p) is not a device pointer", k->name, q->name, (void *)p);
    return NULL;
  }
  if (ao + off + n > a->size) {
    *r = koi__fail(KOI_ERROR_INVALID_VALUE, "shader %s: %s reads past the end of its allocation (%zu bytes from offset "
                   "%zu of %zu)", k->name, q->name, off + n, ao, a->size);
    return NULL;
  }
  return p + off;
}

static void koigles20__set_uniform(const koigles20__rec *rc, const unsigned char *p) {
  const struct koigles20__fns *g = &koigles20__gl;
  float f[16];
  int iv[4];
  unsigned n = rc->type[1] ? (unsigned)(rc->type[1] - '0') : 1;
  switch (rc->type[0]) {
  case 'f': case 'v':
    memcpy(f, p, 4 * n);
    (n == 1 ? g->glUniform1fv : n == 2 ? g->glUniform2fv : n == 3 ? g->glUniform3fv : g->glUniform4fv)(rc->loc, 1, f);
    break;
  case 'i':
    memcpy(iv, p, 4 * n);
    (n == 1 ? g->glUniform1iv : n == 2 ? g->glUniform2iv : n == 3 ? g->glUniform3iv : g->glUniform4iv)(rc->loc, 1, iv);
    break;
  case 'b': g->glUniform1i(rc->loc, p[0] != 0); break;
  case 'm':
    for (unsigned cl = 0; cl < n; ++cl) memcpy(f + cl * n, p + cl * rc->colstride, 4 * n);
    (n == 2 ? g->glUniformMatrix2fv : n == 3 ? g->glUniformMatrix3fv : g->glUniformMatrix4fv)(rc->loc, 1, 0, f);
    break;
  }
}
static size_t koigles20__leaf_size(const koigles20__rec *rc) {
  unsigned n = rc->type[1] ? (unsigned)(rc->type[1] - '0') : 1;
  return rc->type[0] == 'b' ? 1 : rc->type[0] == 'm' ? (n - 1) * rc->colstride + 4 * n : 4 * n;
}

/* A data texture: the memory from p to the end of its allocation. */
static koi_result koigles20__data_texture(koi_context *c, const koigles20__rec *rc, const koi__kernel *k, const void *p,
                                          unsigned *tex, float size[2]) {
  struct koigles20__ctx *gl = c->gl;
  const struct koigles20__fns *g = &koigles20__gl;
  koi_result r = KOI_SUCCESS;
  size_t off;
  koi__alloc *a = koi__lookup(c, p, &off);
  if (!a) return koi__fail(KOI_ERROR_INVALID_VALUE, "shader %s: %s (%p) is not a device pointer", k->name,
                           k->params[rc->param].name, p);
  if (!gl->has_float)
    return koi__fail(KOI_ERROR_UNSUPPORTED, "shader %s indexes %s, which is read from a float texture: that needs "
                     "OES_texture_float", k->name, k->params[rc->param].name);
  struct koigles20__abuf *b = koigles20__abuf(a, &r);
  if (!b) return r;
  koigles20__dtex *d = b->dtex;
  while (d && (d->off != off || d->size != rc->size || d->kt != rc->kt)) d = d->next;
  if (!d) {
    if (!(d = calloc(1, sizeof *d))) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    d->off = off, d->size = rc->size, d->kt = rc->kt;
    d->gen = a->gen + 1; /* (not uploaded) */
    g->glGenTextures(1, &d->tex);
    g->glBindTexture(KOIGLES20__TEXTURE_2D, d->tex);
    g->glTexParameteri(KOIGLES20__TEXTURE_2D, KOIGLES20__TEXTURE_MIN_FILTER, KOIGLES20__NEAREST);
    g->glTexParameteri(KOIGLES20__TEXTURE_2D, KOIGLES20__TEXTURE_MAG_FILTER, KOIGLES20__NEAREST);
    g->glTexParameteri(KOIGLES20__TEXTURE_2D, KOIGLES20__TEXTURE_WRAP_S, KOIGLES20__CLAMP_TO_EDGE);
    g->glTexParameteri(KOIGLES20__TEXTURE_2D, KOIGLES20__TEXTURE_WRAP_T, KOIGLES20__CLAMP_TO_EDGE);
    d->next = b->dtex;
    b->dtex = d;
  }
  if (d->gen != a->gen) {
    size_t ne = (a->size - off) / rc->size, texels = ne * rc->kt;
    if (!texels) texels = 1;
    size_t w = texels < (size_t)gl->max_tex ? texels : (size_t)gl->max_tex, h = (texels + w - 1) / w;
    if (h > (size_t)gl->max_tex)
      return koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "shader %s: %s has %zu elements, more than a %dx%d float texture holds",
                       k->name, k->params[rc->param].name, ne, gl->max_tex, gl->max_tex);
    float *buf = calloc(w * h * 4, sizeof(float));
    if (!buf) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    if (rc->size == rc->kt * 16) memcpy(buf, p, ne * rc->size);
    else
      for (size_t e = 0; e < ne; ++e) memcpy((char *)buf + e * rc->kt * 16, (const char *)p + e * rc->size, rc->size);
    g->glBindTexture(KOIGLES20__TEXTURE_2D, d->tex);
    g->glPixelStorei(KOIGLES20__UNPACK_ALIGNMENT, 4);
    g->glTexImage2D(KOIGLES20__TEXTURE_2D, 0, gl->float_internal, (int)w, (int)h, 0, KOIGLES20__RGBA, KOIGLES20__FLOAT,
                    buf);
    free(buf);
    d->w = (unsigned)w, d->h = (unsigned)h, d->gen = a->gen;
  }
  *tex = d->tex;
  size[0] = (float)d->w, size[1] = (float)d->h;
  return KOI_SUCCESS;
}

/* The GL buffer holding allocation memory p (index: as indices), and p's offset in it. */
static koi_result koigles20__buffer(koi_context *c, const void *p, int index, const char *what, unsigned *buf,
                                    size_t *off) {
  const struct koigles20__fns *g = &koigles20__gl;
  koi_result r = KOI_SUCCESS;
  koi__alloc *a = koi__lookup(c, p, off);
  if (!a) return koi__fail(KOI_ERROR_INVALID_VALUE, "koigles20_draw: %s (%p) is not a device pointer", what, p);
  struct koigles20__abuf *b = koigles20__abuf(a, &r);
  if (!b) return r;
  unsigned *name = index ? &b->ibo : &b->vbo, *gen = index ? &b->igen : &b->vgen;
  int *valid = index ? &b->ivalid : &b->vvalid;
  unsigned target = index ? KOIGLES20__ELEMENT_ARRAY_BUFFER : KOIGLES20__ARRAY_BUFFER;
  if (!*name) g->glGenBuffers(1, name);
  g->glBindBuffer(target, *name);
  if (!*valid || *gen != a->gen) {
    g->glBufferData(target, (intptr_t)(a->size ? a->size : 4), (const void *)a->addr, KOIGLES20__STATIC_DRAW);
    *valid = 1;
    *gen = a->gen;
  }
  *buf = *name;
  return KOI_SUCCESS;
}

/* A buffer of the floats 0, 1, ..., n - 1 (the koi_avid and koi_aiid attributes). */
static void koigles20__counting(unsigned *buf, unsigned *cap, uint64_t n) {
  const struct koigles20__fns *g = &koigles20__gl;
  if (!*buf) g->glGenBuffers(1, buf);
  g->glBindBuffer(KOIGLES20__ARRAY_BUFFER, *buf);
  if (n <= *cap) return;
  uint64_t m = 1024;
  while (m < n) m *= 2;
  float *v = malloc(m * sizeof *v);
  if (!v) return;
  for (uint64_t i = 0; i < m; ++i) v[i] = (float)i;
  g->glBufferData(KOIGLES20__ARRAY_BUFFER, (intptr_t)(m * sizeof *v), v, KOIGLES20__STATIC_DRAW);
  free(v);
  *cap = (unsigned)m;
}

static koigles20__tinfo *koigles20__tinfo_of(struct koigles20__ctx *gl, unsigned name, int rb) {
  for (size_t i = 0; i < gl->ntinfo; ++i)
    if ((rb ? gl->tinfo[i].rb : gl->tinfo[i].name) == name && name) return &gl->tinfo[i];
  return NULL;
}

/* The framebuffer for a draw's targets, and their size. */
static koi_result koigles20__target(koi_context *c, const koigles20_draw_config *cfg, unsigned *ncolor, unsigned *fbo,
                                    uint32_t *w, uint32_t *h) {
  struct koigles20__ctx *gl = c->gl;
  const struct koigles20__fns *g = &koigles20__gl;
  koigles20__fbo e;
  memset(&e, 0, sizeof e);
  unsigned n = 0;
  while (n < KOIGLES20_MAX_COLOR_ATTACHMENTS && cfg->color[n].texture) {
    e.key[3 * n] = cfg->color[n].texture, e.key[3 * n + 1] = cfg->color[n].level, e.key[3 * n + 2] = cfg->color[n].face + 1;
    ++n;
  }
  e.key[3 * KOIGLES20_MAX_COLOR_ATTACHMENTS] = cfg->depth.renderbuffer;
  e.key[3 * KOIGLES20_MAX_COLOR_ATTACHMENTS + 1] = cfg->depth.has_stencil;
  *ncolor = n;
  if (n > 1 && !(gl->has_draw_buffers && g->glDrawBuffersEXT))
    return koi__fail(KOI_ERROR_UNSUPPORTED, "koigles20_draw: several color targets need EXT_draw_buffers");
  /* the size */
  *w = *h = 0;
  if (n) {
    const koigles20_color_attachment *a = &cfg->color[0];
    koigles20__tinfo *t = koigles20__tinfo_of(gl, a->texture, 0);
    *w = a->width ? a->width : t ? (t->w >> a->level ? t->w >> a->level : 1) : 0;
    *h = a->height ? a->height : t ? (t->h >> a->level ? t->h >> a->level : 1) : 0;
  } else if (cfg->depth.renderbuffer) {
    koigles20__tinfo *t = koigles20__tinfo_of(gl, cfg->depth.renderbuffer, 1);
    if (t) *w = t->w, *h = t->h;
  }
  if (!*w && !cfg->viewport.width)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koigles20_draw: the target's size is unknown (give the color "
                     "attachment's width and height for textures Koi didn't make)");
  if (!*w) *w = (uint32_t)(cfg->viewport.x + cfg->viewport.width), *h = (uint32_t)(cfg->viewport.y + cfg->viewport.height);
  for (unsigned i = 0; i < gl->nfbos; ++i)
    if (!memcmp(gl->fbos[i].key, e.key, sizeof e.key)) {
      *fbo = gl->fbos[i].fbo;
      g->glBindFramebuffer(KOIGLES20__FRAMEBUFFER, *fbo);
      return KOI_SUCCESS;
    }
  g->glGenFramebuffers(1, &e.fbo);
  g->glBindFramebuffer(KOIGLES20__FRAMEBUFFER, e.fbo);
  unsigned bufs[KOIGLES20_MAX_COLOR_ATTACHMENTS];
  for (unsigned i = 0; i < n; ++i) {
    const koigles20_color_attachment *a = &cfg->color[i];
    koigles20__tinfo *t = koigles20__tinfo_of(gl, a->texture, 0);
    int cube = a->face || (t && t->rb == ~0u); /* (rb ~0u marks Koi's cube textures) */
    g->glFramebufferTexture2D(KOIGLES20__FRAMEBUFFER, KOIGLES20__COLOR_ATTACHMENT0 + i,
                              cube ? KOIGLES20__TEXTURE_CUBE_MAP_POSITIVE_X + a->face : KOIGLES20__TEXTURE_2D, a->texture,
                              (int)a->level);
    bufs[i] = KOIGLES20__COLOR_ATTACHMENT0 + i;
  }
  if (cfg->depth.renderbuffer) {
    koigles20__tinfo *t = koigles20__tinfo_of(gl, cfg->depth.renderbuffer, 1);
    if (!t || t->fmt != KOIGLES20__STENCIL_INDEX8)
      g->glFramebufferRenderbuffer(KOIGLES20__FRAMEBUFFER, KOIGLES20__DEPTH_ATTACHMENT, KOIGLES20__RENDERBUFFER,
                                   cfg->depth.renderbuffer);
    if (cfg->depth.has_stencil && (!t || t->fmt != KOIGLES20__DEPTH_COMPONENT16))
      g->glFramebufferRenderbuffer(KOIGLES20__FRAMEBUFFER, KOIGLES20__STENCIL_ATTACHMENT, KOIGLES20__RENDERBUFFER,
                                   cfg->depth.renderbuffer);
  }
  if (n > 1) g->glDrawBuffersEXT((int)n, bufs);
  unsigned st = g->glCheckFramebufferStatus(KOIGLES20__FRAMEBUFFER);
  if (st != KOIGLES20__FRAMEBUFFER_COMPLETE) {
    g->glBindFramebuffer(KOIGLES20__FRAMEBUFFER, 0);
    g->glDeleteFramebuffers(1, &e.fbo);
    return koi__fail(KOI_ERROR_UNSUPPORTED, "koigles20_draw: the targets don't make a complete framebuffer (0x%x; "
                     "OpenGL ES 2.0 renders to RGBA and RGB 8-bit textures, and float ones with "
                     "EXT_color_buffer_float)", st);
  }
  if (gl->nfbos == sizeof gl->fbos / sizeof *gl->fbos) { /* round robin */
    unsigned v = gl->next_fbo++ % gl->nfbos;
    g->glDeleteFramebuffers(1, &gl->fbos[v].fbo);
    gl->fbos[v] = e;
  } else
    gl->fbos[gl->nfbos++] = e;
  *fbo = e.fbo;
  return KOI_SUCCESS;
}
static void koigles20__drop_fbos(struct koigles20__ctx *gl, unsigned name) {
  const struct koigles20__fns *g = &koigles20__gl;
  for (unsigned i = 0; i < gl->nfbos;) {
    int uses = 0;
    for (unsigned j = 0; j < KOIGLES20_MAX_COLOR_ATTACHMENTS; ++j) uses |= gl->fbos[i].key[3 * j] == name;
    uses |= gl->fbos[i].key[3 * KOIGLES20_MAX_COLOR_ATTACHMENTS] == name;
    if (!uses) {
      ++i;
      continue;
    }
    g->glDeleteFramebuffers(1, &gl->fbos[i].fbo);
    gl->fbos[i] = gl->fbos[--gl->nfbos];
  }
}

static int koigles20__vformat(const char *f, int *n, unsigned *type, unsigned char *norm) {
  const char *x = strchr(f, 'x');
  *n = x ? atoi(x + 1) : 1;
  *norm = 0;
  if (!strncmp(f, "float32", 7)) *type = KOIGLES20__FLOAT;
  else if (!strncmp(f, "unorm8", 6)) *type = KOIGLES20__UNSIGNED_BYTE, *norm = 1;
  else if (!strncmp(f, "snorm8", 6)) *type = KOIGLES20__BYTE, *norm = 1;
  else if (!strncmp(f, "unorm16", 7)) *type = KOIGLES20__UNSIGNED_SHORT, *norm = 1;
  else if (!strncmp(f, "snorm16", 7)) *type = KOIGLES20__SHORT, *norm = 1;
  else return 0;
  return *n >= 1 && *n <= 4;
}

static unsigned koigles20__or(unsigned v, unsigned dflt) {
  return v == KOIGLES20_ZERO ? 0 : v ? v : dflt;
}

/* A draw: the shaders' calls are in koi__tls_draw (caller holds the lock). */
static koi_result koigles20__draw(koi_context *c, int mode, const void *cfg_) {
  struct koigles20__ctx *gl = c->gl;
  const struct koigles20__fns *g = &koigles20__gl;
  koigles20_draw_config zero;
  memset(&zero, 0, sizeof zero);
  const koigles20_draw_config *cfg = cfg_ ? cfg_ : &zero;
  int ns = mode == 2 ? 1 : 2;
  if (koi__tls_draw.n != ns) return koi__fail(KOI_ERROR_INTERNAL, "koigles20_draw: shader arguments missing");
  koi__shader_call *vs = &koi__tls_draw.call[0], *fs = ns == 2 ? &koi__tls_draw.call[1] : NULL;
  const koi__kernel *vk = vs->k, *fk = fs ? fs->k : NULL;
  if (vk->stage != KOI__STAGE_VERTEX)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koigles20_draw: %s is not a __vertex__ shader", vk->name);
  if (fk && fk->stage != KOI__STAGE_FRAGMENT)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koigles20_draw: %s is not a __fragment__ shader", fk->name);
  koi_result r = koigles20__current(c); /* (linking checks the varyings) */
  if (r != KOI_SUCCESS) return r;
  koigles20__prog *p = koigles20__program(c, vk, fk, &r);
  if (!p) return r;
  uint32_t ninst = cfg->instance_count ? cfg->instance_count : 1;
  if ((p->instanced || ninst > 1) && !(g->glVertexAttribDivisor && g->glDrawArraysInstanced))
    return koi__fail(KOI_ERROR_UNSUPPORTED, "koigles20_draw: instancing needs ANGLE_instanced_arrays, "
                     "EXT_instanced_arrays or OpenGL ES 3");
  if (mode == 1) return KOI_SUCCESS;
  /* the target */
  int prev = 0;
  g->glGetIntegerv(KOIGLES20__FRAMEBUFFER_BINDING, &prev);
  int own = cfg->color[0].texture || cfg->depth.renderbuffer;
  unsigned fbo = (unsigned)prev, ncolor = 0;
  uint32_t tw = 0, th = 0;
  float flip = -1.0f;
  if (own) {
    if ((r = koigles20__target(c, cfg, &ncolor, &fbo, &tw, &th)) != KOI_SUCCESS) return r;
  } else {
    int vp[4];
    g->glGetIntegerv(KOIGLES20__VIEWPORT, vp);
    tw = (uint32_t)(vp[0] + vp[2]), th = (uint32_t)(vp[1] + vp[3]);
#ifdef __EMSCRIPTEN__
    int sw = 0, sh = 0; /* the canvas's drawing buffer */
    if (!prev && emscripten_webgl_get_drawing_buffer_size((EMSCRIPTEN_WEBGL_CONTEXT_HANDLE)(intptr_t)gl->ctx, &sw, &sh) ==
                     EMSCRIPTEN_RESULT_SUCCESS && sw > 0 && sh > 0)
      tw = (uint32_t)sw, th = (uint32_t)sh;
#else
    int32_t sw = 0, sh = 0;
    if (!prev && gl->surf && g->eglQuerySurface(gl->dpy, gl->surf, KOIGLES20__EGL_WIDTH, &sw) &&
        g->eglQuerySurface(gl->dpy, gl->surf, KOIGLES20__EGL_HEIGHT, &sh) && sw > 0 && sh > 0)
      tw = (uint32_t)sw, th = (uint32_t)sh;
#endif
    flip = prev ? -1.0f : 1.0f; /* the window: rows from the bottom */
  }
  g->glDisable(KOIGLES20__SCISSOR_TEST);
  if (!own && (cfg->color[0].clear || cfg->depth.clear)) { /* the program's framebuffer: its own buffers */
    unsigned bits = 0;
    if (cfg->color[0].clear) {
      const double *cc = cfg->color[0].clear_color;
      g->glColorMask(1, 1, 1, 1);
      g->glClearColor((float)cc[0], (float)cc[1], (float)cc[2], (float)cc[3]);
      bits |= KOIGLES20__COLOR_BUFFER_BIT;
    }
    if (cfg->depth.clear) {
      g->glDepthMask(1);
      g->glClearDepthf((float)cfg->depth.clear_depth);
      g->glStencilMaskSeparate(KOIGLES20__FRONT_AND_BACK, 0xff);
      g->glClearStencil((int)cfg->depth.clear_stencil);
      bits |= KOIGLES20__DEPTH_BUFFER_BIT | KOIGLES20__STENCIL_BUFFER_BIT;
    }
    g->glClear(bits);
  }
  if (own) { /* clears */
    for (unsigned i = 0; i < ncolor; ++i) {
      const koigles20_color_attachment *a = &cfg->color[i];
      if (!a->clear) continue;
      unsigned bufs[KOIGLES20_MAX_COLOR_ATTACHMENTS];
      for (unsigned j = 0; j < ncolor; ++j) bufs[j] = j == i ? KOIGLES20__COLOR_ATTACHMENT0 + j : KOIGLES20__NONE;
      if (ncolor > 1) g->glDrawBuffersEXT((int)ncolor, bufs);
      g->glColorMask(1, 1, 1, 1);
      g->glClearColor((float)a->clear_color[0], (float)a->clear_color[1], (float)a->clear_color[2],
                      (float)a->clear_color[3]);
      g->glClear(KOIGLES20__COLOR_BUFFER_BIT);
    }
    if (ncolor > 1) {
      unsigned bufs[KOIGLES20_MAX_COLOR_ATTACHMENTS];
      for (unsigned j = 0; j < ncolor; ++j) bufs[j] = KOIGLES20__COLOR_ATTACHMENT0 + j;
      g->glDrawBuffersEXT((int)ncolor, bufs);
    }
    if (cfg->depth.renderbuffer && cfg->depth.clear) {
      g->glDepthMask(1);
      g->glClearDepthf((float)cfg->depth.clear_depth);
      unsigned bits = KOIGLES20__DEPTH_BUFFER_BIT;
      if (cfg->depth.has_stencil) {
        g->glStencilMaskSeparate(KOIGLES20__FRONT_AND_BACK, 0xff);
        g->glClearStencil((int)cfg->depth.clear_stencil);
        bits |= KOIGLES20__STENCIL_BUFFER_BIT;
      }
      g->glClear(bits);
    }
  }
  /* state */
  double vx = 0, vy = 0, vw = tw, vh = th;
  if (cfg->viewport.width > 0) vx = cfg->viewport.x, vy = cfg->viewport.y, vw = cfg->viewport.width, vh = cfg->viewport.height;
  g->glViewport((int)vx, (int)(flip < 0 ? vy : th - (vy + vh)), (int)vw, (int)vh);
  int dz = cfg->viewport.znear == 0 && cfg->viewport.zfar == 0;
  g->glDepthRangef(dz ? 0.0f : (float)cfg->viewport.znear, dz ? 1.0f : (float)cfg->viewport.zfar);
  if (cfg->scissor.width > 0) {
    g->glEnable(KOIGLES20__SCISSOR_TEST);
    const koigles20_scissor *s = &cfg->scissor;
    g->glScissor((int)s->x, (int)(flip < 0 ? s->y : th - (s->y + s->height)), (int)s->width, (int)s->height);
  }
  if (cfg->depth.renderbuffer || (!own && (cfg->depth.compare || cfg->depth.clear))) {
    g->glEnable(KOIGLES20__DEPTH_TEST);
    g->glDepthFunc(cfg->depth.compare ? cfg->depth.compare : KOIGLES20__LESS);
    g->glDepthMask(!cfg->depth.read_only);
  } else
    g->glDisable(KOIGLES20__DEPTH_TEST);
  if (cfg->stencil_test) {
    g->glEnable(KOIGLES20__STENCIL_TEST);
    for (int f = 0; f < 2; ++f) {
      const koigles20_stencil *s = f ? &cfg->stencil_back : &cfg->stencil_front;
      unsigned face = f ? KOIGLES20__BACK : KOIGLES20__FRONT;
      g->glStencilFuncSeparate(face, s->compare ? s->compare : KOIGLES20__ALWAYS, (int)cfg->stencil_reference,
                               s->read_mask ? s->read_mask : 0xff);
      g->glStencilOpSeparate(face, s->fail ? s->fail : KOIGLES20__KEEP, s->depth_fail ? s->depth_fail : KOIGLES20__KEEP,
                             s->pass ? s->pass : KOIGLES20__KEEP);
      g->glStencilMaskSeparate(face, s->write_mask ? s->write_mask : 0xff);
    }
  } else
    g->glDisable(KOIGLES20__STENCIL_TEST);
  const koigles20_blend *b = cfg->blend;
  if (b && b->enabled) {
    g->glEnable(KOIGLES20__BLEND);
    g->glBlendEquationSeparate(b->rgb_op ? b->rgb_op : KOIGLES20__FUNC_ADD, b->alpha_op ? b->alpha_op : KOIGLES20__FUNC_ADD);
    g->glBlendFuncSeparate(koigles20__or(b->src_rgb, KOIGLES20__ONE), koigles20__or(b->dst_rgb, KOIGLES20__ZERO),
                           koigles20__or(b->src_alpha, KOIGLES20__ONE), koigles20__or(b->dst_alpha, KOIGLES20__ZERO));
  } else
    g->glDisable(KOIGLES20__BLEND);
  unsigned wm = b && b->write_mask ? (b->write_mask == KOIGLES20_WRITE_NONE ? 0 : b->write_mask) : 15;
  if (mode == 2) wm = 0;
  g->glColorMask(wm & 1, (wm >> 1) & 1, (wm >> 2) & 1, (wm >> 3) & 1);
  g->glBlendColor(cfg->blend_constant[0], cfg->blend_constant[1], cfg->blend_constant[2], cfg->blend_constant[3]);
  if (cfg->cull_mode) {
    g->glEnable(KOIGLES20__CULL_FACE);
    g->glCullFace(cfg->cull_mode);
  } else
    g->glDisable(KOIGLES20__CULL_FACE);
  int cw = cfg->front_clockwise != 0;
  if (flip < 0) cw = !cw; /* (y is flipped: so is the winding) */
  g->glFrontFace(cw ? KOIGLES20__CW : KOIGLES20__CCW);
  /* the program and its uniforms and textures */
  g->glUseProgram(p->prog);
  if (p->loc_flip >= 0) g->glUniform1fv(p->loc_flip, 1, &flip);
  if (p->loc_fcy >= 0) {
    float fcy[2] = {flip < 0 ? 1.0f : -1.0f, flip < 0 ? 0.0f : (float)th};
    g->glUniform2fv(p->loc_fcy, 1, fcy);
  }
  for (int st = 0; st < ns && r == KOI_SUCCESS; ++st) {
    const koi__kernel *k = st ? fk : vk;
    const koi__shader_call *s = st ? fs : vs;
    for (unsigned i = 0; i < p->nrecs[st] && r == KOI_SUCCESS; ++i) {
      const koigles20__rec *rc = &p->recs[st][i];
      if (rc->kind == 'U') {
        if (rc->loc < 0) continue;
        const unsigned char *src = koigles20__bytes(c, k, s, rc->param, rc->off, koigles20__leaf_size(rc), &r);
        if (src) koigles20__set_uniform(rc, src);
      } else if (rc->kind == 'D') {
        unsigned tex = 0;
        float size[2];
        r = koigles20__data_texture(c, rc, k, s->ptrs[koigles20__ord(k, rc->param, 0)], &tex, size);
        if (r != KOI_SUCCESS) break;
        g->glActiveTexture(KOIGLES20__TEXTURE0 + (unsigned)rc->unit);
        g->glBindTexture(KOIGLES20__TEXTURE_2D, tex);
        if (rc->loc_size >= 0) g->glUniform2fv(rc->loc_size, 1, size);
      } else {
        unsigned tex = (unsigned)(uintptr_t)s->handles[koigles20__ord(k, rc->param, 1)];
        const struct koigles20__sampler *sm =
            rc->sampler >= 0 ? (const struct koigles20__sampler *)s->handles[koigles20__ord(k, (unsigned)rc->sampler, 1)]
                             : NULL;
        unsigned target = rc->cube ? KOIGLES20__TEXTURE_CUBE_MAP : KOIGLES20__TEXTURE_2D;
        g->glActiveTexture(KOIGLES20__TEXTURE0 + (unsigned)rc->unit);
        g->glBindTexture(target, tex);
        g->glTexParameteri(target, KOIGLES20__TEXTURE_MIN_FILTER, (int)(sm && sm->min ? sm->min : KOIGLES20__NEAREST));
        g->glTexParameteri(target, KOIGLES20__TEXTURE_MAG_FILTER, (int)(sm && sm->mag ? sm->mag : KOIGLES20__NEAREST));
        g->glTexParameteri(target, KOIGLES20__TEXTURE_WRAP_S, (int)(sm && sm->wrap_s ? sm->wrap_s : KOIGLES20__CLAMP_TO_EDGE));
        g->glTexParameteri(target, KOIGLES20__TEXTURE_WRAP_T, (int)(sm && sm->wrap_t ? sm->wrap_t : KOIGLES20__CLAMP_TO_EDGE));
      }
    }
  }
  /* vertex attributes */
  unsigned enabled[64], nen = 0;
  for (unsigned i = 0; i < vk->nparams && r == KOI_SUCCESS; ++i) {
    const koi__param *q = &vk->params[i];
    if (q->kind != KOI__PARAM_VERTEX && q->kind != KOI__PARAM_INSTANCE) continue;
    unsigned buf;
    size_t off;
    r = koigles20__buffer(c, vs->ptrs[koigles20__ord(vk, i, 0)], 0, q->name, &buf, &off);
    for (unsigned a = 0; a < q->nattrs && r == KOI_SUCCESS; ++a) {
      int n;
      unsigned type;
      unsigned char norm;
      if (!koigles20__vformat(q->attrs[a].format, &n, &type, &norm)) {
        r = koi__fail(KOI_ERROR_UNSUPPORTED, "koigles20_draw: vertex format %s", q->attrs[a].format);
        break;
      }
      unsigned loc = q->attrs[a].location;
      g->glEnableVertexAttribArray(loc);
      if (nen < 64) enabled[nen++] = loc;
      g->glVertexAttribPointer(loc, n, type, norm, (int)q->size, (const void *)(uintptr_t)(off + q->attrs[a].offset));
      if (g->glVertexAttribDivisor) g->glVertexAttribDivisor(loc, q->kind == KOI__PARAM_INSTANCE);
    }
  }
  /* indices */
  unsigned ibuf = 0, itype = cfg->index_type ? cfg->index_type : KOIGLES20__UNSIGNED_SHORT;
  size_t ioff = 0;
  unsigned isz = itype == KOIGLES20__UNSIGNED_INT ? 4 : itype == KOIGLES20__UNSIGNED_SHORT ? 2 : 1;
  if (r == KOI_SUCCESS && cfg->indices) {
    if (itype == KOIGLES20__UNSIGNED_INT && !gl->has_uint)
      r = koi__fail(KOI_ERROR_UNSUPPORTED, "koigles20_draw: 32-bit indices need OES_element_index_uint");
    else if ((uintptr_t)cfg->indices % isz)
      r = koi__fail(KOI_ERROR_INVALID_VALUE, "koigles20_draw: indices is not aligned to its index type");
    else
      r = koigles20__buffer(c, cfg->indices, 1, "indices", &ibuf, &ioff);
  }
  if (r == KOI_SUCCESS && p->vid_loc >= 0) { /* koi_vertex_index */
    uint64_t need = (uint64_t)cfg->first_vertex + cfg->vertex_count;
    if (cfg->indices) {
      need = 0;
      const unsigned char *ix = cfg->indices;
      for (uint32_t i = 0; i < cfg->index_count; ++i) {
        uint64_t v = isz == 4 ? ((const uint32_t *)ix)[i] : isz == 2 ? ((const uint16_t *)ix)[i] : ix[i];
        if (v + 1 > need) need = v + 1;
      }
    }
    if (need > (1u << 24))
      r = koi__fail(KOI_ERROR_LIMIT_EXCEEDED, "koigles20_draw: koi_vertex_index is a float attribute, exact to 2^24");
    else {
      koigles20__counting(&gl->idx_buf, &gl->idx_cap, need);
      unsigned loc = (unsigned)p->vid_loc;
      g->glEnableVertexAttribArray(loc);
      if (nen < 64) enabled[nen++] = loc;
      g->glVertexAttribPointer(loc, 1, KOIGLES20__FLOAT, 0, 0, 0);
      if (g->glVertexAttribDivisor) g->glVertexAttribDivisor(loc, 0);
    }
  }
  if (r == KOI_SUCCESS && p->iid_loc >= 0) { /* koi_instance_index */
    koigles20__counting(&gl->inst_buf, &gl->inst_cap, ninst);
    unsigned loc = (unsigned)p->iid_loc;
    g->glEnableVertexAttribArray(loc);
    if (nen < 64) enabled[nen++] = loc;
    g->glVertexAttribPointer(loc, 1, KOIGLES20__FLOAT, 0, 0, 0);
    if (g->glVertexAttribDivisor) g->glVertexAttribDivisor(loc, 1);
  }
  /* the draw */
  if (r == KOI_SUCCESS) {
    unsigned prim = cfg->primitive == KOIGLES20_POINTS ? KOIGLES20__POINTS : cfg->primitive ? cfg->primitive
                                                                                            : KOIGLES20__TRIANGLES;
    if (ibuf) {
      g->glBindBuffer(KOIGLES20__ELEMENT_ARRAY_BUFFER, ibuf);
      if (ninst > 1 || p->instanced)
        g->glDrawElementsInstanced(prim, (int)cfg->index_count, itype, (const void *)ioff, (int)ninst);
      else
        g->glDrawElements(prim, (int)cfg->index_count, itype, (const void *)ioff);
    } else if (ninst > 1 || p->instanced)
      g->glDrawArraysInstanced(prim, (int)cfg->first_vertex, (int)cfg->vertex_count, (int)ninst);
    else
      g->glDrawArrays(prim, (int)cfg->first_vertex, (int)cfg->vertex_count);
  }
  for (unsigned i = 0; i < nen; ++i) {
    if (g->glVertexAttribDivisor) g->glVertexAttribDivisor(enabled[i], 0);
    g->glDisableVertexAttribArray(enabled[i]);
  }
  g->glBindBuffer(KOIGLES20__ARRAY_BUFFER, 0);
  g->glBindBuffer(KOIGLES20__ELEMENT_ARRAY_BUFFER, 0);
  if (own) g->glBindFramebuffer(KOIGLES20__FRAMEBUFFER, (unsigned)prev);
  if (r == KOI_SUCCESS && gl->debug) {
    unsigned e = g->glGetError();
    if (e) r = koi__fail(KOI_ERROR_INTERNAL, "koigles20_draw: GL error 0x%x", e);
  }
  return r;
}

void koigles20__draw_start(const koigles20_draw_config *config, int mode) {
  koi__draw_start(NULL, mode);
  koi__tls_draw.gl = 1;
  koi__tls_draw.vcfg = config;
}

const koigles20_blend koigles20_blend_alpha_state = {1, 0, 0, 0x0302, 0x0303, KOIGLES20__ONE, 0x0303, 0};
const koigles20_blend koigles20_blend_additive_state = {1, 0, 0, KOIGLES20__ONE, KOIGLES20__ONE, KOIGLES20__ONE,
                                                        KOIGLES20__ONE, 0};
const koigles20_blend koigles20_blend_premultiplied_state = {1, 0, 0, KOIGLES20__ONE, 0x0303, KOIGLES20__ONE, 0x0303, 0};

/* ---- samplers and textures */
koi_result koigles20_sampler_create(const koigles20_sampler_desc *desc, koigles20_sampler *out) {
  if (!out) return koi__fail(KOI_ERROR_INVALID_VALUE, "koigles20_sampler_create: out must not be NULL");
  struct koigles20__sampler *s = calloc(1, sizeof *s);
  if (!s) return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
  if (desc) s->min = desc->min_filter, s->mag = desc->mag_filter, s->wrap_s = desc->wrap_s, s->wrap_t = desc->wrap_t;
  *out = s;
  return KOI_SUCCESS;
}
void koigles20_sampler_destroy(koigles20_sampler sampler) { free(sampler); }
WGPUSampler koigles20_sampler_handle(koigles20_sampler sampler) { return (WGPUSampler)(void *)sampler; }
WGPUTextureView koigles20_texture_handle(const koigles20_texture *t) {
  return t ? (WGPUTextureView)(uintptr_t)t->texture : NULL;
}

/* The current context, an OpenGL ES 2.0 one, locked and current. */
static koi_context *koigles20__enter(const char *what, koi_result *r) {
  koi_context *c = koi__current(r);
  if (!c) return NULL;
  if (!c->gl) {
    *r = koi__fail(KOI_ERROR_UNSUPPORTED, "%s needs an OpenGL ES 2.0 context", what);
    return NULL;
  }
  pthread_mutex_lock(&c->lock);
  if ((*r = koigles20__current(c)) != KOI_SUCCESS) {
    pthread_mutex_unlock(&c->lock);
    return NULL;
  }
  return c;
}
static int koigles20__is_depth(unsigned f) {
  return f == KOIGLES20__DEPTH_COMPONENT16 || f == KOIGLES20__STENCIL_INDEX8 || f == KOIGLES20__DEPTH24_STENCIL8_OES;
}
koi_result koigles20_texture_create(const koigles20_texture_desc *desc, koigles20_texture *out) {
  if (!desc || !out || !desc->width || !desc->height)
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koigles20_texture_create: desc (with width and height) and out are required");
  memset(out, 0, sizeof *out);
  koi_result r = KOI_SUCCESS;
  koi_context *c = koigles20__enter("koigles20_texture_create", &r);
  if (!c) return r;
  struct koigles20__ctx *gl = c->gl;
  const struct koigles20__fns *g = &koigles20__gl;
  unsigned fmt = desc->format ? desc->format : KOIGLES20__RGBA, type = desc->type ? desc->type : KOIGLES20__UNSIGNED_BYTE;
  uint32_t levels = desc->mip_levels ? desc->mip_levels : 1;
  if (gl->ntinfo == gl->cap_tinfo) {
    size_t n = gl->cap_tinfo ? 2 * gl->cap_tinfo : 16;
    koigles20__tinfo *t = realloc(gl->tinfo, n * sizeof *t);
    if (!t) {
      pthread_mutex_unlock(&c->lock);
      return koi__fail(KOI_ERROR_OUT_OF_MEMORY, "out of host memory");
    }
    gl->tinfo = t, gl->cap_tinfo = n;
  }
  while (g->glGetError()) {
  }
  koigles20__tinfo ti = {0, 0, desc->width, desc->height, fmt};
  if (koigles20__is_depth(fmt)) {
    if (fmt == KOIGLES20__DEPTH24_STENCIL8_OES && !gl->has_depth24)
      r = koi__fail(KOI_ERROR_UNSUPPORTED, "koigles20_texture_create: GL_DEPTH24_STENCIL8_OES needs OES_packed_depth_stencil");
    else {
      g->glGenRenderbuffers(1, &out->renderbuffer);
      g->glBindRenderbuffer(KOIGLES20__RENDERBUFFER, out->renderbuffer);
      g->glRenderbufferStorage(KOIGLES20__RENDERBUFFER, fmt, (int)desc->width, (int)desc->height);
      ti.rb = out->renderbuffer;
    }
  } else {
    if (desc->cube && desc->width != desc->height)
      r = koi__fail(KOI_ERROR_INVALID_VALUE, "koigles20_texture_create: cube textures are square");
    else if (type == KOIGLES20__FLOAT && !gl->has_float)
      r = koi__fail(KOI_ERROR_UNSUPPORTED, "koigles20_texture_create: float textures need OES_texture_float");
    else {
      unsigned target = desc->cube ? KOIGLES20__TEXTURE_CUBE_MAP : KOIGLES20__TEXTURE_2D;
      g->glGenTextures(1, &out->texture);
      g->glBindTexture(target, out->texture);
      for (uint32_t l = 0; l < levels; ++l)
        for (int f = 0; f < (desc->cube ? 6 : 1); ++f) {
          uint32_t w = desc->width >> l ? desc->width >> l : 1, h = desc->height >> l ? desc->height >> l : 1;
          g->glTexImage2D(desc->cube ? KOIGLES20__TEXTURE_CUBE_MAP_POSITIVE_X + (unsigned)f : KOIGLES20__TEXTURE_2D,
                          (int)l, (int)(type == KOIGLES20__FLOAT ? (fmt == KOIGLES20__RGBA ? gl->float_internal : fmt) : fmt),
                          (int)w, (int)h, 0, fmt, type, NULL);
        }
      g->glTexParameteri(target, KOIGLES20__TEXTURE_MIN_FILTER, KOIGLES20__NEAREST);
      g->glTexParameteri(target, KOIGLES20__TEXTURE_MAG_FILTER, KOIGLES20__NEAREST);
      g->glTexParameteri(target, KOIGLES20__TEXTURE_WRAP_S, KOIGLES20__CLAMP_TO_EDGE);
      g->glTexParameteri(target, KOIGLES20__TEXTURE_WRAP_T, KOIGLES20__CLAMP_TO_EDGE);
      ti.name = out->texture;
      if (desc->cube) ti.rb = ~0u;
    }
  }
  unsigned e = r == KOI_SUCCESS ? g->glGetError() : 0;
  if (e) {
    r = koi__fail(KOI_ERROR_UNSUPPORTED, "koigles20_texture_create: GL error 0x%x (format 0x%x, type 0x%x)", e, fmt, type);
    if (out->texture) g->glDeleteTextures(1, &out->texture);
    if (out->renderbuffer) g->glDeleteRenderbuffers(1, &out->renderbuffer);
    memset(out, 0, sizeof *out);
  }
  if (r == KOI_SUCCESS) {
    gl->tinfo[gl->ntinfo++] = ti;
    out->format = fmt, out->type = type, out->width = desc->width, out->height = desc->height;
    out->mip_levels = levels, out->cube = desc->cube;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}
void koigles20_texture_destroy(koigles20_texture *t) {
  koi_result r = KOI_SUCCESS;
  if (!t || (!t->texture && !t->renderbuffer)) return;
  koi_context *c = koigles20__enter("koigles20_texture_destroy", &r);
  if (!c) return;
  struct koigles20__ctx *gl = c->gl;
  const struct koigles20__fns *g = &koigles20__gl;
  unsigned name = t->texture ? t->texture : t->renderbuffer;
  koigles20__drop_fbos(gl, name);
  for (size_t i = 0; i < gl->ntinfo; ++i)
    if (t->texture ? gl->tinfo[i].name == t->texture : gl->tinfo[i].rb == t->renderbuffer) {
      gl->tinfo[i] = gl->tinfo[--gl->ntinfo];
      break;
    }
  if (t->texture) g->glDeleteTextures(1, &t->texture);
  if (t->renderbuffer) g->glDeleteRenderbuffers(1, &t->renderbuffer);
  memset(t, 0, sizeof *t);
  pthread_mutex_unlock(&c->lock);
}
static size_t koigles20__texel(unsigned fmt, unsigned type) {
  size_t ch = fmt == KOIGLES20__RGBA ? 4 : fmt == KOIGLES20__RGB ? 3 : fmt == KOIGLES20__LUMINANCE_ALPHA ? 2 : 1;
  return ch * (type == KOIGLES20__FLOAT ? 4 : type == KOIGLES20__HALF_FLOAT_OES ? 2 : 1);
}
koi_result koigles20_texture_write(const koigles20_texture *t, uint32_t level, uint32_t face, const void *src) {
  if (!t || !t->texture || !src || level >= t->mip_levels || face >= (t->cube ? 6u : 1u))
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koigles20_texture_write: bad texture, level, face or source");
  koi_result r = KOI_SUCCESS;
  koi_context *c = koigles20__enter("koigles20_texture_write", &r);
  if (!c) return r;
  const struct koigles20__fns *g = &koigles20__gl;
  uint32_t w = t->width >> level ? t->width >> level : 1, h = t->height >> level ? t->height >> level : 1;
  unsigned target = t->cube ? KOIGLES20__TEXTURE_CUBE_MAP : KOIGLES20__TEXTURE_2D;
  g->glBindTexture(target, t->texture);
  g->glPixelStorei(KOIGLES20__UNPACK_ALIGNMENT, 1);
  g->glTexSubImage2D(t->cube ? KOIGLES20__TEXTURE_CUBE_MAP_POSITIVE_X + face : KOIGLES20__TEXTURE_2D, (int)level, 0, 0,
                     (int)w, (int)h, t->format, t->type, src);
  (void)koigles20__texel;
  pthread_mutex_unlock(&c->lock);
  return r;
}
/* A framebuffer with texture t's level and face attached (or its renderbuffer). */
static unsigned koigles20__temp_fbo(const koigles20_texture *t, uint32_t level, uint32_t face) {
  const struct koigles20__fns *g = &koigles20__gl;
  unsigned fbo;
  g->glGenFramebuffers(1, &fbo);
  g->glBindFramebuffer(KOIGLES20__FRAMEBUFFER, fbo);
  if (t->texture)
    g->glFramebufferTexture2D(KOIGLES20__FRAMEBUFFER, KOIGLES20__COLOR_ATTACHMENT0,
                              t->cube ? KOIGLES20__TEXTURE_CUBE_MAP_POSITIVE_X + face : KOIGLES20__TEXTURE_2D, t->texture,
                              (int)level);
  else {
    if (t->format != KOIGLES20__STENCIL_INDEX8)
      g->glFramebufferRenderbuffer(KOIGLES20__FRAMEBUFFER, KOIGLES20__DEPTH_ATTACHMENT, KOIGLES20__RENDERBUFFER, t->renderbuffer);
    if (t->format != KOIGLES20__DEPTH_COMPONENT16)
      g->glFramebufferRenderbuffer(KOIGLES20__FRAMEBUFFER, KOIGLES20__STENCIL_ATTACHMENT, KOIGLES20__RENDERBUFFER, t->renderbuffer);
  }
  return fbo;
}
koi_result koigles20_texture_read(const koigles20_texture *t, uint32_t face, void *dst) {
  if (!t || !t->texture || !dst || face >= (t->cube ? 6u : 1u))
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koigles20_texture_read: bad texture, face or destination");
  if (t->format != KOIGLES20__RGBA || t->type != KOIGLES20__UNSIGNED_BYTE)
    return koi__fail(KOI_ERROR_UNSUPPORTED, "koigles20_texture_read: OpenGL ES 2.0 reads GL_RGBA, GL_UNSIGNED_BYTE "
                     "textures");
  koi_result r = KOI_SUCCESS;
  koi_context *c = koigles20__enter("koigles20_texture_read", &r);
  if (!c) return r;
  const struct koigles20__fns *g = &koigles20__gl;
  int prev = 0;
  g->glGetIntegerv(KOIGLES20__FRAMEBUFFER_BINDING, &prev);
  unsigned fbo = koigles20__temp_fbo(t, 0, face);
  unsigned st = g->glCheckFramebufferStatus(KOIGLES20__FRAMEBUFFER);
  if (st != KOIGLES20__FRAMEBUFFER_COMPLETE) r = koi__fail(KOI_ERROR_UNSUPPORTED, "koigles20_texture_read: can't read it (0x%x)", st);
  else {
    g->glPixelStorei(KOIGLES20__PACK_ALIGNMENT, 1);
    g->glReadPixels(0, 0, (int)t->width, (int)t->height, KOIGLES20__RGBA, KOIGLES20__UNSIGNED_BYTE, dst);
    unsigned e = g->glGetError();
    if (e) r = koi__fail(KOI_ERROR_INTERNAL, "OpenGL ES 2.0: GL error 0x%x", e);
  }
  g->glBindFramebuffer(KOIGLES20__FRAMEBUFFER, (unsigned)prev);
  g->glDeleteFramebuffers(1, &fbo);
  pthread_mutex_unlock(&c->lock);
  return r;
}
koi_result koigles20_texture_clear(const koigles20_texture *t, const double color[4], double depth, uint32_t stencil) {
  if (!t || (!t->texture && !t->renderbuffer))
    return koi__fail(KOI_ERROR_INVALID_VALUE, "koigles20_texture_clear: no texture");
  koi_result r = KOI_SUCCESS;
  koi_context *c = koigles20__enter("koigles20_texture_clear", &r);
  if (!c) return r;
  const struct koigles20__fns *g = &koigles20__gl;
  int prev = 0;
  g->glGetIntegerv(KOIGLES20__FRAMEBUFFER_BINDING, &prev);
  g->glDisable(KOIGLES20__SCISSOR_TEST);
  for (uint32_t l = 0; l < (t->texture ? t->mip_levels : 1) && r == KOI_SUCCESS; ++l)
    for (uint32_t f = 0; f < (t->cube ? 6u : 1u) && r == KOI_SUCCESS; ++f) {
      unsigned fbo = koigles20__temp_fbo(t, l, f);
      unsigned st = g->glCheckFramebufferStatus(KOIGLES20__FRAMEBUFFER);
      if (st != KOIGLES20__FRAMEBUFFER_COMPLETE)
        r = koi__fail(KOI_ERROR_UNSUPPORTED, "koigles20_texture_clear: can't render to it (0x%x)", st);
      else if (t->texture) {
        g->glColorMask(1, 1, 1, 1);
        g->glClearColor(color ? (float)color[0] : 0, color ? (float)color[1] : 0, color ? (float)color[2] : 0,
                        color ? (float)color[3] : 0);
        g->glClear(KOIGLES20__COLOR_BUFFER_BIT);
      } else {
        g->glDepthMask(1);
        g->glStencilMaskSeparate(KOIGLES20__FRONT_AND_BACK, 0xff);
        g->glClearDepthf((float)depth);
        g->glClearStencil((int)stencil);
        g->glClear((t->format != KOIGLES20__STENCIL_INDEX8 ? KOIGLES20__DEPTH_BUFFER_BIT : 0) |
                   (t->format != KOIGLES20__DEPTH_COMPONENT16 ? KOIGLES20__STENCIL_BUFFER_BIT : 0));
      }
      g->glBindFramebuffer(KOIGLES20__FRAMEBUFFER, (unsigned)prev);
      g->glDeleteFramebuffers(1, &fbo);
    }
  pthread_mutex_unlock(&c->lock);
  return r;
}

#endif /* KOI_GLES20 */
#endif /* KOI_IMPLEMENTED */

#endif /* KOI_IMPLEMENTATION */
