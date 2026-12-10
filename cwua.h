/*
 * cwua.h - C/WebGPU Unified Architecture, in one file.
 *
 * Include this header in every C file that defines or launches GPU code.
 * The same header is read twice per file by cwuacc:
 *   - by the device pass (__CW_DEVICE__ defined), where the CWUA keywords
 *     are attributes understood by the CWUA Clang plugin, and
 *   - by the host pass (the user's own C compiler), where they are plain C.
 *
 * Function kinds:
 *   (no keyword)          host only
 *   __device__            device only (callable from GPU code)
 *   __host__ __device__   compiled for both
 *   __compute__           a kernel, launched from host code with cw_launch
 *   __vertex__            a vertex shader   } drawn from host code with
 *   __fragment__          a fragment shader } cw_draw (see "graphics")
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
 * Runtime calls that can fail return a cw_result. The message for the most
 * recent failure on the calling thread is available from
 * cw_get_error_string().
 *
 * This one file is the whole of CWUA's C side: the public API, the vector,
 * graphics and math definitions, the interface to code that cwuacc
 * generates, and (after CWUA_IMPLEMENTATION, below) the runtime. Programs
 * just include it: cwuacc compiles the implementation itself, once per
 * target and set of flags, and links it, so programs never define
 * CWUA_IMPLEMENTATION. It needs C11 and the platform's system headers.
 */
#ifndef CWUA_H
#define CWUA_H

#include <stddef.h>
#include <stdint.h>
#include <webgpu/webgpu.h>

/* ---- BEGIN GENERATED vec: tools/gen-vec.py writes this region; do not edit ---- */
/*
 * Vectors, matrices and half precision: types shared by host and device
 * code.
 *
 * Each type has the same size and alignment on the host as the matching WGSL
 * type has in GPU buffers, so structs containing them can be copied between
 * host and device unchanged:
 *
 *   cw_f32_2/3/4, cw_i32_2/3/4, cw_u32_2/3/4  vec2/3/4 of f32, i32, u32
 *   cw_f16_2/3/4                              vec2/3/4<f16>
 *   cw_f32_2x2, cw_f32_3x3, cw_f32_4x4        mat2x2/3x3/4x4<f32>,
 *                                             stored as columns c[i]
 *   cw_f16                                    f16
 *   cw_u8_4, cw_i8_4, cw_u16_2, cw_i16_2      4 bytes or 2 16-bit values
 *                                             packed in a u32
 *
 * Note that a 3-component vector is 16-byte aligned (8 for half) and that
 * sizeof includes the padding after its last component.
 *
 * Components are .x .y .z .w; matrix columns are m.c[i]. Operations come as
 * typed functions, cw_<type>_<op> (cw_f32_4_add; matrix times vector is
 * cw_f32_4x4_mul_f32_4), and as type-generic macros, cw_<op>:
 *
 *   make, splat           construct from components / one value
 *   add sub mul div       component-wise
 *   scale(v, s)           v * s
 *   neg abs min max clamp component-wise (neg/abs: signed types)
 *   dot                   dot product
 *   length normalize lerp(a, b, t) cross     float and half only
 *   mul(m, v) mul(m, m) transpose identity   matrices
 *
 * cw_f32_as_u32, cw_u32_as_f32, cw_f32_as_i32 and
 * cw_i32_as_f32 reinterpret the bits of a 32-bit value.
 *
 * Packed types are how device code stores bytes and 16-bit values: GPU memory
 * is written in 32-bit words, so a kernel writes a whole cw_u8_4 (or
 * reads single bytes through an unsigned char pointer). Their components are
 * readable and assignable like any struct member; device code assigns a
 * component as a read-modify-write of the word, which is not atomic.
 *   cw_u8_4_make(x, y, z, w)  from four values (low 8 bits of each)
 *   cw_u8_4_pack(v)           from a cw_u32_4 (low 8 bits of each)
 *   cw_u8_4_unpack(p)         to a cw_u32_4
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
 * bounds. Half-precision arithmetic on the host (CW_HAVE_FLOAT16) needs a
 * compiler with _Float16 (gcc 12+ and Clang on x86_64 and arm64) or
 * Emscripten (native __fp16, set up by cwuacc). Elsewhere cw_f16 is 16-bit
 * storage with cw_f16_from_f32 and cw_f16_to_f32, and device code
 * that does half arithmetic does not compile.
 */
#ifndef __CW_DEVICE__
#include <math.h>
#endif

#ifdef __CW_DEVICE__
#  define CW__INTRINSIC(wgsl) __attribute__((cw_host, cw_device, annotate("cw_intrinsic:" wgsl)))
#endif

/* Launch grid: number of workgroups in x, y, z. Host-side only. */
typedef struct cw_dim3 { unsigned x, y, z; } cw_dim3;
static inline cw_dim3 cw_dim3_make(unsigned x, unsigned y, unsigned z) {
  cw_dim3 d = {x, y, z};
  return d;
}

/* ------------------------------------------------------------- half */
#if defined(__FLT16_MAX__)
#  define CW_HAVE_FLOAT16 1
__extension__ typedef _Float16 cw_f16;
#elif defined(__CW_DEVICE__) || defined(__CW_NATIVE_FP16__)
/* wasm32 has no _Float16; cwuacc makes __fp16 a native arithmetic type */
#  define CW_HAVE_FLOAT16 1
typedef __fp16 cw_f16;
#else
typedef struct cw_f16 { unsigned short bits; } cw_f16;
#endif

#ifdef __CW_DEVICE__
CW__INTRINSIC("f16($0)") cw_f16 cw_f16_from_f32(float f);
CW__INTRINSIC("f32($0)") float cw_f16_to_f32(cw_f16 h);
#elif defined(CW_HAVE_FLOAT16)
static inline cw_f16 cw_f16_from_f32(float f) { return (cw_f16)f; }
static inline float cw_f16_to_f32(cw_f16 h) { return (float)h; }
#else
/* Round to nearest even, as a float -> _Float16 conversion would. */
static inline cw_f16 cw_f16_from_f32(float f) {
  union { float f; unsigned u; } v = {f};
  unsigned u = v.u, sign = (u >> 16) & 0x8000u, e = (u >> 23) & 0xffu, m = u & 0x7fffffu;
  cw_f16 h;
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
static inline float cw_f16_to_f32(cw_f16 h) {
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
 * on AArch64, and SIMD128 on WebAssembly (-msimd128). CW_SIMD is then defined
 * as the instruction set's name ("sse2", "sse4.1", "neon", "simd128").
 * Elsewhere, or when CW_NO_SIMD is defined before including cwua.h, they are
 * plain C. Both give bit-identical results: lanes are computed with the same
 * IEEE operations, selected as the C conditionals select, and summed in the
 * same order (without FMA). Only the compiler's own contraction of the plain
 * C (-ffp-contract) can differ. Half vectors use SIMD where the target can
 * convert f16 (CW_SIMD_HALF, below). Packed types, constructors and integer
 * division are plain C in both. The types are unchanged. */
#if !defined(__CW_DEVICE__) && !defined(CW_NO_SIMD)
#  if defined(__SSE2__) || defined(_M_X64)
#    include <emmintrin.h>
#    if defined(__SSE4_1__)
#      include <smmintrin.h>
#      define CW_SIMD "sse4.1"
#    else
#      define CW_SIMD "sse2"
#    endif
#    if defined(__SSSE3__)
#      include <tmmintrin.h>
#    endif
#    define CW__SSE 1
#  elif defined(__ARM_NEON) && defined(__aarch64__)
#    include <arm_neon.h>
#    define CW_SIMD "neon"
#    define CW__NEON 1
#  elif defined(__wasm_simd128__)
#    include <wasm_simd128.h>
#    define CW_SIMD "simd128"
#    define CW__WASM 1
#  endif
#endif

/* Four f32 (cw__vf) or 32-bit integer (cw__vi) lanes. ld/st move 16 aligned
 * bytes (a 4- or 3-component vector, padding included), ld2/st2 the low 8
 * bytes, ldu/stu 16 unaligned bytes. Comparisons give all-ones lanes where
 * true; sel(m, a, b) is m ? a : b per lane. min(a, b) is a < b ? a : b and
 * max(a, b) is a > b ? a : b, NaNs and signed zeros included. Integer kinds:
 * s signed, u unsigned. */
#if defined(CW__SSE)
typedef __m128 cw__vf;
typedef __m128i cw__vi;
static inline cw__vf cw__ldf(const void *p) { return _mm_load_ps((const float *)p); }
static inline void cw__stf(void *p, cw__vf v) { _mm_store_ps((float *)p, v); }
static inline cw__vf cw__ldf2(const void *p) { return _mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)p); }
static inline void cw__stf2(void *p, cw__vf v) { _mm_storel_pi((__m64 *)p, v); }
static inline cw__vf cw__ldfu(const void *p) { return _mm_loadu_ps((const float *)p); }
static inline void cw__stfu(void *p, cw__vf v) { _mm_storeu_ps((float *)p, v); }
static inline cw__vf cw__splatf(float x) { return _mm_set1_ps(x); }
static inline cw__vf cw__addf(cw__vf a, cw__vf b) { return _mm_add_ps(a, b); }
static inline cw__vf cw__subf(cw__vf a, cw__vf b) { return _mm_sub_ps(a, b); }
static inline cw__vf cw__mulf(cw__vf a, cw__vf b) { return _mm_mul_ps(a, b); }
static inline cw__vf cw__divf(cw__vf a, cw__vf b) { return _mm_div_ps(a, b); }
static inline cw__vf cw__minf(cw__vf a, cw__vf b) { return _mm_min_ps(a, b); } /* a < b ? a : b */
static inline cw__vf cw__maxf(cw__vf a, cw__vf b) { return _mm_max_ps(a, b); } /* a > b ? a : b */
static inline cw__vf cw__negf(cw__vf a) { return _mm_xor_ps(a, _mm_set1_ps(-0.0f)); }
static inline cw__vf cw__absf(cw__vf a) { return _mm_andnot_ps(_mm_set1_ps(-0.0f), a); }
static inline cw__vf cw__ltf(cw__vf a, cw__vf b) { return _mm_cmplt_ps(a, b); }
static inline cw__vf cw__gtf(cw__vf a, cw__vf b) { return _mm_cmpgt_ps(a, b); }
static inline cw__vf cw__self(cw__vf m, cw__vf a, cw__vf b) { return _mm_or_ps(_mm_and_ps(m, a), _mm_andnot_ps(m, b)); }
static inline void cw__lanesf(cw__vf v, float *t) { _mm_storeu_ps(t, v); }
static inline cw__vf cw__yzx(cw__vf a) { return _mm_shuffle_ps(a, a, _MM_SHUFFLE(3, 0, 2, 1)); }
static inline cw__vf cw__zxy(cw__vf a) { return _mm_shuffle_ps(a, a, _MM_SHUFFLE(3, 1, 0, 2)); }
static inline cw__vf cw__tr2(cw__vf a) { return _mm_shuffle_ps(a, a, _MM_SHUFFLE(3, 1, 2, 0)); }
static inline void cw__tr4(cw__vf *a, cw__vf *b, cw__vf *c, cw__vf *d) { _MM_TRANSPOSE4_PS(*a, *b, *c, *d); }
static inline cw__vi cw__ldi(const void *p) { return _mm_load_si128((const __m128i *)p); }
static inline void cw__sti(void *p, cw__vi v) { _mm_store_si128((__m128i *)p, v); }
static inline cw__vi cw__ldi2(const void *p) { return _mm_loadl_epi64((const __m128i *)p); }
static inline void cw__sti2(void *p, cw__vi v) { _mm_storel_epi64((__m128i *)p, v); }
static inline cw__vi cw__splati(int x) { return _mm_set1_epi32(x); }
static inline cw__vi cw__addi(cw__vi a, cw__vi b) { return _mm_add_epi32(a, b); }
static inline cw__vi cw__subi(cw__vi a, cw__vi b) { return _mm_sub_epi32(a, b); }
static inline cw__vi cw__negi(cw__vi a) { return _mm_sub_epi32(_mm_setzero_si128(), a); }
static inline cw__vi cw__seli(cw__vi m, cw__vi a, cw__vi b) {
#  if defined(__SSE4_1__)
  return _mm_blendv_epi8(b, a, m);
#  else
  return _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b));
#  endif
}
static inline cw__vi cw__lts(cw__vi a, cw__vi b) { return _mm_cmplt_epi32(a, b); }
static inline cw__vi cw__gts(cw__vi a, cw__vi b) { return _mm_cmpgt_epi32(a, b); }
static inline cw__vi cw__ltu(cw__vi a, cw__vi b) { /* unsigned: compare with the sign bits flipped */
  cw__vi k = _mm_set1_epi32((int)0x80000000u);
  return _mm_cmplt_epi32(_mm_xor_si128(a, k), _mm_xor_si128(b, k));
}
static inline cw__vi cw__gtu(cw__vi a, cw__vi b) { return cw__ltu(b, a); }
#  if defined(__SSE4_1__)
static inline cw__vi cw__muli(cw__vi a, cw__vi b) { return _mm_mullo_epi32(a, b); }
static inline cw__vi cw__mins(cw__vi a, cw__vi b) { return _mm_min_epi32(a, b); }
static inline cw__vi cw__maxs(cw__vi a, cw__vi b) { return _mm_max_epi32(a, b); }
static inline cw__vi cw__minu(cw__vi a, cw__vi b) { return _mm_min_epu32(a, b); }
static inline cw__vi cw__maxu(cw__vi a, cw__vi b) { return _mm_max_epu32(a, b); }
#  else
static inline cw__vi cw__muli(cw__vi a, cw__vi b) { /* low 32 bits of the even and odd lane products */
  cw__vi e = _mm_mul_epu32(a, b), o = _mm_mul_epu32(_mm_srli_epi64(a, 32), _mm_srli_epi64(b, 32));
  return _mm_unpacklo_epi32(_mm_shuffle_epi32(e, _MM_SHUFFLE(0, 0, 2, 0)), _mm_shuffle_epi32(o, _MM_SHUFFLE(0, 0, 2, 0)));
}
static inline cw__vi cw__mins(cw__vi a, cw__vi b) { return cw__seli(cw__lts(a, b), a, b); }
static inline cw__vi cw__maxs(cw__vi a, cw__vi b) { return cw__seli(cw__gts(a, b), a, b); }
static inline cw__vi cw__minu(cw__vi a, cw__vi b) { return cw__seli(cw__ltu(a, b), a, b); }
static inline cw__vi cw__maxu(cw__vi a, cw__vi b) { return cw__seli(cw__gtu(a, b), a, b); }
#  endif
static inline cw__vi cw__absi(cw__vi a) {
#  if defined(__SSSE3__)
  return _mm_abs_epi32(a);
#  else
  cw__vi m = _mm_srai_epi32(a, 31);
  return _mm_sub_epi32(_mm_xor_si128(a, m), m);
#  endif
}
static inline void cw__lanesi(cw__vi v, unsigned *t) { _mm_storeu_si128((__m128i *)t, v); }
#elif defined(CW__NEON)
typedef float32x4_t cw__vf;
typedef int32x4_t cw__vi;
static inline cw__vf cw__ldf(const void *p) { return vld1q_f32((const float *)p); }
static inline void cw__stf(void *p, cw__vf v) { vst1q_f32((float *)p, v); }
static inline cw__vf cw__ldf2(const void *p) { return vcombine_f32(vld1_f32((const float *)p), vdup_n_f32(0.0f)); }
static inline void cw__stf2(void *p, cw__vf v) { vst1_f32((float *)p, vget_low_f32(v)); }
static inline cw__vf cw__ldfu(const void *p) { return vld1q_f32((const float *)p); }
static inline void cw__stfu(void *p, cw__vf v) { vst1q_f32((float *)p, v); }
static inline cw__vf cw__splatf(float x) { return vdupq_n_f32(x); }
static inline cw__vf cw__addf(cw__vf a, cw__vf b) { return vaddq_f32(a, b); }
static inline cw__vf cw__subf(cw__vf a, cw__vf b) { return vsubq_f32(a, b); }
static inline cw__vf cw__mulf(cw__vf a, cw__vf b) { return vmulq_f32(a, b); }
static inline cw__vf cw__divf(cw__vf a, cw__vf b) { return vdivq_f32(a, b); }
static inline cw__vf cw__ltf(cw__vf a, cw__vf b) { return vreinterpretq_f32_u32(vcltq_f32(a, b)); }
static inline cw__vf cw__gtf(cw__vf a, cw__vf b) { return vreinterpretq_f32_u32(vcgtq_f32(a, b)); }
static inline cw__vf cw__self(cw__vf m, cw__vf a, cw__vf b) { return vbslq_f32(vreinterpretq_u32_f32(m), a, b); }
static inline cw__vf cw__minf(cw__vf a, cw__vf b) { return cw__self(cw__ltf(a, b), a, b); } /* not vminq: NaN, -0 */
static inline cw__vf cw__maxf(cw__vf a, cw__vf b) { return cw__self(cw__gtf(a, b), a, b); }
static inline cw__vf cw__negf(cw__vf a) { return vnegq_f32(a); }
static inline cw__vf cw__absf(cw__vf a) { return vabsq_f32(a); }
static inline void cw__lanesf(cw__vf v, float *t) { vst1q_f32(t, v); }
static inline cw__vf cw__yzx(cw__vf a) { return vsetq_lane_f32(vgetq_lane_f32(a, 0), vextq_f32(a, a, 1), 2); }
static inline cw__vf cw__zxy(cw__vf a) { return vsetq_lane_f32(vgetq_lane_f32(a, 2), vextq_f32(a, a, 3), 0); }
static inline cw__vf cw__tr2(cw__vf a) {
  float32x2_t lo = vget_low_f32(a), hi = vget_high_f32(a);
  return vcombine_f32(vzip1_f32(lo, hi), vzip2_f32(lo, hi));
}
static inline void cw__tr4(cw__vf *a, cw__vf *b, cw__vf *c, cw__vf *d) {
  float64x2_t t0 = vreinterpretq_f64_f32(vtrn1q_f32(*a, *b)), t1 = vreinterpretq_f64_f32(vtrn2q_f32(*a, *b));
  float64x2_t t2 = vreinterpretq_f64_f32(vtrn1q_f32(*c, *d)), t3 = vreinterpretq_f64_f32(vtrn2q_f32(*c, *d));
  *a = vreinterpretq_f32_f64(vtrn1q_f64(t0, t2));
  *b = vreinterpretq_f32_f64(vtrn1q_f64(t1, t3));
  *c = vreinterpretq_f32_f64(vtrn2q_f64(t0, t2));
  *d = vreinterpretq_f32_f64(vtrn2q_f64(t1, t3));
}
static inline cw__vi cw__ldi(const void *p) { return vld1q_s32((const int32_t *)p); }
static inline void cw__sti(void *p, cw__vi v) { vst1q_s32((int32_t *)p, v); }
static inline cw__vi cw__ldi2(const void *p) { return vcombine_s32(vld1_s32((const int32_t *)p), vdup_n_s32(0)); }
static inline void cw__sti2(void *p, cw__vi v) { vst1_s32((int32_t *)p, vget_low_s32(v)); }
static inline cw__vi cw__splati(int x) { return vdupq_n_s32(x); }
static inline cw__vi cw__addi(cw__vi a, cw__vi b) { return vaddq_s32(a, b); }
static inline cw__vi cw__subi(cw__vi a, cw__vi b) { return vsubq_s32(a, b); }
static inline cw__vi cw__muli(cw__vi a, cw__vi b) { return vmulq_s32(a, b); }
static inline cw__vi cw__negi(cw__vi a) { return vnegq_s32(a); }
static inline cw__vi cw__absi(cw__vi a) { return vabsq_s32(a); }
static inline cw__vi cw__seli(cw__vi m, cw__vi a, cw__vi b) { return vbslq_s32(vreinterpretq_u32_s32(m), a, b); }
static inline cw__vi cw__lts(cw__vi a, cw__vi b) { return vreinterpretq_s32_u32(vcltq_s32(a, b)); }
static inline cw__vi cw__gts(cw__vi a, cw__vi b) { return vreinterpretq_s32_u32(vcgtq_s32(a, b)); }
static inline cw__vi cw__ltu(cw__vi a, cw__vi b) {
  return vreinterpretq_s32_u32(vcltq_u32(vreinterpretq_u32_s32(a), vreinterpretq_u32_s32(b)));
}
static inline cw__vi cw__gtu(cw__vi a, cw__vi b) { return cw__ltu(b, a); }
static inline cw__vi cw__mins(cw__vi a, cw__vi b) { return vminq_s32(a, b); }
static inline cw__vi cw__maxs(cw__vi a, cw__vi b) { return vmaxq_s32(a, b); }
static inline cw__vi cw__minu(cw__vi a, cw__vi b) {
  return vreinterpretq_s32_u32(vminq_u32(vreinterpretq_u32_s32(a), vreinterpretq_u32_s32(b)));
}
static inline cw__vi cw__maxu(cw__vi a, cw__vi b) {
  return vreinterpretq_s32_u32(vmaxq_u32(vreinterpretq_u32_s32(a), vreinterpretq_u32_s32(b)));
}
static inline void cw__lanesi(cw__vi v, unsigned *t) { vst1q_u32(t, vreinterpretq_u32_s32(v)); }
#elif defined(CW__WASM)
typedef v128_t cw__vf;
typedef v128_t cw__vi;
static inline cw__vf cw__ldf(const void *p) { return wasm_v128_load(p); }
static inline void cw__stf(void *p, cw__vf v) { wasm_v128_store(p, v); }
static inline cw__vf cw__ldf2(const void *p) { return wasm_v128_load64_zero(p); }
static inline void cw__stf2(void *p, cw__vf v) { wasm_v128_store64_lane(p, v, 0); }
static inline cw__vf cw__ldfu(const void *p) { return wasm_v128_load(p); }
static inline void cw__stfu(void *p, cw__vf v) { wasm_v128_store(p, v); }
static inline cw__vf cw__splatf(float x) { return wasm_f32x4_splat(x); }
static inline cw__vf cw__addf(cw__vf a, cw__vf b) { return wasm_f32x4_add(a, b); }
static inline cw__vf cw__subf(cw__vf a, cw__vf b) { return wasm_f32x4_sub(a, b); }
static inline cw__vf cw__mulf(cw__vf a, cw__vf b) { return wasm_f32x4_mul(a, b); }
static inline cw__vf cw__divf(cw__vf a, cw__vf b) { return wasm_f32x4_div(a, b); }
static inline cw__vf cw__minf(cw__vf a, cw__vf b) { return wasm_f32x4_pmin(b, a); } /* pmin(b, a) = a < b ? a : b */
static inline cw__vf cw__maxf(cw__vf a, cw__vf b) { return wasm_f32x4_pmax(b, a); } /* pmax(b, a) = b < a ? a : b */
static inline cw__vf cw__negf(cw__vf a) { return wasm_f32x4_neg(a); }
static inline cw__vf cw__absf(cw__vf a) { return wasm_f32x4_abs(a); }
static inline cw__vf cw__ltf(cw__vf a, cw__vf b) { return wasm_f32x4_lt(a, b); }
static inline cw__vf cw__gtf(cw__vf a, cw__vf b) { return wasm_f32x4_gt(a, b); }
static inline cw__vf cw__self(cw__vf m, cw__vf a, cw__vf b) { return wasm_v128_bitselect(a, b, m); }
static inline void cw__lanesf(cw__vf v, float *t) { wasm_v128_store(t, v); }
static inline cw__vf cw__yzx(cw__vf a) { return wasm_i32x4_shuffle(a, a, 1, 2, 0, 3); }
static inline cw__vf cw__zxy(cw__vf a) { return wasm_i32x4_shuffle(a, a, 2, 0, 1, 3); }
static inline cw__vf cw__tr2(cw__vf a) { return wasm_i32x4_shuffle(a, a, 0, 2, 1, 3); }
static inline void cw__tr4(cw__vf *a, cw__vf *b, cw__vf *c, cw__vf *d) {
  v128_t t0 = wasm_i32x4_shuffle(*a, *b, 0, 4, 1, 5), t1 = wasm_i32x4_shuffle(*a, *b, 2, 6, 3, 7);
  v128_t t2 = wasm_i32x4_shuffle(*c, *d, 0, 4, 1, 5), t3 = wasm_i32x4_shuffle(*c, *d, 2, 6, 3, 7);
  *a = wasm_i32x4_shuffle(t0, t2, 0, 1, 4, 5);
  *b = wasm_i32x4_shuffle(t0, t2, 2, 3, 6, 7);
  *c = wasm_i32x4_shuffle(t1, t3, 0, 1, 4, 5);
  *d = wasm_i32x4_shuffle(t1, t3, 2, 3, 6, 7);
}
static inline cw__vi cw__ldi(const void *p) { return wasm_v128_load(p); }
static inline void cw__sti(void *p, cw__vi v) { wasm_v128_store(p, v); }
static inline cw__vi cw__ldi2(const void *p) { return wasm_v128_load64_zero(p); }
static inline void cw__sti2(void *p, cw__vi v) { wasm_v128_store64_lane(p, v, 0); }
static inline cw__vi cw__splati(int x) { return wasm_i32x4_splat(x); }
static inline cw__vi cw__addi(cw__vi a, cw__vi b) { return wasm_i32x4_add(a, b); }
static inline cw__vi cw__subi(cw__vi a, cw__vi b) { return wasm_i32x4_sub(a, b); }
static inline cw__vi cw__muli(cw__vi a, cw__vi b) { return wasm_i32x4_mul(a, b); }
static inline cw__vi cw__negi(cw__vi a) { return wasm_i32x4_neg(a); }
static inline cw__vi cw__absi(cw__vi a) { return wasm_i32x4_abs(a); }
static inline cw__vi cw__seli(cw__vi m, cw__vi a, cw__vi b) { return wasm_v128_bitselect(a, b, m); }
static inline cw__vi cw__lts(cw__vi a, cw__vi b) { return wasm_i32x4_lt(a, b); }
static inline cw__vi cw__gts(cw__vi a, cw__vi b) { return wasm_i32x4_gt(a, b); }
static inline cw__vi cw__ltu(cw__vi a, cw__vi b) { return wasm_u32x4_lt(a, b); }
static inline cw__vi cw__gtu(cw__vi a, cw__vi b) { return wasm_u32x4_gt(a, b); }
static inline cw__vi cw__mins(cw__vi a, cw__vi b) { return wasm_i32x4_min(a, b); }
static inline cw__vi cw__maxs(cw__vi a, cw__vi b) { return wasm_i32x4_max(a, b); }
static inline cw__vi cw__minu(cw__vi a, cw__vi b) { return wasm_u32x4_min(a, b); }
static inline cw__vi cw__maxu(cw__vi a, cw__vi b) { return wasm_u32x4_max(a, b); }
static inline void cw__lanesi(cw__vi v, unsigned *t) { wasm_v128_store(t, v); }
#endif
#if defined(CW_SIMD)
/* Lane sums, in the order the plain C adds (x + y) + z ...; integer sums
 * wrap. */
static inline float cw__sumf2(cw__vf v) { float t[4]; cw__lanesf(v, t); return t[0] + t[1]; }
static inline float cw__sumf3(cw__vf v) { float t[4]; cw__lanesf(v, t); return t[0] + t[1] + t[2]; }
static inline float cw__sumf4(cw__vf v) { float t[4]; cw__lanesf(v, t); return t[0] + t[1] + t[2] + t[3]; }
static inline unsigned cw__sumi2(cw__vi v) { unsigned t[4]; cw__lanesi(v, t); return t[0] + t[1]; }
static inline unsigned cw__sumi3(cw__vi v) { unsigned t[4]; cw__lanesi(v, t); return t[0] + t[1] + t[2]; }
static inline unsigned cw__sumi4(cw__vi v) { unsigned t[4]; cw__lanesi(v, t); return t[0] + t[1] + t[2] + t[3]; }
#endif

/* Four f16 lanes (cw__vh), for the half vectors: CW_SIMD_HALF names how.
 * "neon-fp16" (the Armv8.2 FP16 extension, e.g. -march=armv8.2-a+fp16)
 * computes in f16. "f16c" (x86 F16C, e.g. -mf16c or -march=x86-64-v3) and
 * "neon" (any AArch64) convert to f32 lanes, compute there and round the
 * result back to f16 after every operation, which gives the f16 result
 * exactly (f32 has 24 bits, enough for one f32 rounding not to change the
 * f16 one). Either way each operation rounds to f16 once, as WGSL's f16 and
 * the plain C (which casts each intermediate result to cw_f16) do. ldh/sth
 * move 8 bytes (a 3- or 4-component half vector), ldh2/sth2 4 bytes. */
#if defined(CW_SIMD) && defined(CW_HAVE_FLOAT16) && !defined(__CW_NATIVE_FP16__)
#  if defined(CW__SSE) && defined(__F16C__)
#    include <immintrin.h>
#    define CW_SIMD_HALF "f16c"
#    define CW__HCVT 1
static inline cw__vf cw__ldh(const void *p) { return _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)p)); }
static inline void cw__sth(void *p, cw__vf v) { _mm_storel_epi64((__m128i *)p, _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT)); }
static inline cw__vf cw__ldh2(const void *p) { return _mm_cvtph_ps(_mm_loadu_si32(p)); }
static inline void cw__sth2(void *p, cw__vf v) { _mm_storeu_si32(p, _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT)); }
static inline cw__vf cw__rh(cw__vf v) { return _mm_cvtph_ps(_mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT)); }
#  elif defined(CW__NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#    define CW_SIMD_HALF "neon-fp16"
typedef float16x4_t cw__vh;
static inline cw__vh cw__ldh(const void *p) { return vld1_f16((const float16_t *)p); }
static inline void cw__sth(void *p, cw__vh v) { vst1_f16((float16_t *)p, v); }
static inline cw__vh cw__ldh2(const void *p) {
  return vreinterpret_f16_u32(vld1_lane_u32((const uint32_t *)p, vdup_n_u32(0), 0));
}
static inline void cw__sth2(void *p, cw__vh v) { vst1_lane_u32((uint32_t *)p, vreinterpret_u32_f16(v), 0); }
static inline cw__vh cw__splath(cw_f16 x) { return vdup_n_f16((float16_t)x); }
static inline cw__vh cw__addh(cw__vh a, cw__vh b) { return vadd_f16(a, b); }
static inline cw__vh cw__subh(cw__vh a, cw__vh b) { return vsub_f16(a, b); }
static inline cw__vh cw__mulh(cw__vh a, cw__vh b) { return vmul_f16(a, b); }
static inline cw__vh cw__divh(cw__vh a, cw__vh b) { return vdiv_f16(a, b); }
static inline cw__vh cw__lth(cw__vh a, cw__vh b) { return vreinterpret_f16_u16(vclt_f16(a, b)); }
static inline cw__vh cw__gth(cw__vh a, cw__vh b) { return vreinterpret_f16_u16(vcgt_f16(a, b)); }
static inline cw__vh cw__selh(cw__vh m, cw__vh a, cw__vh b) { return vbsl_f16(vreinterpret_u16_f16(m), a, b); }
static inline cw__vh cw__minh(cw__vh a, cw__vh b) { return cw__selh(cw__lth(a, b), a, b); }
static inline cw__vh cw__maxh(cw__vh a, cw__vh b) { return cw__selh(cw__gth(a, b), a, b); }
static inline cw__vh cw__negh(cw__vh a) { return vneg_f16(a); }
static inline cw__vh cw__absh(cw__vh a) { return vabs_f16(a); }
static inline cw__vh cw__yzxh(cw__vh a) { return vset_lane_f16(vget_lane_f16(a, 0), vext_f16(a, a, 1), 2); }
static inline cw__vh cw__zxyh(cw__vh a) { return vset_lane_f16(vget_lane_f16(a, 2), vext_f16(a, a, 3), 0); }
static inline void cw__lanesh(cw__vh v, cw_f16 *t) {
  float16_t u[4];
  vst1_f16(u, v);
  for (int i = 0; i < 4; ++i) t[i] = (cw_f16)u[i];
}
#  elif defined(CW__NEON)
#    define CW_SIMD_HALF "neon"
#    define CW__HCVT 1
static inline cw__vf cw__ldh(const void *p) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16((const uint16_t *)p))); }
static inline void cw__sth(void *p, cw__vf v) { vst1_u16((uint16_t *)p, vreinterpret_u16_f16(vcvt_f16_f32(v))); }
static inline cw__vf cw__ldh2(const void *p) {
  return vcvt_f32_f16(vreinterpret_f16_u32(vld1_lane_u32((const uint32_t *)p, vdup_n_u32(0), 0)));
}
static inline void cw__sth2(void *p, cw__vf v) { vst1_lane_u32((uint32_t *)p, vreinterpret_u32_f16(vcvt_f16_f32(v)), 0); }
static inline cw__vf cw__rh(cw__vf v) { return vcvt_f32_f16(vcvt_f16_f32(v)); }
#  endif
#  if defined(CW__HCVT) /* f32 lanes holding f16 values */
typedef cw__vf cw__vh;
static inline cw__vh cw__splath(cw_f16 x) { return cw__splatf((float)x); }
static inline cw__vh cw__addh(cw__vh a, cw__vh b) { return cw__rh(cw__addf(a, b)); }
static inline cw__vh cw__subh(cw__vh a, cw__vh b) { return cw__rh(cw__subf(a, b)); }
static inline cw__vh cw__mulh(cw__vh a, cw__vh b) { return cw__rh(cw__mulf(a, b)); }
static inline cw__vh cw__divh(cw__vh a, cw__vh b) { return cw__rh(cw__divf(a, b)); }
static inline cw__vh cw__lth(cw__vh a, cw__vh b) { return cw__ltf(a, b); }
static inline cw__vh cw__gth(cw__vh a, cw__vh b) { return cw__gtf(a, b); }
static inline cw__vh cw__selh(cw__vh m, cw__vh a, cw__vh b) { return cw__self(m, a, b); }
static inline cw__vh cw__minh(cw__vh a, cw__vh b) { return cw__minf(a, b); }
static inline cw__vh cw__maxh(cw__vh a, cw__vh b) { return cw__maxf(a, b); }
static inline cw__vh cw__negh(cw__vh a) { return cw__negf(a); }
static inline cw__vh cw__absh(cw__vh a) { return cw__absf(a); }
static inline cw__vh cw__yzxh(cw__vh a) { return cw__yzx(a); }
static inline cw__vh cw__zxyh(cw__vh a) { return cw__zxy(a); }
static inline void cw__lanesh(cw__vh v, cw_f16 *t) {
  float u[4];
  cw__lanesf(v, u);
  for (int i = 0; i < 4; ++i) t[i] = (cw_f16)u[i];
}
#  endif
#  if defined(CW_SIMD_HALF) /* lane sums, rounding after each addition */
static inline cw_f16 cw__sumh2(cw__vh v) { cw_f16 t[4]; cw__lanesh(v, t); return (cw_f16)(t[0] + t[1]); }
static inline cw_f16 cw__sumh3(cw__vh v) {
  cw_f16 t[4];
  cw__lanesh(v, t);
  return (cw_f16)((cw_f16)(t[0] + t[1]) + t[2]);
}
static inline cw_f16 cw__sumh4(cw__vh v) {
  cw_f16 t[4];
  cw__lanesh(v, t);
  return (cw_f16)((cw_f16)((cw_f16)(t[0] + t[1]) + t[2]) + t[3]);
}
#  endif
#endif

/* ------------------------------------------------------------- bit casts */
#ifdef __CW_DEVICE__
CW__INTRINSIC("bitcast<u32>($0)") unsigned cw_f32_as_u32(float v);
CW__INTRINSIC("bitcast<i32>($0)") int cw_f32_as_i32(float v);
CW__INTRINSIC("bitcast<f32>($0)") float cw_u32_as_f32(unsigned v);
CW__INTRINSIC("bitcast<f32>($0)") float cw_i32_as_f32(int v);
#else
static inline unsigned cw_f32_as_u32(float v) { union { float a; unsigned b; } u; u.a = v; return u.b; }
static inline int cw_f32_as_i32(float v) { union { float a; int b; } u; u.a = v; return u.b; }
static inline float cw_u32_as_f32(unsigned v) { union { unsigned a; float b; } u; u.a = v; return u.b; }
static inline float cw_i32_as_f32(int v) { union { int a; float b; } u; u.a = v; return u.b; }
#endif

/* ------------------------------------------------------------- types */
typedef struct cw_f32_2 { _Alignas(8) float x; float y; } cw_f32_2;
typedef struct cw_f32_3 { _Alignas(16) float x; float y, z; } cw_f32_3;
typedef struct cw_f32_4 { _Alignas(16) float x; float y, z, w; } cw_f32_4;
typedef struct cw_i32_2 { _Alignas(8) int x; int y; } cw_i32_2;
typedef struct cw_i32_3 { _Alignas(16) int x; int y, z; } cw_i32_3;
typedef struct cw_i32_4 { _Alignas(16) int x; int y, z, w; } cw_i32_4;
typedef struct cw_u32_2 { _Alignas(8) unsigned x; unsigned y; } cw_u32_2;
typedef struct cw_u32_3 { _Alignas(16) unsigned x; unsigned y, z; } cw_u32_3;
typedef struct cw_u32_4 { _Alignas(16) unsigned x; unsigned y, z, w; } cw_u32_4;
typedef struct cw_f16_2 { _Alignas(4) cw_f16 x; cw_f16 y; } cw_f16_2;
typedef struct cw_f16_3 { _Alignas(8) cw_f16 x; cw_f16 y, z; } cw_f16_3;
typedef struct cw_f16_4 { _Alignas(8) cw_f16 x; cw_f16 y, z, w; } cw_f16_4;
typedef struct cw_f32_2x2 { cw_f32_2 c[2]; } cw_f32_2x2;
typedef struct cw_f32_3x3 { cw_f32_3 c[3]; } cw_f32_3x3;
typedef struct cw_f32_4x4 { cw_f32_4 c[4]; } cw_f32_4x4;
typedef struct cw_u8_4 { _Alignas(4) unsigned char x; unsigned char y, z, w; } cw_u8_4;
typedef struct cw_i8_4 { _Alignas(4) signed char x; signed char y, z, w; } cw_i8_4;
typedef struct cw_u16_2 { _Alignas(4) unsigned short x; unsigned short y; } cw_u16_2;
typedef struct cw_i16_2 { _Alignas(4) short x; short y; } cw_i16_2;

/* ------------------------------------------------------------- float vectors */
#ifdef __CW_DEVICE__
CW__INTRINSIC("vec2<f32>($0, $1)") cw_f32_2 cw_f32_2_make(float x, float y);
CW__INTRINSIC("vec2<f32>($0)") cw_f32_2 cw_f32_2_splat(float v);
CW__INTRINSIC("($0 + $1)") cw_f32_2 cw_f32_2_add(cw_f32_2 a, cw_f32_2 b);
CW__INTRINSIC("($0 - $1)") cw_f32_2 cw_f32_2_sub(cw_f32_2 a, cw_f32_2 b);
CW__INTRINSIC("($0 * $1)") cw_f32_2 cw_f32_2_mul(cw_f32_2 a, cw_f32_2 b);
CW__INTRINSIC("($0 / $1)") cw_f32_2 cw_f32_2_div(cw_f32_2 a, cw_f32_2 b);
CW__INTRINSIC("($0 * $1)") cw_f32_2 cw_f32_2_scale(cw_f32_2 a, float k);
CW__INTRINSIC("(-$0)") cw_f32_2 cw_f32_2_neg(cw_f32_2 a);
CW__INTRINSIC("dot($0, $1)") float cw_f32_2_dot(cw_f32_2 a, cw_f32_2 b);
CW__INTRINSIC("min($0, $1)") cw_f32_2 cw_f32_2_min(cw_f32_2 a, cw_f32_2 b);
CW__INTRINSIC("max($0, $1)") cw_f32_2 cw_f32_2_max(cw_f32_2 a, cw_f32_2 b);
CW__INTRINSIC("clamp($0, $1, $2)") cw_f32_2 cw_f32_2_clamp(cw_f32_2 v, cw_f32_2 lo, cw_f32_2 hi);
CW__INTRINSIC("abs($0)") cw_f32_2 cw_f32_2_abs(cw_f32_2 a);
CW__INTRINSIC("length($0)") float cw_f32_2_length(cw_f32_2 a);
CW__INTRINSIC("normalize($0)") cw_f32_2 cw_f32_2_normalize(cw_f32_2 a);
CW__INTRINSIC("mix($0, $1, $2)") cw_f32_2 cw_f32_2_lerp(cw_f32_2 a, cw_f32_2 b, float t);
#elif defined(CW_SIMD)
static inline cw_f32_2 cw_f32_2_make(float x, float y) { cw_f32_2 r = {x, y}; return r; }
static inline cw_f32_2 cw_f32_2_splat(float v) { cw_f32_2 r = {v, v}; return r; }
static inline cw_f32_2 cw_f32_2_add(cw_f32_2 a, cw_f32_2 b) { cw_f32_2 r; cw__stf2(&r.x, cw__addf(cw__ldf2(&a.x), cw__ldf2(&b.x))); return r; }
static inline cw_f32_2 cw_f32_2_sub(cw_f32_2 a, cw_f32_2 b) { cw_f32_2 r; cw__stf2(&r.x, cw__subf(cw__ldf2(&a.x), cw__ldf2(&b.x))); return r; }
static inline cw_f32_2 cw_f32_2_mul(cw_f32_2 a, cw_f32_2 b) { cw_f32_2 r; cw__stf2(&r.x, cw__mulf(cw__ldf2(&a.x), cw__ldf2(&b.x))); return r; }
static inline cw_f32_2 cw_f32_2_div(cw_f32_2 a, cw_f32_2 b) { cw_f32_2 r; cw__stf2(&r.x, cw__divf(cw__ldf2(&a.x), cw__ldf2(&b.x))); return r; }
static inline cw_f32_2 cw_f32_2_scale(cw_f32_2 a, float k) { cw_f32_2 r; cw__stf2(&r.x, cw__mulf(cw__ldf2(&a.x), cw__splatf(k))); return r; }
static inline cw_f32_2 cw_f32_2_neg(cw_f32_2 a) { cw_f32_2 r; cw__stf2(&r.x, cw__negf(cw__ldf2(&a.x))); return r; }
static inline float cw_f32_2_dot(cw_f32_2 a, cw_f32_2 b) { return cw__sumf2(cw__mulf(cw__ldf2(&a.x), cw__ldf2(&b.x))); }
static inline cw_f32_2 cw_f32_2_min(cw_f32_2 a, cw_f32_2 b) { cw_f32_2 r; cw__stf2(&r.x, cw__minf(cw__ldf2(&a.x), cw__ldf2(&b.x))); return r; }
static inline cw_f32_2 cw_f32_2_max(cw_f32_2 a, cw_f32_2 b) { cw_f32_2 r; cw__stf2(&r.x, cw__maxf(cw__ldf2(&a.x), cw__ldf2(&b.x))); return r; }
static inline cw_f32_2 cw_f32_2_clamp(cw_f32_2 v, cw_f32_2 lo, cw_f32_2 hi) { cw__vf v_ = cw__ldf2(&v.x), lo_ = cw__ldf2(&lo.x), hi_ = cw__ldf2(&hi.x); cw_f32_2 r; cw__stf2(&r.x, cw__self(cw__ltf(v_, lo_), lo_, cw__self(cw__gtf(v_, hi_), hi_, v_))); return r; }
static inline cw_f32_2 cw_f32_2_abs(cw_f32_2 a) { cw_f32_2 r; cw__stf2(&r.x, cw__absf(cw__ldf2(&a.x))); return r; }
static inline float cw_f32_2_length(cw_f32_2 a) { return sqrtf((float)cw_f32_2_dot(a, a)); }
static inline cw_f32_2 cw_f32_2_normalize(cw_f32_2 a) { float l = cw_f32_2_length(a); cw_f32_2 r; cw__stf2(&r.x, cw__divf(cw__ldf2(&a.x), cw__splatf(l))); return r; }
static inline cw_f32_2 cw_f32_2_lerp(cw_f32_2 a, cw_f32_2 b, float t) { cw_f32_2 r; cw__stf2(&r.x, cw__addf(cw__mulf(cw__ldf2(&a.x), cw__splatf(1.0f - t)), cw__mulf(cw__ldf2(&b.x), cw__splatf(t)))); return r; }
#else
static inline cw_f32_2 cw_f32_2_make(float x, float y) { cw_f32_2 r = {x, y}; return r; }
static inline cw_f32_2 cw_f32_2_splat(float v) { cw_f32_2 r = {v, v}; return r; }
static inline cw_f32_2 cw_f32_2_add(cw_f32_2 a, cw_f32_2 b) { cw_f32_2 r = {a.x + b.x, a.y + b.y}; return r; }
static inline cw_f32_2 cw_f32_2_sub(cw_f32_2 a, cw_f32_2 b) { cw_f32_2 r = {a.x - b.x, a.y - b.y}; return r; }
static inline cw_f32_2 cw_f32_2_mul(cw_f32_2 a, cw_f32_2 b) { cw_f32_2 r = {a.x * b.x, a.y * b.y}; return r; }
static inline cw_f32_2 cw_f32_2_div(cw_f32_2 a, cw_f32_2 b) { cw_f32_2 r = {a.x / b.x, a.y / b.y}; return r; }
static inline cw_f32_2 cw_f32_2_scale(cw_f32_2 a, float k) { cw_f32_2 r = {a.x * k, a.y * k}; return r; }
static inline cw_f32_2 cw_f32_2_neg(cw_f32_2 a) { cw_f32_2 r = {-a.x, -a.y}; return r; }
static inline float cw_f32_2_dot(cw_f32_2 a, cw_f32_2 b) { return a.x * b.x + a.y * b.y; }
static inline cw_f32_2 cw_f32_2_min(cw_f32_2 a, cw_f32_2 b) { cw_f32_2 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y}; return r; }
static inline cw_f32_2 cw_f32_2_max(cw_f32_2 a, cw_f32_2 b) { cw_f32_2 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y}; return r; }
static inline cw_f32_2 cw_f32_2_clamp(cw_f32_2 v, cw_f32_2 lo, cw_f32_2 hi) { cw_f32_2 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y}; return r; }
static inline cw_f32_2 cw_f32_2_abs(cw_f32_2 a) { cw_f32_2 r = {fabsf(a.x), fabsf(a.y)}; return r; }
static inline float cw_f32_2_length(cw_f32_2 a) { return sqrtf((float)cw_f32_2_dot(a, a)); }
static inline cw_f32_2 cw_f32_2_normalize(cw_f32_2 a) { float l = cw_f32_2_length(a); cw_f32_2 r = {a.x / l, a.y / l}; return r; }
static inline cw_f32_2 cw_f32_2_lerp(cw_f32_2 a, cw_f32_2 b, float t) { cw_f32_2 r = {a.x * (1.0f - t) + b.x * t, a.y * (1.0f - t) + b.y * t}; return r; }
#endif
#ifdef __CW_DEVICE__
CW__INTRINSIC("vec3<f32>($0, $1, $2)") cw_f32_3 cw_f32_3_make(float x, float y, float z);
CW__INTRINSIC("vec3<f32>($0)") cw_f32_3 cw_f32_3_splat(float v);
CW__INTRINSIC("($0 + $1)") cw_f32_3 cw_f32_3_add(cw_f32_3 a, cw_f32_3 b);
CW__INTRINSIC("($0 - $1)") cw_f32_3 cw_f32_3_sub(cw_f32_3 a, cw_f32_3 b);
CW__INTRINSIC("($0 * $1)") cw_f32_3 cw_f32_3_mul(cw_f32_3 a, cw_f32_3 b);
CW__INTRINSIC("($0 / $1)") cw_f32_3 cw_f32_3_div(cw_f32_3 a, cw_f32_3 b);
CW__INTRINSIC("($0 * $1)") cw_f32_3 cw_f32_3_scale(cw_f32_3 a, float k);
CW__INTRINSIC("(-$0)") cw_f32_3 cw_f32_3_neg(cw_f32_3 a);
CW__INTRINSIC("dot($0, $1)") float cw_f32_3_dot(cw_f32_3 a, cw_f32_3 b);
CW__INTRINSIC("min($0, $1)") cw_f32_3 cw_f32_3_min(cw_f32_3 a, cw_f32_3 b);
CW__INTRINSIC("max($0, $1)") cw_f32_3 cw_f32_3_max(cw_f32_3 a, cw_f32_3 b);
CW__INTRINSIC("clamp($0, $1, $2)") cw_f32_3 cw_f32_3_clamp(cw_f32_3 v, cw_f32_3 lo, cw_f32_3 hi);
CW__INTRINSIC("abs($0)") cw_f32_3 cw_f32_3_abs(cw_f32_3 a);
CW__INTRINSIC("length($0)") float cw_f32_3_length(cw_f32_3 a);
CW__INTRINSIC("normalize($0)") cw_f32_3 cw_f32_3_normalize(cw_f32_3 a);
CW__INTRINSIC("mix($0, $1, $2)") cw_f32_3 cw_f32_3_lerp(cw_f32_3 a, cw_f32_3 b, float t);
CW__INTRINSIC("cross($0, $1)") cw_f32_3 cw_f32_3_cross(cw_f32_3 a, cw_f32_3 b);
#elif defined(CW_SIMD)
static inline cw_f32_3 cw_f32_3_make(float x, float y, float z) { cw_f32_3 r = {x, y, z}; return r; }
static inline cw_f32_3 cw_f32_3_splat(float v) { cw_f32_3 r = {v, v, v}; return r; }
static inline cw_f32_3 cw_f32_3_add(cw_f32_3 a, cw_f32_3 b) { cw_f32_3 r; cw__stf(&r.x, cw__addf(cw__ldf(&a.x), cw__ldf(&b.x))); return r; }
static inline cw_f32_3 cw_f32_3_sub(cw_f32_3 a, cw_f32_3 b) { cw_f32_3 r; cw__stf(&r.x, cw__subf(cw__ldf(&a.x), cw__ldf(&b.x))); return r; }
static inline cw_f32_3 cw_f32_3_mul(cw_f32_3 a, cw_f32_3 b) { cw_f32_3 r; cw__stf(&r.x, cw__mulf(cw__ldf(&a.x), cw__ldf(&b.x))); return r; }
static inline cw_f32_3 cw_f32_3_div(cw_f32_3 a, cw_f32_3 b) { cw_f32_3 r; cw__stf(&r.x, cw__divf(cw__ldf(&a.x), cw__ldf(&b.x))); return r; }
static inline cw_f32_3 cw_f32_3_scale(cw_f32_3 a, float k) { cw_f32_3 r; cw__stf(&r.x, cw__mulf(cw__ldf(&a.x), cw__splatf(k))); return r; }
static inline cw_f32_3 cw_f32_3_neg(cw_f32_3 a) { cw_f32_3 r; cw__stf(&r.x, cw__negf(cw__ldf(&a.x))); return r; }
static inline float cw_f32_3_dot(cw_f32_3 a, cw_f32_3 b) { return cw__sumf3(cw__mulf(cw__ldf(&a.x), cw__ldf(&b.x))); }
static inline cw_f32_3 cw_f32_3_min(cw_f32_3 a, cw_f32_3 b) { cw_f32_3 r; cw__stf(&r.x, cw__minf(cw__ldf(&a.x), cw__ldf(&b.x))); return r; }
static inline cw_f32_3 cw_f32_3_max(cw_f32_3 a, cw_f32_3 b) { cw_f32_3 r; cw__stf(&r.x, cw__maxf(cw__ldf(&a.x), cw__ldf(&b.x))); return r; }
static inline cw_f32_3 cw_f32_3_clamp(cw_f32_3 v, cw_f32_3 lo, cw_f32_3 hi) { cw__vf v_ = cw__ldf(&v.x), lo_ = cw__ldf(&lo.x), hi_ = cw__ldf(&hi.x); cw_f32_3 r; cw__stf(&r.x, cw__self(cw__ltf(v_, lo_), lo_, cw__self(cw__gtf(v_, hi_), hi_, v_))); return r; }
static inline cw_f32_3 cw_f32_3_abs(cw_f32_3 a) { cw_f32_3 r; cw__stf(&r.x, cw__absf(cw__ldf(&a.x))); return r; }
static inline float cw_f32_3_length(cw_f32_3 a) { return sqrtf((float)cw_f32_3_dot(a, a)); }
static inline cw_f32_3 cw_f32_3_normalize(cw_f32_3 a) { float l = cw_f32_3_length(a); cw_f32_3 r; cw__stf(&r.x, cw__divf(cw__ldf(&a.x), cw__splatf(l))); return r; }
static inline cw_f32_3 cw_f32_3_lerp(cw_f32_3 a, cw_f32_3 b, float t) { cw_f32_3 r; cw__stf(&r.x, cw__addf(cw__mulf(cw__ldf(&a.x), cw__splatf(1.0f - t)), cw__mulf(cw__ldf(&b.x), cw__splatf(t)))); return r; }
static inline cw_f32_3 cw_f32_3_cross(cw_f32_3 a, cw_f32_3 b) { cw__vf a_ = cw__ldf(&a.x), b_ = cw__ldf(&b.x); cw_f32_3 r; cw__stf(&r.x, cw__subf(cw__mulf(cw__yzx(a_), cw__zxy(b_)), cw__mulf(cw__zxy(a_), cw__yzx(b_)))); return r; }
#else
static inline cw_f32_3 cw_f32_3_make(float x, float y, float z) { cw_f32_3 r = {x, y, z}; return r; }
static inline cw_f32_3 cw_f32_3_splat(float v) { cw_f32_3 r = {v, v, v}; return r; }
static inline cw_f32_3 cw_f32_3_add(cw_f32_3 a, cw_f32_3 b) { cw_f32_3 r = {a.x + b.x, a.y + b.y, a.z + b.z}; return r; }
static inline cw_f32_3 cw_f32_3_sub(cw_f32_3 a, cw_f32_3 b) { cw_f32_3 r = {a.x - b.x, a.y - b.y, a.z - b.z}; return r; }
static inline cw_f32_3 cw_f32_3_mul(cw_f32_3 a, cw_f32_3 b) { cw_f32_3 r = {a.x * b.x, a.y * b.y, a.z * b.z}; return r; }
static inline cw_f32_3 cw_f32_3_div(cw_f32_3 a, cw_f32_3 b) { cw_f32_3 r = {a.x / b.x, a.y / b.y, a.z / b.z}; return r; }
static inline cw_f32_3 cw_f32_3_scale(cw_f32_3 a, float k) { cw_f32_3 r = {a.x * k, a.y * k, a.z * k}; return r; }
static inline cw_f32_3 cw_f32_3_neg(cw_f32_3 a) { cw_f32_3 r = {-a.x, -a.y, -a.z}; return r; }
static inline float cw_f32_3_dot(cw_f32_3 a, cw_f32_3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline cw_f32_3 cw_f32_3_min(cw_f32_3 a, cw_f32_3 b) { cw_f32_3 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z}; return r; }
static inline cw_f32_3 cw_f32_3_max(cw_f32_3 a, cw_f32_3 b) { cw_f32_3 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z}; return r; }
static inline cw_f32_3 cw_f32_3_clamp(cw_f32_3 v, cw_f32_3 lo, cw_f32_3 hi) { cw_f32_3 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z}; return r; }
static inline cw_f32_3 cw_f32_3_abs(cw_f32_3 a) { cw_f32_3 r = {fabsf(a.x), fabsf(a.y), fabsf(a.z)}; return r; }
static inline float cw_f32_3_length(cw_f32_3 a) { return sqrtf((float)cw_f32_3_dot(a, a)); }
static inline cw_f32_3 cw_f32_3_normalize(cw_f32_3 a) { float l = cw_f32_3_length(a); cw_f32_3 r = {a.x / l, a.y / l, a.z / l}; return r; }
static inline cw_f32_3 cw_f32_3_lerp(cw_f32_3 a, cw_f32_3 b, float t) { cw_f32_3 r = {a.x * (1.0f - t) + b.x * t, a.y * (1.0f - t) + b.y * t, a.z * (1.0f - t) + b.z * t}; return r; }
static inline cw_f32_3 cw_f32_3_cross(cw_f32_3 a, cw_f32_3 b) { cw_f32_3 r = {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; return r; }
#endif
#ifdef __CW_DEVICE__
CW__INTRINSIC("vec4<f32>($0, $1, $2, $3)") cw_f32_4 cw_f32_4_make(float x, float y, float z, float w);
CW__INTRINSIC("vec4<f32>($0)") cw_f32_4 cw_f32_4_splat(float v);
CW__INTRINSIC("($0 + $1)") cw_f32_4 cw_f32_4_add(cw_f32_4 a, cw_f32_4 b);
CW__INTRINSIC("($0 - $1)") cw_f32_4 cw_f32_4_sub(cw_f32_4 a, cw_f32_4 b);
CW__INTRINSIC("($0 * $1)") cw_f32_4 cw_f32_4_mul(cw_f32_4 a, cw_f32_4 b);
CW__INTRINSIC("($0 / $1)") cw_f32_4 cw_f32_4_div(cw_f32_4 a, cw_f32_4 b);
CW__INTRINSIC("($0 * $1)") cw_f32_4 cw_f32_4_scale(cw_f32_4 a, float k);
CW__INTRINSIC("(-$0)") cw_f32_4 cw_f32_4_neg(cw_f32_4 a);
CW__INTRINSIC("dot($0, $1)") float cw_f32_4_dot(cw_f32_4 a, cw_f32_4 b);
CW__INTRINSIC("min($0, $1)") cw_f32_4 cw_f32_4_min(cw_f32_4 a, cw_f32_4 b);
CW__INTRINSIC("max($0, $1)") cw_f32_4 cw_f32_4_max(cw_f32_4 a, cw_f32_4 b);
CW__INTRINSIC("clamp($0, $1, $2)") cw_f32_4 cw_f32_4_clamp(cw_f32_4 v, cw_f32_4 lo, cw_f32_4 hi);
CW__INTRINSIC("abs($0)") cw_f32_4 cw_f32_4_abs(cw_f32_4 a);
CW__INTRINSIC("length($0)") float cw_f32_4_length(cw_f32_4 a);
CW__INTRINSIC("normalize($0)") cw_f32_4 cw_f32_4_normalize(cw_f32_4 a);
CW__INTRINSIC("mix($0, $1, $2)") cw_f32_4 cw_f32_4_lerp(cw_f32_4 a, cw_f32_4 b, float t);
#elif defined(CW_SIMD)
static inline cw_f32_4 cw_f32_4_make(float x, float y, float z, float w) { cw_f32_4 r = {x, y, z, w}; return r; }
static inline cw_f32_4 cw_f32_4_splat(float v) { cw_f32_4 r = {v, v, v, v}; return r; }
static inline cw_f32_4 cw_f32_4_add(cw_f32_4 a, cw_f32_4 b) { cw_f32_4 r; cw__stf(&r.x, cw__addf(cw__ldf(&a.x), cw__ldf(&b.x))); return r; }
static inline cw_f32_4 cw_f32_4_sub(cw_f32_4 a, cw_f32_4 b) { cw_f32_4 r; cw__stf(&r.x, cw__subf(cw__ldf(&a.x), cw__ldf(&b.x))); return r; }
static inline cw_f32_4 cw_f32_4_mul(cw_f32_4 a, cw_f32_4 b) { cw_f32_4 r; cw__stf(&r.x, cw__mulf(cw__ldf(&a.x), cw__ldf(&b.x))); return r; }
static inline cw_f32_4 cw_f32_4_div(cw_f32_4 a, cw_f32_4 b) { cw_f32_4 r; cw__stf(&r.x, cw__divf(cw__ldf(&a.x), cw__ldf(&b.x))); return r; }
static inline cw_f32_4 cw_f32_4_scale(cw_f32_4 a, float k) { cw_f32_4 r; cw__stf(&r.x, cw__mulf(cw__ldf(&a.x), cw__splatf(k))); return r; }
static inline cw_f32_4 cw_f32_4_neg(cw_f32_4 a) { cw_f32_4 r; cw__stf(&r.x, cw__negf(cw__ldf(&a.x))); return r; }
static inline float cw_f32_4_dot(cw_f32_4 a, cw_f32_4 b) { return cw__sumf4(cw__mulf(cw__ldf(&a.x), cw__ldf(&b.x))); }
static inline cw_f32_4 cw_f32_4_min(cw_f32_4 a, cw_f32_4 b) { cw_f32_4 r; cw__stf(&r.x, cw__minf(cw__ldf(&a.x), cw__ldf(&b.x))); return r; }
static inline cw_f32_4 cw_f32_4_max(cw_f32_4 a, cw_f32_4 b) { cw_f32_4 r; cw__stf(&r.x, cw__maxf(cw__ldf(&a.x), cw__ldf(&b.x))); return r; }
static inline cw_f32_4 cw_f32_4_clamp(cw_f32_4 v, cw_f32_4 lo, cw_f32_4 hi) { cw__vf v_ = cw__ldf(&v.x), lo_ = cw__ldf(&lo.x), hi_ = cw__ldf(&hi.x); cw_f32_4 r; cw__stf(&r.x, cw__self(cw__ltf(v_, lo_), lo_, cw__self(cw__gtf(v_, hi_), hi_, v_))); return r; }
static inline cw_f32_4 cw_f32_4_abs(cw_f32_4 a) { cw_f32_4 r; cw__stf(&r.x, cw__absf(cw__ldf(&a.x))); return r; }
static inline float cw_f32_4_length(cw_f32_4 a) { return sqrtf((float)cw_f32_4_dot(a, a)); }
static inline cw_f32_4 cw_f32_4_normalize(cw_f32_4 a) { float l = cw_f32_4_length(a); cw_f32_4 r; cw__stf(&r.x, cw__divf(cw__ldf(&a.x), cw__splatf(l))); return r; }
static inline cw_f32_4 cw_f32_4_lerp(cw_f32_4 a, cw_f32_4 b, float t) { cw_f32_4 r; cw__stf(&r.x, cw__addf(cw__mulf(cw__ldf(&a.x), cw__splatf(1.0f - t)), cw__mulf(cw__ldf(&b.x), cw__splatf(t)))); return r; }
#else
static inline cw_f32_4 cw_f32_4_make(float x, float y, float z, float w) { cw_f32_4 r = {x, y, z, w}; return r; }
static inline cw_f32_4 cw_f32_4_splat(float v) { cw_f32_4 r = {v, v, v, v}; return r; }
static inline cw_f32_4 cw_f32_4_add(cw_f32_4 a, cw_f32_4 b) { cw_f32_4 r = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; return r; }
static inline cw_f32_4 cw_f32_4_sub(cw_f32_4 a, cw_f32_4 b) { cw_f32_4 r = {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; return r; }
static inline cw_f32_4 cw_f32_4_mul(cw_f32_4 a, cw_f32_4 b) { cw_f32_4 r = {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; return r; }
static inline cw_f32_4 cw_f32_4_div(cw_f32_4 a, cw_f32_4 b) { cw_f32_4 r = {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; return r; }
static inline cw_f32_4 cw_f32_4_scale(cw_f32_4 a, float k) { cw_f32_4 r = {a.x * k, a.y * k, a.z * k, a.w * k}; return r; }
static inline cw_f32_4 cw_f32_4_neg(cw_f32_4 a) { cw_f32_4 r = {-a.x, -a.y, -a.z, -a.w}; return r; }
static inline float cw_f32_4_dot(cw_f32_4 a, cw_f32_4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
static inline cw_f32_4 cw_f32_4_min(cw_f32_4 a, cw_f32_4 b) { cw_f32_4 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z, a.w < b.w ? a.w : b.w}; return r; }
static inline cw_f32_4 cw_f32_4_max(cw_f32_4 a, cw_f32_4 b) { cw_f32_4 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w}; return r; }
static inline cw_f32_4 cw_f32_4_clamp(cw_f32_4 v, cw_f32_4 lo, cw_f32_4 hi) { cw_f32_4 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z, v.w < lo.w ? lo.w : v.w > hi.w ? hi.w : v.w}; return r; }
static inline cw_f32_4 cw_f32_4_abs(cw_f32_4 a) { cw_f32_4 r = {fabsf(a.x), fabsf(a.y), fabsf(a.z), fabsf(a.w)}; return r; }
static inline float cw_f32_4_length(cw_f32_4 a) { return sqrtf((float)cw_f32_4_dot(a, a)); }
static inline cw_f32_4 cw_f32_4_normalize(cw_f32_4 a) { float l = cw_f32_4_length(a); cw_f32_4 r = {a.x / l, a.y / l, a.z / l, a.w / l}; return r; }
static inline cw_f32_4 cw_f32_4_lerp(cw_f32_4 a, cw_f32_4 b, float t) { cw_f32_4 r = {a.x * (1.0f - t) + b.x * t, a.y * (1.0f - t) + b.y * t, a.z * (1.0f - t) + b.z * t, a.w * (1.0f - t) + b.w * t}; return r; }
#endif

/* ------------------------------------------------------------- int vectors */
#ifdef __CW_DEVICE__
CW__INTRINSIC("vec2<i32>($0, $1)") cw_i32_2 cw_i32_2_make(int x, int y);
CW__INTRINSIC("vec2<i32>($0)") cw_i32_2 cw_i32_2_splat(int v);
CW__INTRINSIC("($0 + $1)") cw_i32_2 cw_i32_2_add(cw_i32_2 a, cw_i32_2 b);
CW__INTRINSIC("($0 - $1)") cw_i32_2 cw_i32_2_sub(cw_i32_2 a, cw_i32_2 b);
CW__INTRINSIC("($0 * $1)") cw_i32_2 cw_i32_2_mul(cw_i32_2 a, cw_i32_2 b);
CW__INTRINSIC("($0 / $1)") cw_i32_2 cw_i32_2_div(cw_i32_2 a, cw_i32_2 b);
CW__INTRINSIC("($0 * $1)") cw_i32_2 cw_i32_2_scale(cw_i32_2 a, int k);
CW__INTRINSIC("(-$0)") cw_i32_2 cw_i32_2_neg(cw_i32_2 a);
CW__INTRINSIC("dot($0, $1)") int cw_i32_2_dot(cw_i32_2 a, cw_i32_2 b);
CW__INTRINSIC("min($0, $1)") cw_i32_2 cw_i32_2_min(cw_i32_2 a, cw_i32_2 b);
CW__INTRINSIC("max($0, $1)") cw_i32_2 cw_i32_2_max(cw_i32_2 a, cw_i32_2 b);
CW__INTRINSIC("clamp($0, $1, $2)") cw_i32_2 cw_i32_2_clamp(cw_i32_2 v, cw_i32_2 lo, cw_i32_2 hi);
CW__INTRINSIC("abs($0)") cw_i32_2 cw_i32_2_abs(cw_i32_2 a);
#elif defined(CW_SIMD)
static inline cw_i32_2 cw_i32_2_make(int x, int y) { cw_i32_2 r = {x, y}; return r; }
static inline cw_i32_2 cw_i32_2_splat(int v) { cw_i32_2 r = {v, v}; return r; }
static inline cw_i32_2 cw_i32_2_add(cw_i32_2 a, cw_i32_2 b) { cw_i32_2 r; cw__sti2(&r.x, cw__addi(cw__ldi2(&a.x), cw__ldi2(&b.x))); return r; }
static inline cw_i32_2 cw_i32_2_sub(cw_i32_2 a, cw_i32_2 b) { cw_i32_2 r; cw__sti2(&r.x, cw__subi(cw__ldi2(&a.x), cw__ldi2(&b.x))); return r; }
static inline cw_i32_2 cw_i32_2_mul(cw_i32_2 a, cw_i32_2 b) { cw_i32_2 r; cw__sti2(&r.x, cw__muli(cw__ldi2(&a.x), cw__ldi2(&b.x))); return r; }
static inline cw_i32_2 cw_i32_2_div(cw_i32_2 a, cw_i32_2 b) { cw_i32_2 r = {a.x / b.x, a.y / b.y}; return r; }
static inline cw_i32_2 cw_i32_2_scale(cw_i32_2 a, int k) { cw_i32_2 r; cw__sti2(&r.x, cw__muli(cw__ldi2(&a.x), cw__splati(k))); return r; }
static inline cw_i32_2 cw_i32_2_neg(cw_i32_2 a) { cw_i32_2 r; cw__sti2(&r.x, cw__negi(cw__ldi2(&a.x))); return r; }
static inline int cw_i32_2_dot(cw_i32_2 a, cw_i32_2 b) { return (int)cw__sumi2(cw__muli(cw__ldi2(&a.x), cw__ldi2(&b.x))); }
static inline cw_i32_2 cw_i32_2_min(cw_i32_2 a, cw_i32_2 b) { cw_i32_2 r; cw__sti2(&r.x, cw__mins(cw__ldi2(&a.x), cw__ldi2(&b.x))); return r; }
static inline cw_i32_2 cw_i32_2_max(cw_i32_2 a, cw_i32_2 b) { cw_i32_2 r; cw__sti2(&r.x, cw__maxs(cw__ldi2(&a.x), cw__ldi2(&b.x))); return r; }
static inline cw_i32_2 cw_i32_2_clamp(cw_i32_2 v, cw_i32_2 lo, cw_i32_2 hi) { cw__vi v_ = cw__ldi2(&v.x), lo_ = cw__ldi2(&lo.x), hi_ = cw__ldi2(&hi.x); cw_i32_2 r; cw__sti2(&r.x, cw__seli(cw__lts(v_, lo_), lo_, cw__seli(cw__gts(v_, hi_), hi_, v_))); return r; }
static inline cw_i32_2 cw_i32_2_abs(cw_i32_2 a) { cw_i32_2 r; cw__sti2(&r.x, cw__absi(cw__ldi2(&a.x))); return r; }
#else
static inline cw_i32_2 cw_i32_2_make(int x, int y) { cw_i32_2 r = {x, y}; return r; }
static inline cw_i32_2 cw_i32_2_splat(int v) { cw_i32_2 r = {v, v}; return r; }
static inline cw_i32_2 cw_i32_2_add(cw_i32_2 a, cw_i32_2 b) { cw_i32_2 r = {a.x + b.x, a.y + b.y}; return r; }
static inline cw_i32_2 cw_i32_2_sub(cw_i32_2 a, cw_i32_2 b) { cw_i32_2 r = {a.x - b.x, a.y - b.y}; return r; }
static inline cw_i32_2 cw_i32_2_mul(cw_i32_2 a, cw_i32_2 b) { cw_i32_2 r = {a.x * b.x, a.y * b.y}; return r; }
static inline cw_i32_2 cw_i32_2_div(cw_i32_2 a, cw_i32_2 b) { cw_i32_2 r = {a.x / b.x, a.y / b.y}; return r; }
static inline cw_i32_2 cw_i32_2_scale(cw_i32_2 a, int k) { cw_i32_2 r = {a.x * k, a.y * k}; return r; }
static inline cw_i32_2 cw_i32_2_neg(cw_i32_2 a) { cw_i32_2 r = {-a.x, -a.y}; return r; }
static inline int cw_i32_2_dot(cw_i32_2 a, cw_i32_2 b) { return a.x * b.x + a.y * b.y; }
static inline cw_i32_2 cw_i32_2_min(cw_i32_2 a, cw_i32_2 b) { cw_i32_2 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y}; return r; }
static inline cw_i32_2 cw_i32_2_max(cw_i32_2 a, cw_i32_2 b) { cw_i32_2 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y}; return r; }
static inline cw_i32_2 cw_i32_2_clamp(cw_i32_2 v, cw_i32_2 lo, cw_i32_2 hi) { cw_i32_2 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y}; return r; }
static inline cw_i32_2 cw_i32_2_abs(cw_i32_2 a) { cw_i32_2 r = {(int)(a.x < 0 ? 0u - (unsigned)a.x : (unsigned)a.x), (int)(a.y < 0 ? 0u - (unsigned)a.y : (unsigned)a.y)}; return r; }
#endif
#ifdef __CW_DEVICE__
CW__INTRINSIC("vec3<i32>($0, $1, $2)") cw_i32_3 cw_i32_3_make(int x, int y, int z);
CW__INTRINSIC("vec3<i32>($0)") cw_i32_3 cw_i32_3_splat(int v);
CW__INTRINSIC("($0 + $1)") cw_i32_3 cw_i32_3_add(cw_i32_3 a, cw_i32_3 b);
CW__INTRINSIC("($0 - $1)") cw_i32_3 cw_i32_3_sub(cw_i32_3 a, cw_i32_3 b);
CW__INTRINSIC("($0 * $1)") cw_i32_3 cw_i32_3_mul(cw_i32_3 a, cw_i32_3 b);
CW__INTRINSIC("($0 / $1)") cw_i32_3 cw_i32_3_div(cw_i32_3 a, cw_i32_3 b);
CW__INTRINSIC("($0 * $1)") cw_i32_3 cw_i32_3_scale(cw_i32_3 a, int k);
CW__INTRINSIC("(-$0)") cw_i32_3 cw_i32_3_neg(cw_i32_3 a);
CW__INTRINSIC("dot($0, $1)") int cw_i32_3_dot(cw_i32_3 a, cw_i32_3 b);
CW__INTRINSIC("min($0, $1)") cw_i32_3 cw_i32_3_min(cw_i32_3 a, cw_i32_3 b);
CW__INTRINSIC("max($0, $1)") cw_i32_3 cw_i32_3_max(cw_i32_3 a, cw_i32_3 b);
CW__INTRINSIC("clamp($0, $1, $2)") cw_i32_3 cw_i32_3_clamp(cw_i32_3 v, cw_i32_3 lo, cw_i32_3 hi);
CW__INTRINSIC("abs($0)") cw_i32_3 cw_i32_3_abs(cw_i32_3 a);
#elif defined(CW_SIMD)
static inline cw_i32_3 cw_i32_3_make(int x, int y, int z) { cw_i32_3 r = {x, y, z}; return r; }
static inline cw_i32_3 cw_i32_3_splat(int v) { cw_i32_3 r = {v, v, v}; return r; }
static inline cw_i32_3 cw_i32_3_add(cw_i32_3 a, cw_i32_3 b) { cw_i32_3 r; cw__sti(&r.x, cw__addi(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_i32_3 cw_i32_3_sub(cw_i32_3 a, cw_i32_3 b) { cw_i32_3 r; cw__sti(&r.x, cw__subi(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_i32_3 cw_i32_3_mul(cw_i32_3 a, cw_i32_3 b) { cw_i32_3 r; cw__sti(&r.x, cw__muli(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_i32_3 cw_i32_3_div(cw_i32_3 a, cw_i32_3 b) { cw_i32_3 r = {a.x / b.x, a.y / b.y, a.z / b.z}; return r; }
static inline cw_i32_3 cw_i32_3_scale(cw_i32_3 a, int k) { cw_i32_3 r; cw__sti(&r.x, cw__muli(cw__ldi(&a.x), cw__splati(k))); return r; }
static inline cw_i32_3 cw_i32_3_neg(cw_i32_3 a) { cw_i32_3 r; cw__sti(&r.x, cw__negi(cw__ldi(&a.x))); return r; }
static inline int cw_i32_3_dot(cw_i32_3 a, cw_i32_3 b) { return (int)cw__sumi3(cw__muli(cw__ldi(&a.x), cw__ldi(&b.x))); }
static inline cw_i32_3 cw_i32_3_min(cw_i32_3 a, cw_i32_3 b) { cw_i32_3 r; cw__sti(&r.x, cw__mins(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_i32_3 cw_i32_3_max(cw_i32_3 a, cw_i32_3 b) { cw_i32_3 r; cw__sti(&r.x, cw__maxs(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_i32_3 cw_i32_3_clamp(cw_i32_3 v, cw_i32_3 lo, cw_i32_3 hi) { cw__vi v_ = cw__ldi(&v.x), lo_ = cw__ldi(&lo.x), hi_ = cw__ldi(&hi.x); cw_i32_3 r; cw__sti(&r.x, cw__seli(cw__lts(v_, lo_), lo_, cw__seli(cw__gts(v_, hi_), hi_, v_))); return r; }
static inline cw_i32_3 cw_i32_3_abs(cw_i32_3 a) { cw_i32_3 r; cw__sti(&r.x, cw__absi(cw__ldi(&a.x))); return r; }
#else
static inline cw_i32_3 cw_i32_3_make(int x, int y, int z) { cw_i32_3 r = {x, y, z}; return r; }
static inline cw_i32_3 cw_i32_3_splat(int v) { cw_i32_3 r = {v, v, v}; return r; }
static inline cw_i32_3 cw_i32_3_add(cw_i32_3 a, cw_i32_3 b) { cw_i32_3 r = {a.x + b.x, a.y + b.y, a.z + b.z}; return r; }
static inline cw_i32_3 cw_i32_3_sub(cw_i32_3 a, cw_i32_3 b) { cw_i32_3 r = {a.x - b.x, a.y - b.y, a.z - b.z}; return r; }
static inline cw_i32_3 cw_i32_3_mul(cw_i32_3 a, cw_i32_3 b) { cw_i32_3 r = {a.x * b.x, a.y * b.y, a.z * b.z}; return r; }
static inline cw_i32_3 cw_i32_3_div(cw_i32_3 a, cw_i32_3 b) { cw_i32_3 r = {a.x / b.x, a.y / b.y, a.z / b.z}; return r; }
static inline cw_i32_3 cw_i32_3_scale(cw_i32_3 a, int k) { cw_i32_3 r = {a.x * k, a.y * k, a.z * k}; return r; }
static inline cw_i32_3 cw_i32_3_neg(cw_i32_3 a) { cw_i32_3 r = {-a.x, -a.y, -a.z}; return r; }
static inline int cw_i32_3_dot(cw_i32_3 a, cw_i32_3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline cw_i32_3 cw_i32_3_min(cw_i32_3 a, cw_i32_3 b) { cw_i32_3 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z}; return r; }
static inline cw_i32_3 cw_i32_3_max(cw_i32_3 a, cw_i32_3 b) { cw_i32_3 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z}; return r; }
static inline cw_i32_3 cw_i32_3_clamp(cw_i32_3 v, cw_i32_3 lo, cw_i32_3 hi) { cw_i32_3 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z}; return r; }
static inline cw_i32_3 cw_i32_3_abs(cw_i32_3 a) { cw_i32_3 r = {(int)(a.x < 0 ? 0u - (unsigned)a.x : (unsigned)a.x), (int)(a.y < 0 ? 0u - (unsigned)a.y : (unsigned)a.y), (int)(a.z < 0 ? 0u - (unsigned)a.z : (unsigned)a.z)}; return r; }
#endif
#ifdef __CW_DEVICE__
CW__INTRINSIC("vec4<i32>($0, $1, $2, $3)") cw_i32_4 cw_i32_4_make(int x, int y, int z, int w);
CW__INTRINSIC("vec4<i32>($0)") cw_i32_4 cw_i32_4_splat(int v);
CW__INTRINSIC("($0 + $1)") cw_i32_4 cw_i32_4_add(cw_i32_4 a, cw_i32_4 b);
CW__INTRINSIC("($0 - $1)") cw_i32_4 cw_i32_4_sub(cw_i32_4 a, cw_i32_4 b);
CW__INTRINSIC("($0 * $1)") cw_i32_4 cw_i32_4_mul(cw_i32_4 a, cw_i32_4 b);
CW__INTRINSIC("($0 / $1)") cw_i32_4 cw_i32_4_div(cw_i32_4 a, cw_i32_4 b);
CW__INTRINSIC("($0 * $1)") cw_i32_4 cw_i32_4_scale(cw_i32_4 a, int k);
CW__INTRINSIC("(-$0)") cw_i32_4 cw_i32_4_neg(cw_i32_4 a);
CW__INTRINSIC("dot($0, $1)") int cw_i32_4_dot(cw_i32_4 a, cw_i32_4 b);
CW__INTRINSIC("min($0, $1)") cw_i32_4 cw_i32_4_min(cw_i32_4 a, cw_i32_4 b);
CW__INTRINSIC("max($0, $1)") cw_i32_4 cw_i32_4_max(cw_i32_4 a, cw_i32_4 b);
CW__INTRINSIC("clamp($0, $1, $2)") cw_i32_4 cw_i32_4_clamp(cw_i32_4 v, cw_i32_4 lo, cw_i32_4 hi);
CW__INTRINSIC("abs($0)") cw_i32_4 cw_i32_4_abs(cw_i32_4 a);
#elif defined(CW_SIMD)
static inline cw_i32_4 cw_i32_4_make(int x, int y, int z, int w) { cw_i32_4 r = {x, y, z, w}; return r; }
static inline cw_i32_4 cw_i32_4_splat(int v) { cw_i32_4 r = {v, v, v, v}; return r; }
static inline cw_i32_4 cw_i32_4_add(cw_i32_4 a, cw_i32_4 b) { cw_i32_4 r; cw__sti(&r.x, cw__addi(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_i32_4 cw_i32_4_sub(cw_i32_4 a, cw_i32_4 b) { cw_i32_4 r; cw__sti(&r.x, cw__subi(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_i32_4 cw_i32_4_mul(cw_i32_4 a, cw_i32_4 b) { cw_i32_4 r; cw__sti(&r.x, cw__muli(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_i32_4 cw_i32_4_div(cw_i32_4 a, cw_i32_4 b) { cw_i32_4 r = {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; return r; }
static inline cw_i32_4 cw_i32_4_scale(cw_i32_4 a, int k) { cw_i32_4 r; cw__sti(&r.x, cw__muli(cw__ldi(&a.x), cw__splati(k))); return r; }
static inline cw_i32_4 cw_i32_4_neg(cw_i32_4 a) { cw_i32_4 r; cw__sti(&r.x, cw__negi(cw__ldi(&a.x))); return r; }
static inline int cw_i32_4_dot(cw_i32_4 a, cw_i32_4 b) { return (int)cw__sumi4(cw__muli(cw__ldi(&a.x), cw__ldi(&b.x))); }
static inline cw_i32_4 cw_i32_4_min(cw_i32_4 a, cw_i32_4 b) { cw_i32_4 r; cw__sti(&r.x, cw__mins(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_i32_4 cw_i32_4_max(cw_i32_4 a, cw_i32_4 b) { cw_i32_4 r; cw__sti(&r.x, cw__maxs(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_i32_4 cw_i32_4_clamp(cw_i32_4 v, cw_i32_4 lo, cw_i32_4 hi) { cw__vi v_ = cw__ldi(&v.x), lo_ = cw__ldi(&lo.x), hi_ = cw__ldi(&hi.x); cw_i32_4 r; cw__sti(&r.x, cw__seli(cw__lts(v_, lo_), lo_, cw__seli(cw__gts(v_, hi_), hi_, v_))); return r; }
static inline cw_i32_4 cw_i32_4_abs(cw_i32_4 a) { cw_i32_4 r; cw__sti(&r.x, cw__absi(cw__ldi(&a.x))); return r; }
#else
static inline cw_i32_4 cw_i32_4_make(int x, int y, int z, int w) { cw_i32_4 r = {x, y, z, w}; return r; }
static inline cw_i32_4 cw_i32_4_splat(int v) { cw_i32_4 r = {v, v, v, v}; return r; }
static inline cw_i32_4 cw_i32_4_add(cw_i32_4 a, cw_i32_4 b) { cw_i32_4 r = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; return r; }
static inline cw_i32_4 cw_i32_4_sub(cw_i32_4 a, cw_i32_4 b) { cw_i32_4 r = {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; return r; }
static inline cw_i32_4 cw_i32_4_mul(cw_i32_4 a, cw_i32_4 b) { cw_i32_4 r = {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; return r; }
static inline cw_i32_4 cw_i32_4_div(cw_i32_4 a, cw_i32_4 b) { cw_i32_4 r = {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; return r; }
static inline cw_i32_4 cw_i32_4_scale(cw_i32_4 a, int k) { cw_i32_4 r = {a.x * k, a.y * k, a.z * k, a.w * k}; return r; }
static inline cw_i32_4 cw_i32_4_neg(cw_i32_4 a) { cw_i32_4 r = {-a.x, -a.y, -a.z, -a.w}; return r; }
static inline int cw_i32_4_dot(cw_i32_4 a, cw_i32_4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
static inline cw_i32_4 cw_i32_4_min(cw_i32_4 a, cw_i32_4 b) { cw_i32_4 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z, a.w < b.w ? a.w : b.w}; return r; }
static inline cw_i32_4 cw_i32_4_max(cw_i32_4 a, cw_i32_4 b) { cw_i32_4 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w}; return r; }
static inline cw_i32_4 cw_i32_4_clamp(cw_i32_4 v, cw_i32_4 lo, cw_i32_4 hi) { cw_i32_4 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z, v.w < lo.w ? lo.w : v.w > hi.w ? hi.w : v.w}; return r; }
static inline cw_i32_4 cw_i32_4_abs(cw_i32_4 a) { cw_i32_4 r = {(int)(a.x < 0 ? 0u - (unsigned)a.x : (unsigned)a.x), (int)(a.y < 0 ? 0u - (unsigned)a.y : (unsigned)a.y), (int)(a.z < 0 ? 0u - (unsigned)a.z : (unsigned)a.z), (int)(a.w < 0 ? 0u - (unsigned)a.w : (unsigned)a.w)}; return r; }
#endif

/* ------------------------------------------------------------- uint vectors */
#ifdef __CW_DEVICE__
CW__INTRINSIC("vec2<u32>($0, $1)") cw_u32_2 cw_u32_2_make(unsigned x, unsigned y);
CW__INTRINSIC("vec2<u32>($0)") cw_u32_2 cw_u32_2_splat(unsigned v);
CW__INTRINSIC("($0 + $1)") cw_u32_2 cw_u32_2_add(cw_u32_2 a, cw_u32_2 b);
CW__INTRINSIC("($0 - $1)") cw_u32_2 cw_u32_2_sub(cw_u32_2 a, cw_u32_2 b);
CW__INTRINSIC("($0 * $1)") cw_u32_2 cw_u32_2_mul(cw_u32_2 a, cw_u32_2 b);
CW__INTRINSIC("($0 / $1)") cw_u32_2 cw_u32_2_div(cw_u32_2 a, cw_u32_2 b);
CW__INTRINSIC("($0 * $1)") cw_u32_2 cw_u32_2_scale(cw_u32_2 a, unsigned k);
CW__INTRINSIC("dot($0, $1)") unsigned cw_u32_2_dot(cw_u32_2 a, cw_u32_2 b);
CW__INTRINSIC("min($0, $1)") cw_u32_2 cw_u32_2_min(cw_u32_2 a, cw_u32_2 b);
CW__INTRINSIC("max($0, $1)") cw_u32_2 cw_u32_2_max(cw_u32_2 a, cw_u32_2 b);
CW__INTRINSIC("clamp($0, $1, $2)") cw_u32_2 cw_u32_2_clamp(cw_u32_2 v, cw_u32_2 lo, cw_u32_2 hi);
#elif defined(CW_SIMD)
static inline cw_u32_2 cw_u32_2_make(unsigned x, unsigned y) { cw_u32_2 r = {x, y}; return r; }
static inline cw_u32_2 cw_u32_2_splat(unsigned v) { cw_u32_2 r = {v, v}; return r; }
static inline cw_u32_2 cw_u32_2_add(cw_u32_2 a, cw_u32_2 b) { cw_u32_2 r; cw__sti2(&r.x, cw__addi(cw__ldi2(&a.x), cw__ldi2(&b.x))); return r; }
static inline cw_u32_2 cw_u32_2_sub(cw_u32_2 a, cw_u32_2 b) { cw_u32_2 r; cw__sti2(&r.x, cw__subi(cw__ldi2(&a.x), cw__ldi2(&b.x))); return r; }
static inline cw_u32_2 cw_u32_2_mul(cw_u32_2 a, cw_u32_2 b) { cw_u32_2 r; cw__sti2(&r.x, cw__muli(cw__ldi2(&a.x), cw__ldi2(&b.x))); return r; }
static inline cw_u32_2 cw_u32_2_div(cw_u32_2 a, cw_u32_2 b) { cw_u32_2 r = {a.x / b.x, a.y / b.y}; return r; }
static inline cw_u32_2 cw_u32_2_scale(cw_u32_2 a, unsigned k) { cw_u32_2 r; cw__sti2(&r.x, cw__muli(cw__ldi2(&a.x), cw__splati(k))); return r; }
static inline unsigned cw_u32_2_dot(cw_u32_2 a, cw_u32_2 b) { return (unsigned)cw__sumi2(cw__muli(cw__ldi2(&a.x), cw__ldi2(&b.x))); }
static inline cw_u32_2 cw_u32_2_min(cw_u32_2 a, cw_u32_2 b) { cw_u32_2 r; cw__sti2(&r.x, cw__minu(cw__ldi2(&a.x), cw__ldi2(&b.x))); return r; }
static inline cw_u32_2 cw_u32_2_max(cw_u32_2 a, cw_u32_2 b) { cw_u32_2 r; cw__sti2(&r.x, cw__maxu(cw__ldi2(&a.x), cw__ldi2(&b.x))); return r; }
static inline cw_u32_2 cw_u32_2_clamp(cw_u32_2 v, cw_u32_2 lo, cw_u32_2 hi) { cw__vi v_ = cw__ldi2(&v.x), lo_ = cw__ldi2(&lo.x), hi_ = cw__ldi2(&hi.x); cw_u32_2 r; cw__sti2(&r.x, cw__seli(cw__ltu(v_, lo_), lo_, cw__seli(cw__gtu(v_, hi_), hi_, v_))); return r; }
#else
static inline cw_u32_2 cw_u32_2_make(unsigned x, unsigned y) { cw_u32_2 r = {x, y}; return r; }
static inline cw_u32_2 cw_u32_2_splat(unsigned v) { cw_u32_2 r = {v, v}; return r; }
static inline cw_u32_2 cw_u32_2_add(cw_u32_2 a, cw_u32_2 b) { cw_u32_2 r = {a.x + b.x, a.y + b.y}; return r; }
static inline cw_u32_2 cw_u32_2_sub(cw_u32_2 a, cw_u32_2 b) { cw_u32_2 r = {a.x - b.x, a.y - b.y}; return r; }
static inline cw_u32_2 cw_u32_2_mul(cw_u32_2 a, cw_u32_2 b) { cw_u32_2 r = {a.x * b.x, a.y * b.y}; return r; }
static inline cw_u32_2 cw_u32_2_div(cw_u32_2 a, cw_u32_2 b) { cw_u32_2 r = {a.x / b.x, a.y / b.y}; return r; }
static inline cw_u32_2 cw_u32_2_scale(cw_u32_2 a, unsigned k) { cw_u32_2 r = {a.x * k, a.y * k}; return r; }
static inline unsigned cw_u32_2_dot(cw_u32_2 a, cw_u32_2 b) { return a.x * b.x + a.y * b.y; }
static inline cw_u32_2 cw_u32_2_min(cw_u32_2 a, cw_u32_2 b) { cw_u32_2 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y}; return r; }
static inline cw_u32_2 cw_u32_2_max(cw_u32_2 a, cw_u32_2 b) { cw_u32_2 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y}; return r; }
static inline cw_u32_2 cw_u32_2_clamp(cw_u32_2 v, cw_u32_2 lo, cw_u32_2 hi) { cw_u32_2 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y}; return r; }
#endif
#ifdef __CW_DEVICE__
CW__INTRINSIC("vec3<u32>($0, $1, $2)") cw_u32_3 cw_u32_3_make(unsigned x, unsigned y, unsigned z);
CW__INTRINSIC("vec3<u32>($0)") cw_u32_3 cw_u32_3_splat(unsigned v);
CW__INTRINSIC("($0 + $1)") cw_u32_3 cw_u32_3_add(cw_u32_3 a, cw_u32_3 b);
CW__INTRINSIC("($0 - $1)") cw_u32_3 cw_u32_3_sub(cw_u32_3 a, cw_u32_3 b);
CW__INTRINSIC("($0 * $1)") cw_u32_3 cw_u32_3_mul(cw_u32_3 a, cw_u32_3 b);
CW__INTRINSIC("($0 / $1)") cw_u32_3 cw_u32_3_div(cw_u32_3 a, cw_u32_3 b);
CW__INTRINSIC("($0 * $1)") cw_u32_3 cw_u32_3_scale(cw_u32_3 a, unsigned k);
CW__INTRINSIC("dot($0, $1)") unsigned cw_u32_3_dot(cw_u32_3 a, cw_u32_3 b);
CW__INTRINSIC("min($0, $1)") cw_u32_3 cw_u32_3_min(cw_u32_3 a, cw_u32_3 b);
CW__INTRINSIC("max($0, $1)") cw_u32_3 cw_u32_3_max(cw_u32_3 a, cw_u32_3 b);
CW__INTRINSIC("clamp($0, $1, $2)") cw_u32_3 cw_u32_3_clamp(cw_u32_3 v, cw_u32_3 lo, cw_u32_3 hi);
#elif defined(CW_SIMD)
static inline cw_u32_3 cw_u32_3_make(unsigned x, unsigned y, unsigned z) { cw_u32_3 r = {x, y, z}; return r; }
static inline cw_u32_3 cw_u32_3_splat(unsigned v) { cw_u32_3 r = {v, v, v}; return r; }
static inline cw_u32_3 cw_u32_3_add(cw_u32_3 a, cw_u32_3 b) { cw_u32_3 r; cw__sti(&r.x, cw__addi(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_u32_3 cw_u32_3_sub(cw_u32_3 a, cw_u32_3 b) { cw_u32_3 r; cw__sti(&r.x, cw__subi(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_u32_3 cw_u32_3_mul(cw_u32_3 a, cw_u32_3 b) { cw_u32_3 r; cw__sti(&r.x, cw__muli(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_u32_3 cw_u32_3_div(cw_u32_3 a, cw_u32_3 b) { cw_u32_3 r = {a.x / b.x, a.y / b.y, a.z / b.z}; return r; }
static inline cw_u32_3 cw_u32_3_scale(cw_u32_3 a, unsigned k) { cw_u32_3 r; cw__sti(&r.x, cw__muli(cw__ldi(&a.x), cw__splati(k))); return r; }
static inline unsigned cw_u32_3_dot(cw_u32_3 a, cw_u32_3 b) { return (unsigned)cw__sumi3(cw__muli(cw__ldi(&a.x), cw__ldi(&b.x))); }
static inline cw_u32_3 cw_u32_3_min(cw_u32_3 a, cw_u32_3 b) { cw_u32_3 r; cw__sti(&r.x, cw__minu(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_u32_3 cw_u32_3_max(cw_u32_3 a, cw_u32_3 b) { cw_u32_3 r; cw__sti(&r.x, cw__maxu(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_u32_3 cw_u32_3_clamp(cw_u32_3 v, cw_u32_3 lo, cw_u32_3 hi) { cw__vi v_ = cw__ldi(&v.x), lo_ = cw__ldi(&lo.x), hi_ = cw__ldi(&hi.x); cw_u32_3 r; cw__sti(&r.x, cw__seli(cw__ltu(v_, lo_), lo_, cw__seli(cw__gtu(v_, hi_), hi_, v_))); return r; }
#else
static inline cw_u32_3 cw_u32_3_make(unsigned x, unsigned y, unsigned z) { cw_u32_3 r = {x, y, z}; return r; }
static inline cw_u32_3 cw_u32_3_splat(unsigned v) { cw_u32_3 r = {v, v, v}; return r; }
static inline cw_u32_3 cw_u32_3_add(cw_u32_3 a, cw_u32_3 b) { cw_u32_3 r = {a.x + b.x, a.y + b.y, a.z + b.z}; return r; }
static inline cw_u32_3 cw_u32_3_sub(cw_u32_3 a, cw_u32_3 b) { cw_u32_3 r = {a.x - b.x, a.y - b.y, a.z - b.z}; return r; }
static inline cw_u32_3 cw_u32_3_mul(cw_u32_3 a, cw_u32_3 b) { cw_u32_3 r = {a.x * b.x, a.y * b.y, a.z * b.z}; return r; }
static inline cw_u32_3 cw_u32_3_div(cw_u32_3 a, cw_u32_3 b) { cw_u32_3 r = {a.x / b.x, a.y / b.y, a.z / b.z}; return r; }
static inline cw_u32_3 cw_u32_3_scale(cw_u32_3 a, unsigned k) { cw_u32_3 r = {a.x * k, a.y * k, a.z * k}; return r; }
static inline unsigned cw_u32_3_dot(cw_u32_3 a, cw_u32_3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline cw_u32_3 cw_u32_3_min(cw_u32_3 a, cw_u32_3 b) { cw_u32_3 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z}; return r; }
static inline cw_u32_3 cw_u32_3_max(cw_u32_3 a, cw_u32_3 b) { cw_u32_3 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z}; return r; }
static inline cw_u32_3 cw_u32_3_clamp(cw_u32_3 v, cw_u32_3 lo, cw_u32_3 hi) { cw_u32_3 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z}; return r; }
#endif
#ifdef __CW_DEVICE__
CW__INTRINSIC("vec4<u32>($0, $1, $2, $3)") cw_u32_4 cw_u32_4_make(unsigned x, unsigned y, unsigned z, unsigned w);
CW__INTRINSIC("vec4<u32>($0)") cw_u32_4 cw_u32_4_splat(unsigned v);
CW__INTRINSIC("($0 + $1)") cw_u32_4 cw_u32_4_add(cw_u32_4 a, cw_u32_4 b);
CW__INTRINSIC("($0 - $1)") cw_u32_4 cw_u32_4_sub(cw_u32_4 a, cw_u32_4 b);
CW__INTRINSIC("($0 * $1)") cw_u32_4 cw_u32_4_mul(cw_u32_4 a, cw_u32_4 b);
CW__INTRINSIC("($0 / $1)") cw_u32_4 cw_u32_4_div(cw_u32_4 a, cw_u32_4 b);
CW__INTRINSIC("($0 * $1)") cw_u32_4 cw_u32_4_scale(cw_u32_4 a, unsigned k);
CW__INTRINSIC("dot($0, $1)") unsigned cw_u32_4_dot(cw_u32_4 a, cw_u32_4 b);
CW__INTRINSIC("min($0, $1)") cw_u32_4 cw_u32_4_min(cw_u32_4 a, cw_u32_4 b);
CW__INTRINSIC("max($0, $1)") cw_u32_4 cw_u32_4_max(cw_u32_4 a, cw_u32_4 b);
CW__INTRINSIC("clamp($0, $1, $2)") cw_u32_4 cw_u32_4_clamp(cw_u32_4 v, cw_u32_4 lo, cw_u32_4 hi);
#elif defined(CW_SIMD)
static inline cw_u32_4 cw_u32_4_make(unsigned x, unsigned y, unsigned z, unsigned w) { cw_u32_4 r = {x, y, z, w}; return r; }
static inline cw_u32_4 cw_u32_4_splat(unsigned v) { cw_u32_4 r = {v, v, v, v}; return r; }
static inline cw_u32_4 cw_u32_4_add(cw_u32_4 a, cw_u32_4 b) { cw_u32_4 r; cw__sti(&r.x, cw__addi(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_u32_4 cw_u32_4_sub(cw_u32_4 a, cw_u32_4 b) { cw_u32_4 r; cw__sti(&r.x, cw__subi(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_u32_4 cw_u32_4_mul(cw_u32_4 a, cw_u32_4 b) { cw_u32_4 r; cw__sti(&r.x, cw__muli(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_u32_4 cw_u32_4_div(cw_u32_4 a, cw_u32_4 b) { cw_u32_4 r = {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; return r; }
static inline cw_u32_4 cw_u32_4_scale(cw_u32_4 a, unsigned k) { cw_u32_4 r; cw__sti(&r.x, cw__muli(cw__ldi(&a.x), cw__splati(k))); return r; }
static inline unsigned cw_u32_4_dot(cw_u32_4 a, cw_u32_4 b) { return (unsigned)cw__sumi4(cw__muli(cw__ldi(&a.x), cw__ldi(&b.x))); }
static inline cw_u32_4 cw_u32_4_min(cw_u32_4 a, cw_u32_4 b) { cw_u32_4 r; cw__sti(&r.x, cw__minu(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_u32_4 cw_u32_4_max(cw_u32_4 a, cw_u32_4 b) { cw_u32_4 r; cw__sti(&r.x, cw__maxu(cw__ldi(&a.x), cw__ldi(&b.x))); return r; }
static inline cw_u32_4 cw_u32_4_clamp(cw_u32_4 v, cw_u32_4 lo, cw_u32_4 hi) { cw__vi v_ = cw__ldi(&v.x), lo_ = cw__ldi(&lo.x), hi_ = cw__ldi(&hi.x); cw_u32_4 r; cw__sti(&r.x, cw__seli(cw__ltu(v_, lo_), lo_, cw__seli(cw__gtu(v_, hi_), hi_, v_))); return r; }
#else
static inline cw_u32_4 cw_u32_4_make(unsigned x, unsigned y, unsigned z, unsigned w) { cw_u32_4 r = {x, y, z, w}; return r; }
static inline cw_u32_4 cw_u32_4_splat(unsigned v) { cw_u32_4 r = {v, v, v, v}; return r; }
static inline cw_u32_4 cw_u32_4_add(cw_u32_4 a, cw_u32_4 b) { cw_u32_4 r = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; return r; }
static inline cw_u32_4 cw_u32_4_sub(cw_u32_4 a, cw_u32_4 b) { cw_u32_4 r = {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; return r; }
static inline cw_u32_4 cw_u32_4_mul(cw_u32_4 a, cw_u32_4 b) { cw_u32_4 r = {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; return r; }
static inline cw_u32_4 cw_u32_4_div(cw_u32_4 a, cw_u32_4 b) { cw_u32_4 r = {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; return r; }
static inline cw_u32_4 cw_u32_4_scale(cw_u32_4 a, unsigned k) { cw_u32_4 r = {a.x * k, a.y * k, a.z * k, a.w * k}; return r; }
static inline unsigned cw_u32_4_dot(cw_u32_4 a, cw_u32_4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
static inline cw_u32_4 cw_u32_4_min(cw_u32_4 a, cw_u32_4 b) { cw_u32_4 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z, a.w < b.w ? a.w : b.w}; return r; }
static inline cw_u32_4 cw_u32_4_max(cw_u32_4 a, cw_u32_4 b) { cw_u32_4 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w}; return r; }
static inline cw_u32_4 cw_u32_4_clamp(cw_u32_4 v, cw_u32_4 lo, cw_u32_4 hi) { cw_u32_4 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z, v.w < lo.w ? lo.w : v.w > hi.w ? hi.w : v.w}; return r; }
#endif

/* ------------------------------------------------------------- half vectors */
#if defined(CW_HAVE_FLOAT16)
#ifdef __CW_DEVICE__
CW__INTRINSIC("vec2<f16>($0, $1)") cw_f16_2 cw_f16_2_make(cw_f16 x, cw_f16 y);
CW__INTRINSIC("vec2<f16>($0)") cw_f16_2 cw_f16_2_splat(cw_f16 v);
CW__INTRINSIC("($0 + $1)") cw_f16_2 cw_f16_2_add(cw_f16_2 a, cw_f16_2 b);
CW__INTRINSIC("($0 - $1)") cw_f16_2 cw_f16_2_sub(cw_f16_2 a, cw_f16_2 b);
CW__INTRINSIC("($0 * $1)") cw_f16_2 cw_f16_2_mul(cw_f16_2 a, cw_f16_2 b);
CW__INTRINSIC("($0 / $1)") cw_f16_2 cw_f16_2_div(cw_f16_2 a, cw_f16_2 b);
CW__INTRINSIC("($0 * $1)") cw_f16_2 cw_f16_2_scale(cw_f16_2 a, cw_f16 k);
CW__INTRINSIC("(-$0)") cw_f16_2 cw_f16_2_neg(cw_f16_2 a);
CW__INTRINSIC("dot($0, $1)") cw_f16 cw_f16_2_dot(cw_f16_2 a, cw_f16_2 b);
CW__INTRINSIC("min($0, $1)") cw_f16_2 cw_f16_2_min(cw_f16_2 a, cw_f16_2 b);
CW__INTRINSIC("max($0, $1)") cw_f16_2 cw_f16_2_max(cw_f16_2 a, cw_f16_2 b);
CW__INTRINSIC("clamp($0, $1, $2)") cw_f16_2 cw_f16_2_clamp(cw_f16_2 v, cw_f16_2 lo, cw_f16_2 hi);
CW__INTRINSIC("abs($0)") cw_f16_2 cw_f16_2_abs(cw_f16_2 a);
CW__INTRINSIC("length($0)") cw_f16 cw_f16_2_length(cw_f16_2 a);
CW__INTRINSIC("normalize($0)") cw_f16_2 cw_f16_2_normalize(cw_f16_2 a);
CW__INTRINSIC("mix($0, $1, $2)") cw_f16_2 cw_f16_2_lerp(cw_f16_2 a, cw_f16_2 b, cw_f16 t);
#elif defined(CW_SIMD_HALF)
static inline cw_f16_2 cw_f16_2_make(cw_f16 x, cw_f16 y) { cw_f16_2 r = {x, y}; return r; }
static inline cw_f16_2 cw_f16_2_splat(cw_f16 v) { cw_f16_2 r = {v, v}; return r; }
static inline cw_f16_2 cw_f16_2_add(cw_f16_2 a, cw_f16_2 b) { cw_f16_2 r; cw__sth2(&r.x, cw__addh(cw__ldh2(&a.x), cw__ldh2(&b.x))); return r; }
static inline cw_f16_2 cw_f16_2_sub(cw_f16_2 a, cw_f16_2 b) { cw_f16_2 r; cw__sth2(&r.x, cw__subh(cw__ldh2(&a.x), cw__ldh2(&b.x))); return r; }
static inline cw_f16_2 cw_f16_2_mul(cw_f16_2 a, cw_f16_2 b) { cw_f16_2 r; cw__sth2(&r.x, cw__mulh(cw__ldh2(&a.x), cw__ldh2(&b.x))); return r; }
static inline cw_f16_2 cw_f16_2_div(cw_f16_2 a, cw_f16_2 b) { cw_f16_2 r; cw__sth2(&r.x, cw__divh(cw__ldh2(&a.x), cw__ldh2(&b.x))); return r; }
static inline cw_f16_2 cw_f16_2_scale(cw_f16_2 a, cw_f16 k) { cw_f16_2 r; cw__sth2(&r.x, cw__mulh(cw__ldh2(&a.x), cw__splath(k))); return r; }
static inline cw_f16_2 cw_f16_2_neg(cw_f16_2 a) { cw_f16_2 r; cw__sth2(&r.x, cw__negh(cw__ldh2(&a.x))); return r; }
static inline cw_f16 cw_f16_2_dot(cw_f16_2 a, cw_f16_2 b) { return cw__sumh2(cw__mulh(cw__ldh2(&a.x), cw__ldh2(&b.x))); }
static inline cw_f16_2 cw_f16_2_min(cw_f16_2 a, cw_f16_2 b) { cw_f16_2 r; cw__sth2(&r.x, cw__minh(cw__ldh2(&a.x), cw__ldh2(&b.x))); return r; }
static inline cw_f16_2 cw_f16_2_max(cw_f16_2 a, cw_f16_2 b) { cw_f16_2 r; cw__sth2(&r.x, cw__maxh(cw__ldh2(&a.x), cw__ldh2(&b.x))); return r; }
static inline cw_f16_2 cw_f16_2_clamp(cw_f16_2 v, cw_f16_2 lo, cw_f16_2 hi) { cw__vh v_ = cw__ldh2(&v.x), lo_ = cw__ldh2(&lo.x), hi_ = cw__ldh2(&hi.x); cw_f16_2 r; cw__sth2(&r.x, cw__selh(cw__lth(v_, lo_), lo_, cw__selh(cw__gth(v_, hi_), hi_, v_))); return r; }
static inline cw_f16_2 cw_f16_2_abs(cw_f16_2 a) { cw_f16_2 r; cw__sth2(&r.x, cw__absh(cw__ldh2(&a.x))); return r; }
static inline cw_f16 cw_f16_2_length(cw_f16_2 a) { return (cw_f16)sqrtf((float)cw_f16_2_dot(a, a)); }
static inline cw_f16_2 cw_f16_2_normalize(cw_f16_2 a) { cw_f16 l = cw_f16_2_length(a); cw_f16_2 r; cw__sth2(&r.x, cw__divh(cw__ldh2(&a.x), cw__splath(l))); return r; }
static inline cw_f16_2 cw_f16_2_lerp(cw_f16_2 a, cw_f16_2 b, cw_f16 t) { cw_f16 u = (cw_f16)1.0f - t; cw_f16_2 r; cw__sth2(&r.x, cw__addh(cw__mulh(cw__ldh2(&a.x), cw__splath(u)), cw__mulh(cw__ldh2(&b.x), cw__splath(t)))); return r; }
#else
static inline cw_f16_2 cw_f16_2_make(cw_f16 x, cw_f16 y) { cw_f16_2 r = {x, y}; return r; }
static inline cw_f16_2 cw_f16_2_splat(cw_f16 v) { cw_f16_2 r = {v, v}; return r; }
static inline cw_f16_2 cw_f16_2_add(cw_f16_2 a, cw_f16_2 b) { cw_f16_2 r = {a.x + b.x, a.y + b.y}; return r; }
static inline cw_f16_2 cw_f16_2_sub(cw_f16_2 a, cw_f16_2 b) { cw_f16_2 r = {a.x - b.x, a.y - b.y}; return r; }
static inline cw_f16_2 cw_f16_2_mul(cw_f16_2 a, cw_f16_2 b) { cw_f16_2 r = {a.x * b.x, a.y * b.y}; return r; }
static inline cw_f16_2 cw_f16_2_div(cw_f16_2 a, cw_f16_2 b) { cw_f16_2 r = {a.x / b.x, a.y / b.y}; return r; }
static inline cw_f16_2 cw_f16_2_scale(cw_f16_2 a, cw_f16 k) { cw_f16_2 r = {a.x * k, a.y * k}; return r; }
static inline cw_f16_2 cw_f16_2_neg(cw_f16_2 a) { cw_f16_2 r = {-a.x, -a.y}; return r; }
static inline cw_f16 cw_f16_2_dot(cw_f16_2 a, cw_f16_2 b) { return (cw_f16)((cw_f16)(a.x * b.x) + (cw_f16)(a.y * b.y)); }
static inline cw_f16_2 cw_f16_2_min(cw_f16_2 a, cw_f16_2 b) { cw_f16_2 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y}; return r; }
static inline cw_f16_2 cw_f16_2_max(cw_f16_2 a, cw_f16_2 b) { cw_f16_2 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y}; return r; }
static inline cw_f16_2 cw_f16_2_clamp(cw_f16_2 v, cw_f16_2 lo, cw_f16_2 hi) { cw_f16_2 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y}; return r; }
static inline cw_f16_2 cw_f16_2_abs(cw_f16_2 a) { cw_f16_2 r = {(cw_f16)fabsf((float)a.x), (cw_f16)fabsf((float)a.y)}; return r; }
static inline cw_f16 cw_f16_2_length(cw_f16_2 a) { return (cw_f16)sqrtf((float)cw_f16_2_dot(a, a)); }
static inline cw_f16_2 cw_f16_2_normalize(cw_f16_2 a) { cw_f16 l = cw_f16_2_length(a); cw_f16_2 r = {a.x / l, a.y / l}; return r; }
static inline cw_f16_2 cw_f16_2_lerp(cw_f16_2 a, cw_f16_2 b, cw_f16 t) { cw_f16 u = (cw_f16)1.0f - t; cw_f16_2 r = {(cw_f16)((cw_f16)(a.x * u) + (cw_f16)(b.x * t)), (cw_f16)((cw_f16)(a.y * u) + (cw_f16)(b.y * t))}; return r; }
#endif
#ifdef __CW_DEVICE__
CW__INTRINSIC("vec3<f16>($0, $1, $2)") cw_f16_3 cw_f16_3_make(cw_f16 x, cw_f16 y, cw_f16 z);
CW__INTRINSIC("vec3<f16>($0)") cw_f16_3 cw_f16_3_splat(cw_f16 v);
CW__INTRINSIC("($0 + $1)") cw_f16_3 cw_f16_3_add(cw_f16_3 a, cw_f16_3 b);
CW__INTRINSIC("($0 - $1)") cw_f16_3 cw_f16_3_sub(cw_f16_3 a, cw_f16_3 b);
CW__INTRINSIC("($0 * $1)") cw_f16_3 cw_f16_3_mul(cw_f16_3 a, cw_f16_3 b);
CW__INTRINSIC("($0 / $1)") cw_f16_3 cw_f16_3_div(cw_f16_3 a, cw_f16_3 b);
CW__INTRINSIC("($0 * $1)") cw_f16_3 cw_f16_3_scale(cw_f16_3 a, cw_f16 k);
CW__INTRINSIC("(-$0)") cw_f16_3 cw_f16_3_neg(cw_f16_3 a);
CW__INTRINSIC("dot($0, $1)") cw_f16 cw_f16_3_dot(cw_f16_3 a, cw_f16_3 b);
CW__INTRINSIC("min($0, $1)") cw_f16_3 cw_f16_3_min(cw_f16_3 a, cw_f16_3 b);
CW__INTRINSIC("max($0, $1)") cw_f16_3 cw_f16_3_max(cw_f16_3 a, cw_f16_3 b);
CW__INTRINSIC("clamp($0, $1, $2)") cw_f16_3 cw_f16_3_clamp(cw_f16_3 v, cw_f16_3 lo, cw_f16_3 hi);
CW__INTRINSIC("abs($0)") cw_f16_3 cw_f16_3_abs(cw_f16_3 a);
CW__INTRINSIC("length($0)") cw_f16 cw_f16_3_length(cw_f16_3 a);
CW__INTRINSIC("normalize($0)") cw_f16_3 cw_f16_3_normalize(cw_f16_3 a);
CW__INTRINSIC("mix($0, $1, $2)") cw_f16_3 cw_f16_3_lerp(cw_f16_3 a, cw_f16_3 b, cw_f16 t);
CW__INTRINSIC("cross($0, $1)") cw_f16_3 cw_f16_3_cross(cw_f16_3 a, cw_f16_3 b);
#elif defined(CW_SIMD_HALF)
static inline cw_f16_3 cw_f16_3_make(cw_f16 x, cw_f16 y, cw_f16 z) { cw_f16_3 r = {x, y, z}; return r; }
static inline cw_f16_3 cw_f16_3_splat(cw_f16 v) { cw_f16_3 r = {v, v, v}; return r; }
static inline cw_f16_3 cw_f16_3_add(cw_f16_3 a, cw_f16_3 b) { cw_f16_3 r; cw__sth(&r.x, cw__addh(cw__ldh(&a.x), cw__ldh(&b.x))); return r; }
static inline cw_f16_3 cw_f16_3_sub(cw_f16_3 a, cw_f16_3 b) { cw_f16_3 r; cw__sth(&r.x, cw__subh(cw__ldh(&a.x), cw__ldh(&b.x))); return r; }
static inline cw_f16_3 cw_f16_3_mul(cw_f16_3 a, cw_f16_3 b) { cw_f16_3 r; cw__sth(&r.x, cw__mulh(cw__ldh(&a.x), cw__ldh(&b.x))); return r; }
static inline cw_f16_3 cw_f16_3_div(cw_f16_3 a, cw_f16_3 b) { cw_f16_3 r; cw__sth(&r.x, cw__divh(cw__ldh(&a.x), cw__ldh(&b.x))); return r; }
static inline cw_f16_3 cw_f16_3_scale(cw_f16_3 a, cw_f16 k) { cw_f16_3 r; cw__sth(&r.x, cw__mulh(cw__ldh(&a.x), cw__splath(k))); return r; }
static inline cw_f16_3 cw_f16_3_neg(cw_f16_3 a) { cw_f16_3 r; cw__sth(&r.x, cw__negh(cw__ldh(&a.x))); return r; }
static inline cw_f16 cw_f16_3_dot(cw_f16_3 a, cw_f16_3 b) { return cw__sumh3(cw__mulh(cw__ldh(&a.x), cw__ldh(&b.x))); }
static inline cw_f16_3 cw_f16_3_min(cw_f16_3 a, cw_f16_3 b) { cw_f16_3 r; cw__sth(&r.x, cw__minh(cw__ldh(&a.x), cw__ldh(&b.x))); return r; }
static inline cw_f16_3 cw_f16_3_max(cw_f16_3 a, cw_f16_3 b) { cw_f16_3 r; cw__sth(&r.x, cw__maxh(cw__ldh(&a.x), cw__ldh(&b.x))); return r; }
static inline cw_f16_3 cw_f16_3_clamp(cw_f16_3 v, cw_f16_3 lo, cw_f16_3 hi) { cw__vh v_ = cw__ldh(&v.x), lo_ = cw__ldh(&lo.x), hi_ = cw__ldh(&hi.x); cw_f16_3 r; cw__sth(&r.x, cw__selh(cw__lth(v_, lo_), lo_, cw__selh(cw__gth(v_, hi_), hi_, v_))); return r; }
static inline cw_f16_3 cw_f16_3_abs(cw_f16_3 a) { cw_f16_3 r; cw__sth(&r.x, cw__absh(cw__ldh(&a.x))); return r; }
static inline cw_f16 cw_f16_3_length(cw_f16_3 a) { return (cw_f16)sqrtf((float)cw_f16_3_dot(a, a)); }
static inline cw_f16_3 cw_f16_3_normalize(cw_f16_3 a) { cw_f16 l = cw_f16_3_length(a); cw_f16_3 r; cw__sth(&r.x, cw__divh(cw__ldh(&a.x), cw__splath(l))); return r; }
static inline cw_f16_3 cw_f16_3_lerp(cw_f16_3 a, cw_f16_3 b, cw_f16 t) { cw_f16 u = (cw_f16)1.0f - t; cw_f16_3 r; cw__sth(&r.x, cw__addh(cw__mulh(cw__ldh(&a.x), cw__splath(u)), cw__mulh(cw__ldh(&b.x), cw__splath(t)))); return r; }
static inline cw_f16_3 cw_f16_3_cross(cw_f16_3 a, cw_f16_3 b) { cw__vh a_ = cw__ldh(&a.x), b_ = cw__ldh(&b.x); cw_f16_3 r; cw__sth(&r.x, cw__subh(cw__mulh(cw__yzxh(a_), cw__zxyh(b_)), cw__mulh(cw__zxyh(a_), cw__yzxh(b_)))); return r; }
#else
static inline cw_f16_3 cw_f16_3_make(cw_f16 x, cw_f16 y, cw_f16 z) { cw_f16_3 r = {x, y, z}; return r; }
static inline cw_f16_3 cw_f16_3_splat(cw_f16 v) { cw_f16_3 r = {v, v, v}; return r; }
static inline cw_f16_3 cw_f16_3_add(cw_f16_3 a, cw_f16_3 b) { cw_f16_3 r = {a.x + b.x, a.y + b.y, a.z + b.z}; return r; }
static inline cw_f16_3 cw_f16_3_sub(cw_f16_3 a, cw_f16_3 b) { cw_f16_3 r = {a.x - b.x, a.y - b.y, a.z - b.z}; return r; }
static inline cw_f16_3 cw_f16_3_mul(cw_f16_3 a, cw_f16_3 b) { cw_f16_3 r = {a.x * b.x, a.y * b.y, a.z * b.z}; return r; }
static inline cw_f16_3 cw_f16_3_div(cw_f16_3 a, cw_f16_3 b) { cw_f16_3 r = {a.x / b.x, a.y / b.y, a.z / b.z}; return r; }
static inline cw_f16_3 cw_f16_3_scale(cw_f16_3 a, cw_f16 k) { cw_f16_3 r = {a.x * k, a.y * k, a.z * k}; return r; }
static inline cw_f16_3 cw_f16_3_neg(cw_f16_3 a) { cw_f16_3 r = {-a.x, -a.y, -a.z}; return r; }
static inline cw_f16 cw_f16_3_dot(cw_f16_3 a, cw_f16_3 b) { return (cw_f16)((cw_f16)((cw_f16)(a.x * b.x) + (cw_f16)(a.y * b.y)) + (cw_f16)(a.z * b.z)); }
static inline cw_f16_3 cw_f16_3_min(cw_f16_3 a, cw_f16_3 b) { cw_f16_3 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z}; return r; }
static inline cw_f16_3 cw_f16_3_max(cw_f16_3 a, cw_f16_3 b) { cw_f16_3 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z}; return r; }
static inline cw_f16_3 cw_f16_3_clamp(cw_f16_3 v, cw_f16_3 lo, cw_f16_3 hi) { cw_f16_3 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z}; return r; }
static inline cw_f16_3 cw_f16_3_abs(cw_f16_3 a) { cw_f16_3 r = {(cw_f16)fabsf((float)a.x), (cw_f16)fabsf((float)a.y), (cw_f16)fabsf((float)a.z)}; return r; }
static inline cw_f16 cw_f16_3_length(cw_f16_3 a) { return (cw_f16)sqrtf((float)cw_f16_3_dot(a, a)); }
static inline cw_f16_3 cw_f16_3_normalize(cw_f16_3 a) { cw_f16 l = cw_f16_3_length(a); cw_f16_3 r = {a.x / l, a.y / l, a.z / l}; return r; }
static inline cw_f16_3 cw_f16_3_lerp(cw_f16_3 a, cw_f16_3 b, cw_f16 t) { cw_f16 u = (cw_f16)1.0f - t; cw_f16_3 r = {(cw_f16)((cw_f16)(a.x * u) + (cw_f16)(b.x * t)), (cw_f16)((cw_f16)(a.y * u) + (cw_f16)(b.y * t)), (cw_f16)((cw_f16)(a.z * u) + (cw_f16)(b.z * t))}; return r; }
static inline cw_f16_3 cw_f16_3_cross(cw_f16_3 a, cw_f16_3 b) { cw_f16_3 r = {(cw_f16)((cw_f16)(a.y * b.z) - (cw_f16)(a.z * b.y)), (cw_f16)((cw_f16)(a.z * b.x) - (cw_f16)(a.x * b.z)), (cw_f16)((cw_f16)(a.x * b.y) - (cw_f16)(a.y * b.x))}; return r; }
#endif
#ifdef __CW_DEVICE__
CW__INTRINSIC("vec4<f16>($0, $1, $2, $3)") cw_f16_4 cw_f16_4_make(cw_f16 x, cw_f16 y, cw_f16 z, cw_f16 w);
CW__INTRINSIC("vec4<f16>($0)") cw_f16_4 cw_f16_4_splat(cw_f16 v);
CW__INTRINSIC("($0 + $1)") cw_f16_4 cw_f16_4_add(cw_f16_4 a, cw_f16_4 b);
CW__INTRINSIC("($0 - $1)") cw_f16_4 cw_f16_4_sub(cw_f16_4 a, cw_f16_4 b);
CW__INTRINSIC("($0 * $1)") cw_f16_4 cw_f16_4_mul(cw_f16_4 a, cw_f16_4 b);
CW__INTRINSIC("($0 / $1)") cw_f16_4 cw_f16_4_div(cw_f16_4 a, cw_f16_4 b);
CW__INTRINSIC("($0 * $1)") cw_f16_4 cw_f16_4_scale(cw_f16_4 a, cw_f16 k);
CW__INTRINSIC("(-$0)") cw_f16_4 cw_f16_4_neg(cw_f16_4 a);
CW__INTRINSIC("dot($0, $1)") cw_f16 cw_f16_4_dot(cw_f16_4 a, cw_f16_4 b);
CW__INTRINSIC("min($0, $1)") cw_f16_4 cw_f16_4_min(cw_f16_4 a, cw_f16_4 b);
CW__INTRINSIC("max($0, $1)") cw_f16_4 cw_f16_4_max(cw_f16_4 a, cw_f16_4 b);
CW__INTRINSIC("clamp($0, $1, $2)") cw_f16_4 cw_f16_4_clamp(cw_f16_4 v, cw_f16_4 lo, cw_f16_4 hi);
CW__INTRINSIC("abs($0)") cw_f16_4 cw_f16_4_abs(cw_f16_4 a);
CW__INTRINSIC("length($0)") cw_f16 cw_f16_4_length(cw_f16_4 a);
CW__INTRINSIC("normalize($0)") cw_f16_4 cw_f16_4_normalize(cw_f16_4 a);
CW__INTRINSIC("mix($0, $1, $2)") cw_f16_4 cw_f16_4_lerp(cw_f16_4 a, cw_f16_4 b, cw_f16 t);
#elif defined(CW_SIMD_HALF)
static inline cw_f16_4 cw_f16_4_make(cw_f16 x, cw_f16 y, cw_f16 z, cw_f16 w) { cw_f16_4 r = {x, y, z, w}; return r; }
static inline cw_f16_4 cw_f16_4_splat(cw_f16 v) { cw_f16_4 r = {v, v, v, v}; return r; }
static inline cw_f16_4 cw_f16_4_add(cw_f16_4 a, cw_f16_4 b) { cw_f16_4 r; cw__sth(&r.x, cw__addh(cw__ldh(&a.x), cw__ldh(&b.x))); return r; }
static inline cw_f16_4 cw_f16_4_sub(cw_f16_4 a, cw_f16_4 b) { cw_f16_4 r; cw__sth(&r.x, cw__subh(cw__ldh(&a.x), cw__ldh(&b.x))); return r; }
static inline cw_f16_4 cw_f16_4_mul(cw_f16_4 a, cw_f16_4 b) { cw_f16_4 r; cw__sth(&r.x, cw__mulh(cw__ldh(&a.x), cw__ldh(&b.x))); return r; }
static inline cw_f16_4 cw_f16_4_div(cw_f16_4 a, cw_f16_4 b) { cw_f16_4 r; cw__sth(&r.x, cw__divh(cw__ldh(&a.x), cw__ldh(&b.x))); return r; }
static inline cw_f16_4 cw_f16_4_scale(cw_f16_4 a, cw_f16 k) { cw_f16_4 r; cw__sth(&r.x, cw__mulh(cw__ldh(&a.x), cw__splath(k))); return r; }
static inline cw_f16_4 cw_f16_4_neg(cw_f16_4 a) { cw_f16_4 r; cw__sth(&r.x, cw__negh(cw__ldh(&a.x))); return r; }
static inline cw_f16 cw_f16_4_dot(cw_f16_4 a, cw_f16_4 b) { return cw__sumh4(cw__mulh(cw__ldh(&a.x), cw__ldh(&b.x))); }
static inline cw_f16_4 cw_f16_4_min(cw_f16_4 a, cw_f16_4 b) { cw_f16_4 r; cw__sth(&r.x, cw__minh(cw__ldh(&a.x), cw__ldh(&b.x))); return r; }
static inline cw_f16_4 cw_f16_4_max(cw_f16_4 a, cw_f16_4 b) { cw_f16_4 r; cw__sth(&r.x, cw__maxh(cw__ldh(&a.x), cw__ldh(&b.x))); return r; }
static inline cw_f16_4 cw_f16_4_clamp(cw_f16_4 v, cw_f16_4 lo, cw_f16_4 hi) { cw__vh v_ = cw__ldh(&v.x), lo_ = cw__ldh(&lo.x), hi_ = cw__ldh(&hi.x); cw_f16_4 r; cw__sth(&r.x, cw__selh(cw__lth(v_, lo_), lo_, cw__selh(cw__gth(v_, hi_), hi_, v_))); return r; }
static inline cw_f16_4 cw_f16_4_abs(cw_f16_4 a) { cw_f16_4 r; cw__sth(&r.x, cw__absh(cw__ldh(&a.x))); return r; }
static inline cw_f16 cw_f16_4_length(cw_f16_4 a) { return (cw_f16)sqrtf((float)cw_f16_4_dot(a, a)); }
static inline cw_f16_4 cw_f16_4_normalize(cw_f16_4 a) { cw_f16 l = cw_f16_4_length(a); cw_f16_4 r; cw__sth(&r.x, cw__divh(cw__ldh(&a.x), cw__splath(l))); return r; }
static inline cw_f16_4 cw_f16_4_lerp(cw_f16_4 a, cw_f16_4 b, cw_f16 t) { cw_f16 u = (cw_f16)1.0f - t; cw_f16_4 r; cw__sth(&r.x, cw__addh(cw__mulh(cw__ldh(&a.x), cw__splath(u)), cw__mulh(cw__ldh(&b.x), cw__splath(t)))); return r; }
#else
static inline cw_f16_4 cw_f16_4_make(cw_f16 x, cw_f16 y, cw_f16 z, cw_f16 w) { cw_f16_4 r = {x, y, z, w}; return r; }
static inline cw_f16_4 cw_f16_4_splat(cw_f16 v) { cw_f16_4 r = {v, v, v, v}; return r; }
static inline cw_f16_4 cw_f16_4_add(cw_f16_4 a, cw_f16_4 b) { cw_f16_4 r = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; return r; }
static inline cw_f16_4 cw_f16_4_sub(cw_f16_4 a, cw_f16_4 b) { cw_f16_4 r = {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; return r; }
static inline cw_f16_4 cw_f16_4_mul(cw_f16_4 a, cw_f16_4 b) { cw_f16_4 r = {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; return r; }
static inline cw_f16_4 cw_f16_4_div(cw_f16_4 a, cw_f16_4 b) { cw_f16_4 r = {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; return r; }
static inline cw_f16_4 cw_f16_4_scale(cw_f16_4 a, cw_f16 k) { cw_f16_4 r = {a.x * k, a.y * k, a.z * k, a.w * k}; return r; }
static inline cw_f16_4 cw_f16_4_neg(cw_f16_4 a) { cw_f16_4 r = {-a.x, -a.y, -a.z, -a.w}; return r; }
static inline cw_f16 cw_f16_4_dot(cw_f16_4 a, cw_f16_4 b) { return (cw_f16)((cw_f16)((cw_f16)((cw_f16)(a.x * b.x) + (cw_f16)(a.y * b.y)) + (cw_f16)(a.z * b.z)) + (cw_f16)(a.w * b.w)); }
static inline cw_f16_4 cw_f16_4_min(cw_f16_4 a, cw_f16_4 b) { cw_f16_4 r = {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z, a.w < b.w ? a.w : b.w}; return r; }
static inline cw_f16_4 cw_f16_4_max(cw_f16_4 a, cw_f16_4 b) { cw_f16_4 r = {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w}; return r; }
static inline cw_f16_4 cw_f16_4_clamp(cw_f16_4 v, cw_f16_4 lo, cw_f16_4 hi) { cw_f16_4 r = {v.x < lo.x ? lo.x : v.x > hi.x ? hi.x : v.x, v.y < lo.y ? lo.y : v.y > hi.y ? hi.y : v.y, v.z < lo.z ? lo.z : v.z > hi.z ? hi.z : v.z, v.w < lo.w ? lo.w : v.w > hi.w ? hi.w : v.w}; return r; }
static inline cw_f16_4 cw_f16_4_abs(cw_f16_4 a) { cw_f16_4 r = {(cw_f16)fabsf((float)a.x), (cw_f16)fabsf((float)a.y), (cw_f16)fabsf((float)a.z), (cw_f16)fabsf((float)a.w)}; return r; }
static inline cw_f16 cw_f16_4_length(cw_f16_4 a) { return (cw_f16)sqrtf((float)cw_f16_4_dot(a, a)); }
static inline cw_f16_4 cw_f16_4_normalize(cw_f16_4 a) { cw_f16 l = cw_f16_4_length(a); cw_f16_4 r = {a.x / l, a.y / l, a.z / l, a.w / l}; return r; }
static inline cw_f16_4 cw_f16_4_lerp(cw_f16_4 a, cw_f16_4 b, cw_f16 t) { cw_f16 u = (cw_f16)1.0f - t; cw_f16_4 r = {(cw_f16)((cw_f16)(a.x * u) + (cw_f16)(b.x * t)), (cw_f16)((cw_f16)(a.y * u) + (cw_f16)(b.y * t)), (cw_f16)((cw_f16)(a.z * u) + (cw_f16)(b.z * t)), (cw_f16)((cw_f16)(a.w * u) + (cw_f16)(b.w * t))}; return r; }
#endif
#endif

/* ------------------------------------------------------------- packed types */
#ifdef __CW_DEVICE__
CW__INTRINSIC("((($0 & 0xffu) << 0u) | (($1 & 0xffu) << 8u) | (($2 & 0xffu) << 16u) | (($3 & 0xffu) << 24u))") cw_u8_4 cw_u8_4_make(unsigned x, unsigned y, unsigned z, unsigned w);
CW__INTRINSIC("((($0.x & 0xffu) << 0u) | (($0.y & 0xffu) << 8u) | (($0.z & 0xffu) << 16u) | (($0.w & 0xffu) << 24u))") cw_u8_4 cw_u8_4_pack(cw_u32_4 v);
CW__INTRINSIC("vec4<u32>(extractBits($0, 0u, 8u), extractBits($0, 8u, 8u), extractBits($0, 16u, 8u), extractBits($0, 24u, 8u))") cw_u32_4 cw_u8_4_unpack(cw_u8_4 p);
#else
static inline cw_u8_4 cw_u8_4_make(unsigned x, unsigned y, unsigned z, unsigned w) { cw_u8_4 r = {(unsigned char)x, (unsigned char)y, (unsigned char)z, (unsigned char)w}; return r; }
static inline cw_u8_4 cw_u8_4_pack(cw_u32_4 v) { cw_u8_4 r = {(unsigned char)v.x, (unsigned char)v.y, (unsigned char)v.z, (unsigned char)v.w}; return r; }
static inline cw_u32_4 cw_u8_4_unpack(cw_u8_4 p) { cw_u32_4 r = {p.x, p.y, p.z, p.w}; return r; }
#endif
#ifdef __CW_DEVICE__
CW__INTRINSIC("(((bitcast<u32>($0) & 0xffu) << 0u) | ((bitcast<u32>($1) & 0xffu) << 8u) | ((bitcast<u32>($2) & 0xffu) << 16u) | ((bitcast<u32>($3) & 0xffu) << 24u))") cw_i8_4 cw_i8_4_make(int x, int y, int z, int w);
CW__INTRINSIC("(((bitcast<u32>($0.x) & 0xffu) << 0u) | ((bitcast<u32>($0.y) & 0xffu) << 8u) | ((bitcast<u32>($0.z) & 0xffu) << 16u) | ((bitcast<u32>($0.w) & 0xffu) << 24u))") cw_i8_4 cw_i8_4_pack(cw_i32_4 v);
CW__INTRINSIC("vec4<i32>(extractBits(bitcast<i32>($0), 0u, 8u), extractBits(bitcast<i32>($0), 8u, 8u), extractBits(bitcast<i32>($0), 16u, 8u), extractBits(bitcast<i32>($0), 24u, 8u))") cw_i32_4 cw_i8_4_unpack(cw_i8_4 p);
#else
static inline cw_i8_4 cw_i8_4_make(int x, int y, int z, int w) { cw_i8_4 r = {(signed char)x, (signed char)y, (signed char)z, (signed char)w}; return r; }
static inline cw_i8_4 cw_i8_4_pack(cw_i32_4 v) { cw_i8_4 r = {(signed char)v.x, (signed char)v.y, (signed char)v.z, (signed char)v.w}; return r; }
static inline cw_i32_4 cw_i8_4_unpack(cw_i8_4 p) { cw_i32_4 r = {p.x, p.y, p.z, p.w}; return r; }
#endif
#ifdef __CW_DEVICE__
CW__INTRINSIC("((($0 & 0xffffu) << 0u) | (($1 & 0xffffu) << 16u))") cw_u16_2 cw_u16_2_make(unsigned x, unsigned y);
CW__INTRINSIC("((($0.x & 0xffffu) << 0u) | (($0.y & 0xffffu) << 16u))") cw_u16_2 cw_u16_2_pack(cw_u32_2 v);
CW__INTRINSIC("vec2<u32>(extractBits($0, 0u, 16u), extractBits($0, 16u, 16u))") cw_u32_2 cw_u16_2_unpack(cw_u16_2 p);
#else
static inline cw_u16_2 cw_u16_2_make(unsigned x, unsigned y) { cw_u16_2 r = {(unsigned short)x, (unsigned short)y}; return r; }
static inline cw_u16_2 cw_u16_2_pack(cw_u32_2 v) { cw_u16_2 r = {(unsigned short)v.x, (unsigned short)v.y}; return r; }
static inline cw_u32_2 cw_u16_2_unpack(cw_u16_2 p) { cw_u32_2 r = {p.x, p.y}; return r; }
#endif
#ifdef __CW_DEVICE__
CW__INTRINSIC("(((bitcast<u32>($0) & 0xffffu) << 0u) | ((bitcast<u32>($1) & 0xffffu) << 16u))") cw_i16_2 cw_i16_2_make(int x, int y);
CW__INTRINSIC("(((bitcast<u32>($0.x) & 0xffffu) << 0u) | ((bitcast<u32>($0.y) & 0xffffu) << 16u))") cw_i16_2 cw_i16_2_pack(cw_i32_2 v);
CW__INTRINSIC("vec2<i32>(extractBits(bitcast<i32>($0), 0u, 16u), extractBits(bitcast<i32>($0), 16u, 16u))") cw_i32_2 cw_i16_2_unpack(cw_i16_2 p);
#else
static inline cw_i16_2 cw_i16_2_make(int x, int y) { cw_i16_2 r = {(short)x, (short)y}; return r; }
static inline cw_i16_2 cw_i16_2_pack(cw_i32_2 v) { cw_i16_2 r = {(short)v.x, (short)v.y}; return r; }
static inline cw_i32_2 cw_i16_2_unpack(cw_i16_2 p) { cw_i32_2 r = {p.x, p.y}; return r; }
#endif

/* ------------------------------------------------------------- matrices */
#ifdef __CW_DEVICE__
CW__INTRINSIC("mat2x2<f32>($0, $1)") cw_f32_2x2 cw_f32_2x2_make(cw_f32_2 c0, cw_f32_2 c1);
CW__INTRINSIC("mat2x2<f32>(1.0f, 0.0f, 0.0f, 1.0f)") cw_f32_2x2 cw_f32_2x2_identity(void);
CW__INTRINSIC("($0 * $1)") cw_f32_2 cw_f32_2x2_mul_f32_2(cw_f32_2x2 m, cw_f32_2 v);
CW__INTRINSIC("($0 * $1)") cw_f32_2x2 cw_f32_2x2_mul(cw_f32_2x2 a, cw_f32_2x2 b);
CW__INTRINSIC("transpose($0)") cw_f32_2x2 cw_f32_2x2_transpose(cw_f32_2x2 m);
#elif defined(CW_SIMD)
static inline cw_f32_2x2 cw_f32_2x2_make(cw_f32_2 c0, cw_f32_2 c1) { cw_f32_2x2 m = {{c0, c1}}; return m; }
static inline cw_f32_2x2 cw_f32_2x2_identity(void) { cw_f32_2x2 m = {{{1.0f, 0.0f}, {0.0f, 1.0f}}}; return m; }
static inline cw_f32_2 cw_f32_2x2_mul_f32_2(cw_f32_2x2 m, cw_f32_2 v) { cw__vf r_ = cw__mulf(cw__ldf2(&m.c[0].x), cw__splatf(v.x)); r_ = cw__addf(r_, cw__mulf(cw__ldf2(&m.c[1].x), cw__splatf(v.y))); cw_f32_2 r; cw__stf2(&r.x, r_); return r; }
static inline cw_f32_2x2 cw_f32_2x2_mul(cw_f32_2x2 a, cw_f32_2x2 b) { cw_f32_2x2 r; r.c[0] = cw_f32_2x2_mul_f32_2(a, b.c[0]); r.c[1] = cw_f32_2x2_mul_f32_2(a, b.c[1]); return r; }
static inline cw_f32_2x2 cw_f32_2x2_transpose(cw_f32_2x2 m) { cw_f32_2x2 r; cw__stfu(&r.c[0].x, cw__tr2(cw__ldfu(&m.c[0].x))); return r; }
#else
static inline cw_f32_2x2 cw_f32_2x2_make(cw_f32_2 c0, cw_f32_2 c1) { cw_f32_2x2 m = {{c0, c1}}; return m; }
static inline cw_f32_2x2 cw_f32_2x2_identity(void) { cw_f32_2x2 m = {{{1.0f, 0.0f}, {0.0f, 1.0f}}}; return m; }
static inline cw_f32_2 cw_f32_2x2_mul_f32_2(cw_f32_2x2 m, cw_f32_2 v) { cw_f32_2 r = {m.c[0].x * v.x + m.c[1].x * v.y, m.c[0].y * v.x + m.c[1].y * v.y}; return r; }
static inline cw_f32_2x2 cw_f32_2x2_mul(cw_f32_2x2 a, cw_f32_2x2 b) { cw_f32_2x2 r; r.c[0] = cw_f32_2x2_mul_f32_2(a, b.c[0]); r.c[1] = cw_f32_2x2_mul_f32_2(a, b.c[1]); return r; }
static inline cw_f32_2x2 cw_f32_2x2_transpose(cw_f32_2x2 m) { cw_f32_2x2 r = {{{m.c[0].x, m.c[1].x}, {m.c[0].y, m.c[1].y}}}; return r; }
#endif
#ifdef __CW_DEVICE__
CW__INTRINSIC("mat3x3<f32>($0, $1, $2)") cw_f32_3x3 cw_f32_3x3_make(cw_f32_3 c0, cw_f32_3 c1, cw_f32_3 c2);
CW__INTRINSIC("mat3x3<f32>(1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f)") cw_f32_3x3 cw_f32_3x3_identity(void);
CW__INTRINSIC("($0 * $1)") cw_f32_3 cw_f32_3x3_mul_f32_3(cw_f32_3x3 m, cw_f32_3 v);
CW__INTRINSIC("($0 * $1)") cw_f32_3x3 cw_f32_3x3_mul(cw_f32_3x3 a, cw_f32_3x3 b);
CW__INTRINSIC("transpose($0)") cw_f32_3x3 cw_f32_3x3_transpose(cw_f32_3x3 m);
#elif defined(CW_SIMD)
static inline cw_f32_3x3 cw_f32_3x3_make(cw_f32_3 c0, cw_f32_3 c1, cw_f32_3 c2) { cw_f32_3x3 m = {{c0, c1, c2}}; return m; }
static inline cw_f32_3x3 cw_f32_3x3_identity(void) { cw_f32_3x3 m = {{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}}}; return m; }
static inline cw_f32_3 cw_f32_3x3_mul_f32_3(cw_f32_3x3 m, cw_f32_3 v) { cw__vf r_ = cw__mulf(cw__ldf(&m.c[0].x), cw__splatf(v.x)); r_ = cw__addf(r_, cw__mulf(cw__ldf(&m.c[1].x), cw__splatf(v.y))); r_ = cw__addf(r_, cw__mulf(cw__ldf(&m.c[2].x), cw__splatf(v.z))); cw_f32_3 r; cw__stf(&r.x, r_); return r; }
static inline cw_f32_3x3 cw_f32_3x3_mul(cw_f32_3x3 a, cw_f32_3x3 b) { cw_f32_3x3 r; r.c[0] = cw_f32_3x3_mul_f32_3(a, b.c[0]); r.c[1] = cw_f32_3x3_mul_f32_3(a, b.c[1]); r.c[2] = cw_f32_3x3_mul_f32_3(a, b.c[2]); return r; }
static inline cw_f32_3x3 cw_f32_3x3_transpose(cw_f32_3x3 m) { cw__vf c0 = cw__ldf(&m.c[0].x), c1 = cw__ldf(&m.c[1].x), c2 = cw__ldf(&m.c[2].x), c3 = cw__splatf(0.0f); cw__tr4(&c0, &c1, &c2, &c3); cw_f32_3x3 r; cw__stf(&r.c[0].x, c0); cw__stf(&r.c[1].x, c1); cw__stf(&r.c[2].x, c2); return r; }
#else
static inline cw_f32_3x3 cw_f32_3x3_make(cw_f32_3 c0, cw_f32_3 c1, cw_f32_3 c2) { cw_f32_3x3 m = {{c0, c1, c2}}; return m; }
static inline cw_f32_3x3 cw_f32_3x3_identity(void) { cw_f32_3x3 m = {{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}}}; return m; }
static inline cw_f32_3 cw_f32_3x3_mul_f32_3(cw_f32_3x3 m, cw_f32_3 v) { cw_f32_3 r = {m.c[0].x * v.x + m.c[1].x * v.y + m.c[2].x * v.z, m.c[0].y * v.x + m.c[1].y * v.y + m.c[2].y * v.z, m.c[0].z * v.x + m.c[1].z * v.y + m.c[2].z * v.z}; return r; }
static inline cw_f32_3x3 cw_f32_3x3_mul(cw_f32_3x3 a, cw_f32_3x3 b) { cw_f32_3x3 r; r.c[0] = cw_f32_3x3_mul_f32_3(a, b.c[0]); r.c[1] = cw_f32_3x3_mul_f32_3(a, b.c[1]); r.c[2] = cw_f32_3x3_mul_f32_3(a, b.c[2]); return r; }
static inline cw_f32_3x3 cw_f32_3x3_transpose(cw_f32_3x3 m) { cw_f32_3x3 r = {{{m.c[0].x, m.c[1].x, m.c[2].x}, {m.c[0].y, m.c[1].y, m.c[2].y}, {m.c[0].z, m.c[1].z, m.c[2].z}}}; return r; }
#endif
#ifdef __CW_DEVICE__
CW__INTRINSIC("mat4x4<f32>($0, $1, $2, $3)") cw_f32_4x4 cw_f32_4x4_make(cw_f32_4 c0, cw_f32_4 c1, cw_f32_4 c2, cw_f32_4 c3);
CW__INTRINSIC("mat4x4<f32>(1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f)") cw_f32_4x4 cw_f32_4x4_identity(void);
CW__INTRINSIC("($0 * $1)") cw_f32_4 cw_f32_4x4_mul_f32_4(cw_f32_4x4 m, cw_f32_4 v);
CW__INTRINSIC("($0 * $1)") cw_f32_4x4 cw_f32_4x4_mul(cw_f32_4x4 a, cw_f32_4x4 b);
CW__INTRINSIC("transpose($0)") cw_f32_4x4 cw_f32_4x4_transpose(cw_f32_4x4 m);
#elif defined(CW_SIMD)
static inline cw_f32_4x4 cw_f32_4x4_make(cw_f32_4 c0, cw_f32_4 c1, cw_f32_4 c2, cw_f32_4 c3) { cw_f32_4x4 m = {{c0, c1, c2, c3}}; return m; }
static inline cw_f32_4x4 cw_f32_4x4_identity(void) { cw_f32_4x4 m = {{{1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}}}; return m; }
static inline cw_f32_4 cw_f32_4x4_mul_f32_4(cw_f32_4x4 m, cw_f32_4 v) { cw__vf r_ = cw__mulf(cw__ldf(&m.c[0].x), cw__splatf(v.x)); r_ = cw__addf(r_, cw__mulf(cw__ldf(&m.c[1].x), cw__splatf(v.y))); r_ = cw__addf(r_, cw__mulf(cw__ldf(&m.c[2].x), cw__splatf(v.z))); r_ = cw__addf(r_, cw__mulf(cw__ldf(&m.c[3].x), cw__splatf(v.w))); cw_f32_4 r; cw__stf(&r.x, r_); return r; }
static inline cw_f32_4x4 cw_f32_4x4_mul(cw_f32_4x4 a, cw_f32_4x4 b) { cw_f32_4x4 r; r.c[0] = cw_f32_4x4_mul_f32_4(a, b.c[0]); r.c[1] = cw_f32_4x4_mul_f32_4(a, b.c[1]); r.c[2] = cw_f32_4x4_mul_f32_4(a, b.c[2]); r.c[3] = cw_f32_4x4_mul_f32_4(a, b.c[3]); return r; }
static inline cw_f32_4x4 cw_f32_4x4_transpose(cw_f32_4x4 m) { cw__vf c0 = cw__ldf(&m.c[0].x), c1 = cw__ldf(&m.c[1].x), c2 = cw__ldf(&m.c[2].x), c3 = cw__ldf(&m.c[3].x); cw__tr4(&c0, &c1, &c2, &c3); cw_f32_4x4 r; cw__stf(&r.c[0].x, c0); cw__stf(&r.c[1].x, c1); cw__stf(&r.c[2].x, c2); cw__stf(&r.c[3].x, c3); return r; }
#else
static inline cw_f32_4x4 cw_f32_4x4_make(cw_f32_4 c0, cw_f32_4 c1, cw_f32_4 c2, cw_f32_4 c3) { cw_f32_4x4 m = {{c0, c1, c2, c3}}; return m; }
static inline cw_f32_4x4 cw_f32_4x4_identity(void) { cw_f32_4x4 m = {{{1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}}}; return m; }
static inline cw_f32_4 cw_f32_4x4_mul_f32_4(cw_f32_4x4 m, cw_f32_4 v) { cw_f32_4 r = {m.c[0].x * v.x + m.c[1].x * v.y + m.c[2].x * v.z + m.c[3].x * v.w, m.c[0].y * v.x + m.c[1].y * v.y + m.c[2].y * v.z + m.c[3].y * v.w, m.c[0].z * v.x + m.c[1].z * v.y + m.c[2].z * v.z + m.c[3].z * v.w, m.c[0].w * v.x + m.c[1].w * v.y + m.c[2].w * v.z + m.c[3].w * v.w}; return r; }
static inline cw_f32_4x4 cw_f32_4x4_mul(cw_f32_4x4 a, cw_f32_4x4 b) { cw_f32_4x4 r; r.c[0] = cw_f32_4x4_mul_f32_4(a, b.c[0]); r.c[1] = cw_f32_4x4_mul_f32_4(a, b.c[1]); r.c[2] = cw_f32_4x4_mul_f32_4(a, b.c[2]); r.c[3] = cw_f32_4x4_mul_f32_4(a, b.c[3]); return r; }
static inline cw_f32_4x4 cw_f32_4x4_transpose(cw_f32_4x4 m) { cw_f32_4x4 r = {{{m.c[0].x, m.c[1].x, m.c[2].x, m.c[3].x}, {m.c[0].y, m.c[1].y, m.c[2].y, m.c[3].y}, {m.c[0].z, m.c[1].z, m.c[2].z, m.c[3].z}, {m.c[0].w, m.c[1].w, m.c[2].w, m.c[3].w}}}; return r; }
#endif

/* ------------------------------------------------------------- generic forms */
#if defined(CW_HAVE_FLOAT16)
#  define CW__GH(op, n) , cw_f16_##n: cw_f16_##n##_##op
#else
#  define CW__GH(op, n)
#endif
#define cw_add(...) _Generic(CW__FIRST(__VA_ARGS__, 0), cw_f32_2: cw_f32_2_add, cw_f32_3: cw_f32_3_add, cw_f32_4: cw_f32_4_add, cw_i32_2: cw_i32_2_add, cw_i32_3: cw_i32_3_add, cw_i32_4: cw_i32_4_add, cw_u32_2: cw_u32_2_add, cw_u32_3: cw_u32_3_add, cw_u32_4: cw_u32_4_add CW__GH(add, 2) CW__GH(add, 3) CW__GH(add, 4))(__VA_ARGS__)
#define cw_sub(...) _Generic(CW__FIRST(__VA_ARGS__, 0), cw_f32_2: cw_f32_2_sub, cw_f32_3: cw_f32_3_sub, cw_f32_4: cw_f32_4_sub, cw_i32_2: cw_i32_2_sub, cw_i32_3: cw_i32_3_sub, cw_i32_4: cw_i32_4_sub, cw_u32_2: cw_u32_2_sub, cw_u32_3: cw_u32_3_sub, cw_u32_4: cw_u32_4_sub CW__GH(sub, 2) CW__GH(sub, 3) CW__GH(sub, 4))(__VA_ARGS__)
#define cw_div(...) _Generic(CW__FIRST(__VA_ARGS__, 0), cw_f32_2: cw_f32_2_div, cw_f32_3: cw_f32_3_div, cw_f32_4: cw_f32_4_div, cw_i32_2: cw_i32_2_div, cw_i32_3: cw_i32_3_div, cw_i32_4: cw_i32_4_div, cw_u32_2: cw_u32_2_div, cw_u32_3: cw_u32_3_div, cw_u32_4: cw_u32_4_div CW__GH(div, 2) CW__GH(div, 3) CW__GH(div, 4))(__VA_ARGS__)
#define cw_scale(...) _Generic(CW__FIRST(__VA_ARGS__, 0), cw_f32_2: cw_f32_2_scale, cw_f32_3: cw_f32_3_scale, cw_f32_4: cw_f32_4_scale, cw_i32_2: cw_i32_2_scale, cw_i32_3: cw_i32_3_scale, cw_i32_4: cw_i32_4_scale, cw_u32_2: cw_u32_2_scale, cw_u32_3: cw_u32_3_scale, cw_u32_4: cw_u32_4_scale CW__GH(scale, 2) CW__GH(scale, 3) CW__GH(scale, 4))(__VA_ARGS__)
#define cw_dot(...) _Generic(CW__FIRST(__VA_ARGS__, 0), cw_f32_2: cw_f32_2_dot, cw_f32_3: cw_f32_3_dot, cw_f32_4: cw_f32_4_dot, cw_i32_2: cw_i32_2_dot, cw_i32_3: cw_i32_3_dot, cw_i32_4: cw_i32_4_dot, cw_u32_2: cw_u32_2_dot, cw_u32_3: cw_u32_3_dot, cw_u32_4: cw_u32_4_dot CW__GH(dot, 2) CW__GH(dot, 3) CW__GH(dot, 4))(__VA_ARGS__)
#define cw_min(...) _Generic(CW__FIRST(__VA_ARGS__, 0), cw_f32_2: cw_f32_2_min, cw_f32_3: cw_f32_3_min, cw_f32_4: cw_f32_4_min, cw_i32_2: cw_i32_2_min, cw_i32_3: cw_i32_3_min, cw_i32_4: cw_i32_4_min, cw_u32_2: cw_u32_2_min, cw_u32_3: cw_u32_3_min, cw_u32_4: cw_u32_4_min CW__GH(min, 2) CW__GH(min, 3) CW__GH(min, 4))(__VA_ARGS__)
#define cw_max(...) _Generic(CW__FIRST(__VA_ARGS__, 0), cw_f32_2: cw_f32_2_max, cw_f32_3: cw_f32_3_max, cw_f32_4: cw_f32_4_max, cw_i32_2: cw_i32_2_max, cw_i32_3: cw_i32_3_max, cw_i32_4: cw_i32_4_max, cw_u32_2: cw_u32_2_max, cw_u32_3: cw_u32_3_max, cw_u32_4: cw_u32_4_max CW__GH(max, 2) CW__GH(max, 3) CW__GH(max, 4))(__VA_ARGS__)
#define cw_clamp(...) _Generic(CW__FIRST(__VA_ARGS__, 0), cw_f32_2: cw_f32_2_clamp, cw_f32_3: cw_f32_3_clamp, cw_f32_4: cw_f32_4_clamp, cw_i32_2: cw_i32_2_clamp, cw_i32_3: cw_i32_3_clamp, cw_i32_4: cw_i32_4_clamp, cw_u32_2: cw_u32_2_clamp, cw_u32_3: cw_u32_3_clamp, cw_u32_4: cw_u32_4_clamp CW__GH(clamp, 2) CW__GH(clamp, 3) CW__GH(clamp, 4))(__VA_ARGS__)
#define cw_neg(...) _Generic(CW__FIRST(__VA_ARGS__, 0), cw_f32_2: cw_f32_2_neg, cw_f32_3: cw_f32_3_neg, cw_f32_4: cw_f32_4_neg, cw_i32_2: cw_i32_2_neg, cw_i32_3: cw_i32_3_neg, cw_i32_4: cw_i32_4_neg CW__GH(neg, 2) CW__GH(neg, 3) CW__GH(neg, 4))(__VA_ARGS__)
#define cw_abs(...) _Generic(CW__FIRST(__VA_ARGS__, 0), cw_f32_2: cw_f32_2_abs, cw_f32_3: cw_f32_3_abs, cw_f32_4: cw_f32_4_abs, cw_i32_2: cw_i32_2_abs, cw_i32_3: cw_i32_3_abs, cw_i32_4: cw_i32_4_abs CW__GH(abs, 2) CW__GH(abs, 3) CW__GH(abs, 4))(__VA_ARGS__)
#define cw_length(...) _Generic(CW__FIRST(__VA_ARGS__, 0), cw_f32_2: cw_f32_2_length, cw_f32_3: cw_f32_3_length, cw_f32_4: cw_f32_4_length CW__GH(length, 2) CW__GH(length, 3) CW__GH(length, 4))(__VA_ARGS__)
#define cw_normalize(...) _Generic(CW__FIRST(__VA_ARGS__, 0), cw_f32_2: cw_f32_2_normalize, cw_f32_3: cw_f32_3_normalize, cw_f32_4: cw_f32_4_normalize CW__GH(normalize, 2) CW__GH(normalize, 3) CW__GH(normalize, 4))(__VA_ARGS__)
#define cw_lerp(...) _Generic(CW__FIRST(__VA_ARGS__, 0), cw_f32_2: cw_f32_2_lerp, cw_f32_3: cw_f32_3_lerp, cw_f32_4: cw_f32_4_lerp CW__GH(lerp, 2) CW__GH(lerp, 3) CW__GH(lerp, 4))(__VA_ARGS__)
#define cw_cross(...) _Generic(CW__FIRST(__VA_ARGS__, 0), cw_f32_3: cw_f32_3_cross CW__GH(cross, 3))(__VA_ARGS__)
#define cw_mul(...) _Generic(CW__FIRST(__VA_ARGS__, 0), cw_f32_2: cw_f32_2_mul, cw_f32_3: cw_f32_3_mul, cw_f32_4: cw_f32_4_mul, cw_i32_2: cw_i32_2_mul, cw_i32_3: cw_i32_3_mul, cw_i32_4: cw_i32_4_mul, cw_u32_2: cw_u32_2_mul, cw_u32_3: cw_u32_3_mul, cw_u32_4: cw_u32_4_mul CW__GH(mul, 2) CW__GH(mul, 3) CW__GH(mul, 4), cw_f32_2x2: _Generic(CW__SECOND(__VA_ARGS__, 0, 0), cw_f32_2: cw_f32_2x2_mul_f32_2, default: cw_f32_2x2_mul), cw_f32_3x3: _Generic(CW__SECOND(__VA_ARGS__, 0, 0), cw_f32_3: cw_f32_3x3_mul_f32_3, default: cw_f32_3x3_mul), cw_f32_4x4: _Generic(CW__SECOND(__VA_ARGS__, 0, 0), cw_f32_4: cw_f32_4x4_mul_f32_4, default: cw_f32_4x4_mul))(__VA_ARGS__)
#define cw_transpose(m) _Generic((m), cw_f32_2x2: cw_f32_2x2_transpose, cw_f32_3x3: cw_f32_3x3_transpose, cw_f32_4x4: cw_f32_4x4_transpose)(m)
#define CW__FIRST(a, ...) (a)
#define CW__SECOND(a, b, ...) (b)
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
 *     cw_texture_type(dim, sample) WGPUTextureView t
 *         dim: 1d, 2d, 2d_array, cube, cube_array, 3d or 2d_ms;
 *         sample: f32, i32, u32 or depth (WGSL texture_*<f32>,
 *         texture_depth_*, ...)
 *     cw_storage_texture_type(dim, format[, access]) WGPUTextureView t
 *         dim: 1d, 2d, 2d_array or 3d; format: a storage texel format such
 *         as rgba8unorm; access: read, write or read_write, inferred from
 *         the uses (_load, _store) when left out
 *     cw_sampler_type(filtering | nonfiltering | comparison) WGPUSampler s
 *         a WGPUSampler without the attribute is a filtering sampler
 *
 *   or from one of the shorthands below, each the raw type with the
 *   matching attribute (one function can mix both spellings):
 *
 *   cw_texture1d, cw_texture2d, cw_texture2d_array, cw_texture3d,
 *   cw_texture_cube, cw_texture_cube_array, cw_texture2d_ms
 *       float textures (texture_*<f32>); cw_itexture2d etc. are int
 *       textures and cw_utexture2d etc. unsigned ones (load only)
 *   cw_depth_texture2d, _2d_array, _cube, _cube_array, _2d_ms
 *       depth textures
 *   cw_storage_texture1d, _2d, _2d_array, _3d (and cw_istorage_...,
 *   cw_ustorage_...)
 *       storage textures. The parameter names its texel format:
 *         __texture_format__(rgba8unorm) cw_storage_texture2d out
 *       Read or write access is inferred from the use (_load, _store).
 *   cw_sampler, cw_sampler_nonfiltering, cw_sampler_comparison
 *
 *   A float texture binds as filterable when it is sampled with a filtering
 *   sampler, and as unfilterable float (which also takes formats such as
 *   r32float) when it is only loaded or sampled with a non-filtering one. A
 *   sampler used with a depth texture binds as non-filtering. In a
 *   cw_wgsl_file function, which can't be inspected, float textures are
 *   filterable when the function has a filtering sampler.
 *
 *   The runtime can't check a raw view against its parameter: a mismatch is
 *   a WebGPU validation error (CWUA_VALIDATE=1 names the parameter). Views
 *   of a cw_texture (cwua.h) are checked, and the view of the shape the
 *   parameter needs is bound for them.
 *
 * Functions are cw_<texture type>_<op>, with WGSL's semantics:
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
 * Derivatives (fragment shaders): cw_dpdx(v), cw_dpdy(v), cw_fwidth(v)
 * and their _coarse and _fine variants, for float and cw_f32_2/3/4; also
 * as cw_<type>_<op>. cw_discard() ends the fragment invocation without
 * writing.
 *
 * Vertex formats
 *   A field of a vertex attribute record (see cwua.h) has the vertex format
 *   of its type: float, int, unsigned and their vectors (32-bit), cw_f16_2/4
 *   (float16x2/x4), matrices (one attribute per column), and the 32-bit
 *   packed types (uint32). Other formats come two ways:
 *
 *   cw_vertex_field(unorm8x4) color;
 *       4 bytes (the storage type cw_vertex_unorm8x4, a struct holding
 *       unsigned char v[4]), read in the shader with
 *       cw_vertex_unpack(v->color): a cw_f32_4 converted by the GPU.
 *       Every WebGPU vertex format is available. A struct with such fields
 *       can only be used as a vertex attribute record in device code.
 *   cw_unorm8x4 color;   (also snorm8x4, unorm16x2/x4, snorm16x2/x4,
 *                           unorm10_10_10_2)
 *       a packed value usable anywhere, buffers included, converted with
 *       cw_unorm8x4_unpack(p) and cw_unorm8x4_pack(v) (WGSL's
 *       unpack4x8unorm and friends on the device, the same math on the host).
 */
/* ------------------------------------------------------------- handles */
typedef WGPUSampler cw_sampler, cw_sampler_nonfiltering, cw_sampler_comparison;

typedef WGPUTextureView cw_texture1d, cw_texture2d, cw_texture2d_array, cw_texture3d;
typedef WGPUTextureView cw_texture_cube, cw_texture_cube_array, cw_texture2d_ms, cw_itexture1d;
typedef WGPUTextureView cw_itexture2d, cw_itexture2d_array, cw_itexture3d, cw_itexture_cube;
typedef WGPUTextureView cw_itexture_cube_array, cw_itexture2d_ms, cw_utexture1d, cw_utexture2d;
typedef WGPUTextureView cw_utexture2d_array, cw_utexture3d, cw_utexture_cube, cw_utexture_cube_array;
typedef WGPUTextureView cw_utexture2d_ms, cw_depth_texture2d, cw_depth_texture2d_array, cw_depth_texture_cube;
typedef WGPUTextureView cw_depth_texture_cube_array, cw_depth_texture2d_ms, cw_storage_texture1d, cw_storage_texture2d;
typedef WGPUTextureView cw_storage_texture2d_array, cw_storage_texture3d, cw_istorage_texture1d, cw_istorage_texture2d;
typedef WGPUTextureView cw_istorage_texture2d_array, cw_istorage_texture3d, cw_ustorage_texture1d, cw_ustorage_texture2d;
typedef WGPUTextureView cw_ustorage_texture2d_array, cw_ustorage_texture3d;

/* ------------------------------------------------------------- texture functions */
#ifdef __CW_DEVICE__
CW__INTRINSIC("textureSample($0, $1, $2)") cw_f32_4 cw_texture1d_sample(cw_texture1d t, cw_sampler s, float coords);
CW__INTRINSIC("textureLoad($0, $1, $2)") cw_f32_4 cw_texture1d_load(cw_texture1d t, int coords, int level);
CW__INTRINSIC("textureDimensions($0)") unsigned cw_texture1d_dimensions(cw_texture1d t);
CW__INTRINSIC("textureDimensions($0, $1)") unsigned cw_texture1d_dimensions_level(cw_texture1d t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_texture1d_num_levels(cw_texture1d t);
CW__INTRINSIC("textureSample($0, $1, $2)") cw_f32_4 cw_texture2d_sample(cw_texture2d t, cw_sampler s, cw_f32_2 coords);
CW__INTRINSIC("textureSampleBias($0, $1, $2, $3)") cw_f32_4 cw_texture2d_sample_bias(cw_texture2d t, cw_sampler s, cw_f32_2 coords, float bias);
CW__INTRINSIC("textureSampleGrad($0, $1, $2, $3, $4)") cw_f32_4 cw_texture2d_sample_grad(cw_texture2d t, cw_sampler s, cw_f32_2 coords, cw_f32_2 ddx, cw_f32_2 ddy);
CW__INTRINSIC("textureSampleLevel($0, $1, $2, $3)") cw_f32_4 cw_texture2d_sample_level(cw_texture2d t, cw_sampler s, cw_f32_2 coords, float level);
CW__INTRINSIC("textureGather($3, $0, $1, $2)") cw_f32_4 cw_texture2d_gather(cw_texture2d t, cw_sampler s, cw_f32_2 coords, int component);
CW__INTRINSIC("textureLoad($0, $1, $2)") cw_f32_4 cw_texture2d_load(cw_texture2d t, cw_i32_2 coords, int level);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_texture2d_dimensions(cw_texture2d t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_texture2d_dimensions_level(cw_texture2d t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_texture2d_num_levels(cw_texture2d t);
CW__INTRINSIC("textureSample($0, $1, $2, $3)") cw_f32_4 cw_texture2d_array_sample(cw_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer);
CW__INTRINSIC("textureSampleBias($0, $1, $2, $3, $4)") cw_f32_4 cw_texture2d_array_sample_bias(cw_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer, float bias);
CW__INTRINSIC("textureSampleGrad($0, $1, $2, $3, $4, $5)") cw_f32_4 cw_texture2d_array_sample_grad(cw_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer, cw_f32_2 ddx, cw_f32_2 ddy);
CW__INTRINSIC("textureSampleLevel($0, $1, $2, $3, $4)") cw_f32_4 cw_texture2d_array_sample_level(cw_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer, float level);
CW__INTRINSIC("textureGather($4, $0, $1, $2, $3)") cw_f32_4 cw_texture2d_array_gather(cw_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer, int component);
CW__INTRINSIC("textureLoad($0, $1, $2, $3)") cw_f32_4 cw_texture2d_array_load(cw_texture2d_array t, cw_i32_2 coords, int layer, int level);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_texture2d_array_dimensions(cw_texture2d_array t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_texture2d_array_dimensions_level(cw_texture2d_array t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_texture2d_array_num_levels(cw_texture2d_array t);
CW__INTRINSIC("textureNumLayers($0)") unsigned cw_texture2d_array_num_layers(cw_texture2d_array t);
CW__INTRINSIC("textureSample($0, $1, $2)") cw_f32_4 cw_texture3d_sample(cw_texture3d t, cw_sampler s, cw_f32_3 coords);
CW__INTRINSIC("textureSampleBias($0, $1, $2, $3)") cw_f32_4 cw_texture3d_sample_bias(cw_texture3d t, cw_sampler s, cw_f32_3 coords, float bias);
CW__INTRINSIC("textureSampleGrad($0, $1, $2, $3, $4)") cw_f32_4 cw_texture3d_sample_grad(cw_texture3d t, cw_sampler s, cw_f32_3 coords, cw_f32_3 ddx, cw_f32_3 ddy);
CW__INTRINSIC("textureSampleLevel($0, $1, $2, $3)") cw_f32_4 cw_texture3d_sample_level(cw_texture3d t, cw_sampler s, cw_f32_3 coords, float level);
CW__INTRINSIC("textureLoad($0, $1, $2)") cw_f32_4 cw_texture3d_load(cw_texture3d t, cw_i32_3 coords, int level);
CW__INTRINSIC("textureDimensions($0)") cw_u32_3 cw_texture3d_dimensions(cw_texture3d t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_3 cw_texture3d_dimensions_level(cw_texture3d t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_texture3d_num_levels(cw_texture3d t);
CW__INTRINSIC("textureSample($0, $1, $2)") cw_f32_4 cw_texture_cube_sample(cw_texture_cube t, cw_sampler s, cw_f32_3 coords);
CW__INTRINSIC("textureSampleBias($0, $1, $2, $3)") cw_f32_4 cw_texture_cube_sample_bias(cw_texture_cube t, cw_sampler s, cw_f32_3 coords, float bias);
CW__INTRINSIC("textureSampleGrad($0, $1, $2, $3, $4)") cw_f32_4 cw_texture_cube_sample_grad(cw_texture_cube t, cw_sampler s, cw_f32_3 coords, cw_f32_3 ddx, cw_f32_3 ddy);
CW__INTRINSIC("textureSampleLevel($0, $1, $2, $3)") cw_f32_4 cw_texture_cube_sample_level(cw_texture_cube t, cw_sampler s, cw_f32_3 coords, float level);
CW__INTRINSIC("textureGather($3, $0, $1, $2)") cw_f32_4 cw_texture_cube_gather(cw_texture_cube t, cw_sampler s, cw_f32_3 coords, int component);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_texture_cube_dimensions(cw_texture_cube t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_texture_cube_dimensions_level(cw_texture_cube t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_texture_cube_num_levels(cw_texture_cube t);
CW__INTRINSIC("textureSample($0, $1, $2, $3)") cw_f32_4 cw_texture_cube_array_sample(cw_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer);
CW__INTRINSIC("textureSampleBias($0, $1, $2, $3, $4)") cw_f32_4 cw_texture_cube_array_sample_bias(cw_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer, float bias);
CW__INTRINSIC("textureSampleGrad($0, $1, $2, $3, $4, $5)") cw_f32_4 cw_texture_cube_array_sample_grad(cw_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer, cw_f32_3 ddx, cw_f32_3 ddy);
CW__INTRINSIC("textureSampleLevel($0, $1, $2, $3, $4)") cw_f32_4 cw_texture_cube_array_sample_level(cw_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer, float level);
CW__INTRINSIC("textureGather($4, $0, $1, $2, $3)") cw_f32_4 cw_texture_cube_array_gather(cw_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer, int component);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_texture_cube_array_dimensions(cw_texture_cube_array t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_texture_cube_array_dimensions_level(cw_texture_cube_array t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_texture_cube_array_num_levels(cw_texture_cube_array t);
CW__INTRINSIC("textureNumLayers($0)") unsigned cw_texture_cube_array_num_layers(cw_texture_cube_array t);
CW__INTRINSIC("textureLoad($0, $1, $2)") cw_f32_4 cw_texture2d_ms_load(cw_texture2d_ms t, cw_i32_2 coords, int sample);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_texture2d_ms_dimensions(cw_texture2d_ms t);
CW__INTRINSIC("textureNumSamples($0)") unsigned cw_texture2d_ms_num_samples(cw_texture2d_ms t);
CW__INTRINSIC("textureLoad($0, $1, $2)") cw_i32_4 cw_itexture1d_load(cw_itexture1d t, int coords, int level);
CW__INTRINSIC("textureDimensions($0)") unsigned cw_itexture1d_dimensions(cw_itexture1d t);
CW__INTRINSIC("textureDimensions($0, $1)") unsigned cw_itexture1d_dimensions_level(cw_itexture1d t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_itexture1d_num_levels(cw_itexture1d t);
CW__INTRINSIC("textureGather($3, $0, $1, $2)") cw_i32_4 cw_itexture2d_gather(cw_itexture2d t, cw_sampler s, cw_f32_2 coords, int component);
CW__INTRINSIC("textureLoad($0, $1, $2)") cw_i32_4 cw_itexture2d_load(cw_itexture2d t, cw_i32_2 coords, int level);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_itexture2d_dimensions(cw_itexture2d t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_itexture2d_dimensions_level(cw_itexture2d t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_itexture2d_num_levels(cw_itexture2d t);
CW__INTRINSIC("textureGather($4, $0, $1, $2, $3)") cw_i32_4 cw_itexture2d_array_gather(cw_itexture2d_array t, cw_sampler s, cw_f32_2 coords, int layer, int component);
CW__INTRINSIC("textureLoad($0, $1, $2, $3)") cw_i32_4 cw_itexture2d_array_load(cw_itexture2d_array t, cw_i32_2 coords, int layer, int level);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_itexture2d_array_dimensions(cw_itexture2d_array t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_itexture2d_array_dimensions_level(cw_itexture2d_array t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_itexture2d_array_num_levels(cw_itexture2d_array t);
CW__INTRINSIC("textureNumLayers($0)") unsigned cw_itexture2d_array_num_layers(cw_itexture2d_array t);
CW__INTRINSIC("textureLoad($0, $1, $2)") cw_i32_4 cw_itexture3d_load(cw_itexture3d t, cw_i32_3 coords, int level);
CW__INTRINSIC("textureDimensions($0)") cw_u32_3 cw_itexture3d_dimensions(cw_itexture3d t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_3 cw_itexture3d_dimensions_level(cw_itexture3d t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_itexture3d_num_levels(cw_itexture3d t);
CW__INTRINSIC("textureGather($3, $0, $1, $2)") cw_i32_4 cw_itexture_cube_gather(cw_itexture_cube t, cw_sampler s, cw_f32_3 coords, int component);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_itexture_cube_dimensions(cw_itexture_cube t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_itexture_cube_dimensions_level(cw_itexture_cube t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_itexture_cube_num_levels(cw_itexture_cube t);
CW__INTRINSIC("textureGather($4, $0, $1, $2, $3)") cw_i32_4 cw_itexture_cube_array_gather(cw_itexture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer, int component);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_itexture_cube_array_dimensions(cw_itexture_cube_array t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_itexture_cube_array_dimensions_level(cw_itexture_cube_array t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_itexture_cube_array_num_levels(cw_itexture_cube_array t);
CW__INTRINSIC("textureNumLayers($0)") unsigned cw_itexture_cube_array_num_layers(cw_itexture_cube_array t);
CW__INTRINSIC("textureLoad($0, $1, $2)") cw_i32_4 cw_itexture2d_ms_load(cw_itexture2d_ms t, cw_i32_2 coords, int sample);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_itexture2d_ms_dimensions(cw_itexture2d_ms t);
CW__INTRINSIC("textureNumSamples($0)") unsigned cw_itexture2d_ms_num_samples(cw_itexture2d_ms t);
CW__INTRINSIC("textureLoad($0, $1, $2)") cw_u32_4 cw_utexture1d_load(cw_utexture1d t, int coords, int level);
CW__INTRINSIC("textureDimensions($0)") unsigned cw_utexture1d_dimensions(cw_utexture1d t);
CW__INTRINSIC("textureDimensions($0, $1)") unsigned cw_utexture1d_dimensions_level(cw_utexture1d t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_utexture1d_num_levels(cw_utexture1d t);
CW__INTRINSIC("textureGather($3, $0, $1, $2)") cw_u32_4 cw_utexture2d_gather(cw_utexture2d t, cw_sampler s, cw_f32_2 coords, int component);
CW__INTRINSIC("textureLoad($0, $1, $2)") cw_u32_4 cw_utexture2d_load(cw_utexture2d t, cw_i32_2 coords, int level);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_utexture2d_dimensions(cw_utexture2d t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_utexture2d_dimensions_level(cw_utexture2d t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_utexture2d_num_levels(cw_utexture2d t);
CW__INTRINSIC("textureGather($4, $0, $1, $2, $3)") cw_u32_4 cw_utexture2d_array_gather(cw_utexture2d_array t, cw_sampler s, cw_f32_2 coords, int layer, int component);
CW__INTRINSIC("textureLoad($0, $1, $2, $3)") cw_u32_4 cw_utexture2d_array_load(cw_utexture2d_array t, cw_i32_2 coords, int layer, int level);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_utexture2d_array_dimensions(cw_utexture2d_array t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_utexture2d_array_dimensions_level(cw_utexture2d_array t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_utexture2d_array_num_levels(cw_utexture2d_array t);
CW__INTRINSIC("textureNumLayers($0)") unsigned cw_utexture2d_array_num_layers(cw_utexture2d_array t);
CW__INTRINSIC("textureLoad($0, $1, $2)") cw_u32_4 cw_utexture3d_load(cw_utexture3d t, cw_i32_3 coords, int level);
CW__INTRINSIC("textureDimensions($0)") cw_u32_3 cw_utexture3d_dimensions(cw_utexture3d t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_3 cw_utexture3d_dimensions_level(cw_utexture3d t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_utexture3d_num_levels(cw_utexture3d t);
CW__INTRINSIC("textureGather($3, $0, $1, $2)") cw_u32_4 cw_utexture_cube_gather(cw_utexture_cube t, cw_sampler s, cw_f32_3 coords, int component);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_utexture_cube_dimensions(cw_utexture_cube t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_utexture_cube_dimensions_level(cw_utexture_cube t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_utexture_cube_num_levels(cw_utexture_cube t);
CW__INTRINSIC("textureGather($4, $0, $1, $2, $3)") cw_u32_4 cw_utexture_cube_array_gather(cw_utexture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer, int component);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_utexture_cube_array_dimensions(cw_utexture_cube_array t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_utexture_cube_array_dimensions_level(cw_utexture_cube_array t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_utexture_cube_array_num_levels(cw_utexture_cube_array t);
CW__INTRINSIC("textureNumLayers($0)") unsigned cw_utexture_cube_array_num_layers(cw_utexture_cube_array t);
CW__INTRINSIC("textureLoad($0, $1, $2)") cw_u32_4 cw_utexture2d_ms_load(cw_utexture2d_ms t, cw_i32_2 coords, int sample);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_utexture2d_ms_dimensions(cw_utexture2d_ms t);
CW__INTRINSIC("textureNumSamples($0)") unsigned cw_utexture2d_ms_num_samples(cw_utexture2d_ms t);
CW__INTRINSIC("textureSample($0, $1, $2)") float cw_depth_texture2d_sample(cw_depth_texture2d t, cw_sampler s, cw_f32_2 coords);
CW__INTRINSIC("textureSampleLevel($0, $1, $2, $3)") float cw_depth_texture2d_sample_level(cw_depth_texture2d t, cw_sampler s, cw_f32_2 coords, int level);
CW__INTRINSIC("textureSampleCompare($0, $1, $2, $3)") float cw_depth_texture2d_sample_compare(cw_depth_texture2d t, cw_sampler_comparison s, cw_f32_2 coords, float ref);
CW__INTRINSIC("textureSampleCompareLevel($0, $1, $2, $3)") float cw_depth_texture2d_sample_compare_level(cw_depth_texture2d t, cw_sampler_comparison s, cw_f32_2 coords, float ref);
CW__INTRINSIC("textureGather($0, $1, $2)") cw_f32_4 cw_depth_texture2d_gather(cw_depth_texture2d t, cw_sampler s, cw_f32_2 coords);
CW__INTRINSIC("textureGatherCompare($0, $1, $2, $3)") cw_f32_4 cw_depth_texture2d_gather_compare(cw_depth_texture2d t, cw_sampler_comparison s, cw_f32_2 coords, float ref);
CW__INTRINSIC("textureLoad($0, $1, $2)") float cw_depth_texture2d_load(cw_depth_texture2d t, cw_i32_2 coords, int level);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_depth_texture2d_dimensions(cw_depth_texture2d t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_depth_texture2d_dimensions_level(cw_depth_texture2d t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_depth_texture2d_num_levels(cw_depth_texture2d t);
CW__INTRINSIC("textureSample($0, $1, $2, $3)") float cw_depth_texture2d_array_sample(cw_depth_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer);
CW__INTRINSIC("textureSampleLevel($0, $1, $2, $3, $4)") float cw_depth_texture2d_array_sample_level(cw_depth_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer, int level);
CW__INTRINSIC("textureSampleCompare($0, $1, $2, $3, $4)") float cw_depth_texture2d_array_sample_compare(cw_depth_texture2d_array t, cw_sampler_comparison s, cw_f32_2 coords, int layer, float ref);
CW__INTRINSIC("textureSampleCompareLevel($0, $1, $2, $3, $4)") float cw_depth_texture2d_array_sample_compare_level(cw_depth_texture2d_array t, cw_sampler_comparison s, cw_f32_2 coords, int layer, float ref);
CW__INTRINSIC("textureGather($0, $1, $2, $3)") cw_f32_4 cw_depth_texture2d_array_gather(cw_depth_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer);
CW__INTRINSIC("textureGatherCompare($0, $1, $2, $3, $4)") cw_f32_4 cw_depth_texture2d_array_gather_compare(cw_depth_texture2d_array t, cw_sampler_comparison s, cw_f32_2 coords, int layer, float ref);
CW__INTRINSIC("textureLoad($0, $1, $2, $3)") float cw_depth_texture2d_array_load(cw_depth_texture2d_array t, cw_i32_2 coords, int layer, int level);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_depth_texture2d_array_dimensions(cw_depth_texture2d_array t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_depth_texture2d_array_dimensions_level(cw_depth_texture2d_array t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_depth_texture2d_array_num_levels(cw_depth_texture2d_array t);
CW__INTRINSIC("textureNumLayers($0)") unsigned cw_depth_texture2d_array_num_layers(cw_depth_texture2d_array t);
CW__INTRINSIC("textureSample($0, $1, $2)") float cw_depth_texture_cube_sample(cw_depth_texture_cube t, cw_sampler s, cw_f32_3 coords);
CW__INTRINSIC("textureSampleLevel($0, $1, $2, $3)") float cw_depth_texture_cube_sample_level(cw_depth_texture_cube t, cw_sampler s, cw_f32_3 coords, int level);
CW__INTRINSIC("textureSampleCompare($0, $1, $2, $3)") float cw_depth_texture_cube_sample_compare(cw_depth_texture_cube t, cw_sampler_comparison s, cw_f32_3 coords, float ref);
CW__INTRINSIC("textureSampleCompareLevel($0, $1, $2, $3)") float cw_depth_texture_cube_sample_compare_level(cw_depth_texture_cube t, cw_sampler_comparison s, cw_f32_3 coords, float ref);
CW__INTRINSIC("textureGather($0, $1, $2)") cw_f32_4 cw_depth_texture_cube_gather(cw_depth_texture_cube t, cw_sampler s, cw_f32_3 coords);
CW__INTRINSIC("textureGatherCompare($0, $1, $2, $3)") cw_f32_4 cw_depth_texture_cube_gather_compare(cw_depth_texture_cube t, cw_sampler_comparison s, cw_f32_3 coords, float ref);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_depth_texture_cube_dimensions(cw_depth_texture_cube t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_depth_texture_cube_dimensions_level(cw_depth_texture_cube t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_depth_texture_cube_num_levels(cw_depth_texture_cube t);
CW__INTRINSIC("textureSample($0, $1, $2, $3)") float cw_depth_texture_cube_array_sample(cw_depth_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer);
CW__INTRINSIC("textureSampleLevel($0, $1, $2, $3, $4)") float cw_depth_texture_cube_array_sample_level(cw_depth_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer, int level);
CW__INTRINSIC("textureSampleCompare($0, $1, $2, $3, $4)") float cw_depth_texture_cube_array_sample_compare(cw_depth_texture_cube_array t, cw_sampler_comparison s, cw_f32_3 coords, int layer, float ref);
CW__INTRINSIC("textureSampleCompareLevel($0, $1, $2, $3, $4)") float cw_depth_texture_cube_array_sample_compare_level(cw_depth_texture_cube_array t, cw_sampler_comparison s, cw_f32_3 coords, int layer, float ref);
CW__INTRINSIC("textureGather($0, $1, $2, $3)") cw_f32_4 cw_depth_texture_cube_array_gather(cw_depth_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer);
CW__INTRINSIC("textureGatherCompare($0, $1, $2, $3, $4)") cw_f32_4 cw_depth_texture_cube_array_gather_compare(cw_depth_texture_cube_array t, cw_sampler_comparison s, cw_f32_3 coords, int layer, float ref);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_depth_texture_cube_array_dimensions(cw_depth_texture_cube_array t);
CW__INTRINSIC("textureDimensions($0, $1)") cw_u32_2 cw_depth_texture_cube_array_dimensions_level(cw_depth_texture_cube_array t, int level);
CW__INTRINSIC("textureNumLevels($0)") unsigned cw_depth_texture_cube_array_num_levels(cw_depth_texture_cube_array t);
CW__INTRINSIC("textureNumLayers($0)") unsigned cw_depth_texture_cube_array_num_layers(cw_depth_texture_cube_array t);
CW__INTRINSIC("textureLoad($0, $1, $2)") float cw_depth_texture2d_ms_load(cw_depth_texture2d_ms t, cw_i32_2 coords, int sample);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_depth_texture2d_ms_dimensions(cw_depth_texture2d_ms t);
CW__INTRINSIC("textureNumSamples($0)") unsigned cw_depth_texture2d_ms_num_samples(cw_depth_texture2d_ms t);
CW__INTRINSIC("textureLoad($0, $1)") cw_f32_4 cw_storage_texture1d_load(cw_storage_texture1d t, int coords);
CW__INTRINSIC("textureStore($0, $1, $2)") void cw_storage_texture1d_store(cw_storage_texture1d t, int coords, cw_f32_4 value);
CW__INTRINSIC("textureDimensions($0)") unsigned cw_storage_texture1d_dimensions(cw_storage_texture1d t);
CW__INTRINSIC("textureLoad($0, $1)") cw_f32_4 cw_storage_texture2d_load(cw_storage_texture2d t, cw_i32_2 coords);
CW__INTRINSIC("textureStore($0, $1, $2)") void cw_storage_texture2d_store(cw_storage_texture2d t, cw_i32_2 coords, cw_f32_4 value);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_storage_texture2d_dimensions(cw_storage_texture2d t);
CW__INTRINSIC("textureLoad($0, $1, $2)") cw_f32_4 cw_storage_texture2d_array_load(cw_storage_texture2d_array t, cw_i32_2 coords, int layer);
CW__INTRINSIC("textureStore($0, $1, $2, $3)") void cw_storage_texture2d_array_store(cw_storage_texture2d_array t, cw_i32_2 coords, int layer, cw_f32_4 value);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_storage_texture2d_array_dimensions(cw_storage_texture2d_array t);
CW__INTRINSIC("textureNumLayers($0)") unsigned cw_storage_texture2d_array_num_layers(cw_storage_texture2d_array t);
CW__INTRINSIC("textureLoad($0, $1)") cw_f32_4 cw_storage_texture3d_load(cw_storage_texture3d t, cw_i32_3 coords);
CW__INTRINSIC("textureStore($0, $1, $2)") void cw_storage_texture3d_store(cw_storage_texture3d t, cw_i32_3 coords, cw_f32_4 value);
CW__INTRINSIC("textureDimensions($0)") cw_u32_3 cw_storage_texture3d_dimensions(cw_storage_texture3d t);
CW__INTRINSIC("textureLoad($0, $1)") cw_i32_4 cw_istorage_texture1d_load(cw_istorage_texture1d t, int coords);
CW__INTRINSIC("textureStore($0, $1, $2)") void cw_istorage_texture1d_store(cw_istorage_texture1d t, int coords, cw_i32_4 value);
CW__INTRINSIC("textureDimensions($0)") unsigned cw_istorage_texture1d_dimensions(cw_istorage_texture1d t);
CW__INTRINSIC("textureLoad($0, $1)") cw_i32_4 cw_istorage_texture2d_load(cw_istorage_texture2d t, cw_i32_2 coords);
CW__INTRINSIC("textureStore($0, $1, $2)") void cw_istorage_texture2d_store(cw_istorage_texture2d t, cw_i32_2 coords, cw_i32_4 value);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_istorage_texture2d_dimensions(cw_istorage_texture2d t);
CW__INTRINSIC("textureLoad($0, $1, $2)") cw_i32_4 cw_istorage_texture2d_array_load(cw_istorage_texture2d_array t, cw_i32_2 coords, int layer);
CW__INTRINSIC("textureStore($0, $1, $2, $3)") void cw_istorage_texture2d_array_store(cw_istorage_texture2d_array t, cw_i32_2 coords, int layer, cw_i32_4 value);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_istorage_texture2d_array_dimensions(cw_istorage_texture2d_array t);
CW__INTRINSIC("textureNumLayers($0)") unsigned cw_istorage_texture2d_array_num_layers(cw_istorage_texture2d_array t);
CW__INTRINSIC("textureLoad($0, $1)") cw_i32_4 cw_istorage_texture3d_load(cw_istorage_texture3d t, cw_i32_3 coords);
CW__INTRINSIC("textureStore($0, $1, $2)") void cw_istorage_texture3d_store(cw_istorage_texture3d t, cw_i32_3 coords, cw_i32_4 value);
CW__INTRINSIC("textureDimensions($0)") cw_u32_3 cw_istorage_texture3d_dimensions(cw_istorage_texture3d t);
CW__INTRINSIC("textureLoad($0, $1)") cw_u32_4 cw_ustorage_texture1d_load(cw_ustorage_texture1d t, int coords);
CW__INTRINSIC("textureStore($0, $1, $2)") void cw_ustorage_texture1d_store(cw_ustorage_texture1d t, int coords, cw_u32_4 value);
CW__INTRINSIC("textureDimensions($0)") unsigned cw_ustorage_texture1d_dimensions(cw_ustorage_texture1d t);
CW__INTRINSIC("textureLoad($0, $1)") cw_u32_4 cw_ustorage_texture2d_load(cw_ustorage_texture2d t, cw_i32_2 coords);
CW__INTRINSIC("textureStore($0, $1, $2)") void cw_ustorage_texture2d_store(cw_ustorage_texture2d t, cw_i32_2 coords, cw_u32_4 value);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_ustorage_texture2d_dimensions(cw_ustorage_texture2d t);
CW__INTRINSIC("textureLoad($0, $1, $2)") cw_u32_4 cw_ustorage_texture2d_array_load(cw_ustorage_texture2d_array t, cw_i32_2 coords, int layer);
CW__INTRINSIC("textureStore($0, $1, $2, $3)") void cw_ustorage_texture2d_array_store(cw_ustorage_texture2d_array t, cw_i32_2 coords, int layer, cw_u32_4 value);
CW__INTRINSIC("textureDimensions($0)") cw_u32_2 cw_ustorage_texture2d_array_dimensions(cw_ustorage_texture2d_array t);
CW__INTRINSIC("textureNumLayers($0)") unsigned cw_ustorage_texture2d_array_num_layers(cw_ustorage_texture2d_array t);
CW__INTRINSIC("textureLoad($0, $1)") cw_u32_4 cw_ustorage_texture3d_load(cw_ustorage_texture3d t, cw_i32_3 coords);
CW__INTRINSIC("textureStore($0, $1, $2)") void cw_ustorage_texture3d_store(cw_ustorage_texture3d t, cw_i32_3 coords, cw_u32_4 value);
CW__INTRINSIC("textureDimensions($0)") cw_u32_3 cw_ustorage_texture3d_dimensions(cw_ustorage_texture3d t);
CW__INTRINSIC("dpdx($0)") float cw_f32_dpdx(float v);
CW__INTRINSIC("dpdx($0)") cw_f32_2 cw_f32_2_dpdx(cw_f32_2 v);
CW__INTRINSIC("dpdx($0)") cw_f32_3 cw_f32_3_dpdx(cw_f32_3 v);
CW__INTRINSIC("dpdx($0)") cw_f32_4 cw_f32_4_dpdx(cw_f32_4 v);
CW__INTRINSIC("dpdy($0)") float cw_f32_dpdy(float v);
CW__INTRINSIC("dpdy($0)") cw_f32_2 cw_f32_2_dpdy(cw_f32_2 v);
CW__INTRINSIC("dpdy($0)") cw_f32_3 cw_f32_3_dpdy(cw_f32_3 v);
CW__INTRINSIC("dpdy($0)") cw_f32_4 cw_f32_4_dpdy(cw_f32_4 v);
CW__INTRINSIC("fwidth($0)") float cw_f32_fwidth(float v);
CW__INTRINSIC("fwidth($0)") cw_f32_2 cw_f32_2_fwidth(cw_f32_2 v);
CW__INTRINSIC("fwidth($0)") cw_f32_3 cw_f32_3_fwidth(cw_f32_3 v);
CW__INTRINSIC("fwidth($0)") cw_f32_4 cw_f32_4_fwidth(cw_f32_4 v);
CW__INTRINSIC("dpdxCoarse($0)") float cw_f32_dpdx_coarse(float v);
CW__INTRINSIC("dpdxCoarse($0)") cw_f32_2 cw_f32_2_dpdx_coarse(cw_f32_2 v);
CW__INTRINSIC("dpdxCoarse($0)") cw_f32_3 cw_f32_3_dpdx_coarse(cw_f32_3 v);
CW__INTRINSIC("dpdxCoarse($0)") cw_f32_4 cw_f32_4_dpdx_coarse(cw_f32_4 v);
CW__INTRINSIC("dpdyCoarse($0)") float cw_f32_dpdy_coarse(float v);
CW__INTRINSIC("dpdyCoarse($0)") cw_f32_2 cw_f32_2_dpdy_coarse(cw_f32_2 v);
CW__INTRINSIC("dpdyCoarse($0)") cw_f32_3 cw_f32_3_dpdy_coarse(cw_f32_3 v);
CW__INTRINSIC("dpdyCoarse($0)") cw_f32_4 cw_f32_4_dpdy_coarse(cw_f32_4 v);
CW__INTRINSIC("fwidthCoarse($0)") float cw_f32_fwidth_coarse(float v);
CW__INTRINSIC("fwidthCoarse($0)") cw_f32_2 cw_f32_2_fwidth_coarse(cw_f32_2 v);
CW__INTRINSIC("fwidthCoarse($0)") cw_f32_3 cw_f32_3_fwidth_coarse(cw_f32_3 v);
CW__INTRINSIC("fwidthCoarse($0)") cw_f32_4 cw_f32_4_fwidth_coarse(cw_f32_4 v);
CW__INTRINSIC("dpdxFine($0)") float cw_f32_dpdx_fine(float v);
CW__INTRINSIC("dpdxFine($0)") cw_f32_2 cw_f32_2_dpdx_fine(cw_f32_2 v);
CW__INTRINSIC("dpdxFine($0)") cw_f32_3 cw_f32_3_dpdx_fine(cw_f32_3 v);
CW__INTRINSIC("dpdxFine($0)") cw_f32_4 cw_f32_4_dpdx_fine(cw_f32_4 v);
CW__INTRINSIC("dpdyFine($0)") float cw_f32_dpdy_fine(float v);
CW__INTRINSIC("dpdyFine($0)") cw_f32_2 cw_f32_2_dpdy_fine(cw_f32_2 v);
CW__INTRINSIC("dpdyFine($0)") cw_f32_3 cw_f32_3_dpdy_fine(cw_f32_3 v);
CW__INTRINSIC("dpdyFine($0)") cw_f32_4 cw_f32_4_dpdy_fine(cw_f32_4 v);
CW__INTRINSIC("fwidthFine($0)") float cw_f32_fwidth_fine(float v);
CW__INTRINSIC("fwidthFine($0)") cw_f32_2 cw_f32_2_fwidth_fine(cw_f32_2 v);
CW__INTRINSIC("fwidthFine($0)") cw_f32_3 cw_f32_3_fwidth_fine(cw_f32_3 v);
CW__INTRINSIC("fwidthFine($0)") cw_f32_4 cw_f32_4_fwidth_fine(cw_f32_4 v);
#else
static inline cw_f32_4 cw_texture1d_sample(cw_texture1d t, cw_sampler s, float coords) { (void)t; (void)s; (void)coords; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture1d_load(cw_texture1d t, int coords, int level) { (void)t; (void)coords; (void)level; cw_f32_4 r = {0}; return r; }
static inline unsigned cw_texture1d_dimensions(cw_texture1d t) { (void)t; return 0; }
static inline unsigned cw_texture1d_dimensions_level(cw_texture1d t, int level) { (void)t; (void)level; return 0; }
static inline unsigned cw_texture1d_num_levels(cw_texture1d t) { (void)t; return 0; }
static inline cw_f32_4 cw_texture2d_sample(cw_texture2d t, cw_sampler s, cw_f32_2 coords) { (void)t; (void)s; (void)coords; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture2d_sample_bias(cw_texture2d t, cw_sampler s, cw_f32_2 coords, float bias) { (void)t; (void)s; (void)coords; (void)bias; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture2d_sample_grad(cw_texture2d t, cw_sampler s, cw_f32_2 coords, cw_f32_2 ddx, cw_f32_2 ddy) { (void)t; (void)s; (void)coords; (void)ddx; (void)ddy; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture2d_sample_level(cw_texture2d t, cw_sampler s, cw_f32_2 coords, float level) { (void)t; (void)s; (void)coords; (void)level; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture2d_gather(cw_texture2d t, cw_sampler s, cw_f32_2 coords, int component) { (void)t; (void)s; (void)coords; (void)component; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture2d_load(cw_texture2d t, cw_i32_2 coords, int level) { (void)t; (void)coords; (void)level; cw_f32_4 r = {0}; return r; }
static inline cw_u32_2 cw_texture2d_dimensions(cw_texture2d t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_texture2d_dimensions_level(cw_texture2d t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_texture2d_num_levels(cw_texture2d t) { (void)t; return 0; }
static inline cw_f32_4 cw_texture2d_array_sample(cw_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer) { (void)t; (void)s; (void)coords; (void)layer; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture2d_array_sample_bias(cw_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer, float bias) { (void)t; (void)s; (void)coords; (void)layer; (void)bias; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture2d_array_sample_grad(cw_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer, cw_f32_2 ddx, cw_f32_2 ddy) { (void)t; (void)s; (void)coords; (void)layer; (void)ddx; (void)ddy; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture2d_array_sample_level(cw_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer, float level) { (void)t; (void)s; (void)coords; (void)layer; (void)level; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture2d_array_gather(cw_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer, int component) { (void)t; (void)s; (void)coords; (void)layer; (void)component; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture2d_array_load(cw_texture2d_array t, cw_i32_2 coords, int layer, int level) { (void)t; (void)coords; (void)layer; (void)level; cw_f32_4 r = {0}; return r; }
static inline cw_u32_2 cw_texture2d_array_dimensions(cw_texture2d_array t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_texture2d_array_dimensions_level(cw_texture2d_array t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_texture2d_array_num_levels(cw_texture2d_array t) { (void)t; return 0; }
static inline unsigned cw_texture2d_array_num_layers(cw_texture2d_array t) { (void)t; return 0; }
static inline cw_f32_4 cw_texture3d_sample(cw_texture3d t, cw_sampler s, cw_f32_3 coords) { (void)t; (void)s; (void)coords; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture3d_sample_bias(cw_texture3d t, cw_sampler s, cw_f32_3 coords, float bias) { (void)t; (void)s; (void)coords; (void)bias; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture3d_sample_grad(cw_texture3d t, cw_sampler s, cw_f32_3 coords, cw_f32_3 ddx, cw_f32_3 ddy) { (void)t; (void)s; (void)coords; (void)ddx; (void)ddy; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture3d_sample_level(cw_texture3d t, cw_sampler s, cw_f32_3 coords, float level) { (void)t; (void)s; (void)coords; (void)level; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture3d_load(cw_texture3d t, cw_i32_3 coords, int level) { (void)t; (void)coords; (void)level; cw_f32_4 r = {0}; return r; }
static inline cw_u32_3 cw_texture3d_dimensions(cw_texture3d t) { (void)t; cw_u32_3 r = {0}; return r; }
static inline cw_u32_3 cw_texture3d_dimensions_level(cw_texture3d t, int level) { (void)t; (void)level; cw_u32_3 r = {0}; return r; }
static inline unsigned cw_texture3d_num_levels(cw_texture3d t) { (void)t; return 0; }
static inline cw_f32_4 cw_texture_cube_sample(cw_texture_cube t, cw_sampler s, cw_f32_3 coords) { (void)t; (void)s; (void)coords; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture_cube_sample_bias(cw_texture_cube t, cw_sampler s, cw_f32_3 coords, float bias) { (void)t; (void)s; (void)coords; (void)bias; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture_cube_sample_grad(cw_texture_cube t, cw_sampler s, cw_f32_3 coords, cw_f32_3 ddx, cw_f32_3 ddy) { (void)t; (void)s; (void)coords; (void)ddx; (void)ddy; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture_cube_sample_level(cw_texture_cube t, cw_sampler s, cw_f32_3 coords, float level) { (void)t; (void)s; (void)coords; (void)level; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture_cube_gather(cw_texture_cube t, cw_sampler s, cw_f32_3 coords, int component) { (void)t; (void)s; (void)coords; (void)component; cw_f32_4 r = {0}; return r; }
static inline cw_u32_2 cw_texture_cube_dimensions(cw_texture_cube t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_texture_cube_dimensions_level(cw_texture_cube t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_texture_cube_num_levels(cw_texture_cube t) { (void)t; return 0; }
static inline cw_f32_4 cw_texture_cube_array_sample(cw_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer) { (void)t; (void)s; (void)coords; (void)layer; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture_cube_array_sample_bias(cw_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer, float bias) { (void)t; (void)s; (void)coords; (void)layer; (void)bias; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture_cube_array_sample_grad(cw_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer, cw_f32_3 ddx, cw_f32_3 ddy) { (void)t; (void)s; (void)coords; (void)layer; (void)ddx; (void)ddy; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture_cube_array_sample_level(cw_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer, float level) { (void)t; (void)s; (void)coords; (void)layer; (void)level; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_texture_cube_array_gather(cw_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer, int component) { (void)t; (void)s; (void)coords; (void)layer; (void)component; cw_f32_4 r = {0}; return r; }
static inline cw_u32_2 cw_texture_cube_array_dimensions(cw_texture_cube_array t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_texture_cube_array_dimensions_level(cw_texture_cube_array t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_texture_cube_array_num_levels(cw_texture_cube_array t) { (void)t; return 0; }
static inline unsigned cw_texture_cube_array_num_layers(cw_texture_cube_array t) { (void)t; return 0; }
static inline cw_f32_4 cw_texture2d_ms_load(cw_texture2d_ms t, cw_i32_2 coords, int sample) { (void)t; (void)coords; (void)sample; cw_f32_4 r = {0}; return r; }
static inline cw_u32_2 cw_texture2d_ms_dimensions(cw_texture2d_ms t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_texture2d_ms_num_samples(cw_texture2d_ms t) { (void)t; return 0; }
static inline cw_i32_4 cw_itexture1d_load(cw_itexture1d t, int coords, int level) { (void)t; (void)coords; (void)level; cw_i32_4 r = {0}; return r; }
static inline unsigned cw_itexture1d_dimensions(cw_itexture1d t) { (void)t; return 0; }
static inline unsigned cw_itexture1d_dimensions_level(cw_itexture1d t, int level) { (void)t; (void)level; return 0; }
static inline unsigned cw_itexture1d_num_levels(cw_itexture1d t) { (void)t; return 0; }
static inline cw_i32_4 cw_itexture2d_gather(cw_itexture2d t, cw_sampler s, cw_f32_2 coords, int component) { (void)t; (void)s; (void)coords; (void)component; cw_i32_4 r = {0}; return r; }
static inline cw_i32_4 cw_itexture2d_load(cw_itexture2d t, cw_i32_2 coords, int level) { (void)t; (void)coords; (void)level; cw_i32_4 r = {0}; return r; }
static inline cw_u32_2 cw_itexture2d_dimensions(cw_itexture2d t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_itexture2d_dimensions_level(cw_itexture2d t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_itexture2d_num_levels(cw_itexture2d t) { (void)t; return 0; }
static inline cw_i32_4 cw_itexture2d_array_gather(cw_itexture2d_array t, cw_sampler s, cw_f32_2 coords, int layer, int component) { (void)t; (void)s; (void)coords; (void)layer; (void)component; cw_i32_4 r = {0}; return r; }
static inline cw_i32_4 cw_itexture2d_array_load(cw_itexture2d_array t, cw_i32_2 coords, int layer, int level) { (void)t; (void)coords; (void)layer; (void)level; cw_i32_4 r = {0}; return r; }
static inline cw_u32_2 cw_itexture2d_array_dimensions(cw_itexture2d_array t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_itexture2d_array_dimensions_level(cw_itexture2d_array t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_itexture2d_array_num_levels(cw_itexture2d_array t) { (void)t; return 0; }
static inline unsigned cw_itexture2d_array_num_layers(cw_itexture2d_array t) { (void)t; return 0; }
static inline cw_i32_4 cw_itexture3d_load(cw_itexture3d t, cw_i32_3 coords, int level) { (void)t; (void)coords; (void)level; cw_i32_4 r = {0}; return r; }
static inline cw_u32_3 cw_itexture3d_dimensions(cw_itexture3d t) { (void)t; cw_u32_3 r = {0}; return r; }
static inline cw_u32_3 cw_itexture3d_dimensions_level(cw_itexture3d t, int level) { (void)t; (void)level; cw_u32_3 r = {0}; return r; }
static inline unsigned cw_itexture3d_num_levels(cw_itexture3d t) { (void)t; return 0; }
static inline cw_i32_4 cw_itexture_cube_gather(cw_itexture_cube t, cw_sampler s, cw_f32_3 coords, int component) { (void)t; (void)s; (void)coords; (void)component; cw_i32_4 r = {0}; return r; }
static inline cw_u32_2 cw_itexture_cube_dimensions(cw_itexture_cube t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_itexture_cube_dimensions_level(cw_itexture_cube t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_itexture_cube_num_levels(cw_itexture_cube t) { (void)t; return 0; }
static inline cw_i32_4 cw_itexture_cube_array_gather(cw_itexture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer, int component) { (void)t; (void)s; (void)coords; (void)layer; (void)component; cw_i32_4 r = {0}; return r; }
static inline cw_u32_2 cw_itexture_cube_array_dimensions(cw_itexture_cube_array t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_itexture_cube_array_dimensions_level(cw_itexture_cube_array t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_itexture_cube_array_num_levels(cw_itexture_cube_array t) { (void)t; return 0; }
static inline unsigned cw_itexture_cube_array_num_layers(cw_itexture_cube_array t) { (void)t; return 0; }
static inline cw_i32_4 cw_itexture2d_ms_load(cw_itexture2d_ms t, cw_i32_2 coords, int sample) { (void)t; (void)coords; (void)sample; cw_i32_4 r = {0}; return r; }
static inline cw_u32_2 cw_itexture2d_ms_dimensions(cw_itexture2d_ms t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_itexture2d_ms_num_samples(cw_itexture2d_ms t) { (void)t; return 0; }
static inline cw_u32_4 cw_utexture1d_load(cw_utexture1d t, int coords, int level) { (void)t; (void)coords; (void)level; cw_u32_4 r = {0}; return r; }
static inline unsigned cw_utexture1d_dimensions(cw_utexture1d t) { (void)t; return 0; }
static inline unsigned cw_utexture1d_dimensions_level(cw_utexture1d t, int level) { (void)t; (void)level; return 0; }
static inline unsigned cw_utexture1d_num_levels(cw_utexture1d t) { (void)t; return 0; }
static inline cw_u32_4 cw_utexture2d_gather(cw_utexture2d t, cw_sampler s, cw_f32_2 coords, int component) { (void)t; (void)s; (void)coords; (void)component; cw_u32_4 r = {0}; return r; }
static inline cw_u32_4 cw_utexture2d_load(cw_utexture2d t, cw_i32_2 coords, int level) { (void)t; (void)coords; (void)level; cw_u32_4 r = {0}; return r; }
static inline cw_u32_2 cw_utexture2d_dimensions(cw_utexture2d t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_utexture2d_dimensions_level(cw_utexture2d t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_utexture2d_num_levels(cw_utexture2d t) { (void)t; return 0; }
static inline cw_u32_4 cw_utexture2d_array_gather(cw_utexture2d_array t, cw_sampler s, cw_f32_2 coords, int layer, int component) { (void)t; (void)s; (void)coords; (void)layer; (void)component; cw_u32_4 r = {0}; return r; }
static inline cw_u32_4 cw_utexture2d_array_load(cw_utexture2d_array t, cw_i32_2 coords, int layer, int level) { (void)t; (void)coords; (void)layer; (void)level; cw_u32_4 r = {0}; return r; }
static inline cw_u32_2 cw_utexture2d_array_dimensions(cw_utexture2d_array t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_utexture2d_array_dimensions_level(cw_utexture2d_array t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_utexture2d_array_num_levels(cw_utexture2d_array t) { (void)t; return 0; }
static inline unsigned cw_utexture2d_array_num_layers(cw_utexture2d_array t) { (void)t; return 0; }
static inline cw_u32_4 cw_utexture3d_load(cw_utexture3d t, cw_i32_3 coords, int level) { (void)t; (void)coords; (void)level; cw_u32_4 r = {0}; return r; }
static inline cw_u32_3 cw_utexture3d_dimensions(cw_utexture3d t) { (void)t; cw_u32_3 r = {0}; return r; }
static inline cw_u32_3 cw_utexture3d_dimensions_level(cw_utexture3d t, int level) { (void)t; (void)level; cw_u32_3 r = {0}; return r; }
static inline unsigned cw_utexture3d_num_levels(cw_utexture3d t) { (void)t; return 0; }
static inline cw_u32_4 cw_utexture_cube_gather(cw_utexture_cube t, cw_sampler s, cw_f32_3 coords, int component) { (void)t; (void)s; (void)coords; (void)component; cw_u32_4 r = {0}; return r; }
static inline cw_u32_2 cw_utexture_cube_dimensions(cw_utexture_cube t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_utexture_cube_dimensions_level(cw_utexture_cube t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_utexture_cube_num_levels(cw_utexture_cube t) { (void)t; return 0; }
static inline cw_u32_4 cw_utexture_cube_array_gather(cw_utexture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer, int component) { (void)t; (void)s; (void)coords; (void)layer; (void)component; cw_u32_4 r = {0}; return r; }
static inline cw_u32_2 cw_utexture_cube_array_dimensions(cw_utexture_cube_array t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_utexture_cube_array_dimensions_level(cw_utexture_cube_array t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_utexture_cube_array_num_levels(cw_utexture_cube_array t) { (void)t; return 0; }
static inline unsigned cw_utexture_cube_array_num_layers(cw_utexture_cube_array t) { (void)t; return 0; }
static inline cw_u32_4 cw_utexture2d_ms_load(cw_utexture2d_ms t, cw_i32_2 coords, int sample) { (void)t; (void)coords; (void)sample; cw_u32_4 r = {0}; return r; }
static inline cw_u32_2 cw_utexture2d_ms_dimensions(cw_utexture2d_ms t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_utexture2d_ms_num_samples(cw_utexture2d_ms t) { (void)t; return 0; }
static inline float cw_depth_texture2d_sample(cw_depth_texture2d t, cw_sampler s, cw_f32_2 coords) { (void)t; (void)s; (void)coords; return 0; }
static inline float cw_depth_texture2d_sample_level(cw_depth_texture2d t, cw_sampler s, cw_f32_2 coords, int level) { (void)t; (void)s; (void)coords; (void)level; return 0; }
static inline float cw_depth_texture2d_sample_compare(cw_depth_texture2d t, cw_sampler_comparison s, cw_f32_2 coords, float ref) { (void)t; (void)s; (void)coords; (void)ref; return 0; }
static inline float cw_depth_texture2d_sample_compare_level(cw_depth_texture2d t, cw_sampler_comparison s, cw_f32_2 coords, float ref) { (void)t; (void)s; (void)coords; (void)ref; return 0; }
static inline cw_f32_4 cw_depth_texture2d_gather(cw_depth_texture2d t, cw_sampler s, cw_f32_2 coords) { (void)t; (void)s; (void)coords; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_depth_texture2d_gather_compare(cw_depth_texture2d t, cw_sampler_comparison s, cw_f32_2 coords, float ref) { (void)t; (void)s; (void)coords; (void)ref; cw_f32_4 r = {0}; return r; }
static inline float cw_depth_texture2d_load(cw_depth_texture2d t, cw_i32_2 coords, int level) { (void)t; (void)coords; (void)level; return 0; }
static inline cw_u32_2 cw_depth_texture2d_dimensions(cw_depth_texture2d t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_depth_texture2d_dimensions_level(cw_depth_texture2d t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_depth_texture2d_num_levels(cw_depth_texture2d t) { (void)t; return 0; }
static inline float cw_depth_texture2d_array_sample(cw_depth_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer) { (void)t; (void)s; (void)coords; (void)layer; return 0; }
static inline float cw_depth_texture2d_array_sample_level(cw_depth_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer, int level) { (void)t; (void)s; (void)coords; (void)layer; (void)level; return 0; }
static inline float cw_depth_texture2d_array_sample_compare(cw_depth_texture2d_array t, cw_sampler_comparison s, cw_f32_2 coords, int layer, float ref) { (void)t; (void)s; (void)coords; (void)layer; (void)ref; return 0; }
static inline float cw_depth_texture2d_array_sample_compare_level(cw_depth_texture2d_array t, cw_sampler_comparison s, cw_f32_2 coords, int layer, float ref) { (void)t; (void)s; (void)coords; (void)layer; (void)ref; return 0; }
static inline cw_f32_4 cw_depth_texture2d_array_gather(cw_depth_texture2d_array t, cw_sampler s, cw_f32_2 coords, int layer) { (void)t; (void)s; (void)coords; (void)layer; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_depth_texture2d_array_gather_compare(cw_depth_texture2d_array t, cw_sampler_comparison s, cw_f32_2 coords, int layer, float ref) { (void)t; (void)s; (void)coords; (void)layer; (void)ref; cw_f32_4 r = {0}; return r; }
static inline float cw_depth_texture2d_array_load(cw_depth_texture2d_array t, cw_i32_2 coords, int layer, int level) { (void)t; (void)coords; (void)layer; (void)level; return 0; }
static inline cw_u32_2 cw_depth_texture2d_array_dimensions(cw_depth_texture2d_array t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_depth_texture2d_array_dimensions_level(cw_depth_texture2d_array t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_depth_texture2d_array_num_levels(cw_depth_texture2d_array t) { (void)t; return 0; }
static inline unsigned cw_depth_texture2d_array_num_layers(cw_depth_texture2d_array t) { (void)t; return 0; }
static inline float cw_depth_texture_cube_sample(cw_depth_texture_cube t, cw_sampler s, cw_f32_3 coords) { (void)t; (void)s; (void)coords; return 0; }
static inline float cw_depth_texture_cube_sample_level(cw_depth_texture_cube t, cw_sampler s, cw_f32_3 coords, int level) { (void)t; (void)s; (void)coords; (void)level; return 0; }
static inline float cw_depth_texture_cube_sample_compare(cw_depth_texture_cube t, cw_sampler_comparison s, cw_f32_3 coords, float ref) { (void)t; (void)s; (void)coords; (void)ref; return 0; }
static inline float cw_depth_texture_cube_sample_compare_level(cw_depth_texture_cube t, cw_sampler_comparison s, cw_f32_3 coords, float ref) { (void)t; (void)s; (void)coords; (void)ref; return 0; }
static inline cw_f32_4 cw_depth_texture_cube_gather(cw_depth_texture_cube t, cw_sampler s, cw_f32_3 coords) { (void)t; (void)s; (void)coords; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_depth_texture_cube_gather_compare(cw_depth_texture_cube t, cw_sampler_comparison s, cw_f32_3 coords, float ref) { (void)t; (void)s; (void)coords; (void)ref; cw_f32_4 r = {0}; return r; }
static inline cw_u32_2 cw_depth_texture_cube_dimensions(cw_depth_texture_cube t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_depth_texture_cube_dimensions_level(cw_depth_texture_cube t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_depth_texture_cube_num_levels(cw_depth_texture_cube t) { (void)t; return 0; }
static inline float cw_depth_texture_cube_array_sample(cw_depth_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer) { (void)t; (void)s; (void)coords; (void)layer; return 0; }
static inline float cw_depth_texture_cube_array_sample_level(cw_depth_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer, int level) { (void)t; (void)s; (void)coords; (void)layer; (void)level; return 0; }
static inline float cw_depth_texture_cube_array_sample_compare(cw_depth_texture_cube_array t, cw_sampler_comparison s, cw_f32_3 coords, int layer, float ref) { (void)t; (void)s; (void)coords; (void)layer; (void)ref; return 0; }
static inline float cw_depth_texture_cube_array_sample_compare_level(cw_depth_texture_cube_array t, cw_sampler_comparison s, cw_f32_3 coords, int layer, float ref) { (void)t; (void)s; (void)coords; (void)layer; (void)ref; return 0; }
static inline cw_f32_4 cw_depth_texture_cube_array_gather(cw_depth_texture_cube_array t, cw_sampler s, cw_f32_3 coords, int layer) { (void)t; (void)s; (void)coords; (void)layer; cw_f32_4 r = {0}; return r; }
static inline cw_f32_4 cw_depth_texture_cube_array_gather_compare(cw_depth_texture_cube_array t, cw_sampler_comparison s, cw_f32_3 coords, int layer, float ref) { (void)t; (void)s; (void)coords; (void)layer; (void)ref; cw_f32_4 r = {0}; return r; }
static inline cw_u32_2 cw_depth_texture_cube_array_dimensions(cw_depth_texture_cube_array t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_2 cw_depth_texture_cube_array_dimensions_level(cw_depth_texture_cube_array t, int level) { (void)t; (void)level; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_depth_texture_cube_array_num_levels(cw_depth_texture_cube_array t) { (void)t; return 0; }
static inline unsigned cw_depth_texture_cube_array_num_layers(cw_depth_texture_cube_array t) { (void)t; return 0; }
static inline float cw_depth_texture2d_ms_load(cw_depth_texture2d_ms t, cw_i32_2 coords, int sample) { (void)t; (void)coords; (void)sample; return 0; }
static inline cw_u32_2 cw_depth_texture2d_ms_dimensions(cw_depth_texture2d_ms t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_depth_texture2d_ms_num_samples(cw_depth_texture2d_ms t) { (void)t; return 0; }
static inline cw_f32_4 cw_storage_texture1d_load(cw_storage_texture1d t, int coords) { (void)t; (void)coords; cw_f32_4 r = {0}; return r; }
static inline void cw_storage_texture1d_store(cw_storage_texture1d t, int coords, cw_f32_4 value) { (void)t; (void)coords; (void)value; }
static inline unsigned cw_storage_texture1d_dimensions(cw_storage_texture1d t) { (void)t; return 0; }
static inline cw_f32_4 cw_storage_texture2d_load(cw_storage_texture2d t, cw_i32_2 coords) { (void)t; (void)coords; cw_f32_4 r = {0}; return r; }
static inline void cw_storage_texture2d_store(cw_storage_texture2d t, cw_i32_2 coords, cw_f32_4 value) { (void)t; (void)coords; (void)value; }
static inline cw_u32_2 cw_storage_texture2d_dimensions(cw_storage_texture2d t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_f32_4 cw_storage_texture2d_array_load(cw_storage_texture2d_array t, cw_i32_2 coords, int layer) { (void)t; (void)coords; (void)layer; cw_f32_4 r = {0}; return r; }
static inline void cw_storage_texture2d_array_store(cw_storage_texture2d_array t, cw_i32_2 coords, int layer, cw_f32_4 value) { (void)t; (void)coords; (void)layer; (void)value; }
static inline cw_u32_2 cw_storage_texture2d_array_dimensions(cw_storage_texture2d_array t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_storage_texture2d_array_num_layers(cw_storage_texture2d_array t) { (void)t; return 0; }
static inline cw_f32_4 cw_storage_texture3d_load(cw_storage_texture3d t, cw_i32_3 coords) { (void)t; (void)coords; cw_f32_4 r = {0}; return r; }
static inline void cw_storage_texture3d_store(cw_storage_texture3d t, cw_i32_3 coords, cw_f32_4 value) { (void)t; (void)coords; (void)value; }
static inline cw_u32_3 cw_storage_texture3d_dimensions(cw_storage_texture3d t) { (void)t; cw_u32_3 r = {0}; return r; }
static inline cw_i32_4 cw_istorage_texture1d_load(cw_istorage_texture1d t, int coords) { (void)t; (void)coords; cw_i32_4 r = {0}; return r; }
static inline void cw_istorage_texture1d_store(cw_istorage_texture1d t, int coords, cw_i32_4 value) { (void)t; (void)coords; (void)value; }
static inline unsigned cw_istorage_texture1d_dimensions(cw_istorage_texture1d t) { (void)t; return 0; }
static inline cw_i32_4 cw_istorage_texture2d_load(cw_istorage_texture2d t, cw_i32_2 coords) { (void)t; (void)coords; cw_i32_4 r = {0}; return r; }
static inline void cw_istorage_texture2d_store(cw_istorage_texture2d t, cw_i32_2 coords, cw_i32_4 value) { (void)t; (void)coords; (void)value; }
static inline cw_u32_2 cw_istorage_texture2d_dimensions(cw_istorage_texture2d t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_i32_4 cw_istorage_texture2d_array_load(cw_istorage_texture2d_array t, cw_i32_2 coords, int layer) { (void)t; (void)coords; (void)layer; cw_i32_4 r = {0}; return r; }
static inline void cw_istorage_texture2d_array_store(cw_istorage_texture2d_array t, cw_i32_2 coords, int layer, cw_i32_4 value) { (void)t; (void)coords; (void)layer; (void)value; }
static inline cw_u32_2 cw_istorage_texture2d_array_dimensions(cw_istorage_texture2d_array t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_istorage_texture2d_array_num_layers(cw_istorage_texture2d_array t) { (void)t; return 0; }
static inline cw_i32_4 cw_istorage_texture3d_load(cw_istorage_texture3d t, cw_i32_3 coords) { (void)t; (void)coords; cw_i32_4 r = {0}; return r; }
static inline void cw_istorage_texture3d_store(cw_istorage_texture3d t, cw_i32_3 coords, cw_i32_4 value) { (void)t; (void)coords; (void)value; }
static inline cw_u32_3 cw_istorage_texture3d_dimensions(cw_istorage_texture3d t) { (void)t; cw_u32_3 r = {0}; return r; }
static inline cw_u32_4 cw_ustorage_texture1d_load(cw_ustorage_texture1d t, int coords) { (void)t; (void)coords; cw_u32_4 r = {0}; return r; }
static inline void cw_ustorage_texture1d_store(cw_ustorage_texture1d t, int coords, cw_u32_4 value) { (void)t; (void)coords; (void)value; }
static inline unsigned cw_ustorage_texture1d_dimensions(cw_ustorage_texture1d t) { (void)t; return 0; }
static inline cw_u32_4 cw_ustorage_texture2d_load(cw_ustorage_texture2d t, cw_i32_2 coords) { (void)t; (void)coords; cw_u32_4 r = {0}; return r; }
static inline void cw_ustorage_texture2d_store(cw_ustorage_texture2d t, cw_i32_2 coords, cw_u32_4 value) { (void)t; (void)coords; (void)value; }
static inline cw_u32_2 cw_ustorage_texture2d_dimensions(cw_ustorage_texture2d t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline cw_u32_4 cw_ustorage_texture2d_array_load(cw_ustorage_texture2d_array t, cw_i32_2 coords, int layer) { (void)t; (void)coords; (void)layer; cw_u32_4 r = {0}; return r; }
static inline void cw_ustorage_texture2d_array_store(cw_ustorage_texture2d_array t, cw_i32_2 coords, int layer, cw_u32_4 value) { (void)t; (void)coords; (void)layer; (void)value; }
static inline cw_u32_2 cw_ustorage_texture2d_array_dimensions(cw_ustorage_texture2d_array t) { (void)t; cw_u32_2 r = {0}; return r; }
static inline unsigned cw_ustorage_texture2d_array_num_layers(cw_ustorage_texture2d_array t) { (void)t; return 0; }
static inline cw_u32_4 cw_ustorage_texture3d_load(cw_ustorage_texture3d t, cw_i32_3 coords) { (void)t; (void)coords; cw_u32_4 r = {0}; return r; }
static inline void cw_ustorage_texture3d_store(cw_ustorage_texture3d t, cw_i32_3 coords, cw_u32_4 value) { (void)t; (void)coords; (void)value; }
static inline cw_u32_3 cw_ustorage_texture3d_dimensions(cw_ustorage_texture3d t) { (void)t; cw_u32_3 r = {0}; return r; }
static inline float cw_f32_dpdx(float v) { (void)v; return 0; }
static inline cw_f32_2 cw_f32_2_dpdx(cw_f32_2 v) { (void)v; cw_f32_2 r = {0}; return r; }
static inline cw_f32_3 cw_f32_3_dpdx(cw_f32_3 v) { (void)v; cw_f32_3 r = {0}; return r; }
static inline cw_f32_4 cw_f32_4_dpdx(cw_f32_4 v) { (void)v; cw_f32_4 r = {0}; return r; }
static inline float cw_f32_dpdy(float v) { (void)v; return 0; }
static inline cw_f32_2 cw_f32_2_dpdy(cw_f32_2 v) { (void)v; cw_f32_2 r = {0}; return r; }
static inline cw_f32_3 cw_f32_3_dpdy(cw_f32_3 v) { (void)v; cw_f32_3 r = {0}; return r; }
static inline cw_f32_4 cw_f32_4_dpdy(cw_f32_4 v) { (void)v; cw_f32_4 r = {0}; return r; }
static inline float cw_f32_fwidth(float v) { (void)v; return 0; }
static inline cw_f32_2 cw_f32_2_fwidth(cw_f32_2 v) { (void)v; cw_f32_2 r = {0}; return r; }
static inline cw_f32_3 cw_f32_3_fwidth(cw_f32_3 v) { (void)v; cw_f32_3 r = {0}; return r; }
static inline cw_f32_4 cw_f32_4_fwidth(cw_f32_4 v) { (void)v; cw_f32_4 r = {0}; return r; }
static inline float cw_f32_dpdx_coarse(float v) { (void)v; return 0; }
static inline cw_f32_2 cw_f32_2_dpdx_coarse(cw_f32_2 v) { (void)v; cw_f32_2 r = {0}; return r; }
static inline cw_f32_3 cw_f32_3_dpdx_coarse(cw_f32_3 v) { (void)v; cw_f32_3 r = {0}; return r; }
static inline cw_f32_4 cw_f32_4_dpdx_coarse(cw_f32_4 v) { (void)v; cw_f32_4 r = {0}; return r; }
static inline float cw_f32_dpdy_coarse(float v) { (void)v; return 0; }
static inline cw_f32_2 cw_f32_2_dpdy_coarse(cw_f32_2 v) { (void)v; cw_f32_2 r = {0}; return r; }
static inline cw_f32_3 cw_f32_3_dpdy_coarse(cw_f32_3 v) { (void)v; cw_f32_3 r = {0}; return r; }
static inline cw_f32_4 cw_f32_4_dpdy_coarse(cw_f32_4 v) { (void)v; cw_f32_4 r = {0}; return r; }
static inline float cw_f32_fwidth_coarse(float v) { (void)v; return 0; }
static inline cw_f32_2 cw_f32_2_fwidth_coarse(cw_f32_2 v) { (void)v; cw_f32_2 r = {0}; return r; }
static inline cw_f32_3 cw_f32_3_fwidth_coarse(cw_f32_3 v) { (void)v; cw_f32_3 r = {0}; return r; }
static inline cw_f32_4 cw_f32_4_fwidth_coarse(cw_f32_4 v) { (void)v; cw_f32_4 r = {0}; return r; }
static inline float cw_f32_dpdx_fine(float v) { (void)v; return 0; }
static inline cw_f32_2 cw_f32_2_dpdx_fine(cw_f32_2 v) { (void)v; cw_f32_2 r = {0}; return r; }
static inline cw_f32_3 cw_f32_3_dpdx_fine(cw_f32_3 v) { (void)v; cw_f32_3 r = {0}; return r; }
static inline cw_f32_4 cw_f32_4_dpdx_fine(cw_f32_4 v) { (void)v; cw_f32_4 r = {0}; return r; }
static inline float cw_f32_dpdy_fine(float v) { (void)v; return 0; }
static inline cw_f32_2 cw_f32_2_dpdy_fine(cw_f32_2 v) { (void)v; cw_f32_2 r = {0}; return r; }
static inline cw_f32_3 cw_f32_3_dpdy_fine(cw_f32_3 v) { (void)v; cw_f32_3 r = {0}; return r; }
static inline cw_f32_4 cw_f32_4_dpdy_fine(cw_f32_4 v) { (void)v; cw_f32_4 r = {0}; return r; }
static inline float cw_f32_fwidth_fine(float v) { (void)v; return 0; }
static inline cw_f32_2 cw_f32_2_fwidth_fine(cw_f32_2 v) { (void)v; cw_f32_2 r = {0}; return r; }
static inline cw_f32_3 cw_f32_3_fwidth_fine(cw_f32_3 v) { (void)v; cw_f32_3 r = {0}; return r; }
static inline cw_f32_4 cw_f32_4_fwidth_fine(cw_f32_4 v) { (void)v; cw_f32_4 r = {0}; return r; }
#endif

#define CW__DERIV(op, v) _Generic((v), float: cw_f32_##op, cw_f32_2: cw_f32_2_##op, \
                                    cw_f32_3: cw_f32_3_##op, cw_f32_4: cw_f32_4_##op)(v)
#define cw_dpdx(v) CW__DERIV(dpdx, v)
#define cw_dpdy(v) CW__DERIV(dpdy, v)
#define cw_fwidth(v) CW__DERIV(fwidth, v)
#define cw_dpdx_coarse(v) CW__DERIV(dpdx_coarse, v)
#define cw_dpdy_coarse(v) CW__DERIV(dpdy_coarse, v)
#define cw_fwidth_coarse(v) CW__DERIV(fwidth_coarse, v)
#define cw_dpdx_fine(v) CW__DERIV(dpdx_fine, v)
#define cw_dpdy_fine(v) CW__DERIV(dpdy_fine, v)
#define cw_fwidth_fine(v) CW__DERIV(fwidth_fine, v)

#ifdef __CW_DEVICE__
CW__INTRINSIC("discard") void cw_discard(void);
#else
static inline void cw_discard(void) {}
#endif

/* ------------------------------------------------------------- packed formats */
typedef struct cw_unorm8x4 { unsigned bits; } cw_unorm8x4;
typedef struct cw_snorm8x4 { unsigned bits; } cw_snorm8x4;
typedef struct cw_unorm16x2 { unsigned bits; } cw_unorm16x2;
typedef struct cw_snorm16x2 { unsigned bits; } cw_snorm16x2;
typedef struct cw_unorm16x4 { _Alignas(8) unsigned bits[2]; } cw_unorm16x4;
typedef struct cw_snorm16x4 { _Alignas(8) unsigned bits[2]; } cw_snorm16x4;
typedef struct cw_unorm10_10_10_2 { unsigned bits; } cw_unorm10_10_10_2;
#ifdef __CW_DEVICE__
CW__INTRINSIC("unpack4x8unorm($0)") cw_f32_4 cw_unorm8x4_unpack(cw_unorm8x4 p);
CW__INTRINSIC("pack4x8unorm($0)") cw_unorm8x4 cw_unorm8x4_pack(cw_f32_4 v);
CW__INTRINSIC("unpack4x8snorm($0)") cw_f32_4 cw_snorm8x4_unpack(cw_snorm8x4 p);
CW__INTRINSIC("pack4x8snorm($0)") cw_snorm8x4 cw_snorm8x4_pack(cw_f32_4 v);
CW__INTRINSIC("unpack2x16unorm($0)") cw_f32_2 cw_unorm16x2_unpack(cw_unorm16x2 p);
CW__INTRINSIC("pack2x16unorm($0)") cw_unorm16x2 cw_unorm16x2_pack(cw_f32_2 v);
CW__INTRINSIC("unpack2x16snorm($0)") cw_f32_2 cw_snorm16x2_unpack(cw_snorm16x2 p);
CW__INTRINSIC("pack2x16snorm($0)") cw_snorm16x2 cw_snorm16x2_pack(cw_f32_2 v);
CW__INTRINSIC("vec4<f32>(unpack2x16unorm($0.x), unpack2x16unorm($0.y))") cw_f32_4 cw_unorm16x4_unpack(cw_unorm16x4 p);
CW__INTRINSIC("vec2<u32>(pack2x16unorm($0.xy), pack2x16unorm($0.zw))") cw_unorm16x4 cw_unorm16x4_pack(cw_f32_4 v);
CW__INTRINSIC("vec4<f32>(unpack2x16snorm($0.x), unpack2x16snorm($0.y))") cw_f32_4 cw_snorm16x4_unpack(cw_snorm16x4 p);
CW__INTRINSIC("vec2<u32>(pack2x16snorm($0.xy), pack2x16snorm($0.zw))") cw_snorm16x4 cw_snorm16x4_pack(cw_f32_4 v);
CW__INTRINSIC("(vec4<f32>(vec4<u32>($0 & 1023u, ($0 >> 10u) & 1023u, ($0 >> 20u) & 1023u, $0 >> 30u)) / vec4<f32>(1023.0f, 1023.0f, 1023.0f, 3.0f))") cw_f32_4 cw_unorm10_10_10_2_unpack(cw_unorm10_10_10_2 p);
CW__INTRINSIC("dot(vec4<u32>(round(clamp($0, vec4<f32>(0.0f), vec4<f32>(1.0f)) * vec4<f32>(1023.0f, 1023.0f, 1023.0f, 3.0f))), vec4<u32>(1u, 1024u, 1048576u, 1073741824u))") cw_unorm10_10_10_2 cw_unorm10_10_10_2_pack(cw_f32_4 v);
#else
static inline float cw__clampf(float x, float lo, float hi) { return x < lo ? lo : x > hi ? hi : x; }
/* WGSL pack rounding: floor(0.5 + x) after scaling. */
static inline unsigned cw__packn(float x, float lo, float scale, unsigned mask) {
  float y = cw__clampf(x, lo, 1.0f) * scale;
  return (unsigned)(int)floorf(0.5f + y) & mask;
}
static inline float cw__unpacks(unsigned bits, unsigned width, float scale) {
  int v = (int)(bits << (32 - width)) >> (32 - width);
  float f = (float)v / scale;
  return f < -1.0f ? -1.0f : f;
}
static inline cw_f32_4 cw_unorm8x4_unpack(cw_unorm8x4 p) { cw_f32_4 r = {(float)((p.bits >> 0) & 0xffu) / 255.0f, (float)((p.bits >> 8) & 0xffu) / 255.0f, (float)((p.bits >> 16) & 0xffu) / 255.0f, (float)((p.bits >> 24) & 0xffu) / 255.0f}; return r; }
static inline cw_unorm8x4 cw_unorm8x4_pack(cw_f32_4 v) { cw_unorm8x4 r = {(cw__packn(v.x, 0.0f, 255.0f, 0xffu) << 0) | (cw__packn(v.y, 0.0f, 255.0f, 0xffu) << 8) | (cw__packn(v.z, 0.0f, 255.0f, 0xffu) << 16) | (cw__packn(v.w, 0.0f, 255.0f, 0xffu) << 24)}; return r; }
static inline cw_f32_4 cw_snorm8x4_unpack(cw_snorm8x4 p) { cw_f32_4 r = {cw__unpacks(p.bits >> 0, 8, 127.0f), cw__unpacks(p.bits >> 8, 8, 127.0f), cw__unpacks(p.bits >> 16, 8, 127.0f), cw__unpacks(p.bits >> 24, 8, 127.0f)}; return r; }
static inline cw_snorm8x4 cw_snorm8x4_pack(cw_f32_4 v) { cw_snorm8x4 r = {(cw__packn(v.x, -1.0f, 127.0f, 0xffu) << 0) | (cw__packn(v.y, -1.0f, 127.0f, 0xffu) << 8) | (cw__packn(v.z, -1.0f, 127.0f, 0xffu) << 16) | (cw__packn(v.w, -1.0f, 127.0f, 0xffu) << 24)}; return r; }
static inline cw_f32_2 cw_unorm16x2_unpack(cw_unorm16x2 p) { cw_f32_2 r = {(float)((p.bits >> 0) & 0xffffu) / 65535.0f, (float)((p.bits >> 16) & 0xffffu) / 65535.0f}; return r; }
static inline cw_unorm16x2 cw_unorm16x2_pack(cw_f32_2 v) { cw_unorm16x2 r = {(cw__packn(v.x, 0.0f, 65535.0f, 0xffffu) << 0) | (cw__packn(v.y, 0.0f, 65535.0f, 0xffffu) << 16)}; return r; }
static inline cw_f32_2 cw_snorm16x2_unpack(cw_snorm16x2 p) { cw_f32_2 r = {cw__unpacks(p.bits >> 0, 16, 32767.0f), cw__unpacks(p.bits >> 16, 16, 32767.0f)}; return r; }
static inline cw_snorm16x2 cw_snorm16x2_pack(cw_f32_2 v) { cw_snorm16x2 r = {(cw__packn(v.x, -1.0f, 32767.0f, 0xffffu) << 0) | (cw__packn(v.y, -1.0f, 32767.0f, 0xffffu) << 16)}; return r; }
static inline cw_f32_4 cw_unorm16x4_unpack(cw_unorm16x4 p) { cw_f32_4 r = {(float)((p.bits[0] >> 0) & 0xffffu) / 65535.0f, (float)((p.bits[0] >> 16) & 0xffffu) / 65535.0f, (float)((p.bits[1] >> 0) & 0xffffu) / 65535.0f, (float)((p.bits[1] >> 16) & 0xffffu) / 65535.0f}; return r; }
static inline cw_unorm16x4 cw_unorm16x4_pack(cw_f32_4 v) { cw_unorm16x4 r = {{(cw__packn(v.x, 0.0f, 65535.0f, 0xffffu) | (cw__packn(v.y, 0.0f, 65535.0f, 0xffffu) << 16)), (cw__packn(v.z, 0.0f, 65535.0f, 0xffffu) | (cw__packn(v.w, 0.0f, 65535.0f, 0xffffu) << 16))}}; return r; }
static inline cw_f32_4 cw_snorm16x4_unpack(cw_snorm16x4 p) { cw_f32_4 r = {cw__unpacks(p.bits[0] >> 0, 16, 32767.0f), cw__unpacks(p.bits[0] >> 16, 16, 32767.0f), cw__unpacks(p.bits[1] >> 0, 16, 32767.0f), cw__unpacks(p.bits[1] >> 16, 16, 32767.0f)}; return r; }
static inline cw_snorm16x4 cw_snorm16x4_pack(cw_f32_4 v) { cw_snorm16x4 r = {{(cw__packn(v.x, -1.0f, 32767.0f, 0xffffu) | (cw__packn(v.y, -1.0f, 32767.0f, 0xffffu) << 16)), (cw__packn(v.z, -1.0f, 32767.0f, 0xffffu) | (cw__packn(v.w, -1.0f, 32767.0f, 0xffffu) << 16))}}; return r; }
static inline cw_f32_4 cw_unorm10_10_10_2_unpack(cw_unorm10_10_10_2 p) { cw_f32_4 r = {(float)(p.bits & 1023u) / 1023.0f, (float)((p.bits >> 10) & 1023u) / 1023.0f, (float)((p.bits >> 20) & 1023u) / 1023.0f, (float)(p.bits >> 30) / 3.0f}; return r; }
static inline cw_unorm10_10_10_2 cw_unorm10_10_10_2_pack(cw_f32_4 v) { cw_unorm10_10_10_2 r = {cw__packn(v.x, 0.0f, 1023.0f, 1023u) | (cw__packn(v.y, 0.0f, 1023.0f, 1023u) << 10) | (cw__packn(v.z, 0.0f, 1023.0f, 1023u) << 20) | (cw__packn(v.w, 0.0f, 3.0f, 3u) << 30)}; return r; }
#endif

/* ------------------------------------------------------------- vertex fields */
/* Storage types of the vertex formats, for cw_vertex_field(fmt): each a
 * struct holding v (an array for vector formats), laid out as the format. */
typedef struct cw_vertex_uint8 { unsigned char v; } cw_vertex_uint8;
typedef struct cw_vertex_uint8x2 { _Alignas(2) unsigned char v[2]; } cw_vertex_uint8x2;
typedef struct cw_vertex_uint8x4 { _Alignas(4) unsigned char v[4]; } cw_vertex_uint8x4;
typedef struct cw_vertex_sint8 { signed char v; } cw_vertex_sint8;
typedef struct cw_vertex_sint8x2 { _Alignas(2) signed char v[2]; } cw_vertex_sint8x2;
typedef struct cw_vertex_sint8x4 { _Alignas(4) signed char v[4]; } cw_vertex_sint8x4;
typedef struct cw_vertex_unorm8 { unsigned char v; } cw_vertex_unorm8;
typedef struct cw_vertex_unorm8x2 { _Alignas(2) unsigned char v[2]; } cw_vertex_unorm8x2;
typedef struct cw_vertex_unorm8x4 { _Alignas(4) unsigned char v[4]; } cw_vertex_unorm8x4;
typedef struct cw_vertex_snorm8 { signed char v; } cw_vertex_snorm8;
typedef struct cw_vertex_snorm8x2 { _Alignas(2) signed char v[2]; } cw_vertex_snorm8x2;
typedef struct cw_vertex_snorm8x4 { _Alignas(4) signed char v[4]; } cw_vertex_snorm8x4;
typedef struct cw_vertex_uint16 { unsigned short v; } cw_vertex_uint16;
typedef struct cw_vertex_uint16x2 { _Alignas(4) unsigned short v[2]; } cw_vertex_uint16x2;
typedef struct cw_vertex_uint16x4 { _Alignas(4) unsigned short v[4]; } cw_vertex_uint16x4;
typedef struct cw_vertex_sint16 { short v; } cw_vertex_sint16;
typedef struct cw_vertex_sint16x2 { _Alignas(4) short v[2]; } cw_vertex_sint16x2;
typedef struct cw_vertex_sint16x4 { _Alignas(4) short v[4]; } cw_vertex_sint16x4;
typedef struct cw_vertex_unorm16 { unsigned short v; } cw_vertex_unorm16;
typedef struct cw_vertex_unorm16x2 { _Alignas(4) unsigned short v[2]; } cw_vertex_unorm16x2;
typedef struct cw_vertex_unorm16x4 { _Alignas(4) unsigned short v[4]; } cw_vertex_unorm16x4;
typedef struct cw_vertex_snorm16 { short v; } cw_vertex_snorm16;
typedef struct cw_vertex_snorm16x2 { _Alignas(4) short v[2]; } cw_vertex_snorm16x2;
typedef struct cw_vertex_snorm16x4 { _Alignas(4) short v[4]; } cw_vertex_snorm16x4;
typedef struct cw_vertex_float16 { cw_f16 v; } cw_vertex_float16;
typedef struct cw_vertex_float16x2 { _Alignas(4) cw_f16 v[2]; } cw_vertex_float16x2;
typedef struct cw_vertex_float16x4 { _Alignas(4) cw_f16 v[4]; } cw_vertex_float16x4;
typedef struct cw_vertex_float32 { float v; } cw_vertex_float32;
typedef struct cw_vertex_float32x2 { _Alignas(4) float v[2]; } cw_vertex_float32x2;
typedef struct cw_vertex_float32x3 { _Alignas(4) float v[3]; } cw_vertex_float32x3;
typedef struct cw_vertex_float32x4 { _Alignas(4) float v[4]; } cw_vertex_float32x4;
typedef struct cw_vertex_uint32 { unsigned v; } cw_vertex_uint32;
typedef struct cw_vertex_uint32x2 { _Alignas(4) unsigned v[2]; } cw_vertex_uint32x2;
typedef struct cw_vertex_uint32x3 { _Alignas(4) unsigned v[3]; } cw_vertex_uint32x3;
typedef struct cw_vertex_uint32x4 { _Alignas(4) unsigned v[4]; } cw_vertex_uint32x4;
typedef struct cw_vertex_sint32 { int v; } cw_vertex_sint32;
typedef struct cw_vertex_sint32x2 { _Alignas(4) int v[2]; } cw_vertex_sint32x2;
typedef struct cw_vertex_sint32x3 { _Alignas(4) int v[3]; } cw_vertex_sint32x3;
typedef struct cw_vertex_sint32x4 { _Alignas(4) int v[4]; } cw_vertex_sint32x4;
typedef struct cw_vertex_unorm10_10_10_2 { unsigned v; } cw_vertex_unorm10_10_10_2;
typedef struct cw_vertex_unorm8x4_bgra { _Alignas(4) unsigned char v[4]; } cw_vertex_unorm8x4_bgra;
typedef struct cw_vertex_snorm10_10_10_2 { unsigned v; } cw_vertex_snorm10_10_10_2;
#ifdef __CW_DEVICE__
#  define cw_vertex_field(fmt) __attribute__((cw_vertex_format(#fmt))) cw_vertex_##fmt
#else
#  define cw_vertex_field(fmt) cw_vertex_##fmt
#endif
/* cw_vertex_unpack(r.field): the value of a cw_vertex_field member,
 * converted as the GPU converts the format (in a shader, the attribute). */
#ifdef __CW_DEVICE__
CW__INTRINSIC("$0") unsigned cw_vertex_uint8_unpack(cw_vertex_uint8 x);
CW__INTRINSIC("$0") cw_u32_2 cw_vertex_uint8x2_unpack(cw_vertex_uint8x2 x);
CW__INTRINSIC("$0") cw_u32_4 cw_vertex_uint8x4_unpack(cw_vertex_uint8x4 x);
CW__INTRINSIC("$0") int cw_vertex_sint8_unpack(cw_vertex_sint8 x);
CW__INTRINSIC("$0") cw_i32_2 cw_vertex_sint8x2_unpack(cw_vertex_sint8x2 x);
CW__INTRINSIC("$0") cw_i32_4 cw_vertex_sint8x4_unpack(cw_vertex_sint8x4 x);
CW__INTRINSIC("$0") float cw_vertex_unorm8_unpack(cw_vertex_unorm8 x);
CW__INTRINSIC("$0") cw_f32_2 cw_vertex_unorm8x2_unpack(cw_vertex_unorm8x2 x);
CW__INTRINSIC("$0") cw_f32_4 cw_vertex_unorm8x4_unpack(cw_vertex_unorm8x4 x);
CW__INTRINSIC("$0") float cw_vertex_snorm8_unpack(cw_vertex_snorm8 x);
CW__INTRINSIC("$0") cw_f32_2 cw_vertex_snorm8x2_unpack(cw_vertex_snorm8x2 x);
CW__INTRINSIC("$0") cw_f32_4 cw_vertex_snorm8x4_unpack(cw_vertex_snorm8x4 x);
CW__INTRINSIC("$0") unsigned cw_vertex_uint16_unpack(cw_vertex_uint16 x);
CW__INTRINSIC("$0") cw_u32_2 cw_vertex_uint16x2_unpack(cw_vertex_uint16x2 x);
CW__INTRINSIC("$0") cw_u32_4 cw_vertex_uint16x4_unpack(cw_vertex_uint16x4 x);
CW__INTRINSIC("$0") int cw_vertex_sint16_unpack(cw_vertex_sint16 x);
CW__INTRINSIC("$0") cw_i32_2 cw_vertex_sint16x2_unpack(cw_vertex_sint16x2 x);
CW__INTRINSIC("$0") cw_i32_4 cw_vertex_sint16x4_unpack(cw_vertex_sint16x4 x);
CW__INTRINSIC("$0") float cw_vertex_unorm16_unpack(cw_vertex_unorm16 x);
CW__INTRINSIC("$0") cw_f32_2 cw_vertex_unorm16x2_unpack(cw_vertex_unorm16x2 x);
CW__INTRINSIC("$0") cw_f32_4 cw_vertex_unorm16x4_unpack(cw_vertex_unorm16x4 x);
CW__INTRINSIC("$0") float cw_vertex_snorm16_unpack(cw_vertex_snorm16 x);
CW__INTRINSIC("$0") cw_f32_2 cw_vertex_snorm16x2_unpack(cw_vertex_snorm16x2 x);
CW__INTRINSIC("$0") cw_f32_4 cw_vertex_snorm16x4_unpack(cw_vertex_snorm16x4 x);
CW__INTRINSIC("$0") float cw_vertex_float16_unpack(cw_vertex_float16 x);
CW__INTRINSIC("$0") cw_f32_2 cw_vertex_float16x2_unpack(cw_vertex_float16x2 x);
CW__INTRINSIC("$0") cw_f32_4 cw_vertex_float16x4_unpack(cw_vertex_float16x4 x);
CW__INTRINSIC("$0") float cw_vertex_float32_unpack(cw_vertex_float32 x);
CW__INTRINSIC("$0") cw_f32_2 cw_vertex_float32x2_unpack(cw_vertex_float32x2 x);
CW__INTRINSIC("$0") cw_f32_3 cw_vertex_float32x3_unpack(cw_vertex_float32x3 x);
CW__INTRINSIC("$0") cw_f32_4 cw_vertex_float32x4_unpack(cw_vertex_float32x4 x);
CW__INTRINSIC("$0") unsigned cw_vertex_uint32_unpack(cw_vertex_uint32 x);
CW__INTRINSIC("$0") cw_u32_2 cw_vertex_uint32x2_unpack(cw_vertex_uint32x2 x);
CW__INTRINSIC("$0") cw_u32_3 cw_vertex_uint32x3_unpack(cw_vertex_uint32x3 x);
CW__INTRINSIC("$0") cw_u32_4 cw_vertex_uint32x4_unpack(cw_vertex_uint32x4 x);
CW__INTRINSIC("$0") int cw_vertex_sint32_unpack(cw_vertex_sint32 x);
CW__INTRINSIC("$0") cw_i32_2 cw_vertex_sint32x2_unpack(cw_vertex_sint32x2 x);
CW__INTRINSIC("$0") cw_i32_3 cw_vertex_sint32x3_unpack(cw_vertex_sint32x3 x);
CW__INTRINSIC("$0") cw_i32_4 cw_vertex_sint32x4_unpack(cw_vertex_sint32x4 x);
CW__INTRINSIC("$0") cw_f32_4 cw_vertex_unorm10_10_10_2_unpack(cw_vertex_unorm10_10_10_2 x);
CW__INTRINSIC("$0") cw_f32_4 cw_vertex_unorm8x4_bgra_unpack(cw_vertex_unorm8x4_bgra x);
CW__INTRINSIC("$0") cw_f32_4 cw_vertex_snorm10_10_10_2_unpack(cw_vertex_snorm10_10_10_2 x);
#else
static inline unsigned cw_vertex_uint8_unpack(cw_vertex_uint8 x) { return (unsigned)x.v; }
static inline cw_u32_2 cw_vertex_uint8x2_unpack(cw_vertex_uint8x2 x) { cw_u32_2 r = {(unsigned)x.v[0], (unsigned)x.v[1]}; return r; }
static inline cw_u32_4 cw_vertex_uint8x4_unpack(cw_vertex_uint8x4 x) { cw_u32_4 r = {(unsigned)x.v[0], (unsigned)x.v[1], (unsigned)x.v[2], (unsigned)x.v[3]}; return r; }
static inline int cw_vertex_sint8_unpack(cw_vertex_sint8 x) { return (int)x.v; }
static inline cw_i32_2 cw_vertex_sint8x2_unpack(cw_vertex_sint8x2 x) { cw_i32_2 r = {(int)x.v[0], (int)x.v[1]}; return r; }
static inline cw_i32_4 cw_vertex_sint8x4_unpack(cw_vertex_sint8x4 x) { cw_i32_4 r = {(int)x.v[0], (int)x.v[1], (int)x.v[2], (int)x.v[3]}; return r; }
static inline float cw_vertex_unorm8_unpack(cw_vertex_unorm8 x) { return (float)x.v / 255.0f; }
static inline cw_f32_2 cw_vertex_unorm8x2_unpack(cw_vertex_unorm8x2 x) { cw_f32_2 r = {(float)x.v[0] / 255.0f, (float)x.v[1] / 255.0f}; return r; }
static inline cw_f32_4 cw_vertex_unorm8x4_unpack(cw_vertex_unorm8x4 x) { cw_f32_4 r = {(float)x.v[0] / 255.0f, (float)x.v[1] / 255.0f, (float)x.v[2] / 255.0f, (float)x.v[3] / 255.0f}; return r; }
static inline float cw_vertex_snorm8_unpack(cw_vertex_snorm8 x) { return cw__clampf((float)x.v / 127.0f, -1.0f, 1.0f); }
static inline cw_f32_2 cw_vertex_snorm8x2_unpack(cw_vertex_snorm8x2 x) { cw_f32_2 r = {cw__clampf((float)x.v[0] / 127.0f, -1.0f, 1.0f), cw__clampf((float)x.v[1] / 127.0f, -1.0f, 1.0f)}; return r; }
static inline cw_f32_4 cw_vertex_snorm8x4_unpack(cw_vertex_snorm8x4 x) { cw_f32_4 r = {cw__clampf((float)x.v[0] / 127.0f, -1.0f, 1.0f), cw__clampf((float)x.v[1] / 127.0f, -1.0f, 1.0f), cw__clampf((float)x.v[2] / 127.0f, -1.0f, 1.0f), cw__clampf((float)x.v[3] / 127.0f, -1.0f, 1.0f)}; return r; }
static inline unsigned cw_vertex_uint16_unpack(cw_vertex_uint16 x) { return (unsigned)x.v; }
static inline cw_u32_2 cw_vertex_uint16x2_unpack(cw_vertex_uint16x2 x) { cw_u32_2 r = {(unsigned)x.v[0], (unsigned)x.v[1]}; return r; }
static inline cw_u32_4 cw_vertex_uint16x4_unpack(cw_vertex_uint16x4 x) { cw_u32_4 r = {(unsigned)x.v[0], (unsigned)x.v[1], (unsigned)x.v[2], (unsigned)x.v[3]}; return r; }
static inline int cw_vertex_sint16_unpack(cw_vertex_sint16 x) { return (int)x.v; }
static inline cw_i32_2 cw_vertex_sint16x2_unpack(cw_vertex_sint16x2 x) { cw_i32_2 r = {(int)x.v[0], (int)x.v[1]}; return r; }
static inline cw_i32_4 cw_vertex_sint16x4_unpack(cw_vertex_sint16x4 x) { cw_i32_4 r = {(int)x.v[0], (int)x.v[1], (int)x.v[2], (int)x.v[3]}; return r; }
static inline float cw_vertex_unorm16_unpack(cw_vertex_unorm16 x) { return (float)x.v / 65535.0f; }
static inline cw_f32_2 cw_vertex_unorm16x2_unpack(cw_vertex_unorm16x2 x) { cw_f32_2 r = {(float)x.v[0] / 65535.0f, (float)x.v[1] / 65535.0f}; return r; }
static inline cw_f32_4 cw_vertex_unorm16x4_unpack(cw_vertex_unorm16x4 x) { cw_f32_4 r = {(float)x.v[0] / 65535.0f, (float)x.v[1] / 65535.0f, (float)x.v[2] / 65535.0f, (float)x.v[3] / 65535.0f}; return r; }
static inline float cw_vertex_snorm16_unpack(cw_vertex_snorm16 x) { return cw__clampf((float)x.v / 32767.0f, -1.0f, 1.0f); }
static inline cw_f32_2 cw_vertex_snorm16x2_unpack(cw_vertex_snorm16x2 x) { cw_f32_2 r = {cw__clampf((float)x.v[0] / 32767.0f, -1.0f, 1.0f), cw__clampf((float)x.v[1] / 32767.0f, -1.0f, 1.0f)}; return r; }
static inline cw_f32_4 cw_vertex_snorm16x4_unpack(cw_vertex_snorm16x4 x) { cw_f32_4 r = {cw__clampf((float)x.v[0] / 32767.0f, -1.0f, 1.0f), cw__clampf((float)x.v[1] / 32767.0f, -1.0f, 1.0f), cw__clampf((float)x.v[2] / 32767.0f, -1.0f, 1.0f), cw__clampf((float)x.v[3] / 32767.0f, -1.0f, 1.0f)}; return r; }
static inline float cw_vertex_float16_unpack(cw_vertex_float16 x) { return cw_f16_to_f32(x.v); }
static inline cw_f32_2 cw_vertex_float16x2_unpack(cw_vertex_float16x2 x) { cw_f32_2 r = {cw_f16_to_f32(x.v[0]), cw_f16_to_f32(x.v[1])}; return r; }
static inline cw_f32_4 cw_vertex_float16x4_unpack(cw_vertex_float16x4 x) { cw_f32_4 r = {cw_f16_to_f32(x.v[0]), cw_f16_to_f32(x.v[1]), cw_f16_to_f32(x.v[2]), cw_f16_to_f32(x.v[3])}; return r; }
static inline float cw_vertex_float32_unpack(cw_vertex_float32 x) { return x.v; }
static inline cw_f32_2 cw_vertex_float32x2_unpack(cw_vertex_float32x2 x) { cw_f32_2 r = {x.v[0], x.v[1]}; return r; }
static inline cw_f32_3 cw_vertex_float32x3_unpack(cw_vertex_float32x3 x) { cw_f32_3 r = {x.v[0], x.v[1], x.v[2]}; return r; }
static inline cw_f32_4 cw_vertex_float32x4_unpack(cw_vertex_float32x4 x) { cw_f32_4 r = {x.v[0], x.v[1], x.v[2], x.v[3]}; return r; }
static inline unsigned cw_vertex_uint32_unpack(cw_vertex_uint32 x) { return (unsigned)x.v; }
static inline cw_u32_2 cw_vertex_uint32x2_unpack(cw_vertex_uint32x2 x) { cw_u32_2 r = {(unsigned)x.v[0], (unsigned)x.v[1]}; return r; }
static inline cw_u32_3 cw_vertex_uint32x3_unpack(cw_vertex_uint32x3 x) { cw_u32_3 r = {(unsigned)x.v[0], (unsigned)x.v[1], (unsigned)x.v[2]}; return r; }
static inline cw_u32_4 cw_vertex_uint32x4_unpack(cw_vertex_uint32x4 x) { cw_u32_4 r = {(unsigned)x.v[0], (unsigned)x.v[1], (unsigned)x.v[2], (unsigned)x.v[3]}; return r; }
static inline int cw_vertex_sint32_unpack(cw_vertex_sint32 x) { return (int)x.v; }
static inline cw_i32_2 cw_vertex_sint32x2_unpack(cw_vertex_sint32x2 x) { cw_i32_2 r = {(int)x.v[0], (int)x.v[1]}; return r; }
static inline cw_i32_3 cw_vertex_sint32x3_unpack(cw_vertex_sint32x3 x) { cw_i32_3 r = {(int)x.v[0], (int)x.v[1], (int)x.v[2]}; return r; }
static inline cw_i32_4 cw_vertex_sint32x4_unpack(cw_vertex_sint32x4 x) { cw_i32_4 r = {(int)x.v[0], (int)x.v[1], (int)x.v[2], (int)x.v[3]}; return r; }
static inline cw_f32_4 cw_vertex_unorm10_10_10_2_unpack(cw_vertex_unorm10_10_10_2 x) { cw_f32_4 r = {(float)(x.v & 1023u) / 1023.0f, (float)((x.v >> 10) & 1023u) / 1023.0f, (float)((x.v >> 20) & 1023u) / 1023.0f, (float)(x.v >> 30) / 3.0f}; return r; }
static inline cw_f32_4 cw_vertex_unorm8x4_bgra_unpack(cw_vertex_unorm8x4_bgra x) { cw_f32_4 r = {x.v[2] / 255.0f, x.v[1] / 255.0f, x.v[0] / 255.0f, x.v[3] / 255.0f}; return r; }
static inline cw_f32_4 cw_vertex_snorm10_10_10_2_unpack(cw_vertex_snorm10_10_10_2 x) { cw_f32_4 r = {cw__clampf((float)((int)(x.v << 22) >> 22) / 511.0f, -1.0f, 1.0f), cw__clampf((float)((int)(x.v << 12) >> 22) / 511.0f, -1.0f, 1.0f), cw__clampf((float)((int)(x.v << 2) >> 22) / 511.0f, -1.0f, 1.0f), cw__clampf((float)((int)x.v >> 30), -1.0f, 1.0f)}; return r; }
#endif
#define cw_vertex_unpack(x) _Generic((x), \
    cw_vertex_uint8: cw_vertex_uint8_unpack, \
    cw_vertex_uint8x2: cw_vertex_uint8x2_unpack, \
    cw_vertex_uint8x4: cw_vertex_uint8x4_unpack, \
    cw_vertex_sint8: cw_vertex_sint8_unpack, \
    cw_vertex_sint8x2: cw_vertex_sint8x2_unpack, \
    cw_vertex_sint8x4: cw_vertex_sint8x4_unpack, \
    cw_vertex_unorm8: cw_vertex_unorm8_unpack, \
    cw_vertex_unorm8x2: cw_vertex_unorm8x2_unpack, \
    cw_vertex_unorm8x4: cw_vertex_unorm8x4_unpack, \
    cw_vertex_snorm8: cw_vertex_snorm8_unpack, \
    cw_vertex_snorm8x2: cw_vertex_snorm8x2_unpack, \
    cw_vertex_snorm8x4: cw_vertex_snorm8x4_unpack, \
    cw_vertex_uint16: cw_vertex_uint16_unpack, \
    cw_vertex_uint16x2: cw_vertex_uint16x2_unpack, \
    cw_vertex_uint16x4: cw_vertex_uint16x4_unpack, \
    cw_vertex_sint16: cw_vertex_sint16_unpack, \
    cw_vertex_sint16x2: cw_vertex_sint16x2_unpack, \
    cw_vertex_sint16x4: cw_vertex_sint16x4_unpack, \
    cw_vertex_unorm16: cw_vertex_unorm16_unpack, \
    cw_vertex_unorm16x2: cw_vertex_unorm16x2_unpack, \
    cw_vertex_unorm16x4: cw_vertex_unorm16x4_unpack, \
    cw_vertex_snorm16: cw_vertex_snorm16_unpack, \
    cw_vertex_snorm16x2: cw_vertex_snorm16x2_unpack, \
    cw_vertex_snorm16x4: cw_vertex_snorm16x4_unpack, \
    cw_vertex_float16: cw_vertex_float16_unpack, \
    cw_vertex_float16x2: cw_vertex_float16x2_unpack, \
    cw_vertex_float16x4: cw_vertex_float16x4_unpack, \
    cw_vertex_float32: cw_vertex_float32_unpack, \
    cw_vertex_float32x2: cw_vertex_float32x2_unpack, \
    cw_vertex_float32x3: cw_vertex_float32x3_unpack, \
    cw_vertex_float32x4: cw_vertex_float32x4_unpack, \
    cw_vertex_uint32: cw_vertex_uint32_unpack, \
    cw_vertex_uint32x2: cw_vertex_uint32x2_unpack, \
    cw_vertex_uint32x3: cw_vertex_uint32x3_unpack, \
    cw_vertex_uint32x4: cw_vertex_uint32x4_unpack, \
    cw_vertex_sint32: cw_vertex_sint32_unpack, \
    cw_vertex_sint32x2: cw_vertex_sint32x2_unpack, \
    cw_vertex_sint32x3: cw_vertex_sint32x3_unpack, \
    cw_vertex_sint32x4: cw_vertex_sint32x4_unpack, \
    cw_vertex_unorm10_10_10_2: cw_vertex_unorm10_10_10_2_unpack, \
    cw_vertex_unorm8x4_bgra: cw_vertex_unorm8x4_bgra_unpack, \
    cw_vertex_snorm10_10_10_2: cw_vertex_snorm10_10_10_2_unpack)(x)
/* ---- END GENERATED graphics ---- */


#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------- keywords */
#ifdef __CW_DEVICE__
#  define __device__   __attribute__((cw_device))
#  define __host__     __attribute__((cw_host))
#  define __compute__  __attribute__((cw_compute))
#  define cw_workgroup_size(x, y, z) __attribute__((cw_workgroup_size(x, y, z)))
#  define __workgroup__ static __attribute__((cw_workgroup))
#  define __vertex__   __attribute__((cw_vertex))
#  define __fragment__ __attribute__((cw_fragment))
#  define __instance__ __attribute__((cw_instance))
#  define __position__ __attribute__((cw_position))
#  define __flat__     __attribute__((cw_flat))
#  define __linear__   __attribute__((cw_linear))
#  define __perspective__ __attribute__((cw_perspective))
#  define __centroid__ __attribute__((cw_centroid))
#  define __sample__   __attribute__((cw_sample))
#  define __invariant__ __attribute__((cw_invariant))
#  define __frag_depth__ __attribute__((cw_frag_depth))
#  define __sample_mask__ __attribute__((cw_sample_mask))
#  define __texture_format__(fmt) __attribute__((cw_texture_format(#fmt)))
#  define cw_texture_type(dim, sample) __attribute__((cw_texture_type(#dim "," #sample)))
#  define cw_storage_texture_type(dim, ...) __attribute__((cw_storage_texture_type(#dim "," #__VA_ARGS__)))
#  define cw_sampler_type(kind) __attribute__((cw_sampler_type(#kind)))
#  define __arena__    __attribute__((cw_arena))
#else
/* Host pass: device-only bodies compile as ordinary (dead) host code. All
 * host/device misuse is diagnosed by the device pass, which sees the whole
 * translation unit. */
#  define __device__   __attribute__((unused))
#  define __host__
#  define __compute__  __attribute__((unused))
#  define cw_workgroup_size(x, y, z)
/* The CPU runtime runs a workgroup on one thread and zeroes section cw_wg
 * before each workgroup. */
#  if defined(__ELF__) || defined(__EMSCRIPTEN__)
#    define __workgroup__ static _Thread_local __attribute__((section("cw_wg")))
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
#  define cw_texture_type(dim, sample)
#  define cw_storage_texture_type(dim, ...)
#  define cw_sampler_type(kind)
#  define __arena__
#endif

/* ------------------------------------------------------------- sizes */
/* 32-bit size and pointer-difference types, the same on the host and the
 * device, so they can be used in shared structs, buffers and kernel
 * parameters. size_t and ptrdiff_t are 64-bit on most hosts, and WebGPU has
 * no 64-bit integers. The difference of two device pointers converts to
 * cw_ptrdiff (cw_ptrdiff n = end - p;). */
typedef int cw_ptrdiff;
typedef unsigned cw_size;

/* ------------------------------------------------------------- built-ins */
/* Read-only values describing the current GPU invocation. Using them in host
 * code is a compile error. On the host they are thread-local variables in the
 * runtime, so device-only bodies still link. */
#ifdef __CW_DEVICE__
#  define CW__BUILTIN extern const
#elif defined(CWUA_IMPLEMENTATION)
#  define CW__BUILTIN extern _Thread_local /* the runtime sets them */
#else
#  define CW__BUILTIN extern _Thread_local const
#endif
CW__BUILTIN cw_u32_3 __cw_builtin_global_id;
CW__BUILTIN cw_u32_3 __cw_builtin_local_id;
CW__BUILTIN cw_u32_3 __cw_builtin_workgroup_id;
CW__BUILTIN cw_u32_3 __cw_builtin_num_workgroups;
CW__BUILTIN unsigned __cw_builtin_local_index;
#define cw_global_id     __cw_builtin_global_id      /* workgroup_id * size + local_id */
#define cw_local_id      __cw_builtin_local_id       /* position within the workgroup */
#define cw_workgroup_id  __cw_builtin_workgroup_id   /* position of the workgroup in the grid */
#define cw_num_workgroups __cw_builtin_num_workgroups /* the grid passed to cw_launch */
#define cw_local_index   __cw_builtin_local_index    /* local_id flattened to one number */
/* Graphics built-ins: vertex shaders, and fragment shaders. */
CW__BUILTIN unsigned __cw_builtin_vertex_index;
CW__BUILTIN unsigned __cw_builtin_instance_index;
CW__BUILTIN cw_f32_4 __cw_builtin_frag_coord;
CW__BUILTIN _Bool __cw_builtin_front_facing;
CW__BUILTIN unsigned __cw_builtin_sample_index;
CW__BUILTIN unsigned __cw_builtin_sample_mask;
#define cw_vertex_index   __cw_builtin_vertex_index   /* vertex: index of the vertex (the index value when indexed) */
#define cw_instance_index __cw_builtin_instance_index /* vertex: index of the instance */
#define cw_frag_coord     __cw_builtin_frag_coord     /* fragment: framebuffer position (x, y), depth, 1/w */
#define cw_front_facing   __cw_builtin_front_facing   /* fragment: the primitive faces the viewer */
#define cw_sample_index   __cw_builtin_sample_index   /* fragment: sample being shaded (per-sample shading) */
#define cw_sample_mask    __cw_builtin_sample_mask    /* fragment: coverage mask of the fragment */

/* ------------------------------------------------------------- barriers */
/* Device only. cw_workgroup_barrier() waits until every invocation in the
 * workgroup has reached it, and makes their __workgroup__ writes visible.
 * cw_storage_barrier() orders buffer accesses within the workgroup. Both
 * must be reached by all invocations of a workgroup (uniform control flow);
 * the compiler reports an error otherwise. */
#ifdef __CW_DEVICE__
__attribute__((cw_device, annotate("cw_intrinsic:workgroupBarrier()"))) void cw_workgroup_barrier(void);
__attribute__((cw_device, annotate("cw_intrinsic:storageBarrier()"))) void cw_storage_barrier(void);
#else
/* The CPU runtime: switches to the workgroup's next invocation. */
void cw__host_barrier(void);
static inline void cw_workgroup_barrier(void) { cw__host_barrier(); }
static inline void cw_storage_barrier(void) { cw__host_barrier(); }
#endif

/* ------------------------------------------------------------- atomics */
/* Device code uses C11 atomics from <stdatomic.h> on _Atomic int, unsigned
 * (any operation) and _Atomic unsigned char/short (load and store only),
 * with memory_order_relaxed, through the atomic_*_explicit functions.
 * C11 has no atomic min and max; these are WGSL's atomicMin/atomicMax:
 *   cw_atomic_fetch_min_explicit(obj, value, order)
 *   cw_atomic_fetch_max_explicit(obj, value, order) */
#if defined(__clang__)
#  define cw_atomic_fetch_min_explicit(p, v, o) __c11_atomic_fetch_min(p, v, o)
#  define cw_atomic_fetch_max_explicit(p, v, o) __c11_atomic_fetch_max(p, v, o)
#else /* host code with GCC: a compare-exchange loop */
#  define CW__ATOMIC_MINMAX(p, v, o, cmp)                                                                   \
    __extension__({                                                                                           \
      __typeof__(p) cw_p_ = (p);                                                                            \
      __typeof__(atomic_load_explicit(cw_p_, memory_order_relaxed)) cw_v_ = (v),                          \
                                                                       cw_o_ = atomic_load_explicit(cw_p_, \
                                                                                         memory_order_relaxed); \
      while (cw_v_ cmp cw_o_ &&                                                                           \
             !atomic_compare_exchange_weak_explicit(cw_p_, &cw_o_, cw_v_, o, memory_order_relaxed)) {   \
      }                                                                                                       \
      cw_o_;                                                                                                \
    })
#  define cw_atomic_fetch_min_explicit(p, v, o) CW__ATOMIC_MINMAX(p, v, o, <)
#  define cw_atomic_fetch_max_explicit(p, v, o) CW__ATOMIC_MINMAX(p, v, o, >)
#endif

/* ------------------------------------------------------------- results */
typedef enum cw_result {
  CW_SUCCESS = 0,
  CW_NOT_READY,              /* cw_event_query: work still pending */
  CW_ERROR_INVALID_VALUE,    /* bad argument (null, unknown pointer, misaligned, ...) */
  CW_ERROR_OUT_OF_MEMORY,    /* allocation failed */
  CW_ERROR_NO_CONTEXT,       /* no current context on this thread */
  CW_ERROR_NO_DEVICE,        /* no WebGPU adapter/device could be created */
  CW_ERROR_LIMIT_EXCEEDED,   /* a device limit was exceeded (buffers per kernel, binding size) */
  CW_ERROR_UNSUPPORTED,      /* the device lacks a feature the program needs */
  CW_ERROR_INVALID_KERNEL,   /* kernel WGSL failed to compile or link (a CWUA bug) */
  CW_ERROR_VALIDATION,       /* WebGPU reported a validation error */
  CW_ERROR_DEVICE_LOST,      /* the device was lost */
  CW_ERROR_INTERNAL,         /* anything else */
  CW_ERROR_DEVICE_ASSERT     /* an assert failed in device code (sticky: see cw_get_last_error) */
} cw_result;

/* Message describing the most recent failure on the calling thread ("" if none). */
const char *cw_get_error_string(void);
/* Name of a result code, e.g. "CW_ERROR_INVALID_VALUE". */
const char *cw_result_name(cw_result r);

/* ------------------------------------------------------------- printf and assert */
/* Device code can call printf and assert (from <stdio.h> and <assethe runtime declarations>)
 * in kernels, device functions and fragment shaders (not vertex shaders:
 * WebGPU vertex shaders cannot write to memory).
 *
 * printf's format must be a string literal. It is checked at compile time
 * and stays on the host; the device writes only an id and the values to a
 * buffer, which the host prints at the next synchronizing call
 * (cw_device_synchronize, a device-to-host cw_memcpy, cw_event_wait), in
 * the order the records were written. Conversions: %d %i %u %x %X %o %c with
 * int-sized or smaller values (h and hh allowed), %f %e %g %a and their
 * capitals with float or cw_f16 values, %p with arena pointers (printing
 * the device address), %s with string literals only, and %%; flags, widths
 * and precisions, but not '*'. printf returns nothing usable on the device.
 * When the buffer is full, records are dropped and the runtime reports how
 * many to stderr.
 *
 * A failed assert(cond) prints "file:line: function: device assertion
 * `cond' failed" with the workgroup and thread (or the fragment position)
 * to stderr, and the synchronizing call returns CW_ERROR_DEVICE_ASSERT.
 * The kernel keeps running, since a GPU cannot stop a dispatch. The error
 * is sticky: launches, draws and synchronizing calls return it until
 * cw_get_last_error reads it. NDEBUG removes asserts, as on the host.
 *
 * On a CPU context (cw_init_host), printf and assert are the host's own:
 * output appears at once and a failed assert aborts. */

/* Sets the size of the current context's printf buffer (default 1 MiB).
 * Pending output is printed first. */
cw_result cw_set_printf_buffer_size(size_t bytes);
/* Returns the current context's sticky error (CW_ERROR_DEVICE_ASSERT) and
 * clears it, or CW_SUCCESS. */
cw_result cw_get_last_error(void);

/* ------------------------------------------------------------- inline WGSL */
/* Device code can be written directly in WGSL where C can't express it.
 *
 *   cw_wgsl("text");   a statement, in any device function, kernel or
 *                      shader body: the text is copied into the generated
 *                      WGSL at that point. $name means the C name `name`:
 *                      a parameter or local (a value: scalar, vector or
 *                      struct), a built-in such as $cw_global_id, a file-scope
 *                      constant or __workgroup__ variable, a type (typedef or
 *                      struct tag), or a device function without pointer
 *                      parameters. A pointer parameter or variable p is
 *                      read and written as $p[i] (32-bit or larger
 *                      elements, not arena pointers). $$ is a literal $.
 *                      Write struct fields
 *                      as in C after a $name ($p.count, $b[i].count,
 *                      $S(1).n, $m.c[0] of a matrix); the WGSL fields are
 *                      named m_<field>, which other WGSL text (and
 *                      cw_wgsl_file bodies) must use.
 *
 *   cw_wgsl_file("f.wgsl")  before a kernel or shader declaration: the
 *                      file is its body, found like an #include (next to the
 *                      source file, then the -I directories) and listed in
 *                      dependency files (-MD). It holds module-scope helpers
 *                      (functions, structs, constants) and one function
 *                      `fn main()` whose body becomes the kernel's or
 *                      shader's body; $name works as above. Shaders return
 *                      their output type from main, written with $ (for
 *                      example `fn main() -> $VsOut`). Give helpers names
 *                      that cannot clash with generated code, whose names
 *                      start with cw_ or with one or two letters and an
 *                      underscore (f_, v_, S_, ...): prefixing them with the
 *                      kernel's name works. Put the declaration in one .c
 *                      file (it defines the kernel); other files declare the
 *                      kernel without cw_wgsl_file.
 *                      Every parameter (except vertex attributes and a
 *                      fragment shader's input) needs cw_binding. An optional
 *                      C body is what CPU contexts run; without one, launching
 *                      the kernel on a CPU context returns CW_ERROR_UNSUPPORTED.
 *
 *   cw_binding(group, binding)  before each parameter of a kernel or
 *                      shader with a cw_wgsl_file body (and only there:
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
 *                      use different groups (shaders without cw_wgsl_file
 *                      use 0-1 for vertex and 2-3 for fragment). Arena
 *                      parameters cannot be bound explicitly.
 *
 * In the host pass cw_wgsl is a call that fails: on a CPU context the
 * launch returns CW_ERROR_UNSUPPORTED. The host compiler doesn't see the
 * names used in WGSL text, so a variable used only there needs (void)x;
 * against unused-variable warnings. Use #ifdef __CW_DEVICE__ to give C
 * code for the host instead:
 *   #ifdef __CW_DEVICE__
 *     cw_wgsl("$r = countOneBits($x);");
 *   #else
 *     r = __builtin_popcount(x);
 *   #endif
 */
#ifdef __CW_DEVICE__
__attribute__((cw_device, cw_host)) void __cw_wgsl(const char *text);
#  define cw_wgsl(text) __cw_wgsl(text)
#  define cw_wgsl_file(path) __attribute__((cw_wgsl_file(path)))
#  define cw_binding(group, binding) __attribute__((cw_binding(group, binding)))
#else
void cw__wgsl_host(const char *file, int line);
#  define cw_wgsl(text) cw__wgsl_host(__FILE__, __LINE__)
#  define cw_wgsl_file(path)
#  define cw_binding(group, binding)
#endif

/* ------------------------------------------------------------- contexts */
typedef struct cw_context cw_context;

/* Creates an instance, adapter and device with the adapter's maximum buffer
 * limits, makes the new context current on this thread, and optionally
 * returns it. The CWUA_ADAPTER environment variable selects the adapter:
 * "high-performance" (default), "low-power", "cpu" (software fallback,
 * lavapipe on Linux) or "host" (the CPU runtime, see cw_init_host). */
cw_result cw_init_default(cw_context **out);
/* Wraps a device the program created itself. The context does not take
 * ownership of the device. */
cw_result cw_context_create(WGPUDevice device, cw_context **out);
/* A CPU context: kernels run on the host as their compiled C bodies (one
 * call per invocation, workgroups in parallel on a thread pool natively and
 * one at a time on wasm), and device memory is host memory. Compute only:
 * cw_draw, textures and samplers return CW_ERROR_UNSUPPORTED. Kernels can be
 * debugged like any C code. It can be used alongside GPU contexts.
 * cw_init_default makes one when CWUA_ADAPTER=host. CWUA_HOST_THREADS sets
 * the number of threads (default: one per CPU). */
cw_result cw_init_host(cw_context **out);
/* Makes ctx current on the calling thread (NULL clears it). */
void cw_set_context(cw_context *ctx);
cw_context *cw_get_context(void);
/* Waits for outstanding work and frees the context's resources. */
void cw_context_destroy(cw_context *ctx);
/* The context's WebGPU device, for interoperation with other WebGPU code. */
WGPUDevice cw_context_get_device(cw_context *ctx);

/* ------------------------------------------------------------- memory */
/* Device pointers can be offset and passed to kernels, but must never be
 * dereferenced on the host. */
cw_result cw_malloc(void **dptr, size_t size);
cw_result cw_free(void *dptr);
/* Copies n bytes. The direction (host to device, device to host, device to
 * device) is inferred from the pointers. Device-to-host copies block until
 * the data has arrived; host-to-device copies return once src has been read. */
cw_result cw_memcpy(void *dst, const void *src, size_t n);
cw_result cw_memset(void *dptr, int value, size_t n);
/* The WebGPU buffer holding device pointer ptr and ptr's byte offset in it,
 * for the program's own WebGPU commands (copies, bind groups, vertex
 * buffers). The buffer stays CWUA's: don't destroy it. CW_ERROR_UNSUPPORTED
 * on CPU contexts. */
cw_result cw_get_buffer(const void *ptr, WGPUBuffer *buffer, uint64_t *offset);

/* ------------------------------------------------------------- arenas */
/* An arena is an ordinary device allocation (cw_malloc) that device code
 * reads and writes as untyped memory, so it can hold structs that point to
 * each other: linked lists, trees, graphs. A kernel or device function
 * parameter is an arena if it is a void pointer or is marked __arena__:
 *
 *   struct node { int value; struct node *next; };
 *   __compute__ cw_workgroup_size(64, 1, 1)
 *   void walk(__arena__ struct node *head, int *out) { ... head->next ... }
 *
 * Pointers derived from an arena pointer (casts, arithmetic, &p->field) and
 * pointers stored in arena memory are arena pointers too. A pointer read
 * from arena memory points into that arena; a pointer read from anywhere
 * else (a typed buffer such as struct node **heads, a local array or
 * struct) points into the function's only arena, and is an error if the
 * function has several. Pointers stored in memory are device addresses, the
 * same values the host sees, so the host can build structures by writing
 * device pointers into them, and read them back. A pointer never moves
 * from one arena to another, and null is allowed.
 *
 * Each arena is its own binding of array<u32>: every access is one or more
 * 32-bit words, so stores of single bytes, 16-bit values, a lone cw_f16
 * and matrices are errors, as are atomics (use cw_arena_allocator or a
 * typed buffer). A kernel can take any number of arenas.
 *
 * cw_arena_allocator hands out memory inside an arena from device code. As
 * a kernel parameter it takes two bindings: the arena and its allocation
 * state (two atomic counters). cw_arena_alloc(a, size) returns size bytes
 * rounded up to 16, 16-byte aligned, or NULL when the arena is full. Memory
 * is released all at once with cw_arena_allocator_reset. Allocators are
 * kernel parameters only. */
typedef struct cw_arena_allocator {
  void *arena;     /* device pointer: the start of the arena */
  unsigned *state; /* device pointer: next and end offsets, owned by the allocator */
} cw_arena_allocator;
/* Makes an allocator for the `size` bytes at `arena` (inside one cw_malloc
 * allocation, 16-byte aligned from its start). Allocates the state. */
cw_result cw_arena_allocator_create(void *arena, size_t size, cw_arena_allocator *out);
/* Frees everything allocated so far (ordered after earlier launches; a
 * device-side copy, so it can be recorded into a command encoder). */
cw_result cw_arena_allocator_reset(const cw_arena_allocator *a);
/* Bytes handed out so far; waits for earlier launches. */
cw_result cw_arena_allocator_used(const cw_arena_allocator *a, size_t *used);
/* Frees the state (not the arena). */
cw_result cw_arena_allocator_destroy(cw_arena_allocator *a);
#ifdef __CW_DEVICE__
__attribute__((cw_device)) void *cw_arena_alloc(cw_arena_allocator a, unsigned size);
#else
void *cw_arena_alloc(cw_arena_allocator a, unsigned size);
#endif

/* ------------------------------------------------------------- sync */
/* Blocks until all submitted GPU work has finished. Also reports errors from
 * earlier asynchronous work. */
cw_result cw_device_synchronize(void);

/* Events mark a point in the context's single queue of GPU work. WebGPU has
 * one queue per device, so there are no streams: an event completes when all
 * work submitted before it has finished. */
typedef struct cw_event cw_event;
/* Records an event after all work submitted so far (launches, copies). */
cw_result cw_event_record(cw_event **out);
/* Like cw_memcpy, but a device-to-host copy does not wait: dst is filled in
 * by the time *out completes (cw_event_wait or cw_event_query returns
 * CW_SUCCESS). dst must stay valid until then. Other directions behave as
 * in cw_memcpy and return an event that completes with the copy. */
cw_result cw_memcpy_async(void *dst, const void *src, size_t n, cw_event **out);
/* Blocks until the event completes; returns errors from the work before it. */
cw_result cw_event_wait(cw_event *e);
/* CW_SUCCESS if complete, CW_NOT_READY if not, or an error. Never blocks.
 * On wasm, GPU results arrive through the JS event loop: an event only
 * becomes complete after control returns to it (between frames, or in
 * emscripten_sleep), so a loop that only polls never finishes. */
cw_result cw_event_query(cw_event *e);
/* Frees the event. An incomplete event is waited for first. */
void cw_event_destroy(cw_event *e);

/* ------------------------------------------------------------- command encoders */
/* Launches, uploads, device-to-device copies, cw_memset and draws are
 * recorded into the calling thread's pending command encoder (created by
 * the first of them) and submitted together, in program order:
 *
 *   cw_launch(simulate, groups, particles, dt);
 *   cw_texture_clear(image.view, (WGPUColor){0, 0, 0, 1});
 *   cw_draw(vs, fs, cw_draw_config(.color = {{.view = image.view}}, ...), (particles), ());
 *   cw_launch(analyze, groups, image.view, stats);
 *   cw_memcpy(&host_stats, stats, sizeof host_stats); // submits, then reads
 *
 * An upload from host memory submits the pending encoder and then writes
 * with a queue write, so it lands after the work before it and the source
 * can be reused at once (into the program's encoder, it is staged and
 * copied instead).
 * Calls that need submitted work submit the pending encoder first: copies
 * into host memory, cw_device_synchronize, cw_event_record, cw_event_wait,
 * cw_memcpy_async, cw_arena_allocator_used, cw_wait_frame, and uploads or
 * copies whose offset or size is not a multiple of 4 (which read the
 * device). cw_submit submits it explicitly.
 *
 * The pending encoder belongs to the calling thread: another thread sees
 * its work only once it has been submitted, so threads that hand work to
 * each other call cw_submit first. cw_device_synchronize waits for the work
 * submitted so far (the calling thread's pending work included). A
 * thread's pending work is submitted when it exits. Before the program's
 * own queue operations (wgpuQueueSubmit, wgpuQueueWriteBuffer,
 * wgpuSurfacePresent) that must come after CWUA's work, call cw_submit, or
 * record into CWUA's encoder (cw_get_command_encoder).
 *
 * On CPU contexts the work runs at once and cw_submit does nothing.
 * Validation errors in CWUA's encoder are reported by the next
 * synchronizing call after it is submitted, and device printf output is
 * printed then. */
/* Submits the calling thread's pending command encoder (if any). An error
 * while a render pass or the program's encoder is current. */
cw_result cw_submit(void);
/* Submits automatically once `commands` commands are pending, for the
 * current context; 0 means no limit, the default. CWUA_SUBMIT_COMMANDS sets
 * the initial limit. */
cw_result cw_set_submit_limit(uint64_t commands);
/* Makes the program's own command encoder current on this thread (NULL
 * clears it), after submitting the pending one. CWUA records into it and
 * never finishes, submits or releases it; each cw_launch gets its own
 * compute pass, ended before cw_launch returns, so the program can record
 * its own commands between CWUA calls. While it is current, calls that need
 * submitted work and cw_submit return CW_ERROR_INVALID_VALUE. Errors in its
 * commands surface when the program finishes and submits it. GPU only. */
cw_result cw_set_command_encoder(WGPUCommandEncoder encoder);
/* The program's current encoder, or CWUA's pending one (created if there is
 * none), for the program's own commands in order with CWUA's. Don't finish
 * or release CWUA's. NULL on CPU contexts. */
WGPUCommandEncoder cw_get_command_encoder(void);

/* ------------------------------------------------------------- launch */
/* cw_launch(kernel, groups, args...) launches `kernel` over `groups`
 * workgroups (a cw_dim3) and returns a cw_result without waiting for the
 * kernel to finish. Arguments are converted and type-checked exactly as in a
 * direct call to the kernel. */
void cw__set_launch(cw_dim3 groups);
cw_result cw__take_launch_result(void);
#define cw_launch(kernel, groups, ...)                     \
  (__extension__({                                           \
    extern __typeof__(kernel) __cw_stub_##kernel;          \
    cw__set_launch(groups);                                \
    __cw_stub_##kernel(__VA_ARGS__);                       \
    cw__take_launch_result();                              \
  }))

/* ------------------------------------------------------------- graphics */
/*
 * Shaders. A __vertex__ function returns the vertex shader's output: a
 * cw_f32_4 clip-space position, or a struct ("varyings") with one
 * cw_f32_4 field marked __position__ and other fields that are
 * interpolated for the fragment shader:
 *
 *   typedef struct {
 *     cw_f32_4 pos __position__;
 *     cw_f32_2 uv;                 (perspective-correct by default)
 *     int id __flat__;                (integers are always flat)
 *   } Varyings;
 *
 * Field attributes: __flat__, __linear__, __perspective__ (interpolation),
 * __centroid__, __sample__ (sampling) and __invariant__ (position only).
 *
 * The first parameter of a __fragment__ function is its input: the vertex
 * shader's return type. In it, the __position__ field holds the fragment's
 * framebuffer position (cw_frag_coord). The fragment shader returns a
 * cw_f32_4 (or int/unsigned vector) for color target 0, a struct with one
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
 * pulling" (const Vertex *verts; verts[cw_vertex_index]) works too.
 *
 * Draws render into textures:
 *
 *   cw_texture_clear(target.view, (WGPUColor){0, 0, 0, 1});
 *   cw_draw(vs, fs, config, (vertex shader args), (fragment shader args))
 *
 * draws with `config` (a const cw_draw_config *, usually written
 * cw_draw_config(.color = {{.view = target.view}}, .vertex_count = 3, ...)),
 * which names the targets: texture views, with their formats, which a
 * cw_texture's view can leave out. Each argument group is converted and
 * type-checked against its shader's parameters, as in cw_launch; the
 * fragment shader's group leaves out its first (input) parameter, which
 * must have the vertex shader's return type. Pipelines are created on first
 * use of each combination of shaders, target formats, state in the config
 * and pointer aliasing, and cached; cw_draw_prepare takes the same
 * arguments and only creates the pipeline. cw_draw_depth_only draws
 * without a fragment shader.
 *
 * Render passes are implicit: draws are recorded into the thread's pending
 * command encoder, and consecutive draws to the same targets share one
 * render pass, which ends at the next draw to other targets or anything
 * else recorded (a launch, a copy, a clear) or submitted. Draws load their
 * targets and store them (unless discarded); a pending clear of a target
 * becomes the next pass's load operation. Read results back with
 * cw_texture_read or cw_memcpy_from_texture.
 *
 * For what a pass needs set when it begins (occlusion queries, timestamps,
 * other load operations), begin the pass yourself, make it current with
 * cw_set_render_pass, and draw with a config without targets.
 *
 * WebGPU tracks resource use per render pass: a buffer written by a fragment
 * shader cannot be read as a vertex buffer, index buffer or read-only
 * storage in the same pass.
 */

/* A color target: a texture view, with its format and sample count (a view
 * of a cw_texture can leave both out; the runtime then attaches its mip
 * level 0, or the cw_texture_view's first level, and first layer),
 * resolve_view for a multisampled target, depth_slice for a 3D texture,
 * and discard to drop the contents after the pass instead of storing them.
 * blend NULL means no blending (cw_blend_alpha, cw_blend_additive and
 * cw_blend_premultiplied are presets); write_mask 0 means all channels
 * (CW_COLOR_WRITE_NONE writes none). Draws load the target's contents:
 * clear it first with cw_texture_clear. */
#define CW_COLOR_WRITE_NONE 0x100u
typedef struct cw_color_attachment {
  WGPUTextureView view;
  WGPUTextureFormat format;
  uint32_t sample_count;        /* 0 means 1 */
  WGPUTextureView resolve_view; /* multisample resolve target, or NULL */
  uint32_t depth_slice;
  int discard;
  const WGPUBlendState *blend;
  WGPUColorWriteMask write_mask;
} cw_color_attachment;
extern const WGPUBlendState cw_blend_alpha, cw_blend_additive, cw_blend_premultiplied;

/* The depth/stencil target, likewise; the read-only flags keep an aspect
 * unchanged (and let shaders sample it in the same pass). Clear it first
 * with cw_clear_depth. */
typedef struct cw_depth_stencil_attachment {
  WGPUTextureView view;
  WGPUTextureFormat format;
  uint32_t sample_count;
  int depth_read_only;
  int stencil_read_only;
  int discard;
} cw_depth_stencil_attachment;

#define CW_MAX_COLOR_ATTACHMENTS 8

/* A viewport (width 0: the whole target; min_depth and max_depth both 0
 * mean 0 to 1) and a scissor rectangle (width 0: the whole target). */
typedef struct cw_viewport {
  float x, y, width, height, min_depth, max_depth;
} cw_viewport;
typedef struct cw_scissor {
  uint32_t x, y, width, height;
} cw_scissor;

/* Clears a color target (a texture view usable as a render attachment) to
 * `color`. The clear is recorded into the pending encoder; when the next
 * recorded command is a draw to the view, it becomes that render pass's
 * load operation, at no extra cost. */
cw_result cw_texture_clear(WGPUTextureView view, WGPUColor color);
/* Clears a depth/stencil target: the aspects its format has. format may be
 * left out (0) for a view of a cw_texture. */
cw_result cw_clear_depth(WGPUTextureView view, WGPUTextureFormat format, float depth, uint32_t stencil);

/* What a render pipeline needs to know about the program's render pass,
 * which WebGPU can't report: its attachments' formats and sample count. */
typedef struct cw_render_targets {
  WGPUTextureFormat color[CW_MAX_COLOR_ATTACHMENTS]; /* used up to the first Undefined */
  WGPUTextureFormat depth_stencil;                   /* or Undefined */
  uint32_t sample_count;                             /* 0 means 1 */
} cw_render_targets;
/* Makes the program's own render pass current on this thread (NULL clears
 * it): draws whose config has no targets go into it. CWUA never ends it.
 * While it is current, launches, copies and calls that need submitted work
 * return CW_ERROR_INVALID_VALUE. */
cw_result cw_set_render_pass(WGPURenderPassEncoder pass, const cw_render_targets *targets);
/* The current render pass (the program's, or CWUA's for the latest draws),
 * or NULL. CWUA's ends at the next call that records anything else. */
WGPURenderPassEncoder cw_get_render_pass(void);

/* What to draw, where, and the pipeline state. Zero-initialized fields take
 * WebGPU's defaults (triangle list, counter-clockwise front faces, no
 * culling, depth compare "always" with writes off, no stencil test, all
 * samples).
 *
 *   color[i], depth: the targets (up to the first color target without a
 *     view). Consecutive draws to the same targets share a render pass.
 *     Without targets, the draw goes into the program's render pass
 *     (cw_set_render_pass), and only color[i].blend and write_mask are used.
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
typedef struct cw_draw_config {
  cw_color_attachment color[CW_MAX_COLOR_ATTACHMENTS];
  cw_depth_stencil_attachment depth;
  uint32_t vertex_count, instance_count, first_vertex, first_instance;
  const void *indices;
  WGPUIndexFormat index_format;
  uint32_t index_count;
  int32_t base_vertex;
  const void *indirect;
  WGPUPrimitiveState primitive;
  WGPUDepthStencilState depth_stencil;
  WGPUMultisampleState multisample;
  const WGPUBlendState *blend;
  cw_viewport viewport;
  cw_scissor scissor;
  uint32_t stencil_reference;
  WGPUColor blend_constant;
} cw_draw_config;
#define cw_draw_config(...) (&(const cw_draw_config){__VA_ARGS__})

void cw__draw_start(const cw_draw_config *config, int mode);
cw_result cw__draw_finish(void);
#define CW__UNPAREN(...) __VA_ARGS__
#define CW__FSCALL(f, in, args) CW__FSCALL2(f, in, CW__UNPAREN args)
#define CW__FSCALL2(f, in, ...) f(in __VA_OPT__(,) __VA_ARGS__)
#define CW__DRAW(mode, vs, fs, config, vargs, fargs)              \
  (__extension__({                                                 \
    extern __typeof__(vs) __cw_stub_##vs;                        \
    extern __typeof__(fs) __cw_stub_##fs;                        \
    static __typeof__(vs vargs) cw_vout_;                        \
    cw__draw_start((config), (mode));                            \
    __cw_stub_##vs vargs;                                        \
    CW__FSCALL(__cw_stub_##fs, cw_vout_, fargs);             \
    cw__draw_finish();                                           \
  }))
#define cw_draw(vs, fs, config, vargs, fargs) CW__DRAW(0, vs, fs, config, vargs, fargs)
#define cw_draw_prepare(vs, fs, config, vargs, fargs) CW__DRAW(1, vs, fs, config, vargs, fargs)
#define cw_draw_depth_only(vs, config, vargs)                     \
  (__extension__({                                                 \
    extern __typeof__(vs) __cw_stub_##vs;                        \
    cw__draw_start((config), 2);                                 \
    __cw_stub_##vs vargs;                                        \
    cw__draw_finish();                                           \
  }))

/* Textures and samplers.
 *
 * Kernels and shaders take WebGPU's own WGPUTextureView and WGPUSampler
 * (see "Texture and sampler parameters" above), which the program creates
 * with WebGPU (on cw_context_get_device(cw_get_context())) and releases
 * itself. The functions below
 * add copies between textures and host or device memory, and an opt-in
 * convenience layer, cw_texture. */

/* Copies between a texture region and memory (host or device, inferred
 * from the pointer, as in cw_memcpy). `texture` names the texture, mip
 * level, origin and aspect, as for wgpuQueueWriteTexture; size may be NULL,
 * and zero width, height or depth (layers) mean "to the edge of the level".
 * Rows are bytes_per_row apart (0: tightly packed, in blocks for compressed
 * formats) and images rows_per_image rows apart (0: tightly packed). For
 * device memory WebGPU requires bytes_per_row to be a multiple of 256.
 * Reads into host memory block, like cw_memcpy. Depth/stencil formats copy
 * the aspect given (depth only or stencil only). */
cw_result cw_memcpy_to_texture(const WGPUTexelCopyTextureInfo *texture, const WGPUExtent3D *size, const void *src,
                               size_t bytes_per_row, size_t rows_per_image);
cw_result cw_memcpy_from_texture(void *dst, const WGPUTexelCopyTextureInfo *texture, const WGPUExtent3D *size,
                                 size_t bytes_per_row, size_t rows_per_image);

/* Samplers: a WGPUSampler from desc with CWUA's defaults. desc may be NULL
 * (nearest filtering, clamp to edge); a zero lodMaxClamp means 32 and a zero
 * maxAnisotropy means 1. Release it with wgpuSamplerRelease. */
cw_result cw_sampler_create(const WGPUSamplerDescriptor *desc, WGPUSampler *out);

/* cw_texture: the opt-in convenience layer. A texture and a view of it,
 * both public WebGPU handles: pass `view` to kernels, shaders and render
 * passes and `texture` to WebGPU. Views a cw_texture hands out are known
 * to the runtime, which
 *   - checks them against the parameter they're passed to (format, sample
 *     type, dimension, multisampling) and names the parameter in errors;
 *   - binds the view of the shape the parameter needs instead (a cube view
 *     of a 6-layer texture, the depth aspect of a depth-stencil texture, a
 *     single mip level for storage textures and render targets);
 *   - lets render-pass attachments leave out their format and sample count.
 * The program owns both handles through the cw_texture: release them with
 * cw_texture_destroy (or cw_context_destroy), not with WebGPU. */
typedef struct cw_texture {
  WGPUTexture texture;
  WGPUTextureView view;
} cw_texture;

/* Zero fields take defaults: dimension 2D, depth_or_layers, mip_levels and
 * sample_count 1, and usage TextureBinding | CopySrc | CopyDst, plus
 * RenderAttachment and StorageBinding where the format allows them. Any
 * WebGPU texture format can be used; formats that need an adapter feature
 * (compressed formats, for example) fail with CW_ERROR_UNSUPPORTED where
 * the device lacks it. */
typedef struct cw_texture_desc {
  WGPUTextureDimension dimension;
  uint32_t width, height, depth_or_layers;
  uint32_t mip_levels, sample_count;
  WGPUTextureFormat format;
  WGPUTextureUsage usage;
  const WGPUTextureFormat *view_formats;
  size_t view_format_count;
  const char *label;
} cw_texture_desc;
cw_result cw_texture_create(const cw_texture_desc *desc, cw_texture *out);
/* A cw_texture restricted to some mip levels and layers of `t` (and
 * optionally viewed in another compatible format), usable wherever t is. It
 * shares t's storage and must be destroyed before t. Zero counts mean "the
 * rest". */
typedef struct cw_texture_view_desc {
  uint32_t base_mip_level, mip_level_count;
  uint32_t base_array_layer, array_layer_count;
  WGPUTextureFormat format;
} cw_texture_view_desc;
cw_result cw_texture_view(cw_texture t, const cw_texture_view_desc *desc, cw_texture *out);
cw_result cw_texture_destroy(cw_texture t);

/* Copies between a cw_texture and memory, as cw_memcpy_to_texture and
 * cw_memcpy_from_texture. region may be NULL (all of mip level 0); its mip
 * level and z are relative to the texture's first level and layer (for a
 * cw_texture_view), and zero width, height or depth mean "to the edge". */
typedef struct cw_texture_region {
  uint32_t mip_level;
  uint32_t x, y, z;
  uint32_t width, height, depth;
  WGPUTextureAspect aspect;
} cw_texture_region;
cw_result cw_texture_write(cw_texture dst, const cw_texture_region *region, const void *src, size_t bytes_per_row,
                           size_t rows_per_image);
cw_result cw_texture_read(void *dst, cw_texture src, const cw_texture_region *region, size_t bytes_per_row,
                          size_t rows_per_image);

/* Waits for the next frame. On the web it waits for the browser's next
 * animation frame (requestAnimationFrame), so that a render loop can be a
 * plain loop in main under JSPI; it also lets queued WebGPU callbacks run.
 * Natively it returns at once: presenting to a window already paces frames. */
cw_result cw_wait_frame(void);

#ifdef __cplusplus
}
#endif

/*
 * ------------------------------------------------------------- internal
 * The interface between code generated by the CWUA device pass and the
 * runtime. Not a public API: it changes whenever the generator and
 * runtime change together, guarded by CW__ABI_VERSION.
 */

#ifdef __cplusplus
extern "C" {
#endif

#define CW__ABI_VERSION 9
#define CW__MAX_BINDINGS 64 /* pointer parameters per kernel */
#define CW__MAX_HANDLES 64  /* texture and sampler parameters per kernel or shader */
#define CW__MAX_VERTEX_BUFFERS 16

/* Flags on items and kernels. */
enum cw__flags {
  CW__F16 = 1,              /* uses f16: needs `enable f16;` and the shader-f16 feature */
  CW__NO_IMMEDIATES = 2,    /* kernel: the argument block cannot be immediates (it has arrays) */
  CW__UNIFORM_STD = 4,      /* the argument block needs storage layout: immediates, uniform_buffer_standard_layout or a storage buffer */
  CW__TEMPLATE = 8,         /* item: a function with pointer parameters, instantiated per call (below) */
  CW__BARRIER = 16,         /* kernel: may reach a barrier (the CPU runtime runs its invocations as fibers) */
  CW__PRINT = 32,           /* uses device printf or assert: the print buffer (below) */
  CW__WGSL_BODY = 64        /* kernel: its body is a .wgsl file with no C body (nothing for CPU contexts) */
};

/* Device printf and assert. A module that uses them declares
 *   @group(G) @binding(CW__PRINT_BINDING) var<storage, read_write>
 *       cw_print: array<atomic<u32>>;
 * (G = 0 for kernels, 2 for fragment shaders). Words 0-3 are a header: [0]
 * counts the words reserved so far (it can pass the capacity), [1] the
 * records dropped for lack of space. Records follow from word 4, each its
 * format id (cw__fmt.id) and then its values: one word per conversion
 * (integers as is, floats as f32 bits), and sizeof(void *) / 4 words for %p.
 * An assert record has nine values: num_workgroups.x (0 outside kernels),
 * workgroup_id.xyz, local_id.xyz and frag_coord.xy (f32 bits). */
#define CW__PRINT_BINDING 127
enum cw__fmt_kind { CW__FMT_PRINTF = 0, CW__FMT_ASSERT = 1 };
typedef struct cw__fmt {
  unsigned id;       /* FNV-1a hash of kind, file, line and text */
  unsigned kind;     /* cw__fmt_kind */
  const char *text;  /* printf: the format (%s literals substituted); assert: the condition */
  const char *file;
  unsigned line;
  const char *func;  /* assert: the function */
} cw__fmt;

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
typedef struct cw__item {
  const char *name;
  const char *deps; /* comma-separated item names, may be "" */
  const char *wgsl;
  unsigned flags;   /* cw__flags */
} cw__item;

/* All items contributed by one object file. */
typedef struct cw__module {
  unsigned abi_version;
  const char *source; /* source file, for messages */
  const cw__item *items;
  unsigned nitems;
  const cw__fmt *fmts; /* printf formats and asserts */
  unsigned nfmts;
} cw__module;

enum cw__param_kind {
  CW__PARAM_BUFFER = 1,  /* pointer parameter: a device allocation */
  CW__PARAM_SCALAR = 2,  /* by-value parameter, passed in the argument block */
  CW__PARAM_TEXTURE = 3, /* sampled texture handle */
  CW__PARAM_STORAGE_TEXTURE = 4,
  CW__PARAM_SAMPLER = 5,
  CW__PARAM_VERTEX = 6,  /* vertex shader attribute record, per vertex */
  CW__PARAM_INSTANCE = 7 /* ... per instance */
};

enum cw__param_flags {
  CW__P_CONST = 1,        /* buffer: points to const (may bind read-only) */
  CW__P_MULTISAMPLED = 2, /* texture */
  CW__P_COMPARISON = 4,   /* sampler */
  CW__P_READ = 8,         /* storage texture access */
  CW__P_WRITE = 16,
  CW__P_ARENA = 32,       /* buffer: an arena (array<u32>); its slot is followed by the
                             allocation's start address (low, high words) */
  CW__P_EXPLICIT = 64,    /* bound at (group, binding) by cw_binding: a buffer from the
                             pointer to the end of its allocation (no argument slot), a
                             value in a uniform buffer of its own (its bytes are in the
                             argument block at offset, after the block's own fields), a
                             handle in its own entry (offset still indexes the handles) */
  CW__P_FILTERED = 128,   /* float texture: binds as filterable float (else unfilterable) */
  CW__P_NONFILTERING = 256 /* sampler: binds as non-filtering (else filtering, or comparison) */
};

/* Texture sample kinds (cw__param.sample). */
enum cw__sample_kind { CW__S_FLOAT = 1, CW__S_SINT = 2, CW__S_UINT = 3, CW__S_DEPTH = 4 };

/* One vertex attribute: a field of an attribute record. */
typedef struct cw__attr {
  const char *format; /* WebGPU vertex format name, e.g. "unorm8x4" */
  unsigned offset;    /* byte offset in the host record */
  unsigned location;  /* @location */
} cw__attr;

typedef struct cw__param {
  const char *name;      /* C parameter name */
  unsigned kind;         /* cw__param_kind */
  const char *wgsl_type; /* buffer: element type; scalar: value type; handle:
                            WGSL type; vertex: record type */
  unsigned size;         /* host sizeof(element) or sizeof(value); vertex: stride */
  unsigned align;        /* host alignment of the element or value */
  unsigned offset;       /* byte offset of this parameter in the argument block
                            (buffer: the slot holding its u32 element offset);
                            handle: its binding; vertex: its buffer slot */
  unsigned flags;        /* cw__param_flags */
  unsigned dim;          /* handle: WGPUTextureViewDimension */
  unsigned sample;       /* texture: cw__sample_kind */
  const char *format;    /* storage texture: texel format name */
  unsigned nattrs;       /* vertex */
  const cw__attr *attrs;
  unsigned group;        /* CW__P_EXPLICIT: its bind group and binding */
  unsigned binding;
} cw__param;

enum cw__stage { CW__STAGE_COMPUTE = 0, CW__STAGE_VERTEX = 1, CW__STAGE_FRAGMENT = 2 };

/* A kernel or shader. Bind groups: compute uses group 0 (buffers, then the
 * argument block) and group 1 (handles); vertex shaders groups 0 and 1, and
 * fragment shaders groups 2 and 3. Handle k is cw_h<k> at binding k of its
 * group, declared in handles_decl. Explicitly bound parameters
 * (CW__P_EXPLICIT) are declared in handles_decl at their own group and
 * binding, which the device pass keeps clear of the groups above (a shader
 * binds all its parameters or none). */
typedef struct cw__kernel {
  unsigned abi_version;
  const char *name;   /* entry point name = C kernel name */
  const char *source; /* source file, for messages */
  const char *deps;      /* comma-separated item names used by the body */
  const char *body;      /* compute: WGSL body of the entry point; shaders: the
                            complete entry point (cw_main) and its helpers.
                            Buffer parameter k is written $bk$ and its element
                            offset cw_args.ok; the runtime substitutes the
                            binding chosen per launch. */
  const char *args_decl; /* WGSL "struct CwArgs {...}" or "" without parameters */
  const char *handles_decl; /* module-scope declarations of the handles */
  unsigned stage;        /* cw__stage */
  const char *io_type;   /* vertex: the WGSL output type; fragment: the input
                            type (they must match when drawn together) */
  unsigned ntargets;     /* fragment: color outputs */
  unsigned wg[3];        /* cw_workgroup_size */
  unsigned nparams;
  const cw__param *params;
  unsigned args_size;    /* bytes in the argument block (multiple of 16) */
  unsigned flags;        /* cw__flags of the body and argument block */
  void **state;          /* runtime-owned per-kernel state (pipeline cache) */
  /* CPU runtime: runs one invocation, calling the kernel's host body with
   * the arguments in `frame` (passed to cw__launch). NULL for shaders and
   * kernels with texture or sampler parameters. */
  void (*host)(const void *frame);
} cw__kernel;

void cw__register_module(const cw__module *m);
/* Where drained printf output and assert/drop messages go (FILE *; NULL
 * restores stdout and stderr). For tests. */
void cw__set_print_streams(void *out, void *err);

/* Called by generated launch stubs. `frame` holds the stub's own arguments
 * for k->host. `ptrs` holds one value per buffer
 * parameter in order (vertex shaders: buffer and attribute parameters, in
 * order); `args` is the argument block with the scalar slots filled in (the
 * runtime fills the offset slots); `handles` one cw_texture or
 * cw_sampler per handle parameter. The result is collected by
 * cw__take_launch_result(). */
void cw__launch(const cw__kernel *k, void *const *ptrs, const void *args, void *const *handles, const void *frame);
/* Called by shader stubs inside cw_draw: records the shader's arguments
 * for cw__draw_finish. */
void cw__shader_args(const cw__kernel *k, void *const *ptrs, const void *args, void *const *handles);

#ifdef __cplusplus
}
#endif
/*
 * ------------------------------------------------------------- math
 * Accurate math functions, cw_safe_<name>f, with the same
 * documented accuracy in host and device code.
 *
 * <math.h> itself works in device code and is fast: its float functions map
 * to WGSL built-ins with WGSL's accuracy (below), and the host uses libm as
 * usual. Use the cw_safe_ functions where that accuracy is not enough.
 *
 * <math.h> in device code (float versions only; the double ones are errors):
 *   exact     fabsf floorf ceilf truncf rintf nearbyintf fminf fmaxf ldexpf
 *             frexpf modff copysignf abs, roundf fmodf remainderf nextafterf
 *             fdimf, and isnan isinf isfinite isnormal signbit (bit tests:
 *             reliable for values loaded from memory)
 *   WGSL built-ins, with WGSL's bounds for f32:
 *     sqrtf                       2.5 ULP
 *     sinf, cosf                  absolute 2^-11 for x in [-pi, pi], no bound
 *                                 outside (reduce large arguments yourself)
 *     tanf                        from sin(x) / cos(x)
 *     asinf, acosf                absolute 6.8e-5 or the inherited bound
 *     atanf, atan2f               4096 ULP
 *     expf, exp2f                 3 + 2|x| ULP
 *     logf, log2f                 absolute 2^-21 in [0.5, 2], else 3 ULP
 *     powf                        from exp2(y * log2(x)); x > 0 only
 *     sinhf coshf tanhf asinhf acoshf atanhf   from their exp/log formulas
 *   no WGSL built-in: expm1f log10f log1pf cbrtf hypotf erff erfcf tgammaf
 *     lgammaf use the cw_safe_ functions below.
 *   fmaf is an error: WebGPU has no guaranteed fused multiply-add.
 * C's '/' in device code is WGSL's division, accurate to 2.5 ULP.
 *
 * The cw_safe_ functions are __host__ __device__: one algorithm, written in
 * C using only operations that are exact or correctly rounded on both sides,
 * so the bound below holds on the CPU and on the GPU. They need no libm.
 *
 * Contract (both sides), following WebGPU's floating-point rules:
 *   - inputs are finite, normal floats, and so is the result; outside this
 *     domain (NaN, infinity, overflow, subnormal results) the result is
 *     unspecified, on the host too;
 *   - subnormal values may be flushed to zero;
 *   - errors are in ULP (units in the last place of the exact result):
 *       <= 1 ULP  cw_safe_sqrtf divf hypotf
 *       <= 2 ULP  cw_safe_expf exp2f expm1f logf log2f log10f log1pf powf
 *                 sinf cosf tanf sincosf (any finite argument)
 *       <= 4 ULP  all others (lgammaf: for x > 0)
 *
 * In device code they are a few times slower than the built-ins: they keep
 * the GPU compiler from reordering the operations whose rounding errors they
 * correct. Host code compiled with -ffast-math (or anything else that lets
 * the compiler reorder floating-point operations) loses these bounds.
 */

#define CW__UNUSED __attribute__((unused))
/* ---- BEGIN GENERATED math-tables: tools/gen-math-tables.py writes this region; do not edit ---- */
/* Tables for the math functions. */
/* 2/pi in 24-bit pieces: 2/pi = sum c[j] * 2^(-24 (j + 1)). */
#define CW__TWO_OVER_PI_N 12
static const float cw__two_over_pi[CW__TWO_OVER_PI_N] CW__UNUSED = {
  10680707.0f, 7228996.0f, 1387004.0f, 2578385.0f,
  16069853.0f, 12639074.0f, 9804092.0f, 4427841.0f,
  16666979.0f, 11263675.0f, 12935607.0f, 2387514.0f,
};

/* erfc(x) = exp(-x^2) * g(x); g as Taylor polynomials in (x - mid) on
 * intervals of width 0.25 from 0.0, highest power first. */
#define CW__ERFC_LO 0.0f
#define CW__ERFC_W 0.25f
#define CW__ERFC_N 41
#define CW__ERFC_DEG 8
static const float cw__erfc_g[CW__ERFC_N * (CW__ERFC_DEG + 1)] CW__UNUSED = {
  2.5062611e-02f, -5.3347908e-02f, 1.0691893e-01f, -2.0008254e-01f, 3.457671e-01f, -5.434272e-01f, 7.5946265e-01f, -9.100737e-01f, 8.732219e-01f,
  9.472222e-03f, -2.1451779e-02f, 4.5933306e-02f, -9.230621e-02f, 1.7241475e-01f, -2.9542106e-01f, 4.556124e-01f, -6.1398625e-01f, 6.8585724e-01f,
  3.7827562e-03f, -9.109415e-03f, 2.082441e-02f, -4.489821e-02f, 9.0534605e-02f, -1.6882965e-01f, 2.8658774e-01f, -4.323618e-01f, 5.568139e-01f,
  1.5904828e-03f, -4.069538e-03f, 9.922776e-03f, -2.292581e-02f, 4.9828414e-02f, -1.0091439e-01f, 1.8795693e-01f, -3.158339e-01f, 4.6431157e-01f,
  7.0161856e-04f, -1.9056265e-03f, 4.950304e-03f, -1.2238785e-02f, 2.8619545e-02f, -6.279395e-02f, 1.2788229e-01f, -2.3805849e-01f, 3.9569807e-01f,
  3.2365078e-04f, -9.3208556e-04f, 2.5762208e-03f, -6.804603e-03f, 1.7084992e-02f, -4.050337e-02f, 8.9862116e-02f, -1.8431547e-01f, 3.432959e-01f,
  1.556255e-04f, -4.746476e-04f, 1.3938043e-03f, -3.9261985e-03f, 1.0561486e-02f, -2.697791e-02f, 6.4962074e-02f, -1.4603023e-01f, 3.022612e-01f,
  7.7770805e-05f, -2.5086867e-04f, 7.814620e-04f, -2.3432816e-03f, 6.738039e-03f, -1.8492028e-02f, 4.814863e-02f, -1.1801672e-01f, 2.6942998e-01f,
  4.0278082e-05f, -1.3722586e-04f, 4.5271727e-04f, -1.4423147e-03f, 4.4230702e-03f, -1.30048115e-02f, 3.6481366e-02f, -9.703012e-02f, 2.4267036e-01f,
  2.1562742e-05f, -7.747943e-05f, 2.7026463e-04f, -9.130565e-04f, 2.979303e-03f, -9.358486e-03f, 2.818501e-02f, -8.097713e-02f, 2.205057e-01f,
  1.1903374e-05f, -4.5043773e-05f, 1.658534e-04f, -5.9301837e-04f, 2.0542333e-03f, -6.8749087e-03f, 2.2155102e-02f, -6.846950e-02f, 2.0188755e-01f,
  6.760735e-06f, -2.6903208e-05f, 1.0438966e-04f, -3.942815e-04f, 1.4467282e-03f, -5.1450473e-03f, 1.7685467e-02f, -5.8563292e-02f, 1.8605493e-01f,
  3.9425563e-06f, -1.6474014e-05f, 6.7251516e-05f, -2.6782005e-04f, 1.0386922e-03f, -3.915463e-03f, 1.4313207e-02f, -5.0601967e-02f, 1.7244436e-01f,
  2.3561133e-06f, -1.0322921e-05f, 4.4264314e-05f, -1.8552228e-04f, 7.5893063e-04f, -3.0251967e-03f, 1.172790e-02f, -4.411946e-02f, 1.6063108e-01f,
  1.4404229e-06f, -6.607948e-06f, 2.9715502e-05f, -1.3084651e-04f, 5.634651e-04f, -2.3696774e-03f, 9.717011e-03f, -3.8778678e-02f, 1.5028973e-01f,
  8.9942165e-07f, -4.314296e-06f, 2.0315583e-05f, -9.382292e-05f, 4.2451057e-04f, -1.8795357e-03f, 8.132222e-03f, -3.4331664e-02f, 1.4116742e-01f,
  5.727669e-07f, -2.8688728e-06f, 1.41251685e-05f, -6.8307374e-05f, 3.2414342e-04f, -1.507860e-03f, 6.8682097e-03f, -3.0593155e-02f, 1.3306497e-01f,
  3.7149152e-07f, -1.9404583e-06f, 9.975472e-06f, -5.0434293e-05f, 2.5057644e-04f, -1.2223577e-03f, 5.848968e-03f, -2.742277e-02f, 1.2582359e-01f,
  2.450983e-07f, -1.3334371e-06f, 7.147540e-06f, -3.7724403e-05f, 1.9591798e-04f, -1.0004317e-03f, 5.018832e-03f, -2.4712747e-02f, 1.1931529e-01f,
  1.6430884e-07f, -9.299181e-07f, 5.190586e-06f, -2.855882e-05f, 1.5479601e-04f, -8.260276e-04f, 4.3364763e-03f, -2.2379365e-02f, 1.1343588e-01f,
  1.1180475e-07f, -6.574922e-07f, 3.8168664e-06f, -2.1862663e-05f, 1.2349675e-04f, -6.8757747e-04f, 3.770828e-03f, -2.035686e-02f, 1.08099736e-01f,
  7.714807e-08f, -4.7088741e-07f, 2.839612e-06f, -1.691102e-05f, 9.941558e-05f, -5.766363e-04f, 3.2982512e-03f, -1.8593054e-02f, 1.03235915e-01f,
  5.393564e-08f, -3.4132222e-07f, 2.135680e-06f, -1.32078285e-05f, 8.070107e-05f, -4.869631e-04f, 2.9005697e-03f, -1.704615e-02f, 9.8785155e-02f,
  3.817366e-08f, -2.5020944e-07f, 1.6226751e-06f, -1.04089495e-05f, 6.602060e-05f, -4.138934e-04f, 2.563665e-03f, -1.5682371e-02f, 9.469760e-02f,
  2.7331792e-08f, -1.8536701e-07f, 1.2447001e-06f, -8.272573e-06f, 5.4403612e-05f, -3.5390354e-04f, 2.2764665e-03f, -1.4474212e-02f, 9.093101e-02f,
  1.9783052e-08f, -1.386991e-07f, 9.633389e-07f, -6.626733e-06f, 4.513544e-05f, -3.0430526e-04f, 2.0302169e-03f, -1.3399091e-02f, 8.744942e-02f,
  1.4466614e-08f, -1.0475441e-07f, 7.5186443e-07f, -5.3477424e-06f, 3.7684385e-05f, -2.630284e-04f, 1.817932e-03f, -1.2438342e-02f, 8.422195e-02f,
  1.0681627e-08f, -7.9816715e-08f, 5.914664e-07f, -4.3456903e-06f, 3.165102e-05f, -2.2846498e-04f, 1.6339987e-03f, -1.1576439e-02f, 8.122202e-02f,
  7.959256e-09f, -6.132279e-08f, 4.6876187e-07f, -3.554558e-06f, 2.6732512e-05f, -1.9935553e-04f, 1.4738733e-03f, -1.080038e-02f, 7.8426585e-02f,
  5.9821463e-09f, -4.7485024e-08f, 3.7413065e-07f, -2.925411e-06f, 2.2697299e-05f, -1.747061e-04f, 1.3338522e-03f, -1.0099218e-02f, 7.581559e-02f,
  4.5330633e-09f, -3.7043637e-08f, 3.005900e-07f, -2.4216515e-06f, 1.9366862e-05f, -1.5372645e-04f, 1.2108979e-03f, -9.4636865e-03f, 7.337151e-02f,
  3.4617198e-09f, -2.9101932e-08f, 2.430246e-07f, -2.0156754e-06f, 1.6602518e-05f, -1.3578402e-04f, 1.1025042e-03f, -8.885897e-03f, 7.107894e-02f,
  2.6630893e-09f, -2.3015625e-08f, 1.9765432e-07f, -1.6864959e-06f, 1.4295742e-05f, -1.2036915e-04f, 1.0065908e-03f, -8.359104e-03f, 6.8924315e-02f,
  2.0630682e-09f, -1.8317634e-08f, 1.6166246e-07f, -1.4180348e-06f, 1.2361029e-05f, -1.0706871e-04f, 9.2142244e-04f, -7.877517e-03f, 6.689562e-02f,
  1.6088917e-09f, -1.4666448e-08f, 1.3293368e-07f, -1.1978855e-06f, 1.0730563e-05f, -9.554582e-05f, 8.4554387e-04f, -7.4361344e-03f, 6.4982206e-02f,
  1.2626611e-09f, -1.1810332e-08f, 1.09867344e-07f, -1.0164089e-06f, 9.350230e-06f, -8.552432e-05f, 7.777288e-04f, -7.0306296e-03f, 6.317457e-02f,
  9.969290e-10f, -9.562299e-09f, 9.124370e-08f, -8.6606684e-07f, 8.176591e-06f, -7.677656e-05f, 7.169393e-04f, -6.657236e-03f, 6.1464217e-02f,
  7.9165907e-10f, -7.7824245e-09f, 7.612687e-08f, -7.409279e-07f, 7.1745794e-06f, -6.911400e-05f, 6.6229294e-04f, -6.312667e-03f, 5.9843548e-02f,
  6.321143e-10f, -6.365264e-09f, 6.379412e-08f, -6.362968e-07f, 6.3157395e-06f, -6.237973e-05f, 6.130364e-04f, -5.994045e-03f, 5.830572e-02f,
  5.073768e-10f, -5.2308233e-09f, 5.3683888e-08f, -5.484363e-07f, 5.5768596e-06f, -5.6442583e-05f, 5.6852424e-04f, -5.6988406e-03f, 5.6844573e-02f,
  4.0930198e-10f, -4.318026e-09f, 4.535722e-08f, -4.7435495e-07f, 4.9389155e-06f, -5.1192404e-05f, 5.2820094e-04f, -5.424823e-03f, 5.5454537e-02f,
};

/* tgamma(x) on [1, 2], in powers of (x - 1.5). Highest power first. */
static const float cw__tgamma_1_2[13] CW__UNUSED = {
  7.4847164e-03f, -1.1218867e-02f, 1.0731902e-02f, -1.6036829e-02f,
  2.596033e-02f, -3.8185973e-02f, 5.860119e-02f, -7.750938e-02f,
  1.4464565e-01f, -1.0729524e-01f, 4.1481346e-01f, 3.2338403e-02f,
  8.8622695e-01f,
};

/* lgamma(x) / ((x - 1)(x - 2)) on [0.5, 1], in powers of (x - 0.75). Highest power first. */
static const float cw__lgr_05_1[13] CW__UNUSED = {
  1.6633953e+00f, -1.3452479e+00f, 7.5686187e-01f, -6.2421024e-01f,
  5.4632336e-01f, -4.5976093e-01f, 3.9191842e-01f, -3.419568e-01f,
  3.0726162e-01f, -2.8891137e-01f, 2.9408535e-01f, -3.523594e-01f,
  6.5049905e-01f,
};

/* lgamma(x) / ((x - 1)(x - 2)) on [1, 2], in powers of (x - 1.5). Highest power first. */
static const float cw__lgr_1_2[13] CW__UNUSED = {
  3.7721545e-04f, -6.071248e-04f, 6.762048e-04f, -1.1080558e-03f,
  1.9283782e-03f, -3.2207884e-03f, 5.446053e-03f, -9.424976e-03f,
  1.6797112e-02f, -3.130851e-02f, 6.291140e-02f, -1.459599e-01f,
  4.8312896e-01f,
};

/* lgamma(x) / ((x - 1)(x - 2)) on [2, 3], in powers of (x - 2.5). Highest power first. */
static const float cw__lgr_2_3[11] CW__UNUSED = {
  4.328513e-06f, -1.1748575e-05f, 2.9197803e-05f, -8.103041e-05f,
  2.2906484e-04f, -6.5866974e-04f, 1.949057e-03f, -6.018767e-03f,
  1.9905154e-02f, -7.466357e-02f, 3.7957716e-01f,
};

/* tanh(x) = x * P(x^2) for |x| < 0.55: coefficients of P. Highest power first. */
static const float cw__tanh_series[13] CW__UNUSED = {
  1.5918906e-05f, -3.9278322e-05f, 9.691538e-05f, -2.3912912e-04f,
  5.900274e-04f, -1.4558344e-03f, 3.592128e-03f, -8.863236e-03f,
  2.1869488e-02f, -5.3968254e-02f, 1.3333334e-01f, -3.3333334e-01f,
  1.000000e+00f,
};

/* asin(x) = x + x^3 * P(x^2) for |x| <= 0.5: coefficients of P. Highest power first. */
static const float cw__asin_series[13] CW__UNUSED = {
  5.7400377e-03f, 6.4472104e-03f, 7.312526e-03f, 8.390335e-03f,
  9.761609e-03f, 1.1551801e-02f, 1.3964844e-02f, 1.7352764e-02f,
  2.2372158e-02f, 3.0381944e-02f, 4.464286e-02f, 7.500000e-02f,
  1.6666667e-01f,
};

/* Constants: _H is the nearest float, _L the rest. */
#define CW__PI_H 3.1415927e+00f
#define CW__PI_L -8.742278e-08f
#define CW__PIO2_H 1.5707964e+00f
#define CW__PIO2_L -4.371139e-08f
#define CW__LN2_H 6.931472e-01f
#define CW__LN2_L -1.9046542e-09f
#define CW__INVLN2_H 1.442695e+00f
#define CW__INVLN2_L 1.925963e-08f
#define CW__INVLN10_H 4.342945e-01f
#define CW__INVLN10_L -1.010305e-08f
#define CW__TWO_THIRDS_H 6.666667e-01f
#define CW__TWO_THIRDS_L -1.9868216e-08f
#define CW__LN_SQRT_2PI_H 9.189385e-01f
#define CW__LN_SQRT_2PI_L 1.5634177e-08f
#define CW__LNPI_H 1.1447299e+00f
#define CW__LNPI_L 3.317301e-08f
#define CW__INVSQRTPI2_H 1.1283792e+00f
#define CW__INVSQRTPI2_L -5.8635383e-08f
#define CW__LN2_EXP_H 6.9314575e-01f /* 15 bits: k * this is exact */
#define CW__LN2_EXP_L 1.4286068e-06f
/* ---- END GENERATED math-tables ---- */

/* Device code: the classification macros as Clang built-ins, which the
 * device pass translates to bit tests (some C libraries define them with
 * double or long double arithmetic). */
#ifdef __CW_DEVICE__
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

#define CW__F static inline __host__ __device__
#define CW__O(x) cw__opaque(x)

/* ------------------------------------------------------------- exact helpers */
/* WGSL built-ins in device code; exact bit-level C on the host. */
#ifdef __CW_DEVICE__
CW__INTRINSIC("abs($0)") float cw__fabsf(float x);
CW__INTRINSIC("trunc($0)") float cw__truncf(float x);
CW__INTRINSIC("floor($0)") float cw__floorf(float x);
CW__INTRINSIC("round($0)") float cw__rintf(float x);
CW__INTRINSIC("ldexp($0, $1)") float cw__ldexpf(float x, int n);
CW__INTRINSIC("frexp($0).fract") float cw__frexp_m(float x);
CW__INTRINSIC("frexp($0).exp") int cw__frexp_e(float x);
CW__INTRINSIC("sqrt($0)") float cw__sqrt_approx(float x);
/* x, in a form the GPU compiler cannot see through. GPU drivers simplify
 * floating-point algebra ((a + b) - a becomes b), which WebGPU allows; the
 * float-float arithmetic below depends on exact rounding errors, so values
 * whose rounding matters pass through this. num_workgroups.x is below 2^31
 * (WebGPU allows at most 65535), so the OR adds nothing, but the compiler
 * cannot know that. */
CW__INTRINSIC("bitcast<f32>(bitcast<u32>($0) | (cw_num_workgroups.x >> 31u))") float cw__opaque(float x);
#else
static inline float cw__opaque(float x) { return x; } /* C compilers keep the order (without -ffast-math) */
static inline float cw__fabsf(float x) { return cw_u32_as_f32(cw_f32_as_u32(x) & 0x7fffffffu); }
static inline float cw__truncf(float x) {
  unsigned u = cw_f32_as_u32(x);
  int e = (int)((u >> 23) & 0xffu) - 127;
  if (e >= 23) return x;
  if (e < 0) return cw_u32_as_f32(u & 0x80000000u);
  return cw_u32_as_f32(u & ~(0x7fffffu >> e));
}
static inline float cw__floorf(float x) {
  float t = cw__truncf(x);
  return t > x ? t - 1.0f : t;
}
static inline float cw__rintf(float x) { /* ties to even, like WGSL round */
  if (!(cw__fabsf(x) < 8388608.0f)) return x;
  float c = x < 0.0f ? -8388608.0f : 8388608.0f;
  float r = (x + c) - c;
  return r == 0.0f ? x * 0.0f : r;
}
static inline float cw__ldexpf(float x, int n) {
  if (n > 127) { x *= 1.7014118e+38f; n -= 127; if (n > 127) { x *= 1.7014118e+38f; n -= 127; } }
  if (n < -126) { x *= 1.1754944e-38f; n += 126; if (n < -126) { x *= 1.1754944e-38f; n += 126; } }
  if (n > 127) n = 127;
  if (n < -126) n = -126;
  return x * cw_u32_as_f32((unsigned)(n + 127) << 23);
}
static inline int cw__frexp_e(float x) {
  unsigned u = cw_f32_as_u32(x);
  int e = (int)((u >> 23) & 0xffu);
  if (e == 0) {
    if ((u & 0x7fffffffu) == 0) return 0;
    return cw__frexp_e(x * 33554432.0f) - 25; /* subnormal */
  }
  return e - 126;
}
static inline float cw__frexp_m(float x) {
  if (x == 0.0f) return x;
  return cw__ldexpf(x, -cw__frexp_e(x));
}
static inline float cw__sqrt_approx(float x) { /* within a few ULP; refined by the caller */
  if (!(x > 0.0f)) return x == 0.0f ? x : (x - x) / (x - x);
  float y = cw_u32_as_f32(0x1fbd1df5u + (cw_f32_as_u32(x) >> 1));
  for (int i = 0; i < 4; ++i) y = 0.5f * (y + x / y);
  return y;
}
#endif

/* ------------------------------------------------------------- float-float */
/* A value hi + lo with |lo| <= ulp(hi) / 2: about 48 bits. The splits use bit
 * masks rather than Veltkamp's multiply, so a compiler fusing a multiply and
 * an add (which WGSL allows) cannot break them. */
typedef struct cw__ff { float hi, lo; } cw__ff;

CW__F cw__ff cw__ff_make(float hi, float lo) {
  cw__ff r;
  r.hi = hi;
  r.lo = lo;
  return r;
}
CW__F float cw__split(float a) { return cw_u32_as_f32(cw_f32_as_u32(a) & 0xfffff000u); }
/* a * b exactly. */
CW__F cw__ff cw__two_prod(float a, float b) {
  float p = cw__opaque(a * b);
  float ah = cw__split(a), al = a - ah, bh = cw__split(b), bl = b - bh;
  float e = CW__O(CW__O(CW__O(ah * bh - p) + ah * bl) + al * bh) + al * bl;
  return cw__ff_make(p, e);
}
/* a + b exactly. */
CW__F cw__ff cw__two_sum(float a, float b) {
  float s = cw__opaque(a + b);
  float bb = cw__opaque(s - a);
  return cw__ff_make(s, CW__O(a - CW__O(s - bb)) + (b - bb));
}
/* a + b exactly, given |a| >= |b|. */
CW__F cw__ff cw__fast_two_sum(float a, float b) {
  float s = cw__opaque(a + b);
  return cw__ff_make(s, b - CW__O(s - a));
}
CW__F cw__ff cw__ff_add(cw__ff a, cw__ff b) {
  cw__ff s = cw__two_sum(a.hi, b.hi);
  return cw__fast_two_sum(s.hi, s.lo + (a.lo + b.lo));
}
CW__F cw__ff cw__ff_mul(cw__ff a, cw__ff b) {
  cw__ff p = cw__two_prod(a.hi, b.hi);
  return cw__fast_two_sum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}
CW__F cw__ff cw__ff_mulf(cw__ff a, float b) {
  cw__ff p = cw__two_prod(a.hi, b);
  return cw__fast_two_sum(p.hi, p.lo + a.lo * b);
}
/* (a.hi + a.lo) / (b.hi + b.lo), rounded to float. */
CW__F float cw__ff_div(cw__ff a, cw__ff b) {
  float q = cw__opaque(a.hi / b.hi);
  cw__ff p = cw__two_prod(q, b.hi);
  float r = CW__O(CW__O(CW__O(a.hi - p.hi) - p.lo) + a.lo) - q * b.lo;
  return q + r / b.hi;
}
CW__F float cw__horner(const float *c, int n, float x) { /* c[0] x^(n-1) + ... + c[n-1] */
  float p = c[0];
  for (int i = 1; i < n; ++i) p = p * x + c[i];
  return p;
}

/* ------------------------------------------------------------- classification */
/* Bit tests: reliable for values loaded from memory; for computed values
 * WebGPU's finite-math rules apply. */
CW__F int cw__isnanf(float x) { return (cw_f32_as_u32(x) & 0x7fffffffu) > 0x7f800000u; }
CW__F int cw__isinff(float x) { return (cw_f32_as_u32(x) & 0x7fffffffu) == 0x7f800000u; }
CW__F int cw__isfinitef(float x) { return (cw_f32_as_u32(x) & 0x7fffffffu) < 0x7f800000u; }
CW__F int cw__signbitf(float x) { return (int)(cw_f32_as_u32(x) >> 31); }

/* ------------------------------------------------------------- exact functions */
/* Rounds half-way cases away from zero, as C's roundf. */
CW__F float cw__roundf(float x) {
  float t = cw__truncf(x);
  if (cw__fabsf(x - t) >= 0.5f) t += x < 0.0f ? -1.0f : 1.0f;
  return t;
}
CW__F float cw__fdimf(float x, float y) { return x > y ? x - y : 0.0f; }
CW__F float cw__nextafterf(float x, float y) {
  if (x == y) return y;
  if (x == 0.0f) return cw_u32_as_f32((cw_f32_as_u32(y) & 0x80000000u) | 1u);
  unsigned u = cw_f32_as_u32(x);
  u = ((x < y) == (x > 0.0f)) ? u + 1u : u - 1u;
  return cw_u32_as_f32(u);
}
/* x - n * y with n = trunc(x / y), computed exactly. */
CW__F float cw__fmodf(float x, float y) {
  float ax = cw__fabsf(x), ay = cw__fabsf(y);
  if (ay == 0.0f || !cw__isfinitef(x)) return x * 0.0f;
  int ey = cw__frexp_e(ay);
  for (int i = 0; i < 300 && ax >= ay; ++i) {
    float t = cw__ldexpf(ay, cw__frexp_e(ax) - ey);
    if (t > ax) t *= 0.5f;
    ax -= t; /* exact: t <= ax < 2t */
  }
  return x < 0.0f ? -ax : ax;
}
/* x - n * y with n = x / y rounded to nearest, ties to even; exact. */
CW__F float cw__remainderf(float x, float y) {
  float ay = cw__fabsf(y);
  float r = cw__fmodf(cw__fabsf(x), ay + ay);
  int odd = 0;
  if (r >= ay) {
    r -= ay;
    odd = 1;
  }
  if (r + r > ay || (r + r == ay && odd)) r -= ay;
  return x < 0.0f ? -r : r;
}

/* ------------------------------------------------------------- sqrt, div, hypot */
CW__F float cw_safe_divf(float a, float b) {
  float q = cw__opaque(a / b);
  cw__ff p = cw__two_prod(q, b);
  return q + CW__O(CW__O(a - p.hi) - p.lo) / b;
}
CW__F float cw_safe_sqrtf(float x) {
  if (!(x > 0.0f)) return cw__sqrt_approx(x);
  float scale = 1.0f;
  if (x > 8.507059e+37f) { x *= 0.25f; scale = 2.0f; }
  else if (x < 7.888609e-31f) { x *= 1.6777216e+07f; scale = 2.4414062e-04f; }
  float s = cw__opaque(cw__sqrt_approx(x));
  cw__ff p = cw__two_prod(s, s);
  return (s + CW__O(CW__O(x - p.hi) - p.lo) * (0.5f / s)) * scale;
}
CW__F float cw_safe_hypotf(float x, float y) {
  float a = cw__fabsf(x), b = cw__fabsf(y);
  if (a < b) { float t = a; a = b; b = t; }
  if (b == 0.0f || !cw__isfinitef(a)) return a;
  int e = cw__frexp_e(a);
  a = cw__ldexpf(a, -e);
  b = cw__ldexpf(b, -e);
  cw__ff s = cw__ff_add(cw__two_prod(a, a), cw__two_prod(b, b));
  float r = cw__opaque(cw__sqrt_approx(s.hi));
  cw__ff p = cw__two_prod(r, r);
  r += CW__O(CW__O(CW__O(s.hi - p.hi) - p.lo) + s.lo) * (0.5f / r);
  return cw__ldexpf(r, e);
}
CW__F float cw_safe_cbrtf(float x) {
  float ax = cw__fabsf(x);
  if (ax == 0.0f || !cw__isfinitef(x)) return x;
  float m = cw__frexp_m(ax);
  int e = cw__frexp_e(ax);
  int q = (e >= 0 ? e : e - 2) / 3, r = e - 3 * q;
  m = cw__ldexpf(m, r); /* m in [0.5, 4) */
  float y = 0.7f + 0.24f * m;
  for (int i = 0; i < 4; ++i) y = (y + y + m / (y * y)) * (1.0f / 3.0f);
  y = cw__opaque(y);
  cw__ff y2 = cw__two_prod(y, y);
  cw__ff y3 = cw__two_prod(y2.hi, y);
  y3.lo += y2.lo * y;
  y += CW__O(CW__O(m - y3.hi) - y3.lo) / (3.0f * y * y);
  y = cw__ldexpf(y, q);
  return x < 0.0f ? -y : y;
}

/* ------------------------------------------------------------- exp */
/* exp(r) - 1 - r for |r| <= 0.35 (Taylor to r^9). */
CW__F float cw__expm1_tail(float r) {
  float z = r * r;
  return z * (0.5f + r * (1.6666667e-01f + r * (4.1666668e-02f + r * (8.333334e-03f + r * (1.3888889e-03f +
              r * (1.984127e-04f + r * (2.4801588e-05f + r * 2.7557319e-06f)))))));
}
/* 2^k * exp(rh + rl), |rh| <= 0.35, as float-float. */
CW__F cw__ff cw__exp_core(float rh, float rl, int k) {
  float p = rh + cw__expm1_tail(rh);
  cw__ff y = cw__fast_two_sum(1.0f, p + rl * (1.0f + p));
  return cw__ff_make(cw__ldexpf(y.hi, k), cw__ldexpf(y.lo, k));
}
/* exp(xh + xl). */
CW__F cw__ff cw__exp_ff(float xh, float xl, int kadj) {
  if (xh < -104.0f) return cw__ff_make(0.0f, 0.0f);
  if (xh > 89.0f) xh = 89.0f; /* overflows: unspecified */
  float k = cw__rintf(xh * CW__INVLN2_H);
  float hi = xh - k * CW__LN2_EXP_H; /* exact */
  float lo = k * CW__LN2_EXP_L - xl;
  float rh = cw__opaque(hi - lo);
  return cw__exp_core(rh, CW__O(hi - rh) - lo, (int)k + kadj);
}
/* 2^(zh + zl). */
CW__F float cw__exp2_ff(float zh, float zl) {
  if (zh < -151.0f) return 0.0f;
  if (zh > 129.0f) zh = 129.0f;
  float k = cw__rintf(zh);
  cw__ff f = cw__fast_two_sum(zh - k, zl);
  cw__ff t = cw__two_prod(f.hi, CW__LN2_H);
  t = cw__fast_two_sum(t.hi, t.lo + (f.hi * CW__LN2_L + f.lo * CW__LN2_H));
  cw__ff y = cw__exp_core(t.hi, t.lo, (int)k);
  return y.hi + y.lo;
}
CW__F float cw_safe_expf(float x) {
  cw__ff y = cw__exp_ff(x, 0.0f, 0);
  return y.hi + y.lo;
}
CW__F float cw_safe_exp2f(float x) { return cw__exp2_ff(x, 0.0f); }
CW__F float cw_safe_expm1f(float x) {
  float ax = cw__fabsf(x);
  if (ax < 0.3465736f) return x + cw__expm1_tail(x);
  if (x < -17.4f) return -1.0f;
  if (x > 88.8f) x = 88.8f;
  float k = cw__rintf(x * CW__INVLN2_H);
  float hi = x - k * CW__LN2_EXP_H, lo = k * CW__LN2_EXP_L;
  float rh = cw__opaque(hi - lo), rl = CW__O(hi - rh) - lo;
  float p = rh + cw__expm1_tail(rh);
  float em = p + rl * (1.0f + p); /* exp(r) - 1 */
  int n = (int)k;
  float t = cw__ldexpf(1.0f, n);
  if (n > 24) return t * (1.0f + em) - 1.0f;
  return (t - 1.0f) + t * em; /* t - 1 and t * em are exact */
}

/* ------------------------------------------------------------- log */
/* log(x) for finite x > 0, as float-float accurate to about 2^-40. */
CW__F cw__ff cw__log_ff(float x) {
  float m = cw__frexp_m(x);
  int e = cw__frexp_e(x);
  if (m < 0.70710677f) {
    m += m;
    e -= 1;
  }
  float f = m - 1.0f; /* exact; log(x) = e log 2 + log1p(f) */
  /* s = f / (2 + f) as float-float; log1p(f) = 2s + 2s^3/3 + 2s^5/5 + ... */
  float dh = cw__opaque(2.0f + f), dl = CW__O(2.0f - dh) + f;
  float sh = cw__opaque(f / dh);
  cw__ff p = cw__two_prod(sh, dh);
  float sl = CW__O(CW__O(CW__O(f - p.hi) - p.lo) - sh * dl) / dh;
  cw__ff s2 = cw__two_prod(sh, sh);
  s2.lo += 2.0f * sh * sl;
  float z = s2.hi;
  cw__ff s3 = cw__two_prod(s2.hi, sh);
  s3.lo += s2.hi * sl + s2.lo * sh;
  cw__ff t = cw__ff_mul(s3, cw__ff_make(CW__TWO_THIRDS_H, CW__TWO_THIRDS_L)); /* 2s^3/3 */
  float tail = s3.hi * z * (0.4f + z * (2.857143e-01f + z * (2.2222222e-01f + z * (1.8181819e-01f +
               z * (1.5384616e-01f + z * 1.3333334e-01f)))));
  cw__ff h = cw__two_sum(sh + sh, t.hi);
  h = cw__fast_two_sum(h.hi, h.lo + ((sl + sl) + t.lo + tail));
  float fe = (float)e;
  cw__ff r = cw__two_sum(fe * CW__LN2_EXP_H, h.hi);
  return cw__fast_two_sum(r.hi, r.lo + (h.lo + fe * CW__LN2_EXP_L));
}
CW__F float cw_safe_logf(float x) {
  cw__ff l = cw__log_ff(x);
  return l.hi + l.lo;
}
CW__F float cw_safe_log2f(float x) {
  cw__ff l = cw__ff_mul(cw__log_ff(x), cw__ff_make(CW__INVLN2_H, CW__INVLN2_L));
  return l.hi + l.lo;
}
CW__F float cw_safe_log10f(float x) {
  cw__ff l = cw__ff_mul(cw__log_ff(x), cw__ff_make(CW__INVLN10_H, CW__INVLN10_L));
  return l.hi + l.lo;
}
CW__F float cw_safe_log1pf(float x) {
  float u = cw__opaque(1.0f + x);
  if (u == 1.0f) return x;
  float c = u > 2.0f ? 1.0f - CW__O(u - x) : x - CW__O(u - 1.0f); /* 1 + x = u + c exactly */
  cw__ff l = cw__log_ff(u);
  return l.hi + (l.lo + c / u);
}
/* x^y. For x < 0, y must be an integer. */
CW__F float cw_safe_powf(float x, float y) {
  if (y == 0.0f || x == 1.0f) return 1.0f;
  float ax = cw__fabsf(x);
  int neg = x < 0.0f && cw__fabsf(y) < 16777216.0f && ((int)y & 1);
  if (ax == 0.0f) return y > 0.0f ? (neg ? x : 0.0f) : 1.0f / ax;
  cw__ff l = cw__ff_mul(cw__log_ff(ax), cw__ff_make(CW__INVLN2_H, CW__INVLN2_L));
  cw__ff z = cw__ff_mulf(l, y);
  float r = cw__exp2_ff(z.hi, z.lo);
  return neg ? -r : r;
}

/* ------------------------------------------------------------- trig */
typedef struct cw__red { float hi, lo; int q; } cw__red;

/* x = (4n + q) pi/2 + r with |r| <= pi/4 (plus rounding): r as float-float.
 * Exact for every finite x: x is multiplied by 2/pi in 24-bit pieces, each
 * product exact as float-float, removing whole quadrants as they appear. */
CW__F cw__red cw__rem_pio2(float x) {
  cw__red R;
  float ax = cw__fabsf(x);
  if (ax <= 0.7853982f) {
    R.hi = x;
    R.lo = 0.0f;
    R.q = 0;
    return R;
  }
  int E = cw__frexp_e(ax) - 24; /* ax = M 2^E, M a 24-bit integer */
  int j0 = E <= 1 ? 0 : (E - 1 + 23) / 24 - 1;
  float sh = 0.0f, sl = 0.0f, q = 0.0f;
  for (int j = j0; j < j0 + 5; ++j) {
    cw__ff p = cw__two_prod(cw__ldexpf(ax, -24 * (j + 1)), cw__two_over_pi[j]);
    float ih = cw__rintf(p.hi), il = cw__rintf(p.lo);
    p.hi -= ih;
    p.lo -= il;
    q += (ih - 4.0f * cw__floorf(ih * 0.25f)) + (il - 4.0f * cw__floorf(il * 0.25f));
    cw__ff s = cw__two_sum(sh, p.hi);
    s = cw__fast_two_sum(s.hi, s.lo + (sl + p.lo));
    float is = cw__rintf(s.hi);
    q += is;
    s = cw__fast_two_sum(s.hi - is, s.lo);
    sh = s.hi;
    sl = s.lo;
  }
  cw__ff r = cw__ff_mul(cw__ff_make(sh, sl), cw__ff_make(CW__PIO2_H, CW__PIO2_L));
  int qi = (int)(q - 4.0f * cw__floorf(q * 0.25f));
  if (x < 0.0f) {
    R.hi = -r.hi;
    R.lo = -r.lo;
    R.q = (4 - qi) & 3;
  } else {
    R.hi = r.hi;
    R.lo = r.lo;
    R.q = qi & 3;
  }
  return R;
}
/* sin(rh + rl) and cos(rh + rl) for |rh| <= pi/4, as float-float. */
CW__F cw__ff cw__sin_k(float rh, float rl) {
  float z = rh * rh;
  float p = z * rh * (-1.6666667e-01f + z * (8.333334e-03f + z * (-1.984127e-04f + z * (2.7557319e-06f +
            z * (-2.5052108e-08f + z * 1.6059044e-10f)))));
  return cw__fast_two_sum(rh, p + rl * (1.0f - 0.5f * z));
}
CW__F cw__ff cw__cos_k(float rh, float rl) {
  cw__ff z = cw__two_prod(rh, rh);
  float hh = 0.5f * z.hi, hl = 0.5f * z.lo;
  float w = cw__opaque(1.0f - hh);
  float zz = z.hi;
  float q = zz * zz * (4.1666668e-02f + zz * (-1.3888889e-03f + zz * (2.4801588e-05f + zz * (-2.7557319e-07f +
            zz * 2.0876756e-09f))));
  return cw__fast_two_sum(w, CW__O(CW__O(CW__O(1.0f - w) - hh) - hl) + (q - rh * rl));
}
CW__F float cw_safe_sinf(float x) {
  cw__red r = cw__rem_pio2(x);
  cw__ff v = (r.q & 1) ? cw__cos_k(r.hi, r.lo) : cw__sin_k(r.hi, r.lo);
  float s = v.hi + v.lo;
  return (r.q & 2) ? -s : s;
}
CW__F float cw_safe_cosf(float x) {
  cw__red r = cw__rem_pio2(x);
  cw__ff v = (r.q & 1) ? cw__sin_k(r.hi, r.lo) : cw__cos_k(r.hi, r.lo);
  float c = v.hi + v.lo;
  return ((r.q + 1) & 2) ? -c : c;
}
CW__F void cw_safe_sincosf(float x, float *s, float *c) {
  cw__red r = cw__rem_pio2(x);
  cw__ff sv = cw__sin_k(r.hi, r.lo), cv = cw__cos_k(r.hi, r.lo);
  float sn = sv.hi + sv.lo, cs = cv.hi + cv.lo;
  float S = (r.q & 1) ? cs : sn, C = (r.q & 1) ? sn : cs;
  *s = (r.q & 2) ? -S : S;
  *c = ((r.q + 1) & 2) ? -C : C;
}
CW__F float cw_safe_tanf(float x) {
  cw__red r = cw__rem_pio2(x);
  cw__ff sv = cw__sin_k(r.hi, r.lo), cv = cw__cos_k(r.hi, r.lo);
  if (r.q & 1) return -cw__ff_div(cv, sv);
  return cw__ff_div(sv, cv);
}
/* sin(pi x), cos(pi x): exact reduction, as x - n/2 is exact. */
CW__F float cw__sinpi(float x) {
  float k = cw__rintf(x + x);
  float f = x - 0.5f * k; /* |f| <= 1/4 */
  cw__ff a = cw__ff_mulf(cw__ff_make(CW__PI_H, CW__PI_L), f);
  int q = (int)(k - 4.0f * cw__floorf(k * 0.25f));
  cw__ff v = (q & 1) ? cw__cos_k(a.hi, a.lo) : cw__sin_k(a.hi, a.lo);
  float s = v.hi + v.lo;
  return (q & 2) ? -s : s;
}

/* ------------------------------------------------------------- inverse trig */
/* atan(t) for 0 <= t <= 1, as float-float. */
CW__F cw__ff cw__atan01(float t) {
  float base_h = 0.0f, base_l = 0.0f, u = t;
  if (t > 0.41421357f) { /* atan(t) = pi/4 + atan((t - 1) / (t + 1)) */
    u = cw_safe_divf(t - 1.0f, t + 1.0f);
    base_h = 0.5f * CW__PIO2_H;
    base_l = 0.5f * CW__PIO2_L;
  }
  float z = u * u;
  float p = u * z * (-3.3333334e-01f + z * (0.2f + z * (-1.4285715e-01f + z * (1.1111111e-01f + z * (-9.090909e-02f +
            z * (7.692308e-02f + z * (-6.6666670e-02f + z * (5.882353e-02f + z * (-5.263158e-02f +
            z * (4.7619049e-02f + z * -4.347826e-02f))))))))));
  cw__ff a = cw__fast_two_sum(u, p);
  if (base_h == 0.0f) return a;
  cw__ff s = cw__two_sum(base_h, a.hi);
  return cw__fast_two_sum(s.hi, s.lo + (a.lo + base_l));
}
CW__F float cw_safe_atanf(float x) {
  float ax = cw__fabsf(x);
  cw__ff a;
  if (ax > 1.0f) {
    cw__ff b = cw__atan01(cw_safe_divf(1.0f, ax));
    cw__ff s = cw__two_sum(CW__PIO2_H, -b.hi);
    a = cw__fast_two_sum(s.hi, s.lo + (CW__PIO2_L - b.lo));
  } else {
    a = cw__atan01(ax);
  }
  float r = a.hi + a.lo;
  return x < 0.0f ? -r : r;
}
CW__F float cw_safe_atan2f(float y, float x) {
  float ax = cw__fabsf(x), ay = cw__fabsf(y);
  cw__ff a;
  if (ay == 0.0f && ax == 0.0f) {
    a = cw__ff_make(0.0f, 0.0f);
  } else if (ay <= ax) {
    a = cw__atan01(cw_safe_divf(ay, ax));
  } else {
    cw__ff b = cw__atan01(cw_safe_divf(ax, ay));
    cw__ff s = cw__two_sum(CW__PIO2_H, -b.hi);
    a = cw__fast_two_sum(s.hi, s.lo + (CW__PIO2_L - b.lo));
  }
  if (x < 0.0f) {
    cw__ff s = cw__two_sum(CW__PI_H, -a.hi);
    a = cw__fast_two_sum(s.hi, s.lo + (CW__PI_L - a.lo));
  }
  float r = a.hi + a.lo;
  return y < 0.0f ? -r : r;
}
/* asin(s) - s for |s| <= 0.5, given z = s * s. */
CW__F float cw__asin_tail(float s, float z) {
  return s * z * cw__horner(cw__asin_series, 13, z);
}
/* 2 asin(sqrt(z)) for 0 <= z <= 0.25, as float-float. */
CW__F cw__ff cw__two_asin_sqrt(float z) {
  float sh = cw_safe_sqrtf(z);
  cw__ff p = cw__two_prod(sh, sh);
  float sl = CW__O(CW__O(z - p.hi) - p.lo) * (0.5f / sh);
  cw__ff a = cw__fast_two_sum(sh, sl + cw__asin_tail(sh, z));
  return cw__ff_make(2.0f * a.hi, 2.0f * a.lo);
}
CW__F float cw_safe_asinf(float x) {
  float ax = cw__fabsf(x), r;
  if (ax <= 0.5f) {
    r = ax + cw__asin_tail(ax, ax * ax);
  } else { /* asin(x) = pi/2 - 2 asin(sqrt((1 - x) / 2)) */
    cw__ff b = cw__two_asin_sqrt((1.0f - ax) * 0.5f);
    cw__ff s = cw__two_sum(CW__PIO2_H, -b.hi);
    r = s.hi + (s.lo + (CW__PIO2_L - b.lo));
  }
  return x < 0.0f ? -r : r;
}
CW__F float cw_safe_acosf(float x) {
  float ax = cw__fabsf(x);
  if (ax <= 0.5f) { /* pi/2 - asin(x) */
    float a = x + cw__asin_tail(x, x * x);
    cw__ff s = cw__two_sum(CW__PIO2_H, -a);
    return s.hi + (s.lo + CW__PIO2_L);
  }
  cw__ff b = cw__two_asin_sqrt((1.0f - ax) * 0.5f);
  if (x > 0.0f) return b.hi + b.lo;
  cw__ff s = cw__two_sum(CW__PI_H, -b.hi); /* pi - 2 asin(sqrt((1 + x) / 2)) */
  return s.hi + (s.lo + (CW__PI_L - b.lo));
}

/* ------------------------------------------------------------- hyperbolic */
CW__F float cw_safe_sinhf(float x) {
  float ax = cw__fabsf(x), r;
  if (ax < 1.0f) {
    float z = ax * ax;
    r = ax + ax * z * (1.6666667e-01f + z * (8.333334e-03f + z * (1.984127e-04f + z * (2.7557319e-06f +
                       z * (2.5052108e-08f + z * (1.6059044e-10f + z * 7.6471636e-13f))))));
  } else if (ax < 9.0f) {
    cw__ff e = cw__exp_ff(ax, 0.0f, -1); /* e^x / 2 */
    float inv = 0.25f / (e.hi + e.lo);        /* e^-x / 2 */
    r = e.hi + (e.lo - inv);
  } else {
    cw__ff e = cw__exp_ff(ax, 0.0f, -1);
    r = e.hi + e.lo;
  }
  return x < 0.0f ? -r : r;
}
CW__F float cw_safe_coshf(float x) {
  float ax = cw__fabsf(x);
  cw__ff e = cw__exp_ff(ax, 0.0f, -1); /* e^x / 2 */
  if (ax >= 9.0f) return e.hi + e.lo;
  float inv = cw_safe_divf(0.25f, e.hi + e.lo);
  cw__ff s = cw__fast_two_sum(e.hi, inv);
  return s.hi + (s.lo + e.lo);
}
CW__F float cw_safe_tanhf(float x) {
  float ax = cw__fabsf(x), r;
  if (ax < 0.55f) {
    r = ax * cw__horner(cw__tanh_series, 13, ax * ax);
  } else if (ax < 9.1f) { /* 1 - 2 / (e^2x + 1) */
    cw__ff e = cw__exp_ff(ax + ax, 0.0f, 0);
    cw__ff d = cw__two_sum(e.hi, 1.0f);
    d = cw__fast_two_sum(d.hi, d.lo + e.lo);
    float t = cw__ff_div(cw__ff_make(2.0f, 0.0f), d);
    r = 1.0f - t;
  } else {
    r = 1.0f;
  }
  return x < 0.0f ? -r : r;
}
CW__F float cw_safe_asinhf(float x) {
  float ax = cw__fabsf(x), r;
  if (ax < 2.4414062e-04f) {
    r = ax;
  } else if (ax < 2.0f) { /* log1p(x + x^2 / (1 + sqrt(1 + x^2))) */
    float z = ax * ax;
    r = cw_safe_log1pf(ax + cw_safe_divf(z, 1.0f + cw_safe_sqrtf(1.0f + z)));
  } else if (ax < 4096.0f) {
    r = cw_safe_logf(ax + cw_safe_sqrtf(ax * ax + 1.0f));
  } else {
    cw__ff l = cw__log_ff(ax);
    r = l.hi + (l.lo + CW__LN2_H);
  }
  return x < 0.0f ? -r : r;
}
CW__F float cw_safe_acoshf(float x) {
  if (x < 2.0f) { /* log1p(t + sqrt(2t + t^2)), t = x - 1 */
    float t = x - 1.0f;
    return cw_safe_log1pf(t + cw_safe_sqrtf(t + t + t * t));
  }
  if (x < 4096.0f) return cw_safe_logf(x + cw_safe_sqrtf(x * x - 1.0f));
  cw__ff l = cw__log_ff(x);
  return l.hi + (l.lo + CW__LN2_H);
}
CW__F float cw_safe_atanhf(float x) {
  float ax = cw__fabsf(x), r;
  if (ax < 0.5f) r = 0.5f * cw_safe_log1pf(ax + ax + cw_safe_divf(2.0f * ax * ax, 1.0f - ax));
  else r = 0.5f * cw_safe_log1pf(cw_safe_divf(ax + ax, 1.0f - ax));
  return x < 0.0f ? -r : r;
}

/* ------------------------------------------------------------- erf, erfc */
/* erfc(x) for x >= 0: exp(-x^2) * g(x), g tabulated. */
CW__F float cw__erfc_pos(float x) {
  if (x >= 10.0f) return 0.0f;
  int i = (int)(x * (1.0f / CW__ERFC_W));
  float t = x - (CW__ERFC_LO + CW__ERFC_W * ((float)i + 0.5f));
  float g = cw__horner(&cw__erfc_g[i * (CW__ERFC_DEG + 1)], CW__ERFC_DEG + 1, t);
  cw__ff x2 = cw__two_prod(x, x);
  cw__ff e = cw__exp_ff(-x2.hi, -x2.lo, 0);
  return (e.hi + e.lo) * g;
}
CW__F float cw_safe_erff(float x) {
  float ax = cw__fabsf(x), r;
  if (ax < 1.0f) { /* 2/sqrt(pi) * sum (-1)^n x^(2n+1) / (n! (2n+1)) */
    float z = ax * ax;
    float p = z * (-3.3333334e-01f + z * (1.0e-01f + z * (-2.3809524e-02f + z * (4.6296297e-03f +
              z * (-7.5757578e-04f + z * (1.0683761e-04f + z * (-1.3227513e-05f + z * (1.4589169e-06f +
              z * (-1.4503853e-07f + z * (1.3122532e-08f + z * -1.0892725e-09f))))))))));
    cw__ff k = cw__ff_mulf(cw__ff_make(CW__INVSQRTPI2_H, CW__INVSQRTPI2_L), ax);
    r = k.hi + (k.lo + k.hi * p);
  } else {
    r = 1.0f - cw__erfc_pos(ax);
  }
  return x < 0.0f ? -r : r;
}
CW__F float cw_safe_erfcf(float x) {
  if (x >= 0.0f) return cw__erfc_pos(x);
  return 2.0f - cw__erfc_pos(-x);
}

/* ------------------------------------------------------------- gamma */
/* lgamma(x) = (x - 1)(x - 2) r(x) for 0.5 <= x <= 3. */
CW__F float cw__lgamma_05_3(float x) {
  float r;
  if (x < 1.0f) r = cw__horner(cw__lgr_05_1, 13, x - 0.75f);
  else if (x < 2.0f) r = cw__horner(cw__lgr_1_2, 13, x - 1.5f);
  else r = cw__horner(cw__lgr_2_3, 11, x - 2.5f);
  return ((x - 1.0f) * (x - 2.0f)) * r;
}
/* (x - 0.5) log x - x + log sqrt(2 pi) + 1/(12x) - ..., for x >= 8. */
CW__F cw__ff cw__stirling(float x) {
  cw__ff l = cw__log_ff(x);
  cw__ff a = cw__ff_mulf(l, x - 0.5f);
  a = cw__ff_add(a, cw__ff_make(-x, 0.0f));
  a = cw__ff_add(a, cw__ff_make(CW__LN_SQRT_2PI_H, CW__LN_SQRT_2PI_L));
  float w = 1.0f / x, w2 = w * w;
  float s = w * (8.3333336e-02f + w2 * (-2.7777778e-03f + w2 * (7.936508e-04f + w2 * -5.952381e-04f)));
  return cw__fast_two_sum(a.hi, a.lo + s);
}
CW__F float cw__lgamma_pos(float x) {
  if (x >= 8.0f) {
    cw__ff s = cw__stirling(x);
    return s.hi + s.lo;
  }
  if (x >= 3.0f) { /* lgamma(t) + log((t)(t+1)...(x-1)), t in [2, 3) */
    float t = x;
    cw__ff p = cw__ff_make(1.0f, 0.0f);
    while (t >= 3.0f) {
      t -= 1.0f;
      p = cw__ff_mulf(p, t);
    }
    cw__ff l = cw__log_ff(p.hi);
    return cw__lgamma_05_3(t) + (l.hi + (l.lo + p.lo / p.hi));
  }
  if (x >= 0.5f) return cw__lgamma_05_3(x);
  /* lgamma(x + 1) - log(x) */
  float r = cw__horner(cw__lgr_1_2, 13, x - 0.5f);
  cw__ff l = cw__log_ff(x);
  return (x * (x - 1.0f)) * r - l.hi - l.lo;
}
CW__F float cw_safe_lgammaf(float x) {
  if (x > 0.0f) return cw__lgamma_pos(x);
  /* reflection: log(pi / |sin(pi x)|) - lgamma(1 - x), with
   * lgamma(1 - x) = log(-x) + lgamma(-x) for x <= -0.5 */
  float s = cw__fabsf(cw__sinpi(x));
  cw__ff l = cw__log_ff(s);
  float g;
  if (x > -0.5f) {
    g = cw__lgamma_pos(1.0f - x);
  } else {
    cw__ff lx = cw__log_ff(-x);
    g = cw__lgamma_pos(-x) + (lx.hi + lx.lo);
  }
  return (CW__LNPI_H - l.hi) + (CW__LNPI_L - l.lo) - g;
}
/* Gamma(x) for x >= 0.5. */
CW__F float cw__tgamma_pos(float x) {
  if (x >= 10.0f) {
    if (x > 35.5f) x = 35.5f; /* overflows: unspecified */
    cw__ff s = cw__stirling(x);
    cw__ff e = cw__exp_ff(s.hi, s.lo, 0);
    return e.hi + e.lo;
  }
  if (x < 1.0f) return cw_safe_divf(cw__horner(cw__tgamma_1_2, 13, x - 0.5f), x);
  float t = x;
  cw__ff p = cw__ff_make(1.0f, 0.0f);
  while (t >= 2.0f) {
    t -= 1.0f;
    p = cw__ff_mulf(p, t);
  }
  float g = cw__horner(cw__tgamma_1_2, 13, t - 1.5f);
  cw__ff r = cw__ff_mulf(p, g);
  return r.hi + r.lo;
}
CW__F float cw_safe_tgammaf(float x) {
  if (x >= 0.5f) return cw__tgamma_pos(x);
  if (x > 0.0f) return cw_safe_divf(cw__horner(cw__tgamma_1_2, 13, x - 0.5f), x); /* Gamma(x + 1) / x */
  /* reflection: pi / (sin(pi x) Gamma(1 - x)), with Gamma(1 - x) = -x Gamma(-x)
   * for x <= -0.5, as 1 - x is not exact */
  cw__ff d;
  if (x > -0.5f) d = cw__ff_make(cw__tgamma_pos(1.0f - x), 0.0f);
  else d = cw__ff_mulf(cw__two_prod(-x, cw__tgamma_pos(-x)), 1.0f);
  d = cw__ff_mulf(d, cw__sinpi(x));
  return cw__ff_div(cw__ff_make(CW__PI_H, CW__PI_L), d);
}

#endif /* CWUA_H */

/* ================================================================
 * Implementation: the runtime. cwuacc compiles this part (with
 * CWUA_IMPLEMENTATION and _GNU_SOURCE defined) and links it into programs.
 * ================================================================ */
#ifdef CWUA_IMPLEMENTATION
#ifndef CWUA_IMPLEMENTED
#define CWUA_IMPLEMENTED

#if !defined(_GNU_SOURCE) && !defined(__EMSCRIPTEN__)
#  error "the CWUA implementation is compiled by cwuacc, with _GNU_SOURCE defined"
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
#include <link.h>
#include <sys/mman.h>
#include <ucontext.h>
#endif

/* ------------------------------------------------------------- runtime
 * Declarations shared by the runtime's sections below. */

#define CW__SV(s) ((WGPUStringView){(s), WGPU_STRLEN})

/* One device allocation: a fake address range backed by one GPU buffer. */
typedef struct cw__alloc {
  uintptr_t addr;
  size_t size;      /* requested size */
  WGPUBuffer buf;   /* size rounded up to a multiple of 4 */
} cw__alloc;

struct cw_context {
  int host;              /* a CPU context (the cpu section): no WebGPU objects */
  struct cw__pool *pool; /* its thread pool */
  WGPUInstance instance;
  WGPUAdapter adapter;
  WGPUDevice device;
  WGPUQueue queue;
  int owns_device;
  WGPULimits limits;
  int immediates; /* pass argument blocks as immediates when they fit */
  int f16;        /* the device has shader-f16 */
  int std_uniform; /* WGSL uniform_buffer_standard_layout is available */
  pthread_mutex_t lock; /* guards everything below and all use of the device */

  /* Device addresses: a reserved, inaccessible range of host address space,
   * handed out in increasing order, so `allocs` stays sorted by address. */
  uintptr_t va_base, va_next, va_end;
  cw__alloc *allocs;
  size_t nallocs, cap_allocs;

  /* Validation errors from asynchronous work are collected through error
   * scopes. The futures are waited for, and the first error reported, at the
   * next synchronizing call. */
  WGPUFuture *pending;
  size_t npending, cap_pending;
  /* Reusable staging buffers for device-to-host copies (MapRead). */
  struct { WGPUBuffer buf; uint64_t size; } staging[8];
  unsigned nstaging;

  cw_result sticky;
  char sticky_msg[1024];
  int lost;
  int destroying;

  /* Command encoders (the cwua section): the threads' states holding an
   * encoder for this context, and the automatic submit limit (0: none). */
  struct cw__cmd_state *cmd_states;
  uint64_t submit_commands;

  /* Device printf and assert (the print section). */
  WGPUBuffer print_buf;
  uint64_t print_size;
  int print_dirty;   /* work that may print was submitted since the last drain */
  int assert_failed; /* sticky until cw_get_last_error */
  char assert_msg[1024];

  int float32_filterable; /* r32float etc. can be filtered */
  WGPUBindGroupLayout empty_bgl; /* for unused bind groups of render pipelines */
  WGPUBindGroup empty_bg;
  struct cw__texture *textures; /* every cw_texture, freed with the context */
  /* The registry: cw_texture views (cw__texture.view) to their textures, an
   * open-addressing table of reg_cap (a power of two) slots. */
  struct cw__texture **reg;
  size_t reg_cap, reg_n;
  int validate; /* CWUA_VALIDATE=1: check raw handles against their parameters */
  struct cw__rpipe *rpipes; /* render pipeline cache (the render section) */
};

/* ------------------------------------------------------------- textures */
typedef struct cw__view {
  WGPUTextureViewDimension dim;
  WGPUTextureAspect aspect;
  int single_mip;
  WGPUTextureView view;
} cw__view;

/* A cw_texture: its handles and what the runtime knows about it. */
struct cw__texture {
  struct cw__texture *next;
  cw_context *ctx;
  WGPUTexture tex;
  WGPUTextureView view;          /* the cw_texture's view (the registry key) */
  int owned;                     /* created by cw_texture_create (destroyed with it) */
  struct cw__texture *parent;    /* cw_texture_view */
  int nchildren;
  WGPUTextureFormat format;      /* view format */
  WGPUTextureDimension dim;
  uint32_t width, height, depth_or_layers; /* of mip level 0 of the whole texture */
  uint32_t base_mip, mip_count, base_layer, layer_count, samples;
  WGPUTextureUsage usage;
  cw__view views[8];             /* other views, made for parameters and attachments */
  unsigned nviews;
};

/* Format facts. kind: 'f' filterable float, 'u' unfilterable float, 's'
 * sint, 'i' uint, 'd' depth, 'D' depth-stencil, 'S' stencil. */
typedef struct cw__format {
  WGPUTextureFormat format;
  const char *name;
  unsigned bytes, bw, bh;
  char kind;
  unsigned char renderable, storage;
  unsigned char depth_bytes; /* copyable depth aspect size, 0 if none */
} cw__format;
const cw__format *cw__format_info(WGPUTextureFormat f);
const cw__format *cw__format_by_name(const char *name);
/* A view of t for binding to a parameter or as an attachment. Caller holds
 * the lock. NULL with the error set on failure. */
WGPUTextureView cw__texture_view(cw_context *c, struct cw__texture *t, WGPUTextureViewDimension dim,
                                WGPUTextureAspect aspect, int single_mip);
/* The cw_texture whose view v is, or NULL for other views. Caller holds the
 * lock. */
struct cw__texture *cw__registry_find(cw_context *c, WGPUTextureView v);
void cw__free_textures(cw_context *c);

/* ------------------------------------------------------------- binding */
/* A kernel's or shader's arguments resolved for one launch or draw. */
typedef struct cw__handle {
  WGPUTextureView view;
  WGPUSampler sampler;
  unsigned type; /* WGPUTextureSampleType or WGPUSamplerBindingType */
} cw__handle;

typedef struct cw__bound_stage {
  const cw__kernel *k;
  unsigned nbind;
  cw__alloc *bound[CW__MAX_BINDINGS];
  const char *elem_of[CW__MAX_BINDINGS];
  unsigned binding_of[CW__MAX_BINDINGS];
  unsigned char readonly[CW__MAX_BINDINGS];
  unsigned nh;
  cw__handle h[CW__MAX_HANDLES];
  unsigned nvb;
  struct { WGPUBuffer buf; uint64_t off, size; } vb[CW__MAX_VERTEX_BUFFERS];
  unsigned nxb;        /* explicitly bound buffers (CW__P_EXPLICIT) */
  struct { const cw__param *p; WGPUBuffer buf; uint64_t off, size; } xb[CW__MAX_BINDINGS];
  unsigned nub;        /* uniform buffers made by cw__make_groups */
  WGPUBuffer ub[CW__MAX_BINDINGS + 1];
  unsigned char *args; /* k->args_size bytes */
  int imm;             /* argument block as immediates */
  int args_storage;    /* else in a read-only storage buffer, not a uniform one */
  char key[512];       /* binding pattern, handle types, immediates */
} cw__bound_stage;

/* Resolves pointer and handle arguments and fills s (args: a buffer of
 * k->args_size bytes). Caller holds the lock. */
cw_result cw__resolve_stage(cw_context *c, const cw__kernel *k, void *const *ptrs, const void *args_in,
                             void *const *handles, int allow_imm, cw__bound_stage *s, unsigned char *args);

/* A compiled kernel or shader for one binding key. */
typedef struct cw__compiled {
  struct cw__compiled *next;
  cw_context *ctx;
  char key[512];
  WGPUShaderModule mod;
  WGPUComputePipeline pipe; /* compute */
  WGPUBindGroupLayout bgl[4]; /* by group (NULL where the stage binds nothing) */
  unsigned ngroups;           /* compute: groups in the pipeline layout */
  int print;                  /* binds the print buffer (CW__PRINT) */
} cw__compiled;
cw__compiled *cw__get_module(cw_context *c, cw__bound_stage *s, cw_result *r);
/* Bind groups for s by group (NULL where m has no layout); uniform buffers
 * they need are kept in s. cw__release_groups releases both after encoding. */
void cw__make_groups(cw_context *c, cw__bound_stage *s, cw__compiled *m, WGPUBindGroup out[4]);
void cw__release_groups(cw__bound_stage *s, WGPUBindGroup bg[4]);
/* The empty bind group layout and bind group, for gaps between groups. */
void cw__ensure_empty(cw_context *c);

/* Sets this thread's error message and returns r. */
cw_result cw__fail(cw_result r, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
/* Current context or NULL (with the error set). */
cw_context *cw__current(cw_result *r);
/* Blocks until f completes. */
cw_result cw__wait(cw_context *c, WGPUFuture f);
/* Error scopes around asynchronous work. */
void cw__push_scope(cw_context *c);
void cw__pop_scope_async(cw_context *c);
cw_result cw__pop_scope_now(cw_context *c, cw_result on_error, const char *cw__what);
/* Waits for pending scopes; returns and clears the first asynchronous error. */
cw_result cw__flush_errors(cw_context *c);

/* the print section */
void cw__register_fmts(const cw__module *m);
WGPUBuffer cw__print_buffer(cw_context *c);
/* Prints the records in the print buffer; returns CW_ERROR_DEVICE_ASSERT
 * while an assert failure is sticky. Caller holds the lock. */
cw_result cw__print_drain(cw_context *c);

/* the memory section */
/* Copies n bytes at off of src to dst, waiting. Caller holds the lock. */
cw_result cw__read_bytes(cw_context *c, WGPUBuffer src, uint64_t off, void *dst, size_t n);
cw__alloc *cw__lookup(cw_context *c, const void *p, size_t *offset);
void cw__free_all(cw_context *c);
/* Starts a device-to-host copy of n bytes at off: copies the surrounding
 * 4-aligned range into a staging buffer and requests a mapping. The data
 * starts at *skip in the mapped range. Caller holds the lock. */
WGPUFuture cw__start_read(cw_context *c, WGPUBuffer src, uint64_t off, size_t n, WGPUBuffer *staging,
                         uint64_t *skip, WGPUBufferMapCallbackInfo ci);
/* Returns a staging buffer to the pool (unmapping it first). */
void cw__put_staging(cw_context *c, WGPUBuffer b);
void cw__free_staging(cw_context *c);

/* the devlink section: builds the WGSL module for a kernel or shader and one binding
 * pattern (s). Returns a malloc'ed string or NULL (error set). */
char *cw__link_module(const cw__bound_stage *s);
/* The cw__flags of a kernel and every item it uses. Returns 0 on success
 * (error set otherwise). */
int cw__kernel_flags(const cw__kernel *k, unsigned *flags);

WGPUBuffer cw__get_staging(cw_context *c, uint64_t n);

/* the launch section */
void cw__release_pipelines(cw_context *c);
void cw__set_launch_result(cw_result r);
void cw__dump_wgsl(const cw__kernel *k, const char *key, const char *wgsl);
/* the render section */
void cw__release_render(cw_context *c);
/* Inside cw_draw (a kernel was passed as a shader): records the error and
 * returns 1. */
int cw__in_draw(const cw__kernel *k);
/* the cpu section: CPU contexts */
cw_result cw__host_launch(cw_context *c, const cw__kernel *k, const void *frame, cw_dim3 g);
cw_result cw__host_malloc(cw_context *c, void **dptr, size_t size);
void cw__host_free_all(cw_context *c);
void cw__host_destroy(cw_context *c);
#ifdef __EMSCRIPTEN__
int cw__js_can_block(void);
#endif
/* the cwua section: the thread's pending command encoder and current
 * render pass. Launches, uploads, device copies and draws are recorded into
 * the pending encoder (or the program's, cw_set_command_encoder); calls that
 * need submitted work submit it first. */
/* What makes two draws' targets the same (compared bytewise). */
typedef struct cw__tkey {
  WGPUTextureView color[CW_MAX_COLOR_ATTACHMENTS], resolve[CW_MAX_COLOR_ATTACHMENTS];
  uint32_t slice[CW_MAX_COLOR_ATTACHMENTS];
  int discard[CW_MAX_COLOR_ATTACHMENTS];
  WGPUTextureView depth;
  int depth_ro, stencil_ro, depth_discard;
} cw__tkey;
typedef struct cw__rpass {
  cw_context *ctx;
  WGPURenderPassEncoder pass;
  int begun;                  /* CWUA's implicit pass (else the program's) */
  int vp_set, sc_set;         /* a draw set the viewport or scissor */
  cw__tkey key;
  unsigned ncolor;
  WGPUTextureFormat color[CW_MAX_COLOR_ATTACHMENTS];
  WGPUTextureFormat depth;
  uint32_t samples;
} cw__rpass;
/* A pending clear (cw_texture_clear, cw_clear_depth). */
typedef struct cw__clear {
  WGPUTextureView key, att; /* the view given, and the one attached (both referenced) */
  int depth;
  WGPUColor color;
  float d;
  uint32_t stencil;
  WGPUTextureFormat format;
} cw__clear;
typedef struct cw__cmd_state {
  cw_context *ctx;              /* the context of the encoder and render pass */
  WGPUCommandEncoder enc;       /* CWUA's pending encoder, or the program's */
  int program;                  /* enc is the program's */
  WGPUComputePassEncoder cpass; /* a compute pass left open in CWUA's encoder */
  cw__rpass *rp;                /* the current render pass */
  cw__clear *clears;            /* pending clears */
  unsigned nclears, cap_clears;
  uint64_t commands;            /* recorded since the last submit */
  struct cw__cmd_state *next;   /* in ctx->cmd_states while enc is set */
} cw__cmd_state;
static _Thread_local cw__cmd_state cw__cmd;
enum { CW__CMD_USE, CW__CMD_RECORD, CW__CMD_SYNC };
/* Before a call on c (caller holds c's lock). A pending encoder of another
 * context is submitted first. CW__CMD_RECORD: the call records commands, an
 * error while a render pass is current. CW__CMD_SYNC: the call needs
 * submitted work: the pending encoder is submitted, and it is an error while
 * a render pass or the program's encoder is current. */
cw_result cw__cmd_prep(cw_context *c, int how, const char *what);
/* The encoder to record into: the program's, or the pending one (created if
 * needed), with its open compute pass ended. Caller holds the lock. */
WGPUCommandEncoder cw__cmd_encoder(cw_context *c);
/* After recording a command: counts it, and submits at the limits. */
void cw__cmd_done(cw_context *c);
void cw__cmd_end_compute(void);
/* Ends CWUA's implicit render pass. */
void cw__cmd_end_pass(void);
/* Records the pending clears (the render section). Caller holds the lock. */
void cw__cmd_flush_clears(cw_context *c);
/* The encoder (created if needed), passes left as they are. */
WGPUCommandEncoder cw__cmd_raw_encoder(cw_context *c);
/* Submits this thread's pending encoder of c. Caller holds the lock. */
void cw__cmd_submit(cw_context *c);
/* A copy-source buffer holding n bytes of data (rounded up to 4), filled
 * by a queue write: for copies recorded into the program's encoder. */
WGPUBuffer cw__upload_buffer(cw_context *c, const void *data, uint64_t n);
/* Recorded commands of c may still be unsubmitted (on this or another
 * thread), so freed resources are released without being destroyed. */
static inline int cw__cmd_pending(cw_context *c) {
  return c->cmd_states || (cw__cmd.ctx == c && (cw__cmd.rp || cw__cmd.nclears));
}
/* Drops every thread's encoder and render pass of c (context teardown). */
void cw__cmd_drop_all(cw_context *c);
void cw__submit_limit_from_env(cw_context *c);

/* For APIs that need a GPU context. */
#define CW__NEED_GPU(c, what)                                                                              \
  do {                                                                                                     \
    if ((c)->host) return cw__fail(CW_ERROR_UNSUPPORTED, "%s is not supported on a CPU context", what);     \
  } while (0)

/* ------------------------------------------------------------- runtime: cwua
 * errors, contexts and synchronization. */

static _Thread_local char cw__tls_msg[2048];
static _Thread_local cw_context *cw__tls_ctx;

/* ------------------------------------------------------------- errors */
cw_result cw__fail(cw_result r, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(cw__tls_msg, sizeof cw__tls_msg, fmt, ap);
  va_end(ap);
  return r;
}

const char *cw_get_error_string(void) { return cw__tls_msg; }

const char *cw_result_name(cw_result r) {
  switch (r) {
  case CW_SUCCESS: return "CW_SUCCESS";
  case CW_NOT_READY: return "CW_NOT_READY";
  case CW_ERROR_INVALID_VALUE: return "CW_ERROR_INVALID_VALUE";
  case CW_ERROR_OUT_OF_MEMORY: return "CW_ERROR_OUT_OF_MEMORY";
  case CW_ERROR_NO_CONTEXT: return "CW_ERROR_NO_CONTEXT";
  case CW_ERROR_NO_DEVICE: return "CW_ERROR_NO_DEVICE";
  case CW_ERROR_LIMIT_EXCEEDED: return "CW_ERROR_LIMIT_EXCEEDED";
  case CW_ERROR_UNSUPPORTED: return "CW_ERROR_UNSUPPORTED";
  case CW_ERROR_INVALID_KERNEL: return "CW_ERROR_INVALID_KERNEL";
  case CW_ERROR_VALIDATION: return "CW_ERROR_VALIDATION";
  case CW_ERROR_DEVICE_LOST: return "CW_ERROR_DEVICE_LOST";
  case CW_ERROR_INTERNAL: return "CW_ERROR_INTERNAL";
  case CW_ERROR_DEVICE_ASSERT: return "CW_ERROR_DEVICE_ASSERT";
  }
  return "CW_ERROR_UNKNOWN";
}

/* ------------------------------------------------------------- waiting */
#ifdef __EMSCRIPTEN__
/* Under JSPI, wasm can only block below an export that JS called through
 * WebAssembly.promising (such as main). cwua_jspi.js (linked by cwuacc)
 * counts active promising calls; blocking with none active would trap with a
 * bare SuspendError, so report it clearly instead. */
EM_JS(int, cw__js_can_block, (void), {
  return typeof cwPromisingDepth === 'undefined' || cwPromisingDepth > 0;
});
#endif

cw_result cw__wait(cw_context *c, WGPUFuture f) {
#ifdef __EMSCRIPTEN__
  if (!cw__js_can_block()) {
    fprintf(stderr, "cwua: error: a blocking CWUA call (device-to-host copy, synchronize, event wait or first "
                    "launch of a kernel) was made outside main under JSPI, for example in an "
                    "emscripten_set_main_loop callback. Block only below main, or build with -sASYNCIFY.\n");
    abort();
  }
#endif
  WGPUFutureWaitInfo w = {f, 0};
  WGPUWaitStatus s = wgpuInstanceWaitAny(c->instance, 1, &w, UINT64_MAX);
  if (s == WGPUWaitStatus_Success) return CW_SUCCESS;
  /* An instance created without the TimedWaitAny feature only supports
   * zero timeouts: poll. */
  for (;;) {
    w.completed = 0;
    s = wgpuInstanceWaitAny(c->instance, 1, &w, 0);
    if (s == WGPUWaitStatus_Success) return CW_SUCCESS;
    if (s != WGPUWaitStatus_TimedOut) return cw__fail(CW_ERROR_INTERNAL, "wgpuInstanceWaitAny failed (%d)", (int)s);
    sched_yield();
  }
}

static void cw__on_pop(WGPUPopErrorScopeStatus st, WGPUErrorType type, WGPUStringView msg, void *u1, void *u2) {
  cw_context *c = u1;
  if (type == WGPUErrorType_NoError || st != WGPUPopErrorScopeStatus_Success) return;
  if (c->sticky != CW_SUCCESS) return; /* keep the first error */
  c->sticky = type == WGPUErrorType_OutOfMemory ? CW_ERROR_OUT_OF_MEMORY : CW_ERROR_VALIDATION;
  snprintf(c->sticky_msg, sizeof c->sticky_msg, "%.*s", (int)msg.length, msg.data);
  (void)u2;
}

void cw__push_scope(cw_context *c) {
  wgpuDevicePushErrorScope(c->device, WGPUErrorFilter_OutOfMemory);
  wgpuDevicePushErrorScope(c->device, WGPUErrorFilter_Validation);
}

static void cw__pop2(cw_context *c, WGPUFuture out[2]) {
  WGPUPopErrorScopeCallbackInfo ci = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = cw__on_pop;
  ci.userdata1 = c;
  out[0] = wgpuDevicePopErrorScope(c->device, ci);
  out[1] = wgpuDevicePopErrorScope(c->device, ci);
}

void cw__pop_scope_async(cw_context *c) {
  if (c->npending + 2 > c->cap_pending) {
    size_t n = c->cap_pending ? 2 * c->cap_pending : 64;
    WGPUFuture *p = realloc(c->pending, n * sizeof *p);
    if (!p) { /* cannot track: wait now instead */
      WGPUFuture f[2];
      cw__pop2(c, f);
      cw__wait(c, f[0]);
      cw__wait(c, f[1]);
      return;
    }
    c->pending = p;
    c->cap_pending = n;
  }
  cw__pop2(c, c->pending + c->npending);
  c->npending += 2;
}

cw_result cw__flush_errors(cw_context *c) {
  for (size_t i = 0; i < c->npending; ++i) cw__wait(c, c->pending[i]);
  c->npending = 0;
  if (c->lost) return cw__fail(CW_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  if (c->sticky != CW_SUCCESS) {
    cw_result r = cw__fail(c->sticky, "%s", c->sticky_msg);
    c->sticky = CW_SUCCESS;
    return r;
  }
  return CW_SUCCESS;
}

cw_result cw__pop_scope_now(cw_context *c, cw_result on_error, const char *cw__what) {
  /* Report earlier asynchronous errors first; they happened before this. */
  cw_result r = cw__flush_errors(c);
  WGPUFuture f[2];
  cw__pop2(c, f);
  cw__wait(c, f[0]);
  cw__wait(c, f[1]);
  if (r != CW_SUCCESS) return r;
  if (c->sticky != CW_SUCCESS) {
    r = cw__fail(c->sticky == CW_ERROR_OUT_OF_MEMORY ? CW_ERROR_OUT_OF_MEMORY : on_error, "%s: %s", cw__what,
                c->sticky_msg);
    c->sticky = CW_SUCCESS;
  }
  return r;
}

/* ------------------------------------------------------------- contexts */
cw_context *cw__current(cw_result *r) {
  if (!cw__tls_ctx)
    *r = cw__fail(CW_ERROR_NO_CONTEXT, "no current CWUA context on this thread (call cw_init_default)");
  return cw__tls_ctx;
}

void cw_set_context(cw_context *ctx) { cw__tls_ctx = ctx; }
cw_context *cw_get_context(void) { return cw__tls_ctx; }

static void cw__on_lost(WGPUDevice const *d, WGPUDeviceLostReason reason, WGPUStringView msg, void *u1, void *u2) {
  cw_context *c = u1;
  /* Destroyed counts as lost (someone destroyed the device under us) unless
   * cw_context_destroy is doing it. */
  if (reason == WGPUDeviceLostReason_CallbackCancelled || c->destroying) return;
  c->lost = 1;
  snprintf(c->sticky_msg, sizeof c->sticky_msg, "%.*s", (int)msg.length, msg.data);
  (void)d; (void)u2;
}

#ifdef __EMSCRIPTEN__
/* wasm32: device addresses lie above the largest size linear memory can grow
 * to, where every access traps. */
static int cw__reserve_va(cw_context *c) {
  uint64_t max = ((uint64_t)emscripten_get_heap_max() + 0xffff) & ~(uint64_t)0xffff;
  uint64_t end = 0xffff0000u;
  if (max + ((uint64_t)64 << 20) > end) return 0; /* need at least 64 MiB of addresses */
  c->va_base = c->va_next = (uintptr_t)max;
  c->va_end = (uintptr_t)end;
  return 1;
}
static void cw__release_va(cw_context *c) { (void)c; }
#else
/* Address space for fake device pointers. 1 TiB is far more than any GPU
 * holds; MAP_NORESERVE costs nothing until touched, and it never is. */
#define CW__VA_SIZE ((uintptr_t)1 << 40)
static int cw__reserve_va(cw_context *c) {
  void *va = mmap(NULL, CW__VA_SIZE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (va == MAP_FAILED) return 0;
  c->va_base = c->va_next = (uintptr_t)va;
  c->va_end = c->va_base + CW__VA_SIZE;
  return 1;
}
static void cw__release_va(cw_context *c) { munmap((void *)c->va_base, CW__VA_SIZE); }
#endif

static cw_result cw__ctx_finish(cw_context *c, cw_context **out) {
  if (!cw__reserve_va(c))
    return cw__fail(CW_ERROR_OUT_OF_MEMORY, "cannot reserve address space for device pointers"
#ifdef __EMSCRIPTEN__
                   " (on wasm32 they live above the maximum memory size; build with -sMAXIMUM_MEMORY of 3GB or less)"
#endif
    );
  c->queue = wgpuDeviceGetQueue(c->device);
  c->limits = (WGPULimits)WGPU_LIMITS_INIT;
  wgpuDeviceGetLimits(c->device, &c->limits);
  c->immediates = wgpuInstanceHasWGSLLanguageFeature(c->instance, WGPUWGSLLanguageFeatureName_ImmediateAddressSpace) &&
                  c->limits.maxImmediateSize != WGPU_LIMIT_U32_UNDEFINED && c->limits.maxImmediateSize >= 16 &&
                  !getenv("CWUA_NO_IMMEDIATES");
  c->f16 = wgpuDeviceHasFeature(c->device, WGPUFeatureName_ShaderF16);
  c->std_uniform =
      wgpuInstanceHasWGSLLanguageFeature(c->instance, WGPUWGSLLanguageFeatureName_UniformBufferStandardLayout) &&
      !getenv("CWUA_NO_STD_UNIFORM");
  c->float32_filterable = wgpuDeviceHasFeature(c->device, WGPUFeatureName_Float32Filterable);
  const char *validate = getenv("CWUA_VALIDATE");
  c->validate = validate && *validate && strcmp(validate, "0") != 0;
  cw__submit_limit_from_env(c);
  pthread_mutex_init(&c->lock, NULL);
  cw__tls_ctx = c;
  if (out) *out = c;
  return CW_SUCCESS;
}

typedef struct {
  int done;
  WGPUAdapter adapter;
  WGPUDevice device;
  char msg[512];
} cw__request;

static void cw__on_adapter(WGPURequestAdapterStatus s, WGPUAdapter a, WGPUStringView m, void *u1, void *u2) {
  cw__request *q = u1;
  q->adapter = s == WGPURequestAdapterStatus_Success ? a : NULL;
  if (!q->adapter) snprintf(q->msg, sizeof q->msg, "%.*s", (int)m.length, m.data);
  (void)u2;
}
static void cw__on_device(WGPURequestDeviceStatus s, WGPUDevice d, WGPUStringView m, void *u1, void *u2) {
  cw__request *q = u1;
  q->device = s == WGPURequestDeviceStatus_Success ? d : NULL;
  if (!q->device) snprintf(q->msg, sizeof q->msg, "%.*s", (int)m.length, m.data);
  (void)u2;
}

/* CWUA_ADAPTER=cpu on Linux: the prebuilt Dawn has no SwiftShader fallback
 * adapter, so point the Vulkan loader at Mesa's lavapipe driver instead.
 * Done once per process, before any instance exists. If the user already
 * chose Vulkan drivers, their choice stands. Returns 0 if neither applies. */
static int cw__cpu_by_env;
static void cw__choose_lavapipe(void) {
#ifdef __EMSCRIPTEN__
  return; /* the browser (or node) chooses its own drivers */
#endif
  if (getenv("VK_ICD_FILENAMES") || getenv("VK_DRIVER_FILES")) {
    cw__cpu_by_env = 1;
    return;
  }
  static const char *const paths[] = {"/usr/share/vulkan/icd.d/lvp_icd.json",
                                      "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
                                      "/usr/local/share/vulkan/icd.d/lvp_icd.json",
                                      "/etc/vulkan/icd.d/lvp_icd.json", NULL};
  for (int i = 0; paths[i]; ++i)
    if (access(paths[i], R_OK) == 0) {
      setenv("VK_DRIVER_FILES", paths[i], 1);
      cw__cpu_by_env = 1;
      return;
    }
}
static int cw__select_lavapipe(void) {
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, cw__choose_lavapipe);
  return cw__cpu_by_env;
}

/* Serializes device creation and teardown across contexts. The NVIDIA
 * Vulkan driver (620.x) can deadlock when vkDestroyDevice runs concurrently
 * on several threads while Vulkan-using threads exit, and the Vulkan loader
 * can crash in vkGetDeviceProcAddr (or corrupt a mutex) when one thread
 * creates a device while another destroys one. Both are rare and cost
 * nothing to avoid. */
static pthread_mutex_t cw__device_lock = PTHREAD_MUTEX_INITIALIZER;

static cw_result cw__init_default(cw_context **out);
cw_result cw_init_default(cw_context **out) {
  pthread_mutex_lock(&cw__device_lock);
  cw_result r = cw__init_default(out);
  pthread_mutex_unlock(&cw__device_lock);
  return r;
}

static cw_result cw__init_default(cw_context **out) {
  WGPURequestAdapterOptions ao = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
  ao.powerPreference = WGPUPowerPreference_HighPerformance;
  const char *sel = getenv("CWUA_ADAPTER");
  if (sel && *sel) {
    if (!strcasecmp(sel, "low-power")) ao.powerPreference = WGPUPowerPreference_LowPower;
    else if (!strcasecmp(sel, "host")) return cw_init_host(out);
    else if (!strcasecmp(sel, "cpu")) {
      if (!cw__select_lavapipe()) ao.forceFallbackAdapter = 1;
    } else if (strcasecmp(sel, "high-performance"))
      return cw__fail(CW_ERROR_INVALID_VALUE, "CWUA_ADAPTER=%s: expected high-performance, low-power, cpu or host", sel);
  }

  cw_context *c = calloc(1, sizeof *c);
  if (!c) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  WGPUInstanceFeatureName feats[] = {WGPUInstanceFeatureName_TimedWaitAny};
  WGPUInstanceDescriptor id = WGPU_INSTANCE_DESCRIPTOR_INIT;
  id.requiredFeatureCount = 1;
  id.requiredFeatures = feats;
  c->instance = wgpuCreateInstance(&id);
  if (!c->instance) {
    free(c);
    return cw__fail(CW_ERROR_NO_DEVICE, "cannot create a WebGPU instance");
  }
  cw__request q = {0};
  WGPURequestAdapterCallbackInfo ac = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
  ac.mode = WGPUCallbackMode_WaitAnyOnly;
  ac.callback = cw__on_adapter;
  ac.userdata1 = &q;
  cw__wait(c, wgpuInstanceRequestAdapter(c->instance, &ao, ac));
  if (!q.adapter) {
    wgpuInstanceRelease(c->instance);
    free(c);
    return cw__fail(CW_ERROR_NO_DEVICE, "no WebGPU adapter%s%s", q.msg[0] ? ": " : "", q.msg);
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
    return cw__fail(CW_ERROR_NO_DEVICE, "no WebGPU adapter (only Dawn's null backend is available)");
  }

  /* Ask for everything the adapter offers: more storage buffers per kernel,
   * larger bindings and buffers. */
  WGPULimits lim = WGPU_LIMITS_INIT;
  wgpuAdapterGetLimits(c->adapter, &lim);
  lim.nextInChain = NULL;
  WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
  dd.label = CW__SV("cwua");
  dd.requiredLimits = &lim;
  /* Request the optional features CWUA programs can use whenever they are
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
      WGPUFeatureName_DualSourceBlending, WGPUFeatureName_ClipDistances};
  WGPUFeatureName dfeats[sizeof want / sizeof *want];
  size_t nfeats = 0;
  for (size_t i = 0; i < sizeof want / sizeof *want; ++i)
    if (wgpuAdapterHasFeature(c->adapter, want[i])) dfeats[nfeats++] = want[i];
  dd.requiredFeatureCount = nfeats;
  dd.requiredFeatures = dfeats;
  dd.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
  dd.deviceLostCallbackInfo.callback = cw__on_lost;
  dd.deviceLostCallbackInfo.userdata1 = c;
  WGPURequestDeviceCallbackInfo dc = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
  dc.mode = WGPUCallbackMode_WaitAnyOnly;
  dc.callback = cw__on_device;
  dc.userdata1 = &q;
  cw__wait(c, wgpuAdapterRequestDevice(c->adapter, &dd, dc));
  if (!q.device) {
    wgpuAdapterRelease(c->adapter);
    wgpuInstanceRelease(c->instance);
    free(c);
    return cw__fail(CW_ERROR_NO_DEVICE, "cannot create a WebGPU device: %s", q.msg);
  }
  c->device = q.device;
  c->owns_device = 1;
  if (getenv("CWUA_DEBUG")) {
    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    wgpuAdapterGetInfo(c->adapter, &info);
    fprintf(stderr, "cwua: adapter: %.*s (%.*s), backend %d, type %d\n", (int)info.device.length, info.device.data,
            (int)info.description.length, info.description.data, (int)info.backendType, (int)info.adapterType);
    wgpuAdapterInfoFreeMembers(info);
  }
  cw_result r = cw__ctx_finish(c, out);
  if (r != CW_SUCCESS) {
    wgpuDeviceRelease(c->device);
    wgpuAdapterRelease(c->adapter);
    wgpuInstanceRelease(c->instance);
    free(c);
  }
  return r;
}

cw_result cw_context_create(WGPUDevice device, cw_context **out) {
  if (!device) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_context_create: device is NULL");
  cw_context *c = calloc(1, sizeof *c);
  if (!c) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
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
  cw_result r = cw__ctx_finish(c, out);
  if (r != CW_SUCCESS) {
    wgpuInstanceRelease(c->instance);
    if (c->adapter) wgpuAdapterRelease(c->adapter);
    wgpuDeviceRelease(c->device);
    free(c);
  }
  return r;
}

WGPUDevice cw_context_get_device(cw_context *c) { return c ? c->device : NULL; }

void cw_context_destroy(cw_context *c) {
  if (!c) return;
  if (c->host) {
    if (cw__tls_ctx == c) cw__tls_ctx = NULL;
    cw__host_destroy(c);
    pthread_mutex_lock(&c->lock);
    cw__free_all(c);
    pthread_mutex_unlock(&c->lock);
    pthread_mutex_destroy(&c->lock);
    free(c);
    return;
  }
  cw_context *prev = cw__tls_ctx;
  cw__tls_ctx = c;
  cw_device_synchronize();
  cw__tls_ctx = prev == c ? NULL : prev;
  pthread_mutex_lock(&cw__device_lock);
  pthread_mutex_lock(&c->lock);
  c->destroying = 1;
  cw__cmd_drop_all(c);
  cw__release_render(c);
  cw__release_pipelines(c);
  cw__free_textures(c);
  cw__free_all(c);
  cw__free_staging(c);
  if (c->print_buf) wgpuBufferRelease(c->print_buf);
  free(c->pending);
  wgpuQueueRelease(c->queue);
  if (c->owns_device) wgpuDeviceDestroy(c->device);
  wgpuDeviceRelease(c->device);
  if (c->adapter) wgpuAdapterRelease(c->adapter);
  wgpuInstanceRelease(c->instance);
  cw__release_va(c);
  pthread_mutex_unlock(&c->lock);
  pthread_mutex_unlock(&cw__device_lock);
  pthread_mutex_destroy(&c->lock);
  free(c);
}

/* ------------------------------------------------------------- sync */
static void cw__on_done(WGPUQueueWorkDoneStatus s, WGPUStringView m, void *u1, void *u2) {
  (void)s; (void)m; (void)u1; (void)u2;
}

cw_result cw_device_synchronize(void) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  if ((r = cw__cmd_prep(c, CW__CMD_SYNC, "cw_device_synchronize")) != CW_SUCCESS) {
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  if (c->host) {
    r = cw__flush_errors(c);
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  WGPUQueueWorkDoneCallbackInfo ci = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = cw__on_done;
  r = cw__wait(c, wgpuQueueOnSubmittedWorkDone(c->queue, ci));
  if (r == CW_SUCCESS) r = cw__flush_errors(c);
  cw_result pr = cw__print_drain(c); /* printed even after an error */
  if (r == CW_SUCCESS) r = pr;
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* ------------------------------------------------------------- frames */
#ifdef __EMSCRIPTEN__
EM_ASYNC_JS(void, cw__js_wait_frame, (void), {
  await new Promise(function(r) {
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(function() { r(); });
    else setTimeout(r, 0);
  });
});
#endif

cw_result cw_wait_frame(void) {
  cw_context *fc = cw__tls_ctx;
  if (fc && cw__cmd.ctx == fc) { /* the frame's work is submitted first */
    if (cw__cmd.rp && !cw__cmd.rp->begun)
      return cw__fail(CW_ERROR_INVALID_VALUE, "cw_wait_frame: the program's render pass is current");
    pthread_mutex_lock(&fc->lock);
    cw__cmd_submit(fc);
    pthread_mutex_unlock(&fc->lock);
  }
#ifdef __EMSCRIPTEN__
  if (!cw__js_can_block()) {
    fprintf(stderr, "cwua: error: cw_wait_frame was called outside main under JSPI (for example in an "
                    "emscripten_set_main_loop callback, which is already called once per frame).\n");
    abort();
  }
  cw__js_wait_frame();
#else
  cw_context *c = cw__tls_ctx;
  if (c && !c->host) wgpuInstanceProcessEvents(c->instance);
#endif
  return CW_SUCCESS;
}

/* ------------------------------------------------------------- command encoders */
static pthread_key_t cw__cmd_key;
static pthread_once_t cw__cmd_once = PTHREAD_ONCE_INIT;

static void cw__cmd_unlink(cw__cmd_state *st) {
  for (cw__cmd_state **p = &st->ctx->cmd_states; *p; p = &(*p)->next)
    if (*p == st) {
      *p = st->next;
      break;
    }
  st->next = NULL;
}

/* Releases st's encoder and render pass without submitting. */
static void cw__cmd_release(cw__cmd_state *st) {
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
    cw__cmd_unlink(st);
    wgpuCommandEncoderRelease(st->enc);
  }
  memset(st, 0, sizeof *st);
}

/* A thread's pending work is submitted when it exits. */
static void cw__cmd_thread_exit(void *p) {
  cw__cmd_state *st = p;
  cw_context *c = st->ctx;
  if (!c) return;
  pthread_mutex_lock(&c->lock);
  if (st == &cw__cmd && !c->lost) cw__cmd_submit(c); /* runs on the exiting thread */
  cw__cmd_release(st);
  pthread_mutex_unlock(&c->lock);
}
static void cw__cmd_make_key(void) { pthread_key_create(&cw__cmd_key, cw__cmd_thread_exit); }

void cw__submit_limit_from_env(cw_context *c) {
  const char *n = getenv("CWUA_SUBMIT_COMMANDS");
  c->submit_commands = n ? strtoull(n, NULL, 0) : 0;
}

void cw__cmd_end_compute(void) {
  if (!cw__cmd.cpass) return;
  wgpuComputePassEncoderEnd(cw__cmd.cpass);
  wgpuComputePassEncoderRelease(cw__cmd.cpass);
  cw__cmd.cpass = NULL;
}

void cw__cmd_end_pass(void) {
  cw__rpass *p = cw__cmd.rp;
  if (!p || !p->begun) return;
  wgpuRenderPassEncoderEnd(p->pass);
  wgpuRenderPassEncoderRelease(p->pass);
  free(p);
  cw__cmd.rp = NULL;
}

void cw__cmd_submit(cw_context *c) {
  if (cw__cmd.ctx != c || cw__cmd.program || (cw__cmd.rp && !cw__cmd.rp->begun)) return;
  cw__cmd_end_pass();
  if (cw__cmd.nclears) cw__cmd_flush_clears(c);
  if (!cw__cmd.enc) {
    cw__cmd.ctx = NULL;
    return;
  }
  cw__cmd_end_compute();
  cw__push_scope(c);
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(cw__cmd.enc, NULL);
  wgpuQueueSubmit(c->queue, 1, &cb);
  wgpuCommandBufferRelease(cb);
  cw__pop_scope_async(c);
  cw__cmd_unlink(&cw__cmd);
  wgpuCommandEncoderRelease(cw__cmd.enc);
  memset(&cw__cmd, 0, sizeof cw__cmd);
}

cw_result cw__cmd_prep(cw_context *c, int how, const char *what) {
  cw_context *o = cw__cmd.ctx;
  if (o && o != c) { /* the thread's encoder belongs to another context */
    if ((cw__cmd.rp && !cw__cmd.rp->begun) || cw__cmd.program)
      return cw__fail(CW_ERROR_INVALID_VALUE, "%s: a render pass or the program's command encoder of another context "
                                              "is current on this thread", what);
    pthread_mutex_lock(&o->lock);
    cw__cmd_submit(o);
    pthread_mutex_unlock(&o->lock);
  }
  if (how == CW__CMD_USE) return CW_SUCCESS;
  if (cw__cmd.rp && !cw__cmd.rp->begun)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s: the program's render pass is current (end it, and clear it with "
                                            "cw_set_render_pass(NULL, NULL))", what);
  if (how == CW__CMD_SYNC) {
    if (cw__cmd.program)
      return cw__fail(CW_ERROR_INVALID_VALUE, "%s needs submitted work, but the program's command encoder is current: "
                                              "submit it and clear it with cw_set_command_encoder(NULL) first", what);
    cw__cmd_submit(c);
  }
  return CW_SUCCESS;
}

WGPUCommandEncoder cw__cmd_encoder(cw_context *c) {
  cw__cmd_end_pass();
  if (cw__cmd.nclears) cw__cmd_flush_clears(c);
  cw__cmd_raw_encoder(c);
  cw__cmd_end_compute();
  return cw__cmd.enc;
}

WGPUCommandEncoder cw__cmd_raw_encoder(cw_context *c) {
  if (!cw__cmd.enc) {
    WGPUCommandEncoderDescriptor d = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
    d.label = CW__SV("cwua command encoder");
    cw__cmd.enc = wgpuDeviceCreateCommandEncoder(c->device, &d);
    cw__cmd.ctx = c;
    cw__cmd.next = c->cmd_states;
    c->cmd_states = &cw__cmd;
    pthread_once(&cw__cmd_once, cw__cmd_make_key);
    pthread_setspecific(cw__cmd_key, &cw__cmd);
  }
  return cw__cmd.enc;
}

void cw__cmd_done(cw_context *c) {
  if (cw__cmd.program) return;
  cw__cmd.commands++;
  if (c->submit_commands && cw__cmd.commands >= c->submit_commands)
    cw__cmd_submit(c); /* (not while the program's render pass is current) */
}

WGPUBuffer cw__upload_buffer(cw_context *c, const void *data, uint64_t n) {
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

void cw__cmd_drop_all(cw_context *c) {
  while (c->cmd_states) cw__cmd_release(c->cmd_states);
  if (cw__cmd.ctx == c) cw__cmd_release(&cw__cmd); /* a render pass without an encoder */
}

cw_result cw_submit(void) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  r = cw__cmd_prep(c, CW__CMD_USE, "cw_submit");
  if (r == CW_SUCCESS && cw__cmd.rp && !cw__cmd.rp->begun)
    r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_submit: the program's render pass is current");
  else if (r == CW_SUCCESS && cw__cmd.program)
    r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_submit: the current command encoder is the program's: finish and submit "
                                         "it yourself, and clear it with cw_set_command_encoder(NULL)");
  else if (r == CW_SUCCESS)
    cw__cmd_submit(c);
  pthread_mutex_unlock(&c->lock);
  return r;
}

cw_result cw_set_submit_limit(uint64_t commands) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  c->submit_commands = commands;
  pthread_mutex_unlock(&c->lock);
  return CW_SUCCESS;
}

cw_result cw_set_command_encoder(WGPUCommandEncoder enc) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  if (!enc) {
    if (!cw__cmd.program) return CW_SUCCESS;
    if (cw__cmd.rp && !cw__cmd.rp->begun)
      return cw__fail(CW_ERROR_INVALID_VALUE, "cw_set_command_encoder: the program's render pass is current");
    c = cw__cmd.ctx;
    pthread_mutex_lock(&c->lock);
    cw__cmd_end_pass();
    if (cw__cmd.nclears) cw__cmd_flush_clears(c); /* into the program's encoder */
    pthread_mutex_unlock(&c->lock);
    pthread_mutex_lock(&c->lock);
    cw__cmd_release(&cw__cmd);
    pthread_mutex_unlock(&c->lock);
    return CW_SUCCESS;
  }
  CW__NEED_GPU(c, "cw_set_command_encoder");
  pthread_mutex_lock(&c->lock);
  r = cw__cmd_prep(c, CW__CMD_USE, "cw_set_command_encoder");
  if (r == CW_SUCCESS && cw__cmd.rp && !cw__cmd.rp->begun)
    r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_set_command_encoder: the program's render pass is current");
  else if (r == CW_SUCCESS && cw__cmd.program)
    r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_set_command_encoder: the program's command encoder is already current "
                                         "(clear it with cw_set_command_encoder(NULL) first)");
  if (r == CW_SUCCESS) {
    cw__cmd_submit(c); /* CWUA's pending work comes first */
    wgpuCommandEncoderAddRef(enc);
    cw__cmd.enc = enc;
    cw__cmd.program = 1;
    cw__cmd.ctx = c;
    cw__cmd.next = c->cmd_states;
    c->cmd_states = &cw__cmd;
    pthread_once(&cw__cmd_once, cw__cmd_make_key);
    pthread_setspecific(cw__cmd_key, &cw__cmd); /* released if the thread exits */
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

WGPUCommandEncoder cw_get_command_encoder(void) {
  cw_context *c = cw_get_context();
  if (!c || c->host) return NULL;
  pthread_mutex_lock(&c->lock);
  WGPUCommandEncoder e = NULL;
  if (cw__cmd_prep(c, CW__CMD_USE, "cw_get_command_encoder") == CW_SUCCESS) {
    if (cw__cmd.rp && !cw__cmd.rp->begun) e = cw__cmd.enc; /* not usable until the program's pass ends */
    else e = cw__cmd_encoder(c);
  }
  pthread_mutex_unlock(&c->lock);
  return e;
}

/* ------------------------------------------------------------- runtime: devlink
 * the registry of WGSL items and device linking.
 *
 * Every object file built by cwuacc registers its items (structs and device
 * functions) from a constructor. When a kernel is first launched (or a shader
 * first drawn) with a given binding pattern, the items it needs are collected
 * and joined into one WGSL module together with the entry point. */

static pthread_mutex_t cw__registry_lock = PTHREAD_MUTEX_INITIALIZER;
static const cw__module **cw__modules;
static size_t cw__nmodules, cw__cap;

void cw__register_module(const cw__module *m) {
  if (m->abi_version != CW__ABI_VERSION) {
    fprintf(stderr, "cwua: %s was built for runtime ABI %u, this runtime is ABI %u; rebuild it\n", m->source,
            m->abi_version, CW__ABI_VERSION);
    abort();
  }
  pthread_mutex_lock(&cw__registry_lock);
  if (cw__nmodules == cw__cap) {
    size_t n = cw__cap ? 2 * cw__cap : 64;
    const cw__module **p = realloc(cw__modules, n * sizeof *p);
    if (!p) abort();
    cw__modules = p;
    cw__cap = n;
  }
  cw__modules[cw__nmodules++] = m;
  pthread_mutex_unlock(&cw__registry_lock);
  if (m->nfmts) cw__register_fmts(m);
}

/* ------------------------------------------------------------- strings */
typedef struct {
  char *s;
  size_t n, cap;
  int oom;
} cw__sbuf;

static void cw__sb_put(cw__sbuf *b, const char *s, size_t n) {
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
static void cw__sb_puts(cw__sbuf *b, const char *s) { cw__sb_put(b, s, strlen(s)); }
static void cw__sb_printf(cw__sbuf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void cw__sb_printf(cw__sbuf *b, const char *fmt, ...) {
  char tmp[512];
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(tmp, sizeof tmp, fmt, ap);
  va_end(ap);
  if (n > 0) cw__sb_put(b, tmp, (size_t)n < sizeof tmp ? (size_t)n : sizeof tmp - 1);
}

/* ------------------------------------------------------------- linking */
typedef struct {
  const cw__item **items;
  const char **sources;
  size_t n, cap;
} cw__itemset;

/* Finds the item called name[0..len). Identical definitions from different
 * files (structs from a shared header) are merged; different ones are an
 * error. */
static const cw__item *cw__find_item(const char *name, size_t len, const char **source, cw_result *r) {
  const cw__item *found = NULL;
  for (size_t i = 0; i < cw__nmodules; ++i) {
    const cw__module *m = cw__modules[i];
    for (unsigned j = 0; j < m->nitems; ++j) {
      const cw__item *it = &m->items[j];
      if (strlen(it->name) != len || strncmp(it->name, name, len)) continue;
      if (!found) {
        found = it;
        *source = m->source;
      } else if (strcmp(found->wgsl, it->wgsl)) {
        *r = cw__fail(CW_ERROR_INVALID_KERNEL, "device item %s is defined differently in %s and %s", it->name, *source,
                     m->source);
        return NULL;
      }
    }
  }
  return found;
}

static cw_result cw__closure(const cw__kernel *k, const char *deps, cw__itemset *set) {
  while (deps && *deps) {
    const char *e = strchr(deps, ',');
    size_t len = e ? (size_t)(e - deps) : strlen(deps);
    cw_result r = CW_SUCCESS;
    const char *src = NULL;
    const cw__item *it = cw__find_item(deps, len, &src, &r);
    if (r != CW_SUCCESS) return r;
    if (!it)
      return cw__fail(CW_ERROR_INVALID_KERNEL, "kernel %s: device item %.*s is not registered", k->name, (int)len,
                     deps);
    int seen = 0;
    for (size_t i = 0; i < set->n && !seen; ++i) seen = set->items[i] == it;
    if (!seen) {
      if (set->n == set->cap) {
        size_t n = set->cap ? 2 * set->cap : 32;
        const cw__item **p = realloc(set->items, n * sizeof *p);
        if (!p) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
        set->items = p;
        set->cap = n;
      }
      set->items[set->n++] = it;
      if ((r = cw__closure(k, it->deps, set)) != CW_SUCCESS) return r;
    }
    deps = e ? e + 1 : NULL;
  }
  return CW_SUCCESS;
}

int cw__kernel_flags(const cw__kernel *k, unsigned *flags) {
  cw__itemset set = {0};
  pthread_mutex_lock(&cw__registry_lock);
  cw_result r = cw__closure(k, k->deps, &set);
  pthread_mutex_unlock(&cw__registry_lock);
  *flags = k->flags;
  for (size_t i = 0; i < set.n; ++i) *flags |= set.items[i]->flags;
  free(set.items);
  return r == CW_SUCCESS ? 0 : -1;
}

/* ------------------------------------------------------------- templates */
/* See CW__TEMPLATE in the internal section. */
typedef struct {
  char **names;
  size_t n, cap;
} cw__strset;

static int cw__strset_add(cw__strset *s, const char *name) { /* 1 if added, 0 if present, -1 on OOM */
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

#define CW__MAX_TARGS 32
typedef struct {
  const char *s[CW__MAX_TARGS];
  size_t len[CW__MAX_TARGS];
  unsigned n;
} cw__targs;

/* Is template argument a[0..len) local storage ("F:<type>:<expr>")? Sets
 * the type and expression parts. */
static int cw__targ_local(const char *a, size_t len, const char **ty, size_t *tylen, const char **ex, size_t *exlen) {
  if (len < 2 || a[0] != 'F' || a[1] != ':') return 0;
  const char *c = memchr(a + 2, ':', len - 2);
  if (!c) return 0;
  *ty = a + 2;
  *tylen = (size_t)(c - a - 2);
  *ex = c + 1;
  *exlen = len - (size_t)(c + 1 - a);
  return 1;
}

static void cw__instance_name(cw__sbuf *b, const char *name, size_t nlen, const cw__targs *a) {
  uint32_t h = 2166136261u;
  for (unsigned i = 0; i < a->n; ++i) {
    const char *t, *e;
    size_t tl, el;
    size_t kl = cw__targ_local(a->s[i], a->len[i], &t, &tl, &e, &el) ? tl + 2 : a->len[i];
    if (i) h = (h ^ '|') * 16777619u;
    for (size_t j = 0; j < kl; ++j) h = (h ^ (unsigned char)a->s[i][j]) * 16777619u;
  }
  cw__sb_put(b, name, nlen);
  cw__sb_printf(b, "_%08x", h);
}

static cw_result cw__expand(const cw__kernel *k, cw__sbuf *out, const char *text, const cw__itemset *set, cw__strset *done,
                          cw__sbuf *insts, int depth);

/* Writes the instance of template item `it` for arguments a to insts. */
static cw_result cw__instantiate(const cw__kernel *k, const cw__item *it, const char *iname, const cw__targs *a,
                               const cw__itemset *set, cw__strset *done, cw__sbuf *insts, int depth) {
  cw__sbuf t = {0};
  const char *p = it->wgsl;
  while (*p) {
    const char *d = strchr(p, '$');
    if (!d) {
      cw__sb_puts(&t, p);
      break;
    }
    cw__sb_put(&t, p, (size_t)(d - p));
    if (!strncmp(d, "$fn{", 4) && d[4] && !strncmp(d + 5, "}$", 2)) {
      cw__sb_printf(&t, "%s(", iname);
      unsigned nloc = 0;
      for (unsigned i = 0; i < a->n; ++i) {
        const char *ty, *ex;
        size_t tl, el;
        if (cw__targ_local(a->s[i], a->len[i], &ty, &tl, &ex, &el)) {
          cw__sb_printf(&t, "%spk_%u: ptr<function, ", nloc++ ? ", " : "", i);
          cw__sb_put(&t, ty, tl);
          cw__sb_puts(&t, ">");
        }
      }
      if (nloc && d[4] == '1') cw__sb_puts(&t, ", ");
      p = d + 7;
      continue;
    }
    if ((d[1] == 'p' || d[1] == 'a') && d[2] >= '0' && d[2] <= '9') {
      char *end;
      unsigned long i = strtoul(d + 2, &end, 10);
      if (*end == '$' && i < a->n) {
        const char *ty, *ex;
        size_t tl, el;
        if (!cw__targ_local(a->s[i], a->len[i], &ty, &tl, &ex, &el)) cw__sb_put(&t, a->s[i], a->len[i]);
        else if (d[1] == 'p') cw__sb_printf(&t, "(*pk_%lu)", i);
        else {
          cw__sb_puts(&t, "F:");
          cw__sb_put(&t, ty, tl);
          cw__sb_printf(&t, ":(*pk_%lu)", i);
        }
        p = end + 1;
        continue;
      }
    }
    cw__sb_put(&t, d, 1);
    p = d + 1;
  }
  if (t.oom) {
    free(t.s);
    return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  }
  cw_result r = cw__expand(k, insts, t.s, set, done, insts, depth + 1);
  cw__sb_puts(insts, "\n");
  free(t.s);
  return r;
}

/* Copies text to out, replacing each template call by a call of its
 * instance; new instances go to insts. */
static cw_result cw__expand(const cw__kernel *k, cw__sbuf *out, const char *text, const cw__itemset *set, cw__strset *done,
                          cw__sbuf *insts, int depth) {
  if (depth > 64) return cw__fail(CW_ERROR_INVALID_KERNEL, "kernel %s: device function templates nest too deeply", k->name);
  cw__sbuf pend = {0}; /* instance text is appended after the caller's, so build it separately */
  const char *p = text;
  cw_result r = CW_SUCCESS;
  while (r == CW_SUCCESS) {
    const char *d = strstr(p, "$call{");
    if (!d) {
      cw__sb_puts(out, p);
      break;
    }
    cw__sb_put(out, p, (size_t)(d - p));
    const char *e = strstr(d, "}$");
    if (!e) {
      r = cw__fail(CW_ERROR_INVALID_KERNEL, "kernel %s: malformed template call", k->name);
      break;
    }
    /* NAME|H|A0|A1... */
    const char *f[CW__MAX_TARGS + 2];
    size_t fl[CW__MAX_TARGS + 2];
    unsigned nf = 0;
    for (const char *q = d + 6; q <= e && nf < CW__MAX_TARGS + 2;) {
      const char *bar = memchr(q, '|', (size_t)(e - q));
      const char *stop = bar ? bar : e;
      f[nf] = q;
      fl[nf++] = (size_t)(stop - q);
      q = stop + 1;
    }
    if (nf < 2) {
      r = cw__fail(CW_ERROR_INVALID_KERNEL, "kernel %s: malformed template call", k->name);
      break;
    }
    cw__targs a = {.n = nf - 2};
    for (unsigned i = 0; i < a.n; ++i) a.s[i] = f[i + 2], a.len[i] = fl[i + 2];
    const cw__item *it = NULL;
    for (size_t i = 0; i < set->n && !it; ++i)
      if (strlen(set->items[i]->name) == fl[0] && !strncmp(set->items[i]->name, f[0], fl[0])) it = set->items[i];
    if (!it) {
      r = cw__fail(CW_ERROR_INVALID_KERNEL, "kernel %s: device function %.*s is not registered", k->name, (int)fl[0],
                  f[0]);
      break;
    }
    cw__sbuf nm = {0};
    cw__instance_name(&nm, f[0], fl[0], &a);
    if (nm.oom) {
      r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
      break;
    }
    cw__sb_printf(out, "%s(", nm.s);
    unsigned nloc = 0;
    for (unsigned i = 0; i < a.n; ++i) {
      const char *ty, *ex;
      size_t tl, el;
      if (cw__targ_local(a.s[i], a.len[i], &ty, &tl, &ex, &el)) {
        cw__sb_puts(out, nloc++ ? ", &(" : "&(");
        cw__sb_put(out, ex, el);
        cw__sb_puts(out, ")");
      }
    }
    if (nloc && f[1][0] == '1') cw__sb_puts(out, ", ");
    int added = cw__strset_add(done, nm.s);
    if (added < 0) r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    else if (added) r = cw__instantiate(k, it, nm.s, &a, set, done, &pend, depth);
    free(nm.s);
    p = e + 2;
  }
  if (pend.s) cw__sb_puts(insts, pend.s);
  free(pend.s);
  return r;
}

static char *cw__finish_module(const cw__kernel *k, char *m, const cw__itemset *set, const unsigned *binding_of);

/* Must match the device pass's prelude (device/emitter.cpp). */
static const char cw__prelude[] =
    "// Generated by the CWUA runtime.\n"
    "var<private> cw_global_id: vec3<u32>;\n"
    "var<private> cw_local_id: vec3<u32>;\n"
    "var<private> cw_workgroup_id: vec3<u32>;\n"
    "var<private> cw_num_workgroups: vec3<u32>;\n"
    "var<private> cw_local_index: u32;\n"
    "var<private> cw_vertex_index: u32;\n"
    "var<private> cw_instance_index: u32;\n"
    "var<private> cw_frag_coord: vec4<f32>;\n"
    "var<private> cw_front_facing: bool;\n"
    "var<private> cw_sample_index: u32;\n"
    "var<private> cw_sample_mask: u32;\n\n";

/* Must match the device pass's PrintDecl (device/emitter.cpp). A record of
 * n words is reserved at once; when it does not fit, it is counted as
 * dropped. */
static const char cw__print_decl[] =
    "@group(%u) @binding(%u) var<storage, read_write> cw_print: array<atomic<u32>>;\n"
    "fn cw_print_reserve(n: u32) -> u32 {\n"
    "  let o = atomicAdd(&cw_print[0], n);\n"
    "  if (o + n > arrayLength(&cw_print) - 4u || o + n < o) {\n"
    "    atomicAdd(&cw_print[1], 1u);\n"
    "    return 0xffffffffu;\n"
    "  }\n"
    "  return o + 4u;\n"
    "}\n";

char *cw__link_module(const cw__bound_stage *s) {
  const cw__kernel *k = s->k;
  cw__itemset set = {0};
  pthread_mutex_lock(&cw__registry_lock);
  cw_result r = cw__closure(k, k->deps, &set);
  cw__sbuf b = {0};
  unsigned flags = k->flags;
  if (r == CW_SUCCESS) {
    for (size_t i = 0; i < set.n; ++i) flags |= set.items[i]->flags;
    if (flags & CW__F16) cw__sb_puts(&b, "enable f16;\n");
    cw__sb_puts(&b, cw__prelude);
    for (size_t i = 0; i < set.n; ++i) {
      if (set.items[i]->flags & CW__TEMPLATE) continue; /* instantiated where called */
      cw__sb_puts(&b, set.items[i]->wgsl);
      cw__sb_puts(&b, "\n");
    }
  }
  pthread_mutex_unlock(&cw__registry_lock);
  if (r != CW_SUCCESS) {
    free(set.items);
    free(b.s);
    return NULL;
  }

  unsigned g = k->stage == CW__STAGE_FRAGMENT ? 2 : 0;
  for (unsigned j = 0; j < s->nbind; ++j)
    cw__sb_printf(&b, "@group(%u) @binding(%u) var<storage, %s> cw_b%u: array<%s>;\n", g, j,
              s->readonly[j] ? "read" : "read_write", j, s->elem_of[j]);
  for (unsigned j = 0; j < s->nbind; ++j) /* arenas: the allocation's address (CW__P_ARENA) */
    if (!strcmp(s->elem_of[j], "u32")) cw__sb_printf(&b, "var<private> cw_b%u_base: vec2<u32>;\n", j);
  if (k->args_decl[0]) {
    cw__sb_puts(&b, k->args_decl);
    if (s->imm) cw__sb_puts(&b, "var<immediate> cw_args: CwArgs;\n");
    else cw__sb_printf(&b, "@group(%u) @binding(%u) var<%s> cw_args: CwArgs;\n", g, s->nbind,
                   s->args_storage ? "storage, read" : "uniform");
  }
  cw__sb_puts(&b, k->handles_decl);
  if (flags & CW__PRINT) cw__sb_printf(&b, cw__print_decl, g, CW__PRINT_BINDING);
  if (k->stage == CW__STAGE_COMPUTE) {
    cw__sb_printf(&b,
              "\n@compute @workgroup_size(%u, %u, %u)\n"
              "fn cw_main(@builtin(global_invocation_id) gid: vec3<u32>,\n"
              "           @builtin(local_invocation_id) lid: vec3<u32>,\n"
              "           @builtin(workgroup_id) wid: vec3<u32>,\n"
              "           @builtin(num_workgroups) nwg: vec3<u32>,\n"
              "           @builtin(local_invocation_index) lidx: u32) {\n"
              "  cw_global_id = gid; cw_local_id = lid; cw_workgroup_id = wid;\n"
              "  cw_num_workgroups = nwg; cw_local_index = lidx;\n",
              k->wg[0], k->wg[1], k->wg[2]);
    cw__sb_puts(&b, k->body);
    cw__sb_puts(&b, "}\n");
  } else {
    cw__sb_puts(&b, "\n");
    cw__sb_puts(&b, k->body);
  }
  if (b.oom) {
    free(set.items);
    free(b.s);
    cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  char *m = cw__finish_module(k, b.s, &set, s->binding_of);
  free(set.items);
  return m;
}

/* Expands the templates used by the module text m (items and kernel), then
 * replaces each $bK$ by the binding chosen for buffer param K. */
static char *cw__finish_module(const cw__kernel *k, char *m, const cw__itemset *set, const unsigned *binding_of) {
  cw__sbuf x = {0}, insts = {0};
  cw__strset done = {0};
  cw_result r = cw__expand(k, &x, m, set, &done, &insts, 0);
  for (size_t i = 0; i < done.n; ++i) free(done.names[i]);
  free(done.names);
  free(m);
  if (insts.s) cw__sb_puts(&x, insts.s);
  free(insts.s);
  if (r != CW_SUCCESS || x.oom) {
    if (x.oom) cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    free(x.s);
    return NULL;
  }
  cw__sbuf b = {0};
  const char *p = x.s;
  while (*p) {
    const char *d = strstr(p, "$b");
    if (!d) {
      cw__sb_puts(&b, p);
      break;
    }
    cw__sb_put(&b, p, (size_t)(d - p));
    char *end;
    unsigned long idx = strtoul(d + 2, &end, 10);
    if (*end != '$') { /* not a placeholder */
      cw__sb_put(&b, d, 2);
      p = d + 2;
      continue;
    }
    cw__sb_printf(&b, "cw_b%u", binding_of[idx]);
    p = end + 1;
  }
  free(x.s);
  if (b.oom) {
    free(b.s);
    cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  return b.s;
}

/* ------------------------------------------------------------- runtime: memory
 * device allocations, fake device pointers and copies. */

#define CW__ALIGN 256u   /* alignment of device addresses */
#define CW__GAP 4096u    /* unused space between allocations, so a pointer
                           one past the end never lands in the next one */
/* In the type of x: a uintptr_t mask would truncate 64-bit sizes on wasm32. */
#define CW__ROUND_UP(x, a) (((x) + (a) - 1) / (a) * (a))

cw__alloc *cw__lookup(cw_context *c, const void *p, size_t *offset) {
  uintptr_t a = (uintptr_t)p;
  if (a < c->va_base || a >= c->va_end) return NULL;
  size_t lo = 0, hi = c->nallocs; /* first alloc with addr > a, minus one */
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (c->allocs[mid].addr <= a) lo = mid + 1;
    else hi = mid;
  }
  if (!lo) return NULL;
  cw__alloc *x = &c->allocs[lo - 1];
  if (a - x->addr > x->size) return NULL; /* one past the end is still "inside" */
  if (offset) *offset = a - x->addr;
  return x;
}

void cw__free_all(cw_context *c) {
  if (c->host) return cw__host_free_all(c);
  for (size_t i = 0; i < c->nallocs; ++i) {
    wgpuBufferDestroy(c->allocs[i].buf);
    wgpuBufferRelease(c->allocs[i].buf);
  }
  free(c->allocs);
  c->allocs = NULL;
  c->nallocs = c->cap_allocs = 0;
}

cw_result cw_malloc(void **dptr, size_t size) {
  cw_result r = CW_SUCCESS;
  if (!dptr) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_malloc: dptr is NULL");
  *dptr = NULL;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  if (size == 0) size = 1;
  if (c->host) return cw__host_malloc(c, dptr, size);
  uint64_t bytes = CW__ROUND_UP((uint64_t)size, 4);
  if (bytes > c->limits.maxBufferSize)
    return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "cw_malloc: %zu bytes exceeds the device's maximum buffer size (%llu)",
                   size, (unsigned long long)c->limits.maxBufferSize);
  pthread_mutex_lock(&c->lock);
  if (c->lost) {
    pthread_mutex_unlock(&c->lock);
    return cw__fail(CW_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  }
  uintptr_t addr = c->va_next;
  uintptr_t next = CW__ROUND_UP(addr + size + CW__GAP, CW__ALIGN);
  if (next > c->va_end || next < addr) {
    pthread_mutex_unlock(&c->lock);
    return cw__fail(CW_ERROR_OUT_OF_MEMORY, "cw_malloc: device address space exhausted");
  }
  if (c->nallocs == c->cap_allocs) {
    size_t n = c->cap_allocs ? 2 * c->cap_allocs : 64;
    cw__alloc *p = realloc(c->allocs, n * sizeof *p);
    if (!p) {
      pthread_mutex_unlock(&c->lock);
      return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    }
    c->allocs = p;
    c->cap_allocs = n;
  }
  WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
  d.size = bytes;
  d.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst | WGPUBufferUsage_Vertex |
            WGPUBufferUsage_Index | WGPUBufferUsage_Indirect;
  cw__push_scope(c);
  WGPUBuffer b = wgpuDeviceCreateBuffer(c->device, &d);
  r = cw__pop_scope_now(c, CW_ERROR_OUT_OF_MEMORY, "cw_malloc");
  if (r != CW_SUCCESS || !b) {
    if (b) wgpuBufferRelease(b);
    pthread_mutex_unlock(&c->lock);
    return r != CW_SUCCESS ? r : cw__fail(CW_ERROR_OUT_OF_MEMORY, "cw_malloc: buffer creation failed");
  }
  c->allocs[c->nallocs++] = (cw__alloc){addr, size, b};
  c->va_next = next;
  pthread_mutex_unlock(&c->lock);
  *dptr = (void *)addr;
  return CW_SUCCESS;
}

cw_result cw_free(void *dptr) {
  cw_result r = CW_SUCCESS;
  if (!dptr) return CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  size_t off;
  cw__alloc *a = cw__lookup(c, dptr, &off);
  if (!a || off != 0) {
    pthread_mutex_unlock(&c->lock);
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_free: %p is not the start of a device allocation", dptr);
  }
  if (c->host) {
    free((void *)a->addr);
  } else { /* WebGPU keeps the buffer alive until queued work using it has finished. */
    if (!cw__cmd_pending(c)) wgpuBufferDestroy(a->buf); /* not while recorded commands may use it */
    wgpuBufferRelease(a->buf);
  }
  size_t i = (size_t)(a - c->allocs);
  memmove(a, a + 1, (c->nallocs - i - 1) * sizeof *a);
  c->nallocs--;
  pthread_mutex_unlock(&c->lock);
  return CW_SUCCESS;
}

/* ------------------------------------------------------------- copies */
static void cw__on_map(WGPUMapAsyncStatus s, WGPUStringView m, void *u1, void *u2) {
  *(WGPUMapAsyncStatus *)u1 = s;
  (void)m; (void)u2;
}

/* ------------------------------------------------------------- staging */
/* Staging buffers come in power-of-two sizes from 256 bytes and are reused;
 * creating one per copy was a measurable part of a small copy's cost (I2.2). */
static uint64_t cw__size_class(uint64_t n) {
  uint64_t s = 256;
  while (s < n) s <<= 1;
  return s;
}

WGPUBuffer cw__get_staging(cw_context *c, uint64_t n) {
  uint64_t want = cw__size_class(n);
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

void cw__put_staging(cw_context *c, WGPUBuffer b) {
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

void cw__free_staging(cw_context *c) {
  for (unsigned i = 0; i < c->nstaging; ++i) {
    wgpuBufferDestroy(c->staging[i].buf);
    wgpuBufferRelease(c->staging[i].buf);
  }
  c->nstaging = 0;
}

WGPUFuture cw__start_read(cw_context *c, WGPUBuffer src, uint64_t off, size_t n, WGPUBuffer *staging,
                         uint64_t *skip, WGPUBufferMapCallbackInfo ci) {
  uint64_t lo = off & ~(uint64_t)3, hi = CW__ROUND_UP(off + n, 4);
  WGPUBuffer st = cw__get_staging(c, hi - lo);
  WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(c->device, NULL);
  wgpuCommandEncoderCopyBufferToBuffer(e, src, lo, st, 0, hi - lo);
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(e, NULL);
  wgpuQueueSubmit(c->queue, 1, &cb);
  wgpuCommandBufferRelease(cb);
  wgpuCommandEncoderRelease(e);
  *staging = st;
  *skip = off - lo;
  return wgpuBufferMapAsync(st, WGPUMapMode_Read, 0, wgpuBufferGetSize(st), ci);
}

/* Blocking read of n bytes at off. Caller holds the lock. */
cw_result cw__read_bytes(cw_context *c, WGPUBuffer src, uint64_t off, void *dst, size_t n) {
  if (!n) return CW_SUCCESS;
  WGPUMapAsyncStatus ms = 0;
  WGPUBufferMapCallbackInfo ci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = cw__on_map;
  ci.userdata1 = &ms;
  WGPUBuffer st;
  uint64_t skip;
  cw__push_scope(c);
  WGPUFuture f = cw__start_read(c, src, off, n, &st, &skip, ci);
  cw_result r = cw__wait(c, f);
  cw_result r2 = cw__pop_scope_now(c, CW_ERROR_VALIDATION, "device to host copy");
  if (r == CW_SUCCESS) r = r2;
  if (r == CW_SUCCESS && ms != WGPUMapAsyncStatus_Success)
    r = cw__fail(c->lost ? CW_ERROR_DEVICE_LOST : CW_ERROR_INTERNAL, "device to host copy: mapping failed (%d)",
                (int)ms);
  if (r == CW_SUCCESS) {
    const unsigned char *p = wgpuBufferGetConstMappedRange(st, 0, wgpuBufferGetSize(st));
    memcpy(dst, p + skip, n);
  }
  cw__put_staging(c, st);
  return r;
}

/* Writes n bytes at off (4-byte aligned), in order with the work recorded
 * before: a queue write after submitting the pending encoder, or, into the
 * program's encoder (which CWUA can't submit), a copy from a staging buffer
 * filled by a queue write. (Staging buffers mapped at creation were seen to
 * lose whole pages of their contents on NVIDIA under Dawn.) */
static void cw__record_write(cw_context *c, WGPUBuffer dst, uint64_t off, const void *src, size_t n) {
  cw__push_scope(c);
  if (cw__cmd.program && cw__cmd.ctx == c) {
    WGPUBuffer up = cw__upload_buffer(c, src, n);
    wgpuCommandEncoderCopyBufferToBuffer(cw__cmd_encoder(c), up, 0, dst, off, n);
    wgpuBufferRelease(up);
  } else {
    cw__cmd_submit(c);
    wgpuQueueWriteBuffer(c->queue, dst, off, src, n);
  }
  cw__pop_scope_async(c);
}

/* Write n bytes at off. Unaligned edges are merged with the current
 * contents (which submits, then reads them). Caller holds the lock and has
 * called cw__cmd_prep(CW__CMD_RECORD). */
static cw_result cw__write_bytes(cw_context *c, WGPUBuffer dst, uint64_t off, const void *src, size_t n) {
  if (!n) return CW_SUCCESS;
  if (off % 4 == 0 && n % 4 == 0) {
    cw__record_write(c, dst, off, src, n);
    return CW_SUCCESS;
  }
  cw_result r = cw__cmd_prep(c, CW__CMD_SYNC, "an unaligned copy to device memory");
  if (r != CW_SUCCESS) return r;
  uint64_t lo = off & ~(uint64_t)3, hi = CW__ROUND_UP(off + n, 4);
  unsigned char *tmp = malloc(hi - lo);
  if (!tmp) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  r = cw__read_bytes(c, dst, lo, tmp, 4);
  if (r == CW_SUCCESS && hi - lo > 4) r = cw__read_bytes(c, dst, hi - 4, tmp + (hi - lo - 4), 4);
  if (r == CW_SUCCESS) {
    memcpy(tmp + (off - lo), src, n);
    cw__record_write(c, dst, lo, tmp, hi - lo);
  }
  free(tmp);
  return r;
}

static cw_result cw__check_range(const cw__alloc *a, size_t off, size_t n, const char *cw__what) {
  if (off > a->size || n > a->size - off)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s: %zu bytes at offset %zu overruns a %zu-byte allocation", cw__what, n,
                   off, a->size);
  return CW_SUCCESS;
}

cw_result cw_memcpy(void *dst, const void *src, size_t n) {
  cw_result r = CW_SUCCESS;
  if (!n) return CW_SUCCESS;
  if (!dst || !src) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_memcpy: NULL pointer");
  cw_context *c = cw__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  size_t doff = 0, soff = 0;
  cw__alloc *da = cw__lookup(c, dst, &doff), *sa = cw__lookup(c, src, &soff);
  if (c->lost && (da || sa)) {
    r = cw__fail(CW_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
    goto out;
  }
  if (da && (r = cw__check_range(da, doff, n, "cw_memcpy (destination)")) != CW_SUCCESS) goto out;
  if (sa && (r = cw__check_range(sa, soff, n, "cw_memcpy (source)")) != CW_SUCCESS) goto out;
  if ((da || sa) &&
      (r = cw__cmd_prep(c, da ? CW__CMD_RECORD : CW__CMD_SYNC, da ? "cw_memcpy" : "cw_memcpy (device to host)")) !=
          CW_SUCCESS)
    goto out;
  if ((!da && !sa) || c->host) { /* CPU contexts: device memory is host memory */
    memmove(dst, src, n);
  } else if (da && !sa) {
    r = cw__write_bytes(c, da->buf, doff, src, n);
  } else if (!da && sa) {
    r = cw__read_bytes(c, sa->buf, soff, dst, n);
    if (r == CW_SUCCESS) r = cw__flush_errors(c); /* a synchronizing call */
    cw_result pr = cw__print_drain(c);
    if (r == CW_SUCCESS) r = pr;
  } else if (doff % 4 == 0 && soff % 4 == 0 && n % 4 == 0) {
    cw__push_scope(c);
    WGPUCommandEncoder e = cw__cmd_encoder(c);
    wgpuCommandEncoderCopyBufferToBuffer(e, sa->buf, soff, da->buf, doff, n);
    cw__pop_scope_async(c);
    cw__cmd_done(c);
  } else { /* unaligned device to device: through the host, after a submit */
    if ((r = cw__cmd_prep(c, CW__CMD_SYNC, "an unaligned device to device copy")) != CW_SUCCESS) goto out;
    void *tmp = malloc(n);
    if (!tmp) {
      r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
      goto out;
    }
    r = cw__read_bytes(c, sa->buf, soff, tmp, n);
    if (r == CW_SUCCESS) r = cw__write_bytes(c, da->buf, doff, tmp, n);
    free(tmp);
  }
out:
  pthread_mutex_unlock(&c->lock);
  return r;
}

cw_result cw_memset(void *dptr, int value, size_t n) {
  cw_result r = CW_SUCCESS;
  if (!n) return CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  size_t off;
  cw__alloc *a = cw__lookup(c, dptr, &off);
  if (!a) r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_memset: %p is not a device pointer", dptr);
  else if (c->lost) r = cw__fail(CW_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if ((r = cw__cmd_prep(c, CW__CMD_RECORD, "cw_memset")) != CW_SUCCESS) {
  } else if ((r = cw__check_range(a, off, n, "cw_memset")) == CW_SUCCESS) {
    if (c->host)
      memset(dptr, value, n);
    else if ((value & 0xff) == 0 && off % 4 == 0 && n % 4 == 0) {
      cw__push_scope(c);
      WGPUCommandEncoder e = cw__cmd_encoder(c);
      wgpuCommandEncoderClearBuffer(e, a->buf, off, n);
      cw__pop_scope_async(c);
      cw__cmd_done(c);
    } else {
      void *tmp = malloc(n);
      if (!tmp) r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
      else {
        memset(tmp, value, n);
        r = cw__write_bytes(c, a->buf, off, tmp, n);
        free(tmp);
      }
    }
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

cw_result cw_get_buffer(const void *ptr, WGPUBuffer *buffer, uint64_t *offset) {
  cw_result r = CW_SUCCESS;
  if (!buffer || !offset) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_get_buffer: buffer and offset must not be NULL");
  *buffer = NULL;
  *offset = 0;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  if (c->host) return cw__fail(CW_ERROR_UNSUPPORTED, "cw_get_buffer: a CPU context has no WebGPU buffers");
  pthread_mutex_lock(&c->lock);
  size_t off;
  cw__alloc *a = cw__lookup(c, ptr, &off);
  if (a) {
    *buffer = a->buf;
    *offset = off;
  }
  pthread_mutex_unlock(&c->lock);
  if (!a) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_get_buffer: %p is not a device pointer", ptr);
  return CW_SUCCESS;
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

static _Thread_local cw_dim3 cw__tls_groups;
static _Thread_local cw_result cw__tls_launch_result;

void cw__set_launch(cw_dim3 groups) { cw__tls_groups = groups; }
void cw__set_launch_result(cw_result r) { cw__tls_launch_result = r; }
cw_result cw__take_launch_result(void) {
  cw_result r = cw__tls_launch_result;
  cw__tls_launch_result = CW_SUCCESS;
  return r;
}

/* ------------------------------------------------------------- arguments */
static WGPUShaderStage cw__stage_bit(const cw__kernel *k) {
  return k->stage == CW__STAGE_VERTEX     ? WGPUShaderStage_Vertex
         : k->stage == CW__STAGE_FRAGMENT ? WGPUShaderStage_Fragment
                                            : WGPUShaderStage_Compute;
}
static const char *cw__what(const cw__kernel *k) { return k->stage == CW__STAGE_COMPUTE ? "kernel" : "shader"; }
/* The group of the stage's runtime-bound buffers and argument block; its
 * handles are in the next one. */
static unsigned cw__group_base(const cw__kernel *k) { return k->stage == CW__STAGE_FRAGMENT ? 2 : 0; }

/* The view a texture parameter binds, and its binding's type (from the
 * parameter). A view of a cw_texture is checked against the parameter and
 * replaced by a view of the shape the parameter needs; other views are
 * bound as they are. */
static cw_result cw__bind_texture(cw_context *c, const cw__kernel *k, const cw__param *p, WGPUTextureView v,
                                  cw__handle *h) {
  if (!v) return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: texture argument '%s' is NULL", cw__what(k), k->name, p->name);
  if (p->kind == CW__PARAM_STORAGE_TEXTURE) {
    unsigned acc = p->flags & (CW__P_READ | CW__P_WRITE);
    h->type = acc == (CW__P_READ | CW__P_WRITE) ? WGPUStorageTextureAccess_ReadWrite
              : acc == CW__P_READ                 ? WGPUStorageTextureAccess_ReadOnly
                                                    : WGPUStorageTextureAccess_WriteOnly;
  } else
    h->type = p->sample == CW__S_DEPTH  ? WGPUTextureSampleType_Depth
              : p->sample == CW__S_SINT ? WGPUTextureSampleType_Sint
              : p->sample == CW__S_UINT ? WGPUTextureSampleType_Uint
              : p->flags & CW__P_FILTERED ? WGPUTextureSampleType_Float
                                          : WGPUTextureSampleType_UnfilterableFloat;
  struct cw__texture *t = cw__registry_find(c, v);
  h->view = v;
  if (!t) return CW_SUCCESS;
  const cw__format *f = cw__format_info(t->format);
  char kind = f ? f->kind : 'f';
  int ms = (p->flags & CW__P_MULTISAMPLED) != 0;
  if (ms != (t->samples > 1))
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a %smultisampled texture", cw__what(k), k->name,
                   p->name, ms ? "" : "non-");
  WGPUTextureAspect aspect = WGPUTextureAspect_All;
  int single = 0;
  if (p->kind == CW__PARAM_STORAGE_TEXTURE) {
    const cw__format *want = cw__format_by_name(p->format);
    if (want && want->format != t->format)
      return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes %s textures, not %s", cw__what(k), k->name,
                     p->name, p->format, f ? f->name : "this format");
    single = 1;
  } else {
    switch (p->sample) {
    case CW__S_DEPTH:
      if (kind != 'd' && kind != 'D')
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a depth texture", cw__what(k), k->name, p->name);
      aspect = WGPUTextureAspect_DepthOnly;
      break;
    case CW__S_SINT:
      if (kind != 's')
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a signed integer texture", cw__what(k),
                       k->name, p->name);
      break;
    case CW__S_UINT:
      if (kind == 'S' || kind == 'D') aspect = WGPUTextureAspect_StencilOnly;
      else if (kind != 'i')
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes an unsigned integer texture", cw__what(k),
                       k->name, p->name);
      break;
    default:
      if (kind == 's' || kind == 'i' || kind == 'S')
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a float texture", cw__what(k), k->name, p->name);
      if (kind == 'd' || kind == 'D') aspect = WGPUTextureAspect_DepthOnly;
      if ((p->flags & CW__P_FILTERED) && (kind == 'd' || kind == 'D' || (kind == 'u' && !c->float32_filterable)))
        return cw__fail(CW_ERROR_INVALID_VALUE,
                        "%s %s: parameter '%s' is sampled with a filtering sampler, but %s textures can't be filtered%s "
                        "(sample it with a cw_sampler_nonfiltering, or only load from it)",
                        cw__what(k), k->name, p->name, f ? f->name : "these",
                        kind == 'u' ? " without the float32-filterable feature" : "");
      break;
    }
  }
  h->view = cw__texture_view(c, t, (WGPUTextureViewDimension)p->dim, aspect, single);
  return h->view ? CW_SUCCESS : CW_ERROR_VALIDATION;
}

/* CWUA_VALIDATE=1: binds one texture or sampler argument on its own and
 * waits for WebGPU's verdict, so that a view or sampler that doesn't fit
 * its parameter is reported with the parameter's name. Caller holds the
 * lock. */
static cw_result cw__validate_handle(cw_context *c, const cw__kernel *k, const cw__param *p, const cw__handle *h) {
  WGPUBindGroupLayoutEntry le = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
  le.binding = 0;
  le.visibility = cw__stage_bit(k);
  WGPUBindGroupEntry be = WGPU_BIND_GROUP_ENTRY_INIT;
  be.binding = 0;
  if (p->kind == CW__PARAM_SAMPLER) {
    le.sampler.type = (WGPUSamplerBindingType)h->type;
    be.sampler = h->sampler;
  } else if (p->kind == CW__PARAM_TEXTURE) {
    le.texture.sampleType = (WGPUTextureSampleType)h->type;
    le.texture.viewDimension = (WGPUTextureViewDimension)p->dim;
    le.texture.multisampled = (p->flags & CW__P_MULTISAMPLED) != 0;
    be.textureView = h->view;
  } else {
    const cw__format *f = cw__format_by_name(p->format);
    le.storageTexture.access = (WGPUStorageTextureAccess)h->type;
    le.storageTexture.format = f ? f->format : WGPUTextureFormat_Undefined;
    le.storageTexture.viewDimension = (WGPUTextureViewDimension)p->dim;
    be.textureView = h->view;
  }
  WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  ld.entryCount = 1;
  ld.entries = &le;
  char what[256];
  snprintf(what, sizeof what, "%s %s: %s argument '%s'", cw__what(k), k->name,
           p->kind == CW__PARAM_SAMPLER ? "sampler" : "texture", p->name);
  cw__push_scope(c);
  WGPUBindGroupLayout l = wgpuDeviceCreateBindGroupLayout(c->device, &ld);
  WGPUBindGroupDescriptor bd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  bd.layout = l;
  bd.entryCount = 1;
  bd.entries = &be;
  WGPUBindGroup g = wgpuDeviceCreateBindGroup(c->device, &bd);
  cw_result r = cw__pop_scope_now(c, CW_ERROR_VALIDATION, what);
  if (g) wgpuBindGroupRelease(g);
  if (l) wgpuBindGroupLayoutRelease(l);
  return r;
}

cw_result cw__resolve_stage(cw_context *c, const cw__kernel *k, void *const *ptrs, const void *args_in,
                             void *const *handles, int allow_imm, cw__bound_stage *s, unsigned char *args) {
  memset(s, 0, offsetof(cw__bound_stage, key));
  s->key[0] = 0;
  s->k = k;
  s->args = args;
  if (k->args_size) memcpy(args, args_in, k->args_size);
  int graphics = k->stage != CW__STAGE_COMPUTE;
  size_t keylen = 0;
  unsigned nbuf = 0, np = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    const cw__param *p = &k->params[i];
    if (p->kind == CW__PARAM_VERTEX || p->kind == CW__PARAM_INSTANCE) {
      size_t off;
      cw__alloc *a = cw__lookup(c, ptrs[np], &off);
      if (!a)
        return cw__fail(CW_ERROR_INVALID_VALUE, "shader %s: vertex attribute argument '%s' (%p) is not a device pointer",
                       k->name, p->name, ptrs[np]);
      if (off % 4)
        return cw__fail(CW_ERROR_INVALID_VALUE, "shader %s: vertex attribute argument '%s' is not 4-byte aligned",
                       k->name, p->name);
      if (p->offset >= CW__MAX_VERTEX_BUFFERS)
        return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "shader %s has more than %d vertex attribute parameters", k->name,
                       CW__MAX_VERTEX_BUFFERS);
      s->vb[p->offset].buf = a->buf;
      s->vb[p->offset].off = off;
      s->vb[p->offset].size = a->size - off;
      if (p->offset + 1 > s->nvb) s->nvb = p->offset + 1;
      ++np;
      continue;
    }
    if (p->kind != CW__PARAM_BUFFER) continue;
    if (p->flags & CW__P_EXPLICIT) { /* its own binding, from the pointer to the end of the allocation */
      size_t off;
      cw__alloc *a = cw__lookup(c, ptrs[np], &off);
      uint32_t align = c->host ? 256 : c->limits.minStorageBufferOffsetAlignment; /* the same on CPU contexts */
      if (!a)
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: argument '%s' (%p) is not a device pointer", cw__what(k),
                        k->name, p->name, ptrs[np]);
      if (off % align)
        return cw__fail(CW_ERROR_INVALID_VALUE,
                        "%s %s: argument '%s' has cw_binding, so it must be %u-byte aligned in its allocation (it is "
                        "at byte %zu)", cw__what(k), k->name, p->name, align, off);
      if (off % p->size || off >= a->size)
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: argument '%s' is %s", cw__what(k), k->name, p->name,
                        off >= a->size ? "at the end of its allocation" : "not aligned to its element type");
      if (a->size - off > c->limits.maxStorageBufferBindingSize)
        return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "%s %s: argument '%s' binds %zu bytes; the device can bind at most %llu",
                        cw__what(k), k->name, p->name, a->size - off,
                        (unsigned long long)c->limits.maxStorageBufferBindingSize);
      s->xb[s->nxb].p = p;
      s->xb[s->nxb].buf = a->buf;
      s->xb[s->nxb].off = off;
      s->xb[s->nxb].size = a->size - off;
      ++s->nxb;
      ++np;
      continue;
    }
    if (nbuf >= CW__MAX_BINDINGS)
      return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "%s %s has more than %d pointer parameters", cw__what(k), k->name,
                     CW__MAX_BINDINGS);
    size_t off;
    cw__alloc *a = cw__lookup(c, ptrs[np], &off);
    if (!a)
      return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: argument '%s' (%p) is not a device pointer", cw__what(k), k->name,
                     p->name, ptrs[np]);
    if (off % p->size)
      return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: argument '%s' is not aligned to its %u-byte element type", cw__what(k),
                     k->name, p->name, p->size);
    unsigned j = 0;
    while (j < s->nbind && s->bound[j] != a) ++j;
    if (j == s->nbind) {
      if (a->size > c->limits.maxStorageBufferBindingSize)
        return cw__fail(CW_ERROR_LIMIT_EXCEEDED,
                       "%s %s: argument '%s' points into a %zu-byte allocation; the device can bind at most %llu bytes",
                       cw__what(k), k->name, p->name, a->size, (unsigned long long)c->limits.maxStorageBufferBindingSize);
      s->bound[j] = a;
      s->elem_of[j] = p->wgsl_type;
      s->readonly[j] = graphics; /* cleared below by a pointer to non-const */
      ++s->nbind;
    } else if (strcmp(s->elem_of[j], p->wgsl_type)) {
      return cw__fail(CW_ERROR_INVALID_VALUE,
                     "%s %s: argument '%s' points into the same allocation as another argument with a different "
                     "element type (%s vs %s)",
                     cw__what(k), k->name, p->name, p->wgsl_type, s->elem_of[j]);
    }
    if (!(p->flags & CW__P_CONST)) s->readonly[j] = 0;
    s->binding_of[nbuf] = j;
    uint32_t eoff = (uint32_t)(off / p->size);
    memcpy(args + p->offset, &eoff, 4);
    if (p->flags & CW__P_ARENA) { /* the allocation's start address, to convert stored pointers */
      uint64_t base = (uint64_t)a->addr;
      uint32_t w[2] = {(uint32_t)base, (uint32_t)(base >> 32)};
      memcpy(args + p->offset + 4, w, 8);
    }
    ++nbuf;
    ++np;
  }
  if (s->nbind + s->nxb > c->limits.maxStorageBuffersPerShaderStage)
    return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "%s %s uses %u distinct buffers; the device allows %u per %s", cw__what(k),
                   k->name, s->nbind + s->nxb, c->limits.maxStorageBuffersPerShaderStage, k->stage ? "stage" : "kernel");
  for (unsigned b = 0; b < nbuf; ++b)
    keylen += snprintf(s->key + keylen, sizeof s->key - keylen, "%s%u%s", b ? "," : "", s->binding_of[b],
                       s->readonly[s->binding_of[b]] ? "r" : "");
  if (!nbuf) keylen = snprintf(s->key, sizeof s->key, "none");

  /* Handles. */
  unsigned nh = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    const cw__param *p = &k->params[i];
    if (p->kind != CW__PARAM_TEXTURE && p->kind != CW__PARAM_STORAGE_TEXTURE && p->kind != CW__PARAM_SAMPLER)
      continue;
    cw__handle *h = &s->h[p->offset];
    if (p->kind == CW__PARAM_SAMPLER) {
      WGPUSampler sm = handles[nh];
      if (!sm) return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: sampler argument '%s' is NULL", cw__what(k), k->name, p->name);
      h->sampler = sm;
      h->type = p->flags & CW__P_COMPARISON      ? WGPUSamplerBindingType_Comparison
                : p->flags & CW__P_NONFILTERING ? WGPUSamplerBindingType_NonFiltering
                                                 : WGPUSamplerBindingType_Filtering;
    } else {
      cw_result r = cw__bind_texture(c, k, p, handles[nh], h);
      if (r != CW_SUCCESS) return r;
    }
    if (c->validate) {
      cw_result r = cw__validate_handle(c, k, p, h);
      if (r != CW_SUCCESS) return r;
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
           !(k->flags & CW__NO_IMMEDIATES);
  s->args_storage = !s->imm && (k->flags & CW__UNIFORM_STD) && !c->std_uniform;
  if (keylen + 3 < sizeof s->key) strcat(s->key, s->imm ? ".i" : s->args_storage ? ".s" : ".u");
  return CW_SUCCESS;
}

/* ------------------------------------------------------------- module cache */
typedef struct cw__kstate {
  struct cw__kstate *next_state; /* list of all kernel states, for cleanup */
  cw__compiled *modules;
} cw__kstate;

static pthread_mutex_t cw__module_lock = PTHREAD_MUTEX_INITIALIZER;
static cw__kstate *cw__states;

void cw__release_pipelines(cw_context *c) {
  pthread_mutex_lock(&cw__module_lock);
  for (cw__kstate *s = cw__states; s; s = s->next_state) {
    cw__compiled **pp = &s->modules;
    while (*pp) {
      cw__compiled *m = *pp;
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
  pthread_mutex_unlock(&cw__module_lock);
}

void cw__dump_wgsl(const cw__kernel *k, const char *key, const char *wgsl) {
  const char *dir = getenv("CWUA_DUMP_WGSL");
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

static void cw__release_module(cw__compiled *m) {
  if (m->pipe) wgpuComputePipelineRelease(m->pipe);
  if (m->mod) wgpuShaderModuleRelease(m->mod);
  for (int i = 0; i < 4; ++i)
    if (m->bgl[i]) wgpuBindGroupLayoutRelease(m->bgl[i]);
  free(m);
}

/* Appends the compiler's error messages to the error string. Some
 * implementations (Firefox) leave them out of the validation error. */
static void cw__on_compilation_info(WGPUCompilationInfoRequestStatus status, const WGPUCompilationInfo *info,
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
    if (strstr(cw_get_error_string(), text)) continue; /* already in the validation error */
    len += snprintf(buf + len, 1024 - len, "\n  line %llu: %s", (unsigned long long)msg->lineNum, text);
    if (len >= 1024) len = 1023;
  }
}

static void cw__add_compilation_info(cw_context *c, WGPUShaderModule mod) {
  if (!mod) return;
  char buf[1024] = "";
  WGPUCompilationInfoCallbackInfo ci = WGPU_COMPILATION_INFO_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = cw__on_compilation_info;
  ci.userdata1 = buf;
  cw__wait(c, wgpuShaderModuleGetCompilationInfo(mod, ci));
  if (buf[0]) {
    char err[2048];
    snprintf(err, sizeof err, "%s%s", cw_get_error_string(), buf);
    cw__fail(CW_ERROR_INVALID_KERNEL, "%s", err);
  }
}

/* Finds or creates the module (and for kernels the pipeline). Caller holds
 * the context lock. */
cw__compiled *cw__get_module(cw_context *c, cw__bound_stage *s, cw_result *r) {
  const cw__kernel *k = s->k;
  pthread_mutex_lock(&cw__module_lock);
  cw__kstate *st = *k->state;
  if (!st) {
    st = calloc(1, sizeof *st);
    if (!st) {
      pthread_mutex_unlock(&cw__module_lock);
      *r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
      return NULL;
    }
    st->next_state = cw__states;
    cw__states = st;
    *k->state = st;
  }
  for (cw__compiled *m = st->modules; m; m = m->next)
    if (m->ctx == c && !strcmp(m->key, s->key)) {
      pthread_mutex_unlock(&cw__module_lock);
      return m;
    }
  pthread_mutex_unlock(&cw__module_lock);

  unsigned flags;
  if (cw__kernel_flags(k, &flags)) {
    *r = CW_ERROR_INVALID_KERNEL;
    return NULL;
  }
  if ((flags & CW__PRINT) && k->stage == CW__STAGE_VERTEX) {
    *r = cw__fail(CW_ERROR_UNSUPPORTED, "shader %s uses printf or assert, which vertex shaders cannot (WebGPU vertex "
                                        "shaders cannot write to memory)", k->name);
    return NULL;
  }
  if ((flags & CW__PRINT) && s->nbind + 1 > c->limits.maxStorageBuffersPerShaderStage) {
    *r = cw__fail(CW_ERROR_LIMIT_EXCEEDED, "%s %s uses %u distinct buffers and printf's; the device allows %u per %s",
                  cw__what(k), k->name, s->nbind, c->limits.maxStorageBuffersPerShaderStage,
                  k->stage ? "stage" : "kernel");
    return NULL;
  }
  if ((flags & CW__F16) && !c->f16) {
    *r = cw__fail(CW_ERROR_UNSUPPORTED, "%s %s uses half precision (f16), but the device lacks shader-f16", cw__what(k),
                 k->name);
    return NULL;
  }
  char *wgsl = cw__link_module(s);
  if (!wgsl) {
    *r = CW_ERROR_INVALID_KERNEL;
    return NULL;
  }
  cw__dump_wgsl(k, s->key, wgsl);
  cw__compiled *m = calloc(1, sizeof *m);
  if (!m) {
    free(wgsl);
    *r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  m->ctx = c;
  m->print = (flags & CW__PRINT) != 0;
  snprintf(m->key, sizeof m->key, "%s", s->key);

  /* Explicit layouts, by group: every buffer binding plus the argument
   * block, whether or not the body uses them; every handle; and the
   * parameters with cw_binding at their own group and binding. */
  WGPUShaderStage vis = cw__stage_bit(k);
  WGPUBindGroupLayoutEntry *e = malloc((CW__MAX_BINDINGS + CW__MAX_HANDLES + 2) * sizeof *e);
  if (!e) {
    free(wgsl);
    free(m);
    *r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  unsigned base = cw__group_base(k);
  cw__push_scope(c);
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
        x.binding = CW__PRINT_BINDING;
        x.visibility = vis;
        x.buffer.type = WGPUBufferBindingType_Storage;
        e[ne++] = x;
      }
    }
    for (unsigned i = 0; i < k->nparams; ++i) {
      const cw__param *p = &k->params[i];
      int x_ = (p->flags & CW__P_EXPLICIT) != 0;
      if (x_ ? p->group != g : g != base + 1) continue;
      WGPUBindGroupLayoutEntry x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
      x.binding = x_ ? p->binding : p->offset;
      x.visibility = vis;
      int handle = p->kind == CW__PARAM_TEXTURE || p->kind == CW__PARAM_STORAGE_TEXTURE || p->kind == CW__PARAM_SAMPLER;
      const cw__handle *h = handle ? &s->h[p->offset] : NULL;
      if (p->kind == CW__PARAM_SAMPLER) {
        x.sampler.type = (WGPUSamplerBindingType)h->type;
      } else if (p->kind == CW__PARAM_TEXTURE) {
        x.texture.sampleType = (WGPUTextureSampleType)h->type;
        x.texture.viewDimension = (WGPUTextureViewDimension)p->dim;
        x.texture.multisampled = (p->flags & CW__P_MULTISAMPLED) != 0;
      } else if (p->kind == CW__PARAM_STORAGE_TEXTURE) {
        const cw__format *f = cw__format_by_name(p->format);
        x.storageTexture.access = (WGPUStorageTextureAccess)h->type;
        x.storageTexture.format = f ? f->format : WGPUTextureFormat_Undefined;
        x.storageTexture.viewDimension = (WGPUTextureViewDimension)p->dim;
      } else if (x_ && p->kind == CW__PARAM_BUFFER) {
        x.buffer.type = (p->flags & CW__P_CONST) || k->stage == CW__STAGE_VERTEX ? WGPUBufferBindingType_ReadOnlyStorage
                                                                                 : WGPUBufferBindingType_Storage;
      } else if (x_ && p->kind == CW__PARAM_SCALAR) {
        x.buffer.type = WGPUBufferBindingType_Uniform;
      } else continue;
      e[ne++] = x;
    }
    if (ne || (g == 0 && k->stage == CW__STAGE_COMPUTE)) {
      WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
      ld.entryCount = ne;
      ld.entries = e;
      m->bgl[g] = wgpuDeviceCreateBindGroupLayout(c->device, &ld);
      m->ngroups = g + 1;
    }
  }
  free(e);
  WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
  src.code = CW__SV(wgsl);
  WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  md.nextInChain = &src.chain;
  md.label = CW__SV(k->name);
  m->mod = wgpuDeviceCreateShaderModule(c->device, &md);
  if (k->stage == CW__STAGE_COMPUTE) {
    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    WGPUBindGroupLayout bgl[4];
    cw__ensure_empty(c);
    for (unsigned g = 0; g < m->ngroups; ++g) bgl[g] = m->bgl[g] ? m->bgl[g] : c->empty_bgl;
    pld.bindGroupLayoutCount = m->ngroups;
    pld.bindGroupLayouts = bgl;
    if (s->imm) pld.immediateSize = k->args_size;
    WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(c->device, &pld);
    WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    pd.label = CW__SV(k->name);
    pd.layout = pl;
    pd.compute.module = m->mod;
    pd.compute.entryPoint = CW__SV("cw_main");
    m->pipe = wgpuDeviceCreateComputePipeline(c->device, &pd);
    wgpuPipelineLayoutRelease(pl);
  }
  char msg[256];
  snprintf(msg, sizeof msg, "%s %s (%s): WGSL module rejected", cw__what(k), k->name, k->source);
  *r = cw__pop_scope_now(c, CW_ERROR_INVALID_KERNEL, msg);
  if (*r == CW_ERROR_INVALID_KERNEL) cw__add_compilation_info(c, m->mod);
  if (k->stage == CW__STAGE_COMPUTE) {
    wgpuShaderModuleRelease(m->mod);
    m->mod = NULL;
  }
  free(wgsl);
  if (*r != CW_SUCCESS) {
    cw__release_module(m);
    return NULL;
  }
  pthread_mutex_lock(&cw__module_lock);
  m->next = st->modules;
  st->modules = m;
  pthread_mutex_unlock(&cw__module_lock);
  return m;
}

static WGPUBuffer cw__uniform(cw_context *c, cw__bound_stage *s, const void *data, size_t size, int storage) {
  WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
  bd.size = (size + 15) / 16 * 16;
  bd.usage = (storage ? WGPUBufferUsage_Storage : WGPUBufferUsage_Uniform) | WGPUBufferUsage_CopyDst;
  WGPUBuffer b = wgpuDeviceCreateBuffer(c->device, &bd);
  wgpuQueueWriteBuffer(c->queue, b, 0, data, (size + 3) / 4 * 4);
  s->ub[s->nub++] = b;
  return b;
}

void cw__make_groups(cw_context *c, cw__bound_stage *s, cw__compiled *m, WGPUBindGroup out[4]) {
  const cw__kernel *k = s->k;
  WGPUBindGroupEntry e[CW__MAX_BINDINGS + CW__MAX_HANDLES + 2];
  unsigned base = cw__group_base(k);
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
        x.buffer = cw__uniform(c, s, s->args, k->args_size, s->args_storage);
        x.size = WGPU_WHOLE_SIZE;
        e[ne++] = x;
      }
      if (m->print) {
        WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT;
        x.binding = CW__PRINT_BINDING;
        x.buffer = cw__print_buffer(c);
        x.size = WGPU_WHOLE_SIZE;
        e[ne++] = x;
        c->print_dirty = 1;
      }
    }
    unsigned xb = 0;
    for (unsigned i = 0; i < k->nparams; ++i) {
      const cw__param *p = &k->params[i];
      int x_ = (p->flags & CW__P_EXPLICIT) != 0;
      int handle = p->kind == CW__PARAM_TEXTURE || p->kind == CW__PARAM_STORAGE_TEXTURE || p->kind == CW__PARAM_SAMPLER;
      if (x_ && p->kind == CW__PARAM_BUFFER) ++xb;
      if (x_ ? p->group != g : (g != base + 1 || !handle)) continue;
      WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT;
      x.binding = x_ ? p->binding : p->offset;
      if (handle) {
        if (s->h[p->offset].sampler) x.sampler = s->h[p->offset].sampler;
        else x.textureView = s->h[p->offset].view;
      } else if (p->kind == CW__PARAM_BUFFER) {
        x.buffer = s->xb[xb - 1].buf;
        x.offset = s->xb[xb - 1].off;
        x.size = s->xb[xb - 1].size;
      } else if (p->kind == CW__PARAM_SCALAR) {
        x.buffer = cw__uniform(c, s, s->args + p->offset, p->size, 0);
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

void cw__release_groups(cw__bound_stage *s, WGPUBindGroup bg[4]) {
  for (int g = 0; g < 4; ++g)
    if (bg[g]) wgpuBindGroupRelease(bg[g]);
  for (unsigned i = 0; i < s->nub; ++i) wgpuBufferRelease(s->ub[i]);
  s->nub = 0;
}

/* ------------------------------------------------------------- launch */
static cw_result cw__launch_kernel(cw_context *c, const cw__kernel *k, void *const *ptrs, const void *args_in,
                          void *const *handles, const void *frame) {
  cw_dim3 g = cw__tls_groups;
  if (c->lost) return cw__fail(CW_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  if (c->assert_failed) return cw__fail(CW_ERROR_DEVICE_ASSERT, "%s (cw_get_last_error clears it)", c->assert_msg);
  if (k->stage != CW__STAGE_COMPUTE)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s is a shader; draw it with cw_draw", k->name);
  cw_result cr = cw__cmd_prep(c, CW__CMD_RECORD, "kernel launch");
  if (cr != CW_SUCCESS) return cr;
  unsigned maxg = c->limits.maxComputeWorkgroupsPerDimension;
  if (g.x > maxg || g.y > maxg || g.z > maxg)
    return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "kernel %s: grid (%u, %u, %u) exceeds the device limit of %u workgroups per dimension",
                   k->name, g.x, g.y, g.z, maxg);
  if (c->host && !k->host) return cw__host_launch(c, k, frame, g); /* reports why */
  cw__bound_stage *s = malloc(sizeof *s);
  unsigned char *args = malloc(k->args_size ? k->args_size : 1);
  cw_result r = s && args ? CW_SUCCESS : cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  if (r == CW_SUCCESS) r = cw__resolve_stage(c, k, ptrs, args_in, handles, 1, s, args);
  if (c->host) { /* the arguments are checked as for a GPU; the kernel runs now */
    free(s);
    free(args);
    return r == CW_SUCCESS ? cw__host_launch(c, k, frame, g) : r;
  }
  cw__compiled *m = NULL;
  if (r == CW_SUCCESS) m = cw__get_module(c, s, &r);
  if (m && g.x && g.y && g.z) { /* an empty grid does nothing */
    cw__push_scope(c);
    WGPUBindGroup bg[4];
    cw__make_groups(c, s, m, bg);
    /* In CWUA's pending encoder consecutive launches share one
     * compute pass; in the program's each launch has its own. */
    int keep = !cw__cmd.program;
    WGPUComputePassEncoder pass = cw__cmd.cpass; /* NULL in the program's encoder */
    if (!pass || cw__cmd.ctx != c) {
      pass = wgpuCommandEncoderBeginComputePass(cw__cmd_encoder(c), NULL);
      if (keep) cw__cmd.cpass = pass;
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
    cw__release_groups(s, bg);
    cw__pop_scope_async(c);
    cw__cmd_done(c);
  }
  free(s);
  free(args);
  return r;
}

void cw__launch(const cw__kernel *k, void *const *ptrs, const void *args, void *const *handles, const void *frame) {
  if (cw__in_draw(k)) return;
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (c) {
    pthread_mutex_lock(&c->lock);
    r = cw__launch_kernel(c, k, ptrs, args, handles, frame);
    pthread_mutex_unlock(&c->lock);
  }
  cw__tls_launch_result = r;
}

/* ------------------------------------------------------------- runtime: event
 * events and asynchronous device-to-host copies. */

struct cw_event {
  cw_context *ctx;
  WGPUFuture future;
  int done;      /* the future's callback has run */
  int finished;  /* results delivered; `result` is final */
  cw_result result;
  /* asynchronous device-to-host copy */
  WGPUBuffer staging;
  uint64_t skip;
  void *dst;
  size_t n;
  WGPUMapAsyncStatus map_status;
};

static void cw__on_work_done(WGPUQueueWorkDoneStatus s, WGPUStringView m, void *u1, void *u2) {
  ((cw_event *)u1)->done = 1;
  (void)s; (void)m; (void)u2;
}
static void cw__on_mapped(WGPUMapAsyncStatus s, WGPUStringView m, void *u1, void *u2) {
  cw_event *e = u1;
  e->map_status = s;
  e->done = 1;
  (void)m; (void)u2;
}

static cw_result cw__new_event(cw_context *c, cw_event **out, cw_event **e) {
  if (!out) return cw__fail(CW_ERROR_INVALID_VALUE, "event pointer is NULL");
  *out = NULL;
  *e = calloc(1, sizeof **e);
  if (!*e) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  (*e)->ctx = c;
  return CW_SUCCESS;
}

/* Records a work-done event. Caller holds the lock. */
static void cw__record(cw_context *c, cw_event *e) {
  if (c->host) { /* CPU contexts finish all work before returning */
    e->done = 1;
    return;
  }
  WGPUQueueWorkDoneCallbackInfo ci = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = cw__on_work_done;
  ci.userdata1 = e;
  e->future = wgpuQueueOnSubmittedWorkDone(c->queue, ci);
}

cw_result cw_event_record(cw_event **out) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  cw_event *e;
  if ((r = cw__new_event(c, out, &e)) != CW_SUCCESS) return r;
  pthread_mutex_lock(&c->lock);
  r = cw__cmd_prep(c, CW__CMD_SYNC, "cw_event_record");
  if (r == CW_SUCCESS) cw__record(c, e);
  pthread_mutex_unlock(&c->lock);
  if (r != CW_SUCCESS) {
    free(e);
    *out = NULL;
    return r;
  }
  *out = e;
  return CW_SUCCESS;
}

cw_result cw_memcpy_async(void *dst, const void *src, size_t n, cw_event **out) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  if (!dst || !src) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_memcpy_async: NULL pointer");
  cw_event *e;
  if ((r = cw__new_event(c, out, &e)) != CW_SUCCESS) return r;
  pthread_mutex_lock(&c->lock);
  size_t soff, doff;
  cw__alloc *sa = cw__lookup(c, src, &soff), *da = cw__lookup(c, dst, &doff);
  /* The event needs the copy submitted. */
  r = cw__cmd_prep(c, CW__CMD_SYNC, "cw_memcpy_async");
  if (r != CW_SUCCESS) {
    pthread_mutex_unlock(&c->lock);
  } else if (sa && !da && n && !c->host) {
    if (soff > sa->size || n > sa->size - soff) {
      r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_memcpy_async: %zu bytes at offset %zu overruns a %zu-byte allocation",
                  n, soff, sa->size);
    } else {
      WGPUBufferMapCallbackInfo ci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
      ci.mode = WGPUCallbackMode_WaitAnyOnly;
      ci.callback = cw__on_mapped;
      ci.userdata1 = e;
      e->dst = dst;
      e->n = n;
      cw__push_scope(c);
      e->future = cw__start_read(c, sa->buf, soff, n, &e->staging, &e->skip, ci);
      cw__pop_scope_async(c);
    }
    pthread_mutex_unlock(&c->lock);
  } else {
    /* Other directions are already asynchronous on the GPU side (or a host
     * copy); the event completes when the copy has. */
    pthread_mutex_unlock(&c->lock);
    r = cw_memcpy(dst, src, n);
    if (r == CW_SUCCESS) {
      pthread_mutex_lock(&c->lock);
      cw__cmd_submit(c);
      cw__record(c, e);
      pthread_mutex_unlock(&c->lock);
    }
  }
  if (r != CW_SUCCESS) {
    free(e);
    return r;
  }
  *out = e;
  return CW_SUCCESS;
}

/* Delivers the results of a completed event. Caller holds the lock. */
static cw_result cw__finish(cw_event *e) {
  cw_context *c = e->ctx;
  if (e->finished) return e->result;
  cw_result r = CW_SUCCESS;
  if (e->staging) {
    if (e->map_status == WGPUMapAsyncStatus_Success) {
      const unsigned char *p = wgpuBufferGetConstMappedRange(e->staging, 0, wgpuBufferGetSize(e->staging));
      memcpy(e->dst, p + e->skip, e->n);
    } else
      r = cw__fail(c->lost ? CW_ERROR_DEVICE_LOST : CW_ERROR_INTERNAL, "asynchronous copy: mapping failed (%d)",
                  (int)e->map_status);
    cw__put_staging(c, e->staging);
    e->staging = NULL;
  }
  cw_result r2 = cw__flush_errors(c), r3 = c->host ? CW_SUCCESS : cw__print_drain(c);
  if (r2 == CW_SUCCESS) r2 = r3;
  e->result = r != CW_SUCCESS ? r : r2;
  e->finished = 1;
  return e->result;
}

cw_result cw_event_wait(cw_event *e) {
  if (!e) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_event_wait: event is NULL");
  cw_context *c = e->ctx;
  pthread_mutex_lock(&c->lock);
  cw_result r = cw__cmd_prep(c, CW__CMD_SYNC, "cw_event_wait");
  if (r == CW_SUCCESS && !e->done) r = cw__wait(c, e->future);
  if (r == CW_SUCCESS) r = cw__finish(e);
  pthread_mutex_unlock(&c->lock);
  return r;
}

cw_result cw_event_query(cw_event *e) {
  if (!e) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_event_query: event is NULL");
  cw_context *c = e->ctx;
  pthread_mutex_lock(&c->lock);
  cw_result r = CW_SUCCESS;
  if (!e->done) {
    WGPUFutureWaitInfo w = {e->future, 0};
    WGPUWaitStatus s = wgpuInstanceWaitAny(c->instance, 1, &w, 0);
    if (s == WGPUWaitStatus_TimedOut) r = CW_NOT_READY;
    else if (s != WGPUWaitStatus_Success) r = cw__fail(CW_ERROR_INTERNAL, "wgpuInstanceWaitAny failed (%d)", (int)s);
  }
  if (r == CW_SUCCESS) r = cw__finish(e);
  pthread_mutex_unlock(&c->lock);
  return r;
}

void cw_event_destroy(cw_event *e) {
  if (!e) return;
  if (!e->finished) cw_event_wait(e);
  free(e);
}

/* ------------------------------------------------------------- runtime: texture
 * textures, samplers and texture copies. */

#define CW__ROUND_UP(x, a) (((x) + (a) - 1) / (a) * (a))

/* ------------------------------------------------------------- formats */
/* Every WebGPU texture format with a fixed block layout. renderable and
 * storage are the core (featureless) capabilities, used for default usages;
 * names are WebGPU's (WGSL texel format names for storage formats). */
#define CW__FMT(e, n, b, bw, bh, k, r, s, d) {WGPUTextureFormat_##e, n, b, bw, bh, k, r, s, d}
#define CW__FMT_F(e, n, b, bw, bh) CW__FMT(e, n, b, bw, bh, 'f', 0, 0, 0)
static const cw__format cw__formats[] = {
    CW__FMT(R8Unorm, "r8unorm", 1, 1, 1, 'f', 1, 0, 0),
    CW__FMT(R8Snorm, "r8snorm", 1, 1, 1, 'f', 0, 0, 0),
    CW__FMT(R8Uint, "r8uint", 1, 1, 1, 'i', 1, 0, 0),
    CW__FMT(R8Sint, "r8sint", 1, 1, 1, 's', 1, 0, 0),
    CW__FMT(R16Unorm, "r16unorm", 2, 1, 1, 'f', 0, 0, 0),
    CW__FMT(R16Snorm, "r16snorm", 2, 1, 1, 'f', 0, 0, 0),
    CW__FMT(R16Uint, "r16uint", 2, 1, 1, 'i', 1, 0, 0),
    CW__FMT(R16Sint, "r16sint", 2, 1, 1, 's', 1, 0, 0),
    CW__FMT(R16Float, "r16float", 2, 1, 1, 'f', 1, 0, 0),
    CW__FMT(RG8Unorm, "rg8unorm", 2, 1, 1, 'f', 1, 0, 0),
    CW__FMT(RG8Snorm, "rg8snorm", 2, 1, 1, 'f', 0, 0, 0),
    CW__FMT(RG8Uint, "rg8uint", 2, 1, 1, 'i', 1, 0, 0),
    CW__FMT(RG8Sint, "rg8sint", 2, 1, 1, 's', 1, 0, 0),
    CW__FMT(R32Float, "r32float", 4, 1, 1, 'u', 1, 1, 0),
    CW__FMT(R32Uint, "r32uint", 4, 1, 1, 'i', 1, 1, 0),
    CW__FMT(R32Sint, "r32sint", 4, 1, 1, 's', 1, 1, 0),
    CW__FMT(RG16Unorm, "rg16unorm", 4, 1, 1, 'f', 0, 0, 0),
    CW__FMT(RG16Snorm, "rg16snorm", 4, 1, 1, 'f', 0, 0, 0),
    CW__FMT(RG16Uint, "rg16uint", 4, 1, 1, 'i', 1, 0, 0),
    CW__FMT(RG16Sint, "rg16sint", 4, 1, 1, 's', 1, 0, 0),
    CW__FMT(RG16Float, "rg16float", 4, 1, 1, 'f', 1, 0, 0),
    CW__FMT(RGBA8Unorm, "rgba8unorm", 4, 1, 1, 'f', 1, 1, 0),
    CW__FMT(RGBA8UnormSrgb, "rgba8unorm-srgb", 4, 1, 1, 'f', 1, 0, 0),
    CW__FMT(RGBA8Snorm, "rgba8snorm", 4, 1, 1, 'f', 0, 1, 0),
    CW__FMT(RGBA8Uint, "rgba8uint", 4, 1, 1, 'i', 1, 1, 0),
    CW__FMT(RGBA8Sint, "rgba8sint", 4, 1, 1, 's', 1, 1, 0),
    CW__FMT(BGRA8Unorm, "bgra8unorm", 4, 1, 1, 'f', 1, 0, 0),
    CW__FMT(BGRA8UnormSrgb, "bgra8unorm-srgb", 4, 1, 1, 'f', 1, 0, 0),
    CW__FMT(RGB10A2Uint, "rgb10a2uint", 4, 1, 1, 'i', 1, 0, 0),
    CW__FMT(RGB10A2Unorm, "rgb10a2unorm", 4, 1, 1, 'f', 1, 0, 0),
    CW__FMT(RG11B10Ufloat, "rg11b10ufloat", 4, 1, 1, 'f', 0, 0, 0),
    CW__FMT(RGB9E5Ufloat, "rgb9e5ufloat", 4, 1, 1, 'f', 0, 0, 0),
    CW__FMT(RG32Float, "rg32float", 8, 1, 1, 'u', 1, 1, 0),
    CW__FMT(RG32Uint, "rg32uint", 8, 1, 1, 'i', 1, 1, 0),
    CW__FMT(RG32Sint, "rg32sint", 8, 1, 1, 's', 1, 1, 0),
    CW__FMT(RGBA16Unorm, "rgba16unorm", 8, 1, 1, 'f', 0, 0, 0),
    CW__FMT(RGBA16Snorm, "rgba16snorm", 8, 1, 1, 'f', 0, 0, 0),
    CW__FMT(RGBA16Uint, "rgba16uint", 8, 1, 1, 'i', 1, 1, 0),
    CW__FMT(RGBA16Sint, "rgba16sint", 8, 1, 1, 's', 1, 1, 0),
    CW__FMT(RGBA16Float, "rgba16float", 8, 1, 1, 'f', 1, 1, 0),
    CW__FMT(RGBA32Float, "rgba32float", 16, 1, 1, 'u', 1, 1, 0),
    CW__FMT(RGBA32Uint, "rgba32uint", 16, 1, 1, 'i', 1, 1, 0),
    CW__FMT(RGBA32Sint, "rgba32sint", 16, 1, 1, 's', 1, 1, 0),
    CW__FMT(Stencil8, "stencil8", 1, 1, 1, 'S', 1, 0, 0),
    CW__FMT(Depth16Unorm, "depth16unorm", 2, 1, 1, 'd', 1, 0, 2),
    CW__FMT(Depth24Plus, "depth24plus", 4, 1, 1, 'd', 1, 0, 0),
    CW__FMT(Depth24PlusStencil8, "depth24plus-stencil8", 4, 1, 1, 'D', 1, 0, 0),
    CW__FMT(Depth32Float, "depth32float", 4, 1, 1, 'd', 1, 0, 4),
    CW__FMT(Depth32FloatStencil8, "depth32float-stencil8", 5, 1, 1, 'D', 1, 0, 4),
    CW__FMT_F(BC1RGBAUnorm, "bc1-rgba-unorm", 8, 4, 4),
    CW__FMT_F(BC1RGBAUnormSrgb, "bc1-rgba-unorm-srgb", 8, 4, 4),
    CW__FMT_F(BC2RGBAUnorm, "bc2-rgba-unorm", 16, 4, 4),
    CW__FMT_F(BC2RGBAUnormSrgb, "bc2-rgba-unorm-srgb", 16, 4, 4),
    CW__FMT_F(BC3RGBAUnorm, "bc3-rgba-unorm", 16, 4, 4),
    CW__FMT_F(BC3RGBAUnormSrgb, "bc3-rgba-unorm-srgb", 16, 4, 4),
    CW__FMT_F(BC4RUnorm, "bc4-r-unorm", 8, 4, 4),
    CW__FMT_F(BC4RSnorm, "bc4-r-snorm", 8, 4, 4),
    CW__FMT_F(BC5RGUnorm, "bc5-rg-unorm", 16, 4, 4),
    CW__FMT_F(BC5RGSnorm, "bc5-rg-snorm", 16, 4, 4),
    CW__FMT_F(BC6HRGBUfloat, "bc6h-rgb-ufloat", 16, 4, 4),
    CW__FMT_F(BC6HRGBFloat, "bc6h-rgb-float", 16, 4, 4),
    CW__FMT_F(BC7RGBAUnorm, "bc7-rgba-unorm", 16, 4, 4),
    CW__FMT_F(BC7RGBAUnormSrgb, "bc7-rgba-unorm-srgb", 16, 4, 4),
    CW__FMT_F(ETC2RGB8Unorm, "etc2-rgb8unorm", 8, 4, 4),
    CW__FMT_F(ETC2RGB8UnormSrgb, "etc2-rgb8unorm-srgb", 8, 4, 4),
    CW__FMT_F(ETC2RGB8A1Unorm, "etc2-rgb8a1unorm", 8, 4, 4),
    CW__FMT_F(ETC2RGB8A1UnormSrgb, "etc2-rgb8a1unorm-srgb", 8, 4, 4),
    CW__FMT_F(ETC2RGBA8Unorm, "etc2-rgba8unorm", 16, 4, 4),
    CW__FMT_F(ETC2RGBA8UnormSrgb, "etc2-rgba8unorm-srgb", 16, 4, 4),
    CW__FMT_F(EACR11Unorm, "eac-r11unorm", 8, 4, 4),
    CW__FMT_F(EACR11Snorm, "eac-r11snorm", 8, 4, 4),
    CW__FMT_F(EACRG11Unorm, "eac-rg11unorm", 16, 4, 4),
    CW__FMT_F(EACRG11Snorm, "eac-rg11snorm", 16, 4, 4),
    CW__FMT_F(ASTC4x4Unorm, "astc-4x4-unorm", 16, 4, 4),
    CW__FMT_F(ASTC4x4UnormSrgb, "astc-4x4-unorm-srgb", 16, 4, 4),
    CW__FMT_F(ASTC5x4Unorm, "astc-5x4-unorm", 16, 5, 4),
    CW__FMT_F(ASTC5x4UnormSrgb, "astc-5x4-unorm-srgb", 16, 5, 4),
    CW__FMT_F(ASTC5x5Unorm, "astc-5x5-unorm", 16, 5, 5),
    CW__FMT_F(ASTC5x5UnormSrgb, "astc-5x5-unorm-srgb", 16, 5, 5),
    CW__FMT_F(ASTC6x5Unorm, "astc-6x5-unorm", 16, 6, 5),
    CW__FMT_F(ASTC6x5UnormSrgb, "astc-6x5-unorm-srgb", 16, 6, 5),
    CW__FMT_F(ASTC6x6Unorm, "astc-6x6-unorm", 16, 6, 6),
    CW__FMT_F(ASTC6x6UnormSrgb, "astc-6x6-unorm-srgb", 16, 6, 6),
    CW__FMT_F(ASTC8x5Unorm, "astc-8x5-unorm", 16, 8, 5),
    CW__FMT_F(ASTC8x5UnormSrgb, "astc-8x5-unorm-srgb", 16, 8, 5),
    CW__FMT_F(ASTC8x6Unorm, "astc-8x6-unorm", 16, 8, 6),
    CW__FMT_F(ASTC8x6UnormSrgb, "astc-8x6-unorm-srgb", 16, 8, 6),
    CW__FMT_F(ASTC8x8Unorm, "astc-8x8-unorm", 16, 8, 8),
    CW__FMT_F(ASTC8x8UnormSrgb, "astc-8x8-unorm-srgb", 16, 8, 8),
    CW__FMT_F(ASTC10x5Unorm, "astc-10x5-unorm", 16, 10, 5),
    CW__FMT_F(ASTC10x5UnormSrgb, "astc-10x5-unorm-srgb", 16, 10, 5),
    CW__FMT_F(ASTC10x6Unorm, "astc-10x6-unorm", 16, 10, 6),
    CW__FMT_F(ASTC10x6UnormSrgb, "astc-10x6-unorm-srgb", 16, 10, 6),
    CW__FMT_F(ASTC10x8Unorm, "astc-10x8-unorm", 16, 10, 8),
    CW__FMT_F(ASTC10x8UnormSrgb, "astc-10x8-unorm-srgb", 16, 10, 8),
    CW__FMT_F(ASTC10x10Unorm, "astc-10x10-unorm", 16, 10, 10),
    CW__FMT_F(ASTC10x10UnormSrgb, "astc-10x10-unorm-srgb", 16, 10, 10),
    CW__FMT_F(ASTC12x10Unorm, "astc-12x10-unorm", 16, 12, 10),
    CW__FMT_F(ASTC12x10UnormSrgb, "astc-12x10-unorm-srgb", 16, 12, 10),
    CW__FMT_F(ASTC12x12Unorm, "astc-12x12-unorm", 16, 12, 12),
    CW__FMT_F(ASTC12x12UnormSrgb, "astc-12x12-unorm-srgb", 16, 12, 12),
};
#undef CW__FMT
#undef CW__FMT_F

const cw__format *cw__format_info(WGPUTextureFormat f) {
  for (size_t i = 0; i < sizeof cw__formats / sizeof *cw__formats; ++i)
    if (cw__formats[i].format == f) return &cw__formats[i];
  return NULL;
}
const cw__format *cw__format_by_name(const char *name) {
  if (!name || !*name) return NULL;
  for (size_t i = 0; i < sizeof cw__formats / sizeof *cw__formats; ++i)
    if (!strcmp(cw__formats[i].name, name)) return &cw__formats[i];
  return NULL;
}

/* The device feature a format needs, or 0. */
static WGPUFeatureName cw__format_feature(WGPUTextureFormat f) {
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

static int cw__format_supported(cw_context *c, WGPUTextureFormat f, const char **feat) {
  WGPUFeatureName need = cw__format_feature(f);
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

static const char *cw__fmt_name(WGPUTextureFormat f) {
  const cw__format *i = cw__format_info(f);
  return i ? i->name : "this format";
}

/* ------------------------------------------------------------- registry */
static size_t cw__reg_slot(WGPUTextureView v, size_t cap) {
  uint64_t x = (uint64_t)(uintptr_t)v;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return (size_t)x & (cap - 1);
}

static void cw__reg_put(struct cw__texture **tab, size_t cap, struct cw__texture *t) {
  size_t i = cw__reg_slot(t->view, cap);
  while (tab[i]) i = (i + 1) & (cap - 1);
  tab[i] = t;
}

struct cw__texture *cw__registry_find(cw_context *c, WGPUTextureView v) {
  if (!v || !c->reg_n) return NULL;
  for (size_t i = cw__reg_slot(v, c->reg_cap);; i = (i + 1) & (c->reg_cap - 1)) {
    if (!c->reg[i]) return NULL;
    if (c->reg[i]->view == v) return c->reg[i];
  }
}

static int cw__registry_add(cw_context *c, struct cw__texture *t) {
  if ((c->reg_n + 1) * 2 > c->reg_cap) {
    size_t cap = c->reg_cap ? c->reg_cap * 2 : 64;
    struct cw__texture **tab = calloc(cap, sizeof *tab);
    if (!tab) return 0;
    for (size_t i = 0; i < c->reg_cap; ++i)
      if (c->reg[i]) cw__reg_put(tab, cap, c->reg[i]);
    free(c->reg);
    c->reg = tab;
    c->reg_cap = cap;
  }
  cw__reg_put(c->reg, c->reg_cap, t);
  c->reg_n++;
  return 1;
}

static void cw__registry_remove(cw_context *c, struct cw__texture *t) {
  if (!c->reg_n) return;
  size_t m = c->reg_cap - 1, i = cw__reg_slot(t->view, c->reg_cap);
  while (c->reg[i] && c->reg[i] != t) i = (i + 1) & m;
  if (!c->reg[i]) return;
  c->reg[i] = NULL;
  c->reg_n--;
  /* Reinsert the rest of the cluster, so lookups don't stop at the gap. */
  for (size_t j = (i + 1) & m; c->reg[j]; j = (j + 1) & m) {
    struct cw__texture *x = c->reg[j];
    c->reg[j] = NULL;
    cw__reg_put(c->reg, c->reg_cap, x);
  }
}

/* ------------------------------------------------------------- textures */
/* Releases t; destroys an owned texture at once unless recorded commands may
 * still use it (`pending`), when WebGPU frees it after the work is done. */
static void cw__release_texture(struct cw__texture *t, int pending) {
  for (unsigned i = 0; i < t->nviews; ++i) wgpuTextureViewRelease(t->views[i].view);
  if (t->view) wgpuTextureViewRelease(t->view);
  if (t->owned && !pending) wgpuTextureDestroy(t->tex);
  wgpuTextureRelease(t->tex);
  free(t);
}

/* Makes t's own view (all its mip levels and layers) and registers it.
 * Caller holds the lock. */
static cw_result cw__publish_texture(cw_context *c, struct cw__texture *t, const char *cw__what) {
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
  cw__push_scope(c);
  t->view = wgpuTextureCreateView(t->tex, &vd);
  cw_result r = cw__pop_scope_now(c, CW_ERROR_VALIDATION, cw__what);
  if (r == CW_SUCCESS && !cw__registry_add(c, t)) r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  if (r != CW_SUCCESS) return r;
  t->next = c->textures;
  c->textures = t;
  return CW_SUCCESS;
}

cw_result cw_texture_create(const cw_texture_desc *d, cw_texture *out) {
  cw_result r = CW_SUCCESS;
  if (out) *out = (cw_texture){0};
  cw_context *c = cw__current(&r);
  if (!c) return r;
  CW__NEED_GPU(c, "textures");
  if (!d || !out) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_texture_create: desc and out must not be NULL");
  if (!d->width) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_texture_create: width is 0");
  const char *feat = NULL;
  pthread_mutex_lock(&c->lock);
  if (!cw__format_supported(c, d->format, &feat)) {
    pthread_mutex_unlock(&c->lock);
    return cw__fail(CW_ERROR_UNSUPPORTED, "cw_texture_create: %s needs the %s feature, which the device lacks",
                   cw__fmt_name(d->format), feat);
  }
  const cw__format *f = cw__format_info(d->format);
  WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
  td.label = CW__SV(d->label ? d->label : "cwua texture");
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
  struct cw__texture *t = calloc(1, sizeof *t);
  if (!t) {
    pthread_mutex_unlock(&c->lock);
    return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  }
  cw__push_scope(c);
  t->tex = wgpuDeviceCreateTexture(c->device, &td);
  r = cw__pop_scope_now(c, CW_ERROR_VALIDATION, "cw_texture_create");
  if (r != CW_SUCCESS) {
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
  r = cw__publish_texture(c, t, "cw_texture_create");
  if (r != CW_SUCCESS) {
    cw__release_texture(t, 0);
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  pthread_mutex_unlock(&c->lock);
  out->texture = t->tex;
  out->view = t->view;
  return CW_SUCCESS;
}

/* The cw_texture behind t in the current context. Locks the context on
 * success. */
static cw_result cw__find_texture(cw_texture t, cw_context **cp, struct cw__texture **out, const char *cw__what) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  if (!t.view) return cw__fail(CW_ERROR_INVALID_VALUE, "%s: the texture is empty (its view is NULL)", cw__what);
  pthread_mutex_lock(&c->lock);
  struct cw__texture *x = cw__registry_find(c, t.view);
  if (!x) {
    pthread_mutex_unlock(&c->lock);
    return cw__fail(CW_ERROR_INVALID_VALUE,
                    "%s: not a cw_texture of the current context (or already destroyed); for other textures use "
                    "the WebGPU handles directly", cw__what);
  }
  *cp = c;
  *out = x;
  return CW_SUCCESS;
}

cw_result cw_texture_view(cw_texture pt, const cw_texture_view_desc *d, cw_texture *out) {
  if (!out) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_texture_view: out must not be NULL");
  *out = (cw_texture){0};
  cw_context *c = NULL;
  struct cw__texture *p = NULL;
  cw_result r = cw__find_texture(pt, &c, &p, "cw_texture_view");
  if (r != CW_SUCCESS) return r;
  cw_texture_view_desc z = {0};
  if (!d) d = &z;
  if (d->base_mip_level >= p->mip_count || (d->mip_level_count && d->mip_level_count > p->mip_count - d->base_mip_level))
    r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_texture_view: mip levels %u+%u exceed the texture's %u", d->base_mip_level,
                 d->mip_level_count, p->mip_count);
  else if (d->base_array_layer >= p->layer_count ||
           (d->array_layer_count && d->array_layer_count > p->layer_count - d->base_array_layer))
    r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_texture_view: layers %u+%u exceed the texture's %u", d->base_array_layer,
                 d->array_layer_count, p->layer_count);
  struct cw__texture *t = r == CW_SUCCESS ? calloc(1, sizeof *t) : NULL;
  if (r == CW_SUCCESS && !t) r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  if (r != CW_SUCCESS) {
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
  r = cw__publish_texture(c, t, "cw_texture_view");
  if (r != CW_SUCCESS) {
    cw__release_texture(t, 0);
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  p->nchildren++;
  pthread_mutex_unlock(&c->lock);
  out->texture = t->tex;
  out->view = t->view;
  return CW_SUCCESS;
}

cw_result cw_texture_destroy(cw_texture tt) {
  if (!tt.view && !tt.texture) return CW_SUCCESS;
  cw_context *c = NULL;
  struct cw__texture *t = NULL;
  cw_result r = cw__find_texture(tt, &c, &t, "cw_texture_destroy");
  if (r != CW_SUCCESS) return r;
  if (t->nchildren) {
    pthread_mutex_unlock(&c->lock);
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_texture_destroy: the texture still has %d view(s); destroy them first",
                   t->nchildren);
  }
  struct cw__texture **pp = &c->textures;
  while (*pp && *pp != t) pp = &(*pp)->next;
  if (*pp) *pp = t->next;
  cw__registry_remove(c, t);
  if (t->parent) t->parent->nchildren--;
  cw__release_texture(t, cw__cmd_pending(c));
  pthread_mutex_unlock(&c->lock);
  return CW_SUCCESS;
}

void cw__free_textures(cw_context *c) {
  while (c->textures) {
    struct cw__texture *t = c->textures;
    c->textures = t->next;
    cw__release_texture(t, 0);
  }
  free(c->reg);
  c->reg = NULL;
  c->reg_cap = c->reg_n = 0;
}

WGPUTextureView cw__texture_view(cw_context *c, struct cw__texture *t, WGPUTextureViewDimension dim,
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
  cw__push_scope(c);
  WGPUTextureView v = wgpuTextureCreateView(t->tex, &vd);
  cw__pop_scope_async(c);
  if (t->nviews < sizeof t->views / sizeof *t->views) {
    cw__view *x = &t->views[t->nviews++];
    x->dim = dim;
    x->aspect = aspect;
    x->single_mip = single_mip;
    x->view = v;
  } else {
    /* Rarely more than a few kinds per texture: drop the oldest (bind
     * groups and passes that use it hold their own references). */
    wgpuTextureViewRelease(t->views[0].view);
    memmove(t->views, t->views + 1, (t->nviews - 1) * sizeof *t->views);
    cw__view *x = &t->views[t->nviews - 1];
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
} cw__copy;

/* Plans a copy of size (NULL or zero fields: to the edge of the level) at
 * ti, from what WebGPU reports about the texture. */
static cw_result cw__plan_copy(const WGPUTexelCopyTextureInfo *ti, const WGPUExtent3D *size, cw__copy *cp,
                               const char *cw__what) {
  if (!ti || !ti->texture) return cw__fail(CW_ERROR_INVALID_VALUE, "%s: the texture must not be NULL", cw__what);
  WGPUTexture tx = ti->texture;
  const cw__format *f = cw__format_info(wgpuTextureGetFormat(tx));
  if (!f) return cw__fail(CW_ERROR_UNSUPPORTED, "%s: copies of this texture format are not supported", cw__what);
  if (wgpuTextureGetSampleCount(tx) > 1)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s: multisampled textures cannot be copied", cw__what);
  uint32_t mips = wgpuTextureGetMipLevelCount(tx);
  if (ti->mipLevel >= mips)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s: mip level %u, but the texture has %u", cw__what, ti->mipLevel, mips);
  unsigned bytes = f->bytes;
  if (f->kind == 'D' || f->kind == 'd' || f->kind == 'S') {
    WGPUTextureAspect a = ti->aspect;
    if (a == WGPUTextureAspect_All || a == WGPUTextureAspect_Undefined)
      a = f->kind == 'd' ? WGPUTextureAspect_DepthOnly : f->kind == 'S' ? WGPUTextureAspect_StencilOnly : a;
    if (a == WGPUTextureAspect_DepthOnly) bytes = f->depth_bytes;
    else if (a == WGPUTextureAspect_StencilOnly) bytes = 1;
    else return cw__fail(CW_ERROR_INVALID_VALUE, "%s: give the aspect (depth or stencil) to copy of %s", cw__what, f->name);
    if (!bytes) return cw__fail(CW_ERROR_INVALID_VALUE, "%s: the depth of %s cannot be copied", cw__what, f->name);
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
  w = CW__ROUND_UP(w, f->bw);
  h = CW__ROUND_UP(h, f->bh);
  const WGPUOrigin3D *o = &ti->origin;
  if (o->x >= w || o->y >= h || o->z >= d)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s: origin (%u, %u, %u) is outside the %ux%ux%u level", cw__what, o->x,
                   o->y, o->z, w, h, d);
  cp->size.width = size && size->width ? size->width : w - o->x;
  cp->size.height = size && size->height ? size->height : h - o->y;
  cp->size.depthOrArrayLayers = size && size->depthOrArrayLayers ? size->depthOrArrayLayers : d - o->z;
  cp->tex = *ti;
  if (!cp->tex.aspect) cp->tex.aspect = WGPUTextureAspect_All;
  cp->tight_bpr = (cp->size.width + f->bw - 1) / f->bw * bytes;
  cp->rows = (cp->size.height + f->bh - 1) / f->bh;
  cp->layers = cp->size.depthOrArrayLayers;
  return CW_SUCCESS;
}

/* A cw_texture region as a WebGPU copy location and size (zeros: to the
 * edge of the level, and of the texture's layers). */
static cw_result cw__region_copy(const struct cw__texture *t, const cw_texture_region *rg, WGPUTexelCopyTextureInfo *ti,
                                 WGPUExtent3D *sz, const char *cw__what) {
  cw_texture_region z = {0};
  if (!rg) rg = &z;
  if (rg->mip_level >= t->mip_count)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s: mip level %u, but the texture has %u", cw__what, rg->mip_level,
                    t->mip_count);
  int is3d = t->dim == WGPUTextureDimension_3D;
  if (!is3d && rg->z >= t->layer_count)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s: layer %u, but the texture has %u", cw__what, rg->z, t->layer_count);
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
  return CW_SUCCESS;
}

/* Bytes spanned by a copy with the given layout. */
static uint64_t cw__span(const cw__copy *cp, uint64_t bpr, uint64_t rpi) {
  if (!cp->rows || !cp->layers || !cp->tight_bpr) return 0;
  return bpr * rpi * (cp->layers - 1) + bpr * (cp->rows - 1) + cp->tight_bpr;
}

static cw_result cw__copy_to(cw_context *c, const WGPUTexelCopyTextureInfo *ti, const WGPUExtent3D *size,
                             const void *src, size_t bytes_per_row, size_t rows_per_image, const char *cw__what) {
  if (!src) return cw__fail(CW_ERROR_INVALID_VALUE, "%s: the source must not be NULL", cw__what);
  cw__copy cp;
  cw_result r = cw__plan_copy(ti, size, &cp, cw__what);
  if (r != CW_SUCCESS) return r;
  uint64_t bpr = bytes_per_row ? bytes_per_row : cp.tight_bpr, rpi = rows_per_image ? rows_per_image : cp.rows;
  if (bpr < cp.tight_bpr || rpi < cp.rows)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s: rows of %llu bytes / images of %llu rows are too small for the region",
                   cw__what, (unsigned long long)bpr, (unsigned long long)rpi);
  WGPUTexelCopyBufferLayout lay = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
  lay.bytesPerRow = (uint32_t)bpr;
  lay.rowsPerImage = (uint32_t)rpi;
  pthread_mutex_lock(&c->lock);
  size_t off;
  cw__alloc *a = cw__lookup(c, src, &off);
  if ((r = cw__cmd_prep(c, CW__CMD_RECORD, cw__what)) != CW_SUCCESS) {
  } else if (a) {
    if (bpr % 256 && cp.rows * cp.layers > 1)
      r = cw__fail(CW_ERROR_INVALID_VALUE, "%s: copies from device memory need bytes_per_row to be a multiple of 256 "
                                            "(it is %llu)", cw__what, (unsigned long long)bpr);
    else if (off + cw__span(&cp, bpr, rpi) > a->size)
      r = cw__fail(CW_ERROR_INVALID_VALUE, "%s: the region overruns the source allocation", cw__what);
    else {
      WGPUTexelCopyBufferInfo bi = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
      bi.buffer = a->buf;
      bi.layout = lay;
      bi.layout.offset = off;
      cw__push_scope(c);
      WGPUCommandEncoder e = cw__cmd_encoder(c);
      wgpuCommandEncoderCopyBufferToTexture(e, &bi, &cp.tex, &cp.size);
      cw__pop_scope_async(c);
      cw__cmd_done(c);
    }
  } else if (!cw__cmd.program) { /* a queue write after the work before it */
    cw__push_scope(c);
    cw__cmd_submit(c);
    wgpuQueueWriteTexture(c->queue, &cp.tex, src, cw__span(&cp, bpr, rpi), &lay, &cp.size);
    cw__pop_scope_async(c);
  } else { /* the program's encoder: staged with rows padded to 256, then copied */
    uint32_t pbpr = CW__ROUND_UP(cp.tight_bpr, 256);
    uint64_t n = (uint64_t)pbpr * cp.rows * cp.layers;
    unsigned char *tmp = n ? calloc(1, n) : NULL;
    if (n && !tmp) r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    else if (n) {
      const unsigned char *in = src;
      for (uint32_t z = 0; z < cp.layers; ++z)
        for (uint32_t y = 0; y < cp.rows; ++y)
          memcpy(tmp + ((uint64_t)z * cp.rows + y) * pbpr, in + z * rpi * bpr + y * bpr, cp.tight_bpr);
      cw__push_scope(c);
      WGPUBuffer up = cw__upload_buffer(c, tmp, n);
      WGPUTexelCopyBufferInfo bi = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
      bi.buffer = up;
      bi.layout.bytesPerRow = pbpr;
      bi.layout.rowsPerImage = cp.rows;
      WGPUCommandEncoder e = cw__cmd_encoder(c);
      wgpuCommandEncoderCopyBufferToTexture(e, &bi, &cp.tex, &cp.size);
      wgpuBufferRelease(up);
      cw__pop_scope_async(c);
      free(tmp);
    }
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

static void cw__on_texture_map(WGPUMapAsyncStatus s, WGPUStringView m, void *u1, void *u2) {
  *(WGPUMapAsyncStatus *)u1 = s;
  (void)m; (void)u2;
}

static cw_result cw__copy_from(cw_context *c, void *dst, const WGPUTexelCopyTextureInfo *ti, const WGPUExtent3D *size,
                               size_t bytes_per_row, size_t rows_per_image, const char *cw__what) {
  if (!dst) return cw__fail(CW_ERROR_INVALID_VALUE, "%s: the destination must not be NULL", cw__what);
  cw__copy cp;
  cw_result r = cw__plan_copy(ti, size, &cp, cw__what);
  if (r != CW_SUCCESS) return r;
  uint64_t bpr = bytes_per_row ? bytes_per_row : cp.tight_bpr, rpi = rows_per_image ? rows_per_image : cp.rows;
  if (bpr < cp.tight_bpr || rpi < cp.rows)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s: rows of %llu bytes / images of %llu rows are too small for the region",
                   cw__what, (unsigned long long)bpr, (unsigned long long)rpi);
  pthread_mutex_lock(&c->lock);
  size_t off;
  cw__alloc *a = cw__lookup(c, dst, &off);
  WGPUTexelCopyBufferInfo bi = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
  if ((r = cw__cmd_prep(c, a ? CW__CMD_RECORD : CW__CMD_SYNC, cw__what)) != CW_SUCCESS) {
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  if (a) {
    if (bpr % 256 && cp.rows * cp.layers > 1)
      r = cw__fail(CW_ERROR_INVALID_VALUE, "%s: copies to device memory need bytes_per_row to be a multiple of 256 "
                                            "(it is %llu)", cw__what, (unsigned long long)bpr);
    else if (off % 4)
      r = cw__fail(CW_ERROR_INVALID_VALUE, "%s: the destination must be 4-byte aligned", cw__what);
    else if (off + cw__span(&cp, bpr, rpi) > a->size)
      r = cw__fail(CW_ERROR_INVALID_VALUE, "%s: the region overruns the destination allocation", cw__what);
    else {
      bi.buffer = a->buf;
      bi.layout.offset = off;
      bi.layout.bytesPerRow = (uint32_t)bpr;
      bi.layout.rowsPerImage = (uint32_t)rpi;
      cw__push_scope(c);
      WGPUCommandEncoder e = cw__cmd_encoder(c);
      wgpuCommandEncoderCopyTextureToBuffer(e, &cp.tex, &bi, &cp.size);
      cw__pop_scope_async(c);
      cw__cmd_done(c);
    }
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  /* To host memory: through a staging buffer with rows padded to 256. */
  uint32_t pbpr = CW__ROUND_UP(cp.tight_bpr, 256);
  uint64_t n = (uint64_t)pbpr * cp.rows * cp.layers;
  if (!n) {
    pthread_mutex_unlock(&c->lock);
    return CW_SUCCESS;
  }
  WGPUBuffer st = cw__get_staging(c, n);
  bi.buffer = st;
  bi.layout.bytesPerRow = pbpr;
  bi.layout.rowsPerImage = cp.rows;
  cw__push_scope(c);
  WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(c->device, NULL);
  wgpuCommandEncoderCopyTextureToBuffer(e, &cp.tex, &bi, &cp.size);
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(e, NULL);
  wgpuQueueSubmit(c->queue, 1, &cb);
  wgpuCommandBufferRelease(cb);
  wgpuCommandEncoderRelease(e);
  WGPUMapAsyncStatus ms = 0;
  WGPUBufferMapCallbackInfo ci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = cw__on_texture_map;
  ci.userdata1 = &ms;
  r = cw__wait(c, wgpuBufferMapAsync(st, WGPUMapMode_Read, 0, wgpuBufferGetSize(st), ci));
  cw_result r2 = cw__pop_scope_now(c, CW_ERROR_VALIDATION, cw__what);
  if (r == CW_SUCCESS) r = r2;
  if (r == CW_SUCCESS && ms != WGPUMapAsyncStatus_Success)
    r = cw__fail(c->lost ? CW_ERROR_DEVICE_LOST : CW_ERROR_INTERNAL, "%s: mapping failed (%d)", cw__what, (int)ms);
  if (r == CW_SUCCESS) {
    const unsigned char *p = wgpuBufferGetConstMappedRange(st, 0, wgpuBufferGetSize(st));
    unsigned char *o = dst;
    for (uint32_t z = 0; z < cp.layers; ++z)
      for (uint32_t y = 0; y < cp.rows; ++y)
        memcpy(o + z * rpi * bpr + y * bpr, p + ((uint64_t)z * cp.rows + y) * pbpr, cp.tight_bpr);
  }
  cw__put_staging(c, st);
  pthread_mutex_unlock(&c->lock);
  return r;
}

cw_result cw_memcpy_to_texture(const WGPUTexelCopyTextureInfo *texture, const WGPUExtent3D *size, const void *src,
                               size_t bytes_per_row, size_t rows_per_image) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  CW__NEED_GPU(c, "textures");
  return cw__copy_to(c, texture, size, src, bytes_per_row, rows_per_image, "cw_memcpy_to_texture");
}

cw_result cw_memcpy_from_texture(void *dst, const WGPUTexelCopyTextureInfo *texture, const WGPUExtent3D *size,
                                 size_t bytes_per_row, size_t rows_per_image) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  CW__NEED_GPU(c, "textures");
  return cw__copy_from(c, dst, texture, size, bytes_per_row, rows_per_image, "cw_memcpy_from_texture");
}

cw_result cw_texture_write(cw_texture dst, const cw_texture_region *region, const void *src, size_t bytes_per_row,
                           size_t rows_per_image) {
  static const char cw__what[] = "cw_texture_write";
  cw_context *c = NULL;
  struct cw__texture *t = NULL;
  cw_result r = cw__find_texture(dst, &c, &t, cw__what);
  if (r != CW_SUCCESS) return r;
  WGPUTexelCopyTextureInfo ti;
  WGPUExtent3D sz;
  r = cw__region_copy(t, region, &ti, &sz, cw__what);
  pthread_mutex_unlock(&c->lock);
  return r == CW_SUCCESS ? cw__copy_to(c, &ti, &sz, src, bytes_per_row, rows_per_image, cw__what) : r;
}

cw_result cw_texture_read(void *dst, cw_texture src, const cw_texture_region *region, size_t bytes_per_row,
                          size_t rows_per_image) {
  static const char cw__what[] = "cw_texture_read";
  cw_context *c = NULL;
  struct cw__texture *t = NULL;
  cw_result r = cw__find_texture(src, &c, &t, cw__what);
  if (r != CW_SUCCESS) return r;
  WGPUTexelCopyTextureInfo ti;
  WGPUExtent3D sz;
  r = cw__region_copy(t, region, &ti, &sz, cw__what);
  pthread_mutex_unlock(&c->lock);
  return r == CW_SUCCESS ? cw__copy_from(c, dst, &ti, &sz, bytes_per_row, rows_per_image, cw__what) : r;
}

/* ------------------------------------------------------------- samplers */
cw_result cw_sampler_create(const WGPUSamplerDescriptor *desc, WGPUSampler *out) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  CW__NEED_GPU(c, "samplers");
  if (!out) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_sampler_create: out must not be NULL");
  *out = NULL;
  WGPUSamplerDescriptor d = WGPU_SAMPLER_DESCRIPTOR_INIT;
  if (desc) d = *desc;
  if (d.lodMaxClamp == 0 && d.lodMinClamp == 0) d.lodMaxClamp = 32;
  if (!d.maxAnisotropy) d.maxAnisotropy = 1;
  pthread_mutex_lock(&c->lock);
  cw__push_scope(c);
  WGPUSampler s = wgpuDeviceCreateSampler(c->device, &d);
  r = cw__pop_scope_now(c, CW_ERROR_VALIDATION, "cw_sampler_create");
  pthread_mutex_unlock(&c->lock);
  if (r != CW_SUCCESS) {
    if (s) wgpuSamplerRelease(s);
    return r;
  }
  *out = s;
  return CW_SUCCESS;
}

/* ------------------------------------------------------------- runtime: render
 * render passes, render pipelines and draws.
 *
 * cw_draw expands to calls of the two shaders' stubs between
 * cw__draw_start and cw__draw_finish. Each stub hands its converted
 * arguments to cw__shader_args; cw__draw_finish resolves them like a
 * launch's, finds or creates the render pipeline for the shaders' modules,
 * the current render pass's formats and the config's state, and records
 * the draw into that pass. */

/* ------------------------------------------------------------- passes */
const WGPUBlendState cw_blend_alpha = {
    .color = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_SrcAlpha,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha},
    .alpha = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha}};
const WGPUBlendState cw_blend_additive = {
    .color = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One, .dstFactor = WGPUBlendFactor_One},
    .alpha = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One, .dstFactor = WGPUBlendFactor_One}};
const WGPUBlendState cw_blend_premultiplied = {
    .color = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha},
    .alpha = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha}};

static int cw__has_depth(WGPUTextureFormat f) {
  const cw__format *i = cw__format_info(f);
  return i && (i->kind == 'd' || i->kind == 'D');
}
static int cw__has_stencil(WGPUTextureFormat f) {
  const cw__format *i = cw__format_info(f);
  return i && (i->kind == 'S' || i->kind == 'D');
}

/* Formats, sample count and key of a config's targets, and their
 * attachments (loaded and stored or discarded) when ca is not NULL. */
static cw_result cw__pass_formats(cw_context *c, const cw_draw_config *d, cw__rpass *p,
                                WGPURenderPassColorAttachment *ca, WGPURenderPassDepthStencilAttachment *da,
                                const char *cw__what) {
  memset(p, 0, sizeof *p);
  for (unsigned i = 0; i < CW_MAX_COLOR_ATTACHMENTS; ++i) {
    const cw_color_attachment *a = &d->color[i];
    if (!a->view) break;
    struct cw__texture *t = cw__registry_find(c, a->view);
    uint32_t s;
    if (t) {
      if (a->format && a->format != t->format)
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s: color target %u is %s, not the format given", cw__what, i,
                        cw__fmt_name(t->format));
      p->color[i] = t->format;
      s = t->samples;
    } else {
      if (!a->format)
        return cw__fail(CW_ERROR_INVALID_VALUE,
                        "%s: color target %u needs its format (only a cw_texture's view can leave it out)",
                        cw__what, i);
      p->color[i] = a->format;
      s = a->sample_count ? a->sample_count : 1;
    }
    if (p->samples && s != p->samples)
      return cw__fail(CW_ERROR_INVALID_VALUE, "%s: targets have different sample counts (%u and %u)", cw__what,
                     p->samples, s);
    p->samples = s;
    p->key.color[i] = a->view;
    p->key.resolve[i] = a->resolve_view;
    p->key.slice[i] = a->depth_slice;
    p->key.discard[i] = a->discard != 0;
    if (ca) {
      WGPURenderPassColorAttachment x = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
      x.view = t ? cw__texture_view(c, t, 0, WGPUTextureAspect_All, 1) : a->view;
      if (t ? t->dim == WGPUTextureDimension_3D : a->depth_slice != 0) x.depthSlice = a->depth_slice;
      struct cw__texture *rt = cw__registry_find(c, a->resolve_view);
      x.resolveTarget = rt ? cw__texture_view(c, rt, 0, WGPUTextureAspect_All, 1) : a->resolve_view;
      x.loadOp = WGPULoadOp_Load;
      x.storeOp = a->discard ? WGPUStoreOp_Discard : WGPUStoreOp_Store;
      ca[i] = x;
    }
    p->ncolor = i + 1;
  }
  p->depth = WGPUTextureFormat_Undefined;
  const cw_depth_stencil_attachment *a = &d->depth;
  if (a->view) {
    struct cw__texture *t = cw__registry_find(c, a->view);
    uint32_t s;
    if (t) {
      if (a->format && a->format != t->format)
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s: the depth/stencil target is %s, not the format given", cw__what,
                        cw__fmt_name(t->format));
      p->depth = t->format;
      s = t->samples;
    } else {
      if (!a->format)
        return cw__fail(CW_ERROR_INVALID_VALUE,
                        "%s: the depth/stencil target needs its format (only a cw_texture's view can leave it out)",
                        cw__what);
      p->depth = a->format;
      s = a->sample_count ? a->sample_count : 1;
    }
    if (p->samples && s != p->samples)
      return cw__fail(CW_ERROR_INVALID_VALUE, "%s: targets have different sample counts (%u and %u)", cw__what,
                     p->samples, s);
    p->samples = s;
    p->key.depth = a->view;
    p->key.depth_ro = a->depth_read_only != 0;
    p->key.stencil_ro = a->stencil_read_only != 0;
    p->key.depth_discard = a->discard != 0;
    if (da) {
      WGPURenderPassDepthStencilAttachment x = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
      x.view = t ? cw__texture_view(c, t, 0, WGPUTextureAspect_All, 1) : a->view;
      x.depthClearValue = 0; /* (the default, NaN, is rejected by the wasm bindings even when unused) */
      WGPUStoreOp st = a->discard ? WGPUStoreOp_Discard : WGPUStoreOp_Store;
      if (cw__has_depth(p->depth) || !cw__format_info(p->depth)) {
        x.depthReadOnly = a->depth_read_only != 0;
        if (!a->depth_read_only) {
          x.depthLoadOp = WGPULoadOp_Load;
          x.depthStoreOp = st;
        }
      }
      if (cw__has_stencil(p->depth)) {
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
  return CW_SUCCESS;
}

/* ------------------------------------------------------------- clears */
static cw__clear *cw__find_clear(WGPUTextureView key, int depth) {
  for (unsigned i = 0; i < cw__cmd.nclears; ++i)
    if (cw__cmd.clears[i].key == key && cw__cmd.clears[i].depth == depth) return &cw__cmd.clears[i];
  return NULL;
}
static void cw__drop_clear(cw__clear *x) {
  wgpuTextureViewRelease(x->key);
  wgpuTextureViewRelease(x->att);
  *x = cw__cmd.clears[--cw__cmd.nclears];
}

void cw__cmd_flush_clears(cw_context *c) {
  WGPUCommandEncoder e = cw__cmd_raw_encoder(c);
  cw__cmd_end_compute();
  for (unsigned i = 0; i < cw__cmd.nclears; ++i) {
    cw__clear *x = &cw__cmd.clears[i];
    WGPURenderPassDescriptor rd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
    WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
    WGPURenderPassDepthStencilAttachment da = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
    rd.label = CW__SV("cwua clear");
    if (x->depth) {
      da.view = x->att;
      da.depthClearValue = 0;
      if (cw__has_depth(x->format)) {
        da.depthLoadOp = WGPULoadOp_Clear;
        da.depthStoreOp = WGPUStoreOp_Store;
        da.depthClearValue = x->d;
      }
      if (cw__has_stencil(x->format)) {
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
    cw__push_scope(c);
    WGPURenderPassEncoder pe = wgpuCommandEncoderBeginRenderPass(e, &rd);
    wgpuRenderPassEncoderEnd(pe);
    wgpuRenderPassEncoderRelease(pe);
    cw__pop_scope_async(c);
    wgpuTextureViewRelease(x->key);
    wgpuTextureViewRelease(x->att);
  }
  cw__cmd.nclears = 0;
}

static cw_result cw__add_clear(WGPUTextureView view, WGPUTextureFormat format, int depth, WGPUColor color, float d,
                               uint32_t stencil, const char *what) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  CW__NEED_GPU(c, what);
  if (!view) return cw__fail(CW_ERROR_INVALID_VALUE, "%s: view is NULL", what);
  pthread_mutex_lock(&c->lock);
  struct cw__texture *t = cw__registry_find(c, view);
  if (c->lost) r = cw__fail(CW_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if ((r = cw__cmd_prep(c, CW__CMD_RECORD, what)) != CW_SUCCESS) {
  } else if (t && format && format != t->format)
    r = cw__fail(CW_ERROR_INVALID_VALUE, "%s: the view is %s, not the format given", what, cw__fmt_name(t->format));
  else if (depth && !t && !format)
    r = cw__fail(CW_ERROR_INVALID_VALUE, "%s: the view needs its format (only a cw_texture's view can leave it out)",
                 what);
  else if (depth && !cw__has_depth(t ? t->format : format) && !cw__has_stencil(t ? t->format : format))
    r = cw__fail(CW_ERROR_INVALID_VALUE, "%s: %s is not a depth or stencil format", what,
                 cw__fmt_name(t ? t->format : format));
  if (r == CW_SUCCESS) {
    cw__cmd_end_pass(); /* after the draws before it */
    cw__clear *x = cw__find_clear(view, depth);
    if (x) cw__drop_clear(x); /* the later clear wins */
    if (cw__cmd.nclears == cw__cmd.cap_clears) {
      unsigned n = cw__cmd.cap_clears ? 2 * cw__cmd.cap_clears : 4;
      cw__clear *p = realloc(cw__cmd.clears, n * sizeof *p);
      if (!p) r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
      else {
        cw__cmd.clears = p;
        cw__cmd.cap_clears = n;
      }
    }
  }
  if (r == CW_SUCCESS) {
    cw__clear *x = &cw__cmd.clears[cw__cmd.nclears++];
    x->key = view;
    x->att = t ? cw__texture_view(c, t, 0, WGPUTextureAspect_All, 1) : view;
    wgpuTextureViewAddRef(x->key);
    wgpuTextureViewAddRef(x->att);
    x->depth = depth;
    x->color = color;
    x->d = d;
    x->stencil = stencil;
    x->format = t ? t->format : format;
    cw__cmd.ctx = c;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

cw_result cw_texture_clear(WGPUTextureView view, WGPUColor color) {
  return cw__add_clear(view, 0, 0, color, 0, 0, "cw_texture_clear");
}
cw_result cw_clear_depth(WGPUTextureView view, WGPUTextureFormat format, float depth, uint32_t stencil) {
  return cw__add_clear(view, format, 1, (WGPUColor){0, 0, 0, 0}, depth, stencil, "cw_clear_depth");
}

/* ------------------------------------------------------------- implicit passes */
/* The render pass for a draw to t's targets (attachments ca, da): CWUA's
 * current one when it has the same targets (and no dynamic state the draw
 * resets), else a new one in the pending encoder, with pending clears of
 * its targets as load operations. Caller holds the lock. */
static WGPURenderPassEncoder cw__implicit_pass(cw_context *c, const cw__rpass *t, WGPURenderPassColorAttachment *ca,
                                              WGPURenderPassDepthStencilAttachment *da, const cw_draw_config *cfg) {
  cw__rpass *p = cw__cmd.rp;
  int vp = cfg->viewport.width > 0, sc = cfg->scissor.width > 0;
  if (p && p->begun && !memcmp(&p->key, &t->key, sizeof t->key) && !(p->vp_set && !vp) && !(p->sc_set && !sc))
    return p->pass;
  cw__cmd_end_pass();
  for (unsigned i = 0; i < t->ncolor; ++i) {
    cw__clear *x = cw__find_clear(t->key.color[i], 0);
    if (!x) continue;
    ca[i].loadOp = WGPULoadOp_Clear;
    ca[i].clearValue = x->color;
    cw__drop_clear(x);
  }
  cw__clear *x = t->key.depth ? cw__find_clear(t->key.depth, 1) : NULL;
  if (x) {
    if (da->depthLoadOp == WGPULoadOp_Load) {
      da->depthLoadOp = WGPULoadOp_Clear;
      da->depthClearValue = x->d;
    }
    if (da->stencilLoadOp == WGPULoadOp_Load) {
      da->stencilLoadOp = WGPULoadOp_Clear;
      da->stencilClearValue = x->stencil;
    }
    cw__drop_clear(x);
  }
  WGPUCommandEncoder e = cw__cmd_encoder(c); /* records the other clears first */
  p = malloc(sizeof *p);
  *p = *t;
  p->ctx = c;
  p->begun = 1;
  WGPURenderPassDescriptor rd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
  rd.label = CW__SV("cwua render pass");
  rd.colorAttachmentCount = t->ncolor;
  rd.colorAttachments = ca;
  rd.depthStencilAttachment = t->key.depth ? da : NULL;
  p->pass = wgpuCommandEncoderBeginRenderPass(e, &rd);
  cw__cmd.rp = p;
  return p->pass;
}

cw_result cw_set_render_pass(WGPURenderPassEncoder pass, const cw_render_targets *t) {
  cw_result r = CW_SUCCESS;
  if (!pass) {
    cw__rpass *p = cw__cmd.rp;
    if (!p || p->begun) return CW_SUCCESS;
    wgpuRenderPassEncoderRelease(p->pass);
    free(p);
    cw__cmd.rp = NULL;
    if (!cw__cmd.enc && !cw__cmd.nclears) cw__cmd.ctx = NULL;
    return CW_SUCCESS;
  }
  cw_context *c = cw__current(&r);
  if (!c) return r;
  CW__NEED_GPU(c, "render passes");
  if (!t) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_set_render_pass: targets must not be NULL");
  pthread_mutex_lock(&c->lock);
  r = cw__cmd_prep(c, CW__CMD_RECORD, "cw_set_render_pass");
  if (r == CW_SUCCESS && cw__cmd.nclears)
    r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_set_render_pass: clears are pending; record them before beginning your "
                                         "pass (cw_submit, or cw_get_command_encoder)");
  if (r == CW_SUCCESS) cw__cmd_end_pass();
  pthread_mutex_unlock(&c->lock);
  if (r != CW_SUCCESS) return r;
  cw__rpass *p = calloc(1, sizeof *p);
  if (!p) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  while (p->ncolor < CW_MAX_COLOR_ATTACHMENTS && t->color[p->ncolor] != WGPUTextureFormat_Undefined) {
    p->color[p->ncolor] = t->color[p->ncolor];
    ++p->ncolor;
  }
  p->depth = t->depth_stencil;
  p->samples = t->sample_count ? t->sample_count : 1;
  if (!p->ncolor && !p->depth) {
    free(p);
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_set_render_pass: the targets have no formats");
  }
  p->ctx = c;
  wgpuRenderPassEncoderAddRef(pass);
  p->pass = pass;
  cw__cmd.ctx = c;
  cw__cmd.rp = p;
  return CW_SUCCESS;
}

WGPURenderPassEncoder cw_get_render_pass(void) { return cw__cmd.rp ? cw__cmd.rp->pass : NULL; }

/* ------------------------------------------------------------- pipelines */
/* Everything a render pipeline depends on, compared bytewise (built from a
 * zeroed struct, chain pointers cleared). Modules stand for their shader
 * and binding key: they live as long as the context. */
typedef struct {
  cw__compiled *vm, *fm;
  unsigned ncolor;
  WGPUTextureFormat color[CW_MAX_COLOR_ATTACHMENTS];
  WGPUTextureFormat depth;
  uint32_t samples;
  WGPUPrimitiveState prim;
  WGPUDepthStencilState ds;
  WGPUMultisampleState ms;
  int blended[CW_MAX_COLOR_ATTACHMENTS];
  WGPUBlendState blend[CW_MAX_COLOR_ATTACHMENTS];
  WGPUColorWriteMask mask[CW_MAX_COLOR_ATTACHMENTS];
} cw__pkey;

typedef struct cw__rpipe {
  struct cw__rpipe *next;
  cw__pkey key;
  WGPURenderPipeline pipe;
} cw__rpipe;

void cw__release_render(cw_context *c) {
  while (c->rpipes) {
    cw__rpipe *p = c->rpipes;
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
static unsigned cw__draw_groups(const cw__compiled *vm, const cw__compiled *fm) {
  unsigned n = 0;
  for (unsigned g = 0; g < 4; ++g)
    if (vm->bgl[g] || (fm && fm->bgl[g])) n = g + 1;
  return n;
}

void cw__ensure_empty(cw_context *c) {
  if (c->empty_bgl) return;
  WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  c->empty_bgl = wgpuDeviceCreateBindGroupLayout(c->device, &ld);
  WGPUBindGroupDescriptor bd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  bd.layout = c->empty_bgl;
  c->empty_bg = wgpuDeviceCreateBindGroup(c->device, &bd);
}

/* Vertex formats by name, in WGPUVertexFormat order from Uint8 (1). */
static const char *const cw__vformats[] = {
    "uint8",   "uint8x2",   "uint8x4",   "sint8",     "sint8x2",   "sint8x4",   "unorm8",    "unorm8x2",
    "unorm8x4", "snorm8",   "snorm8x2",  "snorm8x4",  "uint16",    "uint16x2",  "uint16x4",  "sint16",
    "sint16x2", "sint16x4", "unorm16",   "unorm16x2", "unorm16x4", "snorm16",   "snorm16x2", "snorm16x4",
    "float16", "float16x2", "float16x4", "float32",   "float32x2", "float32x3", "float32x4", "uint32",
    "uint32x2", "uint32x3", "uint32x4",  "sint32",    "sint32x2",  "sint32x3",  "sint32x4",  "unorm10_10_10_2",
    "unorm8x4_bgra", "snorm10_10_10_2"};
static WGPUVertexFormat cw__vertex_format(const char *name) {
  for (unsigned i = 0; i < sizeof cw__vformats / sizeof *cw__vformats; ++i)
    if (!strcmp(cw__vformats[i], name)) return (WGPUVertexFormat)(i + 1);
  return (WGPUVertexFormat)0;
}

#ifdef __EMSCRIPTEN__
/* Browsers that predate a vertex format throw a TypeError from
 * createRenderPipeline (Firefox 162: snorm10-10-10-2). Probe each format
 * once with a throwaway pipeline inside an error scope. */
EM_JS(int, cw__js_vertex_format_ok, (WGPUDevice dev, const char *name), {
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
static int cw__vertex_format_ok(cw_context *c, WGPUVertexFormat f) {
  static signed char known[sizeof cw__vformats / sizeof *cw__vformats];
  if (f < 1 || f > sizeof known) return 1;
  if (!known[f - 1]) {
    char js[32];
    snprintf(js, sizeof js, "%s", cw__vformats[f - 1]);
    for (char *q = js; *q; ++q)
      if (*q == '_') *q = '-';
    known[f - 1] = cw__js_vertex_format_ok(c->device, js) ? 1 : -1;
  }
  return known[f - 1] > 0;
}
#else
static int cw__vertex_format_ok(cw_context *c, WGPUVertexFormat f) {
  (void)c, (void)f;
  return 1;
}
#endif

static int cw__blendable(cw_context *c, WGPUTextureFormat f) {
  const cw__format *i = cw__format_info(f);
  if (!i) return 1;
  return i->kind == 'f' || (i->kind == 'u' && wgpuDeviceHasFeature(c->device, WGPUFeatureName_Float32Blendable));
}

static WGPURenderPipeline cw__get_render_pipeline(cw_context *c, cw__rpass *pass, const cw_draw_config *cfg,
                                              cw__bound_stage *vs, cw__compiled *vm, cw__bound_stage *fs, cw__compiled *fm,
                                              cw_result *r) {
  cw__pkey key;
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
    if (!cw__has_depth(pass->depth)) {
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
  const cw__kernel *fk = fs ? fs->k : NULL;
  for (unsigned i = 0; i < key.ncolor; ++i) {
    const WGPUBlendState *b = cfg->color[i].blend;
    if (!b && cfg->blend && cw__blendable(c, pass->color[i])) b = cfg->blend;
    if (b) {
      key.blended[i] = 1;
      key.blend[i] = *b;
    }
    WGPUColorWriteMask m = cfg->color[i].write_mask;
    key.mask[i] = i >= fk->ntargets || m == CW_COLOR_WRITE_NONE ? WGPUColorWriteMask_None
                  : m ? m
                      : WGPUColorWriteMask_All;
  }
  for (cw__rpipe *p = c->rpipes; p; p = p->next)
    if (!memcmp(&p->key, &key, sizeof key)) return p->pipe;

  /* Layout: each stage's groups (vertex 0-1 and fragment 2-3, or those
   * chosen with cw_binding), which cw__draw checked are disjoint. */
  cw__ensure_empty(c);
  WGPUBindGroupLayout bgl[4];
  unsigned ngroups = cw__draw_groups(vm, fm);
  for (unsigned g = 0; g < 4; ++g)
    bgl[g] = vm->bgl[g] ? vm->bgl[g] : fm && fm->bgl[g] ? fm->bgl[g] : c->empty_bgl;
  WGPUVertexBufferLayout vbl[CW__MAX_VERTEX_BUFFERS];
  WGPUVertexAttribute va[64];
  unsigned nva = 0, nvb = 0;
  memset(vbl, 0, sizeof vbl);
  const cw__kernel *vk = vs->k;
  for (unsigned i = 0; i < vk->nparams; ++i) {
    const cw__param *p = &vk->params[i];
    if (p->kind != CW__PARAM_VERTEX && p->kind != CW__PARAM_INSTANCE) continue;
    WGPUVertexBufferLayout *l = &vbl[p->offset];
    l->stepMode = p->kind == CW__PARAM_INSTANCE ? WGPUVertexStepMode_Instance : WGPUVertexStepMode_Vertex;
    l->arrayStride = p->size;
    l->attributes = va + nva;
    for (unsigned j = 0; j < p->nattrs; ++j) {
      if (nva == sizeof va / sizeof *va) {
        *r = cw__fail(CW_ERROR_LIMIT_EXCEEDED, "shader %s has too many vertex attributes", vk->name);
        return NULL;
      }
      WGPUVertexAttribute *a = &va[nva++];
      memset(a, 0, sizeof *a);
      a->format = cw__vertex_format(p->attrs[j].format);
      if (!cw__vertex_format_ok(c, a->format)) {
        *r = cw__fail(CW_ERROR_UNSUPPORTED, "shader %s: vertex format %s is not supported here", vk->name,
                     p->attrs[j].format);
        return NULL;
      }
      a->offset = p->attrs[j].offset;
      a->shaderLocation = p->attrs[j].location;
      l->attributeCount++;
    }
    if (p->offset + 1 > nvb) nvb = p->offset + 1;
  }
  cw__push_scope(c);
  WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
  pld.bindGroupLayoutCount = ngroups;
  pld.bindGroupLayouts = bgl;
  WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(c->device, &pld);
  WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
  char label[256];
  snprintf(label, sizeof label, "%s/%s", vk->name, fk ? fk->name : "-");
  pd.label = CW__SV(label);
  pd.layout = pl;
  pd.vertex.module = vm->mod;
  pd.vertex.entryPoint = CW__SV("cw_main");
  pd.vertex.bufferCount = nvb;
  pd.vertex.buffers = vbl;
  pd.primitive = key.prim;
  pd.depthStencil = pass->depth ? &key.ds : NULL;
  pd.multisample = key.ms;
  WGPUColorTargetState ct[CW_MAX_COLOR_ATTACHMENTS];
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
    fst.entryPoint = CW__SV("cw_main");
    fst.targetCount = key.ncolor;
    fst.targets = ct;
    pd.fragment = &fst;
  }
  WGPURenderPipeline pipe = wgpuDeviceCreateRenderPipeline(c->device, &pd);
  wgpuPipelineLayoutRelease(pl);
  char msg[512];
  snprintf(msg, sizeof msg, "cw_draw %s", label);
  *r = cw__pop_scope_now(c, CW_ERROR_VALIDATION, msg);
  if (*r != CW_SUCCESS) {
    if (pipe) wgpuRenderPipelineRelease(pipe);
    return NULL;
  }
  cw__rpipe *e = malloc(sizeof *e);
  if (!e) {
    wgpuRenderPipelineRelease(pipe);
    *r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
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
  const cw__kernel *k;
  void *ptrs[CW__MAX_BINDINGS + CW__MAX_VERTEX_BUFFERS];
  void *handles[CW__MAX_HANDLES];
  unsigned char *args;
} cw__shader_call;

static _Thread_local struct {
  int active, mode, n;
  const cw_draw_config *cfg;
  cw__shader_call call[2];
  cw_result err;
} cw__tls_draw;

void cw__draw_start(const cw_draw_config *config, int mode) {
  cw__tls_draw.active = 1;
  cw__tls_draw.mode = mode;
  cw__tls_draw.n = 0;
  cw__tls_draw.cfg = config;
  cw__tls_draw.err = CW_SUCCESS;
}

int cw__in_draw(const cw__kernel *k) {
  if (!cw__tls_draw.active) return 0;
  if (cw__tls_draw.err == CW_SUCCESS)
    cw__tls_draw.err = cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: %s is a kernel, not a shader", k->name);
  return 1;
}

void cw__shader_args(const cw__kernel *k, void *const *ptrs, const void *args, void *const *handles) {
  if (!cw__tls_draw.active) {
    cw__set_launch_result(cw__fail(CW_ERROR_INVALID_VALUE, "%s is a shader; draw it with cw_draw", k->name));
    return;
  }
  if (cw__tls_draw.err != CW_SUCCESS) return;
  if (cw__tls_draw.n >= 2) {
    cw__tls_draw.err = cw__fail(CW_ERROR_INTERNAL, "cw_draw: too many shaders");
    return;
  }
  cw__shader_call *s = &cw__tls_draw.call[cw__tls_draw.n++];
  s->k = k;
  unsigned np = 0, nh = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    unsigned kind = k->params[i].kind;
    if (kind == CW__PARAM_BUFFER || kind == CW__PARAM_VERTEX || kind == CW__PARAM_INSTANCE) {
      if (np < sizeof s->ptrs / sizeof *s->ptrs) s->ptrs[np] = ptrs[np];
      ++np;
    } else if (kind == CW__PARAM_TEXTURE || kind == CW__PARAM_STORAGE_TEXTURE || kind == CW__PARAM_SAMPLER) {
      if (nh < CW__MAX_HANDLES) s->handles[nh] = handles[nh];
      ++nh;
    }
  }
  free(s->args);
  s->args = malloc(k->args_size ? k->args_size : 1);
  if (!s->args) {
    cw__tls_draw.err = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    return;
  }
  if (k->args_size) memcpy(s->args, args, k->args_size);
}

static void cw__set_groups(cw_context *c, WGPURenderPassEncoder pe, cw__bound_stage *vs, cw__compiled *vm,
                           cw__bound_stage *fs, cw__compiled *fm) {
  WGPUBindGroup bv[4], bf[4] = {NULL, NULL, NULL, NULL};
  cw__make_groups(c, vs, vm, bv);
  if (fs) cw__make_groups(c, fs, fm, bf);
  unsigned n = cw__draw_groups(vm, fm);
  for (unsigned g = 0; g < n; ++g)
    wgpuRenderPassEncoderSetBindGroup(pe, g, bv[g] ? bv[g] : bf[g] ? bf[g] : c->empty_bg, 0, NULL);
  cw__release_groups(vs, bv);
  if (fs) cw__release_groups(fs, bf);
}

/* pass: the target formats; ca, da: the attachments of an implicit pass
 * (NULL: the program's pass). */
static cw_result cw__draw(cw_context *c, int mode, cw__rpass *pass, WGPURenderPassColorAttachment *ca,
                          WGPURenderPassDepthStencilAttachment *da, const cw_draw_config *cfg) {
  if (c->lost) return cw__fail(CW_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  if (c->assert_failed) return cw__fail(CW_ERROR_DEVICE_ASSERT, "%s (cw_get_last_error clears it)", c->assert_msg);
  int nshaders = mode == 2 ? 1 : 2;
  if (cw__tls_draw.n != nshaders) return cw__fail(CW_ERROR_INTERNAL, "cw_draw: shader arguments missing");
  const cw__kernel *vk = cw__tls_draw.call[0].k, *fk = mode == 2 ? NULL : cw__tls_draw.call[1].k;
  if (vk->stage != CW__STAGE_VERTEX)
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: %s is not a __vertex__ shader", vk->name);
  if (fk && fk->stage != CW__STAGE_FRAGMENT)
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: %s is not a __fragment__ shader", fk->name);
  if (fk && strcmp(vk->io_type, fk->io_type))
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: %s outputs %s, but %s takes %s", vk->name, vk->io_type,
                   fk->name, fk->io_type);
  cw__bound_stage *st = malloc(2 * sizeof *st);
  if (!st) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  cw__bound_stage *vs = &st[0], *fs = fk ? &st[1] : NULL;
  unsigned char *vargs = malloc(vk->args_size + 1), *fargs = malloc((fk ? fk->args_size : 0) + 1);
  cw_result r = vargs && fargs ? CW_SUCCESS : cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  cw__compiled *vm = NULL, *fm = NULL;
  if (r == CW_SUCCESS)
    r = cw__resolve_stage(c, vk, cw__tls_draw.call[0].ptrs, cw__tls_draw.call[0].args, cw__tls_draw.call[0].handles, 0, vs, vargs);
  if (r == CW_SUCCESS && fk)
    r = cw__resolve_stage(c, fk, cw__tls_draw.call[1].ptrs, cw__tls_draw.call[1].args, cw__tls_draw.call[1].handles, 0, fs, fargs);
  if (r == CW_SUCCESS) vm = cw__get_module(c, vs, &r);
  if (r == CW_SUCCESS && fk) fm = cw__get_module(c, fs, &r);
  for (unsigned g = 0; r == CW_SUCCESS && fm && g < 4; ++g)
    if (vm->bgl[g] && fm->bgl[g])
      r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: %s and %s both use bind group %u (choose other groups with "
                   "cw_binding)", vk->name, fk->name, g);
  WGPURenderPipeline pipe = NULL;
  if (r == CW_SUCCESS) pipe = cw__get_render_pipeline(c, pass, cfg, vs, vm, fs, fm, &r);
  /* Index and indirect buffers. */
  cw__alloc *ia = NULL, *ind = NULL;
  size_t ioff = 0, indoff = 0;
  WGPUIndexFormat ifmt = cfg->index_format ? cfg->index_format : WGPUIndexFormat_Uint32;
  if (r == CW_SUCCESS && cfg->indices) {
    ia = cw__lookup(c, cfg->indices, &ioff);
    if (!ia) r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: indices (%p) is not a device pointer", cfg->indices);
    else if (ioff % (ifmt == WGPUIndexFormat_Uint16 ? 2 : 4))
      r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: indices is not aligned to its index format");
  }
  if (r == CW_SUCCESS && cfg->indirect) {
    ind = cw__lookup(c, cfg->indirect, &indoff);
    if (!ind) r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: indirect (%p) is not a device pointer", cfg->indirect);
    else if (indoff % 4) r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: indirect is not 4-byte aligned");
  }
  if (r == CW_SUCCESS && mode != 1) {
    cw__push_scope(c);
    WGPURenderPassEncoder pe = ca ? cw__implicit_pass(c, pass, ca, da, cfg) : cw__cmd.rp->pass;
    const cw_viewport *v = &cfg->viewport;
    if (v->width > 0) {
      int dz = v->min_depth == 0 && v->max_depth == 0;
      wgpuRenderPassEncoderSetViewport(pe, v->x, v->y, v->width, v->height, dz ? 0 : v->min_depth, dz ? 1 : v->max_depth);
      if (ca) cw__cmd.rp->vp_set = 1;
    }
    if (cfg->scissor.width > 0) {
      wgpuRenderPassEncoderSetScissorRect(pe, cfg->scissor.x, cfg->scissor.y, cfg->scissor.width, cfg->scissor.height);
      if (ca) cw__cmd.rp->sc_set = 1;
    }
    WGPUColor bc = cfg->blend_constant;
    if (ca || cfg->stencil_reference) wgpuRenderPassEncoderSetStencilReference(pe, cfg->stencil_reference);
    if (ca || bc.r || bc.g || bc.b || bc.a) wgpuRenderPassEncoderSetBlendConstant(pe, &bc);
    wgpuRenderPassEncoderSetPipeline(pe, pipe);
    cw__set_groups(c, pe, vs, vm, fs, fm);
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
    cw__pop_scope_async(c);
  }
  free(vargs);
  free(fargs);
  free(st);
  return r;
}

cw_result cw__draw_finish(void) {
  int mode = cw__tls_draw.mode;
  const cw_draw_config *cfg = cw__tls_draw.cfg;
  cw_result r = cw__tls_draw.err;
  cw__tls_draw.active = 0;
  if (r != CW_SUCCESS) return r;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  if (c->host) return cw__fail(CW_ERROR_UNSUPPORTED, "cw_draw is not supported on a CPU context");
  cw_draw_config zero;
  if (!cfg) {
    memset(&zero, 0, sizeof zero);
    cfg = &zero;
  }
  int targets = cfg->color[0].view || cfg->depth.view;
  cw__rpass t;
  WGPURenderPassColorAttachment ca[CW_MAX_COLOR_ATTACHMENTS];
  WGPURenderPassDepthStencilAttachment da;
  pthread_mutex_lock(&c->lock);
  if ((r = cw__cmd_prep(c, CW__CMD_USE, "cw_draw")) != CW_SUCCESS) {
  } else if (targets) {
    if (cw__cmd.rp && !cw__cmd.rp->begun)
      r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: the program's render pass is current, so the config can't name "
                                           "targets");
    else if ((r = cw__pass_formats(c, cfg, &t, ca, &da, "cw_draw")) == CW_SUCCESS)
      r = cw__draw(c, mode, &t, ca, &da, cfg);
  } else if (!cw__cmd.rp || cw__cmd.rp->begun) {
    r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: the config names no targets (.color, .depth) and no render pass of "
                                         "the program is current (cw_set_render_pass)");
  } else {
    r = cw__draw(c, mode, cw__cmd.rp, NULL, NULL, cfg);
  }
  if (r == CW_SUCCESS && mode != 1 && targets) cw__cmd_done(c);
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* ------------------------------------------------------------- runtime: arena
 * cw_arena_allocator: allocation inside an arena from device code.
 *
 * The state is a 16-byte device allocation of four u32 words: the next free
 * byte and the end of the arena, as offsets from the start of the arena's
 * allocation (what device code's arena pointers hold), and the start offset
 * for cw_arena_allocator_reset. Device code allocates with one atomicAdd
 * on the first word (see cw_arena_alloc in device/emitter.cpp). */

cw_result cw_arena_allocator_create(void *arena, size_t size, cw_arena_allocator *out) {
  cw_result r = CW_SUCCESS;
  if (!out) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_arena_allocator_create: out is NULL");
  memset(out, 0, sizeof *out);
  cw_context *c = cw__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  size_t off = 0;
  cw__alloc *a = cw__lookup(c, arena, &off);
  size_t asize = a ? a->size : 0;
  pthread_mutex_unlock(&c->lock);
  if (!a) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_arena_allocator_create: %p is not a device pointer", arena);
  if (off % 16) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_arena_allocator_create: the arena must be 16-byte aligned");
  if (size > asize - off)
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_arena_allocator_create: %zu bytes at offset %zu overrun a %zu-byte allocation",
                   size, off, asize);
  if (off + size > 0xfffffff0u)
    return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "cw_arena_allocator_create: arenas are limited to 4 GiB");
  unsigned *state;
  if ((r = cw_malloc((void **)&state, 16)) != CW_SUCCESS) return r;
  uint32_t init[4] = {(uint32_t)off, (uint32_t)(off + size), (uint32_t)off, 0};
  if ((r = cw_memcpy(state, init, sizeof init)) != CW_SUCCESS) {
    cw_free(state);
    return r;
  }
  out->arena = arena;
  out->state = state;
  return CW_SUCCESS;
}

cw_result cw_arena_allocator_reset(const cw_arena_allocator *a) {
  if (!a || !a->state) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_arena_allocator_reset: no allocator");
  /* A device-side copy of the start word over the next-free word, so it can
   * be recorded; WebGPU can't copy within one buffer, so through a scratch
   * buffer. */
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  size_t off;
  cw__alloc *s = cw__lookup(c, a->state, &off);
  if ((r = cw__cmd_prep(c, CW__CMD_RECORD, "cw_arena_allocator_reset")) != CW_SUCCESS) {
  } else if (!s) r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_arena_allocator_reset: the allocator's state was freed");
  else if (c->lost) r = cw__fail(CW_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if (c->host) a->state[0] = a->state[2];
  else {
    cw__push_scope(c);
    WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
    d.size = 4;
    d.usage = WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
    WGPUBuffer t = wgpuDeviceCreateBuffer(c->device, &d);
    WGPUCommandEncoder e = cw__cmd_encoder(c);
    wgpuCommandEncoderCopyBufferToBuffer(e, s->buf, off + 8, t, 0, 4);
    wgpuCommandEncoderCopyBufferToBuffer(e, t, 0, s->buf, off, 4);
    wgpuBufferRelease(t);
    cw__pop_scope_async(c);
    cw__cmd_done(c);
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

cw_result cw_arena_allocator_used(const cw_arena_allocator *a, size_t *used) {
  if (!a || !a->state || !used) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_arena_allocator_used: NULL argument");
  uint32_t s[4];
  cw_result r = cw_memcpy(s, a->state, sizeof s);
  if (r != CW_SUCCESS) return r;
  /* Failed allocations still advance the counter. */
  *used = (size_t)((s[0] < s[1] ? s[0] : s[1]) - s[2]);
  return CW_SUCCESS;
}

cw_result cw_arena_allocator_destroy(cw_arena_allocator *a) {
  if (!a) return CW_SUCCESS;
  cw_result r = cw_free(a->state);
  a->state = NULL;
  a->arena = NULL;
  return r;
}

/* The host body of cw_arena_alloc, which kernels run on CPU contexts
 * (where the state is host memory), like the device version. */
void *cw_arena_alloc(cw_arena_allocator a, unsigned size) {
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
 * A launch calls the kernel's host body (cw__kernel.host, a thunk in the
 * launch stub) once per invocation, with the built-ins set in thread-local
 * variables (the builtins section). Launches are synchronous: they finish before
 * cw_launch returns, so copies, events and synchronization need no queue.
 *
 * Workgroups run in parallel on a thread pool natively and one at a time on
 * wasm. Invocations of a workgroup run one after another, unless the kernel
 * may reach a barrier (CW__BARRIER): then each invocation is a fiber, and a
 * barrier switches to the next one. Fibers are ucontext natively and
 * Emscripten fibers under Asyncify. Under JSPI, where Emscripten fibers do
 * not work, each invocation is its own call into wasm through
 * WebAssembly.promising (cw__jspi_invocation), with its own C stack, and a
 * barrier awaits a promise that is resolved when all have arrived.
 *
 * Under Asyncify, a fiber switch unwinds the C stack up to the JS that
 * called into wasm. If that were main, Emscripten would lose main's return
 * and never exit, so a launch with barriers sleeps (main unwinds as for any
 * blocking call) and JS runs its workgroups through another export,
 * cw__asyncify_run, before waking main.
 *
 * __workgroup__ variables are thread-local in the host pass, all in the
 * section cw_wg (cwua.h), so a workgroup starts them at zero as on a GPU by
 * clearing that section: directly on wasm, and natively in this thread's
 * copy of the TLS block, found with dl_iterate_phdr. */

void cw__set_invocation(const unsigned wg[3], const unsigned wid[3], const unsigned nwg[3], unsigned lidx);

#define CW__FIBER_STACK (256 * 1024)

typedef struct cw__job {
  const cw__kernel *k;
  const void *frame;
  unsigned g[3], total;
  unsigned next; /* next workgroup (atomic) */
} cw__job;

/* ------------------------------------------------------------- fibers */
typedef struct cw__sched {
  const cw__job *job;
  unsigned wid[3], n, cur;
  unsigned char *finished;
  char *stacks; /* n stacks of CW__FIBER_STACK bytes */
  unsigned cap;
#ifdef __EMSCRIPTEN__
  emscripten_fiber_t main, *f;
  char *astacks; /* Asyncify stacks */
  char main_astack[16384];
#else
  ucontext_t main, *f;
#endif
} cw__sched;

static _Thread_local cw__sched *cw__cur_sched;
#ifdef __EMSCRIPTEN__
static void cw__jspi_barrier(void);
#endif

static int cw__sched_reserve(cw__sched *s, unsigned n) {
  if (n <= s->cap) return 1;
  free(s->stacks);
  free(s->f);
  free(s->finished);
#ifdef __EMSCRIPTEN__
  free(s->astacks);
  s->astacks = malloc((size_t)n * 16384);
#endif
  s->stacks = malloc((size_t)n * CW__FIBER_STACK);
  s->f = calloc(n, sizeof *s->f);
  s->finished = calloc(n, 1);
  s->cap = n;
#ifdef __EMSCRIPTEN__
  if (!s->astacks) s->cap = 0;
#endif
  if (!s->stacks || !s->f || !s->finished) s->cap = 0;
  return s->cap != 0;
}

static __attribute__((unused)) void cw__sched_free(cw__sched *s) {
  if (!s) return;
  free(s->stacks);
  free(s->f);
  free(s->finished);
#ifdef __EMSCRIPTEN__
  free(s->astacks);
#endif
  free(s);
}

#ifdef __EMSCRIPTEN__
static void cw__fiber_entry(void *arg) {
  cw__sched *s = arg;
  unsigned me = s->cur;
  s->job->k->host(s->job->frame);
  s->finished[me] = 1;
  emscripten_fiber_swap(&s->f[me], &s->main); /* never resumed */
}
#else
static void cw__fiber_entry(void) {
  cw__sched *s = cw__cur_sched;
  unsigned me = s->cur;
  s->job->k->host(s->job->frame);
  s->finished[me] = 1; /* returns to s->main through uc_link */
}
#endif

void cw__host_barrier(void) {
  cw__sched *s = cw__cur_sched;
#ifdef __EMSCRIPTEN__
  if (!s) return cw__jspi_barrier();
#endif
  if (!s) return; /* not in a fiber: plain host code */
  unsigned me = s->cur;
#ifdef __EMSCRIPTEN__
  emscripten_fiber_swap(&s->f[me], &s->main);
#else
  swapcontext(&s->f[me], &s->main);
#endif
}

/* Runs the n invocations of one workgroup as fibers, round by round: each
 * round resumes every unfinished invocation until its next barrier. */
static cw_result cw__run_fibers(cw__sched **sp, const cw__job *j, const unsigned wid[3], unsigned n) {
  if (!*sp && !(*sp = calloc(1, sizeof **sp))) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  cw__sched *s = *sp;
  if (!cw__sched_reserve(s, n)) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory for fiber stacks");
  s->job = j;
  memcpy(s->wid, wid, sizeof s->wid);
  s->n = n;
#ifdef __EMSCRIPTEN__
  emscripten_fiber_init_from_current_context(&s->main, s->main_astack, sizeof s->main_astack);
#endif
  for (unsigned i = 0; i < n; ++i) {
    s->finished[i] = 0;
#ifdef __EMSCRIPTEN__
    emscripten_fiber_init(&s->f[i], cw__fiber_entry, s, s->stacks + (size_t)i * CW__FIBER_STACK, CW__FIBER_STACK,
                          s->astacks + (size_t)i * 16384, 16384);
#else
    getcontext(&s->f[i]);
    s->f[i].uc_stack.ss_sp = s->stacks + (size_t)i * CW__FIBER_STACK;
    s->f[i].uc_stack.ss_size = CW__FIBER_STACK;
    s->f[i].uc_link = &s->main;
    makecontext(&s->f[i], cw__fiber_entry, 0);
#endif
  }
  cw__sched *prev = cw__cur_sched;
  cw__cur_sched = s;
  for (unsigned alive = n; alive;) {
    for (unsigned i = 0; i < n; ++i) {
      if (s->finished[i]) continue;
      s->cur = i;
      cw__set_invocation(j->k->wg, wid, j->g, i);
#ifdef __EMSCRIPTEN__
      emscripten_fiber_swap(&s->main, &s->f[i]);
#else
      swapcontext(&s->main, &s->f[i]);
#endif
      if (s->finished[i]) --alive;
    }
  }
  cw__cur_sched = prev;
  return CW_SUCCESS;
}

/* ------------------------------------------------------------- JSPI */
#ifdef __EMSCRIPTEN__
EM_JS_DEPS(cw__cpu_deps, "$stackSave,$stackRestore,$runtimeKeepaliveCounter,$runtimeKeepalivePop");

/* Asyncify builds have Asyncify.State; JSPI builds do not. (cwua_jspi.js's
 * cwPromisingDepth is not set yet while main runs.) */
EM_JS(int, cw__js_is_jspi, (void), { return typeof Asyncify === 'undefined' || !Asyncify.State ? 1 : 0; });

static const cw__job *cw__jspi_job; /* while a workgroup runs under JSPI */
static unsigned cw__jspi_wid[3];
static unsigned cw__jspi_me; /* the invocation running now */

/* One invocation; called from JS through WebAssembly.promising (cwuacc adds
 * it to -sJSPI_EXPORTS), on the C stack JS set up for it. */
EMSCRIPTEN_KEEPALIVE void cw__jspi_invocation(unsigned i);
EMSCRIPTEN_KEEPALIVE void cw__jspi_invocation(unsigned i) {
  cw__jspi_me = i;
  cw__set_invocation(cw__jspi_job->k->wg, cw__jspi_wid, cw__jspi_job->g, i);
  cw__jspi_job->k->host(cw__jspi_job->frame);
}

EM_ASYNC_JS(void, cw__js_jspi_barrier, (unsigned i), {
  var sp = stackSave();
  await new Promise((resolve) => {
    Module.cwBarrierWait.push(resolve);
    Module.cwBarrierRelease();
  });
  stackRestore(sp);
});

EM_ASYNC_JS(int, cw__js_jspi_group, (unsigned n, unsigned stacks, unsigned size), {
  var sp = stackSave();
  Module.cwBarrierWait = [];
  Module.cwBarrierAlive = n;
  Module.cwBarrierRelease = () => {
    var w = Module.cwBarrierWait;
    if (w.length && w.length >= Module.cwBarrierAlive) {
      Module.cwBarrierWait = [];
      w.forEach((f) => f());
    }
  };
  var run = Module['_cw__jspi_invocation'];
  var all = [];
  try {
    for (var i = 0; i < n; ++i) {
      stackRestore(stacks + (i + 1) * size);
      all.push(Promise.resolve(run(i)).finally(() => {
        Module.cwBarrierAlive--;
        Module.cwBarrierRelease();
      }));
    }
    await Promise.all(all);
  } finally {
    stackRestore(sp);
  }
  return 0;
});

/* Asyncify: the workgroups of a launch with barriers (see the top). */
static const cw__job *cw__async_job;
static cw_result cw__async_r;
static cw_result cw__run_group(const cw__job *j, unsigned gi);

EMSCRIPTEN_KEEPALIVE void cw__asyncify_run(void);
EMSCRIPTEN_KEEPALIVE void cw__asyncify_run(void) {
  cw_result r = CW_SUCCESS;
  for (unsigned gi = 0; gi < cw__async_job->total && r == CW_SUCCESS; ++gi) r = cw__run_group(cw__async_job, gi);
  cw__async_r = r;
}

/* The fiber code uses Asyncify.currData, which holds main's sleep, so it is
 * saved; and fiber switches keep the runtime alive (Asyncify.maybeStopUnwind)
 * for a rewind that the fiber code does itself, which is undone. */
EM_ASYNC_JS(void, cw__js_asyncify_run, (void), {
  await null; /* let main finish unwinding */
  var keep = runtimeKeepaliveCounter, data = Asyncify.currData;
  try {
    Module['_cw__asyncify_run']();
  } finally {
    Asyncify.currData = data;
    while (runtimeKeepaliveCounter > keep) runtimeKeepalivePop();
  }
});

/* A barrier: wait for the others, then become this invocation again. */
static void cw__jspi_barrier(void) {
  if (!cw__jspi_job) return;
  unsigned me = cw__jspi_me;
  cw__js_jspi_barrier(me);
  cw__jspi_me = me;
  cw__set_invocation(cw__jspi_job->k->wg, cw__jspi_wid, cw__jspi_job->g, me);
}

static char *cw__jspi_stacks;
static unsigned cw__jspi_cap;

static cw_result cw__run_jspi(const cw__job *j, const unsigned wid[3], unsigned n) {
  if (n > cw__jspi_cap) {
    free(cw__jspi_stacks);
    cw__jspi_stacks = malloc((size_t)n * CW__FIBER_STACK);
    cw__jspi_cap = cw__jspi_stacks ? n : 0;
    if (!cw__jspi_stacks) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory for invocation stacks");
  }
  cw__jspi_job = j;
  memcpy(cw__jspi_wid, wid, sizeof cw__jspi_wid);
  cw__js_jspi_group(n, (unsigned)(uintptr_t)cw__jspi_stacks, CW__FIBER_STACK);
  cw__jspi_job = NULL;
  return CW_SUCCESS;
}
#endif

/* ------------------------------------------------------------- workgroups */
static _Thread_local cw__sched *cw__tls_sched; /* this thread's fibers, reused */

/* ------------------------------------------------- workgroup memory */
#if defined(__ELF__) || defined(__EMSCRIPTEN__)
/* Weak: a program may have no __workgroup__ variables. */
extern char __start_cw_wg[] __attribute__((weak)), __stop_cw_wg[] __attribute__((weak));
#ifdef __EMSCRIPTEN__
static void cw__wg_clear(void) {
  if ((char *)__start_cw_wg != (char *)__stop_cw_wg) memset(__start_cw_wg, 0, (size_t)(__stop_cw_wg - __start_cw_wg));
}
#else
static _Thread_local char *cw__wg_mem; /* this thread's copy of cw_wg */
static _Thread_local int cw__wg_found;

static int cw__wg_find(struct dl_phdr_info *info, size_t size, void *data) {
  (void)size, (void)data;
  for (int i = 0; i < info->dlpi_phnum; ++i) {
    const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
    if (ph->p_type != PT_TLS) continue;
    char *tmpl = (char *)(info->dlpi_addr + ph->p_vaddr);
    if (__start_cw_wg < tmpl || __stop_cw_wg > tmpl + ph->p_memsz || !info->dlpi_tls_data) continue;
    cw__wg_mem = (char *)info->dlpi_tls_data + (__start_cw_wg - tmpl);
    return 1;
  }
  return 0;
}

static void cw__wg_clear(void) {
  if ((char *)__start_cw_wg == (char *)__stop_cw_wg) return; /* pointers: gcc -Warray-compare */
  if (!cw__wg_found) {
    dl_iterate_phdr(cw__wg_find, NULL);
    cw__wg_found = 1;
  }
  if (cw__wg_mem) memset(cw__wg_mem, 0, (size_t)(__stop_cw_wg - __start_cw_wg));
}
#endif
#else
static void cw__wg_clear(void) {} /* other object formats: not cleared */
#endif

static cw_result cw__run_group(const cw__job *j, unsigned gi) {
  const cw__kernel *k = j->k;
  cw__wg_clear();
  unsigned wid[3] = {gi % j->g[0], gi / j->g[0] % j->g[1], gi / (j->g[0] * j->g[1])};
  unsigned n = k->wg[0] * k->wg[1] * k->wg[2];
  if (!(k->flags & CW__BARRIER)) {
    for (unsigned i = 0; i < n; ++i) {
      cw__set_invocation(k->wg, wid, j->g, i);
      k->host(j->frame);
    }
    return CW_SUCCESS;
  }
#ifdef __EMSCRIPTEN__
  if (cw__js_is_jspi()) return cw__run_jspi(j, wid, n);
#endif
  return cw__run_fibers(&cw__tls_sched, j, wid, n);
}

#ifndef __EMSCRIPTEN__
/* The thread pool of a CPU context. The launching thread works too. */
struct cw__pool {
  pthread_t *threads;
  unsigned n;
  pthread_mutex_t m;
  pthread_cond_t go, done;
  cw__job *job;
  unsigned gen, busy;
  int quit;
  cw_result err;
};

static void cw__work(struct cw__pool *p, cw__job *j) {
  unsigned gi;
  while ((gi = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED)) < j->total) {
    cw_result r = cw__run_group(j, gi);
    if (r != CW_SUCCESS && p) {
      pthread_mutex_lock(&p->m);
      if (p->err == CW_SUCCESS) p->err = r;
      pthread_mutex_unlock(&p->m);
    }
  }
}

static void *cw__worker(void *arg) {
  struct cw__pool *p = arg;
  unsigned seen = 0;
  pthread_mutex_lock(&p->m);
  for (;;) {
    while (!p->quit && p->gen == seen) pthread_cond_wait(&p->go, &p->m);
    if (p->quit) break;
    seen = p->gen;
    cw__job *j = p->job;
    pthread_mutex_unlock(&p->m);
    cw__work(p, j);
    pthread_mutex_lock(&p->m);
    if (--p->busy == 0) pthread_cond_signal(&p->done);
  }
  pthread_mutex_unlock(&p->m);
  cw__sched_free(cw__tls_sched);
  cw__tls_sched = NULL;
  return NULL;
}

static unsigned cw__host_threads(void) {
  const char *e = getenv("CWUA_HOST_THREADS");
  long n = e && *e ? strtol(e, NULL, 10) : sysconf(_SC_NPROCESSORS_ONLN);
  return n < 1 ? 1 : n > 256 ? 256 : (unsigned)n;
}

static struct cw__pool *cw__pool_create(unsigned nthreads) {
  struct cw__pool *p = calloc(1, sizeof *p);
  if (!p) return NULL;
  pthread_mutex_init(&p->m, NULL);
  pthread_cond_init(&p->go, NULL);
  pthread_cond_init(&p->done, NULL);
  p->threads = calloc(nthreads, sizeof *p->threads);
  for (unsigned i = 0; p->threads && i < nthreads; ++i) {
    if (pthread_create(&p->threads[p->n], NULL, cw__worker, p)) break;
    ++p->n;
  }
  return p;
}

static void cw__pool_destroy(struct cw__pool *p) {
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

/* cw_wgsl reached in the host pass (cwua.h): the first place, per launch. */
static atomic_int cw__wgsl_hit;
static const char *cw__wgsl_file;
static int cw__wgsl_line;

void cw__wgsl_host(const char *file, int line) {
  int z = 0;
  if (atomic_compare_exchange_strong(&cw__wgsl_hit, &z, 1)) {
    cw__wgsl_file = file;
    cw__wgsl_line = line;
  }
}

static cw_result cw__host_run(cw_context *c, const cw__kernel *k, const void *frame, cw_dim3 g);

cw_result cw__host_launch(cw_context *c, const cw__kernel *k, const void *frame, cw_dim3 g) {
  if (!k->host && (k->flags & CW__WGSL_BODY))
    return cw__fail(CW_ERROR_UNSUPPORTED, "kernel %s has a WGSL body (cw_wgsl_file) and no C body, which CPU contexts "
                    "need", k->name);
  if (!k->host)
    return cw__fail(CW_ERROR_UNSUPPORTED, "kernel %s uses textures or samplers, which CPU contexts do not support",
                   k->name);
  atomic_store(&cw__wgsl_hit, 0);
  cw_result r = cw__host_run(c, k, frame, g);
  if (atomic_load(&cw__wgsl_hit) && r == CW_SUCCESS)
    r = cw__fail(CW_ERROR_UNSUPPORTED, "kernel %s reached inline WGSL (cw_wgsl at %s:%d), which CPU contexts cannot run "
                 "(give C code under #ifndef __CW_DEVICE__)", k->name, cw__wgsl_file, cw__wgsl_line);
  return r;
}

static cw_result cw__host_run(cw_context *c, const cw__kernel *k, const void *frame, cw_dim3 g) {
  cw__job j = {k, frame, {g.x, g.y, g.z}, 0, 0};
  uint64_t total = (uint64_t)g.x * g.y * g.z;
  if (!total) return CW_SUCCESS;
  if (total > 0xffffffffu) return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "kernel %s: too many workgroups", k->name);
  j.total = (unsigned)total;
  cw_result r = CW_SUCCESS;
#ifdef __EMSCRIPTEN__
  if ((k->flags & CW__BARRIER) && cw__js_is_jspi() && !cw__js_can_block())
    return cw__fail(CW_ERROR_UNSUPPORTED, "kernel %s has barriers, which a CPU context under JSPI runs only below "
                                         "main (build with -sASYNCIFY to launch it elsewhere)", k->name);
  if ((k->flags & CW__BARRIER) && !cw__js_is_jspi()) {
    cw__async_job = &j;
    cw__async_r = (cw_result)-1;
    cw__js_asyncify_run();
    cw__async_job = NULL;
    if (cw__async_r == (cw_result)-1) return cw__fail(CW_ERROR_INTERNAL, "kernel %s did not run", k->name);
    return cw__async_r;
  }
  for (unsigned gi = 0; gi < j.total && r == CW_SUCCESS; ++gi) r = cw__run_group(&j, gi);
#else
  struct cw__pool *p = c->pool;
  if (j.total == 1 || !p || !p->n) { /* on this thread: easy to follow in a debugger */
    for (unsigned gi = 0; gi < j.total && r == CW_SUCCESS; ++gi) r = cw__run_group(&j, gi);
    return r;
  }
  pthread_mutex_lock(&p->m);
  p->job = &j;
  p->busy = p->n;
  p->err = CW_SUCCESS;
  ++p->gen;
  pthread_cond_broadcast(&p->go);
  pthread_mutex_unlock(&p->m);
  cw__work(p, &j);
  pthread_mutex_lock(&p->m);
  while (p->busy) pthread_cond_wait(&p->done, &p->m);
  r = p->err;
  pthread_mutex_unlock(&p->m);
#endif
  return r;
}

/* ------------------------------------------------------------- contexts */
cw_result cw_init_host(cw_context **out) {
  cw_context *c = calloc(1, sizeof *c);
  if (!c) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  c->host = 1;
  c->va_base = 0;
  c->va_end = UINTPTR_MAX;
  /* WebGPU's limits where CWUA checks them, so programs behave the same. */
  c->limits = (WGPULimits)WGPU_LIMITS_INIT;
  c->limits.maxBufferSize = (uint64_t)SIZE_MAX / 2;
  c->limits.maxStorageBufferBindingSize = 0xfffffff0u;
  c->limits.maxStorageBuffersPerShaderStage = CW__MAX_BINDINGS;
  c->limits.maxComputeWorkgroupsPerDimension = 65535;
  c->limits.maxImmediateSize = 0;
  pthread_mutex_init(&c->lock, NULL);
#ifndef __EMSCRIPTEN__
  unsigned n = cw__host_threads();
  if (n > 1) c->pool = cw__pool_create(n - 1);
#endif
  if (getenv("CWUA_DEBUG")) fprintf(stderr, "cwua: adapter: host (CPU runtime)\n");
  cw_set_context(c);
  if (out) *out = c;
  return CW_SUCCESS;
}

void cw__host_destroy(cw_context *c) {
#ifndef __EMSCRIPTEN__
  cw__pool_destroy(c->pool);
#endif
  c->pool = NULL;
}

/* ------------------------------------------------------------- memory */
/* Device memory is host memory, zeroed like WebGPU buffers. Allocations get
 * 256 bytes of slack, so a pointer one past the end never lands in the next
 * allocation. `allocs` is kept sorted by address. */
cw_result cw__host_malloc(cw_context *c, void **dptr, size_t size) {
  if (size > c->limits.maxBufferSize)
    return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "cw_malloc: %zu bytes exceeds the maximum buffer size", size);
  size_t bytes = (size + 256) / 256 * 256;
  void *p = aligned_alloc(256, bytes);
  if (!p) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "cw_malloc: out of host memory (%zu bytes)", size);
  memset(p, 0, bytes);
  pthread_mutex_lock(&c->lock);
  if (c->nallocs == c->cap_allocs) {
    size_t n = c->cap_allocs ? 2 * c->cap_allocs : 64;
    cw__alloc *a = realloc(c->allocs, n * sizeof *a);
    if (!a) {
      pthread_mutex_unlock(&c->lock);
      free(p);
      return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    }
    c->allocs = a;
    c->cap_allocs = n;
  }
  size_t i = c->nallocs;
  while (i && c->allocs[i - 1].addr > (uintptr_t)p) --i;
  memmove(c->allocs + i + 1, c->allocs + i, (c->nallocs - i) * sizeof *c->allocs);
  c->allocs[i] = (cw__alloc){(uintptr_t)p, size, NULL};
  c->nallocs++;
  pthread_mutex_unlock(&c->lock);
  *dptr = p;
  return CW_SUCCESS;
}

void cw__host_free_all(cw_context *c) {
  for (size_t i = 0; i < c->nallocs; ++i) free((void *)c->allocs[i].addr);
  free(c->allocs);
  c->allocs = NULL;
  c->nallocs = c->cap_allocs = 0;
}

/* ------------------------------------------------------------- runtime: builtins
 * the device built-ins on the host (cw_global_id, ...): the
 * CPU runtime sets them before each invocation. */
_Thread_local cw_u32_3 __cw_builtin_global_id;
_Thread_local cw_u32_3 __cw_builtin_local_id;
_Thread_local cw_u32_3 __cw_builtin_workgroup_id;
_Thread_local cw_u32_3 __cw_builtin_num_workgroups;
_Thread_local unsigned __cw_builtin_local_index;
_Thread_local unsigned __cw_builtin_vertex_index;
_Thread_local unsigned __cw_builtin_instance_index;
_Thread_local cw_f32_4 __cw_builtin_frag_coord;
_Thread_local _Bool __cw_builtin_front_facing;
_Thread_local unsigned __cw_builtin_sample_index;
_Thread_local unsigned __cw_builtin_sample_mask;

void cw__set_invocation(const unsigned wg[3], const unsigned wid[3], const unsigned nwg[3], unsigned lidx);
void cw__set_invocation(const unsigned wg[3], const unsigned wid[3], const unsigned nwg[3], unsigned lidx) {
  unsigned lx = lidx % wg[0], ly = lidx / wg[0] % wg[1], lz = lidx / (wg[0] * wg[1]);
  __cw_builtin_local_id = (cw_u32_3){lx, ly, lz};
  __cw_builtin_workgroup_id = (cw_u32_3){wid[0], wid[1], wid[2]};
  __cw_builtin_num_workgroups = (cw_u32_3){nwg[0], nwg[1], nwg[2]};
  __cw_builtin_global_id = (cw_u32_3){wid[0] * wg[0] + lx, wid[1] * wg[1] + ly, wid[2] * wg[2] + lz};
  __cw_builtin_local_index = lidx;
}

/* ------------------------------------------------------------- runtime: print
 * device printf and assert (see "printf and assert" in cwua.h and
 * CW__PRINT in the internal section).
 *
 * Each object file registers its formats with its module. Kernels and
 * fragment shaders that print bind the context's print buffer; the
 * synchronizing calls drain it: read the header, read the records, clear
 * the header, and format each record with the host's printf. */

#define CW__PRINT_DEFAULT (1u << 20)

static FILE *cw__out, *cw__err;
void cw__set_print_streams(void *out, void *err) {
  cw__out = out;
  cw__err = err;
}
#define CW__OUT (cw__out ? cw__out : stdout)
#define CW__ERR (cw__err ? cw__err : stderr)

static pthread_mutex_t cw__fmt_lock = PTHREAD_MUTEX_INITIALIZER;
static const cw__fmt **cw__fmts; /* sorted by id */
static size_t cw__nfmts, cw__cap_fmts;

static int cw__same_fmt(const cw__fmt *a, const cw__fmt *b) {
  return a->kind == b->kind && a->line == b->line && !strcmp(a->text, b->text) && !strcmp(a->file, b->file);
}

void cw__register_fmts(const cw__module *m) {
  pthread_mutex_lock(&cw__fmt_lock);
  for (unsigned i = 0; i < m->nfmts; ++i) {
    const cw__fmt *f = &m->fmts[i];
    size_t lo = 0, hi = cw__nfmts;
    while (lo < hi) {
      size_t mid = (lo + hi) / 2;
      if (cw__fmts[mid]->id < f->id) lo = mid + 1;
      else hi = mid;
    }
    if (lo < cw__nfmts && cw__fmts[lo]->id == f->id) {
      if (!cw__same_fmt(cw__fmts[lo], f)) /* a header included twice gives the same format; this is a collision */
        fprintf(stderr, "cwua: printf formats at %s:%u and %s:%u have the same id; the second prints as the first\n",
                cw__fmts[lo]->file, cw__fmts[lo]->line, f->file, f->line);
      continue;
    }
    if (cw__nfmts == cw__cap_fmts) {
      size_t n = cw__cap_fmts ? 2 * cw__cap_fmts : 64;
      const cw__fmt **p = realloc(cw__fmts, n * sizeof *p);
      if (!p) abort();
      cw__fmts = p;
      cw__cap_fmts = n;
    }
    memmove(cw__fmts + lo + 1, cw__fmts + lo, (cw__nfmts - lo) * sizeof *cw__fmts);
    cw__fmts[lo] = f;
    ++cw__nfmts;
  }
  pthread_mutex_unlock(&cw__fmt_lock);
}

static const cw__fmt *cw__find_fmt(unsigned id) {
  pthread_mutex_lock(&cw__fmt_lock);
  size_t lo = 0, hi = cw__nfmts;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (cw__fmts[mid]->id < id) lo = mid + 1;
    else hi = mid;
  }
  const cw__fmt *f = lo < cw__nfmts && cw__fmts[lo]->id == id ? cw__fmts[lo] : NULL;
  pthread_mutex_unlock(&cw__fmt_lock);
  return f;
}

/* ------------------------------------------------------------- formatting */
static float cw__f32(uint32_t w) {
  float f;
  memcpy(&f, &w, 4);
  return f;
}

/* Formats one printf record's values (w[0..n)) with fmt into out. Returns
 * the number of words used, or -1 if the record is shorter than fmt says. */
static long cw__print_record(FILE *out, const char *fmt, const uint32_t *w, size_t n) {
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
    if (strchr("fFeEgGaA", conv)) fprintf(out, spec, (double)cw__f32(v));
    else if (strchr("dic", conv)) fprintf(out, spec, (int)v);
    else fprintf(out, spec, (unsigned)v);
  }
  return (long)used;
}

/* Words of values a record of format f has. */
static size_t cw__record_words(const cw__fmt *f) {
  if (f->kind == CW__FMT_ASSERT) return 9;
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

static void cw__assert_record(cw_context *c, const cw__fmt *f, const uint32_t *w) {
  char where[160];
  if (w[0]) snprintf(where, sizeof where, "workgroup (%u, %u, %u), thread (%u, %u, %u)", w[1], w[2], w[3], w[4], w[5], w[6]);
  else snprintf(where, sizeof where, "fragment at (%g, %g)", (double)cw__f32(w[7]), (double)cw__f32(w[8]));
  char msg[1024];
  snprintf(msg, sizeof msg, "%s:%u: %s: device assertion `%s' failed (%s)", f->file, f->line, f->func, f->text, where);
  fprintf(CW__ERR, "%s\n", msg);
  if (!c->assert_failed) {
    c->assert_failed = 1;
    snprintf(c->assert_msg, sizeof c->assert_msg, "%s", msg);
  }
}

/* ------------------------------------------------------------- buffer */
WGPUBuffer cw__print_buffer(cw_context *c) {
  if (c->print_buf) return c->print_buf;
  if (!c->print_size) c->print_size = CW__PRINT_DEFAULT;
  if (c->print_size > c->limits.maxStorageBufferBindingSize) c->print_size = c->limits.maxStorageBufferBindingSize & ~(uint64_t)3;
  WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
  bd.label = CW__SV("cwua printf buffer");
  bd.size = c->print_size;
  bd.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
  c->print_buf = wgpuDeviceCreateBuffer(c->device, &bd);
  return c->print_buf;
}

cw_result cw__print_drain(cw_context *c) {
  cw_result r = CW_SUCCESS;
  if (c->print_buf && c->print_dirty && !c->lost) {
    c->print_dirty = 0;
    uint32_t h[4];
    r = cw__read_bytes(c, c->print_buf, 0, h, sizeof h);
    size_t cap = (size_t)(c->print_size / 4) - 4, used = h[0] < cap ? h[0] : cap;
    uint32_t *w = NULL;
    if (r == CW_SUCCESS && used) {
      if (!(w = malloc(used * 4))) r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
      else r = cw__read_bytes(c, c->print_buf, 16, w, used * 4);
    }
    static const uint32_t zero[2] = {0, 0};
    wgpuQueueWriteBuffer(c->queue, c->print_buf, 0, zero, sizeof zero);
    if (r == CW_SUCCESS) {
      for (size_t i = 0; i < used;) {
        const cw__fmt *f = cw__find_fmt(w[i]);
        if (!f) {
          fprintf(CW__ERR, "cwua: unknown printf record %08x; the rest of the printf output is lost\n", w[i]);
          break;
        }
        size_t n = cw__record_words(f);
        if (i + 1 + n > used) break;
        if (f->kind == CW__FMT_ASSERT) cw__assert_record(c, f, w + i + 1);
        else cw__print_record(CW__OUT, f->text, w + i + 1, n);
        i += 1 + n;
      }
      fflush(CW__OUT);
      if (h[1])
        fprintf(CW__ERR, "cwua: %u printf record%s dropped: the printf buffer (%llu bytes) is full; see "
                        "cw_set_printf_buffer_size\n",
                h[1], h[1] == 1 ? " was" : "s were", (unsigned long long)c->print_size);
    }
    free(w);
  }
  if (r == CW_SUCCESS && c->assert_failed) r = cw__fail(CW_ERROR_DEVICE_ASSERT, "%s", c->assert_msg);
  return r;
}

cw_result cw_set_printf_buffer_size(size_t bytes) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  if (bytes < 64) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_set_printf_buffer_size: %zu bytes is too small", bytes);
  pthread_mutex_lock(&c->lock);
  if (!c->host && bytes > c->limits.maxStorageBufferBindingSize)
    r = cw__fail(CW_ERROR_LIMIT_EXCEEDED, "cw_set_printf_buffer_size: the device binds at most %llu bytes",
                 (unsigned long long)c->limits.maxStorageBufferBindingSize);
  else {
    if (c->print_buf) {
      cw__print_drain(c); /* an assert stays sticky; the size still changes */
      wgpuBufferRelease(c->print_buf);
      c->print_buf = NULL;
    }
    c->print_size = (bytes + 3) & ~(size_t)3;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

cw_result cw_get_last_error(void) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  if (c->assert_failed) {
    r = cw__fail(CW_ERROR_DEVICE_ASSERT, "%s", c->assert_msg);
    c->assert_failed = 0;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

#endif /* CWUA_IMPLEMENTED */

#endif /* CWUA_IMPLEMENTATION */
