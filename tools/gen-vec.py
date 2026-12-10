#!/usr/bin/env python3
"""Generates include/cwua/vec.h: CWUA's vector, matrix and half types.

Each operation is written twice: as a static inline C function for the host
pass, and as a declaration carrying a "cw_intrinsic:<wgsl>" annotation for
the device pass, which emits the WGSL template ($0, $1, ... are the
arguments) instead of a call. Host bodies come in two versions where it pays:
plain C, and one using the SIMD layer (SSE2/SSE4.1, NEON, SIMD128; see the
SIMD section of the output), chosen by CW_SIMD.
Run: tools/gen-vec.py > include/cwua/vec.h
"""

SCALARS = {  # C name -> (C scalar type, WGSL scalar, signed, float, zero, one)
    "float": ("float", "f32", True, True),
    "int": ("int", "i32", True, False),
    "uint": ("unsigned", "u32", False, False),
    "half": ("cw_half", "f16", True, True),
}
COMP = "xyzw"
ALIGN = {"float": {2: 8, 3: 16, 4: 16}, "int": {2: 8, 3: 16, 4: 16}, "uint": {2: 8, 3: 16, 4: 16},
         "half": {2: 4, 3: 8, 4: 8}}

out = []
w = out.append


def vt(s, n):
    return f"cw_{s}{n}"


def wt(s, n):
    return f"vec{n}<{SCALARS[s][1]}>"


class Fn:
    def __init__(self, ret, name, params, wgsl, body, simd=None):
        self.ret, self.name, self.params, self.wgsl, self.body = ret, name, params, wgsl, body
        self.simd = simd  # host body using the SIMD layer (CW_SIMD), or None: the scalar body


def vec_fns(s, n):
    C, W, signed, flt = SCALARS[s]
    T, cs = vt(s, n), COMP[:n]
    fns = []

    def cw(fmt):  # component-wise initializer
        return "{" + ", ".join(fmt.format(c=c) for c in cs) + "}"

    def ret(fmt):
        return f"{{ {T} r = {cw(fmt)}; return r; }}"

    # SIMD bodies: F is the lane kind for loads, stores and selects ("f", "h"
    # or "i"), K for comparisons, min and max ("f", "h", "s" or "u").
    half = s == "half"
    F, K = ("h", "h") if half else ("f", "f") if flt else ("i", "s" if signed else "u")
    two = "2" if n == 2 else ""

    def ld(x):
        return f"cw__ld{F}{two}(&{x}.x)"

    def st(v):
        return f"{{ {T} r; cw__st{F}{two}(&r.x, {v}); return r; }}"

    def sb(fmt):
        return fmt

    # Plain C half rounds every intermediate result to f16 (the compiler may
    # otherwise keep it in float), as the SIMD versions and WGSL do.
    def H(e):
        return f"(cw_half)({e})" if half else e

    args = ", ".join(f"{C} {c}" for c in cs)
    fns.append(Fn(T, f"cw_{s}{n}_make", args, f"{wt(s, n)}(" + ", ".join(f"${i}" for i in range(n)) + ")",
                  ret("{c}")))
    fns.append(Fn(T, f"cw_{s}{n}_splat", f"{C} v", f"{wt(s, n)}($0)", ret("v")))
    for op, sym in (("add", "+"), ("sub", "-"), ("mul", "*"), ("div", "/")):
        body = None if op == "div" and not flt else sb(st(f"cw__{op}{F}({ld('a')}, {ld('b')})"))
        fns.append(Fn(T, f"cw_{s}{n}_{op}", f"{T} a, {T} b", f"($0 {sym} $1)", ret("a.{c} " + sym + " b.{c}"), body))
    fns.append(Fn(T, f"cw_{s}{n}_scale", f"{T} a, {C} k", "($0 * $1)", ret("a.{c} * k"),
                  sb(st(f"cw__mul{F}({ld('a')}, cw__splat{F}(k))"))))
    if signed:
        fns.append(Fn(T, f"cw_{s}{n}_neg", f"{T} a", "(-$0)", ret("-a.{c}"), sb(st(f"cw__neg{F}({ld('a')})"))))
    dot = H(f"a.x * b.x")
    for c in cs[1:]:
        dot = H(f"{dot} + {H(f'a.{c} * b.{c}')}")
    fns.append(Fn(C, f"cw_{s}{n}_dot", f"{T} a, {T} b", "dot($0, $1)", f"{{ return {dot}; }}",
                  sb(f"{{ return {'' if flt else '(' + C + ')'}cw__sum{F}{n}(cw__mul{F}({ld('a')}, {ld('b')})); }}")))
    fns.append(Fn(T, f"cw_{s}{n}_min", f"{T} a, {T} b", "min($0, $1)", ret("a.{c} < b.{c} ? a.{c} : b.{c}"),
                  sb(st(f"cw__min{K}({ld('a')}, {ld('b')})"))))
    fns.append(Fn(T, f"cw_{s}{n}_max", f"{T} a, {T} b", "max($0, $1)", ret("a.{c} > b.{c} ? a.{c} : b.{c}"),
                  sb(st(f"cw__max{K}({ld('a')}, {ld('b')})"))))
    V = "cw__vh" if half else "cw__vf" if flt else "cw__vi"
    clamp = (f"{{ {V} v_ = {ld('v')}, lo_ = {ld('lo')}, hi_ = {ld('hi')}; {T} r; cw__st{F}{two}(&r.x, "
             f"cw__sel{F}(cw__lt{K}(v_, lo_), lo_, cw__sel{F}(cw__gt{K}(v_, hi_), hi_, v_))); return r; }}")
    fns.append(Fn(T, f"cw_{s}{n}_clamp", f"{T} v, {T} lo, {T} hi", "clamp($0, $1, $2)",
                  ret("v.{c} < lo.{c} ? lo.{c} : v.{c} > hi.{c} ? hi.{c} : v.{c}"), sb(clamp)))
    if signed and not flt:
        fns.append(Fn(T, f"cw_{s}{n}_abs", f"{T} a", "abs($0)",
                      ret("(int)(a.{c} < 0 ? 0u - (unsigned)a.{c} : (unsigned)a.{c})"), st(f"cw__absi({ld('a')})")))
    if flt:
        # fabsf clears the sign of -0 and NaN, as WGSL's abs and the SIMD version do
        absb = "fabsf(a.{c})" if s == "float" else "(cw_half)fabsf((float)a.{c})"
        fns.append(Fn(T, f"cw_{s}{n}_abs", f"{T} a", "abs($0)", ret(absb), sb(st(f"cw__abs{F}({ld('a')})"))))
        sq = "sqrtf" if s == "float" else "(cw_half)sqrtf"
        length = f"{{ return {sq}((float)cw_{s}{n}_dot(a, a)); }}"
        fns.append(Fn(C, f"cw_{s}{n}_length", f"{T} a", "length($0)", length, length))
        fns.append(Fn(T, f"cw_{s}{n}_normalize", f"{T} a", "normalize($0)",
                      f"{{ {C} l = cw_{s}{n}_length(a); {T} r = {cw('a.{c} / l')}; return r; }}",
                      sb(f"{{ {C} l = cw_{s}{n}_length(a); {T} r; cw__st{F}{two}(&r.x, cw__div{F}({ld('a')}, "
                         f"cw__splat{F}(l))); return r; }}")))
        if half:  # 1 - t rounds to f16 first
            fns.append(Fn(T, f"cw_{s}{n}_lerp", f"{T} a, {T} b, {C} t", "mix($0, $1, $2)",
                          f"{{ cw_half u = (cw_half)1.0f - t; {T} r = "
                          f"{cw('(cw_half)((cw_half)(a.{c} * u) + (cw_half)(b.{c} * t))')}; return r; }}",
                          f"{{ cw_half u = (cw_half)1.0f - t; {T} r; cw__sth{two}(&r.x, cw__addh(cw__mulh("
                          f"{ld('a')}, cw__splath(u)), cw__mulh({ld('b')}, cw__splath(t)))); return r; }}"))
        else:
            fns.append(Fn(T, f"cw_{s}{n}_lerp", f"{T} a, {T} b, {C} t", "mix($0, $1, $2)",
                          ret("a.{c} * (1.0f - t) + b.{c} * t"),
                          st(f"cw__addf(cw__mulf({ld('a')}, cw__splatf(1.0f - t)), cw__mulf({ld('b')}, "
                             f"cw__splatf(t)))")))
        if n == 3:
            def x(p, q):
                return H(f"{H(f'a.{p} * b.{q}')} - {H(f'a.{q} * b.{p}')}")
            sx = "h" if half else ""
            fns.append(Fn(T, f"cw_{s}3_cross", f"{T} a, {T} b", "cross($0, $1)",
                          f"{{ {T} r = {{{x('y', 'z')}, {x('z', 'x')}, {x('x', 'y')}}}; return r; }}",
                          f"{{ {V} a_ = {ld('a')}, b_ = {ld('b')}; {T} r; cw__st{F}(&r.x, cw__sub{F}("
                          f"cw__mul{F}(cw__yzx{sx}(a_), cw__zxy{sx}(b_)), cw__mul{F}(cw__zxy{sx}(a_), "
                          f"cw__yzx{sx}(b_)))); return r; }}"))
    return fns


def mat_fns(n):
    M, V, cs = f"cw_float{n}x{n}", f"cw_float{n}", COMP[:n]
    W = f"mat{n}x{n}<f32>"
    fns = []
    cols = ", ".join(f"{V} c{i}" for i in range(n))
    fns.append(Fn(M, f"cw_float{n}x{n}_make", cols, f"{W}(" + ", ".join(f"${i}" for i in range(n)) + ")",
                  f"{{ {M} m = {{{{" + ", ".join(f"c{i}" for i in range(n)) + "}}; return m; }"))
    ident = ", ".join("1.0f" if i == j else "0.0f" for i in range(n) for j in range(n))
    fns.append(Fn(M, f"cw_float{n}x{n}_identity", "void", f"{W}({ident})",
                  f"{{ {M} m = {{{{" + ", ".join("{" + ", ".join("1.0f" if i == j else "0.0f" for j in range(n)) + "}"
                                                   for i in range(n)) + "}}; return m; }"))
    # m * v: sum over columns of m.c[k] * v[k]
    mv = ", ".join(" + ".join(f"m.c[{k}].{cs[r]} * v.{cs[k]}" for k in range(n)) for r in range(n))
    two = "2" if n == 2 else ""
    smv = f"{{ cw__vf r_ = cw__mulf(cw__ldf{two}(&m.c[0].x), cw__splatf(v.x)); " + "".join(
        f"r_ = cw__addf(r_, cw__mulf(cw__ldf{two}(&m.c[{k}].x), cw__splatf(v.{cs[k]}))); " for k in range(1, n)) + \
        f"{V} r; cw__stf{two}(&r.x, r_); return r; }}"
    fns.append(Fn(V, f"cw_float{n}x{n}_mul_float{n}", f"{M} m, {V} v", "($0 * $1)",
                  f"{{ {V} r = {{{mv}}}; return r; }}", smv))
    fns.append(Fn(M, f"cw_float{n}x{n}_mul", f"{M} a, {M} b", "($0 * $1)",
                  f"{{ {M} r; " + " ".join(f"r.c[{k}] = cw_float{n}x{n}_mul_float{n}(a, b.c[{k}]);"
                                          for k in range(n)) + " return r; }"))
    tr = ", ".join("{" + ", ".join(f"m.c[{j}].{cs[i]}" for j in range(n)) + "}" for i in range(n))
    if n == 2:
        stp = f"{{ {M} r; cw__stfu(&r.c[0].x, cw__tr2(cw__ldfu(&m.c[0].x))); return r; }}"
    else:
        cols = ", ".join(f"c{i} = cw__ldf(&m.c[{i}].x)" for i in range(n)) + (", c3 = cw__splatf(0.0f)" if n == 3 else "")
        stp = (f"{{ cw__vf {cols}; cw__tr4(&c0, &c1, &c2, &c3); {M} r; " +
               " ".join(f"cw__stf(&r.c[{i}].x, c{i});" for i in range(n)) + " return r; }")
    fns.append(Fn(M, f"cw_float{n}x{n}_transpose", f"{M} m", "transpose($0)",
                  f"{{ {M} r = {{{{{tr}}}}}; return r; }}", stp))
    return fns


def emit_fns(fns, simd="CW_SIMD"):
    w("#ifdef __CW_DEVICE__")
    for f in fns:
        tmpl = f.wgsl.replace("\\", "\\\\").replace('"', '\\"')
        w(f'CW__INTRINSIC("{tmpl}") {f.ret} {f.name}({f.params});')
    if any(f.simd for f in fns):
        w(f"#elif defined({simd})")
        for f in fns:
            w(f"static inline {f.ret} {f.name}({f.params}) {f.simd or f.body}")
    w("#else")
    for f in fns:
        w(f"static inline {f.ret} {f.name}({f.params}) {f.body}")
    w("#endif")


w("""/*
 * cwua/vec.h - vector, matrix and half-precision types shared by host and
 * device code. Generated by tools/gen-vec.py; do not edit.
 *
 * Each type has the same size and alignment on the host as the matching WGSL
 * type has in GPU buffers, so structs containing them can be copied between
 * host and device unchanged:
 *
 *   cw_float2/3/4, cw_int2/3/4, cw_uint2/3/4   vec2/3/4 of f32, i32, u32
 *   cw_half2/3/4                                   vec2/3/4<f16>
 *   cw_float2x2, cw_float3x3, cw_float4x4      mat2x2/3x3/4x4<f32>,
 *                                                    stored as columns c[i]
 *   cw_half                                        f16
 *   cw_uchar4, cw_char4, cw_ushort2, cw_short2  4 bytes or 2 16-bit
 *                                                    values packed in a u32
 *
 * Note that a 3-component vector is 16-byte aligned (8 for half) and that
 * sizeof includes the padding after its last component.
 *
 * Components are .x .y .z .w; matrix columns are m.c[i]. Operations come as
 * typed functions, cw_<type>_<op> (cw_float4_add; matrix times vector is
 * cw_float4x4_mul_float4), and as type-generic macros, cw_<op>:
 *
 *   make, splat           construct from components / one value
 *   add sub mul div       component-wise
 *   scale(v, s)           v * s
 *   neg abs min max clamp component-wise (neg/abs: signed types)
 *   dot                   dot product
 *   length normalize lerp(a, b, t) cross     float and half only
 *   mul(m, v) mul(m, m) transpose identity   matrices
 *
 * cw_float_as_uint, cw_uint_as_float, cw_float_as_int and
 * cw_int_as_float reinterpret the bits of a 32-bit value.
 *
 * Packed types are how device code stores bytes and 16-bit values: GPU memory
 * is written in 32-bit words, so a kernel writes a whole cw_uchar4 (or
 * reads single bytes through an unsigned char pointer). Their components are
 * readable and assignable like any struct member; device code assigns a
 * component as a read-modify-write of the word, which is not atomic.
 *   cw_uchar4_make(x, y, z, w)  from four values (low 8 bits of each)
 *   cw_uchar4_pack(v)           from a cw_uint4 (low 8 bits of each)
 *   cw_uchar4_unpack(p)         to a cw_uint4
 * and likewise for char4 (int4), ushort2 (uint2) and short2 (int2).
 *
 * In host code the operations use SIMD instructions where the target has
 * them (x86 SSE2/SSE4.1, AArch64 NEON, WebAssembly SIMD128; for half vectors
 * x86 F16C or AArch64), with the same results as plain C; see "SIMD" below.
 * Half arithmetic on x86 without F16C converts through library calls and is
 * much slower: build with -mf16c (or -march=x86-64-v3) where it matters.
 *
 * On the device these are WGSL operators and built-ins. length, normalize and
 * lerp may differ from the host in the last bits; cwua/math.h documents the
 * bounds. Half-precision arithmetic on the host (CW_HAVE_FLOAT16) needs a
 * compiler with _Float16 (gcc 12+ and Clang on x86_64 and arm64) or
 * Emscripten (native __fp16, set up by cwuacc). Elsewhere cw_half is 16-bit
 * storage with cw_half_from_float and cw_half_to_float, and device code
 * that does half arithmetic does not compile.
 */
#ifndef CW_VEC_H
#define CW_VEC_H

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
__extension__ typedef _Float16 cw_half;
#elif defined(__CW_DEVICE__) || defined(__CW_NATIVE_FP16__)
/* wasm32 has no _Float16; cwuacc makes __fp16 a native arithmetic type */
#  define CW_HAVE_FLOAT16 1
typedef __fp16 cw_half;
#else
typedef struct cw_half { unsigned short bits; } cw_half;
#endif
""")

half_fns = [
    Fn("cw_half", "cw_half_from_float", "float f", "f16($0)", None),
    Fn("float", "cw_half_to_float", "cw_half h", "f32($0)", None),
]
w("#ifdef __CW_DEVICE__")
for f in half_fns:
    w(f'CW__INTRINSIC("{f.wgsl}") {f.ret} {f.name}({f.params});')
w("#elif defined(CW_HAVE_FLOAT16)")
w("static inline cw_half cw_half_from_float(float f) { return (cw_half)f; }")
w("static inline float cw_half_to_float(cw_half h) { return (float)h; }")
w("#else")
w("""/* Round to nearest even, as a float -> _Float16 conversion would. */
static inline cw_half cw_half_from_float(float f) {
  union { float f; unsigned u; } v = {f};
  unsigned u = v.u, sign = (u >> 16) & 0x8000u, e = (u >> 23) & 0xffu, m = u & 0x7fffffu;
  cw_half h;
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
static inline float cw_half_to_float(cw_half h) {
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
}""")
w("#endif\n")

w(r"""/* ------------------------------------------------------------- SIMD */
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
 * the plain C (which casts each intermediate result to cw_half) do. ldh/sth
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
static inline cw__vh cw__splath(cw_half x) { return vdup_n_f16((float16_t)x); }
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
static inline void cw__lanesh(cw__vh v, cw_half *t) {
  float16_t u[4];
  vst1_f16(u, v);
  for (int i = 0; i < 4; ++i) t[i] = (cw_half)u[i];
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
static inline cw__vh cw__splath(cw_half x) { return cw__splatf((float)x); }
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
static inline void cw__lanesh(cw__vh v, cw_half *t) {
  float u[4];
  cw__lanesf(v, u);
  for (int i = 0; i < 4; ++i) t[i] = (cw_half)u[i];
}
#  endif
#  if defined(CW_SIMD_HALF) /* lane sums, rounding after each addition */
static inline cw_half cw__sumh2(cw__vh v) { cw_half t[4]; cw__lanesh(v, t); return (cw_half)(t[0] + t[1]); }
static inline cw_half cw__sumh3(cw__vh v) {
  cw_half t[4];
  cw__lanesh(v, t);
  return (cw_half)((cw_half)(t[0] + t[1]) + t[2]);
}
static inline cw_half cw__sumh4(cw__vh v) {
  cw_half t[4];
  cw__lanesh(v, t);
  return (cw_half)((cw_half)((cw_half)(t[0] + t[1]) + t[2]) + t[3]);
}
#  endif
#endif""")
w("")

w("/* ------------------------------------------------------------- bit casts */")
casts = []
for a, ac, b, bc, wb in (("float", "float", "uint", "unsigned", "u32"), ("float", "float", "int", "int", "i32"),
                         ("uint", "unsigned", "float", "float", "f32"), ("int", "int", "float", "float", "f32")):
    casts.append(Fn(bc, f"cw_{a}_as_{b}", f"{ac} v", f"bitcast<{wb}>($0)",
                    f"{{ union {{ {ac} a; {bc} b; }} u; u.a = v; return u.b; }}"))
emit_fns(casts)
w("")

w("/* ------------------------------------------------------------- types */")
for s in SCALARS:
    C = SCALARS[s][0]
    for n in (2, 3, 4):
        rest = ", ".join(COMP[1:n])
        w(f"typedef struct {vt(s, n)} {{ _Alignas({ALIGN[s][n]}) {C} x; {C} {rest}; }} {vt(s, n)};")
for n in (2, 3, 4):
    w(f"typedef struct cw_float{n}x{n} {{ cw_float{n} c[{n}]; }} cw_float{n}x{n};")
PACKED = {  # name -> (component C type, count, bits, signed, wide vector, wide scalar C type)
    "uchar4": ("unsigned char", 4, 8, False, "uint", "unsigned"),
    "char4": ("signed char", 4, 8, True, "int", "int"),
    "ushort2": ("unsigned short", 2, 16, False, "uint", "unsigned"),
    "short2": ("short", 2, 16, True, "int", "int"),
}
for p, (C, n, bits, sg, wide, WC) in PACKED.items():
    rest = ", ".join(COMP[1:n])
    w(f"typedef struct cw_{p} {{ _Alignas(4) {C} x; {C} {rest}; }} cw_{p};")
w("")


def packed_fns(p):
    C, n, bits, sg, wide, WC = PACKED[p]
    T, V, cs, mask = f"cw_{p}", f"cw_{wide}{n}", COMP[:n], "0xffu" if bits == 8 else "0xffffu"
    word = (lambda a: f"(bitcast<u32>({a}) & {mask})") if sg else (lambda a: f"({a} & {mask})")
    pack = lambda args: "(" + " | ".join(f"({word(a)} << {i * bits}u)" for i, a in enumerate(args)) + ")"
    src = "bitcast<i32>($0)" if sg else "$0"
    unpack = f"vec{n}<{'i32' if sg else 'u32'}>(" + ", ".join(
        f"extractBits({src}, {i * bits}u, {bits}u)" for i in range(n)) + ")"
    init = lambda fmt: f"{{ {T} r = {{" + ", ".join(fmt.format(c=c) for c in cs) + "}; return r; }"
    return [
        Fn(T, f"cw_{p}_make", ", ".join(f"{WC} {c}" for c in cs), pack([f"${i}" for i in range(n)]),
           init(f"({C}){{c}}")),
        Fn(T, f"cw_{p}_pack", f"{V} v", pack([f"$0.{c}" for c in cs]), init(f"({C})v.{{c}}")),
        Fn(V, f"cw_{p}_unpack", f"{T} p", unpack,
           f"{{ {V} r = {{" + ", ".join(f"p.{c}" for c in cs) + "}; return r; }"),
    ]


for s in ("float", "int", "uint"):
    w(f"/* ------------------------------------------------------------- {s} vectors */")
    for n in (2, 3, 4):
        emit_fns(vec_fns(s, n))
    w("")
w("/* ------------------------------------------------------------- half vectors */")
w("#if defined(CW_HAVE_FLOAT16)")
for n in (2, 3, 4):
    emit_fns(vec_fns("half", n), "CW_SIMD_HALF")
w("#endif\n")
w("/* ------------------------------------------------------------- packed types */")
for p in PACKED:
    emit_fns(packed_fns(p))
w("")
w("/* ------------------------------------------------------------- matrices */")
for n in (2, 3, 4):
    emit_fns(mat_fns(n))
w("")

# Generic macros.
w("/* ------------------------------------------------------------- generic forms */")
w("#if defined(CW_HAVE_FLOAT16)")
w("#  define CW__GH(op, n) , cw_half##n: cw_half##n##_##op")
w("#else")
w("#  define CW__GH(op, n)")
w("#endif")


def gen(op, types, first="a"):
    assoc = []
    for s in types:
        for n in (2, 3, 4):
            if op == "cross" and n != 3:
                continue
            if s == "half":
                assoc.append(f"CW__GH({op}, {n})")
            else:
                assoc.append(f"{vt(s, n)}: cw_{s}{n}_{op}")
    plain = ", ".join(a for a in assoc if not a.startswith("CW__GH"))
    gh = " ".join(a for a in assoc if a.startswith("CW__GH"))
    return plain + (" " + gh if gh else "")


ALL, SIGNED, FLT = ("float", "int", "uint", "half"), ("float", "int", "half"), ("float", "half")
for op, types, arity in (("add", ALL, 2), ("sub", ALL, 2), ("div", ALL, 2), ("scale", ALL, 2), ("dot", ALL, 2),
                         ("min", ALL, 2), ("max", ALL, 2), ("clamp", ALL, 3), ("neg", SIGNED, 1),
                         ("abs", SIGNED, 1), ("length", FLT, 1), ("normalize", FLT, 1), ("lerp", FLT, 3),
                         ("cross", FLT, 2)):
    w(f"#define cw_{op}(...) _Generic(CW__FIRST(__VA_ARGS__, 0), {gen(op, types)})(__VA_ARGS__)")
mats = ", ".join(f"cw_float{n}x{n}: _Generic(CW__SECOND(__VA_ARGS__, 0, 0), cw_float{n}: "
                 f"cw_float{n}x{n}_mul_float{n}, default: cw_float{n}x{n}_mul)" for n in (2, 3, 4))
w(f"#define cw_mul(...) _Generic(CW__FIRST(__VA_ARGS__, 0), {gen('mul', ALL)}, {mats})(__VA_ARGS__)")
w("#define cw_transpose(m) _Generic((m), " +
  ", ".join(f"cw_float{n}x{n}: cw_float{n}x{n}_transpose" for n in (2, 3, 4)) + ")(m)")
w("#define CW__FIRST(a, ...) (a)")
w("#define CW__SECOND(a, b, ...) (b)")
w("\n#endif /* CW_VEC_H */")
print("\n".join(out))
