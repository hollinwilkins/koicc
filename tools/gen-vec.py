#!/usr/bin/env python3
"""Generates the vec region of koi.h: Koi's vector, matrix and half types.

Each operation is written twice: as a static inline C function for the host
pass, and as a declaration carrying a "koi_intrinsic:<wgsl>" annotation for
the device pass, which emits the WGSL template ($0, $1, ... are the
arguments) instead of a call. Host bodies come in two versions where it pays:
plain C, and one using the SIMD layer (SSE2/SSE4.1, NEON, SIMD128; see the
SIMD section of the output), chosen by KOI_SIMD.
Run: tools/gen-vec.py (rewrites the region in place)
"""

SCALARS = {  # C name -> (C scalar type, WGSL scalar, signed, float, zero, one)
    "float": ("float", "f32", True, True),
    "int": ("int", "i32", True, False),
    "uint": ("unsigned", "u32", False, False),
    "half": ("koi_f16", "f16", True, True),
}
COMP = "xyzw"
ALIGN = {"float": {2: 8, 3: 16, 4: 16}, "int": {2: 8, 3: 16, 4: 16}, "uint": {2: 8, 3: 16, 4: 16},
         "half": {2: 4, 3: 8, 4: 8}}

out = []
w = out.append


def vt(s, n):  # koi_f32_4: the WGSL scalar name and the component count
    return f"koi_{SCALARS[s][1]}_{n}"


def wt(s, n):
    return f"vec{n}<{SCALARS[s][1]}>"


class Fn:
    def __init__(self, ret, name, params, wgsl, body, simd=None):
        self.ret, self.name, self.params, self.wgsl, self.body = ret, name, params, wgsl, body
        self.simd = simd  # host body using the SIMD layer (KOI_SIMD), or None: the scalar body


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
        return f"koi__ld{F}{two}(&{x}.x)"

    def st(v):
        return f"{{ {T} r; koi__st{F}{two}(&r.x, {v}); return r; }}"

    def sb(fmt):
        return fmt

    # Plain C half rounds every intermediate result to f16 (the compiler may
    # otherwise keep it in float), as the SIMD versions and WGSL do.
    def H(e):
        return f"(koi_f16)({e})" if half else e

    args = ", ".join(f"{C} {c}" for c in cs)
    fns.append(Fn(T, f"{T}_make", args, f"{wt(s, n)}(" + ", ".join(f"${i}" for i in range(n)) + ")",
                  ret("{c}")))
    fns.append(Fn(T, f"{T}_splat", f"{C} v", f"{wt(s, n)}($0)", ret("v")))
    for op, sym in (("add", "+"), ("sub", "-"), ("mul", "*"), ("div", "/")):
        body = None if op == "div" and not flt else sb(st(f"koi__{op}{F}({ld('a')}, {ld('b')})"))
        fns.append(Fn(T, f"{T}_{op}", f"{T} a, {T} b", f"($0 {sym} $1)", ret("a.{c} " + sym + " b.{c}"), body))
    fns.append(Fn(T, f"{T}_scale", f"{T} a, {C} k", "($0 * $1)", ret("a.{c} * k"),
                  sb(st(f"koi__mul{F}({ld('a')}, koi__splat{F}(k))"))))
    if signed:
        fns.append(Fn(T, f"{T}_neg", f"{T} a", "(-$0)", ret("-a.{c}"), sb(st(f"koi__neg{F}({ld('a')})"))))
    dot = H(f"a.x * b.x")
    for c in cs[1:]:
        dot = H(f"{dot} + {H(f'a.{c} * b.{c}')}")
    fns.append(Fn(C, f"{T}_dot", f"{T} a, {T} b", "dot($0, $1)", f"{{ return {dot}; }}",
                  sb(f"{{ return {'' if flt else '(' + C + ')'}koi__sum{F}{n}(koi__mul{F}({ld('a')}, {ld('b')})); }}")))
    fns.append(Fn(T, f"{T}_min", f"{T} a, {T} b", "min($0, $1)", ret("a.{c} < b.{c} ? a.{c} : b.{c}"),
                  sb(st(f"koi__min{K}({ld('a')}, {ld('b')})"))))
    fns.append(Fn(T, f"{T}_max", f"{T} a, {T} b", "max($0, $1)", ret("a.{c} > b.{c} ? a.{c} : b.{c}"),
                  sb(st(f"koi__max{K}({ld('a')}, {ld('b')})"))))
    V = "koi__vh" if half else "koi__vf" if flt else "koi__vi"
    clamp = (f"{{ {V} v_ = {ld('v')}, lo_ = {ld('lo')}, hi_ = {ld('hi')}; {T} r; koi__st{F}{two}(&r.x, "
             f"koi__sel{F}(koi__lt{K}(v_, lo_), lo_, koi__sel{F}(koi__gt{K}(v_, hi_), hi_, v_))); return r; }}")
    fns.append(Fn(T, f"{T}_clamp", f"{T} v, {T} lo, {T} hi", "clamp($0, $1, $2)",
                  ret("v.{c} < lo.{c} ? lo.{c} : v.{c} > hi.{c} ? hi.{c} : v.{c}"), sb(clamp)))
    if signed and not flt:
        fns.append(Fn(T, f"{T}_abs", f"{T} a", "abs($0)",
                      ret("(int)(a.{c} < 0 ? 0u - (unsigned)a.{c} : (unsigned)a.{c})"), st(f"koi__absi({ld('a')})")))
    if flt:
        # fabsf clears the sign of -0 and NaN, as WGSL's abs and the SIMD version do
        absb = "fabsf(a.{c})" if s == "float" else "(koi_f16)fabsf((float)a.{c})"
        fns.append(Fn(T, f"{T}_abs", f"{T} a", "abs($0)", ret(absb), sb(st(f"koi__abs{F}({ld('a')})"))))
        sq = "sqrtf" if s == "float" else "(koi_f16)sqrtf"
        length = f"{{ return {sq}((float){T}_dot(a, a)); }}"
        fns.append(Fn(C, f"{T}_length", f"{T} a", "length($0)", length, length))
        fns.append(Fn(T, f"{T}_normalize", f"{T} a", "normalize($0)",
                      f"{{ {C} l = {T}_length(a); {T} r = {cw('a.{c} / l')}; return r; }}",
                      sb(f"{{ {C} l = {T}_length(a); {T} r; koi__st{F}{two}(&r.x, koi__div{F}({ld('a')}, "
                         f"koi__splat{F}(l))); return r; }}")))
        if half:  # 1 - t rounds to f16 first
            fns.append(Fn(T, f"{T}_lerp", f"{T} a, {T} b, {C} t", "mix($0, $1, $2)",
                          f"{{ koi_f16 u = (koi_f16)1.0f - t; {T} r = "
                          f"{cw('(koi_f16)((koi_f16)(a.{c} * u) + (koi_f16)(b.{c} * t))')}; return r; }}",
                          f"{{ koi_f16 u = (koi_f16)1.0f - t; {T} r; koi__sth{two}(&r.x, koi__addh(koi__mulh("
                          f"{ld('a')}, koi__splath(u)), koi__mulh({ld('b')}, koi__splath(t)))); return r; }}"))
        else:
            fns.append(Fn(T, f"{T}_lerp", f"{T} a, {T} b, {C} t", "mix($0, $1, $2)",
                          ret("a.{c} * (1.0f - t) + b.{c} * t"),
                          st(f"koi__addf(koi__mulf({ld('a')}, koi__splatf(1.0f - t)), koi__mulf({ld('b')}, "
                             f"koi__splatf(t)))")))
        if n == 3:
            def x(p, q):
                return H(f"{H(f'a.{p} * b.{q}')} - {H(f'a.{q} * b.{p}')}")
            sx = "h" if half else ""
            fns.append(Fn(T, f"{T}_cross", f"{T} a, {T} b", "cross($0, $1)",
                          f"{{ {T} r = {{{x('y', 'z')}, {x('z', 'x')}, {x('x', 'y')}}}; return r; }}",
                          f"{{ {V} a_ = {ld('a')}, b_ = {ld('b')}; {T} r; koi__st{F}(&r.x, koi__sub{F}("
                          f"koi__mul{F}(koi__yzx{sx}(a_), koi__zxy{sx}(b_)), koi__mul{F}(koi__zxy{sx}(a_), "
                          f"koi__yzx{sx}(b_)))); return r; }}"))
    # Swizzles: m components of v by constant index ($s<k>: the letter of
    # argument k), and v with m components replaced by u's ($with: a select
    # the device pass writes). See koi_xyz and koi_with_xyz below.
    for m in (2, 3, 4):
        I = "ijkl"[:m]
        idx = ", ".join(f"int {i}" for i in I)
        fns.append(Fn(vt(s, m), f"{T}_swizzle{m}", f"{T} v, {idx}", "$0." + "".join(f"$s{k + 1}" for k in range(m)),
                      f"{{ const {C} p[{n}] = {{" + ", ".join(f"v.{c}" for c in cs) + f"}}; {vt(s, m)} r = {{" +
                      ", ".join(f"p[{i}]" for i in I) + "}; return r; }"))
        if m <= n:
            fns.append(Fn(T, f"{T}_with{m}", f"{T} v, {vt(s, m)} u, {idx}", "$with",
                          f"{{ {C} p[{n}] = {{" + ", ".join(f"v.{c}" for c in cs) + "}; " +
                          " ".join(f"p[{i}] = u.{COMP[k]};" for k, i in enumerate(I)) +
                          f" {T} r = {{" + ", ".join(f"p[{q}]" for q in range(n)) + "}; return r; }"))
    return fns


def mat_fns(n):
    M, V, cs = f"koi_f32_{n}x{n}", f"koi_f32_{n}", COMP[:n]
    W = f"mat{n}x{n}<f32>"
    fns = []
    cols = ", ".join(f"{V} c{i}" for i in range(n))
    fns.append(Fn(M, f"koi_f32_{n}x{n}_make", cols, f"{W}(" + ", ".join(f"${i}" for i in range(n)) + ")",
                  f"{{ {M} m = {{{{" + ", ".join(f"c{i}" for i in range(n)) + "}}; return m; }"))
    ident = ", ".join("1.0f" if i == j else "0.0f" for i in range(n) for j in range(n))
    fns.append(Fn(M, f"koi_f32_{n}x{n}_identity", "void", f"{W}({ident})",
                  f"{{ {M} m = {{{{" + ", ".join("{" + ", ".join("1.0f" if i == j else "0.0f" for j in range(n)) + "}"
                                                   for i in range(n)) + "}}; return m; }"))
    # m * v: sum over columns of m.c[k] * v[k]
    mv = ", ".join(" + ".join(f"m.c[{k}].{cs[r]} * v.{cs[k]}" for k in range(n)) for r in range(n))
    two = "2" if n == 2 else ""
    smv = f"{{ koi__vf r_ = koi__mulf(koi__ldf{two}(&m.c[0].x), koi__splatf(v.x)); " + "".join(
        f"r_ = koi__addf(r_, koi__mulf(koi__ldf{two}(&m.c[{k}].x), koi__splatf(v.{cs[k]}))); " for k in range(1, n)) + \
        f"{V} r; koi__stf{two}(&r.x, r_); return r; }}"
    fns.append(Fn(V, f"koi_f32_{n}x{n}_mul_f32_{n}", f"{M} m, {V} v", "($0 * $1)",
                  f"{{ {V} r = {{{mv}}}; return r; }}", smv))
    fns.append(Fn(M, f"koi_f32_{n}x{n}_mul", f"{M} a, {M} b", "($0 * $1)",
                  f"{{ {M} r; " + " ".join(f"r.c[{k}] = koi_f32_{n}x{n}_mul_f32_{n}(a, b.c[{k}]);"
                                          for k in range(n)) + " return r; }"))
    tr = ", ".join("{" + ", ".join(f"m.c[{j}].{cs[i]}" for j in range(n)) + "}" for i in range(n))
    if n == 2:
        stp = f"{{ {M} r; koi__stfu(&r.c[0].x, koi__tr2(koi__ldfu(&m.c[0].x))); return r; }}"
    else:
        cols = ", ".join(f"c{i} = koi__ldf(&m.c[{i}].x)" for i in range(n)) + (", c3 = koi__splatf(0.0f)" if n == 3 else "")
        stp = (f"{{ koi__vf {cols}; koi__tr4(&c0, &c1, &c2, &c3); {M} r; " +
               " ".join(f"koi__stf(&r.c[{i}].x, c{i});" for i in range(n)) + " return r; }")
    fns.append(Fn(M, f"koi_f32_{n}x{n}_transpose", f"{M} m", "transpose($0)",
                  f"{{ {M} r = {{{{{tr}}}}}; return r; }}", stp))
    return fns


def emit_fns(fns, simd="KOI_SIMD"):
    w("#ifdef __KOI_DEVICE__")
    for f in fns:
        tmpl = f.wgsl.replace("\\", "\\\\").replace('"', '\\"')
        w(f'KOI__INTRINSIC("{tmpl}") {f.ret} {f.name}({f.params});')
    if any(f.simd for f in fns):
        w(f"#elif defined({simd})")
        for f in fns:
            w(f"static inline {f.ret} {f.name}({f.params}) {f.simd or f.body}")
    w("#else")
    for f in fns:
        w(f"static inline {f.ret} {f.name}({f.params}) {f.body}")
    w("#endif")


w("""/*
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
 * Swizzles are functions too, in host and device code alike:
 *   koi_xyz(v), koi_wzyx(v), koi_xx(v), ...  every pattern of two to four of
 *                         x y z w, as a vector of that many components
 *   koi_with_xy(v, u), koi_with_zx(v, u), ...  v with those components set
 *                         to u's, in order (each component at most once)
 *   koi_swizzle2/3/4(v, i, j, ...)   the same by index (0-3), and
 *   koi_with2/3/4(v, u, i, j, ...); also typed, koi_f32_4_swizzle3,
 *                         koi_f32_4_with2. Device code needs constant indices.
 * A pattern naming a component v lacks (koi_xyz of a koi_f32_2) doesn't
 * compile. Single components are v.x, v.y, ... as usual.
 *
 * koi_f32_as_u32, koi_u32_as_f32, koi_f32_as_i32 and
 * koi_i32_as_f32 reinterpret the bits of a 32-bit value.
 *
 * Bit operations on unsigned and int (WGSL's built-ins of the same names,
 * also as koi_u32_<op> and koi_i32_<op>):
 *   koi_count_one_bits(x)       the number of 1 bits
 *   koi_first_trailing_bit(x)   the lowest 1 bit's index; ~0 (-1) for 0
 *   koi_first_leading_bit(x)    the highest 1 bit's index (for a negative
 *                               int, the highest 0 bit's); ~0 (-1) for 0
 *                               (and for -1)
 *   koi_reverse_bits(x)         the bits in reverse order
 *   koi_extract_bits(x, offset, count)     bits offset .. offset + count - 1,
 *                               in the low bits (sign-extended for int)
 *   koi_insert_bits(x, y, offset, count)   x with those bits replaced by
 *                               y's low count bits
 *   offset and count are unsigned, clamped as WGSL clamps them: offset to
 *   32, then count to 32 - offset; count 0 extracts 0 and inserts nothing.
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
/* Host code is the CPU backend's device code too (see the top). Nested, so
 * the device pass never sees __KOI_BACKEND_CPU__ tested here: a file that
 * tests a backend macro is parsed once per backend. */
#ifndef __KOI_DEVICE__
#  if !defined(KOI_NO_CPU) && !defined(__KOI_BACKEND_CPU__)
#    define __KOI_BACKEND_CPU__ 1
#  endif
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
""")

half_fns = [
    Fn("koi_f16", "koi_f16_from_f32", "float f", "f16($0)", None),
    Fn("float", "koi_f16_to_f32", "koi_f16 h", "f32($0)", None),
]
w("#ifdef __KOI_DEVICE__")
for f in half_fns:
    w(f'KOI__INTRINSIC("{f.wgsl}") {f.ret} {f.name}({f.params});')
w("#else")
w("""/* IEEE binary16 bits from a float, rounding to nearest even (as WGSL's
 * conversions and a float -> _Float16 conversion do): infinities and NaN
 * kept, values too small for a subnormal to a signed zero, values too large
 * for a half to a signed infinity. */
static inline unsigned koi__f16_bits_from_f32(float f) {
  union { float f; unsigned u; } v = {f};
  unsigned u = v.u, sign = (u >> 16) & 0x8000u, e = (u >> 23) & 0xffu, m = u & 0x7fffffu;
  if (e == 0xffu) return sign | 0x7c00u | (m ? 0x200u : 0u);
  int ex = (int)e - 127 + 15;
  if (ex >= 31) return sign | 0x7c00u;
  if (ex <= 0) {
    if (ex < -10) return sign;
    m |= 0x800000u;
    unsigned shift = (unsigned)(14 - ex), r = m >> shift, rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (r & 1u))) ++r;
    return sign | r;
  }
  unsigned r = ((unsigned)ex << 10) | (m >> 13), rem = m & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r; /* may carry into the exponent: correct */
  return sign | r;
}
/* The float a binary16 value (the low 16 bits of h) stands for. */
static inline float koi__f16_bits_to_f32(unsigned h) {
  unsigned sign = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu, u;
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
w("#ifdef KOI_HAVE_FLOAT16")
w("static inline koi_f16 koi_f16_from_f32(float f) { return (koi_f16)f; }")
w("static inline float koi_f16_to_f32(koi_f16 h) { return (float)h; }")
w("#else")
w("static inline koi_f16 koi_f16_from_f32(float f) { koi_f16 h; h.bits = (unsigned short)koi__f16_bits_from_f32(f); return h; }")
w("static inline float koi_f16_to_f32(koi_f16 h) { return koi__f16_bits_to_f32(h.bits); }")
w("#endif")
w("#endif\n")

w(r"""/* ------------------------------------------------------------- SIMD */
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
#endif""")
w("")

w("/* ------------------------------------------------------------- bit casts */")
casts = []
for a, ac, b, bc in (("f32", "float", "u32", "unsigned"), ("f32", "float", "i32", "int"),
                     ("u32", "unsigned", "f32", "float"), ("i32", "int", "f32", "float")):
    casts.append(Fn(bc, f"koi_{a}_as_{b}", f"{ac} v", f"bitcast<{b}>($0)",
                    f"{{ union {{ {ac} a; {bc} b; }} u; u.a = v; return u.b; }}"))
emit_fns(casts)
w("")

w("/* ------------------------------------------------------------- bit operations */")
# WGSL's integer bit built-ins, for unsigned and int (koi_count_one_bits(x)
# and so on pick by type). Offsets and counts are unsigned and clamped as
# WGSL clamps them: o = min(offset, 32), c = min(count, 32 - o).
bits = []
for s, C in (("u32", "unsigned"), ("i32", "int")):
    none = "0xffffffffu" if s == "u32" else "-1"
    bits.append(Fn(C, f"koi_{s}_count_one_bits", f"{C} x", "countOneBits($0)",
                   f"{{ return ({C})__builtin_popcount((unsigned)x); }}"))
    bits.append(Fn(C, f"koi_{s}_first_trailing_bit", f"{C} x", "firstTrailingBit($0)",
                   f"{{ return x == 0 ? {none} : ({C})__builtin_ctz((unsigned)x); }}"))
    if s == "u32":
        lead = "{ return x == 0u ? 0xffffffffu : 31u - (unsigned)__builtin_clz(x); }"
    else:  # the highest bit that differs from the sign bit
        lead = "{ unsigned u = x < 0 ? ~(unsigned)x : (unsigned)x; return u == 0u ? -1 : 31 - __builtin_clz(u); }"
    bits.append(Fn(C, f"koi_{s}_first_leading_bit", f"{C} x", "firstLeadingBit($0)", lead))
    bits.append(Fn(C, f"koi_{s}_reverse_bits", f"{C} x", "reverseBits($0)",
                   "{ unsigned u = (unsigned)x; "
                   "u = ((u >> 1) & 0x55555555u) | ((u & 0x55555555u) << 1); "
                   "u = ((u >> 2) & 0x33333333u) | ((u & 0x33333333u) << 2); "
                   "u = ((u >> 4) & 0x0f0f0f0fu) | ((u & 0x0f0f0f0fu) << 4); "
                   "u = ((u >> 8) & 0x00ff00ffu) | ((u & 0x00ff00ffu) << 8); "
                   f"return ({C})((u >> 16) | (u << 16)); }}"))
    clampoc = "unsigned o = offset < 32u ? offset : 32u, c = count < 32u - o ? count : 32u - o; "
    if s == "u32":
        ext = ("{ " + clampoc + "if (c == 0u) return 0u; "
               "return (x >> o) & (c == 32u ? 0xffffffffu : (1u << c) - 1u); }")
    else:  # sign-extended from bit o + c - 1
        ext = ("{ " + clampoc + "if (c == 0u) return 0; "
               "return (int)((unsigned)x << (32u - o - c)) >> (32u - c); }")
    bits.append(Fn(C, f"koi_{s}_extract_bits", f"{C} x, unsigned offset, unsigned count",
                   "extractBits($0, $1, $2)", ext))
    bits.append(Fn(C, f"koi_{s}_insert_bits", f"{C} x, {C} y, unsigned offset, unsigned count",
                   "insertBits($0, $1, $2, $3)",
                   "{ " + clampoc + "if (c == 0u) return x; "
                   "unsigned m = (c == 32u ? 0xffffffffu : (1u << c) - 1u) << o; "
                   f"return ({C})(((unsigned)x & ~m) | (((unsigned)y << o) & m)); }}"))
emit_fns(bits)
for op, n in (("count_one_bits", "x"), ("first_trailing_bit", "x"), ("first_leading_bit", "x"),
              ("reverse_bits", "x"), ("extract_bits", "x, offset, count"), ("insert_bits", "x, y, offset, count")):
    w(f"#define koi_{op}({n}) _Generic((x), unsigned: koi_u32_{op}, int: koi_i32_{op})({n})")
w("")

w("/* ------------------------------------------------------------- types */")
for s in SCALARS:
    C = SCALARS[s][0]
    for n in (2, 3, 4):
        rest = ", ".join(COMP[1:n])
        w(f"typedef struct {vt(s, n)} {{ _Alignas({ALIGN[s][n]}) {C} x; {C} {rest}; }} {vt(s, n)};")
for n in (2, 3, 4):
    w(f"typedef struct koi_f32_{n}x{n} {{ koi_f32_{n} c[{n}]; }} koi_f32_{n}x{n};")
PACKED = {  # name -> (component C type, count, bits, signed, wide vector, wide scalar C type)
    "u8_4": ("unsigned char", 4, 8, False, "u32", "unsigned"),
    "i8_4": ("signed char", 4, 8, True, "i32", "int"),
    "u16_2": ("unsigned short", 2, 16, False, "u32", "unsigned"),
    "i16_2": ("short", 2, 16, True, "i32", "int"),
}
for p, (C, n, bits, sg, wide, WC) in PACKED.items():
    rest = ", ".join(COMP[1:n])
    w(f"typedef struct koi_{p} {{ _Alignas(4) {C} x; {C} {rest}; }} koi_{p};")
w("")


def packed_fns(p):
    C, n, bits, sg, wide, WC = PACKED[p]
    T, V, cs, mask = f"koi_{p}", f"koi_{wide}_{n}", COMP[:n], "0xffu" if bits == 8 else "0xffffu"
    word = (lambda a: f"(bitcast<u32>({a}) & {mask})") if sg else (lambda a: f"({a} & {mask})")
    pack = lambda args: "(" + " | ".join(f"({word(a)} << {i * bits}u)" for i, a in enumerate(args)) + ")"
    src = "bitcast<i32>($0)" if sg else "$0"
    unpack = f"vec{n}<{'i32' if sg else 'u32'}>(" + ", ".join(
        f"extractBits({src}, {i * bits}u, {bits}u)" for i in range(n)) + ")"
    init = lambda fmt: f"{{ {T} r = {{" + ", ".join(fmt.format(c=c) for c in cs) + "}; return r; }"
    return [
        Fn(T, f"koi_{p}_make", ", ".join(f"{WC} {c}" for c in cs), pack([f"${i}" for i in range(n)]),
           init(f"({C}){{c}}")),
        Fn(T, f"koi_{p}_pack", f"{V} v", pack([f"$0.{c}" for c in cs]), init(f"({C})v.{{c}}")),
        Fn(V, f"koi_{p}_unpack", f"{T} p", unpack,
           f"{{ {V} r = {{" + ", ".join(f"p.{c}" for c in cs) + "}; return r; }"),
    ]


for s in ("float", "int", "uint"):
    w(f"/* ------------------------------------------------------------- {s} vectors */")
    for n in (2, 3, 4):
        emit_fns(vec_fns(s, n))
    w("")
w("/* ------------------------------------------------------------- half vectors */")
w("#if defined(KOI_HAVE_FLOAT16)")
for n in (2, 3, 4):
    emit_fns(vec_fns("half", n), "KOI_SIMD_HALF")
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
w("#if defined(KOI_HAVE_FLOAT16)")
w("#  define KOI__GH(op, n) , koi_f16_##n: koi_f16_##n##_##op")
w("#else")
w("#  define KOI__GH(op, n)")
w("#endif")


def gen(op, types, first="a"):
    assoc = []
    for s in types:
        for n in (2, 3, 4):
            if op == "cross" and n != 3:
                continue
            if s == "half":
                assoc.append(f"KOI__GH({op}, {n})")
            else:
                assoc.append(f"{vt(s, n)}: {vt(s, n)}_{op}")
    plain = ", ".join(a for a in assoc if not a.startswith("KOI__GH"))
    gh = " ".join(a for a in assoc if a.startswith("KOI__GH"))
    return plain + (" " + gh if gh else "")


ALL, SIGNED, FLT = ("float", "int", "uint", "half"), ("float", "int", "half"), ("float", "half")
for op, types, arity in (("add", ALL, 2), ("sub", ALL, 2), ("div", ALL, 2), ("scale", ALL, 2), ("dot", ALL, 2),
                         ("min", ALL, 2), ("max", ALL, 2), ("clamp", ALL, 3), ("neg", SIGNED, 1),
                         ("abs", SIGNED, 1), ("length", FLT, 1), ("normalize", FLT, 1), ("lerp", FLT, 3),
                         ("cross", FLT, 2)):
    w(f"#define koi_{op}(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), {gen(op, types)})(__VA_ARGS__)")
mats = ", ".join(f"koi_f32_{n}x{n}: _Generic(KOI__SECOND(__VA_ARGS__, 0, 0), koi_f32_{n}: "
                 f"koi_f32_{n}x{n}_mul_f32_{n}, default: koi_f32_{n}x{n}_mul)" for n in (2, 3, 4))
w(f"#define koi_mul(...) _Generic(KOI__FIRST(__VA_ARGS__, 0), {gen('mul', ALL)}, {mats})(__VA_ARGS__)")
w("#define koi_transpose(m) _Generic((m), " +
  ", ".join(f"koi_f32_{n}x{n}: koi_f32_{n}x{n}_transpose" for n in (2, 3, 4)) + ")(m)")
# Swizzles by name: koi_xyz(v) reads, koi_with_xyz(v, u) replaces. A pattern
# that names a component v doesn't have matches no type, so it doesn't compile.
import itertools
for m in (2, 3, 4):
    for k in (2, 3, 4):  # KOI__SW<m>_<k>: v's swizzle<m> for v of k or more components
        assoc = []
        for s in ("float", "int", "uint", "half"):
            for n in range(k, 5):
                assoc.append(f"KOI__GH(swizzle{m}, {n})" if s == "half" else f"{vt(s, n)}: {vt(s, n)}_swizzle{m}")
        plain = ", ".join(a for a in assoc if not a.startswith("KOI__GH"))
        gh = " ".join(a for a in assoc if a.startswith("KOI__GH"))
        w(f"#define KOI__SW{m}_{k}(v) _Generic((v), {plain} {gh})")
        if m <= k:
            assoc = []
            for s in ("float", "int", "uint", "half"):
                for n in range(k, 5):
                    assoc.append(f"KOI__GH(with{m}, {n})" if s == "half" else f"{vt(s, n)}: {vt(s, n)}_with{m}")
            plain = ", ".join(a for a in assoc if not a.startswith("KOI__GH"))
            gh = " ".join(a for a in assoc if a.startswith("KOI__GH"))
            w(f"#define KOI__WI{m}_{k}(v) _Generic((v), {plain} {gh})")
    w(f"#define koi_swizzle{m}(v, " + ", ".join("ijkl"[:m]) + f") KOI__SW{m}_2(v)(v, " + ", ".join("ijkl"[:m]) + ")")
    w(f"#define koi_with{m}(v, u, " + ", ".join("ijkl"[:m]) + f") KOI__WI{m}_{max(m, 2)}(v)(v, u, " +
      ", ".join("ijkl"[:m]) + ")")
for m in (2, 3, 4):
    for pat in itertools.product(range(4), repeat=m):
        name, args, k = "".join(COMP[c] for c in pat), ", ".join(map(str, pat)), max(max(pat) + 1, 2)
        w(f"#define koi_{name}(v) KOI__SW{m}_{k}(v)(v, {args})")
for m in (2, 3, 4):
    for pat in itertools.permutations(range(4), m):
        name, args, k = "".join(COMP[c] for c in pat), ", ".join(map(str, pat)), max(max(pat) + 1, m)
        w(f"#define koi_with_{name}(v, u) KOI__WI{m}_{k}(v)(v, u, {args})")
w("#define KOI__FIRST(a, ...) (a)")
w("#define KOI__SECOND(a, b, ...) (b)")
from region import write_region
write_region("vec", "\n".join(out))
