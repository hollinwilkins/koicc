#!/usr/bin/env python3
"""Generates include/cwua/vec.h: CWUA's vector, matrix and half types.

Each operation is written twice: as a static inline C function for the host
pass, and as a declaration carrying a "cwua_intrinsic:<wgsl>" annotation for
the device pass, which emits the WGSL template ($0, $1, ... are the
arguments) instead of a call. Run: tools/gen-vec.py > include/cwua/vec.h
"""

SCALARS = {  # C name -> (C scalar type, WGSL scalar, signed, float, zero, one)
    "float": ("float", "f32", True, True),
    "int": ("int", "i32", True, False),
    "uint": ("unsigned", "u32", False, False),
    "half": ("cwua_half", "f16", True, True),
}
COMP = "xyzw"
ALIGN = {"float": {2: 8, 3: 16, 4: 16}, "int": {2: 8, 3: 16, 4: 16}, "uint": {2: 8, 3: 16, 4: 16},
         "half": {2: 4, 3: 8, 4: 8}}

out = []
w = out.append


def vt(s, n):
    return f"cwua_{s}{n}"


def wt(s, n):
    return f"vec{n}<{SCALARS[s][1]}>"


class Fn:
    def __init__(self, ret, name, params, wgsl, body, device_only=False):
        self.ret, self.name, self.params, self.wgsl, self.body = ret, name, params, wgsl, body
        self.device_only = device_only


def vec_fns(s, n):
    C, W, signed, flt = SCALARS[s]
    T, cs = vt(s, n), COMP[:n]
    fns = []

    def cw(fmt):  # component-wise initializer
        return "{" + ", ".join(fmt.format(c=c) for c in cs) + "}"

    def ret(fmt):
        return f"{{ {T} r = {cw(fmt)}; return r; }}"

    args = ", ".join(f"{C} {c}" for c in cs)
    fns.append(Fn(T, f"cwua_make_{s}{n}", args, f"{wt(s, n)}(" + ", ".join(f"${i}" for i in range(n)) + ")",
                  ret("{c}")))
    fns.append(Fn(T, f"cwua_splat_{s}{n}", f"{C} v", f"{wt(s, n)}($0)", ret("v")))
    for op, sym in (("add", "+"), ("sub", "-"), ("mul", "*"), ("div", "/")):
        fns.append(Fn(T, f"cwua_{op}_{s}{n}", f"{T} a, {T} b", f"($0 {sym} $1)", ret("a.{c} " + sym + " b.{c}")))
    fns.append(Fn(T, f"cwua_scale_{s}{n}", f"{T} a, {C} k", "($0 * $1)", ret("a.{c} * k")))
    if signed:
        fns.append(Fn(T, f"cwua_neg_{s}{n}", f"{T} a", "(-$0)", ret("-a.{c}")))
    dot = " + ".join(f"a.{c} * b.{c}" for c in cs)
    fns.append(Fn(C, f"cwua_dot_{s}{n}", f"{T} a, {T} b", "dot($0, $1)", f"{{ return {dot}; }}"))
    fns.append(Fn(T, f"cwua_min_{s}{n}", f"{T} a, {T} b", "min($0, $1)", ret("a.{c} < b.{c} ? a.{c} : b.{c}")))
    fns.append(Fn(T, f"cwua_max_{s}{n}", f"{T} a, {T} b", "max($0, $1)", ret("a.{c} > b.{c} ? a.{c} : b.{c}")))
    fns.append(Fn(T, f"cwua_clamp_{s}{n}", f"{T} v, {T} lo, {T} hi", "clamp($0, $1, $2)",
                  ret("v.{c} < lo.{c} ? lo.{c} : v.{c} > hi.{c} ? hi.{c} : v.{c}")))
    if signed and not flt:
        fns.append(Fn(T, f"cwua_abs_{s}{n}", f"{T} a", "abs($0)",
                      ret("(int)(a.{c} < 0 ? 0u - (unsigned)a.{c} : (unsigned)a.{c})")))
    if flt:
        fns.append(Fn(T, f"cwua_abs_{s}{n}", f"{T} a", "abs($0)", ret("a.{c} < 0 ? -a.{c} : a.{c}")))
        sq = "sqrtf" if s == "float" else "(cwua_half)sqrtf"
        fns.append(Fn(C, f"cwua_length_{s}{n}", f"{T} a", "length($0)",
                      f"{{ return {sq}((float)({dot.replace('b.', 'a.')})); }}"))
        fns.append(Fn(T, f"cwua_normalize_{s}{n}", f"{T} a", "normalize($0)",
                      f"{{ {C} l = cwua_length_{s}{n}(a); {T} r = {cw('a.{c} / l')}; return r; }}"))
        one = "1.0f" if s == "float" else "(cwua_half)1.0f"
        fns.append(Fn(T, f"cwua_lerp_{s}{n}", f"{T} a, {T} b, {C} t", "mix($0, $1, $2)",
                      ret("a.{c} * (" + one + " - t) + b.{c} * t")))
        if n == 3:
            fns.append(Fn(T, f"cwua_cross_{s}3", f"{T} a, {T} b", "cross($0, $1)",
                          f"{{ {T} r = {{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}}; "
                          f"return r; }}"))
    return fns


def mat_fns(n):
    M, V, cs = f"cwua_float{n}x{n}", f"cwua_float{n}", COMP[:n]
    W = f"mat{n}x{n}<f32>"
    fns = []
    cols = ", ".join(f"{V} c{i}" for i in range(n))
    fns.append(Fn(M, f"cwua_make_float{n}x{n}", cols, f"{W}(" + ", ".join(f"${i}" for i in range(n)) + ")",
                  f"{{ {M} m = {{{{" + ", ".join(f"c{i}" for i in range(n)) + "}}; return m; }"))
    ident = ", ".join("1.0f" if i == j else "0.0f" for i in range(n) for j in range(n))
    fns.append(Fn(M, f"cwua_identity_float{n}x{n}", "void", f"{W}({ident})",
                  f"{{ {M} m = {{{{" + ", ".join("{" + ", ".join("1.0f" if i == j else "0.0f" for j in range(n)) + "}"
                                                   for i in range(n)) + "}}; return m; }"))
    # m * v: sum over columns of m.c[k] * v[k]
    mv = ", ".join(" + ".join(f"m.c[{k}].{cs[r]} * v.{cs[k]}" for k in range(n)) for r in range(n))
    fns.append(Fn(V, f"cwua_mul_float{n}x{n}_float{n}", f"{M} m, {V} v", "($0 * $1)",
                  f"{{ {V} r = {{{mv}}}; return r; }}"))
    fns.append(Fn(M, f"cwua_mul_float{n}x{n}", f"{M} a, {M} b", "($0 * $1)",
                  f"{{ {M} r; " + " ".join(f"r.c[{k}] = cwua_mul_float{n}x{n}_float{n}(a, b.c[{k}]);"
                                          for k in range(n)) + " return r; }"))
    tr = ", ".join("{" + ", ".join(f"m.c[{j}].{cs[i]}" for j in range(n)) + "}" for i in range(n))
    fns.append(Fn(M, f"cwua_transpose_float{n}x{n}", f"{M} m", "transpose($0)",
                  f"{{ {M} r = {{{{{tr}}}}}; return r; }}"))
    return fns


def emit_fns(fns):
    w("#ifdef __CWUA_DEVICE__")
    for f in fns:
        tmpl = f.wgsl.replace("\\", "\\\\").replace('"', '\\"')
        w(f'CWUA__INTRINSIC("{tmpl}") {f.ret} {f.name}({f.params});')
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
 *   cwua_float2/3/4, cwua_int2/3/4, cwua_uint2/3/4   vec2/3/4 of f32, i32, u32
 *   cwua_half2/3/4                                   vec2/3/4<f16>
 *   cwua_float2x2, cwua_float3x3, cwua_float4x4      mat2x2/3x3/4x4<f32>,
 *                                                    stored as columns c[i]
 *   cwua_half                                        f16
 *
 * Note that a 3-component vector is 16-byte aligned (8 for half) and that
 * sizeof includes the padding after its last component.
 *
 * Components are .x .y .z .w; matrix columns are m.c[i]. Operations come as
 * typed functions, cwua_<op>_<type>, and as type-generic macros, cwua_<op>:
 *
 *   make, splat           construct from components / one value
 *   add sub mul div       component-wise
 *   scale(v, s)           v * s
 *   neg abs min max clamp component-wise (neg/abs: signed types)
 *   dot                   dot product
 *   length normalize lerp(a, b, t) cross     float and half only
 *   mul(m, v) mul(m, m) transpose identity   matrices
 *
 * On the device these are WGSL operators and built-ins. length, normalize and
 * lerp may differ from the host in the last bits; cwua/math.h documents the
 * bounds. Half-precision arithmetic on the host (CWUA_HAVE_FLOAT16) needs a
 * compiler with _Float16 (gcc 12+ and Clang on x86_64 and arm64) or
 * Emscripten (native __fp16, set up by cwuacc). Elsewhere cwua_half is 16-bit
 * storage with cwua_half_from_float and cwua_half_to_float, and device code
 * that does half arithmetic does not compile.
 */
#ifndef CWUA_VEC_H
#define CWUA_VEC_H

#ifndef __CWUA_DEVICE__
#include <math.h>
#endif

#ifdef __CWUA_DEVICE__
#  define CWUA__INTRINSIC(wgsl) __attribute__((cwua_host, cwua_device, annotate("cwua_intrinsic:" wgsl)))
#endif

/* Launch grid: number of workgroups in x, y, z. Host-side only. */
typedef struct cwua_dim3 { unsigned x, y, z; } cwua_dim3;
static inline cwua_dim3 cwua_dim3_make(unsigned x, unsigned y, unsigned z) {
  cwua_dim3 d = {x, y, z};
  return d;
}

/* ------------------------------------------------------------- half */
#if defined(__FLT16_MAX__)
#  define CWUA_HAVE_FLOAT16 1
__extension__ typedef _Float16 cwua_half;
#elif defined(__CWUA_DEVICE__) || defined(__CWUA_NATIVE_FP16__)
/* wasm32 has no _Float16; cwuacc makes __fp16 a native arithmetic type */
#  define CWUA_HAVE_FLOAT16 1
typedef __fp16 cwua_half;
#else
typedef struct cwua_half { unsigned short bits; } cwua_half;
#endif
""")

half_fns = [
    Fn("cwua_half", "cwua_half_from_float", "float f", "f16($0)", None),
    Fn("float", "cwua_half_to_float", "cwua_half h", "f32($0)", None),
]
w("#ifdef __CWUA_DEVICE__")
for f in half_fns:
    w(f'CWUA__INTRINSIC("{f.wgsl}") {f.ret} {f.name}({f.params});')
w("#elif defined(CWUA_HAVE_FLOAT16)")
w("static inline cwua_half cwua_half_from_float(float f) { return (cwua_half)f; }")
w("static inline float cwua_half_to_float(cwua_half h) { return (float)h; }")
w("#else")
w("""/* Round to nearest even, as a float -> _Float16 conversion would. */
static inline cwua_half cwua_half_from_float(float f) {
  union { float f; unsigned u; } v = {f};
  unsigned u = v.u, sign = (u >> 16) & 0x8000u, e = (u >> 23) & 0xffu, m = u & 0x7fffffu;
  cwua_half h;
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
static inline float cwua_half_to_float(cwua_half h) {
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

w("/* ------------------------------------------------------------- types */")
for s in SCALARS:
    C = SCALARS[s][0]
    for n in (2, 3, 4):
        rest = ", ".join(COMP[1:n])
        w(f"typedef struct {vt(s, n)} {{ _Alignas({ALIGN[s][n]}) {C} x; {C} {rest}; }} {vt(s, n)};")
for n in (2, 3, 4):
    w(f"typedef struct cwua_float{n}x{n} {{ cwua_float{n} c[{n}]; }} cwua_float{n}x{n};")
w("")

for s in ("float", "int", "uint"):
    w(f"/* ------------------------------------------------------------- {s} vectors */")
    for n in (2, 3, 4):
        emit_fns(vec_fns(s, n))
    w("")
w("/* ------------------------------------------------------------- half vectors */")
w("#if defined(CWUA_HAVE_FLOAT16)")
for n in (2, 3, 4):
    emit_fns(vec_fns("half", n))
w("#endif\n")
w("/* ------------------------------------------------------------- matrices */")
for n in (2, 3, 4):
    emit_fns(mat_fns(n))
w("")

# Generic macros.
w("/* ------------------------------------------------------------- generic forms */")
w("#if defined(CWUA_HAVE_FLOAT16)")
w("#  define CWUA__GH(op, n) , cwua_half##n: cwua_##op##_half##n")
w("#else")
w("#  define CWUA__GH(op, n)")
w("#endif")


def gen(op, types, first="a"):
    assoc = []
    for s in types:
        for n in (2, 3, 4):
            if op == "cross" and n != 3:
                continue
            if s == "half":
                assoc.append(f"CWUA__GH({op}, {n})")
            else:
                assoc.append(f"{vt(s, n)}: cwua_{op}_{s}{n}")
    plain = ", ".join(a for a in assoc if not a.startswith("CWUA__GH"))
    gh = " ".join(a for a in assoc if a.startswith("CWUA__GH"))
    return plain + (" " + gh if gh else "")


ALL, SIGNED, FLT = ("float", "int", "uint", "half"), ("float", "int", "half"), ("float", "half")
for op, types, arity in (("add", ALL, 2), ("sub", ALL, 2), ("div", ALL, 2), ("scale", ALL, 2), ("dot", ALL, 2),
                         ("min", ALL, 2), ("max", ALL, 2), ("clamp", ALL, 3), ("neg", SIGNED, 1),
                         ("abs", SIGNED, 1), ("length", FLT, 1), ("normalize", FLT, 1), ("lerp", FLT, 3),
                         ("cross", FLT, 2)):
    w(f"#define cwua_{op}(...) _Generic(CWUA__FIRST(__VA_ARGS__, 0), {gen(op, types)})(__VA_ARGS__)")
mats = ", ".join(f"cwua_float{n}x{n}: _Generic(CWUA__SECOND(__VA_ARGS__, 0, 0), cwua_float{n}: "
                 f"cwua_mul_float{n}x{n}_float{n}, default: cwua_mul_float{n}x{n})" for n in (2, 3, 4))
w(f"#define cwua_mul(...) _Generic(CWUA__FIRST(__VA_ARGS__, 0), {gen('mul', ALL)}, {mats})(__VA_ARGS__)")
w("#define cwua_transpose(m) _Generic((m), " +
  ", ".join(f"cwua_float{n}x{n}: cwua_transpose_float{n}x{n}" for n in (2, 3, 4)) + ")(m)")
w("#define CWUA__FIRST(a, ...) (a)")
w("#define CWUA__SECOND(a, b, ...) (b)")
w("\n#endif /* CWUA_VEC_H */")
print("\n".join(out))
