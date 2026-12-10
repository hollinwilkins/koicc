#!/usr/bin/env python3
"""Generates include/cwua/vec.h: CWUA's vector, matrix and half types.

Each operation is written twice: as a static inline C function for the host
pass, and as a declaration carrying a "cw_intrinsic:<wgsl>" annotation for
the device pass, which emits the WGSL template ($0, $1, ... are the
arguments) instead of a call. Run: tools/gen-vec.py > include/cwua/vec.h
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
    fns.append(Fn(T, f"cw_{s}{n}_make", args, f"{wt(s, n)}(" + ", ".join(f"${i}" for i in range(n)) + ")",
                  ret("{c}")))
    fns.append(Fn(T, f"cw_{s}{n}_splat", f"{C} v", f"{wt(s, n)}($0)", ret("v")))
    for op, sym in (("add", "+"), ("sub", "-"), ("mul", "*"), ("div", "/")):
        fns.append(Fn(T, f"cw_{s}{n}_{op}", f"{T} a, {T} b", f"($0 {sym} $1)", ret("a.{c} " + sym + " b.{c}")))
    fns.append(Fn(T, f"cw_{s}{n}_scale", f"{T} a, {C} k", "($0 * $1)", ret("a.{c} * k")))
    if signed:
        fns.append(Fn(T, f"cw_{s}{n}_neg", f"{T} a", "(-$0)", ret("-a.{c}")))
    dot = " + ".join(f"a.{c} * b.{c}" for c in cs)
    fns.append(Fn(C, f"cw_{s}{n}_dot", f"{T} a, {T} b", "dot($0, $1)", f"{{ return {dot}; }}"))
    fns.append(Fn(T, f"cw_{s}{n}_min", f"{T} a, {T} b", "min($0, $1)", ret("a.{c} < b.{c} ? a.{c} : b.{c}")))
    fns.append(Fn(T, f"cw_{s}{n}_max", f"{T} a, {T} b", "max($0, $1)", ret("a.{c} > b.{c} ? a.{c} : b.{c}")))
    fns.append(Fn(T, f"cw_{s}{n}_clamp", f"{T} v, {T} lo, {T} hi", "clamp($0, $1, $2)",
                  ret("v.{c} < lo.{c} ? lo.{c} : v.{c} > hi.{c} ? hi.{c} : v.{c}")))
    if signed and not flt:
        fns.append(Fn(T, f"cw_{s}{n}_abs", f"{T} a", "abs($0)",
                      ret("(int)(a.{c} < 0 ? 0u - (unsigned)a.{c} : (unsigned)a.{c})")))
    if flt:
        fns.append(Fn(T, f"cw_{s}{n}_abs", f"{T} a", "abs($0)", ret("a.{c} < 0 ? -a.{c} : a.{c}")))
        sq = "sqrtf" if s == "float" else "(cw_half)sqrtf"
        fns.append(Fn(C, f"cw_{s}{n}_length", f"{T} a", "length($0)",
                      f"{{ return {sq}((float)({dot.replace('b.', 'a.')})); }}"))
        fns.append(Fn(T, f"cw_{s}{n}_normalize", f"{T} a", "normalize($0)",
                      f"{{ {C} l = cw_{s}{n}_length(a); {T} r = {cw('a.{c} / l')}; return r; }}"))
        one = "1.0f" if s == "float" else "(cw_half)1.0f"
        fns.append(Fn(T, f"cw_{s}{n}_lerp", f"{T} a, {T} b, {C} t", "mix($0, $1, $2)",
                      ret("a.{c} * (" + one + " - t) + b.{c} * t")))
        if n == 3:
            fns.append(Fn(T, f"cw_{s}3_cross", f"{T} a, {T} b", "cross($0, $1)",
                          f"{{ {T} r = {{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}}; "
                          f"return r; }}"))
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
    fns.append(Fn(V, f"cw_float{n}x{n}_mul_float{n}", f"{M} m, {V} v", "($0 * $1)",
                  f"{{ {V} r = {{{mv}}}; return r; }}"))
    fns.append(Fn(M, f"cw_float{n}x{n}_mul", f"{M} a, {M} b", "($0 * $1)",
                  f"{{ {M} r; " + " ".join(f"r.c[{k}] = cw_float{n}x{n}_mul_float{n}(a, b.c[{k}]);"
                                          for k in range(n)) + " return r; }"))
    tr = ", ".join("{" + ", ".join(f"m.c[{j}].{cs[i]}" for j in range(n)) + "}" for i in range(n))
    fns.append(Fn(M, f"cw_float{n}x{n}_transpose", f"{M} m", "transpose($0)",
                  f"{{ {M} r = {{{{{tr}}}}}; return r; }}"))
    return fns


def emit_fns(fns):
    w("#ifdef __CW_DEVICE__")
    for f in fns:
        tmpl = f.wgsl.replace("\\", "\\\\").replace('"', '\\"')
        w(f'CW__INTRINSIC("{tmpl}") {f.ret} {f.name}({f.params});')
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
    emit_fns(vec_fns("half", n))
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
