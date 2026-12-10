#!/usr/bin/env python3
"""Generates include/cwua/graphics.h: texture and sampler types and their
device functions, derivatives, and the vertex attribute formats.

Like tools/gen-vec.py, each device function is a declaration carrying a
"cwua_intrinsic:<wgsl>" annotation for the device pass, and a static inline
host version (textures cannot be read on the host: those return zero) so
that device-only bodies still compile into the host program.
Run: tools/gen-graphics.py > include/cwua/graphics.h
"""

out = []
w = out.append

# ------------------------------------------------------------------ textures
# Sampled kinds: C suffix -> (WGSL texture type stem, coordinate dimension,
# arrayed, cube, multisampled).
SAMPLED = {
    "texture1d": ("texture_1d", 1, False, False, False),
    "texture2d": ("texture_2d", 2, False, False, False),
    "texture2d_array": ("texture_2d_array", 2, True, False, False),
    "texture3d": ("texture_3d", 3, False, False, False),
    "texture_cube": ("texture_cube", 3, False, True, False),
    "texture_cube_array": ("texture_cube_array", 3, True, True, False),
    "texture2d_ms": ("texture_multisampled_2d", 2, False, False, True),
}
DEPTH = {
    "depth_texture2d": ("texture_depth_2d", 2, False, False, False),
    "depth_texture2d_array": ("texture_depth_2d_array", 2, True, False, False),
    "depth_texture_cube": ("texture_depth_cube", 3, False, True, False),
    "depth_texture_cube_array": ("texture_depth_cube_array", 3, True, True, False),
    "depth_texture2d_ms": ("texture_depth_multisampled_2d", 2, False, False, True),
}
STORAGE = {
    "storage_texture1d": ("texture_storage_1d", 1, False),
    "storage_texture2d": ("texture_storage_2d", 2, False),
    "storage_texture2d_array": ("texture_storage_2d_array", 2, True),
    "storage_texture3d": ("texture_storage_3d", 3, False),
}
# Channel prefix -> (WGSL scalar, C scalar, C vector stem)
CHAN = {"": ("f32", "float", "float"), "i": ("i32", "int", "int"), "u": ("u32", "unsigned", "uint")}


def fvec(n):
    return "float" if n == 1 else f"cwua_float{n}"


def ivec(n):
    return "int" if n == 1 else f"cwua_int{n}"


def uvec(n):
    return "unsigned" if n == 1 else f"cwua_uint{n}"


fns = []  # (ret, name, [(type, name)], wgsl)


def fn(ret, name, params, wgsl):
    fns.append((ret, name, params, wgsl))


def sampled_fns(pfx, kind, info):
    stem, dim, arr, cube, ms = info
    T = f"cwua_{pfx}{kind}"
    s, cs, vs = CHAN[pfx]
    ret4 = f"cwua_{vs}4"
    fc = [("float" if dim == 1 else f"cwua_float{dim}", "coords")]
    ic = [("int" if dim == 1 else f"cwua_int{dim}", "coords")]
    lay = [("int", "layer")] if arr else []
    la = ", $3" if arr else ""
    n = 3 + (1 if arr else 0)  # index of the argument after coords[, layer]
    if not ms:
        if pfx == "":  # filtering is only possible on float textures
            fn(ret4, f"{T}_sample", [(T, "t"), ("cwua_sampler", "s")] + fc + lay, f"textureSample($0, $1, $2{la})")
            if dim > 1:
                fn(ret4, f"{T}_sample_bias", [(T, "t"), ("cwua_sampler", "s")] + fc + lay + [("float", "bias")],
                   f"textureSampleBias($0, $1, $2{la}, ${n})")
                fn(ret4, f"{T}_sample_grad",
                   [(T, "t"), ("cwua_sampler", "s")] + fc + lay + [(fc[0][0], "ddx"), (fc[0][0], "ddy")],
                   f"textureSampleGrad($0, $1, $2{la}, ${n}, ${n + 1})")
                fn(ret4, f"{T}_sample_level", [(T, "t"), ("cwua_sampler", "s")] + fc + lay + [("float", "level")],
                   f"textureSampleLevel($0, $1, $2{la}, ${n})")
        if dim == 2 or cube:
            fn(ret4, f"{T}_gather", [(T, "t"), ("cwua_sampler", "s")] + fc + lay + [("int", "component")],
               f"textureGather(${n}, $0, $1, $2{la})")
        if not cube:
            fn(ret4, f"{T}_load", [(T, "t")] + ic + lay + [("int", "level")],
               f"textureLoad($0, $1{', $2' if arr else ''}, ${2 + (1 if arr else 0)})")
        dimret = uvec(1 if dim == 1 else (3 if dim == 3 and not cube else 2))
        fn(dimret, f"{T}_dimensions", [(T, "t")], "textureDimensions($0)")
        if True:
            fn(dimret, f"{T}_dimensions_level", [(T, "t"), ("int", "level")], "textureDimensions($0, $1)")
        fn("unsigned", f"{T}_num_levels", [(T, "t")], "textureNumLevels($0)")
        if arr:
            fn("unsigned", f"{T}_num_layers", [(T, "t")], "textureNumLayers($0)")
    else:
        fn(ret4, f"{T}_load", [(T, "t")] + ic + [("int", "sample")], "textureLoad($0, $1, $2)")
        fn("cwua_uint2", f"{T}_dimensions", [(T, "t")], "textureDimensions($0)")
        fn("unsigned", f"{T}_num_samples", [(T, "t")], "textureNumSamples($0)")


def depth_fns(kind, info):
    stem, dim, arr, cube, ms = info
    T = f"cwua_{kind}"
    fc = [(f"cwua_float{dim}", "coords")]
    ic = [(f"cwua_int{dim}", "coords")]
    lay = [("int", "layer")] if arr else []
    la = ", $3" if arr else ""
    n = 3 + (1 if arr else 0)
    if not ms:
        fn("float", f"{T}_sample", [(T, "t"), ("cwua_sampler", "s")] + fc + lay, f"textureSample($0, $1, $2{la})")
        fn("float", f"{T}_sample_level", [(T, "t"), ("cwua_sampler", "s")] + fc + lay + [("int", "level")],
           f"textureSampleLevel($0, $1, $2{la}, ${n})")
        fn("float", f"{T}_sample_compare", [(T, "t"), ("cwua_sampler_comparison", "s")] + fc + lay + [("float", "ref")],
           f"textureSampleCompare($0, $1, $2{la}, ${n})")
        fn("float", f"{T}_sample_compare_level",
           [(T, "t"), ("cwua_sampler_comparison", "s")] + fc + lay + [("float", "ref")],
           f"textureSampleCompareLevel($0, $1, $2{la}, ${n})")
        fn("cwua_float4", f"{T}_gather", [(T, "t"), ("cwua_sampler", "s")] + fc + lay, f"textureGather($0, $1, $2{la})")
        fn("cwua_float4", f"{T}_gather_compare", [(T, "t"), ("cwua_sampler_comparison", "s")] + fc + lay + [("float", "ref")],
           f"textureGatherCompare($0, $1, $2{la}, ${n})")
        if not cube:
            fn("float", f"{T}_load", [(T, "t")] + ic + lay + [("int", "level")],
               f"textureLoad($0, $1{', $2' if arr else ''}, ${2 + (1 if arr else 0)})")
        fn("cwua_uint2", f"{T}_dimensions", [(T, "t")], "textureDimensions($0)")
        fn("cwua_uint2", f"{T}_dimensions_level", [(T, "t"), ("int", "level")], "textureDimensions($0, $1)")
        fn("unsigned", f"{T}_num_levels", [(T, "t")], "textureNumLevels($0)")
        if arr:
            fn("unsigned", f"{T}_num_layers", [(T, "t")], "textureNumLayers($0)")
    else:
        fn("float", f"{T}_load", [(T, "t")] + ic + [("int", "sample")], "textureLoad($0, $1, $2)")
        fn("cwua_uint2", f"{T}_dimensions", [(T, "t")], "textureDimensions($0)")
        fn("unsigned", f"{T}_num_samples", [(T, "t")], "textureNumSamples($0)")


def storage_fns(pfx, kind, info):
    stem, dim, arr = info
    T = f"cwua_{pfx}{kind}"
    s, cs, vs = CHAN[pfx]
    ret4 = f"cwua_{vs}4"
    ic = [("int" if dim == 1 else f"cwua_int{dim}", "coords")]
    lay = [("int", "layer")] if arr else []
    fn(ret4, f"{T}_load", [(T, "t")] + ic + lay, f"textureLoad($0, $1{', $2' if arr else ''})")
    fn("void", f"{T}_store", [(T, "t")] + ic + lay + [(ret4, "value")],
       f"textureStore($0, $1{', $2, $3' if arr else ', $2'})")
    fn(uvec(dim), f"{T}_dimensions", [(T, "t")], "textureDimensions($0)")
    if arr:
        fn("unsigned", f"{T}_num_layers", [(T, "t")], "textureNumLayers($0)")


for pfx in ["", "i", "u"]:
    for k, i in SAMPLED.items():
        sampled_fns(pfx, k, i)
for k, i in DEPTH.items():
    depth_fns(k, i)
for pfx in ["", "i", "u"]:
    for k, i in STORAGE.items():
        storage_fns(pfx, k, i)

# ------------------------------------------------------------------ derivatives
for op, wg in [("dpdx", "dpdx"), ("dpdy", "dpdy"), ("fwidth", "fwidth"), ("dpdx_coarse", "dpdxCoarse"),
               ("dpdy_coarse", "dpdyCoarse"), ("fwidth_coarse", "fwidthCoarse"), ("dpdx_fine", "dpdxFine"),
               ("dpdy_fine", "dpdyFine"), ("fwidth_fine", "fwidthFine")]:
    for t in ["float", "float2", "float3", "float4"]:
        ct = "float" if t == "float" else f"cwua_{t}"
        fn(ct, f"cwua_{t}_{op}", [(ct, "v")], f"{wg}($0)")

# ------------------------------------------------------------------ packed formats
# Wrappers usable anywhere (buffers, attribute records), read with _unpack.
WRAP = [
    # name, words, unpack wgsl, pack wgsl, float vector size
    ("unorm8x4", 1, "unpack4x8unorm($0)", "pack4x8unorm($0)", 4),
    ("snorm8x4", 1, "unpack4x8snorm($0)", "pack4x8snorm($0)", 4),
    ("unorm16x2", 1, "unpack2x16unorm($0)", "pack2x16unorm($0)", 2),
    ("snorm16x2", 1, "unpack2x16snorm($0)", "pack2x16snorm($0)", 2),
    ("unorm16x4", 2, "vec4<f32>(unpack2x16unorm($0.x), unpack2x16unorm($0.y))",
     "vec2<u32>(pack2x16unorm($0.xy), pack2x16unorm($0.zw))", 4),
    ("snorm16x4", 2, "vec4<f32>(unpack2x16snorm($0.x), unpack2x16snorm($0.y))",
     "vec2<u32>(pack2x16snorm($0.xy), pack2x16snorm($0.zw))", 4),
    ("unorm10_10_10_2", 1,
     "(vec4<f32>(vec4<u32>($0 & 1023u, ($0 >> 10u) & 1023u, ($0 >> 20u) & 1023u, $0 >> 30u)) / "
     "vec4<f32>(1023.0f, 1023.0f, 1023.0f, 3.0f))",
     "dot(vec4<u32>(round(clamp($0, vec4<f32>(0.0f), vec4<f32>(1.0f)) * vec4<f32>(1023.0f, 1023.0f, 1023.0f, 3.0f))),"
     " vec4<u32>(1u, 1024u, 1048576u, 1073741824u))", 4),
]

# Every WebGPU vertex format, for cwua_vertex_field(fmt): device read type,
# host storage type (definition or existing type), host size, host align.
VFMT = []


def vf(name, read, store, size, align):
    VFMT.append((name, read, store, size, align))


for sgn, sc, cv in [("uint", "unsigned char", "uint"), ("sint", "signed char", "int")]:
    vf(f"{sgn}8", "unsigned" if sgn == "uint" else "int", sc, 1, 1)
    vf(f"{sgn}8x2", f"cwua_{cv}2", f"{sc} v[2]", 2, 2)
    vf(f"{sgn}8x4", f"cwua_{cv}4", f"{sc} v[4]", 4, 4)
for sgn, sc in [("unorm", "unsigned char"), ("snorm", "signed char")]:
    vf(f"{sgn}8", "float", sc, 1, 1)
    vf(f"{sgn}8x2", "cwua_float2", f"{sc} v[2]", 2, 2)
    vf(f"{sgn}8x4", "cwua_float4", f"{sc} v[4]", 4, 4)
for sgn, sc, cv in [("uint", "unsigned short", "uint"), ("sint", "short", "int")]:
    vf(f"{sgn}16", "unsigned" if sgn == "uint" else "int", sc, 2, 2)
    vf(f"{sgn}16x2", f"cwua_{cv}2", f"{sc} v[2]", 4, 4)
    vf(f"{sgn}16x4", f"cwua_{cv}4", f"{sc} v[4]", 8, 4)
for sgn, sc in [("unorm", "unsigned short"), ("snorm", "short")]:
    vf(f"{sgn}16", "float", sc, 2, 2)
    vf(f"{sgn}16x2", "cwua_float2", f"{sc} v[2]", 4, 4)
    vf(f"{sgn}16x4", "cwua_float4", f"{sc} v[4]", 8, 4)
vf("float16", "float", "cwua_half", 2, 2)
vf("float16x2", "cwua_float2", "cwua_half v[2]", 4, 4)
vf("float16x4", "cwua_float4", "cwua_half v[4]", 8, 4)
for sgn, sc, cv in [("float32", "float", "float"), ("uint32", "unsigned", "uint"), ("sint32", "int", "int")]:
    vf(sgn, sc, sc, 4, 4)
    for n in (2, 3, 4):
        vf(f"{sgn}x{n}", f"cwua_{cv}{n}", f"{sc} v[{n}]", 4 * n, 4)
vf("unorm10_10_10_2", "cwua_float4", "unsigned", 4, 4)
vf("unorm8x4_bgra", "cwua_float4", "unsigned char v[4]", 4, 4)
vf("snorm10_10_10_2", "cwua_float4", "unsigned", 4, 4)

# ------------------------------------------------------------------ output
w("""/*
 * cwua/graphics.h - textures, samplers, derivatives and vertex formats.
 * Generated by tools/gen-graphics.py; do not edit. Included by <cwua.h>.
 *
 * Texture and sampler handles
 *   Device code reads textures through handle parameters of kernels and
 *   shaders (and of device functions they call). Handles cannot be stored,
 *   copied into variables or have their address taken. On the host every
 *   texture type is a cwua_texture and every sampler type a cwua_sampler, so
 *   any CWUA texture can be passed where a shader takes one; the runtime
 *   checks that it fits.
 *
 *   cwua_texture1d, cwua_texture2d, cwua_texture2d_array, cwua_texture3d,
 *   cwua_texture_cube, cwua_texture_cube_array, cwua_texture2d_ms
 *       float textures (WGSL texture_*<f32>); cwua_itexture2d etc. are int
 *       textures and cwua_utexture2d etc. unsigned ones (load only)
 *   cwua_depth_texture2d, _2d_array, _cube, _cube_array, _2d_ms
 *       depth textures
 *   cwua_storage_texture1d, _2d, _2d_array, _3d (and cwua_istorage_...,
 *   cwua_ustorage_...)
 *       storage textures. The parameter names its texel format:
 *         __texture_format__(rgba8unorm) cwua_storage_texture2d out
 *       Read or write access is inferred from the use (_load, _store).
 *   cwua_sampler, cwua_sampler_comparison
 *
 * Functions are cwua_<texture type>_<op>, with WGSL's semantics:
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
 * Derivatives (fragment shaders): cwua_dpdx(v), cwua_dpdy(v), cwua_fwidth(v)
 * and their _coarse and _fine variants, for float and cwua_float2/3/4; also
 * as cwua_<type>_<op>. cwua_discard() ends the fragment invocation without
 * writing.
 *
 * Vertex formats
 *   A field of a vertex attribute record (see cwua.h) has the vertex format
 *   of its type: float, int, unsigned and their vectors (32-bit), cwua_half2/4
 *   (float16x2/x4), matrices (one attribute per column), and the 32-bit
 *   packed types (uint32). Other formats come two ways:
 *
 *   cwua_vertex_field(unorm8x4) color;
 *       4 bytes (the storage type cwua_vertex_unorm8x4, a struct holding
 *       unsigned char v[4]), read in the shader with
 *       cwua_vertex_unpack(v->color): a cwua_float4 converted by the GPU.
 *       Every WebGPU vertex format is available. A struct with such fields
 *       can only be used as a vertex attribute record in device code.
 *   cwua_unorm8x4 color;   (also snorm8x4, unorm16x2/x4, snorm16x2/x4,
 *                           unorm10_10_10_2)
 *       a packed value usable anywhere, buffers included, converted with
 *       cwua_unorm8x4_unpack(p) and cwua_unorm8x4_pack(v) (WGSL's
 *       unpack4x8unorm and friends on the device, the same math on the host).
 */
#ifndef CWUA_GRAPHICS_H
#define CWUA_GRAPHICS_H

/* ------------------------------------------------------------- handles */
typedef struct cwua__texture *cwua_texture; /* a texture (host handle) */
typedef struct cwua__sampler *cwua_sampler; /* a sampler (host handle) */
typedef cwua_sampler cwua_sampler_comparison;
""")
kinds = []
for pfx in ["", "i", "u"]:
    kinds += [f"cwua_{pfx}{k}" for k in SAMPLED]
kinds += [f"cwua_{k}" for k in DEPTH]
for pfx in ["", "i", "u"]:
    kinds += [f"cwua_{pfx}{k}" for k in STORAGE]
for i in range(0, len(kinds), 4):
    w("typedef cwua_texture " + ", ".join(kinds[i:i + 4]) + ";")

w("""
/* ------------------------------------------------------------- texture functions */""")


def zero(t):
    if t == "void":
        return ""
    if t in ("float", "int", "unsigned"):
        return "0"
    return f"{t} r = {{0}}; return r;"


def emit_fns(lst):
    w("#ifdef __CWUA_DEVICE__")
    for ret, name, params, wgsl in lst:
        ps = ", ".join(f"{t} {n}" for t, n in params)
        w(f'CWUA__INTRINSIC("{wgsl}") {ret} {name}({ps});')
    w("#else")
    for ret, name, params, wgsl in lst:
        ps = ", ".join(f"{t} {n}" for t, n in params)
        z = zero(ret)
        if ret == "void":
            body = "{}"
        elif z == "0":
            body = "{ return 0; }"
        else:
            body = "{ " + z + " }"
        w(f"static inline {ret} {name}({ps}) {body}")
    w("#endif")


emit_fns(fns)

w("""
#define CWUA__DERIV(op, v) _Generic((v), float: cwua_float_##op, cwua_float2: cwua_float2_##op, \\
                                    cwua_float3: cwua_float3_##op, cwua_float4: cwua_float4_##op)(v)""")
for op in ["dpdx", "dpdy", "fwidth", "dpdx_coarse", "dpdy_coarse", "fwidth_coarse", "dpdx_fine", "dpdy_fine",
           "fwidth_fine"]:
    w(f"#define cwua_{op}(v) CWUA__DERIV({op}, v)")
w("""
#ifdef __CWUA_DEVICE__
CWUA__INTRINSIC("discard") void cwua_discard(void);
#else
static inline void cwua_discard(void) {}
#endif

/* ------------------------------------------------------------- packed formats */""")
for name, words, unp, pk, n in WRAP:
    T = f"cwua_{name}"
    V = f"cwua_float{n}"
    if words == 1:
        w(f"typedef struct {T} {{ unsigned bits; }} {T};")
    else:
        w(f"typedef struct {T} {{ _Alignas(8) unsigned bits[2]; }} {T};")
w("#ifdef __CWUA_DEVICE__")
for name, words, unp, pk, n in WRAP:
    T = f"cwua_{name}"
    V = f"cwua_float{n}"
    w(f'CWUA__INTRINSIC("{unp}") {V} {T}_unpack({T} p);')
    w(f'CWUA__INTRINSIC("{pk}") {T} {T}_pack({V} v);')
w("#else")
w("""static inline float cwua__clampf(float x, float lo, float hi) { return x < lo ? lo : x > hi ? hi : x; }
/* WGSL pack rounding: floor(0.5 + x) after scaling. */
static inline unsigned cwua__packn(float x, float lo, float scale, unsigned mask) {
  float y = cwua__clampf(x, lo, 1.0f) * scale;
  return (unsigned)(int)floorf(0.5f + y) & mask;
}
static inline float cwua__unpacks(unsigned bits, unsigned width, float scale) {
  int v = (int)(bits << (32 - width)) >> (32 - width);
  float f = (float)v / scale;
  return f < -1.0f ? -1.0f : f;
}""")
for name, words, unp, pk, n in WRAP:
    T = f"cwua_{name}"
    V = f"cwua_float{n}"
    if name in ("unorm8x4", "snorm8x4"):
        s = name.startswith("s")
        comps = []
        for i, c in enumerate("xyzw"):
            comps.append(f"cwua__unpacks(p.bits >> {8 * i}, 8, 127.0f)" if s else f"(float)((p.bits >> {8 * i}) & 0xffu) / 255.0f")
        w(f"static inline {V} {T}_unpack({T} p) {{ {V} r = {{{', '.join(comps)}}}; return r; }}")
        lo, sc = ("-1.0f", "127.0f") if s else ("0.0f", "255.0f")
        parts = " | ".join(f"(cwua__packn(v.{c}, {lo}, {sc}, 0xffu) << {8 * i})" for i, c in enumerate("xyzw"))
        w(f"static inline {T} {T}_pack({V} v) {{ {T} r = {{{parts}}}; return r; }}")
    elif name in ("unorm16x2", "snorm16x2"):
        s = name.startswith("s")
        comps = [f"cwua__unpacks(p.bits >> {16 * i}, 16, 32767.0f)" if s else f"(float)((p.bits >> {16 * i}) & 0xffffu) / 65535.0f"
                 for i in range(2)]
        w(f"static inline {V} {T}_unpack({T} p) {{ {V} r = {{{', '.join(comps)}}}; return r; }}")
        lo, sc = ("-1.0f", "32767.0f") if s else ("0.0f", "65535.0f")
        parts = " | ".join(f"(cwua__packn(v.{c}, {lo}, {sc}, 0xffffu) << {16 * i})" for i, c in enumerate("xy"))
        w(f"static inline {T} {T}_pack({V} v) {{ {T} r = {{{parts}}}; return r; }}")
    elif name in ("unorm16x4", "snorm16x4"):
        s = name.startswith("s")
        comps = []
        for i in range(4):
            word, sh = i // 2, 16 * (i % 2)
            comps.append(f"cwua__unpacks(p.bits[{word}] >> {sh}, 16, 32767.0f)" if s
                         else f"(float)((p.bits[{word}] >> {sh}) & 0xffffu) / 65535.0f")
        w(f"static inline {V} {T}_unpack({T} p) {{ {V} r = {{{', '.join(comps)}}}; return r; }}")
        lo, sc = ("-1.0f", "32767.0f") if s else ("0.0f", "65535.0f")
        p0 = f"(cwua__packn(v.x, {lo}, {sc}, 0xffffu) | (cwua__packn(v.y, {lo}, {sc}, 0xffffu) << 16))"
        p1 = f"(cwua__packn(v.z, {lo}, {sc}, 0xffffu) | (cwua__packn(v.w, {lo}, {sc}, 0xffffu) << 16))"
        w(f"static inline {T} {T}_pack({V} v) {{ {T} r = {{{{{p0}, {p1}}}}}; return r; }}")
    else:  # unorm10_10_10_2
        w(f"static inline {V} {T}_unpack({T} p) {{ {V} r = {{(float)(p.bits & 1023u) / 1023.0f, "
          f"(float)((p.bits >> 10) & 1023u) / 1023.0f, (float)((p.bits >> 20) & 1023u) / 1023.0f, "
          f"(float)(p.bits >> 30) / 3.0f}}; return r; }}")
        w(f"static inline {T} {T}_pack({V} v) {{ {T} r = {{cwua__packn(v.x, 0.0f, 1023.0f, 1023u) | "
          f"(cwua__packn(v.y, 0.0f, 1023.0f, 1023u) << 10) | (cwua__packn(v.z, 0.0f, 1023.0f, 1023u) << 20) | "
          f"(cwua__packn(v.w, 0.0f, 3.0f, 3u) << 30)}}; return r; }}")
w("#endif")

w("""
/* ------------------------------------------------------------- vertex fields */
/* Storage types of the vertex formats, for cwua_vertex_field(fmt): each a
 * struct holding v (an array for vector formats), laid out as the format. */""")
for name, read, store, size, align in VFMT:
    if "[" in store:
        w(f"typedef struct cwua_vertex_{name} {{ _Alignas({align}) {store}; }} cwua_vertex_{name};")
    else:
        w(f"typedef struct cwua_vertex_{name} {{ {store} v; }} cwua_vertex_{name};")
w("""#ifdef __CWUA_DEVICE__
#  define cwua_vertex_field(fmt) __attribute__((cwua_vertex_format(#fmt))) cwua_vertex_##fmt
#else
#  define cwua_vertex_field(fmt) cwua_vertex_##fmt
#endif
/* cwua_vertex_unpack(r.field): the value of a cwua_vertex_field member,
 * converted as the GPU converts the format (in a shader, the attribute). */
#ifdef __CWUA_DEVICE__""")
for name, read, store, size, align in VFMT:
    w(f'CWUA__INTRINSIC("$0") {read} cwua_vertex_{name}_unpack(cwua_vertex_{name} x);')
w("#else")


def conv(name, e):
    """C expression converting storage element e to the read scalar."""
    if name.startswith("unorm8"):
        return f"(float){e} / 255.0f"
    if name.startswith("snorm8"):
        return f"cwua__clampf((float){e} / 127.0f, -1.0f, 1.0f)"
    if name.startswith("unorm16"):
        return f"(float){e} / 65535.0f"
    if name.startswith("snorm16"):
        return f"cwua__clampf((float){e} / 32767.0f, -1.0f, 1.0f)"
    if name.startswith("float16"):
        return f"cwua_half_to_float({e})"
    if name.startswith("uint"):
        return f"(unsigned){e}"
    if name.startswith("sint"):
        return f"(int){e}"
    return e


for name, read, store, size, align in VFMT:
    T = f"cwua_vertex_{name}"
    if name == "unorm10_10_10_2":
        w(f"static inline {read} {T}_unpack({T} x) {{ {read} r = {{(float)(x.v & 1023u) / 1023.0f, "
          f"(float)((x.v >> 10) & 1023u) / 1023.0f, (float)((x.v >> 20) & 1023u) / 1023.0f, "
          f"(float)(x.v >> 30) / 3.0f}}; return r; }}")
        continue
    if name == "snorm10_10_10_2":
        w(f"static inline {read} {T}_unpack({T} x) {{ {read} r = {{cwua__clampf((float)((int)(x.v << 22) >> 22) / 511.0f, -1.0f, 1.0f), "
          f"cwua__clampf((float)((int)(x.v << 12) >> 22) / 511.0f, -1.0f, 1.0f), "
          f"cwua__clampf((float)((int)(x.v << 2) >> 22) / 511.0f, -1.0f, 1.0f), "
          f"cwua__clampf((float)((int)x.v >> 30), -1.0f, 1.0f)}}; return r; }}")
        continue
    if name == "unorm8x4_bgra":
        w(f"static inline {read} {T}_unpack({T} x) {{ {read} r = {{x.v[2] / 255.0f, x.v[1] / 255.0f, "
          f"x.v[0] / 255.0f, x.v[3] / 255.0f}}; return r; }}")
        continue
    if "[" not in store:
        w(f"static inline {read} {T}_unpack({T} x) {{ return {conv(name, 'x.v')}; }}")
        continue
    n = int(store[store.index("[") + 1])
    comps = ", ".join(conv(name, f"x.v[{i}]") for i in range(n))
    w(f"static inline {read} {T}_unpack({T} x) {{ {read} r = {{{comps}}}; return r; }}")
w("#endif")
w("#define cwua_vertex_unpack(x) _Generic((x), \\")
for i, (name, read, store, size, align) in enumerate(VFMT):
    sep = ")(x)" if i == len(VFMT) - 1 else ", \\"
    w(f"    cwua_vertex_{name}: cwua_vertex_{name}_unpack{sep}")
w("\n#endif /* CWUA_GRAPHICS_H */")
print("\n".join(out))
