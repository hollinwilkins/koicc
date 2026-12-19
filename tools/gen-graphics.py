#!/usr/bin/env python3
"""Generates the graphics region of koi.h: texture and sampler types and their
device functions, derivatives, and the vertex attribute formats.

Like tools/gen-vec.py, each device function is a declaration carrying a
"koi_intrinsic:<wgsl>" annotation for the device pass, and a static inline
host version (textures cannot be read on the host: those return zero) so
that device-only bodies still compile into the host program.
Run: tools/gen-graphics.py (rewrites the region of koi.h in place)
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
CHAN = {"": ("f32", "float", "f32"), "i": ("i32", "int", "i32"), "u": ("u32", "unsigned", "u32")}


def fvec(n):
    return "float" if n == 1 else f"koi_f32_{n}"


def ivec(n):
    return "int" if n == 1 else f"koi_i32_{n}"


def uvec(n):
    return "unsigned" if n == 1 else f"koi_u32_{n}"


fns = []  # (ret, name, [(type, name)], wgsl)


def fn(ret, name, params, wgsl):
    fns.append((ret, name, params, wgsl))


def sampled_fns(pfx, kind, info):
    stem, dim, arr, cube, ms = info
    T = f"koi_{pfx}{kind}"
    s, cs, vs = CHAN[pfx]
    ret4 = f"koi_{vs}_4"
    fc = [("float" if dim == 1 else f"koi_f32_{dim}", "coords")]
    ic = [("int" if dim == 1 else f"koi_i32_{dim}", "coords")]
    lay = [("int", "layer")] if arr else []
    la = ", $3" if arr else ""
    n = 3 + (1 if arr else 0)  # index of the argument after coords[, layer]
    if not ms:
        if pfx == "":  # filtering is only possible on float textures
            fn(ret4, f"{T}_sample", [(T, "t"), ("koi_sampler", "s")] + fc + lay, f"textureSample($0, $1, $2{la})")
            if dim > 1:
                fn(ret4, f"{T}_sample_bias", [(T, "t"), ("koi_sampler", "s")] + fc + lay + [("float", "bias")],
                   f"textureSampleBias($0, $1, $2{la}, ${n})")
                fn(ret4, f"{T}_sample_grad",
                   [(T, "t"), ("koi_sampler", "s")] + fc + lay + [(fc[0][0], "ddx"), (fc[0][0], "ddy")],
                   f"textureSampleGrad($0, $1, $2{la}, ${n}, ${n + 1})")
                fn(ret4, f"{T}_sample_level", [(T, "t"), ("koi_sampler", "s")] + fc + lay + [("float", "level")],
                   f"textureSampleLevel($0, $1, $2{la}, ${n})")
        if dim == 2 or cube:
            fn(ret4, f"{T}_gather", [(T, "t"), ("koi_sampler", "s")] + fc + lay + [("int", "component")],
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
        fn("koi_u32_2", f"{T}_dimensions", [(T, "t")], "textureDimensions($0)")
        fn("unsigned", f"{T}_num_samples", [(T, "t")], "textureNumSamples($0)")


def depth_fns(kind, info):
    stem, dim, arr, cube, ms = info
    T = f"koi_{kind}"
    fc = [(f"koi_f32_{dim}", "coords")]
    ic = [(f"koi_i32_{dim}", "coords")]
    lay = [("int", "layer")] if arr else []
    la = ", $3" if arr else ""
    n = 3 + (1 if arr else 0)
    if not ms:
        fn("float", f"{T}_sample", [(T, "t"), ("koi_sampler", "s")] + fc + lay, f"textureSample($0, $1, $2{la})")
        fn("float", f"{T}_sample_level", [(T, "t"), ("koi_sampler", "s")] + fc + lay + [("int", "level")],
           f"textureSampleLevel($0, $1, $2{la}, ${n})")
        fn("float", f"{T}_sample_compare", [(T, "t"), ("koi_sampler_comparison", "s")] + fc + lay + [("float", "ref")],
           f"textureSampleCompare($0, $1, $2{la}, ${n})")
        fn("float", f"{T}_sample_compare_level",
           [(T, "t"), ("koi_sampler_comparison", "s")] + fc + lay + [("float", "ref")],
           f"textureSampleCompareLevel($0, $1, $2{la}, ${n})")
        fn("koi_f32_4", f"{T}_gather", [(T, "t"), ("koi_sampler", "s")] + fc + lay, f"textureGather($0, $1, $2{la})")
        fn("koi_f32_4", f"{T}_gather_compare", [(T, "t"), ("koi_sampler_comparison", "s")] + fc + lay + [("float", "ref")],
           f"textureGatherCompare($0, $1, $2{la}, ${n})")
        if not cube:
            fn("float", f"{T}_load", [(T, "t")] + ic + lay + [("int", "level")],
               f"textureLoad($0, $1{', $2' if arr else ''}, ${2 + (1 if arr else 0)})")
        fn("koi_u32_2", f"{T}_dimensions", [(T, "t")], "textureDimensions($0)")
        fn("koi_u32_2", f"{T}_dimensions_level", [(T, "t"), ("int", "level")], "textureDimensions($0, $1)")
        fn("unsigned", f"{T}_num_levels", [(T, "t")], "textureNumLevels($0)")
        if arr:
            fn("unsigned", f"{T}_num_layers", [(T, "t")], "textureNumLayers($0)")
    else:
        fn("float", f"{T}_load", [(T, "t")] + ic + [("int", "sample")], "textureLoad($0, $1, $2)")
        fn("koi_u32_2", f"{T}_dimensions", [(T, "t")], "textureDimensions($0)")
        fn("unsigned", f"{T}_num_samples", [(T, "t")], "textureNumSamples($0)")


def storage_fns(pfx, kind, info):
    stem, dim, arr = info
    T = f"koi_{pfx}{kind}"
    s, cs, vs = CHAN[pfx]
    ret4 = f"koi_{vs}_4"
    ic = [("int" if dim == 1 else f"koi_i32_{dim}", "coords")]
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
    for t in ["f32", "f32_2", "f32_3", "f32_4"]:
        ct = "float" if t == "f32" else f"koi_{t}"
        fn(ct, f"koi_{t}_{op}", [(ct, "v")], f"{wg}($0)")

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
    # (float16x2/x4 _pack in device code: koi.h's "half packing")
    ("float16x2", 1, "unpack2x16float($0)", None, 2),
    ("float16x4", 2, "vec4<f32>(unpack2x16float($0.x), unpack2x16float($0.y))", None, 4),
    ("unorm10_10_10_2", 1,
     "(vec4<f32>(vec4<u32>($0 & 1023u, ($0 >> 10u) & 1023u, ($0 >> 20u) & 1023u, $0 >> 30u)) / "
     "vec4<f32>(1023.0f, 1023.0f, 1023.0f, 3.0f))",
     "dot(vec4<u32>(round(clamp($0, vec4<f32>(0.0f), vec4<f32>(1.0f)) * vec4<f32>(1023.0f, 1023.0f, 1023.0f, 3.0f))),"
     " vec4<u32>(1u, 1024u, 1048576u, 1073741824u))", 4),
]

# Every WebGPU vertex format, for koi_vertex_field(fmt): device read type,
# host storage type (definition or existing type), host size, host align.
VFMT = []


def vf(name, read, store, size, align):
    VFMT.append((name, read, store, size, align))


for sgn, sc, cv in [("uint", "unsigned char", "u32"), ("sint", "signed char", "i32")]:
    vf(f"{sgn}8", "unsigned" if sgn == "uint" else "int", sc, 1, 1)
    vf(f"{sgn}8x2", f"koi_{cv}_2", f"{sc} v[2]", 2, 2)
    vf(f"{sgn}8x4", f"koi_{cv}_4", f"{sc} v[4]", 4, 4)
for sgn, sc in [("unorm", "unsigned char"), ("snorm", "signed char")]:
    vf(f"{sgn}8", "float", sc, 1, 1)
    vf(f"{sgn}8x2", "koi_f32_2", f"{sc} v[2]", 2, 2)
    vf(f"{sgn}8x4", "koi_f32_4", f"{sc} v[4]", 4, 4)
for sgn, sc, cv in [("uint", "unsigned short", "u32"), ("sint", "short", "i32")]:
    vf(f"{sgn}16", "unsigned" if sgn == "uint" else "int", sc, 2, 2)
    vf(f"{sgn}16x2", f"koi_{cv}_2", f"{sc} v[2]", 4, 4)
    vf(f"{sgn}16x4", f"koi_{cv}_4", f"{sc} v[4]", 8, 4)
for sgn, sc in [("unorm", "unsigned short"), ("snorm", "short")]:
    vf(f"{sgn}16", "float", sc, 2, 2)
    vf(f"{sgn}16x2", "koi_f32_2", f"{sc} v[2]", 4, 4)
    vf(f"{sgn}16x4", "koi_f32_4", f"{sc} v[4]", 8, 4)
vf("float16", "float", "koi_f16", 2, 2)
vf("float16x2", "koi_f32_2", "koi_f16 v[2]", 4, 4)
vf("float16x4", "koi_f32_4", "koi_f16 v[4]", 8, 4)
for sgn, sc, cv in [("float32", "float", "f32"), ("uint32", "unsigned", "u32"), ("sint32", "int", "i32")]:
    vf(sgn, sc, sc, 4, 4)
    for n in (2, 3, 4):
        vf(f"{sgn}x{n}", f"koi_{cv}_{n}", f"{sc} v[{n}]", 4 * n, 4)
vf("unorm10_10_10_2", "koi_f32_4", "unsigned", 4, 4)
vf("unorm8x4_bgra", "koi_f32_4", "unsigned char v[4]", 4, 4)
vf("snorm10_10_10_2", "koi_f32_4", "unsigned", 4, 4)

# ------------------------------------------------------------------ output
w("""/*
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
 *                           float16x2/x4, unorm10_10_10_2)
 *       a packed value usable anywhere, buffers included, converted with
 *       koi_unorm8x4_unpack(p) and koi_unorm8x4_pack(v) (WGSL's
 *       unpack4x8unorm and friends on the device, the same math on the host).
 *       koi_float16x2/x4 hold IEEE halves, x in the low 16 bits (WGSL's
 *       pack2x16float): packing rounds to nearest even, keeps infinities and
 *       NaN, and gives a signed zero below the smallest subnormal and a
 *       signed infinity above 65504; subnormals convert both ways. The
 *       device gives the host's bits: unpacking is WGSL's unpack2x16float
 *       (exact); packing is Metal's half2 conversion on Metal and integer
 *       code elsewhere, since GPUs round pack2x16float as they like.
 */
/* ------------------------------------------------------------- handles */
/* Generic textures and samplers are Koi objects (koi_texture_create,
 * koi_sampler_create); the parameter types are their handles. */
typedef struct koi_texture koi_texture;
typedef struct koi__sampler *koi_sampler, *koi_sampler_nonfiltering, *koi_sampler_comparison;
/* The host versions of the texture functions take any backend's handle
 * (the generic ones, WebGPU's, or the Vulkan API's VkImageView and
 * VkSampler), so that code for every backend compiles for the host. On the
 * host they read and write koi_textures (see "textures on the host" below);
 * other handles read as zero. WebGPU's handles are named by their structs
 * (webgpu.h's WGPUTextureView and WGPUSampler), so this needs no WebGPU
 * headers. */
#ifndef __KOI_DEVICE__
typedef union { koi_texture *k; struct WGPUTextureViewImpl *w; struct VkImageView_T *v; struct koim__texture *m; struct koigles20__texture *g; } koi__texture_arg __attribute__((transparent_union));
typedef union { struct koi__sampler *k; struct WGPUSamplerImpl *w; struct VkSampler_T *v; struct koim__sampler *m; struct koigles20__sampler *g; } koi__sampler_arg __attribute__((transparent_union));
#endif
""")
kinds = []
for pfx in ["", "i", "u"]:
    kinds += [f"koi_{pfx}{k}" for k in SAMPLED]
kinds += [f"koi_{k}" for k in DEPTH]
for pfx in ["", "i", "u"]:
    kinds += [f"koi_{pfx}{k}" for k in STORAGE]
for i in range(0, len(kinds), 4):
    w("typedef koi_texture " + ", ".join("*" + k for k in kinds[i:i + 4]) + ";")
w("""/* The same types in the WebGPU API's namespace, for __koiw_ code: raw
 * WebGPU handles (WGPUSampler and WGPUTextureView). */
typedef struct WGPUSamplerImpl *koiw_sampler, *koiw_sampler_nonfiltering, *koiw_sampler_comparison;
""")
wkinds = ["koiw_" + k[4:] for k in kinds]
for i in range(0, len(wkinds), 4):
    w("typedef struct WGPUTextureViewImpl " + ", ".join("*" + k for k in wkinds[i:i + 4]) + ";")

w("""
/* ------------------------------------------------------------- texture functions */""")


def zero(t):
    if t == "void":
        return ""
    if t in ("float", "int", "unsigned"):
        return "0"
    return f"{t} r = {{0}}; return r;"


def host_type(t):
    if t in kinds:
        return "koi__texture_arg"
    if t.startswith("koi_sampler"):
        return "koi__sampler_arg"
    return t


def emit_fns(lst):
    w("#ifdef __KOI_DEVICE__")
    for ret, name, params, wgsl in lst:
        ps = ", ".join(f"{t} {n}" for t, n in params)
        w(f'KOI__INTRINSIC("{wgsl}") {ret} {name}({ps});')
    w("#else")
    w("""/* (The host's texture functions are below, after koi_texture: "textures on
 * the host". Derivatives are zero on the host.) */""")
    for ret, name, params, wgsl in lst:
        if any(t in kinds for t, n in params):
            continue
        ps = ", ".join(f"{host_type(t)} {n}" for t, n in params)
        z = zero(ret)
        unused = "".join(f"(void){n}; " for t, n in params)  # host stubs: quiet under -Wextra
        if ret == "void":
            body = "{ " + unused + "}"
        elif z == "0":
            body = "{ " + unused + "return 0; }"
        else:
            body = "{ " + unused + z + " }"
        w(f"static inline {ret} {name}({ps}) {body}")
    w("#endif")


emit_fns(fns)

w("""
#define KOI__DERIV(op, v) _Generic((v), float: koi_f32_##op, koi_f32_2: koi_f32_2_##op, \\
                                    koi_f32_3: koi_f32_3_##op, koi_f32_4: koi_f32_4_##op)(v)""")
for op in ["dpdx", "dpdy", "fwidth", "dpdx_coarse", "dpdy_coarse", "fwidth_coarse", "dpdx_fine", "dpdy_fine",
           "fwidth_fine"]:
    w(f"#define koi_{op}(v) KOI__DERIV({op}, v)")
w("""
#ifdef __KOI_DEVICE__
KOI__INTRINSIC("discard") void koi_discard(void);
#else
static inline void koi_discard(void) {}
#endif

/* ------------------------------------------------------------- packed formats */""")
for name, words, unp, pk, n in WRAP:
    T = f"koi_{name}"
    V = f"koi_f32_{n}"
    if words == 1:
        w(f"typedef struct {T} {{ unsigned bits; }} {T};")
    else:
        w(f"typedef struct {T} {{ _Alignas(8) unsigned bits[2]; }} {T};")
w("#ifdef __KOI_DEVICE__")
for name, words, unp, pk, n in WRAP:
    T = f"koi_{name}"
    V = f"koi_f32_{n}"
    w(f'KOI__INTRINSIC("{unp}") {V} {T}_unpack({T} p);')
    if name.startswith("float16"):
        continue  # the device pack is below, under "half packing"
    w(f'KOI__INTRINSIC("{pk}") {T} {T}_pack({V} v);')
w("#else")
w("""static inline float koi__clampf(float x, float lo, float hi) { return x < lo ? lo : x > hi ? hi : x; }
/* WGSL pack rounding: floor(0.5 + x) after scaling. */
static inline unsigned koi__packn(float x, float lo, float scale, unsigned mask) {
  float y = koi__clampf(x, lo, 1.0f) * scale;
  return (unsigned)(int)floorf(0.5f + y) & mask;
}
static inline float koi__unpacks(unsigned bits, unsigned width, float scale) {
  int v = (int)(bits << (32 - width)) >> (32 - width);
  float f = (float)v / scale;
  return f < -1.0f ? -1.0f : f;
}""")
for name, words, unp, pk, n in WRAP:
    T = f"koi_{name}"
    V = f"koi_f32_{n}"
    if name in ("unorm8x4", "snorm8x4"):
        s = name.startswith("s")
        comps = []
        for i, c in enumerate("xyzw"):
            comps.append(f"koi__unpacks(p.bits >> {8 * i}, 8, 127.0f)" if s else f"(float)((p.bits >> {8 * i}) & 0xffu) / 255.0f")
        w(f"static inline {V} {T}_unpack({T} p) {{ {V} r = {{{', '.join(comps)}}}; return r; }}")
        lo, sc = ("-1.0f", "127.0f") if s else ("0.0f", "255.0f")
        parts = " | ".join(f"(koi__packn(v.{c}, {lo}, {sc}, 0xffu) << {8 * i})" for i, c in enumerate("xyzw"))
        w(f"static inline {T} {T}_pack({V} v) {{ {T} r = {{{parts}}}; return r; }}")
    elif name in ("unorm16x2", "snorm16x2"):
        s = name.startswith("s")
        comps = [f"koi__unpacks(p.bits >> {16 * i}, 16, 32767.0f)" if s else f"(float)((p.bits >> {16 * i}) & 0xffffu) / 65535.0f"
                 for i in range(2)]
        w(f"static inline {V} {T}_unpack({T} p) {{ {V} r = {{{', '.join(comps)}}}; return r; }}")
        lo, sc = ("-1.0f", "32767.0f") if s else ("0.0f", "65535.0f")
        parts = " | ".join(f"(koi__packn(v.{c}, {lo}, {sc}, 0xffffu) << {16 * i})" for i, c in enumerate("xy"))
        w(f"static inline {T} {T}_pack({V} v) {{ {T} r = {{{parts}}}; return r; }}")
    elif name in ("unorm16x4", "snorm16x4"):
        s = name.startswith("s")
        comps = []
        for i in range(4):
            word, sh = i // 2, 16 * (i % 2)
            comps.append(f"koi__unpacks(p.bits[{word}] >> {sh}, 16, 32767.0f)" if s
                         else f"(float)((p.bits[{word}] >> {sh}) & 0xffffu) / 65535.0f")
        w(f"static inline {V} {T}_unpack({T} p) {{ {V} r = {{{', '.join(comps)}}}; return r; }}")
        lo, sc = ("-1.0f", "32767.0f") if s else ("0.0f", "65535.0f")
        p0 = f"(koi__packn(v.x, {lo}, {sc}, 0xffffu) | (koi__packn(v.y, {lo}, {sc}, 0xffffu) << 16))"
        p1 = f"(koi__packn(v.z, {lo}, {sc}, 0xffffu) | (koi__packn(v.w, {lo}, {sc}, 0xffffu) << 16))"
        w(f"static inline {T} {T}_pack({V} v) {{ {T} r = {{{{{p0}, {p1}}}}}; return r; }}")
    elif name == "float16x2":
        w(f"static inline {V} {T}_unpack({T} p) {{ {V} r = {{koi__f16_bits_to_f32(p.bits & 0xffffu), "
          f"koi__f16_bits_to_f32(p.bits >> 16)}}; return r; }}")
        w(f"static inline {T} {T}_pack({V} v) {{ {T} r = {{koi__f16_bits_from_f32(v.x) | "
          f"(koi__f16_bits_from_f32(v.y) << 16)}}; return r; }}")
    elif name == "float16x4":
        w(f"static inline {V} {T}_unpack({T} p) {{ {V} r = {{koi__f16_bits_to_f32(p.bits[0] & 0xffffu), "
          f"koi__f16_bits_to_f32(p.bits[0] >> 16), koi__f16_bits_to_f32(p.bits[1] & 0xffffu), "
          f"koi__f16_bits_to_f32(p.bits[1] >> 16)}}; return r; }}")
        w(f"static inline {T} {T}_pack({V} v) {{ {T} r = {{{{koi__f16_bits_from_f32(v.x) | (koi__f16_bits_from_f32(v.y) << 16), "
          f"koi__f16_bits_from_f32(v.z) | (koi__f16_bits_from_f32(v.w) << 16)}}}}; return r; }}")
    else:  # unorm10_10_10_2
        w(f"static inline {V} {T}_unpack({T} p) {{ {V} r = {{(float)(p.bits & 1023u) / 1023.0f, "
          f"(float)((p.bits >> 10) & 1023u) / 1023.0f, (float)((p.bits >> 20) & 1023u) / 1023.0f, "
          f"(float)(p.bits >> 30) / 3.0f}}; return r; }}")
        w(f"static inline {T} {T}_pack({V} v) {{ {T} r = {{koi__packn(v.x, 0.0f, 1023.0f, 1023u) | "
          f"(koi__packn(v.y, 0.0f, 1023.0f, 1023u) << 10) | (koi__packn(v.z, 0.0f, 1023.0f, 1023u) << 20) | "
          f"(koi__packn(v.w, 0.0f, 3.0f, 3u) << 30)}}; return r; }}")
w("#endif")

w("""
/* ------------------------------------------------------------- vertex fields */
/* Storage types of the vertex formats, for koi_vertex_field(fmt): each a
 * struct holding v (an array for vector formats), laid out as the format. */""")
for name, read, store, size, align in VFMT:
    if "[" in store:
        w(f"typedef struct koi_vertex_{name} {{ _Alignas({align}) {store}; }} koi_vertex_{name};")
    else:
        w(f"typedef struct koi_vertex_{name} {{ {store} v; }} koi_vertex_{name};")
w("""#ifdef __KOI_DEVICE__
#  define koi_vertex_field(fmt) __attribute__((koi_vertex_format(#fmt))) koi_vertex_##fmt
#else
#  define koi_vertex_field(fmt) koi_vertex_##fmt
#endif
/* koi_vertex_unpack(r.field): the value of a koi_vertex_field member,
 * converted as the GPU converts the format (in a shader, the attribute). */
#ifdef __KOI_DEVICE__""")
for name, read, store, size, align in VFMT:
    w(f'KOI__INTRINSIC("$0") {read} koi_vertex_{name}_unpack(koi_vertex_{name} x);')
w("#else")


def conv(name, e):
    """C expression converting storage element e to the read scalar."""
    if name.startswith("unorm8"):
        return f"(float){e} / 255.0f"
    if name.startswith("snorm8"):
        return f"koi__clampf((float){e} / 127.0f, -1.0f, 1.0f)"
    if name.startswith("unorm16"):
        return f"(float){e} / 65535.0f"
    if name.startswith("snorm16"):
        return f"koi__clampf((float){e} / 32767.0f, -1.0f, 1.0f)"
    if name.startswith("float16"):
        return f"koi_f16_to_f32({e})"
    if name.startswith("uint"):
        return f"(unsigned){e}"
    if name.startswith("sint"):
        return f"(int){e}"
    return e


for name, read, store, size, align in VFMT:
    T = f"koi_vertex_{name}"
    if name == "unorm10_10_10_2":
        w(f"static inline {read} {T}_unpack({T} x) {{ {read} r = {{(float)(x.v & 1023u) / 1023.0f, "
          f"(float)((x.v >> 10) & 1023u) / 1023.0f, (float)((x.v >> 20) & 1023u) / 1023.0f, "
          f"(float)(x.v >> 30) / 3.0f}}; return r; }}")
        continue
    if name == "snorm10_10_10_2":
        w(f"static inline {read} {T}_unpack({T} x) {{ {read} r = {{koi__clampf((float)((int)(x.v << 22) >> 22) / 511.0f, -1.0f, 1.0f), "
          f"koi__clampf((float)((int)(x.v << 12) >> 22) / 511.0f, -1.0f, 1.0f), "
          f"koi__clampf((float)((int)(x.v << 2) >> 22) / 511.0f, -1.0f, 1.0f), "
          f"koi__clampf((float)((int)x.v >> 30), -1.0f, 1.0f)}}; return r; }}")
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
w("#define koi_vertex_unpack(x) _Generic((x), \\")
for i, (name, read, store, size, align) in enumerate(VFMT):
    sep = ")(x)" if i == len(VFMT) - 1 else ", \\"
    w(f"    koi_vertex_{name}: koi_vertex_{name}_unpack{sep}")
from region import write_region
write_region("graphics", "\n".join(out))
