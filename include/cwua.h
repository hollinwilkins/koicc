/*
 * cwua.h - C/WebGPU Unified Architecture.
 *
 * Include this header in every C file that defines or launches GPU code.
 * The same header is read twice per file by cwuacc:
 *   - by the device pass (__CWUA_DEVICE__ defined), where the CWUA keywords
 *     are attributes understood by the CWUA Clang plugin, and
 *   - by the host pass (the user's own C compiler), where they are plain C.
 *
 * Function kinds:
 *   (no keyword)          host only
 *   __device__            device only (callable from GPU code)
 *   __host__ __device__   compiled for both
 *   __compute__           a kernel, launched from host code with cwua_launch
 *   __vertex__            a vertex shader   } drawn from host code with
 *   __fragment__          a fragment shader } cwua_draw (see "graphics")
 *
 * Variables:
 *   __workgroup__ T name;  memory shared by the invocations of one workgroup
 *                          (WGSL var<workgroup>), at file scope or inside a
 *                          device function. No initializer; it starts as zero.
 *   static const T name = ...;  a constant usable from device code
 *
 * Runtime calls that can fail return a cwua_result. The message for the most
 * recent failure on the calling thread is available from
 * cwua_get_error_string().
 */
#ifndef CWUA_H
#define CWUA_H

#include <stddef.h>
#include <stdint.h>
#include <webgpu/webgpu.h>
#include <cwua/vec.h>
#include <cwua/graphics.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------- keywords */
#ifdef __CWUA_DEVICE__
#  define __device__   __attribute__((cwua_device))
#  define __host__     __attribute__((cwua_host))
#  define __compute__  __attribute__((cwua_compute))
#  define cwua_workgroup_size(x, y, z) __attribute__((cwua_workgroup_size(x, y, z)))
#  define __workgroup__ static __attribute__((cwua_workgroup))
#  define __vertex__   __attribute__((cwua_vertex))
#  define __fragment__ __attribute__((cwua_fragment))
#  define __instance__ __attribute__((cwua_instance))
#  define __position__ __attribute__((cwua_position))
#  define __flat__     __attribute__((cwua_flat))
#  define __linear__   __attribute__((cwua_linear))
#  define __perspective__ __attribute__((cwua_perspective))
#  define __centroid__ __attribute__((cwua_centroid))
#  define __sample__   __attribute__((cwua_sample))
#  define __invariant__ __attribute__((cwua_invariant))
#  define __frag_depth__ __attribute__((cwua_frag_depth))
#  define __sample_mask__ __attribute__((cwua_sample_mask))
#  define __texture_format__(fmt) __attribute__((cwua_texture_format(#fmt)))
#else
/* Host pass: device-only bodies compile as ordinary (dead) host code. All
 * host/device misuse is diagnosed by the device pass, which sees the whole
 * translation unit. */
#  define __device__   __attribute__((unused))
#  define __host__
#  define __compute__  __attribute__((unused))
#  define cwua_workgroup_size(x, y, z)
#  define __workgroup__ static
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
#endif

/* ------------------------------------------------------------- sizes */
/* 32-bit size and pointer-difference types, the same on the host and the
 * device, so they can be used in shared structs, buffers and kernel
 * parameters. size_t and ptrdiff_t are 64-bit on most hosts, and WebGPU has
 * no 64-bit integers. The difference of two device pointers converts to
 * cwua_ptrdiff (cwua_ptrdiff n = end - p;). */
typedef int cwua_ptrdiff;
typedef unsigned cwua_size;

/* ------------------------------------------------------------- built-ins */
/* Read-only values describing the current GPU invocation. Using them in host
 * code is a compile error. On the host they are thread-local variables in the
 * runtime, so device-only bodies still link. */
#ifdef __CWUA_DEVICE__
#  define CWUA__BUILTIN extern const
#else
#  define CWUA__BUILTIN extern _Thread_local const
#endif
CWUA__BUILTIN cwua_uint3 __cwua_builtin_global_id;
CWUA__BUILTIN cwua_uint3 __cwua_builtin_local_id;
CWUA__BUILTIN cwua_uint3 __cwua_builtin_workgroup_id;
CWUA__BUILTIN cwua_uint3 __cwua_builtin_num_workgroups;
CWUA__BUILTIN unsigned __cwua_builtin_local_index;
#define cwua_global_id     __cwua_builtin_global_id      /* workgroup_id * size + local_id */
#define cwua_local_id      __cwua_builtin_local_id       /* position within the workgroup */
#define cwua_workgroup_id  __cwua_builtin_workgroup_id   /* position of the workgroup in the grid */
#define cwua_num_workgroups __cwua_builtin_num_workgroups /* the grid passed to cwua_launch */
#define cwua_local_index   __cwua_builtin_local_index    /* local_id flattened to one number */
/* Graphics built-ins: vertex shaders, and fragment shaders. */
CWUA__BUILTIN unsigned __cwua_builtin_vertex_index;
CWUA__BUILTIN unsigned __cwua_builtin_instance_index;
CWUA__BUILTIN cwua_float4 __cwua_builtin_frag_coord;
CWUA__BUILTIN _Bool __cwua_builtin_front_facing;
CWUA__BUILTIN unsigned __cwua_builtin_sample_index;
CWUA__BUILTIN unsigned __cwua_builtin_sample_mask;
#define cwua_vertex_index   __cwua_builtin_vertex_index   /* vertex: index of the vertex (the index value when indexed) */
#define cwua_instance_index __cwua_builtin_instance_index /* vertex: index of the instance */
#define cwua_frag_coord     __cwua_builtin_frag_coord     /* fragment: framebuffer position (x, y), depth, 1/w */
#define cwua_front_facing   __cwua_builtin_front_facing   /* fragment: the primitive faces the viewer */
#define cwua_sample_index   __cwua_builtin_sample_index   /* fragment: sample being shaded (per-sample shading) */
#define cwua_sample_mask    __cwua_builtin_sample_mask    /* fragment: coverage mask of the fragment */

/* ------------------------------------------------------------- barriers */
/* Device only. cwua_workgroup_barrier() waits until every invocation in the
 * workgroup has reached it, and makes their __workgroup__ writes visible.
 * cwua_storage_barrier() orders buffer accesses within the workgroup. Both
 * must be reached by all invocations of a workgroup (uniform control flow);
 * the compiler reports an error otherwise. */
#ifdef __CWUA_DEVICE__
__attribute__((cwua_device, annotate("cwua_intrinsic:workgroupBarrier()"))) void cwua_workgroup_barrier(void);
__attribute__((cwua_device, annotate("cwua_intrinsic:storageBarrier()"))) void cwua_storage_barrier(void);
#else
static inline void cwua_workgroup_barrier(void) {}
static inline void cwua_storage_barrier(void) {}
#endif

/* ------------------------------------------------------------- atomics */
/* Device code uses C11 atomics from <stdatomic.h> on _Atomic int, unsigned
 * (any operation) and _Atomic unsigned char/short (load and store only),
 * with memory_order_relaxed, through the atomic_*_explicit functions.
 * C11 has no atomic min and max; these are WGSL's atomicMin/atomicMax:
 *   cwua_atomic_fetch_min_explicit(obj, value, order)
 *   cwua_atomic_fetch_max_explicit(obj, value, order) */
#if defined(__clang__)
#  define cwua_atomic_fetch_min_explicit(p, v, o) __c11_atomic_fetch_min(p, v, o)
#  define cwua_atomic_fetch_max_explicit(p, v, o) __c11_atomic_fetch_max(p, v, o)
#else /* host code with GCC: a compare-exchange loop */
#  define CWUA__ATOMIC_MINMAX(p, v, o, cmp)                                                                   \
    __extension__({                                                                                           \
      __typeof__(p) cwua_p_ = (p);                                                                            \
      __typeof__(atomic_load_explicit(cwua_p_, memory_order_relaxed)) cwua_v_ = (v),                          \
                                                                       cwua_o_ = atomic_load_explicit(cwua_p_, \
                                                                                         memory_order_relaxed); \
      while (cwua_v_ cmp cwua_o_ &&                                                                           \
             !atomic_compare_exchange_weak_explicit(cwua_p_, &cwua_o_, cwua_v_, o, memory_order_relaxed)) {   \
      }                                                                                                       \
      cwua_o_;                                                                                                \
    })
#  define cwua_atomic_fetch_min_explicit(p, v, o) CWUA__ATOMIC_MINMAX(p, v, o, <)
#  define cwua_atomic_fetch_max_explicit(p, v, o) CWUA__ATOMIC_MINMAX(p, v, o, >)
#endif

/* ------------------------------------------------------------- results */
typedef enum cwua_result {
  CWUA_SUCCESS = 0,
  CWUA_NOT_READY,              /* cwua_event_query: work still pending */
  CWUA_ERROR_INVALID_VALUE,    /* bad argument (null, unknown pointer, misaligned, ...) */
  CWUA_ERROR_OUT_OF_MEMORY,    /* allocation failed */
  CWUA_ERROR_NO_CONTEXT,       /* no current context on this thread */
  CWUA_ERROR_NO_DEVICE,        /* no WebGPU adapter/device could be created */
  CWUA_ERROR_LIMIT_EXCEEDED,   /* a device limit was exceeded (buffers per kernel, binding size) */
  CWUA_ERROR_UNSUPPORTED,      /* the device lacks a feature the program needs */
  CWUA_ERROR_INVALID_KERNEL,   /* kernel WGSL failed to compile or link (a CWUA bug) */
  CWUA_ERROR_VALIDATION,       /* WebGPU reported a validation error */
  CWUA_ERROR_DEVICE_LOST,      /* the device was lost */
  CWUA_ERROR_INTERNAL          /* anything else */
} cwua_result;

/* Message describing the most recent failure on the calling thread ("" if none). */
const char *cwua_get_error_string(void);
/* Name of a result code, e.g. "CWUA_ERROR_INVALID_VALUE". */
const char *cwua_result_name(cwua_result r);

/* ------------------------------------------------------------- contexts */
typedef struct cwua_context cwua_context;

/* Creates an instance, adapter and device with the adapter's maximum buffer
 * limits, makes the new context current on this thread, and optionally
 * returns it. The CWUA_ADAPTER environment variable selects the adapter:
 * "high-performance" (default), "low-power" or "cpu" (software fallback). */
cwua_result cwua_init_default(cwua_context **out);
/* Wraps a device the program created itself. The context does not take
 * ownership of the device. */
cwua_result cwua_context_create(WGPUDevice device, cwua_context **out);
/* Makes ctx current on the calling thread (NULL clears it). */
void cwua_set_context(cwua_context *ctx);
cwua_context *cwua_get_context(void);
/* Waits for outstanding work and frees the context's resources. */
void cwua_context_destroy(cwua_context *ctx);
/* The context's WebGPU device, for interoperation with other WebGPU code. */
WGPUDevice cwua_context_get_device(cwua_context *ctx);

/* ------------------------------------------------------------- memory */
/* Device pointers can be offset and passed to kernels, but must never be
 * dereferenced on the host. */
cwua_result cwua_malloc(void **dptr, size_t size);
cwua_result cwua_free(void *dptr);
/* Copies n bytes. The direction (host to device, device to host, device to
 * device) is inferred from the pointers. Device-to-host copies block until
 * the data has arrived; host-to-device copies return once src has been read. */
cwua_result cwua_memcpy(void *dst, const void *src, size_t n);
cwua_result cwua_memset(void *dptr, int value, size_t n);

/* ------------------------------------------------------------- sync */
/* Blocks until all submitted GPU work has finished. Also reports errors from
 * earlier asynchronous work. */
cwua_result cwua_device_synchronize(void);

/* Events mark a point in the context's single queue of GPU work. WebGPU has
 * one queue per device, so there are no streams: an event completes when all
 * work submitted before it has finished. */
typedef struct cwua_event cwua_event;
/* Records an event after all work submitted so far (launches, copies). */
cwua_result cwua_event_record(cwua_event **out);
/* Like cwua_memcpy, but a device-to-host copy does not wait: dst is filled in
 * by the time *out completes (cwua_event_wait or cwua_event_query returns
 * CWUA_SUCCESS). dst must stay valid until then. Other directions behave as
 * in cwua_memcpy and return an event that completes with the copy. */
cwua_result cwua_memcpy_async(void *dst, const void *src, size_t n, cwua_event **out);
/* Blocks until the event completes; returns errors from the work before it. */
cwua_result cwua_event_wait(cwua_event *e);
/* CWUA_SUCCESS if complete, CWUA_NOT_READY if not, or an error. Never blocks.
 * On wasm, GPU results arrive through the JS event loop: an event only
 * becomes complete after control returns to it (between frames, or in
 * emscripten_sleep), so a loop that only polls never finishes. */
cwua_result cwua_event_query(cwua_event *e);
/* Frees the event. An incomplete event is waited for first. */
void cwua_event_destroy(cwua_event *e);

/* ------------------------------------------------------------- launch */
/* cwua_launch(kernel, groups, args...) launches `kernel` over `groups`
 * workgroups (a cwua_dim3) and returns a cwua_result without waiting for the
 * kernel to finish. Arguments are converted and type-checked exactly as in a
 * direct call to the kernel. */
void cwua__set_launch(cwua_dim3 groups);
cwua_result cwua__take_launch_result(void);
#define cwua_launch(kernel, groups, ...)                     \
  (__extension__({                                           \
    extern __typeof__(kernel) __cwua_stub_##kernel;          \
    cwua__set_launch(groups);                                \
    __cwua_stub_##kernel(__VA_ARGS__);                       \
    cwua__take_launch_result();                              \
  }))

/* ------------------------------------------------------------- graphics */
/*
 * Shaders. A __vertex__ function returns the vertex shader's output: a
 * cwua_float4 clip-space position, or a struct ("varyings") with one
 * cwua_float4 field marked __position__ and other fields that are
 * interpolated for the fragment shader:
 *
 *   typedef struct {
 *     cwua_float4 pos __position__;
 *     cwua_float2 uv;                 (perspective-correct by default)
 *     int id __flat__;                (integers are always flat)
 *   } Varyings;
 *
 * Field attributes: __flat__, __linear__, __perspective__ (interpolation),
 * __centroid__, __sample__ (sampling) and __invariant__ (position only).
 *
 * The first parameter of a __fragment__ function is its input: the vertex
 * shader's return type. In it, the __position__ field holds the fragment's
 * framebuffer position (cwua_frag_coord). The fragment shader returns a
 * cwua_float4 (or int/unsigned vector) for color target 0, a struct with one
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
 * cwua/graphics.h), laid out as on the host. Storage-buffer "vertex
 * pulling" (const Vertex *verts; verts[cwua_vertex_index]) works too.
 *
 * Render passes draw into textures. cwua_render_pass_begin starts one from
 * CWUA textures or any WGPUTextureView (with its format), and
 * cwua_render_pass_wrap draws into a render pass encoder the program began
 * itself. Draws are recorded and submitted at cwua_render_pass_end, without
 * waiting; read results back with cwua_memcpy_from_texture.
 *
 *   cwua_draw(pass, vs, fs, config, (vertex shader args), (fragment shader args))
 *
 * draws with `config` (a const cwua_draw_config *, usually written
 * cwua_draw_config(.vertex_count = 3, ...)). Each argument group is
 * converted and type-checked against its shader's parameters, as in
 * cwua_launch; the fragment shader's group leaves out its first (input)
 * parameter, which must have the vertex shader's return type. Pipelines are
 * created on first use of each combination of shaders, pass formats, state
 * in the config and pointer aliasing, and cached; cwua_draw_prepare takes
 * the same arguments and only creates the pipeline. cwua_draw_depth_only
 * draws without a fragment shader.
 *
 * WebGPU tracks resource use per render pass: a buffer written by a fragment
 * shader cannot be read as a vertex buffer, index buffer or read-only
 * storage in the same pass.
 */
typedef struct cwua_render_pass cwua_render_pass;

/* A color target: a CWUA texture (texture != NULL: its mip level 0 and
 * first layer, or a view made with cwua_texture_view), or any texture view
 * with its format and sample count. load_op defaults to clear (to
 * clear_value), store_op to store. depth_slice selects the slice of a 3D
 * texture. */
typedef struct cwua_color_attachment {
  cwua_texture texture;
  WGPUTextureView view;
  WGPUTextureFormat format;   /* with view */
  uint32_t sample_count;      /* with view; 0 means 1 */
  cwua_texture resolve_texture; /* multisample resolve target, or */
  WGPUTextureView resolve_view;
  WGPULoadOp load_op;
  WGPUStoreOp store_op;
  WGPUColor clear_value;
  uint32_t depth_slice;
} cwua_color_attachment;

/* The depth/stencil target. Load ops default to clear, store ops to store,
 * for the aspects the format has. */
typedef struct cwua_depth_stencil_attachment {
  cwua_texture texture;
  WGPUTextureView view;
  WGPUTextureFormat format;
  uint32_t sample_count;
  WGPULoadOp depth_load_op;
  WGPUStoreOp depth_store_op;
  float depth_clear_value;    /* the usual value for a less-than test is 1.0f */
  int depth_read_only;
  WGPULoadOp stencil_load_op;
  WGPUStoreOp stencil_store_op;
  uint32_t stencil_clear_value;
  int stencil_read_only;
} cwua_depth_stencil_attachment;

#define CWUA_MAX_COLOR_ATTACHMENTS 8
typedef struct cwua_render_pass_desc {
  cwua_color_attachment color[CWUA_MAX_COLOR_ATTACHMENTS]; /* used up to the first empty one */
  const cwua_depth_stencil_attachment *depth_stencil;     /* or NULL */
  WGPUQuerySet occlusion_query_set;
  const WGPUPassTimestampWrites *timestamp_writes;
  const char *label;
} cwua_render_pass_desc;

/* Begins a render pass on the current context. */
cwua_result cwua_render_pass_begin(const cwua_render_pass_desc *desc, cwua_render_pass **out);
/* Records draws into `encoder`, a pass the program began (and ends) itself.
 * desc gives the attachments' formats and sample counts; its views, load and
 * store operations are not used. */
cwua_result cwua_render_pass_wrap(WGPURenderPassEncoder encoder, const cwua_render_pass_desc *desc,
                                  cwua_render_pass **out);
/* Ends the pass and submits it without waiting (begun passes), and frees
 * `pass`. As with launches, WebGPU validation errors in the pass's commands
 * are reported by the next synchronizing call; cwua_draw itself reports
 * argument errors and pipelines that cannot be created. */
cwua_result cwua_render_pass_end(cwua_render_pass *pass);
/* The pass's encoder, for mixing in the program's own WebGPU commands. */
WGPURenderPassEncoder cwua_render_pass_get_encoder(cwua_render_pass *pass);
/* Dynamic state, kept by later draws in the pass. */
void cwua_render_pass_set_viewport(cwua_render_pass *pass, float x, float y, float width, float height,
                                   float min_depth, float max_depth);
void cwua_render_pass_set_scissor(cwua_render_pass *pass, uint32_t x, uint32_t y, uint32_t width, uint32_t height);
void cwua_render_pass_set_blend_constant(cwua_render_pass *pass, WGPUColor color);
void cwua_render_pass_set_stencil_reference(cwua_render_pass *pass, uint32_t reference);

/* Per-color-target state. blend NULL means no blending (cwua_blend_alpha,
 * cwua_blend_additive and cwua_blend_premultiplied are presets); write_mask
 * 0 means all channels (CWUA_COLOR_WRITE_NONE writes none). */
#define CWUA_COLOR_WRITE_NONE 0x100u
typedef struct cwua_color_target {
  const WGPUBlendState *blend;
  WGPUColorWriteMask write_mask;
} cwua_color_target;
extern const WGPUBlendState cwua_blend_alpha, cwua_blend_additive, cwua_blend_premultiplied;

/* What to draw and the pipeline state. Zero-initialized fields take WebGPU's
 * defaults (triangle list, counter-clockwise front faces, no culling, depth
 * compare "always" with writes off, no stencil test, all samples).
 * Formats and sample counts come from the render pass.
 *
 *   vertex_count, instance_count (0 means 1), first_vertex, first_instance
 *   indices: a device pointer to index_count indices of index_format (uint32
 *     by default) makes the draw indexed; base_vertex is added to each
 *   indirect: a device pointer to WebGPU's indirect draw arguments (indexed
 *     if indices is set, which then only supplies the buffer and format)
 *   primitive, depth_stencil, multisample: WebGPU's pipeline state (the
 *     depth_stencil format and multisample count come from the pass; zero
 *     stencil read and write masks and a zero multisample mask mean all
 *     bits; an undefined depth compare means "always")
 *   targets[i]: color target i; `blend` applies to the targets without their
 *     own that can blend. Targets the fragment shader has no output for are
 *     not written.
 */
typedef struct cwua_draw_config {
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
  cwua_color_target targets[CWUA_MAX_COLOR_ATTACHMENTS];
} cwua_draw_config;
#define cwua_draw_config(...) (&(const cwua_draw_config){__VA_ARGS__})

void cwua__draw_begin(cwua_render_pass *pass, const cwua_draw_config *config, int mode);
cwua_result cwua__draw_end(void);
#define CWUA__UNPAREN(...) __VA_ARGS__
#define CWUA__FSCALL(f, in, args) CWUA__FSCALL2(f, in, CWUA__UNPAREN args)
#define CWUA__FSCALL2(f, in, ...) f(in __VA_OPT__(,) __VA_ARGS__)
#define CWUA__DRAW(mode, pass, vs, fs, config, vargs, fargs)       \
  (__extension__({                                                 \
    extern __typeof__(vs) __cwua_stub_##vs;                        \
    extern __typeof__(fs) __cwua_stub_##fs;                        \
    static __typeof__(vs vargs) cwua_vout_;                        \
    cwua__draw_begin((pass), (config), (mode));                    \
    __cwua_stub_##vs vargs;                                        \
    CWUA__FSCALL(__cwua_stub_##fs, cwua_vout_, fargs);             \
    cwua__draw_end();                                              \
  }))
#define cwua_draw(pass, vs, fs, config, vargs, fargs) CWUA__DRAW(0, pass, vs, fs, config, vargs, fargs)
#define cwua_draw_prepare(pass, vs, fs, config, vargs, fargs) CWUA__DRAW(1, pass, vs, fs, config, vargs, fargs)
#define cwua_draw_depth_only(pass, vs, config, vargs)               \
  (__extension__({                                                 \
    extern __typeof__(vs) __cwua_stub_##vs;                        \
    cwua__draw_begin((pass), (config), 2);                         \
    __cwua_stub_##vs vargs;                                        \
    cwua__draw_end();                                              \
  }))

/* Textures. Zero fields take defaults: dimension 2D, depth_or_layers,
 * mip_levels and sample_count 1, and usage TextureBinding | CopySrc |
 * CopyDst, plus RenderAttachment and StorageBinding where the format allows
 * them. Any WebGPU texture format can be used; formats that need an adapter
 * feature (compressed formats, for example) fail with
 * CWUA_ERROR_UNSUPPORTED where the device lacks it. */
typedef struct cwua_texture_desc {
  WGPUTextureDimension dimension;
  uint32_t width, height, depth_or_layers;
  uint32_t mip_levels, sample_count;
  WGPUTextureFormat format;
  WGPUTextureUsage usage;
  const WGPUTextureFormat *view_formats;
  size_t view_format_count;
  const char *label;
} cwua_texture_desc;
cwua_result cwua_texture_create(const cwua_texture_desc *desc, cwua_texture *out);
/* A CWUA texture for a texture the program created; not owned. */
cwua_result cwua_texture_wrap(WGPUTexture texture, cwua_texture *out);
/* A texture restricted to some mip levels and layers of `t` (and optionally
 * viewed in another compatible format), usable wherever a texture is: as a
 * shader argument, a render target or a copy source or destination. It
 * shares t's storage and must be destroyed before t. Zero counts mean "the
 * rest". */
typedef struct cwua_texture_view_desc {
  uint32_t base_mip_level, mip_level_count;
  uint32_t base_array_layer, array_layer_count;
  WGPUTextureFormat format;
} cwua_texture_view_desc;
cwua_result cwua_texture_view(cwua_texture t, const cwua_texture_view_desc *desc, cwua_texture *out);
cwua_result cwua_texture_destroy(cwua_texture t);
WGPUTexture cwua_texture_get_texture(cwua_texture t);
WGPUTextureFormat cwua_texture_get_format(cwua_texture t);

/* Copies between a texture region and memory (host or device, inferred
 * from the pointer, as in cwua_memcpy). The region is a mip level of the
 * texture (relative to a view's first level and layer) and a box; zero
 * width, height or depth mean "to the edge". Rows are bytes_per_row apart
 * (0: tightly packed, in blocks for compressed formats) and images
 * rows_per_image rows apart (0: tightly packed). For device memory WebGPU
 * requires bytes_per_row to be a multiple of 256. Reads into host memory
 * block, like cwua_memcpy. Depth/stencil formats copy the aspect given
 * (all, depth only or stencil only). */
typedef struct cwua_texture_region {
  uint32_t mip_level;
  uint32_t x, y, z;
  uint32_t width, height, depth;
  WGPUTextureAspect aspect;
} cwua_texture_region;
cwua_result cwua_memcpy_to_texture(cwua_texture dst, const cwua_texture_region *region, const void *src,
                                   size_t bytes_per_row, size_t rows_per_image);
cwua_result cwua_memcpy_from_texture(void *dst, cwua_texture src, const cwua_texture_region *region,
                                     size_t bytes_per_row, size_t rows_per_image);

/* Samplers. desc may be NULL (nearest filtering, clamp to edge); a zero
 * lodMaxClamp means 32 and a zero maxAnisotropy means 1. A sampler with a
 * compare function is a comparison sampler. */
cwua_result cwua_sampler_create(const WGPUSamplerDescriptor *desc, cwua_sampler *out);
cwua_result cwua_sampler_destroy(cwua_sampler s);

/* Waits for the next frame. On the web it waits for the browser's next
 * animation frame (requestAnimationFrame), so that a render loop can be a
 * plain loop in main under JSPI; it also lets queued WebGPU callbacks run.
 * Natively it returns at once: presenting to a window already paces frames. */
cwua_result cwua_wait_frame(void);

#ifdef __cplusplus
}
#endif

/* <cwua/math.h>: the cwua_safe_ functions, and the implementations of the
 * <math.h> functions that have no WGSL built-in. Included for host and device
 * code alike, so both see the same declarations. */
#include <cwua/math.h>
#endif /* CWUA_H */
