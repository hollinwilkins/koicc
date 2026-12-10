/*
 * cwua.h - C/WebGPU Unified Architecture.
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
 */
#ifndef CW_H
#define CW_H

#include <stddef.h>
#include <stdint.h>
#include <webgpu/webgpu.h>
#include <cwua/vec.h>
#include <cwua/graphics.h>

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
#else
#  define CW__BUILTIN extern _Thread_local const
#endif
CW__BUILTIN cw_uint3 __cw_builtin_global_id;
CW__BUILTIN cw_uint3 __cw_builtin_local_id;
CW__BUILTIN cw_uint3 __cw_builtin_workgroup_id;
CW__BUILTIN cw_uint3 __cw_builtin_num_workgroups;
CW__BUILTIN unsigned __cw_builtin_local_index;
#define cw_global_id     __cw_builtin_global_id      /* workgroup_id * size + local_id */
#define cw_local_id      __cw_builtin_local_id       /* position within the workgroup */
#define cw_workgroup_id  __cw_builtin_workgroup_id   /* position of the workgroup in the grid */
#define cw_num_workgroups __cw_builtin_num_workgroups /* the grid passed to cw_launch */
#define cw_local_index   __cw_builtin_local_index    /* local_id flattened to one number */
/* Graphics built-ins: vertex shaders, and fragment shaders. */
CW__BUILTIN unsigned __cw_builtin_vertex_index;
CW__BUILTIN unsigned __cw_builtin_instance_index;
CW__BUILTIN cw_float4 __cw_builtin_frag_coord;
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
/* Device code can call printf and assert (from <stdio.h> and <assert.h>)
 * in kernels, device functions and fragment shaders (not vertex shaders:
 * WebGPU vertex shaders cannot write to memory).
 *
 * printf's format must be a string literal. It is checked at compile time
 * and stays on the host; the device writes only an id and the values to a
 * buffer, which the host prints at the next synchronizing call
 * (cw_device_synchronize, a device-to-host cw_memcpy, cw_event_wait), in
 * the order the records were written. Conversions: %d %i %u %x %X %o %c with
 * int-sized or smaller values (h and hh allowed), %f %e %g %a and their
 * capitals with float or cw_half values, %p with arena pointers (printing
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
 *                      struct tag), a device function without pointer
 *                      parameters, or an explicitly bound parameter
 *                      (below). $$ is a literal $. Write struct fields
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
 *   cw_binding(group, binding)  before a kernel or shader parameter: binds
 *                      it at that WGSL group and binding instead of the
 *                      runtime's choice, for example to share bind groups
 *                      with the program's own pipelines. In WGSL the
 *                      parameter is $name:
 *                        T *p (or const T *)  var<storage, read_write> (read)
 *                                             array<T>, bound from p to the
 *                                             end of its allocation; p must be
 *                                             aligned to the device's
 *                                             minStorageBufferOffsetAlignment
 *                                             (256 bytes; allocations are)
 *                        T x (by value)       var<uniform> T
 *                        a texture or sampler its own WGSL type
 *                      Kernels may mix bound and unbound parameters: unbound
 *                      buffers and values use group 0 and unbound textures and
 *                      samplers group 1, so bound ones must use other groups.
 *                      A shader binds all its parameters or none; the vertex
 *                      and fragment shaders drawn together must use different
 *                      groups, and a fragment shader using printf reserves
 *                      binding 127 of group 2 (a kernel: of group 0).
 *                      Arena parameters cannot be bound explicitly.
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
 * 32-bit words, so stores of single bytes, 16-bit values, a lone cw_half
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
/* Frees everything allocated so far (ordered after earlier launches). */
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
 * cw_float4 clip-space position, or a struct ("varyings") with one
 * cw_float4 field marked __position__ and other fields that are
 * interpolated for the fragment shader:
 *
 *   typedef struct {
 *     cw_float4 pos __position__;
 *     cw_float2 uv;                 (perspective-correct by default)
 *     int id __flat__;                (integers are always flat)
 *   } Varyings;
 *
 * Field attributes: __flat__, __linear__, __perspective__ (interpolation),
 * __centroid__, __sample__ (sampling) and __invariant__ (position only).
 *
 * The first parameter of a __fragment__ function is its input: the vertex
 * shader's return type. In it, the __position__ field holds the fragment's
 * framebuffer position (cw_frag_coord). The fragment shader returns a
 * cw_float4 (or int/unsigned vector) for color target 0, a struct with one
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
 * pulling" (const Vertex *verts; verts[cw_vertex_index]) works too.
 *
 * Render passes draw into textures. cw_render_pass_begin starts one from
 * CWUA textures or any WGPUTextureView (with its format), and
 * cw_render_pass_wrap draws into a render pass encoder the program began
 * itself. Draws are recorded and submitted at cw_render_pass_end, without
 * waiting; read results back with cw_memcpy_from_texture.
 *
 *   cw_draw(pass, vs, fs, config, (vertex shader args), (fragment shader args))
 *
 * draws with `config` (a const cw_draw_config *, usually written
 * cw_draw_config(.vertex_count = 3, ...)). Each argument group is
 * converted and type-checked against its shader's parameters, as in
 * cw_launch; the fragment shader's group leaves out its first (input)
 * parameter, which must have the vertex shader's return type. Pipelines are
 * created on first use of each combination of shaders, pass formats, state
 * in the config and pointer aliasing, and cached; cw_draw_prepare takes
 * the same arguments and only creates the pipeline. cw_draw_depth_only
 * draws without a fragment shader.
 *
 * WebGPU tracks resource use per render pass: a buffer written by a fragment
 * shader cannot be read as a vertex buffer, index buffer or read-only
 * storage in the same pass.
 */
typedef struct cw_render_pass cw_render_pass;

/* A color target: a CWUA texture (texture != NULL: its mip level 0 and
 * first layer, or a view made with cw_texture_view), or any texture view
 * with its format and sample count. load_op defaults to clear (to
 * clear_value), store_op to store. depth_slice selects the slice of a 3D
 * texture. */
typedef struct cw_color_attachment {
  cw_texture texture;
  WGPUTextureView view;
  WGPUTextureFormat format;   /* with view */
  uint32_t sample_count;      /* with view; 0 means 1 */
  cw_texture resolve_texture; /* multisample resolve target, or */
  WGPUTextureView resolve_view;
  WGPULoadOp load_op;
  WGPUStoreOp store_op;
  WGPUColor clear_value;
  uint32_t depth_slice;
} cw_color_attachment;

/* The depth/stencil target. Load ops default to clear, store ops to store,
 * for the aspects the format has. */
typedef struct cw_depth_stencil_attachment {
  cw_texture texture;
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
} cw_depth_stencil_attachment;

#define CW_MAX_COLOR_ATTACHMENTS 8
typedef struct cw_render_pass_desc {
  cw_color_attachment color[CW_MAX_COLOR_ATTACHMENTS]; /* used up to the first empty one */
  const cw_depth_stencil_attachment *depth_stencil;     /* or NULL */
  WGPUQuerySet occlusion_query_set;
  const WGPUPassTimestampWrites *timestamp_writes;
  const char *label;
} cw_render_pass_desc;

/* Begins a render pass on the current context. */
cw_result cw_render_pass_begin(const cw_render_pass_desc *desc, cw_render_pass **out);
/* Records draws into `encoder`, a pass the program began (and ends) itself.
 * desc gives the attachments' formats and sample counts; its views, load and
 * store operations are not used. */
cw_result cw_render_pass_wrap(WGPURenderPassEncoder encoder, const cw_render_pass_desc *desc,
                                  cw_render_pass **out);
/* Ends the pass and submits it without waiting (begun passes), and frees
 * `pass`. As with launches, WebGPU validation errors in the pass's commands
 * are reported by the next synchronizing call; cw_draw itself reports
 * argument errors and pipelines that cannot be created. */
cw_result cw_render_pass_end(cw_render_pass *pass);
/* The pass's encoder, for mixing in the program's own WebGPU commands. */
WGPURenderPassEncoder cw_render_pass_get_encoder(cw_render_pass *pass);
/* Dynamic state, kept by later draws in the pass. */
void cw_render_pass_set_viewport(cw_render_pass *pass, float x, float y, float width, float height,
                                   float min_depth, float max_depth);
void cw_render_pass_set_scissor(cw_render_pass *pass, uint32_t x, uint32_t y, uint32_t width, uint32_t height);
void cw_render_pass_set_blend_constant(cw_render_pass *pass, WGPUColor color);
void cw_render_pass_set_stencil_reference(cw_render_pass *pass, uint32_t reference);

/* Per-color-target state. blend NULL means no blending (cw_blend_alpha,
 * cw_blend_additive and cw_blend_premultiplied are presets); write_mask
 * 0 means all channels (CW_COLOR_WRITE_NONE writes none). */
#define CW_COLOR_WRITE_NONE 0x100u
typedef struct cw_color_target {
  const WGPUBlendState *blend;
  WGPUColorWriteMask write_mask;
} cw_color_target;
extern const WGPUBlendState cw_blend_alpha, cw_blend_additive, cw_blend_premultiplied;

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
typedef struct cw_draw_config {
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
  cw_color_target targets[CW_MAX_COLOR_ATTACHMENTS];
} cw_draw_config;
#define cw_draw_config(...) (&(const cw_draw_config){__VA_ARGS__})

void cw__draw_begin(cw_render_pass *pass, const cw_draw_config *config, int mode);
cw_result cw__draw_end(void);
#define CW__UNPAREN(...) __VA_ARGS__
#define CW__FSCALL(f, in, args) CW__FSCALL2(f, in, CW__UNPAREN args)
#define CW__FSCALL2(f, in, ...) f(in __VA_OPT__(,) __VA_ARGS__)
#define CW__DRAW(mode, pass, vs, fs, config, vargs, fargs)       \
  (__extension__({                                                 \
    extern __typeof__(vs) __cw_stub_##vs;                        \
    extern __typeof__(fs) __cw_stub_##fs;                        \
    static __typeof__(vs vargs) cw_vout_;                        \
    cw__draw_begin((pass), (config), (mode));                    \
    __cw_stub_##vs vargs;                                        \
    CW__FSCALL(__cw_stub_##fs, cw_vout_, fargs);             \
    cw__draw_end();                                              \
  }))
#define cw_draw(pass, vs, fs, config, vargs, fargs) CW__DRAW(0, pass, vs, fs, config, vargs, fargs)
#define cw_draw_prepare(pass, vs, fs, config, vargs, fargs) CW__DRAW(1, pass, vs, fs, config, vargs, fargs)
#define cw_draw_depth_only(pass, vs, config, vargs)               \
  (__extension__({                                                 \
    extern __typeof__(vs) __cw_stub_##vs;                        \
    cw__draw_begin((pass), (config), 2);                         \
    __cw_stub_##vs vargs;                                        \
    cw__draw_end();                                              \
  }))

/* Textures. Zero fields take defaults: dimension 2D, depth_or_layers,
 * mip_levels and sample_count 1, and usage TextureBinding | CopySrc |
 * CopyDst, plus RenderAttachment and StorageBinding where the format allows
 * them. Any WebGPU texture format can be used; formats that need an adapter
 * feature (compressed formats, for example) fail with
 * CW_ERROR_UNSUPPORTED where the device lacks it. */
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
/* A CWUA texture for a texture the program created; not owned. */
cw_result cw_texture_wrap(WGPUTexture texture, cw_texture *out);
/* A texture restricted to some mip levels and layers of `t` (and optionally
 * viewed in another compatible format), usable wherever a texture is: as a
 * shader argument, a render target or a copy source or destination. It
 * shares t's storage and must be destroyed before t. Zero counts mean "the
 * rest". */
typedef struct cw_texture_view_desc {
  uint32_t base_mip_level, mip_level_count;
  uint32_t base_array_layer, array_layer_count;
  WGPUTextureFormat format;
} cw_texture_view_desc;
cw_result cw_texture_view(cw_texture t, const cw_texture_view_desc *desc, cw_texture *out);
cw_result cw_texture_destroy(cw_texture t);
WGPUTexture cw_texture_get_texture(cw_texture t);
WGPUTextureFormat cw_texture_get_format(cw_texture t);

/* Copies between a texture region and memory (host or device, inferred
 * from the pointer, as in cw_memcpy). The region is a mip level of the
 * texture (relative to a view's first level and layer) and a box; zero
 * width, height or depth mean "to the edge". Rows are bytes_per_row apart
 * (0: tightly packed, in blocks for compressed formats) and images
 * rows_per_image rows apart (0: tightly packed). For device memory WebGPU
 * requires bytes_per_row to be a multiple of 256. Reads into host memory
 * block, like cw_memcpy. Depth/stencil formats copy the aspect given
 * (all, depth only or stencil only). */
typedef struct cw_texture_region {
  uint32_t mip_level;
  uint32_t x, y, z;
  uint32_t width, height, depth;
  WGPUTextureAspect aspect;
} cw_texture_region;
cw_result cw_memcpy_to_texture(cw_texture dst, const cw_texture_region *region, const void *src,
                                   size_t bytes_per_row, size_t rows_per_image);
cw_result cw_memcpy_from_texture(void *dst, cw_texture src, const cw_texture_region *region,
                                     size_t bytes_per_row, size_t rows_per_image);

/* Samplers. desc may be NULL (nearest filtering, clamp to edge); a zero
 * lodMaxClamp means 32 and a zero maxAnisotropy means 1. A sampler with a
 * compare function is a comparison sampler. */
cw_result cw_sampler_create(const WGPUSamplerDescriptor *desc, cw_sampler *out);
cw_result cw_sampler_destroy(cw_sampler s);

/* Waits for the next frame. On the web it waits for the browser's next
 * animation frame (requestAnimationFrame), so that a render loop can be a
 * plain loop in main under JSPI; it also lets queued WebGPU callbacks run.
 * Natively it returns at once: presenting to a window already paces frames. */
cw_result cw_wait_frame(void);

#ifdef __cplusplus
}
#endif

/* <cwua/math.h>: the cw_safe_ functions, and the implementations of the
 * <math.h> functions that have no WGSL built-in. Included for host and device
 * code alike, so both see the same declarations. */
#include <cwua/math.h>
#endif /* CW_H */
