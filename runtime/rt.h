/* rt.h - internal declarations shared by the runtime's source files. */
#ifndef CW_RT_H
#define CW_RT_H

#include <cwua.h>
#include <cwua/internal.h>
#include <webgpu/webgpu.h>
#include <pthread.h>
#include <stdint.h>

#define CW__SV(s) ((WGPUStringView){(s), WGPU_STRLEN})

/* One device allocation: a fake address range backed by one GPU buffer. */
typedef struct cw__alloc {
  uintptr_t addr;
  size_t size;      /* requested size */
  WGPUBuffer buf;   /* size rounded up to a multiple of 4 */
} cw__alloc;

struct cw_context {
  int host;              /* a CPU context (cpu.c): no WebGPU objects */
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

  /* Device printf and assert (print.c). */
  WGPUBuffer print_buf;
  uint64_t print_size;
  int print_dirty;   /* work that may print was submitted since the last drain */
  int assert_failed; /* sticky until cw_get_last_error */
  char assert_msg[1024];

  int float32_filterable; /* r32float etc. can be filtered */
  WGPUBindGroupLayout empty_bgl; /* for unused bind groups of render pipelines */
  WGPUBindGroup empty_bg;
  struct cw__texture *textures; /* all textures and samplers, freed with the context */
  struct cw__sampler *samplers;
  struct cw__rpipe *rpipes; /* render pipeline cache (render.c) */
};

/* ------------------------------------------------------------- textures */
typedef struct cw__view {
  WGPUTextureViewDimension dim;
  WGPUTextureAspect aspect;
  int single_mip;
  WGPUTextureView view;
} cw__view;

struct cw__texture {
  struct cw__texture *next;
  cw_context *ctx;
  WGPUTexture tex;
  int owned;                     /* created by cw_texture_create */
  struct cw__texture *parent;  /* cw_texture_view */
  int nchildren;
  WGPUTextureFormat format;      /* view format */
  WGPUTextureDimension dim;
  uint32_t width, height, depth_or_layers; /* of mip level 0 of the whole texture */
  uint32_t base_mip, mip_count, base_layer, layer_count, samples;
  WGPUTextureUsage usage;
  cw__view views[8];
  unsigned nviews;
};

struct cw__sampler {
  struct cw__sampler *next;
  cw_context *ctx;
  WGPUSampler sampler;
  WGPUSamplerBindingType type;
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

/* print.c */
void cw__register_fmts(const cw__module *m);
WGPUBuffer cw__print_buffer(cw_context *c);
/* Prints the records in the print buffer; returns CW_ERROR_DEVICE_ASSERT
 * while an assert failure is sticky. Caller holds the lock. */
cw_result cw__print_drain(cw_context *c);

/* memory.c */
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

/* devlink.c: builds the WGSL module for a kernel or shader and one binding
 * pattern (s). Returns a malloc'ed string or NULL (error set). */
char *cw__link_module(const cw__bound_stage *s);
/* The cw__flags of a kernel and every item it uses. Returns 0 on success
 * (error set otherwise). */
int cw__kernel_flags(const cw__kernel *k, unsigned *flags);

WGPUBuffer cw__get_staging(cw_context *c, uint64_t n);

/* launch.c */
void cw__release_pipelines(cw_context *c);
void cw__set_launch_result(cw_result r);
void cw__dump_wgsl(const cw__kernel *k, const char *key, const char *wgsl);
/* render.c */
void cw__release_render(cw_context *c);
/* Inside cw_draw (a kernel was passed as a shader): records the error and
 * returns 1. */
int cw__in_draw(const cw__kernel *k);
/* cpu.c: CPU contexts */
cw_result cw__host_launch(cw_context *c, const cw__kernel *k, const void *frame, cw_dim3 g);
cw_result cw__host_malloc(cw_context *c, void **dptr, size_t size);
void cw__host_free_all(cw_context *c);
void cw__host_destroy(cw_context *c);
#ifdef __EMSCRIPTEN__
int cw__js_can_block(void);
#endif
/* For APIs that need a GPU context. */
#define CW__NEED_GPU(c, what)                                                                              \
  do {                                                                                                     \
    if ((c)->host) return cw__fail(CW_ERROR_UNSUPPORTED, "%s is not supported on a CPU context", what);     \
  } while (0)

#endif
