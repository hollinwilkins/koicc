/* rt.h - internal declarations shared by the runtime's source files. */
#ifndef CWUA_RT_H
#define CWUA_RT_H

#include <cwua.h>
#include <cwua/internal.h>
#include <webgpu/webgpu.h>
#include <pthread.h>
#include <stdint.h>

#define RT_SV(s) ((WGPUStringView){(s), WGPU_STRLEN})

/* One device allocation: a fake address range backed by one GPU buffer. */
typedef struct rt_alloc {
  uintptr_t addr;
  size_t size;      /* requested size */
  WGPUBuffer buf;   /* size rounded up to a multiple of 4 */
} rt_alloc;

struct cwua_context {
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
  rt_alloc *allocs;
  size_t nallocs, cap_allocs;

  /* Validation errors from asynchronous work are collected through error
   * scopes. The futures are waited for, and the first error reported, at the
   * next synchronizing call. */
  WGPUFuture *pending;
  size_t npending, cap_pending;
  /* Reusable staging buffers for device-to-host copies (MapRead). */
  struct { WGPUBuffer buf; uint64_t size; } staging[8];
  unsigned nstaging;

  cwua_result sticky;
  char sticky_msg[1024];
  int lost;
  int destroying;

  int float32_filterable; /* r32float etc. can be filtered */
  WGPUBindGroupLayout empty_bgl; /* for unused bind groups of render pipelines */
  WGPUBindGroup empty_bg;
  struct cwua__texture *textures; /* all textures and samplers, freed with the context */
  struct cwua__sampler *samplers;
  struct rt_rpipe *rpipes; /* render pipeline cache (render.c) */
};

/* ------------------------------------------------------------- textures */
typedef struct rt_view {
  WGPUTextureViewDimension dim;
  WGPUTextureAspect aspect;
  int single_mip;
  WGPUTextureView view;
} rt_view;

struct cwua__texture {
  struct cwua__texture *next;
  cwua_context *ctx;
  WGPUTexture tex;
  int owned;                     /* created by cwua_texture_create */
  struct cwua__texture *parent;  /* cwua_texture_view */
  int nchildren;
  WGPUTextureFormat format;      /* view format */
  WGPUTextureDimension dim;
  uint32_t width, height, depth_or_layers; /* of mip level 0 of the whole texture */
  uint32_t base_mip, mip_count, base_layer, layer_count, samples;
  WGPUTextureUsage usage;
  rt_view views[8];
  unsigned nviews;
};

struct cwua__sampler {
  struct cwua__sampler *next;
  cwua_context *ctx;
  WGPUSampler sampler;
  WGPUSamplerBindingType type;
};

/* Format facts. kind: 'f' filterable float, 'u' unfilterable float, 's'
 * sint, 'i' uint, 'd' depth, 'D' depth-stencil, 'S' stencil. */
typedef struct rt_format {
  WGPUTextureFormat format;
  const char *name;
  unsigned bytes, bw, bh;
  char kind;
  unsigned char renderable, storage;
  unsigned char depth_bytes; /* copyable depth aspect size, 0 if none */
} rt_format;
const rt_format *rt_format_info(WGPUTextureFormat f);
const rt_format *rt_format_by_name(const char *name);
/* A view of t for binding to a parameter or as an attachment. Caller holds
 * the lock. NULL with the error set on failure. */
WGPUTextureView rt_texture_view(cwua_context *c, struct cwua__texture *t, WGPUTextureViewDimension dim,
                                WGPUTextureAspect aspect, int single_mip);
void rt_free_textures(cwua_context *c);

/* ------------------------------------------------------------- binding */
/* A kernel's or shader's arguments resolved for one launch or draw. */
typedef struct rt_handle {
  WGPUTextureView view;
  WGPUSampler sampler;
  unsigned type; /* WGPUTextureSampleType or WGPUSamplerBindingType */
} rt_handle;

typedef struct rt_stage {
  const cwua__kernel *k;
  unsigned nbind;
  rt_alloc *bound[CWUA__MAX_BINDINGS];
  const char *elem_of[CWUA__MAX_BINDINGS];
  unsigned binding_of[CWUA__MAX_BINDINGS];
  unsigned char readonly[CWUA__MAX_BINDINGS];
  unsigned nh;
  rt_handle h[CWUA__MAX_HANDLES];
  unsigned nvb;
  struct { WGPUBuffer buf; uint64_t off, size; } vb[CWUA__MAX_VERTEX_BUFFERS];
  unsigned char *args; /* k->args_size bytes */
  int imm;             /* argument block as immediates */
  int args_storage;    /* else in a read-only storage buffer, not a uniform one */
  char key[512];       /* binding pattern, handle types, immediates */
} rt_stage;

/* Resolves pointer and handle arguments and fills s (args: a buffer of
 * k->args_size bytes). Caller holds the lock. */
cwua_result rt_resolve_stage(cwua_context *c, const cwua__kernel *k, void *const *ptrs, const void *args_in,
                             void *const *handles, int allow_imm, rt_stage *s, unsigned char *args);

/* A compiled kernel or shader for one binding key. */
typedef struct rt_module {
  struct rt_module *next;
  cwua_context *ctx;
  char key[512];
  WGPUShaderModule mod;
  WGPUComputePipeline pipe; /* compute */
  WGPUBindGroupLayout bgl[2]; /* buffers and arguments; handles (NULL if none) */
} rt_module;
rt_module *rt_get_module(cwua_context *c, rt_stage *s, cwua_result *r);
/* Bind groups for s (NULL where m has no layout), and the uniform buffer of
 * the argument block if one was needed (release after encoding). */
void rt_make_groups(cwua_context *c, rt_stage *s, rt_module *m, WGPUBindGroup out[2], WGPUBuffer *ub);

/* Sets this thread's error message and returns r. */
cwua_result rt_fail(cwua_result r, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
/* Current context or NULL (with the error set). */
cwua_context *rt_current(cwua_result *r);
/* Blocks until f completes. */
cwua_result rt_wait(cwua_context *c, WGPUFuture f);
/* Error scopes around asynchronous work. */
void rt_push_scope(cwua_context *c);
void rt_pop_scope_async(cwua_context *c);
cwua_result rt_pop_scope_now(cwua_context *c, cwua_result on_error, const char *what);
/* Waits for pending scopes; returns and clears the first asynchronous error. */
cwua_result rt_flush_errors(cwua_context *c);

/* memory.c */
rt_alloc *rt_lookup(cwua_context *c, const void *p, size_t *offset);
void rt_free_all(cwua_context *c);
/* Starts a device-to-host copy of n bytes at off: copies the surrounding
 * 4-aligned range into a staging buffer and requests a mapping. The data
 * starts at *skip in the mapped range. Caller holds the lock. */
WGPUFuture rt_start_read(cwua_context *c, WGPUBuffer src, uint64_t off, size_t n, WGPUBuffer *staging,
                         uint64_t *skip, WGPUBufferMapCallbackInfo ci);
/* Returns a staging buffer to the pool (unmapping it first). */
void rt_put_staging(cwua_context *c, WGPUBuffer b);
void rt_free_staging(cwua_context *c);

/* devlink.c: builds the WGSL module for a kernel or shader and one binding
 * pattern (s). Returns a malloc'ed string or NULL (error set). */
char *rt_link_module(const rt_stage *s);
/* The cwua__flags of a kernel and every item it uses. Returns 0 on success
 * (error set otherwise). */
int rt_kernel_flags(const cwua__kernel *k, unsigned *flags);

WGPUBuffer rt_get_staging(cwua_context *c, uint64_t n);

/* launch.c */
void rt_release_pipelines(cwua_context *c);
void rt_set_launch_result(cwua_result r);
void rt_dump_wgsl(const cwua__kernel *k, const char *key, const char *wgsl);
/* render.c */
void rt_release_render(cwua_context *c);
/* Inside cwua_draw (a kernel was passed as a shader): records the error and
 * returns 1. */
int rt_in_draw(const cwua__kernel *k);

#endif
