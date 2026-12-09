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
};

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

/* devlink.c: builds the WGSL module for a kernel and one binding pattern.
 * binding_of[k] is the binding used by buffer parameter k; elem_of[j] the
 * element type of binding j. Returns a malloc'ed string or NULL (error set). */
char *rt_link_module(const cwua__kernel *k, const unsigned *binding_of, unsigned nbind,
                     const char *const *elem_of, int immediates);
/* The cwua__flags of a kernel and every item it uses. Returns 0 on success
 * (error set otherwise). */
int rt_kernel_flags(const cwua__kernel *k, unsigned *flags);

/* launch.c */
void rt_release_pipelines(cwua_context *c);

#endif
