/* memory.c - device allocations, fake device pointers and copies. */
#include "rt.h"
#include <stdlib.h>
#include <string.h>

#define RT_ALIGN 256u   /* alignment of device addresses */
#define RT_GAP 4096u    /* unused space between allocations, so a pointer
                           one past the end never lands in the next one */
/* In the type of x: a uintptr_t mask would truncate 64-bit sizes on wasm32. */
#define ROUND_UP(x, a) (((x) + (a) - 1) / (a) * (a))

rt_alloc *rt_lookup(cwua_context *c, const void *p, size_t *offset) {
  uintptr_t a = (uintptr_t)p;
  if (a < c->va_base || a >= c->va_end) return NULL;
  size_t lo = 0, hi = c->nallocs; /* first alloc with addr > a, minus one */
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (c->allocs[mid].addr <= a) lo = mid + 1;
    else hi = mid;
  }
  if (!lo) return NULL;
  rt_alloc *x = &c->allocs[lo - 1];
  if (a - x->addr > x->size) return NULL; /* one past the end is still "inside" */
  if (offset) *offset = a - x->addr;
  return x;
}

void rt_free_all(cwua_context *c) {
  for (size_t i = 0; i < c->nallocs; ++i) {
    wgpuBufferDestroy(c->allocs[i].buf);
    wgpuBufferRelease(c->allocs[i].buf);
  }
  free(c->allocs);
  c->allocs = NULL;
  c->nallocs = c->cap_allocs = 0;
}

cwua_result cwua_malloc(void **dptr, size_t size) {
  cwua_result r = CWUA_SUCCESS;
  if (!dptr) return rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_malloc: dptr is NULL");
  *dptr = NULL;
  cwua_context *c = rt_current(&r);
  if (!c) return r;
  if (size == 0) size = 1;
  uint64_t bytes = ROUND_UP((uint64_t)size, 4);
  if (bytes > c->limits.maxBufferSize)
    return rt_fail(CWUA_ERROR_LIMIT_EXCEEDED, "cwua_malloc: %zu bytes exceeds the device's maximum buffer size (%llu)",
                   size, (unsigned long long)c->limits.maxBufferSize);
  pthread_mutex_lock(&c->lock);
  if (c->lost) {
    pthread_mutex_unlock(&c->lock);
    return rt_fail(CWUA_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  }
  uintptr_t addr = c->va_next;
  uintptr_t next = ROUND_UP(addr + size + RT_GAP, RT_ALIGN);
  if (next > c->va_end || next < addr) {
    pthread_mutex_unlock(&c->lock);
    return rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "cwua_malloc: device address space exhausted");
  }
  if (c->nallocs == c->cap_allocs) {
    size_t n = c->cap_allocs ? 2 * c->cap_allocs : 64;
    rt_alloc *p = realloc(c->allocs, n * sizeof *p);
    if (!p) {
      pthread_mutex_unlock(&c->lock);
      return rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
    }
    c->allocs = p;
    c->cap_allocs = n;
  }
  WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
  d.size = bytes;
  d.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst | WGPUBufferUsage_Vertex |
            WGPUBufferUsage_Index | WGPUBufferUsage_Indirect;
  rt_push_scope(c);
  WGPUBuffer b = wgpuDeviceCreateBuffer(c->device, &d);
  r = rt_pop_scope_now(c, CWUA_ERROR_OUT_OF_MEMORY, "cwua_malloc");
  if (r != CWUA_SUCCESS || !b) {
    if (b) wgpuBufferRelease(b);
    pthread_mutex_unlock(&c->lock);
    return r != CWUA_SUCCESS ? r : rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "cwua_malloc: buffer creation failed");
  }
  c->allocs[c->nallocs++] = (rt_alloc){addr, size, b};
  c->va_next = next;
  pthread_mutex_unlock(&c->lock);
  *dptr = (void *)addr;
  return CWUA_SUCCESS;
}

cwua_result cwua_free(void *dptr) {
  cwua_result r = CWUA_SUCCESS;
  if (!dptr) return CWUA_SUCCESS;
  cwua_context *c = rt_current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  size_t off;
  rt_alloc *a = rt_lookup(c, dptr, &off);
  if (!a || off != 0) {
    pthread_mutex_unlock(&c->lock);
    return rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_free: %p is not the start of a device allocation", dptr);
  }
  /* WebGPU keeps the buffer alive until queued work using it has finished. */
  wgpuBufferDestroy(a->buf);
  wgpuBufferRelease(a->buf);
  size_t i = (size_t)(a - c->allocs);
  memmove(a, a + 1, (c->nallocs - i - 1) * sizeof *a);
  c->nallocs--;
  pthread_mutex_unlock(&c->lock);
  return CWUA_SUCCESS;
}

/* ------------------------------------------------------------- copies */
static void on_map(WGPUMapAsyncStatus s, WGPUStringView m, void *u1, void *u2) {
  *(WGPUMapAsyncStatus *)u1 = s;
  (void)m; (void)u2;
}

/* ------------------------------------------------------------- staging */
/* Staging buffers come in power-of-two sizes from 256 bytes and are reused;
 * creating one per copy was a measurable part of a small copy's cost (I2.2). */
static uint64_t size_class(uint64_t n) {
  uint64_t s = 256;
  while (s < n) s <<= 1;
  return s;
}

WGPUBuffer rt_get_staging(cwua_context *c, uint64_t n) {
  uint64_t want = size_class(n);
  for (unsigned i = 0; i < c->nstaging; ++i)
    if (c->staging[i].size == want) {
      WGPUBuffer b = c->staging[i].buf;
      c->staging[i] = c->staging[--c->nstaging];
      return b;
    }
  WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
  d.size = want;
  d.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
  return wgpuDeviceCreateBuffer(c->device, &d);
}

void rt_put_staging(cwua_context *c, WGPUBuffer b) {
  if (wgpuBufferGetMapState(b) == WGPUBufferMapState_Mapped) wgpuBufferUnmap(b);
  uint64_t size = wgpuBufferGetSize(b);
  unsigned n = sizeof c->staging / sizeof c->staging[0];
  if (c->nstaging < n && size <= ((uint64_t)16 << 20) &&
      wgpuBufferGetMapState(b) == WGPUBufferMapState_Unmapped) {
    c->staging[c->nstaging].buf = b;
    c->staging[c->nstaging].size = size;
    c->nstaging++;
    return;
  }
  wgpuBufferDestroy(b);
  wgpuBufferRelease(b);
}

void rt_free_staging(cwua_context *c) {
  for (unsigned i = 0; i < c->nstaging; ++i) {
    wgpuBufferDestroy(c->staging[i].buf);
    wgpuBufferRelease(c->staging[i].buf);
  }
  c->nstaging = 0;
}

WGPUFuture rt_start_read(cwua_context *c, WGPUBuffer src, uint64_t off, size_t n, WGPUBuffer *staging,
                         uint64_t *skip, WGPUBufferMapCallbackInfo ci) {
  uint64_t lo = off & ~(uint64_t)3, hi = ROUND_UP(off + n, 4);
  WGPUBuffer st = rt_get_staging(c, hi - lo);
  WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(c->device, NULL);
  wgpuCommandEncoderCopyBufferToBuffer(e, src, lo, st, 0, hi - lo);
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(e, NULL);
  wgpuQueueSubmit(c->queue, 1, &cb);
  wgpuCommandBufferRelease(cb);
  wgpuCommandEncoderRelease(e);
  *staging = st;
  *skip = off - lo;
  return wgpuBufferMapAsync(st, WGPUMapMode_Read, 0, wgpuBufferGetSize(st), ci);
}

/* Blocking read of n bytes at off. Caller holds the lock. */
static cwua_result read_bytes(cwua_context *c, WGPUBuffer src, uint64_t off, void *dst, size_t n) {
  if (!n) return CWUA_SUCCESS;
  WGPUMapAsyncStatus ms = 0;
  WGPUBufferMapCallbackInfo ci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = on_map;
  ci.userdata1 = &ms;
  WGPUBuffer st;
  uint64_t skip;
  rt_push_scope(c);
  WGPUFuture f = rt_start_read(c, src, off, n, &st, &skip, ci);
  cwua_result r = rt_wait(c, f);
  cwua_result r2 = rt_pop_scope_now(c, CWUA_ERROR_VALIDATION, "device to host copy");
  if (r == CWUA_SUCCESS) r = r2;
  if (r == CWUA_SUCCESS && ms != WGPUMapAsyncStatus_Success)
    r = rt_fail(c->lost ? CWUA_ERROR_DEVICE_LOST : CWUA_ERROR_INTERNAL, "device to host copy: mapping failed (%d)",
                (int)ms);
  if (r == CWUA_SUCCESS) {
    const unsigned char *p = wgpuBufferGetConstMappedRange(st, 0, wgpuBufferGetSize(st));
    memcpy(dst, p + skip, n);
  }
  rt_put_staging(c, st);
  return r;
}

/* Write n bytes at off. Unaligned edges are merged with the current
 * contents (a blocking read). Caller holds the lock. */
static cwua_result write_bytes(cwua_context *c, WGPUBuffer dst, uint64_t off, const void *src, size_t n) {
  if (!n) return CWUA_SUCCESS;
  if (off % 4 == 0 && n % 4 == 0) {
    rt_push_scope(c);
    wgpuQueueWriteBuffer(c->queue, dst, off, src, n);
    rt_pop_scope_async(c);
    return CWUA_SUCCESS;
  }
  uint64_t lo = off & ~(uint64_t)3, hi = ROUND_UP(off + n, 4);
  unsigned char *tmp = malloc(hi - lo);
  if (!tmp) return rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
  cwua_result r = read_bytes(c, dst, lo, tmp, 4);
  if (r == CWUA_SUCCESS && hi - lo > 4) r = read_bytes(c, dst, hi - 4, tmp + (hi - lo - 4), 4);
  if (r == CWUA_SUCCESS) {
    memcpy(tmp + (off - lo), src, n);
    rt_push_scope(c);
    wgpuQueueWriteBuffer(c->queue, dst, lo, tmp, hi - lo);
    rt_pop_scope_async(c);
  }
  free(tmp);
  return r;
}

static cwua_result check_range(const rt_alloc *a, size_t off, size_t n, const char *what) {
  if (off > a->size || n > a->size - off)
    return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s: %zu bytes at offset %zu overruns a %zu-byte allocation", what, n,
                   off, a->size);
  return CWUA_SUCCESS;
}

cwua_result cwua_memcpy(void *dst, const void *src, size_t n) {
  cwua_result r = CWUA_SUCCESS;
  if (!n) return CWUA_SUCCESS;
  if (!dst || !src) return rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_memcpy: NULL pointer");
  cwua_context *c = rt_current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  size_t doff = 0, soff = 0;
  rt_alloc *da = rt_lookup(c, dst, &doff), *sa = rt_lookup(c, src, &soff);
  if (c->lost && (da || sa)) {
    r = rt_fail(CWUA_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
    goto out;
  }
  if (da && (r = check_range(da, doff, n, "cwua_memcpy (destination)")) != CWUA_SUCCESS) goto out;
  if (sa && (r = check_range(sa, soff, n, "cwua_memcpy (source)")) != CWUA_SUCCESS) goto out;
  if (!da && !sa) {
    memmove(dst, src, n);
  } else if (da && !sa) {
    r = write_bytes(c, da->buf, doff, src, n);
  } else if (!da && sa) {
    r = read_bytes(c, sa->buf, soff, dst, n);
    if (r == CWUA_SUCCESS) r = rt_flush_errors(c); /* a synchronizing call */
  } else if (doff % 4 == 0 && soff % 4 == 0 && n % 4 == 0) {
    rt_push_scope(c);
    WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(c->device, NULL);
    wgpuCommandEncoderCopyBufferToBuffer(e, sa->buf, soff, da->buf, doff, n);
    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(e, NULL);
    wgpuQueueSubmit(c->queue, 1, &cb);
    wgpuCommandBufferRelease(cb);
    wgpuCommandEncoderRelease(e);
    rt_pop_scope_async(c);
  } else { /* unaligned device to device: through the host */
    void *tmp = malloc(n);
    if (!tmp) {
      r = rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
      goto out;
    }
    r = read_bytes(c, sa->buf, soff, tmp, n);
    if (r == CWUA_SUCCESS) r = write_bytes(c, da->buf, doff, tmp, n);
    free(tmp);
  }
out:
  pthread_mutex_unlock(&c->lock);
  return r;
}

cwua_result cwua_memset(void *dptr, int value, size_t n) {
  cwua_result r = CWUA_SUCCESS;
  if (!n) return CWUA_SUCCESS;
  cwua_context *c = rt_current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  size_t off;
  rt_alloc *a = rt_lookup(c, dptr, &off);
  if (!a) r = rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_memset: %p is not a device pointer", dptr);
  else if (c->lost) r = rt_fail(CWUA_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if ((r = check_range(a, off, n, "cwua_memset")) == CWUA_SUCCESS) {
    if ((value & 0xff) == 0 && off % 4 == 0 && n % 4 == 0) {
      rt_push_scope(c);
      WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(c->device, NULL);
      wgpuCommandEncoderClearBuffer(e, a->buf, off, n);
      WGPUCommandBuffer cb = wgpuCommandEncoderFinish(e, NULL);
      wgpuQueueSubmit(c->queue, 1, &cb);
      wgpuCommandBufferRelease(cb);
      wgpuCommandEncoderRelease(e);
      rt_pop_scope_async(c);
    } else {
      void *tmp = malloc(n);
      if (!tmp) r = rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
      else {
        memset(tmp, value, n);
        r = write_bytes(c, a->buf, off, tmp, n);
        free(tmp);
      }
    }
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}
