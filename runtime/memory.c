/* memory.c - device allocations, fake device pointers and copies. */
#include "rt.h"
#include <stdlib.h>
#include <string.h>

#define CW__ALIGN 256u   /* alignment of device addresses */
#define CW__GAP 4096u    /* unused space between allocations, so a pointer
                           one past the end never lands in the next one */
/* In the type of x: a uintptr_t mask would truncate 64-bit sizes on wasm32. */
#define CW__ROUND_UP(x, a) (((x) + (a) - 1) / (a) * (a))

cw__alloc *cw__lookup(cw_context *c, const void *p, size_t *offset) {
  uintptr_t a = (uintptr_t)p;
  if (a < c->va_base || a >= c->va_end) return NULL;
  size_t lo = 0, hi = c->nallocs; /* first alloc with addr > a, minus one */
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (c->allocs[mid].addr <= a) lo = mid + 1;
    else hi = mid;
  }
  if (!lo) return NULL;
  cw__alloc *x = &c->allocs[lo - 1];
  if (a - x->addr > x->size) return NULL; /* one past the end is still "inside" */
  if (offset) *offset = a - x->addr;
  return x;
}

void cw__free_all(cw_context *c) {
  if (c->host) return cw__host_free_all(c);
  for (size_t i = 0; i < c->nallocs; ++i) {
    wgpuBufferDestroy(c->allocs[i].buf);
    wgpuBufferRelease(c->allocs[i].buf);
  }
  free(c->allocs);
  c->allocs = NULL;
  c->nallocs = c->cap_allocs = 0;
}

cw_result cw_malloc(void **dptr, size_t size) {
  cw_result r = CW_SUCCESS;
  if (!dptr) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_malloc: dptr is NULL");
  *dptr = NULL;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  if (size == 0) size = 1;
  if (c->host) return cw__host_malloc(c, dptr, size);
  uint64_t bytes = CW__ROUND_UP((uint64_t)size, 4);
  if (bytes > c->limits.maxBufferSize)
    return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "cw_malloc: %zu bytes exceeds the device's maximum buffer size (%llu)",
                   size, (unsigned long long)c->limits.maxBufferSize);
  pthread_mutex_lock(&c->lock);
  if (c->lost) {
    pthread_mutex_unlock(&c->lock);
    return cw__fail(CW_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  }
  uintptr_t addr = c->va_next;
  uintptr_t next = CW__ROUND_UP(addr + size + CW__GAP, CW__ALIGN);
  if (next > c->va_end || next < addr) {
    pthread_mutex_unlock(&c->lock);
    return cw__fail(CW_ERROR_OUT_OF_MEMORY, "cw_malloc: device address space exhausted");
  }
  if (c->nallocs == c->cap_allocs) {
    size_t n = c->cap_allocs ? 2 * c->cap_allocs : 64;
    cw__alloc *p = realloc(c->allocs, n * sizeof *p);
    if (!p) {
      pthread_mutex_unlock(&c->lock);
      return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    }
    c->allocs = p;
    c->cap_allocs = n;
  }
  WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
  d.size = bytes;
  d.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst | WGPUBufferUsage_Vertex |
            WGPUBufferUsage_Index | WGPUBufferUsage_Indirect;
  cw__push_scope(c);
  WGPUBuffer b = wgpuDeviceCreateBuffer(c->device, &d);
  r = cw__pop_scope_now(c, CW_ERROR_OUT_OF_MEMORY, "cw_malloc");
  if (r != CW_SUCCESS || !b) {
    if (b) wgpuBufferRelease(b);
    pthread_mutex_unlock(&c->lock);
    return r != CW_SUCCESS ? r : cw__fail(CW_ERROR_OUT_OF_MEMORY, "cw_malloc: buffer creation failed");
  }
  c->allocs[c->nallocs++] = (cw__alloc){addr, size, b};
  c->va_next = next;
  pthread_mutex_unlock(&c->lock);
  *dptr = (void *)addr;
  return CW_SUCCESS;
}

cw_result cw_free(void *dptr) {
  cw_result r = CW_SUCCESS;
  if (!dptr) return CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  size_t off;
  cw__alloc *a = cw__lookup(c, dptr, &off);
  if (!a || off != 0) {
    pthread_mutex_unlock(&c->lock);
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_free: %p is not the start of a device allocation", dptr);
  }
  if (c->host) {
    free((void *)a->addr);
  } else { /* WebGPU keeps the buffer alive until queued work using it has finished. */
    wgpuBufferDestroy(a->buf);
    wgpuBufferRelease(a->buf);
  }
  size_t i = (size_t)(a - c->allocs);
  memmove(a, a + 1, (c->nallocs - i - 1) * sizeof *a);
  c->nallocs--;
  pthread_mutex_unlock(&c->lock);
  return CW_SUCCESS;
}

/* ------------------------------------------------------------- copies */
static void cw__on_map(WGPUMapAsyncStatus s, WGPUStringView m, void *u1, void *u2) {
  *(WGPUMapAsyncStatus *)u1 = s;
  (void)m; (void)u2;
}

/* ------------------------------------------------------------- staging */
/* Staging buffers come in power-of-two sizes from 256 bytes and are reused;
 * creating one per copy was a measurable part of a small copy's cost (I2.2). */
static uint64_t cw__size_class(uint64_t n) {
  uint64_t s = 256;
  while (s < n) s <<= 1;
  return s;
}

WGPUBuffer cw__get_staging(cw_context *c, uint64_t n) {
  uint64_t want = cw__size_class(n);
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

void cw__put_staging(cw_context *c, WGPUBuffer b) {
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

void cw__free_staging(cw_context *c) {
  for (unsigned i = 0; i < c->nstaging; ++i) {
    wgpuBufferDestroy(c->staging[i].buf);
    wgpuBufferRelease(c->staging[i].buf);
  }
  c->nstaging = 0;
}

WGPUFuture cw__start_read(cw_context *c, WGPUBuffer src, uint64_t off, size_t n, WGPUBuffer *staging,
                         uint64_t *skip, WGPUBufferMapCallbackInfo ci) {
  uint64_t lo = off & ~(uint64_t)3, hi = CW__ROUND_UP(off + n, 4);
  WGPUBuffer st = cw__get_staging(c, hi - lo);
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
cw_result cw__read_bytes(cw_context *c, WGPUBuffer src, uint64_t off, void *dst, size_t n) {
  if (!n) return CW_SUCCESS;
  WGPUMapAsyncStatus ms = 0;
  WGPUBufferMapCallbackInfo ci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = cw__on_map;
  ci.userdata1 = &ms;
  WGPUBuffer st;
  uint64_t skip;
  cw__push_scope(c);
  WGPUFuture f = cw__start_read(c, src, off, n, &st, &skip, ci);
  cw_result r = cw__wait(c, f);
  cw_result r2 = cw__pop_scope_now(c, CW_ERROR_VALIDATION, "device to host copy");
  if (r == CW_SUCCESS) r = r2;
  if (r == CW_SUCCESS && ms != WGPUMapAsyncStatus_Success)
    r = cw__fail(c->lost ? CW_ERROR_DEVICE_LOST : CW_ERROR_INTERNAL, "device to host copy: mapping failed (%d)",
                (int)ms);
  if (r == CW_SUCCESS) {
    const unsigned char *p = wgpuBufferGetConstMappedRange(st, 0, wgpuBufferGetSize(st));
    memcpy(dst, p + skip, n);
  }
  cw__put_staging(c, st);
  return r;
}

/* Write n bytes at off. Unaligned edges are merged with the current
 * contents (a blocking read). Caller holds the lock. */
static cw_result cw__write_bytes(cw_context *c, WGPUBuffer dst, uint64_t off, const void *src, size_t n) {
  if (!n) return CW_SUCCESS;
  if (off % 4 == 0 && n % 4 == 0) {
    cw__push_scope(c);
    wgpuQueueWriteBuffer(c->queue, dst, off, src, n);
    cw__pop_scope_async(c);
    return CW_SUCCESS;
  }
  uint64_t lo = off & ~(uint64_t)3, hi = CW__ROUND_UP(off + n, 4);
  unsigned char *tmp = malloc(hi - lo);
  if (!tmp) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  cw_result r = cw__read_bytes(c, dst, lo, tmp, 4);
  if (r == CW_SUCCESS && hi - lo > 4) r = cw__read_bytes(c, dst, hi - 4, tmp + (hi - lo - 4), 4);
  if (r == CW_SUCCESS) {
    memcpy(tmp + (off - lo), src, n);
    cw__push_scope(c);
    wgpuQueueWriteBuffer(c->queue, dst, lo, tmp, hi - lo);
    cw__pop_scope_async(c);
  }
  free(tmp);
  return r;
}

static cw_result cw__check_range(const cw__alloc *a, size_t off, size_t n, const char *cw__what) {
  if (off > a->size || n > a->size - off)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s: %zu bytes at offset %zu overruns a %zu-byte allocation", cw__what, n,
                   off, a->size);
  return CW_SUCCESS;
}

cw_result cw_memcpy(void *dst, const void *src, size_t n) {
  cw_result r = CW_SUCCESS;
  if (!n) return CW_SUCCESS;
  if (!dst || !src) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_memcpy: NULL pointer");
  cw_context *c = cw__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  size_t doff = 0, soff = 0;
  cw__alloc *da = cw__lookup(c, dst, &doff), *sa = cw__lookup(c, src, &soff);
  if (c->lost && (da || sa)) {
    r = cw__fail(CW_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
    goto out;
  }
  if (da && (r = cw__check_range(da, doff, n, "cw_memcpy (destination)")) != CW_SUCCESS) goto out;
  if (sa && (r = cw__check_range(sa, soff, n, "cw_memcpy (source)")) != CW_SUCCESS) goto out;
  if ((!da && !sa) || c->host) { /* CPU contexts: device memory is host memory */
    memmove(dst, src, n);
  } else if (da && !sa) {
    r = cw__write_bytes(c, da->buf, doff, src, n);
  } else if (!da && sa) {
    r = cw__read_bytes(c, sa->buf, soff, dst, n);
    if (r == CW_SUCCESS) r = cw__flush_errors(c); /* a synchronizing call */
    cw_result pr = cw__print_drain(c);
    if (r == CW_SUCCESS) r = pr;
  } else if (doff % 4 == 0 && soff % 4 == 0 && n % 4 == 0) {
    cw__push_scope(c);
    WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(c->device, NULL);
    wgpuCommandEncoderCopyBufferToBuffer(e, sa->buf, soff, da->buf, doff, n);
    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(e, NULL);
    wgpuQueueSubmit(c->queue, 1, &cb);
    wgpuCommandBufferRelease(cb);
    wgpuCommandEncoderRelease(e);
    cw__pop_scope_async(c);
  } else { /* unaligned device to device: through the host */
    void *tmp = malloc(n);
    if (!tmp) {
      r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
      goto out;
    }
    r = cw__read_bytes(c, sa->buf, soff, tmp, n);
    if (r == CW_SUCCESS) r = cw__write_bytes(c, da->buf, doff, tmp, n);
    free(tmp);
  }
out:
  pthread_mutex_unlock(&c->lock);
  return r;
}

cw_result cw_memset(void *dptr, int value, size_t n) {
  cw_result r = CW_SUCCESS;
  if (!n) return CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  size_t off;
  cw__alloc *a = cw__lookup(c, dptr, &off);
  if (!a) r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_memset: %p is not a device pointer", dptr);
  else if (c->lost) r = cw__fail(CW_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else if ((r = cw__check_range(a, off, n, "cw_memset")) == CW_SUCCESS) {
    if (c->host)
      memset(dptr, value, n);
    else if ((value & 0xff) == 0 && off % 4 == 0 && n % 4 == 0) {
      cw__push_scope(c);
      WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(c->device, NULL);
      wgpuCommandEncoderClearBuffer(e, a->buf, off, n);
      WGPUCommandBuffer cb = wgpuCommandEncoderFinish(e, NULL);
      wgpuQueueSubmit(c->queue, 1, &cb);
      wgpuCommandBufferRelease(cb);
      wgpuCommandEncoderRelease(e);
      cw__pop_scope_async(c);
    } else {
      void *tmp = malloc(n);
      if (!tmp) r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
      else {
        memset(tmp, value, n);
        r = cw__write_bytes(c, a->buf, off, tmp, n);
        free(tmp);
      }
    }
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}
