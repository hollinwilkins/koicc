/* event.c - events and asynchronous device-to-host copies. */
#include "rt.h"
#include <stdlib.h>
#include <string.h>

struct cw_event {
  cw_context *ctx;
  WGPUFuture future;
  int done;      /* the future's callback has run */
  int finished;  /* results delivered; `result` is final */
  cw_result result;
  /* asynchronous device-to-host copy */
  WGPUBuffer staging;
  uint64_t skip;
  void *dst;
  size_t n;
  WGPUMapAsyncStatus map_status;
};

static void cw__on_work_done(WGPUQueueWorkDoneStatus s, WGPUStringView m, void *u1, void *u2) {
  ((cw_event *)u1)->done = 1;
  (void)s; (void)m; (void)u2;
}
static void cw__on_mapped(WGPUMapAsyncStatus s, WGPUStringView m, void *u1, void *u2) {
  cw_event *e = u1;
  e->map_status = s;
  e->done = 1;
  (void)m; (void)u2;
}

static cw_result cw__new_event(cw_context *c, cw_event **out, cw_event **e) {
  if (!out) return cw__fail(CW_ERROR_INVALID_VALUE, "event pointer is NULL");
  *out = NULL;
  *e = calloc(1, sizeof **e);
  if (!*e) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  (*e)->ctx = c;
  return CW_SUCCESS;
}

/* Records a work-done event. Caller holds the lock. */
static void cw__record(cw_context *c, cw_event *e) {
  if (c->host) { /* CPU contexts finish all work before returning */
    e->done = 1;
    return;
  }
  WGPUQueueWorkDoneCallbackInfo ci = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = cw__on_work_done;
  ci.userdata1 = e;
  e->future = wgpuQueueOnSubmittedWorkDone(c->queue, ci);
}

cw_result cw_event_record(cw_event **out) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  cw_event *e;
  if ((r = cw__new_event(c, out, &e)) != CW_SUCCESS) return r;
  pthread_mutex_lock(&c->lock);
  cw__record(c, e);
  pthread_mutex_unlock(&c->lock);
  *out = e;
  return CW_SUCCESS;
}

cw_result cw_memcpy_async(void *dst, const void *src, size_t n, cw_event **out) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  if (!dst || !src) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_memcpy_async: NULL pointer");
  cw_event *e;
  if ((r = cw__new_event(c, out, &e)) != CW_SUCCESS) return r;
  pthread_mutex_lock(&c->lock);
  size_t soff, doff;
  cw__alloc *sa = cw__lookup(c, src, &soff), *da = cw__lookup(c, dst, &doff);
  if (sa && !da && n && !c->host) {
    if (soff > sa->size || n > sa->size - soff) {
      r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_memcpy_async: %zu bytes at offset %zu overruns a %zu-byte allocation",
                  n, soff, sa->size);
    } else {
      WGPUBufferMapCallbackInfo ci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
      ci.mode = WGPUCallbackMode_WaitAnyOnly;
      ci.callback = cw__on_mapped;
      ci.userdata1 = e;
      e->dst = dst;
      e->n = n;
      cw__push_scope(c);
      e->future = cw__start_read(c, sa->buf, soff, n, &e->staging, &e->skip, ci);
      cw__pop_scope_async(c);
    }
    pthread_mutex_unlock(&c->lock);
  } else {
    /* Other directions are already asynchronous on the GPU side (or a host
     * copy); the event completes when the copy has. */
    pthread_mutex_unlock(&c->lock);
    r = cw_memcpy(dst, src, n);
    if (r == CW_SUCCESS) {
      pthread_mutex_lock(&c->lock);
      cw__record(c, e);
      pthread_mutex_unlock(&c->lock);
    }
  }
  if (r != CW_SUCCESS) {
    free(e);
    return r;
  }
  *out = e;
  return CW_SUCCESS;
}

/* Delivers the results of a completed event. Caller holds the lock. */
static cw_result cw__finish(cw_event *e) {
  cw_context *c = e->ctx;
  if (e->finished) return e->result;
  cw_result r = CW_SUCCESS;
  if (e->staging) {
    if (e->map_status == WGPUMapAsyncStatus_Success) {
      const unsigned char *p = wgpuBufferGetConstMappedRange(e->staging, 0, wgpuBufferGetSize(e->staging));
      memcpy(e->dst, p + e->skip, e->n);
    } else
      r = cw__fail(c->lost ? CW_ERROR_DEVICE_LOST : CW_ERROR_INTERNAL, "asynchronous copy: mapping failed (%d)",
                  (int)e->map_status);
    cw__put_staging(c, e->staging);
    e->staging = NULL;
  }
  cw_result r2 = cw__flush_errors(c), r3 = c->host ? CW_SUCCESS : cw__print_drain(c);
  if (r2 == CW_SUCCESS) r2 = r3;
  e->result = r != CW_SUCCESS ? r : r2;
  e->finished = 1;
  return e->result;
}

cw_result cw_event_wait(cw_event *e) {
  if (!e) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_event_wait: event is NULL");
  cw_context *c = e->ctx;
  pthread_mutex_lock(&c->lock);
  cw_result r = CW_SUCCESS;
  if (!e->done) r = cw__wait(c, e->future);
  if (r == CW_SUCCESS) r = cw__finish(e);
  pthread_mutex_unlock(&c->lock);
  return r;
}

cw_result cw_event_query(cw_event *e) {
  if (!e) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_event_query: event is NULL");
  cw_context *c = e->ctx;
  pthread_mutex_lock(&c->lock);
  cw_result r = CW_SUCCESS;
  if (!e->done) {
    WGPUFutureWaitInfo w = {e->future, 0};
    WGPUWaitStatus s = wgpuInstanceWaitAny(c->instance, 1, &w, 0);
    if (s == WGPUWaitStatus_TimedOut) r = CW_NOT_READY;
    else if (s != WGPUWaitStatus_Success) r = cw__fail(CW_ERROR_INTERNAL, "wgpuInstanceWaitAny failed (%d)", (int)s);
  }
  if (r == CW_SUCCESS) r = cw__finish(e);
  pthread_mutex_unlock(&c->lock);
  return r;
}

void cw_event_destroy(cw_event *e) {
  if (!e) return;
  if (!e->finished) cw_event_wait(e);
  free(e);
}
