/* event.c - events and asynchronous device-to-host copies. */
#include "rt.h"
#include <stdlib.h>
#include <string.h>

struct cwua_event {
  cwua_context *ctx;
  WGPUFuture future;
  int done;      /* the future's callback has run */
  int finished;  /* results delivered; `result` is final */
  cwua_result result;
  /* asynchronous device-to-host copy */
  WGPUBuffer staging;
  uint64_t skip;
  void *dst;
  size_t n;
  WGPUMapAsyncStatus map_status;
};

static void on_work_done(WGPUQueueWorkDoneStatus s, WGPUStringView m, void *u1, void *u2) {
  ((cwua_event *)u1)->done = 1;
  (void)s; (void)m; (void)u2;
}
static void on_mapped(WGPUMapAsyncStatus s, WGPUStringView m, void *u1, void *u2) {
  cwua_event *e = u1;
  e->map_status = s;
  e->done = 1;
  (void)m; (void)u2;
}

static cwua_result new_event(cwua_context *c, cwua_event **out, cwua_event **e) {
  if (!out) return rt_fail(CWUA_ERROR_INVALID_VALUE, "event pointer is NULL");
  *out = NULL;
  *e = calloc(1, sizeof **e);
  if (!*e) return rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
  (*e)->ctx = c;
  return CWUA_SUCCESS;
}

/* Records a work-done event. Caller holds the lock. */
static void record(cwua_context *c, cwua_event *e) {
  WGPUQueueWorkDoneCallbackInfo ci = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = on_work_done;
  ci.userdata1 = e;
  e->future = wgpuQueueOnSubmittedWorkDone(c->queue, ci);
}

cwua_result cwua_event_record(cwua_event **out) {
  cwua_result r = CWUA_SUCCESS;
  cwua_context *c = rt_current(&r);
  if (!c) return r;
  cwua_event *e;
  if ((r = new_event(c, out, &e)) != CWUA_SUCCESS) return r;
  pthread_mutex_lock(&c->lock);
  record(c, e);
  pthread_mutex_unlock(&c->lock);
  *out = e;
  return CWUA_SUCCESS;
}

cwua_result cwua_memcpy_async(void *dst, const void *src, size_t n, cwua_event **out) {
  cwua_result r = CWUA_SUCCESS;
  cwua_context *c = rt_current(&r);
  if (!c) return r;
  if (!dst || !src) return rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_memcpy_async: NULL pointer");
  cwua_event *e;
  if ((r = new_event(c, out, &e)) != CWUA_SUCCESS) return r;
  pthread_mutex_lock(&c->lock);
  size_t soff, doff;
  rt_alloc *sa = rt_lookup(c, src, &soff), *da = rt_lookup(c, dst, &doff);
  if (sa && !da && n) {
    if (soff > sa->size || n > sa->size - soff) {
      r = rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_memcpy_async: %zu bytes at offset %zu overruns a %zu-byte allocation",
                  n, soff, sa->size);
    } else {
      WGPUBufferMapCallbackInfo ci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
      ci.mode = WGPUCallbackMode_WaitAnyOnly;
      ci.callback = on_mapped;
      ci.userdata1 = e;
      e->dst = dst;
      e->n = n;
      rt_push_scope(c);
      e->future = rt_start_read(c, sa->buf, soff, n, &e->staging, &e->skip, ci);
      rt_pop_scope_async(c);
    }
    pthread_mutex_unlock(&c->lock);
  } else {
    /* Other directions are already asynchronous on the GPU side (or a host
     * copy); the event completes when the copy has. */
    pthread_mutex_unlock(&c->lock);
    r = cwua_memcpy(dst, src, n);
    if (r == CWUA_SUCCESS) {
      pthread_mutex_lock(&c->lock);
      record(c, e);
      pthread_mutex_unlock(&c->lock);
    }
  }
  if (r != CWUA_SUCCESS) {
    free(e);
    return r;
  }
  *out = e;
  return CWUA_SUCCESS;
}

/* Delivers the results of a completed event. Caller holds the lock. */
static cwua_result finish(cwua_event *e) {
  cwua_context *c = e->ctx;
  if (e->finished) return e->result;
  cwua_result r = CWUA_SUCCESS;
  if (e->staging) {
    if (e->map_status == WGPUMapAsyncStatus_Success) {
      const unsigned char *p = wgpuBufferGetConstMappedRange(e->staging, 0, wgpuBufferGetSize(e->staging));
      memcpy(e->dst, p + e->skip, e->n);
    } else
      r = rt_fail(c->lost ? CWUA_ERROR_DEVICE_LOST : CWUA_ERROR_INTERNAL, "asynchronous copy: mapping failed (%d)",
                  (int)e->map_status);
    rt_put_staging(c, e->staging);
    e->staging = NULL;
  }
  cwua_result r2 = rt_flush_errors(c);
  e->result = r != CWUA_SUCCESS ? r : r2;
  e->finished = 1;
  return e->result;
}

cwua_result cwua_event_wait(cwua_event *e) {
  if (!e) return rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_event_wait: event is NULL");
  cwua_context *c = e->ctx;
  pthread_mutex_lock(&c->lock);
  cwua_result r = CWUA_SUCCESS;
  if (!e->done) r = rt_wait(c, e->future);
  if (r == CWUA_SUCCESS) r = finish(e);
  pthread_mutex_unlock(&c->lock);
  return r;
}

cwua_result cwua_event_query(cwua_event *e) {
  if (!e) return rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_event_query: event is NULL");
  cwua_context *c = e->ctx;
  pthread_mutex_lock(&c->lock);
  cwua_result r = CWUA_SUCCESS;
  if (!e->done) {
    WGPUFutureWaitInfo w = {e->future, 0};
    WGPUWaitStatus s = wgpuInstanceWaitAny(c->instance, 1, &w, 0);
    if (s == WGPUWaitStatus_TimedOut) r = CWUA_NOT_READY;
    else if (s != WGPUWaitStatus_Success) r = rt_fail(CWUA_ERROR_INTERNAL, "wgpuInstanceWaitAny failed (%d)", (int)s);
  }
  if (r == CWUA_SUCCESS) r = finish(e);
  pthread_mutex_unlock(&c->lock);
  return r;
}

void cwua_event_destroy(cwua_event *e) {
  if (!e) return;
  if (!e->finished) cwua_event_wait(e);
  free(e);
}
