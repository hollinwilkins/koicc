/* cwua.c - errors, contexts and synchronization. */
#include "rt.h"
#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#include <emscripten/heap.h>
#else
#include <sys/mman.h>
#endif
#include <unistd.h>

/* Device built-ins on the host. Device-only code is compiled into the host
 * program too (never called), so these must exist. */
_Thread_local const cwua_uint3 __cwua_builtin_global_id;
_Thread_local const cwua_uint3 __cwua_builtin_local_id;
_Thread_local const cwua_uint3 __cwua_builtin_workgroup_id;
_Thread_local const cwua_uint3 __cwua_builtin_num_workgroups;
_Thread_local const unsigned __cwua_builtin_local_index;
_Thread_local const unsigned __cwua_builtin_vertex_index;
_Thread_local const unsigned __cwua_builtin_instance_index;
_Thread_local const cwua_float4 __cwua_builtin_frag_coord;
_Thread_local const _Bool __cwua_builtin_front_facing;
_Thread_local const unsigned __cwua_builtin_sample_index;
_Thread_local const unsigned __cwua_builtin_sample_mask;

static _Thread_local char tls_msg[2048];
static _Thread_local cwua_context *tls_ctx;

/* ------------------------------------------------------------- errors */
cwua_result rt_fail(cwua_result r, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(tls_msg, sizeof tls_msg, fmt, ap);
  va_end(ap);
  return r;
}

const char *cwua_get_error_string(void) { return tls_msg; }

const char *cwua_result_name(cwua_result r) {
  switch (r) {
  case CWUA_SUCCESS: return "CWUA_SUCCESS";
  case CWUA_NOT_READY: return "CWUA_NOT_READY";
  case CWUA_ERROR_INVALID_VALUE: return "CWUA_ERROR_INVALID_VALUE";
  case CWUA_ERROR_OUT_OF_MEMORY: return "CWUA_ERROR_OUT_OF_MEMORY";
  case CWUA_ERROR_NO_CONTEXT: return "CWUA_ERROR_NO_CONTEXT";
  case CWUA_ERROR_NO_DEVICE: return "CWUA_ERROR_NO_DEVICE";
  case CWUA_ERROR_LIMIT_EXCEEDED: return "CWUA_ERROR_LIMIT_EXCEEDED";
  case CWUA_ERROR_UNSUPPORTED: return "CWUA_ERROR_UNSUPPORTED";
  case CWUA_ERROR_INVALID_KERNEL: return "CWUA_ERROR_INVALID_KERNEL";
  case CWUA_ERROR_VALIDATION: return "CWUA_ERROR_VALIDATION";
  case CWUA_ERROR_DEVICE_LOST: return "CWUA_ERROR_DEVICE_LOST";
  case CWUA_ERROR_INTERNAL: return "CWUA_ERROR_INTERNAL";
  }
  return "CWUA_ERROR_UNKNOWN";
}

/* ------------------------------------------------------------- waiting */
#ifdef __EMSCRIPTEN__
/* Under JSPI, wasm can only block below an export that JS called through
 * WebAssembly.promising (such as main). cwua_jspi.js (linked by cwuacc)
 * counts active promising calls; blocking with none active would trap with a
 * bare SuspendError, so report it clearly instead. */
EM_JS(int, cwua__js_can_block, (void), {
  return typeof cwuaPromisingDepth === 'undefined' || cwuaPromisingDepth > 0;
});
#endif

cwua_result rt_wait(cwua_context *c, WGPUFuture f) {
#ifdef __EMSCRIPTEN__
  if (!cwua__js_can_block()) {
    fprintf(stderr, "cwua: error: a blocking CWUA call (device-to-host copy, synchronize, event wait or first "
                    "launch of a kernel) was made outside main under JSPI, for example in an "
                    "emscripten_set_main_loop callback. Block only below main, or build with -sASYNCIFY.\n");
    abort();
  }
#endif
  WGPUFutureWaitInfo w = {f, 0};
  WGPUWaitStatus s = wgpuInstanceWaitAny(c->instance, 1, &w, UINT64_MAX);
  if (s == WGPUWaitStatus_Success) return CWUA_SUCCESS;
  /* An instance created without the TimedWaitAny feature only supports
   * zero timeouts: poll. */
  for (;;) {
    w.completed = 0;
    s = wgpuInstanceWaitAny(c->instance, 1, &w, 0);
    if (s == WGPUWaitStatus_Success) return CWUA_SUCCESS;
    if (s != WGPUWaitStatus_TimedOut) return rt_fail(CWUA_ERROR_INTERNAL, "wgpuInstanceWaitAny failed (%d)", (int)s);
    sched_yield();
  }
}

static void on_pop(WGPUPopErrorScopeStatus st, WGPUErrorType type, WGPUStringView msg, void *u1, void *u2) {
  cwua_context *c = u1;
  if (type == WGPUErrorType_NoError || st != WGPUPopErrorScopeStatus_Success) return;
  if (c->sticky != CWUA_SUCCESS) return; /* keep the first error */
  c->sticky = type == WGPUErrorType_OutOfMemory ? CWUA_ERROR_OUT_OF_MEMORY : CWUA_ERROR_VALIDATION;
  snprintf(c->sticky_msg, sizeof c->sticky_msg, "%.*s", (int)msg.length, msg.data);
  (void)u2;
}

void rt_push_scope(cwua_context *c) {
  wgpuDevicePushErrorScope(c->device, WGPUErrorFilter_OutOfMemory);
  wgpuDevicePushErrorScope(c->device, WGPUErrorFilter_Validation);
}

static void pop2(cwua_context *c, WGPUFuture out[2]) {
  WGPUPopErrorScopeCallbackInfo ci = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = on_pop;
  ci.userdata1 = c;
  out[0] = wgpuDevicePopErrorScope(c->device, ci);
  out[1] = wgpuDevicePopErrorScope(c->device, ci);
}

void rt_pop_scope_async(cwua_context *c) {
  if (c->npending + 2 > c->cap_pending) {
    size_t n = c->cap_pending ? 2 * c->cap_pending : 64;
    WGPUFuture *p = realloc(c->pending, n * sizeof *p);
    if (!p) { /* cannot track: wait now instead */
      WGPUFuture f[2];
      pop2(c, f);
      rt_wait(c, f[0]);
      rt_wait(c, f[1]);
      return;
    }
    c->pending = p;
    c->cap_pending = n;
  }
  pop2(c, c->pending + c->npending);
  c->npending += 2;
}

cwua_result rt_flush_errors(cwua_context *c) {
  for (size_t i = 0; i < c->npending; ++i) rt_wait(c, c->pending[i]);
  c->npending = 0;
  if (c->lost) return rt_fail(CWUA_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  if (c->sticky != CWUA_SUCCESS) {
    cwua_result r = rt_fail(c->sticky, "%s", c->sticky_msg);
    c->sticky = CWUA_SUCCESS;
    return r;
  }
  return CWUA_SUCCESS;
}

cwua_result rt_pop_scope_now(cwua_context *c, cwua_result on_error, const char *what) {
  /* Report earlier asynchronous errors first; they happened before this. */
  cwua_result r = rt_flush_errors(c);
  WGPUFuture f[2];
  pop2(c, f);
  rt_wait(c, f[0]);
  rt_wait(c, f[1]);
  if (r != CWUA_SUCCESS) return r;
  if (c->sticky != CWUA_SUCCESS) {
    r = rt_fail(c->sticky == CWUA_ERROR_OUT_OF_MEMORY ? CWUA_ERROR_OUT_OF_MEMORY : on_error, "%s: %s", what,
                c->sticky_msg);
    c->sticky = CWUA_SUCCESS;
  }
  return r;
}

/* ------------------------------------------------------------- contexts */
cwua_context *rt_current(cwua_result *r) {
  if (!tls_ctx)
    *r = rt_fail(CWUA_ERROR_NO_CONTEXT, "no current CWUA context on this thread (call cwua_init_default)");
  return tls_ctx;
}

void cwua_set_context(cwua_context *ctx) { tls_ctx = ctx; }
cwua_context *cwua_get_context(void) { return tls_ctx; }

static void on_lost(WGPUDevice const *d, WGPUDeviceLostReason reason, WGPUStringView msg, void *u1, void *u2) {
  cwua_context *c = u1;
  /* Destroyed counts as lost (someone destroyed the device under us) unless
   * cwua_context_destroy is doing it. */
  if (reason == WGPUDeviceLostReason_CallbackCancelled || c->destroying) return;
  c->lost = 1;
  snprintf(c->sticky_msg, sizeof c->sticky_msg, "%.*s", (int)msg.length, msg.data);
  (void)d; (void)u2;
}

#ifdef __EMSCRIPTEN__
/* wasm32: device addresses lie above the largest size linear memory can grow
 * to, where every access traps. */
static int reserve_va(cwua_context *c) {
  uint64_t max = ((uint64_t)emscripten_get_heap_max() + 0xffff) & ~(uint64_t)0xffff;
  uint64_t end = 0xffff0000u;
  if (max + ((uint64_t)64 << 20) > end) return 0; /* need at least 64 MiB of addresses */
  c->va_base = c->va_next = (uintptr_t)max;
  c->va_end = (uintptr_t)end;
  return 1;
}
static void release_va(cwua_context *c) { (void)c; }
#else
/* Address space for fake device pointers. 1 TiB is far more than any GPU
 * holds; MAP_NORESERVE costs nothing until touched, and it never is. */
#define RT_VA_SIZE ((uintptr_t)1 << 40)
static int reserve_va(cwua_context *c) {
  void *va = mmap(NULL, RT_VA_SIZE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (va == MAP_FAILED) return 0;
  c->va_base = c->va_next = (uintptr_t)va;
  c->va_end = c->va_base + RT_VA_SIZE;
  return 1;
}
static void release_va(cwua_context *c) { munmap((void *)c->va_base, RT_VA_SIZE); }
#endif

static cwua_result ctx_finish(cwua_context *c, cwua_context **out) {
  if (!reserve_va(c))
    return rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "cannot reserve address space for device pointers"
#ifdef __EMSCRIPTEN__
                   " (on wasm32 they live above the maximum memory size; build with -sMAXIMUM_MEMORY of 3GB or less)"
#endif
    );
  c->queue = wgpuDeviceGetQueue(c->device);
  c->limits = (WGPULimits)WGPU_LIMITS_INIT;
  wgpuDeviceGetLimits(c->device, &c->limits);
  c->immediates = wgpuInstanceHasWGSLLanguageFeature(c->instance, WGPUWGSLLanguageFeatureName_ImmediateAddressSpace) &&
                  c->limits.maxImmediateSize != WGPU_LIMIT_U32_UNDEFINED && c->limits.maxImmediateSize >= 16 &&
                  !getenv("CWUA_NO_IMMEDIATES");
  c->f16 = wgpuDeviceHasFeature(c->device, WGPUFeatureName_ShaderF16);
  c->std_uniform =
      wgpuInstanceHasWGSLLanguageFeature(c->instance, WGPUWGSLLanguageFeatureName_UniformBufferStandardLayout) &&
      !getenv("CWUA_NO_STD_UNIFORM");
  c->float32_filterable = wgpuDeviceHasFeature(c->device, WGPUFeatureName_Float32Filterable);
  pthread_mutex_init(&c->lock, NULL);
  tls_ctx = c;
  if (out) *out = c;
  return CWUA_SUCCESS;
}

typedef struct {
  int done;
  WGPUAdapter adapter;
  WGPUDevice device;
  char msg[512];
} rt_request;

static void on_adapter(WGPURequestAdapterStatus s, WGPUAdapter a, WGPUStringView m, void *u1, void *u2) {
  rt_request *q = u1;
  q->adapter = s == WGPURequestAdapterStatus_Success ? a : NULL;
  if (!q->adapter) snprintf(q->msg, sizeof q->msg, "%.*s", (int)m.length, m.data);
  (void)u2;
}
static void on_device(WGPURequestDeviceStatus s, WGPUDevice d, WGPUStringView m, void *u1, void *u2) {
  rt_request *q = u1;
  q->device = s == WGPURequestDeviceStatus_Success ? d : NULL;
  if (!q->device) snprintf(q->msg, sizeof q->msg, "%.*s", (int)m.length, m.data);
  (void)u2;
}

/* CWUA_ADAPTER=cpu on Linux: the prebuilt Dawn has no SwiftShader fallback
 * adapter, so point the Vulkan loader at Mesa's lavapipe driver instead.
 * Done once per process, before any instance exists. If the user already
 * chose Vulkan drivers, their choice stands. Returns 0 if neither applies. */
static int g_cpu_by_env;
static void choose_lavapipe(void) {
#ifdef __EMSCRIPTEN__
  return; /* the browser (or node) chooses its own drivers */
#endif
  if (getenv("VK_ICD_FILENAMES") || getenv("VK_DRIVER_FILES")) {
    g_cpu_by_env = 1;
    return;
  }
  static const char *const paths[] = {"/usr/share/vulkan/icd.d/lvp_icd.json",
                                      "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
                                      "/usr/local/share/vulkan/icd.d/lvp_icd.json",
                                      "/etc/vulkan/icd.d/lvp_icd.json", NULL};
  for (int i = 0; paths[i]; ++i)
    if (access(paths[i], R_OK) == 0) {
      setenv("VK_DRIVER_FILES", paths[i], 1);
      g_cpu_by_env = 1;
      return;
    }
}
static int select_lavapipe(void) {
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, choose_lavapipe);
  return g_cpu_by_env;
}

cwua_result cwua_init_default(cwua_context **out) {
  WGPURequestAdapterOptions ao = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
  ao.powerPreference = WGPUPowerPreference_HighPerformance;
  const char *sel = getenv("CWUA_ADAPTER");
  if (sel && *sel) {
    if (!strcasecmp(sel, "low-power")) ao.powerPreference = WGPUPowerPreference_LowPower;
    else if (!strcasecmp(sel, "cpu")) {
      if (!select_lavapipe()) ao.forceFallbackAdapter = 1;
    } else if (strcasecmp(sel, "high-performance"))
      return rt_fail(CWUA_ERROR_INVALID_VALUE, "CWUA_ADAPTER=%s: expected high-performance, low-power or cpu", sel);
  }

  cwua_context *c = calloc(1, sizeof *c);
  if (!c) return rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
  WGPUInstanceFeatureName feats[] = {WGPUInstanceFeatureName_TimedWaitAny};
  WGPUInstanceDescriptor id = WGPU_INSTANCE_DESCRIPTOR_INIT;
  id.requiredFeatureCount = 1;
  id.requiredFeatures = feats;
  c->instance = wgpuCreateInstance(&id);
  if (!c->instance) {
    free(c);
    return rt_fail(CWUA_ERROR_NO_DEVICE, "cannot create a WebGPU instance");
  }
  rt_request q = {0};
  WGPURequestAdapterCallbackInfo ac = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
  ac.mode = WGPUCallbackMode_WaitAnyOnly;
  ac.callback = on_adapter;
  ac.userdata1 = &q;
  rt_wait(c, wgpuInstanceRequestAdapter(c->instance, &ao, ac));
  if (!q.adapter) {
    wgpuInstanceRelease(c->instance);
    free(c);
    return rt_fail(CWUA_ERROR_NO_DEVICE, "no WebGPU adapter%s%s", q.msg[0] ? ": " : "", q.msg);
  }
  c->adapter = q.adapter;
  /* Dawn offers its Null backend when nothing else works; it accepts all
   * work and computes nothing. */
  WGPUAdapterInfo ainfo = WGPU_ADAPTER_INFO_INIT;
  wgpuAdapterGetInfo(c->adapter, &ainfo);
  WGPUBackendType backend = ainfo.backendType;
  wgpuAdapterInfoFreeMembers(ainfo);
  if (backend == WGPUBackendType_Null) {
    wgpuAdapterRelease(c->adapter);
    wgpuInstanceRelease(c->instance);
    free(c);
    return rt_fail(CWUA_ERROR_NO_DEVICE, "no WebGPU adapter (only Dawn's null backend is available)");
  }

  /* Ask for everything the adapter offers: more storage buffers per kernel,
   * larger bindings and buffers. */
  WGPULimits lim = WGPU_LIMITS_INIT;
  wgpuAdapterGetLimits(c->adapter, &lim);
  lim.nextInChain = NULL;
  WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
  dd.label = RT_SV("cwua");
  dd.requiredLimits = &lim;
  /* Request the optional features CWUA programs can use whenever they are
   * offered: f16, texture formats and their capabilities, and draw state. */
  static const WGPUFeatureName want[] = {
      WGPUFeatureName_ShaderF16,          WGPUFeatureName_Depth32FloatStencil8,
      WGPUFeatureName_TextureCompressionBC, WGPUFeatureName_TextureCompressionBCSliced3D,
      WGPUFeatureName_TextureCompressionETC2, WGPUFeatureName_TextureCompressionASTC,
      WGPUFeatureName_TextureCompressionASTCSliced3D, WGPUFeatureName_RG11B10UfloatRenderable,
      WGPUFeatureName_BGRA8UnormStorage,  WGPUFeatureName_Float32Filterable,
      WGPUFeatureName_Float32Blendable,   WGPUFeatureName_TextureFormatsTier1,
      WGPUFeatureName_TextureFormatsTier2, WGPUFeatureName_Unorm16TextureFormats,
      WGPUFeatureName_DepthClipControl,   WGPUFeatureName_IndirectFirstInstance,
      WGPUFeatureName_DualSourceBlending, WGPUFeatureName_ClipDistances};
  WGPUFeatureName dfeats[sizeof want / sizeof *want];
  size_t nfeats = 0;
  for (size_t i = 0; i < sizeof want / sizeof *want; ++i)
    if (wgpuAdapterHasFeature(c->adapter, want[i])) dfeats[nfeats++] = want[i];
  dd.requiredFeatureCount = nfeats;
  dd.requiredFeatures = dfeats;
  dd.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
  dd.deviceLostCallbackInfo.callback = on_lost;
  dd.deviceLostCallbackInfo.userdata1 = c;
  WGPURequestDeviceCallbackInfo dc = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
  dc.mode = WGPUCallbackMode_WaitAnyOnly;
  dc.callback = on_device;
  dc.userdata1 = &q;
  rt_wait(c, wgpuAdapterRequestDevice(c->adapter, &dd, dc));
  if (!q.device) {
    wgpuAdapterRelease(c->adapter);
    wgpuInstanceRelease(c->instance);
    free(c);
    return rt_fail(CWUA_ERROR_NO_DEVICE, "cannot create a WebGPU device: %s", q.msg);
  }
  c->device = q.device;
  c->owns_device = 1;
  if (getenv("CWUA_DEBUG")) {
    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    wgpuAdapterGetInfo(c->adapter, &info);
    fprintf(stderr, "cwua: adapter: %.*s (%.*s), backend %d, type %d\n", (int)info.device.length, info.device.data,
            (int)info.description.length, info.description.data, (int)info.backendType, (int)info.adapterType);
    wgpuAdapterInfoFreeMembers(info);
  }
  cwua_result r = ctx_finish(c, out);
  if (r != CWUA_SUCCESS) {
    wgpuDeviceRelease(c->device);
    wgpuAdapterRelease(c->adapter);
    wgpuInstanceRelease(c->instance);
    free(c);
  }
  return r;
}

cwua_result cwua_context_create(WGPUDevice device, cwua_context **out) {
  if (!device) return rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_context_create: device is NULL");
  cwua_context *c = calloc(1, sizeof *c);
  if (!c) return rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
  c->device = device;
  wgpuDeviceAddRef(device);
#ifdef __EMSCRIPTEN__
  /* emdawnwebgpu cannot return a device's instance; its futures can be
   * waited on with any instance, so use our own. */
  WGPUInstanceFeatureName feats[] = {WGPUInstanceFeatureName_TimedWaitAny};
  WGPUInstanceDescriptor id = WGPU_INSTANCE_DESCRIPTOR_INIT;
  id.requiredFeatureCount = 1;
  id.requiredFeatures = feats;
  c->instance = wgpuCreateInstance(&id);
#else
  c->adapter = wgpuDeviceGetAdapter(device);
  c->instance = wgpuAdapterGetInstance(c->adapter);
#endif
  cwua_result r = ctx_finish(c, out);
  if (r != CWUA_SUCCESS) {
    wgpuInstanceRelease(c->instance);
    if (c->adapter) wgpuAdapterRelease(c->adapter);
    wgpuDeviceRelease(c->device);
    free(c);
  }
  return r;
}

WGPUDevice cwua_context_get_device(cwua_context *c) { return c ? c->device : NULL; }

/* Serializes instance/device teardown across contexts. The NVIDIA Vulkan
 * driver (620.x) can deadlock when vkDestroyDevice runs concurrently on
 * several threads while Vulkan-using threads exit; serializing teardown
 * avoids it at negligible cost. */
static pthread_mutex_t teardown_lock = PTHREAD_MUTEX_INITIALIZER;

void cwua_context_destroy(cwua_context *c) {
  if (!c) return;
  cwua_context *prev = tls_ctx;
  tls_ctx = c;
  cwua_device_synchronize();
  tls_ctx = prev == c ? NULL : prev;
  pthread_mutex_lock(&teardown_lock);
  pthread_mutex_lock(&c->lock);
  c->destroying = 1;
  rt_release_render(c);
  rt_release_pipelines(c);
  rt_free_textures(c);
  rt_free_all(c);
  rt_free_staging(c);
  free(c->pending);
  wgpuQueueRelease(c->queue);
  if (c->owns_device) wgpuDeviceDestroy(c->device);
  wgpuDeviceRelease(c->device);
  if (c->adapter) wgpuAdapterRelease(c->adapter);
  wgpuInstanceRelease(c->instance);
  release_va(c);
  pthread_mutex_unlock(&c->lock);
  pthread_mutex_unlock(&teardown_lock);
  pthread_mutex_destroy(&c->lock);
  free(c);
}

/* ------------------------------------------------------------- sync */
static void on_done(WGPUQueueWorkDoneStatus s, WGPUStringView m, void *u1, void *u2) {
  (void)s; (void)m; (void)u1; (void)u2;
}

cwua_result cwua_device_synchronize(void) {
  cwua_result r = CWUA_SUCCESS;
  cwua_context *c = rt_current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  WGPUQueueWorkDoneCallbackInfo ci = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = on_done;
  r = rt_wait(c, wgpuQueueOnSubmittedWorkDone(c->queue, ci));
  if (r == CWUA_SUCCESS) r = rt_flush_errors(c);
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* ------------------------------------------------------------- frames */
#ifdef __EMSCRIPTEN__
EM_ASYNC_JS(void, cwua__js_wait_frame, (void), {
  await new Promise(function(r) {
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(function() { r(); });
    else setTimeout(r, 0);
  });
});
#endif

cwua_result cwua_wait_frame(void) {
#ifdef __EMSCRIPTEN__
  if (!cwua__js_can_block()) {
    fprintf(stderr, "cwua: error: cwua_wait_frame was called outside main under JSPI (for example in an "
                    "emscripten_set_main_loop callback, which is already called once per frame).\n");
    abort();
  }
  cwua__js_wait_frame();
#else
  cwua_context *c = tls_ctx;
  if (c) wgpuInstanceProcessEvents(c->instance);
#endif
  return CWUA_SUCCESS;
}
