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
_Thread_local const cw_uint3 __cw_builtin_global_id;
_Thread_local const cw_uint3 __cw_builtin_local_id;
_Thread_local const cw_uint3 __cw_builtin_workgroup_id;
_Thread_local const cw_uint3 __cw_builtin_num_workgroups;
_Thread_local const unsigned __cw_builtin_local_index;
_Thread_local const unsigned __cw_builtin_vertex_index;
_Thread_local const unsigned __cw_builtin_instance_index;
_Thread_local const cw_float4 __cw_builtin_frag_coord;
_Thread_local const _Bool __cw_builtin_front_facing;
_Thread_local const unsigned __cw_builtin_sample_index;
_Thread_local const unsigned __cw_builtin_sample_mask;

static _Thread_local char cw__tls_msg[2048];
static _Thread_local cw_context *cw__tls_ctx;

/* ------------------------------------------------------------- errors */
cw_result cw__fail(cw_result r, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(cw__tls_msg, sizeof cw__tls_msg, fmt, ap);
  va_end(ap);
  return r;
}

const char *cw_get_error_string(void) { return cw__tls_msg; }

const char *cw_result_name(cw_result r) {
  switch (r) {
  case CW_SUCCESS: return "CW_SUCCESS";
  case CW_NOT_READY: return "CW_NOT_READY";
  case CW_ERROR_INVALID_VALUE: return "CW_ERROR_INVALID_VALUE";
  case CW_ERROR_OUT_OF_MEMORY: return "CW_ERROR_OUT_OF_MEMORY";
  case CW_ERROR_NO_CONTEXT: return "CW_ERROR_NO_CONTEXT";
  case CW_ERROR_NO_DEVICE: return "CW_ERROR_NO_DEVICE";
  case CW_ERROR_LIMIT_EXCEEDED: return "CW_ERROR_LIMIT_EXCEEDED";
  case CW_ERROR_UNSUPPORTED: return "CW_ERROR_UNSUPPORTED";
  case CW_ERROR_INVALID_KERNEL: return "CW_ERROR_INVALID_KERNEL";
  case CW_ERROR_VALIDATION: return "CW_ERROR_VALIDATION";
  case CW_ERROR_DEVICE_LOST: return "CW_ERROR_DEVICE_LOST";
  case CW_ERROR_INTERNAL: return "CW_ERROR_INTERNAL";
  }
  return "CW_ERROR_UNKNOWN";
}

/* ------------------------------------------------------------- waiting */
#ifdef __EMSCRIPTEN__
/* Under JSPI, wasm can only block below an export that JS called through
 * WebAssembly.promising (such as main). cwua_jspi.js (linked by cwuacc)
 * counts active promising calls; blocking with none active would trap with a
 * bare SuspendError, so report it clearly instead. */
EM_JS(int, cw__js_can_block, (void), {
  return typeof cwPromisingDepth === 'undefined' || cwPromisingDepth > 0;
});
#endif

cw_result cw__wait(cw_context *c, WGPUFuture f) {
#ifdef __EMSCRIPTEN__
  if (!cw__js_can_block()) {
    fprintf(stderr, "cwua: error: a blocking CWUA call (device-to-host copy, synchronize, event wait or first "
                    "launch of a kernel) was made outside main under JSPI, for example in an "
                    "emscripten_set_main_loop callback. Block only below main, or build with -sASYNCIFY.\n");
    abort();
  }
#endif
  WGPUFutureWaitInfo w = {f, 0};
  WGPUWaitStatus s = wgpuInstanceWaitAny(c->instance, 1, &w, UINT64_MAX);
  if (s == WGPUWaitStatus_Success) return CW_SUCCESS;
  /* An instance created without the TimedWaitAny feature only supports
   * zero timeouts: poll. */
  for (;;) {
    w.completed = 0;
    s = wgpuInstanceWaitAny(c->instance, 1, &w, 0);
    if (s == WGPUWaitStatus_Success) return CW_SUCCESS;
    if (s != WGPUWaitStatus_TimedOut) return cw__fail(CW_ERROR_INTERNAL, "wgpuInstanceWaitAny failed (%d)", (int)s);
    sched_yield();
  }
}

static void cw__on_pop(WGPUPopErrorScopeStatus st, WGPUErrorType type, WGPUStringView msg, void *u1, void *u2) {
  cw_context *c = u1;
  if (type == WGPUErrorType_NoError || st != WGPUPopErrorScopeStatus_Success) return;
  if (c->sticky != CW_SUCCESS) return; /* keep the first error */
  c->sticky = type == WGPUErrorType_OutOfMemory ? CW_ERROR_OUT_OF_MEMORY : CW_ERROR_VALIDATION;
  snprintf(c->sticky_msg, sizeof c->sticky_msg, "%.*s", (int)msg.length, msg.data);
  (void)u2;
}

void cw__push_scope(cw_context *c) {
  wgpuDevicePushErrorScope(c->device, WGPUErrorFilter_OutOfMemory);
  wgpuDevicePushErrorScope(c->device, WGPUErrorFilter_Validation);
}

static void cw__pop2(cw_context *c, WGPUFuture out[2]) {
  WGPUPopErrorScopeCallbackInfo ci = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = cw__on_pop;
  ci.userdata1 = c;
  out[0] = wgpuDevicePopErrorScope(c->device, ci);
  out[1] = wgpuDevicePopErrorScope(c->device, ci);
}

void cw__pop_scope_async(cw_context *c) {
  if (c->npending + 2 > c->cap_pending) {
    size_t n = c->cap_pending ? 2 * c->cap_pending : 64;
    WGPUFuture *p = realloc(c->pending, n * sizeof *p);
    if (!p) { /* cannot track: wait now instead */
      WGPUFuture f[2];
      cw__pop2(c, f);
      cw__wait(c, f[0]);
      cw__wait(c, f[1]);
      return;
    }
    c->pending = p;
    c->cap_pending = n;
  }
  cw__pop2(c, c->pending + c->npending);
  c->npending += 2;
}

cw_result cw__flush_errors(cw_context *c) {
  for (size_t i = 0; i < c->npending; ++i) cw__wait(c, c->pending[i]);
  c->npending = 0;
  if (c->lost) return cw__fail(CW_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  if (c->sticky != CW_SUCCESS) {
    cw_result r = cw__fail(c->sticky, "%s", c->sticky_msg);
    c->sticky = CW_SUCCESS;
    return r;
  }
  return CW_SUCCESS;
}

cw_result cw__pop_scope_now(cw_context *c, cw_result on_error, const char *cw__what) {
  /* Report earlier asynchronous errors first; they happened before this. */
  cw_result r = cw__flush_errors(c);
  WGPUFuture f[2];
  cw__pop2(c, f);
  cw__wait(c, f[0]);
  cw__wait(c, f[1]);
  if (r != CW_SUCCESS) return r;
  if (c->sticky != CW_SUCCESS) {
    r = cw__fail(c->sticky == CW_ERROR_OUT_OF_MEMORY ? CW_ERROR_OUT_OF_MEMORY : on_error, "%s: %s", cw__what,
                c->sticky_msg);
    c->sticky = CW_SUCCESS;
  }
  return r;
}

/* ------------------------------------------------------------- contexts */
cw_context *cw__current(cw_result *r) {
  if (!cw__tls_ctx)
    *r = cw__fail(CW_ERROR_NO_CONTEXT, "no current CWUA context on this thread (call cw_init_default)");
  return cw__tls_ctx;
}

void cw_set_context(cw_context *ctx) { cw__tls_ctx = ctx; }
cw_context *cw_get_context(void) { return cw__tls_ctx; }

static void cw__on_lost(WGPUDevice const *d, WGPUDeviceLostReason reason, WGPUStringView msg, void *u1, void *u2) {
  cw_context *c = u1;
  /* Destroyed counts as lost (someone destroyed the device under us) unless
   * cw_context_destroy is doing it. */
  if (reason == WGPUDeviceLostReason_CallbackCancelled || c->destroying) return;
  c->lost = 1;
  snprintf(c->sticky_msg, sizeof c->sticky_msg, "%.*s", (int)msg.length, msg.data);
  (void)d; (void)u2;
}

#ifdef __EMSCRIPTEN__
/* wasm32: device addresses lie above the largest size linear memory can grow
 * to, where every access traps. */
static int cw__reserve_va(cw_context *c) {
  uint64_t max = ((uint64_t)emscripten_get_heap_max() + 0xffff) & ~(uint64_t)0xffff;
  uint64_t end = 0xffff0000u;
  if (max + ((uint64_t)64 << 20) > end) return 0; /* need at least 64 MiB of addresses */
  c->va_base = c->va_next = (uintptr_t)max;
  c->va_end = (uintptr_t)end;
  return 1;
}
static void cw__release_va(cw_context *c) { (void)c; }
#else
/* Address space for fake device pointers. 1 TiB is far more than any GPU
 * holds; MAP_NORESERVE costs nothing until touched, and it never is. */
#define CW__VA_SIZE ((uintptr_t)1 << 40)
static int cw__reserve_va(cw_context *c) {
  void *va = mmap(NULL, CW__VA_SIZE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (va == MAP_FAILED) return 0;
  c->va_base = c->va_next = (uintptr_t)va;
  c->va_end = c->va_base + CW__VA_SIZE;
  return 1;
}
static void cw__release_va(cw_context *c) { munmap((void *)c->va_base, CW__VA_SIZE); }
#endif

static cw_result cw__ctx_finish(cw_context *c, cw_context **out) {
  if (!cw__reserve_va(c))
    return cw__fail(CW_ERROR_OUT_OF_MEMORY, "cannot reserve address space for device pointers"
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
  cw__tls_ctx = c;
  if (out) *out = c;
  return CW_SUCCESS;
}

typedef struct {
  int done;
  WGPUAdapter adapter;
  WGPUDevice device;
  char msg[512];
} cw__request;

static void cw__on_adapter(WGPURequestAdapterStatus s, WGPUAdapter a, WGPUStringView m, void *u1, void *u2) {
  cw__request *q = u1;
  q->adapter = s == WGPURequestAdapterStatus_Success ? a : NULL;
  if (!q->adapter) snprintf(q->msg, sizeof q->msg, "%.*s", (int)m.length, m.data);
  (void)u2;
}
static void cw__on_device(WGPURequestDeviceStatus s, WGPUDevice d, WGPUStringView m, void *u1, void *u2) {
  cw__request *q = u1;
  q->device = s == WGPURequestDeviceStatus_Success ? d : NULL;
  if (!q->device) snprintf(q->msg, sizeof q->msg, "%.*s", (int)m.length, m.data);
  (void)u2;
}

/* CWUA_ADAPTER=cpu on Linux: the prebuilt Dawn has no SwiftShader fallback
 * adapter, so point the Vulkan loader at Mesa's lavapipe driver instead.
 * Done once per process, before any instance exists. If the user already
 * chose Vulkan drivers, their choice stands. Returns 0 if neither applies. */
static int cw__cpu_by_env;
static void cw__choose_lavapipe(void) {
#ifdef __EMSCRIPTEN__
  return; /* the browser (or node) chooses its own drivers */
#endif
  if (getenv("VK_ICD_FILENAMES") || getenv("VK_DRIVER_FILES")) {
    cw__cpu_by_env = 1;
    return;
  }
  static const char *const paths[] = {"/usr/share/vulkan/icd.d/lvp_icd.json",
                                      "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
                                      "/usr/local/share/vulkan/icd.d/lvp_icd.json",
                                      "/etc/vulkan/icd.d/lvp_icd.json", NULL};
  for (int i = 0; paths[i]; ++i)
    if (access(paths[i], R_OK) == 0) {
      setenv("VK_DRIVER_FILES", paths[i], 1);
      cw__cpu_by_env = 1;
      return;
    }
}
static int cw__select_lavapipe(void) {
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, cw__choose_lavapipe);
  return cw__cpu_by_env;
}

cw_result cw_init_default(cw_context **out) {
  WGPURequestAdapterOptions ao = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
  ao.powerPreference = WGPUPowerPreference_HighPerformance;
  const char *sel = getenv("CWUA_ADAPTER");
  if (sel && *sel) {
    if (!strcasecmp(sel, "low-power")) ao.powerPreference = WGPUPowerPreference_LowPower;
    else if (!strcasecmp(sel, "cpu")) {
      if (!cw__select_lavapipe()) ao.forceFallbackAdapter = 1;
    } else if (strcasecmp(sel, "high-performance"))
      return cw__fail(CW_ERROR_INVALID_VALUE, "CWUA_ADAPTER=%s: expected high-performance, low-power or cpu", sel);
  }

  cw_context *c = calloc(1, sizeof *c);
  if (!c) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  WGPUInstanceFeatureName feats[] = {WGPUInstanceFeatureName_TimedWaitAny};
  WGPUInstanceDescriptor id = WGPU_INSTANCE_DESCRIPTOR_INIT;
  id.requiredFeatureCount = 1;
  id.requiredFeatures = feats;
  c->instance = wgpuCreateInstance(&id);
  if (!c->instance) {
    free(c);
    return cw__fail(CW_ERROR_NO_DEVICE, "cannot create a WebGPU instance");
  }
  cw__request q = {0};
  WGPURequestAdapterCallbackInfo ac = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
  ac.mode = WGPUCallbackMode_WaitAnyOnly;
  ac.callback = cw__on_adapter;
  ac.userdata1 = &q;
  cw__wait(c, wgpuInstanceRequestAdapter(c->instance, &ao, ac));
  if (!q.adapter) {
    wgpuInstanceRelease(c->instance);
    free(c);
    return cw__fail(CW_ERROR_NO_DEVICE, "no WebGPU adapter%s%s", q.msg[0] ? ": " : "", q.msg);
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
    return cw__fail(CW_ERROR_NO_DEVICE, "no WebGPU adapter (only Dawn's null backend is available)");
  }

  /* Ask for everything the adapter offers: more storage buffers per kernel,
   * larger bindings and buffers. */
  WGPULimits lim = WGPU_LIMITS_INIT;
  wgpuAdapterGetLimits(c->adapter, &lim);
  lim.nextInChain = NULL;
  WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
  dd.label = CW__SV("cwua");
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
  dd.deviceLostCallbackInfo.callback = cw__on_lost;
  dd.deviceLostCallbackInfo.userdata1 = c;
  WGPURequestDeviceCallbackInfo dc = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
  dc.mode = WGPUCallbackMode_WaitAnyOnly;
  dc.callback = cw__on_device;
  dc.userdata1 = &q;
  cw__wait(c, wgpuAdapterRequestDevice(c->adapter, &dd, dc));
  if (!q.device) {
    wgpuAdapterRelease(c->adapter);
    wgpuInstanceRelease(c->instance);
    free(c);
    return cw__fail(CW_ERROR_NO_DEVICE, "cannot create a WebGPU device: %s", q.msg);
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
  cw_result r = cw__ctx_finish(c, out);
  if (r != CW_SUCCESS) {
    wgpuDeviceRelease(c->device);
    wgpuAdapterRelease(c->adapter);
    wgpuInstanceRelease(c->instance);
    free(c);
  }
  return r;
}

cw_result cw_context_create(WGPUDevice device, cw_context **out) {
  if (!device) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_context_create: device is NULL");
  cw_context *c = calloc(1, sizeof *c);
  if (!c) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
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
  cw_result r = cw__ctx_finish(c, out);
  if (r != CW_SUCCESS) {
    wgpuInstanceRelease(c->instance);
    if (c->adapter) wgpuAdapterRelease(c->adapter);
    wgpuDeviceRelease(c->device);
    free(c);
  }
  return r;
}

WGPUDevice cw_context_get_device(cw_context *c) { return c ? c->device : NULL; }

/* Serializes instance/device teardown across contexts. The NVIDIA Vulkan
 * driver (620.x) can deadlock when vkDestroyDevice runs concurrently on
 * several threads while Vulkan-using threads exit; serializing teardown
 * avoids it at negligible cost. */
static pthread_mutex_t cw__teardown_lock = PTHREAD_MUTEX_INITIALIZER;

void cw_context_destroy(cw_context *c) {
  if (!c) return;
  cw_context *prev = cw__tls_ctx;
  cw__tls_ctx = c;
  cw_device_synchronize();
  cw__tls_ctx = prev == c ? NULL : prev;
  pthread_mutex_lock(&cw__teardown_lock);
  pthread_mutex_lock(&c->lock);
  c->destroying = 1;
  cw__release_render(c);
  cw__release_pipelines(c);
  cw__free_textures(c);
  cw__free_all(c);
  cw__free_staging(c);
  free(c->pending);
  wgpuQueueRelease(c->queue);
  if (c->owns_device) wgpuDeviceDestroy(c->device);
  wgpuDeviceRelease(c->device);
  if (c->adapter) wgpuAdapterRelease(c->adapter);
  wgpuInstanceRelease(c->instance);
  cw__release_va(c);
  pthread_mutex_unlock(&c->lock);
  pthread_mutex_unlock(&cw__teardown_lock);
  pthread_mutex_destroy(&c->lock);
  free(c);
}

/* ------------------------------------------------------------- sync */
static void cw__on_done(WGPUQueueWorkDoneStatus s, WGPUStringView m, void *u1, void *u2) {
  (void)s; (void)m; (void)u1; (void)u2;
}

cw_result cw_device_synchronize(void) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  WGPUQueueWorkDoneCallbackInfo ci = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = cw__on_done;
  r = cw__wait(c, wgpuQueueOnSubmittedWorkDone(c->queue, ci));
  if (r == CW_SUCCESS) r = cw__flush_errors(c);
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* ------------------------------------------------------------- frames */
#ifdef __EMSCRIPTEN__
EM_ASYNC_JS(void, cw__js_wait_frame, (void), {
  await new Promise(function(r) {
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(function() { r(); });
    else setTimeout(r, 0);
  });
});
#endif

cw_result cw_wait_frame(void) {
#ifdef __EMSCRIPTEN__
  if (!cw__js_can_block()) {
    fprintf(stderr, "cwua: error: cw_wait_frame was called outside main under JSPI (for example in an "
                    "emscripten_set_main_loop callback, which is already called once per frame).\n");
    abort();
  }
  cw__js_wait_frame();
#else
  cw_context *c = cw__tls_ctx;
  if (c) wgpuInstanceProcessEvents(c->instance);
#endif
  return CW_SUCCESS;
}
