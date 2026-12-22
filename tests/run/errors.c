#define _POSIX_C_SOURCE 200809L
/* Error paths not covered by memory.c: kernels the runtime cannot build,
 * asynchronous validation errors, limits, device loss, adapter selection.
 * Some kernels here are written by hand against the internal ABI. */
#include "koitest.h"
#include <koi.h>
#include <webgpu/webgpu.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void *state1, *state2, *state3, *state4, *state5, *state6;
static const koi__param one_buf[] = {{"p", KOI__PARAM_BUFFER, "u32", 4, 4, 0}};

static void launch(const koi__kernel *k, void *const *ptrs) {
  unsigned char args[256] = {0};
  koi__set_launch(koi_dim3_make(1, 1, 1));
  koi__launch(k, ptrs, args, NULL, NULL);
}

/* Sets or (VALUE NULL) unsets environment variable NAME, returning a copy
 * of its old value for restore_env. */
static char *set_env(const char *name, const char *value) {
  const char *old = getenv(name);
  char *saved = old ? strdup(old) : NULL;
  if (value) setenv(name, value, 1);
  else unsetenv(name);
  return saved;
}
static void restore_env(const char *name, char *saved) {
  set_env(name, saved);
  free(saved);
}

/* Adapter selection errors. */
void test_errors_adapter_selection(void) {
  char *adapter = set_env("KOI_ADAPTER", NULL);
  setenv("KOI_ADAPTER", "bogus", 1);
  EXPECT(KOI_ERROR_INVALID_VALUE, koiw_init(NULL));
#ifndef __EMSCRIPTEN__ /* browsers choose their own drivers and may have a CPU fallback */
  setenv("KOI_ADAPTER", "cpu", 1);
  char *drivers = set_env("VK_DRIVER_FILES", "/nonexistent/icd.json"); /* no Vulkan drivers at all */
  EXPECT(KOI_ERROR_NO_DEVICE, koiw_init(NULL));
  restore_env("VK_DRIVER_FILES", drivers);
#endif
  restore_env("KOI_ADAPTER", adapter);
  EXPECT(KOI_ERROR_INVALID_VALUE, koiw_context_create(NULL, NULL));
}

/* koi_init's backend choice: an order, KOI_BACKEND, and the default order
 * (native first, then WebGPU, OpenGL ES 2.0 and the CPU). */
void test_errors_backend_choice(void) {
  char *backend = set_env("KOI_BACKEND", NULL), *adapter = set_env("KOI_ADAPTER", NULL);
  koi_context *c;
  OK(koi_init((const koi_backend[]){KOI_BACKEND_CPU, KOI_BACKEND_NONE}, &c));
  CHECK(koi_context_get_backend(c) == KOI_BACKEND_CPU && koi_context_get_backend(NULL) == KOI_BACKEND_CPU);
  CHECK(!strcmp(koi_backend_name(KOI_BACKEND_CPU), "CPU"));
  koi_context_destroy(c);
  /* a backend this build lacks is skipped */
#ifdef __APPLE__
  koi_backend missing = KOI_BACKEND_VULKAN;
#else
  koi_backend missing = KOI_BACKEND_METAL;
#endif
  OK(koi_init((const koi_backend[]){missing, KOI_BACKEND_CPU, KOI_BACKEND_NONE}, &c));
  CHECK(koi_context_get_backend(c) == KOI_BACKEND_CPU);
  koi_context_destroy(c);
  EXPECT(KOI_ERROR_UNSUPPORTED, koi_init((const koi_backend[]){missing, KOI_BACKEND_NONE}, &c));
  /* the default: some backend starts, natively the native one when it can */
  OK(koi_init(NULL, &c));
  koi_backend b = koi_context_get_backend(c);
#if defined(__EMSCRIPTEN__)
  CHECK(b == KOI_BACKEND_WEBGPU || b == KOI_BACKEND_GLES20 || b == KOI_BACKEND_GLES30 || b == KOI_BACKEND_CPU);
#elif defined(__APPLE__)
  CHECK(b == KOI_BACKEND_METAL);
#else
  CHECK(b == KOI_BACKEND_VULKAN || b == KOI_BACKEND_WEBGPU || b == KOI_BACKEND_GLES20 || b == KOI_BACKEND_GLES30 || b == KOI_BACKEND_CPU);
#endif
  koi_context_destroy(c);
  /* KOI_BACKEND names one, and nothing else */
  setenv("KOI_BACKEND", "cpu", 1);
  OK(koi_init((const koi_backend[]){KOI_BACKEND_WEBGPU, KOI_BACKEND_NONE}, &c));
  CHECK(koi_context_get_backend(c) == KOI_BACKEND_CPU);
  koi_context_destroy(c);
  setenv("KOI_BACKEND", "bogus", 1);
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_init(NULL, &c));
  setenv("KOI_ADAPTER", "bogus", 1);
  unsetenv("KOI_BACKEND");
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_init(NULL, &c));
  restore_env("KOI_ADAPTER", adapter);
  restore_env("KOI_BACKEND", backend);
}

/* Kernels the runtime cannot build or launch, asynchronous validation
 * errors and limits, on one context. */
void test_errors_kernels_and_limits(void) {
  unsetenv("KOI_DUMP_WGSL"); /* the modules here are invalid on purpose */
  char *imm = set_env("KOI_NO_IMMEDIATES", "1"); /* the uniform-buffer path, for the validation case */
  koi_context *ctx;
  koi_result r = koiw_init(&ctx);
  restore_env("KOI_NO_IMMEDIATES", imm);
  OK(r);
  WGPULimits lim = WGPU_LIMITS_INIT;
  wgpuDeviceGetLimits(koiw_context_get_device(ctx), &lim);
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, 1024));
  koi_dptr(void) ptrs[64] = {d};

  /* WGSL the device rejects: KOI_ERROR_INVALID_KERNEL, now and every time. */
  koi__kernel bad = {KOI__ABI_VERSION, "bad", "errors.c", NULL, "", "  this is not WGSL;\n",
                      "struct CwArgs {\n  o0: u32,\n}\n", "", 0, "", 0, {1, 1, 1}, 1, one_buf, 16, 0, &state1, NULL, NULL, KOI__BK_WEBGPU};
  launch(&bad, ptrs);
  EXPECT(KOI_ERROR_INVALID_KERNEL, koi__take_launch_result());
  CHECK(strstr(koi_get_error_string(), "WGSL module rejected"));
  launch(&bad, ptrs);
  EXPECT(KOI_ERROR_INVALID_KERNEL, koi__take_launch_result());

  /* A dependency no link step resolved. */
  koi__kernel missing = {KOI__ABI_VERSION, "missing", "errors.c", NULL, "f_nowhere", "  f_nowhere();\n",
                          "struct CwArgs {\n  o0: u32,\n}\n", "", 0, "", 0, {1, 1, 1}, 1, one_buf, 16, 0, &state2, NULL, NULL, KOI__BK_WEBGPU};
  launch(&missing, ptrs);
  EXPECT(KOI_ERROR_INVALID_KERNEL, koi__take_launch_result());
  CHECK(strstr(koi_get_error_string(), "uses device items (f_nowhere) but no link step linked it"));

  /* Asynchronous validation error: the argument block is smaller than the
   * shader's uniform struct. Reported by the next synchronizing call, once.
   * (wgpu-native finds it only when the work is submitted, which aborts the
   * process there; Koi's own kernels never have it.) */
  koi__kernel small = {KOI__ABI_VERSION, "small", "errors.c", NULL, "", "  $b0$[koi_args.o0] = koi_args.x7;\n",
                        "struct CwArgs {\n  o0: u32, x1: u32, x2: u32, x3: u32,\n"
                        "  x4: u32, x5: u32, x6: u32, x7: u32,\n}\n",
                        "", 0, "", 0, {1, 1, 1}, 1, one_buf, 16, 0, &state3, NULL, NULL, KOI__BK_WEBGPU};
#ifndef KOI__WGPU_NATIVE
  launch(&small, ptrs);
  OK(koi__take_launch_result());
  EXPECT(KOI_ERROR_VALIDATION, koi_device_synchronize());
  OK(koi_device_synchronize());
#endif

  /* Too many distinct buffers for one kernel. */
  unsigned nb = lim.maxStorageBuffersPerShaderStage + 1;
  if (nb <= KOI__MAX_BINDINGS) {
    static koi__param many[KOI__MAX_BINDINGS];
    for (unsigned i = 0; i < nb; ++i) {
      many[i] = (koi__param){"p", KOI__PARAM_BUFFER, "u32", 4, 4, 4 * i};
      CHECK(koi_malloc(&ptrs[i], 16) == KOI_SUCCESS);
    }
    koi__kernel wide = {KOI__ABI_VERSION, "wide", "errors.c", NULL, "", "", "struct CwArgs {\n  o0: u32,\n}\n",
                         "", 0, "", 0, {1, 1, 1}, nb, many, 256, 0, &state4, NULL, NULL, KOI__BK_WEBGPU};
    launch(&wide, ptrs);
    EXPECT(KOI_ERROR_LIMIT_EXCEEDED, koi__take_launch_result());
    CHECK(strstr(koi_get_error_string(), "distinct buffers"));
    ptrs[0] = d;
  }

  /* Aliased arguments with different element types. */
  static const koi__param two[] = {{"a", KOI__PARAM_BUFFER, "u32", 4, 4, 0},
                                    {"b", KOI__PARAM_BUFFER, "f32", 4, 4, 4}};
  koi__kernel mixed = {KOI__ABI_VERSION, "mixed", "errors.c", NULL, "", "", "struct CwArgs {\n  o0: u32, o1: u32,\n}\n",
                        "", 0, "", 0, {1, 1, 1}, 2, two, 16, 0, &state5, NULL, NULL, KOI__BK_WEBGPU};
  koi_dptr(void) same[2] = {d, d + 4};
  launch(&mixed, same);
  EXPECT(KOI_ERROR_INVALID_VALUE, koi__take_launch_result());
  CHECK(strstr(koi_get_error_string(), "different element type"));

  /* Allocations: larger than any buffer, and larger than a binding. */
  koi_dptr(void) big;
  if (lim.maxBufferSize < (uint64_t)SIZE_MAX) {
    EXPECT(KOI_ERROR_LIMIT_EXCEEDED, koi_malloc(&big, (size_t)lim.maxBufferSize + 1));
  }
  if (lim.maxStorageBufferBindingSize < ((uint64_t)512 << 20) && lim.maxBufferSize > lim.maxStorageBufferBindingSize + 64) {
    OK(koi_malloc(&big, (size_t)lim.maxStorageBufferBindingSize + 64));
    koi_dptr(void) bp[1] = {big};
    launch(&small, bp);
    EXPECT(KOI_ERROR_LIMIT_EXCEEDED, koi__take_launch_result());
    CHECK(strstr(koi_get_error_string(), "can bind at most"));
    OK(koi_free(big));
  }

  /* No current context. */
  koi_set_context(NULL);
  launch(&small, ptrs);
  EXPECT(KOI_ERROR_NO_CONTEXT, koi__take_launch_result());
  koi_set_context(ctx);
  koi_context_destroy(ctx);
}

/* Device loss: every later call that touches the device reports it. */
void test_errors_device_loss(void) {
  koi_context *ctx;
  OK(koiw_init(&ctx));
  koi_dptr(unsigned) d;
  koi_dptr(void) big, ptrs[1];
  OK(koi_malloc(&d, 1024));
  ptrs[0] = d;
  wgpuDeviceDestroy(koiw_context_get_device(ctx));
  EXPECT(KOI_ERROR_DEVICE_LOST, koi_malloc(&big, 16));
  EXPECT(KOI_ERROR_DEVICE_LOST, koi_memcpy(d, ptrs, 4));
  koi__kernel k = {KOI__ABI_VERSION, "lost", "errors.c", NULL, "", "  $b0$[koi_args.o0] = 1u;\n",
                  "struct CwArgs {\n  o0: u32,\n}\n", "", 0, "", 0, {1, 1, 1}, 1, one_buf, 16, 0, &state6, NULL, NULL, KOI__BK_WEBGPU};
  launch(&k, ptrs);
  EXPECT(KOI_ERROR_DEVICE_LOST, koi__take_launch_result());
  EXPECT(KOI_ERROR_DEVICE_LOST, koi_device_synchronize());
  koi_context_destroy(ctx);
}

/* Hooks in a program built without KOI_HOOKS (as this one is): hook points
 * run their default bodies, and koi_hook_create is unsupported. */
__hook__ float err_hook(float x) { return x * 3.0f; }
__compute__ koi_workgroup_size(1, 1, 1) void err_hook_kernel(float *out) { out[0] = err_hook(2.0f); }

void test_errors_hooks_without_koi_hooks(void) {
  koi_context *c;
  OK(koi_init((const koi_backend[]){KOI_BACKEND_CPU, KOI_BACKEND_NONE}, &c));
  koi_dptr(float) d;
  OK(koi_malloc(&d, sizeof(float)));
  OK(koi_launch(err_hook_kernel, koi_dim3_make(1, 1, 1), d));
  float v = 0.0f;
  OK(koi_memcpy(&v, d, sizeof v));
  CHECK(v == 6.0f);
  koi_hook *h = NULL;
  koi_hook_error e;
  EXPECT(KOI_ERROR_UNSUPPORTED, koi_hook_create(err_hook, "float err_hook(float x) { return x; }", &h, &e));
  CHECK(h == NULL);
  CHECK(strstr(e.message, "KOI_HOOKS") != NULL);
  OK(koi_hook_bind(err_hook, NULL));
  OK(koi_free(d));
  koi_context_destroy(c);
}
