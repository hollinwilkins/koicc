/* koitest.h - Unity assertions for Koi calls, for the runtime tests.
 *
 * A test is a Unity test function, void test_<file>[_<case>](void).
 * tests/unity/gen_cases.py finds them, and tests/unity/runner.c runs them
 * with a context the tests share (made current in setUp), unless the binary
 * gives each test its own (errors, threads). */
#ifndef CWTEST_H
#define CWTEST_H
#include <koi.h>
#include <stdio.h>
#include <string.h>
#include "unity.h"

/* Fails the test if a Koi call does not return the expected result. */
#define EXPECT(expected, call)                                                              \
  do {                                                                                      \
    koi_result r_ = (call);                                                                  \
    if (r_ != (expected)) {                                                                 \
      char m_[1024];                                                                        \
      snprintf(m_, sizeof m_, "%s returned %s, expected %s: %s", #call, koi_result_name(r_), \
               koi_result_name(expected), koi_get_error_string());                            \
      TEST_FAIL_MESSAGE(m_);                                                                \
    }                                                                                       \
  } while (0)
#define OK(call) EXPECT(KOI_SUCCESS, call)
#define CHECK(cond) TEST_ASSERT_MESSAGE(cond, #cond)

#ifdef KOI_VULKAN
#  include <dlfcn.h>
/* The Vulkan loader, where Koi finds it (NULL if none). */
static inline void *koitest_vulkan_loader(void) {
#  ifdef __APPLE__
  static const char *const names[] = {"libvulkan.1.dylib", "/opt/homebrew/lib/libvulkan.1.dylib",
                                      "/usr/local/lib/libvulkan.1.dylib", NULL};
#  else
  static const char *const names[] = {"libvulkan.so.1", NULL};
#  endif
  void *lib = NULL;
  for (int i = 0; names[i] && !lib; ++i) lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
  return lib;
}
#endif

/* The current context's backend. */
static inline int koitest_webgpu(void) {
#ifdef KOI_WEBGPU
  return koiw_context_get_device(koi_get_context()) != NULL;
#else
  return 0;
#endif
}
static inline int koitest_vulkan(void) {
#ifdef KOI_VULKAN
  return koiv_context_get_device(koi_get_context()) != VK_NULL_HANDLE;
#else
  return 0;
#endif
}
static inline int koitest_metal(void) {
#ifdef KOI_METAL
  return koim_context_get_device(koi_get_context()) != NULL;
#else
  return 0;
#endif
}
/* An OpenGL ES 2.0 or 3.0 context (koitest_gles30: 3.0). */
static inline int koitest_gles20(void) {
  koi_backend b = koi_context_get_backend(NULL);
  return b == KOI_BACKEND_GLES20 || b == KOI_BACKEND_GLES30;
}
static inline int koitest_gles30(void) { return koi_context_get_backend(NULL) == KOI_BACKEND_GLES30; }
static inline int koitest_d3d12(void) { return koi_context_get_backend(NULL) == KOI_BACKEND_D3D12; }
static inline int koitest_d3d11(void) { return koi_context_get_backend(NULL) == KOI_BACKEND_D3D11; }
static inline int koitest_cpu(void) {
  return !koitest_webgpu() && !koitest_vulkan() && !koitest_metal() && !koitest_d3d12() && !koitest_d3d11();
}
/* CALL, a launch, succeeds, or the test is skipped when a Direct3D 12 device
 * lacks a feature of the kernel's (vkd3d-proton on lavapipe has shader
 * model 6.0: no 16-bit types or doubles), or on Direct3D 11 when the kernel
 * uses what shader model 5.0 hasn't (16-bit and 64-bit types). */
#define KOITEST_OK_UNLESS_D3D12_LACKS(call)                                                        \
  do {                                                                                             \
    koi_result koitest_r_ = (call);                                                                \
    if (koitest_r_ == KOI_ERROR_UNSUPPORTED && koitest_d3d12() && strstr(koi_get_error_string(), "lacks")) \
      TEST_IGNORE_MESSAGE(koi_get_error_string());                                                 \
    if (koitest_r_ == KOI_ERROR_UNSUPPORTED && koitest_d3d11() &&                                  \
        strstr(koi_get_error_string(), "not available on Direct3D 11"))                            \
      TEST_IGNORE_MESSAGE(koi_get_error_string());                                                 \
    OK(koitest_r_);                                                                                \
  } while (0)
/* Skips the test unless the context is a WebGPU one. */
#define KOITEST_WEBGPU_ONLY(what)                                                                  \
  do {                                                                                             \
    if (!koitest_webgpu()) TEST_IGNORE_MESSAGE(what " needs a WebGPU context");                    \
  } while (0)
#endif
