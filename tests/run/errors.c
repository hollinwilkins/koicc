#define _POSIX_C_SOURCE 200809L
/* Error paths not covered by memory.c: kernels the runtime cannot build,
 * asynchronous validation errors, limits, device loss, adapter selection.
 * Some kernels here are written by hand against the internal ABI. */
#include "../include/check.h"
#include <cwua/internal.h>
#include <webgpu/webgpu.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void *state1, *state2, *state3, *state4, *state5;
static const cw__param one_buf[] = {{"p", CW__PARAM_BUFFER, "u32", 4, 4, 0}};

static void launch(const cw__kernel *k, void *const *ptrs) {
  unsigned char args[256] = {0};
  cw__set_launch(cw_dim3_make(1, 1, 1));
  cw__launch(k, ptrs, args, NULL);
}

int main(void) {
  unsetenv("CWUA_DUMP_WGSL"); /* the modules here are invalid on purpose */
  /* Adapter selection errors. */
  setenv("CWUA_ADAPTER", "bogus", 1);
  EXPECT(CW_ERROR_INVALID_VALUE, cw_init_default(NULL));
#ifndef __EMSCRIPTEN__ /* browsers choose their own drivers and may have a CPU fallback */
  setenv("CWUA_ADAPTER", "cpu", 1);
  setenv("VK_DRIVER_FILES", "/nonexistent/icd.json", 1); /* no Vulkan drivers at all */
  EXPECT(CW_ERROR_NO_DEVICE, cw_init_default(NULL));
  unsetenv("VK_DRIVER_FILES");
#endif
  unsetenv("CWUA_ADAPTER");
  EXPECT(CW_ERROR_INVALID_VALUE, cw_context_create(NULL, NULL));

  setenv("CWUA_NO_IMMEDIATES", "1", 1); /* the uniform-buffer path, for the validation case */
  cw_context *ctx;
  OK(cw_init_default(&ctx));
  WGPULimits lim = WGPU_LIMITS_INIT;
  wgpuDeviceGetLimits(cw_context_get_device(ctx), &lim);
  unsigned *d;
  OK(cw_malloc((void **)&d, 1024));
  void *ptrs[64] = {d};

  /* WGSL the device rejects: CW_ERROR_INVALID_KERNEL, now and every time. */
  cw__kernel bad = {CW__ABI_VERSION, "bad", "errors.c", "", "  this is not WGSL;\n",
                      "struct CwArgs {\n  o0: u32,\n}\n", "", 0, "", 0, {1, 1, 1}, 1, one_buf, 16, 0, &state1};
  launch(&bad, ptrs);
  EXPECT(CW_ERROR_INVALID_KERNEL, cw__take_launch_result());
  CHECK(strstr(cw_get_error_string(), "WGSL module rejected"));
  launch(&bad, ptrs);
  EXPECT(CW_ERROR_INVALID_KERNEL, cw__take_launch_result());

  /* A dependency nobody registered. */
  cw__kernel missing = {CW__ABI_VERSION, "missing", "errors.c", "f_nowhere", "  f_nowhere();\n",
                          "struct CwArgs {\n  o0: u32,\n}\n", "", 0, "", 0, {1, 1, 1}, 1, one_buf, 16, 0, &state2};
  launch(&missing, ptrs);
  EXPECT(CW_ERROR_INVALID_KERNEL, cw__take_launch_result());
  CHECK(strstr(cw_get_error_string(), "f_nowhere is not registered"));

  /* Asynchronous validation error: the argument block is smaller than the
   * shader's uniform struct. Reported by the next synchronizing call, once. */
  cw__kernel small = {CW__ABI_VERSION, "small", "errors.c", "", "  $b0$[cw_args.o0] = cw_args.x7;\n",
                        "struct CwArgs {\n  o0: u32, x1: u32, x2: u32, x3: u32,\n"
                        "  x4: u32, x5: u32, x6: u32, x7: u32,\n}\n",
                        "", 0, "", 0, {1, 1, 1}, 1, one_buf, 16, 0, &state3};
  launch(&small, ptrs);
  OK(cw__take_launch_result());
  EXPECT(CW_ERROR_VALIDATION, cw_device_synchronize());
  OK(cw_device_synchronize());

  /* Too many distinct buffers for one kernel. */
  unsigned nb = lim.maxStorageBuffersPerShaderStage + 1;
  if (nb <= CW__MAX_BINDINGS) {
    static cw__param many[CW__MAX_BINDINGS];
    for (unsigned i = 0; i < nb; ++i) {
      many[i] = (cw__param){"p", CW__PARAM_BUFFER, "u32", 4, 4, 4 * i};
      CHECK(cw_malloc(&ptrs[i], 16) == CW_SUCCESS);
    }
    cw__kernel wide = {CW__ABI_VERSION, "wide", "errors.c", "", "", "struct CwArgs {\n  o0: u32,\n}\n",
                         "", 0, "", 0, {1, 1, 1}, nb, many, 256, 0, &state4};
    launch(&wide, ptrs);
    EXPECT(CW_ERROR_LIMIT_EXCEEDED, cw__take_launch_result());
    CHECK(strstr(cw_get_error_string(), "distinct buffers"));
    ptrs[0] = d;
  }

  /* Aliased arguments with different element types. */
  static const cw__param two[] = {{"a", CW__PARAM_BUFFER, "u32", 4, 4, 0},
                                    {"b", CW__PARAM_BUFFER, "f32", 4, 4, 4}};
  cw__kernel mixed = {CW__ABI_VERSION, "mixed", "errors.c", "", "", "struct CwArgs {\n  o0: u32, o1: u32,\n}\n",
                        "", 0, "", 0, {1, 1, 1}, 2, two, 16, 0, &state5};
  void *same[2] = {d, d + 4};
  launch(&mixed, same);
  EXPECT(CW_ERROR_INVALID_VALUE, cw__take_launch_result());
  CHECK(strstr(cw_get_error_string(), "different element type"));

  /* Allocations: larger than any buffer, and larger than a binding. */
  void *big;
  if (lim.maxBufferSize < (uint64_t)SIZE_MAX) {
    EXPECT(CW_ERROR_LIMIT_EXCEEDED, cw_malloc(&big, (size_t)lim.maxBufferSize + 1));
  }
  if (lim.maxStorageBufferBindingSize < ((uint64_t)512 << 20) && lim.maxBufferSize > lim.maxStorageBufferBindingSize + 64) {
    OK(cw_malloc(&big, (size_t)lim.maxStorageBufferBindingSize + 64));
    void *bp[1] = {big};
    launch(&small, bp);
    EXPECT(CW_ERROR_LIMIT_EXCEEDED, cw__take_launch_result());
    CHECK(strstr(cw_get_error_string(), "can bind at most"));
    OK(cw_free(big));
  }

  /* No current context. */
  cw_set_context(NULL);
  launch(&small, ptrs);
  EXPECT(CW_ERROR_NO_CONTEXT, cw__take_launch_result());
  cw_set_context(ctx);

  /* Device loss: every later call that touches the device reports it. */
  wgpuDeviceDestroy(cw_context_get_device(ctx));
  EXPECT(CW_ERROR_DEVICE_LOST, cw_malloc(&big, 16));
  EXPECT(CW_ERROR_DEVICE_LOST, cw_memcpy(d, ptrs, 4));
  launch(&small, ptrs);
  EXPECT(CW_ERROR_DEVICE_LOST, cw__take_launch_result());
  EXPECT(CW_ERROR_DEVICE_LOST, cw_device_synchronize());
  cw_context_destroy(ctx);
  return 0;
}
