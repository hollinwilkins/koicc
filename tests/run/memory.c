/* Copies, memset and the immediate error paths of the M1 runtime. */
#include "cwtest.h"
#include <string.h>

__compute__ cw_workgroup_size(1, 1, 1)
void touch(int *p) { p[0] = 1; }

/* No current context. */
void test_memory_no_context(void) {
  cw_context *ctx = cw_get_context();
  void *p;
  cw_set_context(NULL);
  EXPECT(CW_ERROR_NO_CONTEXT, cw_malloc(&p, 16));
  EXPECT(CW_ERROR_NO_CONTEXT, cw_device_synchronize());
  cw_set_context(ctx);
}

/* Unaligned byte copies, both directions, and device to device; memset;
 * host to host. */
void test_memory_copies(void) {
  unsigned char src[37], back[37];
  for (int i = 0; i < 37; ++i) src[i] = (unsigned char)(i * 7 + 1);
  unsigned char *d, *e;
  OK(cw_malloc((void **)&d, 64));
  OK(cw_malloc((void **)&e, 64));
  OK(cw_memset(d, 0xab, 64));
  OK(cw_memcpy(d + 3, src, 37));
  OK(cw_memcpy(back, d + 3, 37));
  CHECK(!memcmp(back, src, 37));
  unsigned char all[64];
  OK(cw_memcpy(all, d, 64));
  CHECK(all[0] == 0xab && all[2] == 0xab && all[40] == 0xab && all[63] == 0xab);
  OK(cw_memcpy(e + 1, d + 3, 37));
  OK(cw_memcpy(back, e + 1, 37));
  CHECK(!memcmp(back, src, 37));
  OK(cw_memset(e, 0, 64));
  OK(cw_memcpy(all, e, 64));
  for (int i = 0; i < 64; ++i) CHECK(all[i] == 0);

  /* Host to host is a plain copy. */
  OK(cw_memcpy(back, src, 37));
  OK(cw_free(d));
  OK(cw_free(e));
}

/* Errors returned by the call itself. */
void test_memory_errors(void) {
  unsigned char src[8] = {0}, *d;
  OK(cw_malloc((void **)&d, 64));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_memcpy(d + 60, src, 8));    /* overruns */
  EXPECT(CW_ERROR_INVALID_VALUE, cw_free(d + 4));              /* not the start */
  EXPECT(CW_ERROR_INVALID_VALUE, cw_memset(src, 0, 4));        /* host pointer */
  int host = 0;
  EXPECT(CW_ERROR_INVALID_VALUE, cw_launch(touch, cw_dim3_make(1, 1, 1), &host));
  CHECK(strstr(cw_get_error_string(), "not a device pointer"));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_launch(touch, cw_dim3_make(1, 1, 1), (int *)(d + 2)));
  CHECK(strstr(cw_get_error_string(), "aligned"));
  EXPECT(CW_ERROR_LIMIT_EXCEEDED, cw_launch(touch, cw_dim3_make(1u << 30, 1, 1), (int *)d));
  OK(cw_launch(touch, cw_dim3_make(0, 1, 1), (int *)d)); /* empty grid */
  OK(cw_device_synchronize());
  OK(cw_free(d));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_free(d)); /* double free */
}
