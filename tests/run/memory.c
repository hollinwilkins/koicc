/* Copies, memset and the immediate error paths of the M1 runtime. */
#include "../include/check.h"
#include <string.h>

__compute__ cwua_workgroup_size(1, 1, 1)
void touch(int *p) { p[0] = 1; }

int main(void) {
  /* No context yet. */
  void *p;
  EXPECT(CWUA_ERROR_NO_CONTEXT, cwua_malloc(&p, 16));
  EXPECT(CWUA_ERROR_NO_CONTEXT, cwua_device_synchronize());
  OK(cwua_init_default(NULL));

  /* Unaligned byte copies, both directions, and device to device. */
  unsigned char src[37], back[37];
  for (int i = 0; i < 37; ++i) src[i] = (unsigned char)(i * 7 + 1);
  unsigned char *d, *e;
  OK(cwua_malloc((void **)&d, 64));
  OK(cwua_malloc((void **)&e, 64));
  OK(cwua_memset(d, 0xab, 64));
  OK(cwua_memcpy(d + 3, src, 37));
  OK(cwua_memcpy(back, d + 3, 37));
  CHECK(!memcmp(back, src, 37));
  unsigned char all[64];
  OK(cwua_memcpy(all, d, 64));
  CHECK(all[0] == 0xab && all[2] == 0xab && all[40] == 0xab && all[63] == 0xab);
  OK(cwua_memcpy(e + 1, d + 3, 37));
  OK(cwua_memcpy(back, e + 1, 37));
  CHECK(!memcmp(back, src, 37));
  OK(cwua_memset(e, 0, 64));
  OK(cwua_memcpy(all, e, 64));
  for (int i = 0; i < 64; ++i) CHECK(all[i] == 0);

  /* Host to host is a plain copy. */
  OK(cwua_memcpy(back, src, 37));

  /* Errors returned by the call itself. */
  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_memcpy(d + 60, src, 8));    /* overruns */
  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_free(d + 4));              /* not the start */
  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_memset(src, 0, 4));        /* host pointer */
  int host = 0;
  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_launch(touch, cwua_dim3_make(1, 1, 1), &host));
  CHECK(strstr(cwua_get_error_string(), "not a device pointer"));
  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_launch(touch, cwua_dim3_make(1, 1, 1), (int *)(d + 2)));
  CHECK(strstr(cwua_get_error_string(), "aligned"));
  EXPECT(CWUA_ERROR_LIMIT_EXCEEDED, cwua_launch(touch, cwua_dim3_make(1u << 30, 1, 1), (int *)d));
  OK(cwua_launch(touch, cwua_dim3_make(0, 1, 1), (int *)d)); /* empty grid */
  OK(cwua_device_synchronize());
  OK(cwua_free(d));
  OK(cwua_free(e));
  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_free(d)); /* double free */
  cwua_context_destroy(cwua_get_context());
  CHECK(cwua_get_context() == NULL);
  return 0;
}
