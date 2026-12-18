/* Copies, memset and the immediate error paths of the M1 runtime. */
#include "koitest.h"
#include <string.h>

__compute__ koi_workgroup_size(1, 1, 1)
void touch(int *p) { p[0] = 1; }

/* A kernel may spell its pointer parameters as koi_dptr: the same as T *. */
__compute__ koi_workgroup_size(64, 1, 1)
void dptr_scale(koi_dptr(float) out, koi_dptr(const float) in, float s) {
  out[koi_global_id.x] = in[koi_global_id.x] * s;
}

/* No current context. */
void test_memory_no_context(void) {
  koi_context *ctx = koi_get_context();
  koi_dptr(void) p;
  koi_set_context(NULL);
  EXPECT(KOI_ERROR_NO_CONTEXT, koi_malloc(&p, 16));
  EXPECT(KOI_ERROR_NO_CONTEXT, koi_device_synchronize());
  koi_set_context(ctx);
}

/* Unaligned byte copies, both directions, and device to device; memset;
 * host to host. */
void test_memory_copies(void) {
  unsigned char src[37], back[37];
  for (int i = 0; i < 37; ++i) src[i] = (unsigned char)(i * 7 + 1);
  koi_dptr(unsigned char) d, e;
  OK(koi_malloc(&d, 64));
  OK(koi_malloc(&e, 64));
  OK(koi_memset(d, 0xab, 64));
  OK(koi_memcpy(d + 3, src, 37));
  OK(koi_memcpy(back, d + 3, 37));
  CHECK(!memcmp(back, src, 37));
  unsigned char all[64];
  OK(koi_memcpy(all, d, 64));
  CHECK(all[0] == 0xab && all[2] == 0xab && all[40] == 0xab && all[63] == 0xab);
  OK(koi_memcpy(e + 1, d + 3, 37));
  OK(koi_memcpy(back, e + 1, 37));
  CHECK(!memcmp(back, src, 37));
  OK(koi_memset(e, 0, 64));
  OK(koi_memcpy(all, e, 64));
  for (int i = 0; i < 64; ++i) CHECK(all[i] == 0);

  /* Host to host is a plain copy. */
  OK(koi_memcpy(back, src, 37));
  OK(koi_free(d));
  OK(koi_free(e));
}

void test_memory_dptr_params(void) {
  float h[64], r[64];
  for (int i = 0; i < 64; ++i) h[i] = (float)i;
  koi_dptr(float) in, out;
  OK(koi_malloc(&in, sizeof h));
  OK(koi_malloc(&out, sizeof h));
  OK(koi_memcpy(in, h, sizeof h));
  OK(koi_launch(dptr_scale, koi_dim3_make(1, 1, 1), out, in, 3.0f));
  OK(koi_memcpy(r, out, sizeof r));
  for (int i = 0; i < 64; ++i) TEST_ASSERT_EQUAL_FLOAT(3.0f * i, r[i]);
  OK(koi_free(in));
  OK(koi_free(out));
}

/* koi_get_size gives back koi_malloc's size, odd sizes included. */
void test_memory_get_size(void) {
  koi_dptr(unsigned char) a, b;
  size_t size = 1;
  OK(koi_malloc(&a, 37));
  OK(koi_malloc(&b, 4096));
  OK(koi_get_size(a, &size));
  CHECK(size == 37);
  OK(koi_get_size(b, &size));
  CHECK(size == 4096);
  OK(koi_get_size(NULL, &size)); /* like koi_free(NULL) */
  CHECK(size == 0);
  size = 1;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_get_size(a + 4, &size)); /* not the start */
  CHECK(size == 0);
  unsigned char host[4];
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_get_size(host, &size));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_get_size(a, NULL));
  OK(koi_free(a));
  OK(koi_get_size(b, &size)); /* the others' are kept */
  CHECK(size == 4096);
  OK(koi_free(b));
}

/* Errors returned by the call itself. */
void test_memory_errors(void) {
  unsigned char src[8] = {0};
  koi_dptr(unsigned char) d;
  OK(koi_malloc(&d, 64));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_memcpy(d + 60, src, 8));    /* overruns */
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_free(d + 4));              /* not the start */
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_memset(src, 0, 4));        /* host pointer */
  int host = 0;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch(touch, koi_dim3_make(1, 1, 1), (koi_dptr(int))&host)); /* cast: past the compile-time check */
  CHECK(strstr(koi_get_error_string(), "not a device pointer"));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch(touch, koi_dim3_make(1, 1, 1), (koi_dptr(int))(d + 2)));
  CHECK(strstr(koi_get_error_string(), "aligned"));
  EXPECT(KOI_ERROR_LIMIT_EXCEEDED, koi_launch(touch, koi_dim3_make(0xffffffffu, 1, 1), (koi_dptr(int))d));
  OK(koi_launch(touch, koi_dim3_make(0, 1, 1), (koi_dptr(int))d)); /* empty grid */
  OK(koi_device_synchronize());
  OK(koi_free(d));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_free(d)); /* double free */
}
