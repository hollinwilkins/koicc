/* The thread's pending command encoder: launches, uploads and device copies
 * recorded in order and submitted by the calls that need their results (or
 * koi_submit); the program's encoder (koi_set_command_encoder) and Koi's
 * (koi_get_command_encoder); koi_get_buffer. On a CPU context the work runs
 * at once, with the same results. */
#include "koitest.h"
#include <string.h>

__compute__ koi_workgroup_size(64, 1, 1)
void enc_add(unsigned *p, unsigned v, int n) {
  int i = koi_global_id.x;
  if (i < n) p[i] += v;
}

__compute__ koi_workgroup_size(64, 1, 1)
void enc_mul(unsigned *p, unsigned v, int n) {
  int i = koi_global_id.x;
  if (i < n) p[i] *= v;
}

enum { N = 256 };
static unsigned h[N], up[N];

static int on_host(void) { return koi_context_get_device(koi_get_context()) == NULL; }

/* Several launches with different arguments, uploads and device copies
 * between them: each sees everything recorded before it, and the read at
 * the end submits them. */
void test_encoders_order(void) {
  unsigned *d, *d2;
  OK(koi_malloc((void **)&d, sizeof h));
  OK(koi_malloc((void **)&d2, sizeof h));
  for (int i = 0; i < N; ++i) up[i] = (unsigned)i;
  OK(koi_memcpy(d, up, sizeof up));                              /* d = i */
  OK(koi_launch(enc_add, koi_dim3_make(N / 64, 1, 1), d, 3u, N)); /* i + 3 */
  OK(koi_launch(enc_mul, koi_dim3_make(N / 64, 1, 1), d, 2u, N)); /* 2i + 6 */
  OK(koi_memcpy(d2, d, sizeof h));                               /* device copy of 2i + 6 */
  for (int i = 0; i < N; ++i) up[i] = 1000;
  OK(koi_memcpy(d, up, sizeof up)); /* staged: up may change now */
  memset(up, 0, sizeof up);
  OK(koi_launch(enc_add, koi_dim3_make(N / 64, 1, 1), d, 1u, N));  /* 1001 */
  OK(koi_launch(enc_add, koi_dim3_make(N / 64, 1, 1), d2, 1u, N)); /* 2i + 7 */
  OK(koi_memset(d2 + N - 4, 0, 16));
  OK(koi_memcpy(h, d, sizeof h)); /* submits */
  for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(1001u, h[i]);
  OK(koi_memcpy(h, d2, sizeof h));
  for (int i = 0; i < N - 4; ++i) TEST_ASSERT_EQUAL_UINT(2u * i + 7, h[i]);
  for (int i = N - 4; i < N; ++i) TEST_ASSERT_EQUAL_UINT(0u, h[i]);
  OK(koi_submit()); /* nothing pending */
  OK(koi_device_synchronize());
  OK(koi_free(d));
  OK(koi_free(d2));
}

/* Unaligned uploads and copies submit, then merge their edges. */
void test_encoders_unaligned(void) {
  unsigned *d;
  unsigned char b[8] = {0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8};
  OK(koi_malloc((void **)&d, sizeof h));
  OK(koi_memset(d, 0, sizeof h));
  OK(koi_launch(enc_add, koi_dim3_make(N / 64, 1, 1), d, 0x01010101u, N));
  OK(koi_memcpy((char *)d + 1, b, 3));
  OK(koi_launch(enc_add, koi_dim3_make(N / 64, 1, 1), d, 1u, N));
  OK(koi_memcpy((char *)d + 6, (char *)d + 1, 3)); /* device to device, unaligned */
  OK(koi_memset((char *)d + 9, 0xff, 2));
  OK(koi_memcpy(h, d, 16));
  const unsigned char *p = (const unsigned char *)h;
  unsigned char want[16] = {0x02, 0xa1, 0xa2, 0xa3, 0x02, 0x01, 0xa1, 0xa2, 0xa3, 0xff, 0xff, 0x01, 0x02, 0x01, 0x01, 0x01};
  TEST_ASSERT_EQUAL_HEX8_ARRAY(want, p, 16);
  OK(koi_free(d));
}

/* koi_memcpy_async submits the copy, so its event can complete. */
void test_encoders_async(void) {
  unsigned *d;
  koi_event *e;
  OK(koi_malloc((void **)&d, sizeof h));
  for (int i = 0; i < N; ++i) up[i] = 7u * i;
  OK(koi_memcpy(d, up, sizeof up));
  OK(koi_launch(enc_add, koi_dim3_make(N / 64, 1, 1), d, 1u, N));
  OK(koi_memcpy_async(h, d, sizeof h, &e));
  OK(koi_event_wait(e));
  koi_event_destroy(e);
  for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(7u * i + 1, h[i]);
  OK(koi_launch(enc_add, koi_dim3_make(N / 64, 1, 1), d, 1u, N));
  OK(koi_memcpy_async(d, up, sizeof up, &e)); /* after the launch */
  OK(koi_event_wait(e));
  koi_event_destroy(e);
  OK(koi_memcpy(h, d, sizeof h));
  for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(7u * i, h[i]);
  OK(koi_free(d));
}

/* The submit limits: the work is submitted as it is recorded. */
void test_encoders_limits(void) {
  unsigned *d;
  OK(koi_malloc((void **)&d, sizeof h));
  OK(koi_memset(d, 0, sizeof h));
  OK(koi_set_submit_limit(1));
  OK(koi_launch(enc_add, koi_dim3_make(N / 64, 1, 1), d, 2u, N));
  OK(koi_memcpy(d, up, sizeof up));
  OK(koi_set_submit_limit(0));
  OK(koi_memcpy(h, d, sizeof h));
  for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(up[i], h[i]);
  OK(koi_free(d));
}

/* The program's encoder: Koi records into it and never submits it, so
 * koi_submit and the calls that need submitted work are errors while it is
 * current. koi_get_buffer gives the program's own commands the WebGPU
 * buffer of a device pointer. */
void test_encoders_program(void) {
  unsigned *d, *d2;
  koi_event *e;
  OK(koi_malloc((void **)&d, sizeof h));
  OK(koi_malloc((void **)&d2, sizeof h));
  for (int i = 0; i < N; ++i) up[i] = (unsigned)i;
  OK(koi_memcpy(d, up, sizeof up));
  OK(koi_memset(d2, 0, sizeof h));
  WGPUDevice dev = koi_context_get_device(koi_get_context());
  if (!dev) { /* CPU context */
    WGPUBuffer b;
    uint64_t off;
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_get_buffer(d, &b, &off));
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_set_command_encoder((WGPUCommandEncoder)1));
    CHECK(koi_get_command_encoder() == NULL);
    OK(koi_free(d));
    OK(koi_free(d2));
    return;
  }
  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, NULL);
  OK(koi_set_command_encoder(enc)); /* submits the pending upload first */
  CHECK(koi_get_command_encoder() == enc);
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_set_command_encoder(enc));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_submit());
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_memcpy(h, d, sizeof h));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_memcpy_async(h, d, sizeof h, &e));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_device_synchronize());
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_event_record(&e));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_memcpy((char *)d + 1, up, 3)); /* unaligned: would read */
  OK(koi_launch(enc_add, koi_dim3_make(N / 64, 1, 1), d, 10u, N)); /* i + 10 */
  WGPUBuffer sb, db;
  uint64_t so, dof;
  OK(koi_get_buffer(d + 8, &sb, &so));
  OK(koi_get_buffer(d2, &db, &dof));
  CHECK(so == 32);
  CHECK(dof == 0);
  wgpuCommandEncoderCopyBufferToBuffer(enc, sb, so, db, dof, 16 * sizeof(unsigned));
  OK(koi_launch(enc_mul, koi_dim3_make(N / 64, 1, 1), d2, 2u, N));
  OK(koi_set_command_encoder(NULL));
  CHECK(koi_get_command_encoder() != enc);
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
  wgpuQueueSubmit(wgpuDeviceGetQueue(dev), 1, &cb);
  wgpuCommandBufferRelease(cb);
  wgpuCommandEncoderRelease(enc);
  OK(koi_memcpy(h, d2, sizeof h));
  for (int i = 0; i < 16; ++i) TEST_ASSERT_EQUAL_UINT(2u * (i + 8 + 10), h[i]);
  for (int i = 16; i < N; ++i) TEST_ASSERT_EQUAL_UINT(0u, h[i]);
  WGPUBuffer b;
  uint64_t off;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_get_buffer(h, &b, &off));
  OK(koi_free(d));
  OK(koi_free(d2));
}

/* The program's own commands in Koi's pending encoder, in order with
 * Koi's. */
void test_encoders_koi_encoder(void) {
  unsigned *d, *d2;
  OK(koi_malloc((void **)&d, sizeof h));
  OK(koi_malloc((void **)&d2, sizeof h));
  for (int i = 0; i < N; ++i) up[i] = (unsigned)i;
  OK(koi_memcpy(d, up, sizeof up));
  OK(koi_memset(d2, 0, sizeof h));
  OK(koi_launch(enc_add, koi_dim3_make(N / 64, 1, 1), d, 1u, N));
  WGPUCommandEncoder enc = koi_get_command_encoder();
  if (enc) {
    WGPUBuffer sb, db;
    uint64_t so, dof;
    OK(koi_get_buffer(d, &sb, &so));
    OK(koi_get_buffer(d2, &db, &dof));
    wgpuCommandEncoderCopyBufferToBuffer(enc, sb, so, db, dof, sizeof h);
    CHECK(koi_get_command_encoder() == enc); /* still pending */
  } else {
    CHECK(on_host());
    OK(koi_memcpy(d2, d, sizeof h));
  }
  OK(koi_launch(enc_mul, koi_dim3_make(N / 64, 1, 1), d2, 3u, N));
  OK(koi_memcpy(h, d2, sizeof h));
  for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(3u * (i + 1), h[i]);
  OK(koi_free(d));
  OK(koi_free(d2));
}

/* An arena reset is recorded too (a device-side copy). */
__compute__ koi_workgroup_size(1, 1, 1)
void enc_arena_take(koi_arena_allocator a, unsigned *out) {
  unsigned *p = (unsigned *)koi_arena_alloc(a, 16);
  out[0] = p ? 1u : 0u;
}

void test_encoders_arena(void) {
  void *arena;
  unsigned *out;
  koi_arena_allocator a;
  size_t used;
  OK(koi_malloc(&arena, 64));
  OK(koi_malloc((void **)&out, 4));
  OK(koi_arena_allocator_create(arena, 64, &a));
  OK(koi_launch(enc_arena_take, koi_dim3_make(1, 1, 1), a, out));
  OK(koi_launch(enc_arena_take, koi_dim3_make(1, 1, 1), a, out));
  OK(koi_arena_allocator_reset(&a));
  OK(koi_launch(enc_arena_take, koi_dim3_make(1, 1, 1), a, out));
  OK(koi_arena_allocator_used(&a, &used)); /* submits */
  TEST_ASSERT_EQUAL_size_t(16, used);
  OK(koi_arena_allocator_destroy(&a));
  OK(koi_free(out));
  OK(koi_free(arena));
}
