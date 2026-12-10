/* The thread's pending command encoder: launches, uploads and device copies
 * recorded in order and submitted by the calls that need their results (or
 * cw_submit); the program's encoder (cw_set_command_encoder) and CWUA's
 * (cw_get_command_encoder); cw_get_buffer. On a CPU context the work runs
 * at once, with the same results. */
#include "cwtest.h"
#include <string.h>

__compute__ cw_workgroup_size(64, 1, 1)
void enc_add(unsigned *p, unsigned v, int n) {
  int i = cw_global_id.x;
  if (i < n) p[i] += v;
}

__compute__ cw_workgroup_size(64, 1, 1)
void enc_mul(unsigned *p, unsigned v, int n) {
  int i = cw_global_id.x;
  if (i < n) p[i] *= v;
}

enum { N = 256 };
static unsigned h[N], up[N];

static int on_host(void) { return cw_context_get_device(cw_get_context()) == NULL; }

/* Several launches with different arguments, uploads and device copies
 * between them: each sees everything recorded before it, and the read at
 * the end submits them. */
void test_encoders_order(void) {
  unsigned *d, *d2;
  OK(cw_malloc((void **)&d, sizeof h));
  OK(cw_malloc((void **)&d2, sizeof h));
  for (int i = 0; i < N; ++i) up[i] = (unsigned)i;
  OK(cw_memcpy(d, up, sizeof up));                              /* d = i */
  OK(cw_launch(enc_add, cw_dim3_make(N / 64, 1, 1), d, 3u, N)); /* i + 3 */
  OK(cw_launch(enc_mul, cw_dim3_make(N / 64, 1, 1), d, 2u, N)); /* 2i + 6 */
  OK(cw_memcpy(d2, d, sizeof h));                               /* device copy of 2i + 6 */
  for (int i = 0; i < N; ++i) up[i] = 1000;
  OK(cw_memcpy(d, up, sizeof up)); /* staged: up may change now */
  memset(up, 0, sizeof up);
  OK(cw_launch(enc_add, cw_dim3_make(N / 64, 1, 1), d, 1u, N));  /* 1001 */
  OK(cw_launch(enc_add, cw_dim3_make(N / 64, 1, 1), d2, 1u, N)); /* 2i + 7 */
  OK(cw_memset(d2 + N - 4, 0, 16));
  OK(cw_memcpy(h, d, sizeof h)); /* submits */
  for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(1001u, h[i]);
  OK(cw_memcpy(h, d2, sizeof h));
  for (int i = 0; i < N - 4; ++i) TEST_ASSERT_EQUAL_UINT(2u * i + 7, h[i]);
  for (int i = N - 4; i < N; ++i) TEST_ASSERT_EQUAL_UINT(0u, h[i]);
  OK(cw_submit()); /* nothing pending */
  OK(cw_device_synchronize());
  OK(cw_free(d));
  OK(cw_free(d2));
}

/* Unaligned uploads and copies submit, then merge their edges. */
void test_encoders_unaligned(void) {
  unsigned *d;
  unsigned char b[8] = {0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8};
  OK(cw_malloc((void **)&d, sizeof h));
  OK(cw_memset(d, 0, sizeof h));
  OK(cw_launch(enc_add, cw_dim3_make(N / 64, 1, 1), d, 0x01010101u, N));
  OK(cw_memcpy((char *)d + 1, b, 3));
  OK(cw_launch(enc_add, cw_dim3_make(N / 64, 1, 1), d, 1u, N));
  OK(cw_memcpy((char *)d + 6, (char *)d + 1, 3)); /* device to device, unaligned */
  OK(cw_memset((char *)d + 9, 0xff, 2));
  OK(cw_memcpy(h, d, 16));
  const unsigned char *p = (const unsigned char *)h;
  unsigned char want[16] = {0x02, 0xa1, 0xa2, 0xa3, 0x02, 0x01, 0xa1, 0xa2, 0xa3, 0xff, 0xff, 0x01, 0x02, 0x01, 0x01, 0x01};
  TEST_ASSERT_EQUAL_HEX8_ARRAY(want, p, 16);
  OK(cw_free(d));
}

/* cw_memcpy_async submits the copy, so its event can complete. */
void test_encoders_async(void) {
  unsigned *d;
  cw_event *e;
  OK(cw_malloc((void **)&d, sizeof h));
  for (int i = 0; i < N; ++i) up[i] = 7u * i;
  OK(cw_memcpy(d, up, sizeof up));
  OK(cw_launch(enc_add, cw_dim3_make(N / 64, 1, 1), d, 1u, N));
  OK(cw_memcpy_async(h, d, sizeof h, &e));
  OK(cw_event_wait(e));
  cw_event_destroy(e);
  for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(7u * i + 1, h[i]);
  OK(cw_launch(enc_add, cw_dim3_make(N / 64, 1, 1), d, 1u, N));
  OK(cw_memcpy_async(d, up, sizeof up, &e)); /* after the launch */
  OK(cw_event_wait(e));
  cw_event_destroy(e);
  OK(cw_memcpy(h, d, sizeof h));
  for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(7u * i, h[i]);
  OK(cw_free(d));
}

/* The submit limits: the work is submitted as it is recorded. */
void test_encoders_limits(void) {
  unsigned *d;
  OK(cw_malloc((void **)&d, sizeof h));
  OK(cw_memset(d, 0, sizeof h));
  OK(cw_set_submit_limits(1, 0));
  OK(cw_launch(enc_add, cw_dim3_make(N / 64, 1, 1), d, 2u, N));
  OK(cw_set_submit_limits(0, 64));
  OK(cw_memcpy(d, up, sizeof up));
  OK(cw_set_submit_limits(0, 0));
  OK(cw_memcpy(h, d, sizeof h));
  for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(up[i], h[i]);
  OK(cw_free(d));
}

/* The program's encoder: CWUA records into it and never submits it, so
 * cw_submit and the calls that need submitted work are errors while it is
 * current. cw_get_buffer gives the program's own commands the WebGPU
 * buffer of a device pointer. */
void test_encoders_program(void) {
  unsigned *d, *d2;
  cw_event *e;
  OK(cw_malloc((void **)&d, sizeof h));
  OK(cw_malloc((void **)&d2, sizeof h));
  for (int i = 0; i < N; ++i) up[i] = (unsigned)i;
  OK(cw_memcpy(d, up, sizeof up));
  OK(cw_memset(d2, 0, sizeof h));
  WGPUDevice dev = cw_context_get_device(cw_get_context());
  if (!dev) { /* CPU context */
    WGPUBuffer b;
    uint64_t off;
    EXPECT(CW_ERROR_UNSUPPORTED, cw_get_buffer(d, &b, &off));
    EXPECT(CW_ERROR_UNSUPPORTED, cw_set_command_encoder((WGPUCommandEncoder)1));
    CHECK(cw_get_command_encoder() == NULL);
    OK(cw_free(d));
    OK(cw_free(d2));
    return;
  }
  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, NULL);
  OK(cw_set_command_encoder(enc)); /* submits the pending upload first */
  CHECK(cw_get_command_encoder() == enc);
  EXPECT(CW_ERROR_INVALID_VALUE, cw_set_command_encoder(enc));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_submit());
  EXPECT(CW_ERROR_INVALID_VALUE, cw_memcpy(h, d, sizeof h));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_memcpy_async(h, d, sizeof h, &e));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_device_synchronize());
  EXPECT(CW_ERROR_INVALID_VALUE, cw_event_record(&e));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_memcpy((char *)d + 1, up, 3)); /* unaligned: would read */
  OK(cw_launch(enc_add, cw_dim3_make(N / 64, 1, 1), d, 10u, N)); /* i + 10 */
  WGPUBuffer sb, db;
  uint64_t so, dof;
  OK(cw_get_buffer(d + 8, &sb, &so));
  OK(cw_get_buffer(d2, &db, &dof));
  CHECK(so == 32);
  CHECK(dof == 0);
  wgpuCommandEncoderCopyBufferToBuffer(enc, sb, so, db, dof, 16 * sizeof(unsigned));
  OK(cw_launch(enc_mul, cw_dim3_make(N / 64, 1, 1), d2, 2u, N));
  OK(cw_set_command_encoder(NULL));
  CHECK(cw_get_command_encoder() != enc);
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
  wgpuQueueSubmit(wgpuDeviceGetQueue(dev), 1, &cb);
  wgpuCommandBufferRelease(cb);
  wgpuCommandEncoderRelease(enc);
  OK(cw_memcpy(h, d2, sizeof h));
  for (int i = 0; i < 16; ++i) TEST_ASSERT_EQUAL_UINT(2u * (i + 8 + 10), h[i]);
  for (int i = 16; i < N; ++i) TEST_ASSERT_EQUAL_UINT(0u, h[i]);
  WGPUBuffer b;
  uint64_t off;
  EXPECT(CW_ERROR_INVALID_VALUE, cw_get_buffer(h, &b, &off));
  OK(cw_free(d));
  OK(cw_free(d2));
}

/* The program's own commands in CWUA's pending encoder, in order with
 * CWUA's. */
void test_encoders_cwua_encoder(void) {
  unsigned *d, *d2;
  OK(cw_malloc((void **)&d, sizeof h));
  OK(cw_malloc((void **)&d2, sizeof h));
  for (int i = 0; i < N; ++i) up[i] = (unsigned)i;
  OK(cw_memcpy(d, up, sizeof up));
  OK(cw_memset(d2, 0, sizeof h));
  OK(cw_launch(enc_add, cw_dim3_make(N / 64, 1, 1), d, 1u, N));
  WGPUCommandEncoder enc = cw_get_command_encoder();
  if (enc) {
    WGPUBuffer sb, db;
    uint64_t so, dof;
    OK(cw_get_buffer(d, &sb, &so));
    OK(cw_get_buffer(d2, &db, &dof));
    wgpuCommandEncoderCopyBufferToBuffer(enc, sb, so, db, dof, sizeof h);
    CHECK(cw_get_command_encoder() == enc); /* still pending */
  } else {
    CHECK(on_host());
    OK(cw_memcpy(d2, d, sizeof h));
  }
  OK(cw_launch(enc_mul, cw_dim3_make(N / 64, 1, 1), d2, 3u, N));
  OK(cw_memcpy(h, d2, sizeof h));
  for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(3u * (i + 1), h[i]);
  OK(cw_free(d));
  OK(cw_free(d2));
}

/* An arena reset is recorded too (a device-side copy). */
__compute__ cw_workgroup_size(1, 1, 1)
void enc_arena_take(cw_arena_allocator a, unsigned *out) {
  unsigned *p = (unsigned *)cw_arena_alloc(a, 16);
  out[0] = p ? 1u : 0u;
}

void test_encoders_arena(void) {
  void *arena;
  unsigned *out;
  cw_arena_allocator a;
  size_t used;
  OK(cw_malloc(&arena, 64));
  OK(cw_malloc((void **)&out, 4));
  OK(cw_arena_allocator_create(arena, 64, &a));
  OK(cw_launch(enc_arena_take, cw_dim3_make(1, 1, 1), a, out));
  OK(cw_launch(enc_arena_take, cw_dim3_make(1, 1, 1), a, out));
  OK(cw_arena_allocator_reset(&a));
  OK(cw_launch(enc_arena_take, cw_dim3_make(1, 1, 1), a, out));
  OK(cw_arena_allocator_used(&a, &used)); /* submits */
  TEST_ASSERT_EQUAL_size_t(16, used);
  OK(cw_arena_allocator_destroy(&a));
  OK(cw_free(out));
  OK(cw_free(arena));
}
