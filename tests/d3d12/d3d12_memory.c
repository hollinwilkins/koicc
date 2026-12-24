/* Direct3D 12 contexts and memory (M31's first pull request): the tests run
 * with KOI_BACKEND=d3d12, on vkd3d-proton (the RTX 2080's driver, and
 * lavapipe: KOI_ADAPTER=cpu, with KOI_D3D12_SHADER_MODEL=6.6, I31.1), and
 * with KOI_MEMORY=copy, staged as on discrete GPUs. Kernels: d3d12_compute.c. */
#include "koitest.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

__compute__ koi_workgroup_size(1, 1, 1)
void d3d12_touch(int *p) { p[0] = 1; }

void test_d3d12_memory_context(void) {
  CHECK(koitest_d3d12());
  koi_context *c = koi_get_context();
  CHECK(koi_context_get_backend(c) == KOI_BACKEND_D3D12);
  CHECK(!strcmp(koi_backend_name(KOI_BACKEND_D3D12), "Direct3D 12"));
  CHECK(koid12_context_get_device(c) != NULL);
  CHECK(koid12_context_get_queue(c) != NULL);
  koi_limits l;
  OK(koi_context_get_limits(c, &l));
  CHECK(l.max_buffer_size >= ((uint64_t)1 << 31));
  CHECK(l.max_workgroup_invocations == 1024);
  /* A second context on the same device, made and destroyed. */
  koi_context *c2;
  OK(koid12_init(&c2));
  CHECK(koid12_context_get_device(c2) != NULL);
  koi_context_destroy(c2);
  koi_set_context(c);
}

/* Unaligned byte copies, both directions, device to device, within one
 * allocation; memset; host to host. */
void test_d3d12_memory_copies(void) {
  unsigned char src[37], back[37], all[64];
  for (int i = 0; i < 37; ++i) src[i] = (unsigned char)(i * 7 + 1);
  koi_dptr(unsigned char) d, e;
  OK(koi_malloc(&d, 64));
  OK(koi_malloc(&e, 64));
  OK(koi_memset(d, 0xab, 64));
  OK(koi_memcpy(d + 3, src, 37));
  OK(koi_memcpy(back, d + 3, 37));
  CHECK(!memcmp(back, src, 37));
  OK(koi_memcpy(all, d, 64));
  CHECK(all[0] == 0xab && all[2] == 0xab && all[40] == 0xab && all[63] == 0xab);
  OK(koi_memcpy(e + 1, d + 3, 37));
  OK(koi_memcpy(back, e + 1, 37));
  CHECK(!memcmp(back, src, 37));
  OK(koi_memcpy(d + 40, d + 3, 20)); /* within one allocation */
  OK(koi_memcpy(back, d + 40, 20));
  CHECK(!memcmp(back, src, 20));
  OK(koi_memset(e, 0, 64));
  OK(koi_memcpy(all, e, 64));
  for (int i = 0; i < 64; ++i) CHECK(all[i] == 0);
  OK(koi_memcpy(back, src, 37)); /* host to host */
  OK(koi_free(d));
  OK(koi_free(e));
}

/* Copies larger than a staging buffer's first size, queued behind each
 * other without a wait between them. */
void test_d3d12_memory_large(void) {
  enum { N = 3 << 20 };
  unsigned *h = malloc(N * 4), *r = malloc(N * 4);
  CHECK(h && r);
  for (unsigned i = 0; i < N; ++i) h[i] = i * 2654435761u;
  koi_dptr(unsigned) a, b;
  OK(koi_malloc(&a, (size_t)N * 4));
  OK(koi_malloc(&b, (size_t)N * 4));
  OK(koi_memcpy(a, h, (size_t)N * 4));
  OK(koi_memcpy(b, a, (size_t)N * 4));
  OK(koi_memset(a, 0, (size_t)N * 4));
  OK(koi_memcpy(b + 5, h, 4)); /* one word, after the big copy */
  OK(koi_memcpy(r, b, (size_t)N * 4));
  CHECK(r[5] == h[0]);
  r[5] = h[5];
  CHECK(!memcmp(r, h, (size_t)N * 4));
  OK(koi_memcpy(r, a, 4096));
  for (int i = 0; i < 1024; ++i) CHECK(r[i] == 0);
  OK(koi_free(a));
  OK(koi_free(b));
  free(h);
  free(r);
}

/* Pointers: a slot each, at 4 GiB steps, never a host address; freed
 * slots are reused; bad pointers are errors. */
void test_d3d12_memory_pointers(void) {
  enum { M = 200 };
  koi_dptr(int) p[M];
  for (int i = 0; i < M; ++i) {
    OK(koi_malloc(&p[i], 16 + i));
    CHECK(((uintptr_t)p[i] & 0xffffffffu) == 0);
    OK(koi_memcpy(p[i], &i, sizeof i));
  }
  for (int i = 0; i < M; ++i) {
    int v = -1;
    OK(koi_memcpy(&v, p[i], sizeof v));
    CHECK(v == i);
  }
  int x = 0;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_free(p[3] + 1));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_memcpy(p[3], &x, 64)); /* past its end */
  void *buf;
  uint64_t off;
  OK(koid12_get_buffer(p[7] + 2, &buf, &off));
  CHECK(buf != NULL && off == 8);
  EXPECT(KOI_ERROR_INVALID_VALUE, koid12_get_buffer(&x, &buf, &off));
  for (int i = 0; i < M; ++i) OK(koi_free(p[i]));
  for (int i = 0; i < 8; ++i) {
    OK(koid12_malloc(&p[i], 4));
    OK(koi_memset(p[i], i, 4));
  }
  OK(koi_device_synchronize());
  for (int i = 0; i < 8; ++i) OK(koid12_free(p[i]));
}

/* Host access: in place on unified memory, through the program's buffer
 * otherwise. */
void test_d3d12_memory_host_access(void) {
  enum { N = 1024 };
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, N * 4));
  unsigned h[N], tmp[N];
  for (unsigned i = 0; i < N; ++i) h[i] = i + 100;
  OK(koi_memcpy(d, h, sizeof h));
  void *out = NULL;
  size_t need = 0;
  OK(koi_host_acquire(d, sizeof h, KOI_HOST_READ | KOI_HOST_WRITE, tmp, sizeof tmp, &out, &need));
  unsigned *u = out;
  CHECK(u[0] == 100 && u[N - 1] == N + 99);
  u[1] = 7;
  OK(koi_host_release(d, out, sizeof h, KOI_HOST_WRITE));
  unsigned v = 0;
  OK(koi_memcpy(&v, d + 1, 4));
  CHECK(v == 7);
  OK(koi_free(d));
}

/* Events, and asynchronous copies in each direction. */
void test_d3d12_memory_events(void) {
  enum { N = 1 << 16 };
  static unsigned h[N], back[N];
  for (unsigned i = 0; i < N; ++i) h[i] = i ^ 0x5a5a5a5au;
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, sizeof h));
  koi_event *e;
  OK(koi_memcpy_async(d, h, sizeof h, &e));
  OK(koi_event_wait(e));
  koi_event_destroy(e);
  OK(koi_memcpy_async(back, d, sizeof back, &e));
  koi_result q = koi_event_query(e);
  CHECK(q == KOI_SUCCESS || q == KOI_NOT_READY);
  OK(koi_event_wait(e));
  OK(koi_event_query(e));
  koi_event_destroy(e);
  CHECK(!memcmp(back, h, sizeof h));
  OK(koi_event_record(&e));
  OK(koi_event_wait(e));
  koi_event_destroy(e);
  OK(koi_free(d));
}

/* A kernel writes an allocation; one given a NULL pointer writes nowhere
 * (slot 0 is a null view). */
void test_d3d12_memory_kernel(void) {
  koi_dptr(int) p;
  OK(koi_malloc(&p, 4));
  OK(koi_memset(p, 0, 4));
  OK(koi_launch(d3d12_touch, koi_dim3_make(1, 1, 1), p));
  int h = 0;
  OK(koi_memcpy(&h, p, 4));
  TEST_ASSERT_EQUAL_INT(1, h);
  koi_dptr(int) null = NULL;
  OK(koi_launch(d3d12_touch, koi_dim3_make(1, 1, 1), null));
  OK(koi_device_synchronize());
  OK(koi_free(p));
}
