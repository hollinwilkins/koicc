/* Direct3D 11 contexts and memory (M32's first pull request): the tests run
 * with KOI_BACKEND=d3d11, on DXVK (the RTX 2080's driver, and lavapipe:
 * KOI_ADAPTER=cpu). D3D11 can't map DEFAULT buffers, so memory is always
 * staged. Kernels come with the SM 5.0 emitter (the second pull request). */
#include "koitest.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

__compute__ koi_workgroup_size(1, 1, 1)
void d3d11_touch(int *p) { p[0] = 1; }

void test_d3d11_memory_context(void) {
  CHECK(koitest_d3d11());
  koi_context *c = koi_get_context();
  CHECK(koi_context_get_backend(c) == KOI_BACKEND_D3D11);
  CHECK(!strcmp(koi_backend_name(KOI_BACKEND_D3D11), "Direct3D 11"));
  void *dev = koid11_context_get_device(c), *imm = koid11_context_get_context(c);
  CHECK(dev != NULL && imm != NULL);
  /* A second context of Koi's own, made and destroyed. */
  koi_context *c2;
  OK(koid11_init(&c2));
  CHECK(koid11_context_get_device(c2) != NULL);
  koi_context_destroy(c2);
  /* One on the first context's device (as a program's would be), with and
   * without its immediate context given. */
  OK(koid11_context_create(dev, imm, &c2));
  CHECK(koid11_context_get_device(c2) == dev && koid11_context_get_context(c2) == imm);
  koi_set_context(c2);
  koi_dptr(int) p;
  int v = 42, back = 0;
  OK(koi_malloc(&p, 4));
  OK(koi_memcpy(p, &v, 4));
  OK(koi_memcpy(&back, p, 4));
  CHECK(back == 42);
  OK(koi_free(p));
  koi_context_destroy(c2);
  OK(koid11_context_create(dev, NULL, &c2));
  CHECK(koid11_context_get_context(c2) == imm);
  koi_context_destroy(c2);
  EXPECT(KOI_ERROR_INVALID_VALUE, koid11_context_create(NULL, NULL, &c2));
  koi_set_context(c);
}

/* Unaligned byte copies, both directions, device to device, within one
 * allocation; memset; host to host. */
void test_d3d11_memory_copies(void) {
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

/* Copies larger than the first staging buffer, queued behind each other
 * without a wait between them. */
void test_d3d11_memory_large(void) {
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

/* Pointers: never a host address; bad pointers are errors; the buffer
 * behind one; the size limit. */
void test_d3d11_memory_pointers(void) {
  enum { M = 200 };
  koi_dptr(int) p[M];
  for (int i = 0; i < M; ++i) {
    OK(koi_malloc(&p[i], 16 + i));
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
  OK(koid11_get_buffer(p[7] + 2, &buf, &off));
  CHECK(buf != NULL && off == 8);
  EXPECT(KOI_ERROR_INVALID_VALUE, koid11_get_buffer(&x, &buf, &off));
  for (int i = 0; i < M; ++i) OK(koi_free(p[i]));
  for (int i = 0; i < 8; ++i) {
    OK(koid11_malloc(&p[i], 4));
    OK(koi_memset(p[i], i, 4));
  }
  OK(koi_device_synchronize());
  for (int i = 0; i < 8; ++i) OK(koid11_free(p[i]));
  koi_dptr(char) big;
  EXPECT(KOI_ERROR_LIMIT_EXCEEDED, koi_malloc(&big, ((size_t)1 << 29) + 4));
}

/* Host access: always through the program's buffer. */
void test_d3d11_memory_host_access(void) {
  enum { N = 1024 };
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, N * 4));
  unsigned h[N], tmp[N];
  for (unsigned i = 0; i < N; ++i) h[i] = i + 100;
  OK(koi_memcpy(d, h, sizeof h));
  void *out = NULL;
  size_t need = 0;
  EXPECT(KOI_ERROR_BUFFER_TOO_SMALL, koi_host_acquire(d, sizeof h, KOI_HOST_READ, NULL, 0, &out, &need));
  CHECK(need == sizeof h);
  OK(koi_host_acquire(d, sizeof h, KOI_HOST_READ | KOI_HOST_WRITE, tmp, sizeof tmp, &out, &need));
  unsigned *u = out;
  CHECK(u == tmp && u[0] == 100 && u[N - 1] == N + 99);
  u[1] = 7;
  OK(koi_host_release(d, out, sizeof h, KOI_HOST_WRITE));
  unsigned v = 0;
  OK(koi_memcpy(&v, d + 1, 4));
  CHECK(v == 7);
  OK(koi_free(d));
}

/* Events, and asynchronous copies in each direction. */
void test_d3d11_memory_events(void) {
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
  OK(koi_memcpy_async(back, d, sizeof back, &e)); /* destroyed unwaited */
  koi_event_destroy(e);
  OK(koi_submit());
  OK(koi_free(d));
}

/* Kernels: not yet (the SM 5.0 emitter is the next pull request). */
void test_d3d11_memory_kernel(void) {
  koi_dptr(int) p;
  OK(koi_malloc(&p, 4));
  EXPECT(KOI_ERROR_UNSUPPORTED, koi_launch(d3d11_touch, koi_dim3_make(1, 1, 1), p));
  OK(koi_free(p));
}
