/* Host access (koi_host_acquire / koi_host_release) and the memory tiers.
 * The suites run this under each tier (KOI_MEMORY) and on CPU contexts, so
 * whether acquire works in place depends on where it runs: when the
 * environment says, the test checks it; otherwise it checks that the
 * results agree with each other. */
#include "koitest.h"
#include <stdlib.h>
#include <string.h>

enum { HN = 1024 };

__compute__ koi_workgroup_size(64, 1, 1)
void ha_fill(unsigned *d, unsigned k) {
  unsigned i = koi_global_id.x;
  d[i] = i * k;
}

__compute__ koi_workgroup_size(64, 1, 1)
void ha_add(unsigned *d, unsigned k) {
  unsigned i = koi_global_id.x;
  d[i] += k;
}

/* 1: acquire must work in place, 0: it must copy, -1: unknown. */
static int ha_in_place(void) {
  const char *a = getenv("KOI_ADAPTER"), *m = getenv("KOI_MEMORY");
  if (a && !strcmp(a, "host")) return 1;
  if (m && !strcmp(m, "wrap")) return 1;
  if (m && (!strcmp(m, "copy") || !strcmp(m, "map"))) return 0;
  return -1;
}

void test_host_access(void) {
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, HN * sizeof(unsigned)));
  OK(koi_launch(ha_fill, koi_dim3_make(HN / 64, 1, 1), d, 3u));

  /* The size query: NULL buf. */
  void *p = (void *)1;
  size_t need = 12345;
  koi_result r = koi_host_acquire(d, HN * sizeof(unsigned), KOI_HOST_READ, NULL, 0, &p, &need);
  int in_place = r == KOI_SUCCESS;
  if (ha_in_place() >= 0) CHECK(in_place == ha_in_place());
  if (in_place) {
    /* (Metal, Vulkan and Direct3D 12: the memory's host address, which on MoltenVK and D3D12 isn't d) */
    if (!koitest_metal() && !koitest_vulkan() && !koitest_d3d12() && !koitest_d3d11()) CHECK(p == (void *)d);
    CHECK(p != NULL);
    CHECK(need == 0);
    const unsigned *h = p;
    for (unsigned i = 0; i < HN; ++i) CHECK(h[i] == i * 3);
    OK(koi_host_release(d, p, HN * sizeof(unsigned), KOI_HOST_READ));
  } else {
    CHECK(r == KOI_ERROR_BUFFER_TOO_SMALL);
    CHECK(p == NULL);
    CHECK(need == HN * sizeof(unsigned));
    unsigned small[4];
    EXPECT(KOI_ERROR_BUFFER_TOO_SMALL, koi_host_acquire(d, HN * sizeof(unsigned), KOI_HOST_READ, small, sizeof small, &p, &need));
    CHECK(need == HN * sizeof(unsigned));
  }

  /* Read: in place or into buf. A range inside the allocation. */
  static unsigned buf[HN];
  memset(buf, 0xaa, sizeof buf);
  OK(koi_host_acquire(d + 16, 32 * sizeof(unsigned), KOI_HOST_READ, buf, sizeof buf, &p, &need));
  CHECK(in_place ? (koitest_metal() || koitest_vulkan() || koitest_d3d12() || koitest_d3d11() ? p != (void *)buf : p == (void *)(d + 16)) : p == (void *)buf);
  for (unsigned i = 0; i < 32; ++i) CHECK(((unsigned *)p)[i] == (i + 16) * 3);
  if (!in_place) { /* read-only: changes to buf are not copied back */
    ((unsigned *)p)[0] = 777;
  }
  OK(koi_host_release(d + 16, p, 32 * sizeof(unsigned), KOI_HOST_READ));
  unsigned one = 0;
  OK(koi_memcpy(&one, d + 16, sizeof one));
  CHECK(one == 48);

  /* Write only: buf isn't filled first; release copies it back. */
  memset(buf, 0xaa, sizeof buf);
  OK(koi_host_acquire(d, HN * sizeof(unsigned), KOI_HOST_WRITE, buf, sizeof buf, &p, &need));
  if (!in_place) CHECK(buf[0] == 0xaaaaaaaau && buf[HN - 1] == 0xaaaaaaaau);
  for (unsigned i = 0; i < HN; ++i) ((unsigned *)p)[i] = i + 1000;
  OK(koi_host_release(d, p, HN * sizeof(unsigned), KOI_HOST_WRITE));
  OK(koi_launch(ha_add, koi_dim3_make(HN / 64, 1, 1), d, 5u));

  /* Read and write. */
  OK(koi_host_acquire(d, HN * sizeof(unsigned), KOI_HOST_READ | KOI_HOST_WRITE, buf, sizeof buf, &p, &need));
  unsigned *h = p;
  for (unsigned i = 0; i < HN; ++i) {
    CHECK(h[i] == i + 1005);
    h[i] *= 2;
  }
  if (getenv("KOI_VALIDATE")) /* launching on an acquired range is a race */
    EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch(ha_add, koi_dim3_make(HN / 64, 1, 1), d, 1u));
  OK(koi_host_release(d, p, HN * sizeof(unsigned), KOI_HOST_READ | KOI_HOST_WRITE));
  static unsigned back[HN];
  OK(koi_memcpy(back, d, sizeof back));
  for (unsigned i = 0; i < HN; ++i) CHECK(back[i] == 2 * (i + 1005));

  /* Errors. */
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_host_acquire(d, 4, 0, buf, sizeof buf, &p, &need));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_host_acquire(d, 4, 4, buf, sizeof buf, &p, &need));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_host_acquire(d, HN * sizeof(unsigned) + 4, KOI_HOST_READ, buf, sizeof buf, &p, &need));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_host_acquire(buf, 4, KOI_HOST_READ, buf, sizeof buf, &p, &need));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_host_release(d, buf, 4, KOI_HOST_READ)); /* not acquired */
  CHECK(!strcmp(koi_result_name(KOI_ERROR_BUFFER_TOO_SMALL), "KOI_ERROR_BUFFER_TOO_SMALL"));
  OK(koi_free(d));
}

/* KOI_MALLOC_HOST: a hint, so the allocation always works like any other. */
void test_malloc_host(void) {
  koi_dptr(unsigned) d;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_malloc_flags(&d, 16, 0x80));
  OK(koi_malloc_flags(&d, HN * sizeof(unsigned), KOI_MALLOC_HOST));
  OK(koi_launch(ha_fill, koi_dim3_make(HN / 64, 1, 1), d, 7u));
  static unsigned buf[HN];
  void *p;
  size_t need;
  OK(koi_host_acquire(d, sizeof buf, KOI_HOST_READ, buf, sizeof buf, &p, &need));
  /* in place: the memory itself (src, or on Metal its host address) */
  CHECK((p != (void *)buf) == (need == 0));
  for (unsigned i = 0; i < HN; ++i) CHECK(((unsigned *)p)[i] == i * 7);
  OK(koi_host_release(d, p, sizeof buf, KOI_HOST_READ));
  OK(koi_free(d));
}

/* Copies of every alignment and direction, and many allocations made and
 * freed (wrapped memory is decommitted after a wait). */
void test_memory_tiers(void) {
  enum { N = 4096 };
  static unsigned char a[N], b[N];
  for (unsigned i = 0; i < N; ++i) a[i] = (unsigned char)(i * 7 + 1);
#ifdef __EMSCRIPTEN__
  /* (No wrapped memory in a browser or node; and each round waits for the
   * GPU about nine times, which in Firefox is 100 ms a wait.) */
  const int rounds = 4;
#else
  const int rounds = 32;
#endif
  for (int round = 0; round < rounds; ++round) {
    koi_dptr(unsigned char) x, y;
    OK(koi_malloc(&x, N + round));
    OK(koi_malloc(&y, N));
    OK(koi_memset(x, 0, N + round));
    OK(koi_memcpy(x + 3, a, N - 3)); /* unaligned host to device */
    OK(koi_memcpy(y, x, N));         /* aligned device to device */
    OK(koi_memcpy(y + 1, x + 2, 9)); /* unaligned device to device */
    OK(koi_memset(y + 5, 0x5c, 3));  /* unaligned, nonzero */
    memset(b, 0, sizeof b);
    OK(koi_memcpy(b + 1, y + 1, N - 2)); /* unaligned device to host */
    unsigned char want[N];
    memset(want, 0, 3);
    memcpy(want + 3, a, N - 3);
    memmove(want + 1, want + 2, 9);
    memset(want + 5, 0x5c, 3);
    CHECK(b[0] == 0 && b[N - 1] == 0);
    CHECK(!memcmp(b + 1, want + 1, N - 2));
    OK(koi_free(x));
    OK(koi_free(y));
    OK(koi_device_synchronize());
  }
}
