/* The CPU runtime (koi_init_host): one kernel with workgroup memory and
 * barriers runs on a CPU context and on the shared context (a GPU one, or
 * another CPU one when KOI_ADAPTER=host), both live at once; graphics calls
 * on a CPU context are unsupported. */
#include "koitest.h"
#include <stdatomic.h>

#define WG 64
#define G 40

/* Each workgroup reverses its slice of in through workgroup memory and
 * writes its sum, counted with a workgroup atomic that starts at zero. */
__compute__ koi_workgroup_size(WG, 1, 1)
void k_host_reverse(const int *in, int *out, int *sums) {
  __workgroup__ int tile[WG];
  __workgroup__ _Atomic int sum;
  unsigned l = koi_local_index, base = koi_workgroup_id.x * WG;
  tile[l] = in[base + l];
  atomic_fetch_add_explicit(&sum, in[base + l], memory_order_relaxed);
  koi_workgroup_barrier();
  out[base + l] = tile[WG - 1 - l];
  if (l == 0) sums[koi_workgroup_id.x] = atomic_load_explicit(&sum, memory_order_relaxed);
}

static void run(int *out, int *sums, const int *in) {
  int *din, *dout, *dsums;
  OK(koi_malloc((void **)&din, sizeof(int) * WG * G));
  OK(koi_malloc((void **)&dout, sizeof(int) * WG * G));
  OK(koi_malloc((void **)&dsums, sizeof(int) * G));
  OK(koi_memcpy(din, in, sizeof(int) * WG * G));
  OK(koi_launch(k_host_reverse, koi_dim3_make(G, 1, 1), din, dout, dsums));
  OK(koi_memcpy(out, dout, sizeof(int) * WG * G));
  OK(koi_memcpy(sums, dsums, sizeof(int) * G));
  OK(koi_free(din));
  OK(koi_free(dout));
  OK(koi_free(dsums));
}

void test_host_with_gpu(void) {
  static int in[WG * G], a[WG * G], b[WG * G];
  int sa[G], sb[G];
  for (int i = 0; i < WG * G; ++i) in[i] = i * 7 % 101;
  koi_context *shared = koi_get_context(), *host;
  OK(koi_init_host(&host)); /* current now */
  CHECK(koi_get_context() == host);
  run(a, sa, in);
  koi_set_context(shared);
  run(b, sb, in);
  koi_set_context(host);
  run(b, sb, in); /* again, after the shared context ran */
  koi_context_destroy(host);
  koi_set_context(shared);
  for (int g = 0; g < G; ++g) {
    int s = 0;
    for (int l = 0; l < WG; ++l) {
      s += in[g * WG + l];
      CHECK(a[g * WG + l] == in[g * WG + WG - 1 - l]);
    }
    CHECK(sa[g] == s);
  }
  for (int i = 0; i < WG * G; ++i) CHECK(a[i] == b[i]);
  for (int g = 0; g < G; ++g) CHECK(sa[g] == sb[g]);
}

void test_host_unsupported(void) {
  koi_context *shared = koi_get_context(), *host;
  OK(koi_init_host(&host));
  CHECK(koi_context_get_device(host) == NULL);
  koi_texture t;
  EXPECT(KOI_ERROR_UNSUPPORTED,
         koi_texture_create(&(koi_texture_desc){.width = 4, .height = 4, .format = WGPUTextureFormat_RGBA8Unorm}, &t));
  koi_context_destroy(host);
  koi_set_context(shared);
}
