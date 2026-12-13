/* Microbenchmark (I22.2): upload, kernel and read back on each memory tier,
 * 1 MiB to 1 GiB, the best of a few runs each.
 *   koicc -O2 tiers.c -o tiers && KOI_BACKEND=webgpu KOI_MEMORY=copy ./tiers
 * (KOI_MEMORY=copy, map or wrap; see "Memory tiers" in koi.h). */
#include <koi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

__compute__ koi_workgroup_size(256, 1, 1)
void inc(float *p, unsigned n) {
  unsigned i = koi_global_id.x + koi_global_id.y * 65535u * 256u;
  if (i < n) p[i] = p[i] + 1.0f;
}

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(void) {
  if (koi_init(NULL, NULL)) return 1;
  koi_limits l;
  koi_context_get_limits(NULL, &l);
  const char *tier = getenv("KOI_MEMORY");
  printf("%s, KOI_MEMORY=%s\n", koi_backend_name(koi_context_get_backend(NULL)), tier ? tier : "(default)");
  printf("%10s %12s %12s %12s\n", "size", "upload ms", "kernel ms", "readback ms");
  for (size_t mib = 1; mib <= 1024; mib *= 4) {
    size_t bytes = mib << 20, n = bytes / 4;
    if (bytes > l.max_buffer_size) break;
    float *h = malloc(bytes);
    koi_dptr(float) d;
    if (koi_malloc(&d, bytes)) { printf("%7zu MiB: %s\n", mib, koi_get_error_string()); free(h); break; }
    unsigned groups = (unsigned)((n + 255) / 256);
    koi_dim3 grid = groups > 65535 ? koi_dim3_make(65535, (groups + 65534) / 65535, 1) : koi_dim3_make(groups, 1, 1);
    double up = 1e30, k = 1e30, down = 1e30;
    for (int rep = 0; rep < 4; ++rep) {
      memset(h, 0, bytes);
      double t0 = now_ms();
      koi_memcpy(d, h, bytes);
      koi_device_synchronize();
      double t1 = now_ms();
      koi_launch(inc, grid, d, (unsigned)n);
      koi_device_synchronize();
      double t2 = now_ms();
      koi_memcpy(h, d, bytes);
      double t3 = now_ms();
      if (t1 - t0 < up) up = t1 - t0;
      if (rep && t2 - t1 < k) k = t2 - t1; /* the first launch compiles the kernel */
      if (t3 - t2 < down) down = t3 - t2;
    }
    if (h[n - 1] != 1.0f) { printf("%7zu MiB: wrong result %g\n", mib, h[n - 1]); return 1; }
    printf("%6zu MiB %12.3f %12.3f %12.3f\n", mib, up, k, down);
    koi_free(d);
    free(h);
  }
  return 0;
}
