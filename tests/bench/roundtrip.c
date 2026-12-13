/* Microbenchmark (I2.2, I24.2, I24.4): cost of launches and copies, and of
 * the first launch, which compiles the kernel.
 *   koicc -O2 roundtrip.c -o roundtrip && ./roundtrip */
#include <koi.h>
#include <stdio.h>
#include <time.h>

__compute__ koi_workgroup_size(64, 1, 1)
void inc(float *p, int n) {
  int i = koi_global_id.x;
  if (i < n) p[i] = p[i] + 1.0f;
}

static double now_us(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

int main(void) {
  enum { N = 1024, ITERS = 2000 };
  static float h[N];
  koi_dptr(float) d;
  if (koi_init_default(NULL) || koi_malloc(&d, sizeof h)) return 1;
  koi_memcpy(d, h, sizeof h);
  double tc = now_us();
  koi_launch(inc, koi_dim3_make(N / 64, 1, 1), d, N); /* warm up: pipeline */
  koi_device_synchronize();
  double tc1 = now_us();

  double t0 = now_us();
  for (int i = 0; i < ITERS; ++i) koi_launch(inc, koi_dim3_make(N / 64, 1, 1), d, N);
  double t1 = now_us();
  koi_device_synchronize();
  double t2 = now_us();
  for (int i = 0; i < ITERS / 4; ++i) {
    koi_memcpy(d, h, sizeof h);
    koi_launch(inc, koi_dim3_make(N / 64, 1, 1), d, N);
    koi_memcpy(h, d, sizeof h);
  }
  double t3 = now_us();
  printf("first launch (compiles):   %6.1f ms\n", (tc1 - tc) / 1e3);
  printf("launch (queued):           %6.1f us\n", (t1 - t0) / ITERS);
  printf("launches incl. completion: %6.1f us\n", (t2 - t0) / ITERS);
  printf("HtoD + launch + DtoH:      %6.1f us\n", (t3 - t2) / (ITERS / 4));
  return 0;
}
