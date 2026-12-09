/* Microbenchmark (I2.2): cost of launches and copies.
 *   cwuacc -O2 roundtrip.c -o roundtrip && ./roundtrip */
#include <cwua.h>
#include <stdio.h>
#include <time.h>

__compute__ cwua_workgroup_size(64, 1, 1)
void inc(float *p, int n) {
  int i = cwua_global_id.x;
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
  float *d;
  if (cwua_init_default(NULL) || cwua_malloc((void **)&d, sizeof h)) return 1;
  cwua_memcpy(d, h, sizeof h);
  cwua_launch(inc, cwua_dim3_make(N / 64, 1, 1), d, N); /* warm up: pipeline */
  cwua_device_synchronize();

  double t0 = now_us();
  for (int i = 0; i < ITERS; ++i) cwua_launch(inc, cwua_dim3_make(N / 64, 1, 1), d, N);
  double t1 = now_us();
  cwua_device_synchronize();
  double t2 = now_us();
  for (int i = 0; i < ITERS / 4; ++i) {
    cwua_memcpy(d, h, sizeof h);
    cwua_launch(inc, cwua_dim3_make(N / 64, 1, 1), d, N);
    cwua_memcpy(h, d, sizeof h);
  }
  double t3 = now_us();
  printf("launch (queued):           %6.1f us\n", (t1 - t0) / ITERS);
  printf("launches incl. completion: %6.1f us\n", (t2 - t0) / ITERS);
  printf("HtoD + launch + DtoH:      %6.1f us\n", (t3 - t2) / (ITERS / 4));
  return 0;
}
