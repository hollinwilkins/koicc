/* switch, return paths and loops, checked against the CPU. */
#include "../include/check.h"

enum Color { RED, GREEN = 5, BLUE = -3 };

__host__ __device__ static int sw(int x) {
  int r = 0;
  switch (x % 9) {
  case 0:
  case 1: /* merged labels */
    r = 10;
    break;
  case 2:
    if (x > 20) break; /* break from inside an if */
    r = 20;
    break;
  default: /* default in the middle, merged with a case */
  case 4:
    r = 40;
    break;
  case 5: {
    int k = 0;
    for (int i = 0; i < x; ++i) {
      switch (i & 3) { /* nested, no default */
      case 0: continue; /* continue the loop from a switch */
      case 3: k += 2; break;
      }
      k += 1;
    }
    r = k;
    break;
  }
  case 6: return -6;
  case -1: r = 99; /* last case: falls off the end */
  }
  return r;
}

__host__ __device__ static unsigned usw(unsigned x) {
  switch (x) {
  case 0u: return 1u;
  case 4000000000u: return 2u;
  case 7u: return 3u;
  }
  return 4u;
}

__host__ __device__ static int color(enum Color c) {
  switch (c) {
  case RED: return 1;
  case GREEN: return 2;
  case BLUE: return 3;
  }
  return 0;
}

/* Return paths WGSL must accept. */
__host__ __device__ static int both(int x) { if (x > 2) return 1; else return 2; }
__host__ __device__ static int forever(int x) {
  for (;;) {
    if (x > 10) return x;
    x += 3;
  }
}
__host__ __device__ static int all_cases(int x) {
  switch (x & 1) {
  case 0: return 7;
  default: return 8;
  }
}
__host__ __device__ static int falls_off(int x) {
  if (x > 1000) return 1;
  while (x < 50) x += 7;
  return x;
}
__host__ __device__ static int do_once(int x) {
  do {
    if (x < 3) break;
    x *= 2;
  } while (0);
  return x;
}

__compute__ cwua_workgroup_size(64, 1, 1)
void control(int *out, unsigned *uout, int n) {
  int i = cwua_global_id.x;
  if (i >= n) return;
  out[8 * i + 0] = sw(i);
  out[8 * i + 1] = sw(-i);
  out[8 * i + 2] = color(i % 3 == 0 ? RED : i % 3 == 1 ? GREEN : BLUE);
  out[8 * i + 3] = both(i);
  out[8 * i + 4] = forever(i);
  out[8 * i + 5] = all_cases(i);
  out[8 * i + 6] = falls_off(i);
  out[8 * i + 7] = do_once(i);
  uout[i] = usw(i == 50 ? 4000000000u : (unsigned)i);
}

int main(void) {
  enum { N = 100 };
  static int out[8 * N];
  static unsigned uout[N];
  OK(cwua_init_default(NULL));
  int *d;
  unsigned *du;
  OK(cwua_malloc((void **)&d, sizeof out));
  OK(cwua_malloc((void **)&du, sizeof uout));
  OK(cwua_launch(control, cwua_dim3_make((N + 63) / 64, 1, 1), d, du, N));
  OK(cwua_memcpy(out, d, sizeof out));
  OK(cwua_memcpy(uout, du, sizeof uout));
  for (int i = 0; i < N; ++i) {
    CHECK(out[8 * i + 0] == sw(i));
    CHECK(out[8 * i + 1] == sw(-i));
    CHECK(out[8 * i + 2] == color(i % 3 == 0 ? RED : i % 3 == 1 ? GREEN : BLUE));
    CHECK(out[8 * i + 3] == both(i));
    CHECK(out[8 * i + 4] == forever(i));
    CHECK(out[8 * i + 5] == all_cases(i));
    CHECK(out[8 * i + 6] == falls_off(i));
    CHECK(out[8 * i + 7] == do_once(i));
    CHECK(uout[i] == usw(i == 50 ? 4000000000u : (unsigned)i));
  }
  return 0;
}
