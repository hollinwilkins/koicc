/* The M1 device language subset, checked against the same functions run on
 * the host: each __host__ __device__ function is evaluated in a kernel and
 * on the CPU, and the results must match exactly. */
#include "../include/check.h"

typedef struct { int count; float sum; unsigned bits; } Acc;

__host__ __device__ static int collatz_steps(int x) {
  int steps = 0;
  while (x != 1 && steps < 1000) {
    if (x % 2 == 0) x /= 2;
    else x = 3 * x + 1;
    ++steps;
  }
  return steps;
}

__host__ __device__ static unsigned mix(unsigned v) {
  unsigned h = 2166136261u;
  for (int k = 0; k < 4; ++k) {
    h ^= (v >> (8 * k)) & 0xffu;
    h *= 16777619u;
  }
  return h << 3 | h >> 29;
}

__host__ __device__ static float poly(float x) {
  float r = 0.0f;
  int k = 0;
  do {
    r = r * x + (float)(k + 1);
    if (k == 2) { ++k; continue; }
    r -= 0.25f;
    ++k;
  } while (k < 5);
  return x > 0.0f ? r : -r;
}

__host__ __device__ static Acc accumulate(int i) {
  Acc a = {0, 0.0f, 0u};
  for (int k = 0; k <= i % 7; ++k) {
    a.count += 1;
    a.sum += (float)k * 0.5f;
    a.bits |= 1u << k;
  }
  int m = i;
  m += 0.75f;      /* int += float: computed in float, truncated back */
  a.count += m - i;
  a.bits += (i & 1) ? 10u : 20u;
  a.count += !(i % 3) + (i < 5) - (i >= 100 && i < 200);
  return a;
}

__compute__ cwua_workgroup_size(32, 1, 1)
void lang(int *steps, unsigned *hashes, float *polys, Acc *accs, int n) {
  int i = cwua_global_id.x;
  if (i >= n) return;
  steps[i] = collatz_steps(i + 1);
  hashes[i] = mix((unsigned)i);
  polys[i] = poly((float)(i - n / 2) / 8.0f);
  accs[i] = accumulate(i);
}

/* Built-ins and multi-dimensional grids. */
__compute__ cwua_workgroup_size(4, 2, 1)
void ids(unsigned *out, unsigned width) {
  unsigned x = cwua_global_id.x, y = cwua_global_id.y;
  unsigned v = cwua_local_index + 8u * (cwua_workgroup_id.x + cwua_num_workgroups.x * cwua_workgroup_id.y);
  out[y * width + x] = v * 4u + cwua_local_id.y * 2u + (cwua_local_id.x & 1u);
}

int main(void) {
  enum { N = 300 };
  static int steps[N];
  static unsigned hashes[N];
  static float polys[N];
  static Acc accs[N];
  OK(cwua_init_default(NULL));
  int *ds; unsigned *dh; float *dp; Acc *da;
  OK(cwua_malloc((void **)&ds, sizeof steps));
  OK(cwua_malloc((void **)&dh, sizeof hashes));
  OK(cwua_malloc((void **)&dp, sizeof polys));
  OK(cwua_malloc((void **)&da, sizeof accs));
  OK(cwua_launch(lang, cwua_dim3_make((N + 31) / 32, 1, 1), ds, dh, dp, da, N));
  OK(cwua_memcpy(steps, ds, sizeof steps));
  OK(cwua_memcpy(hashes, dh, sizeof hashes));
  OK(cwua_memcpy(polys, dp, sizeof polys));
  OK(cwua_memcpy(accs, da, sizeof accs));
  for (int i = 0; i < N; ++i) {
    CHECK(steps[i] == collatz_steps(i + 1));
    CHECK(hashes[i] == mix((unsigned)i));
    float pr = poly((float)(i - N / 2) / 8.0f); /* GPUs may fuse multiply-add */
    CHECK(polys[i] - pr <= 1e-5f * (pr < 0 ? -pr : pr) + 1e-6f && pr - polys[i] <= 1e-5f * (pr < 0 ? -pr : pr) + 1e-6f);
    Acc a = accumulate(i);
    CHECK(accs[i].count == a.count && accs[i].sum == a.sum && accs[i].bits == a.bits);
  }

  enum { W = 16, H = 6 };
  static unsigned out[W * H];
  unsigned *dout;
  OK(cwua_malloc((void **)&dout, sizeof out));
  OK(cwua_launch(ids, cwua_dim3_make(W / 4, H / 2, 1), dout, W));
  OK(cwua_memcpy(out, dout, sizeof out));
  for (unsigned y = 0; y < H; ++y)
    for (unsigned x = 0; x < W; ++x) {
      unsigned lx = x % 4, ly = y % 2, wx = x / 4, wy = y / 2;
      unsigned v = (ly * 4 + lx) + 8 * (wx + (W / 4) * wy);
      CHECK(out[y * W + x] == v * 4 + ly * 2 + (lx & 1));
    }
  return 0;
}
