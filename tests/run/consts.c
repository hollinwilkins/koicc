/* Constant folding, constants and globals usable from device code. */
#include "../include/check.h"
#include <limits.h>

static const int kTable[8] = {3, 1, 4, 1, 5, 9, 2, 6};
static const float kScale = 1.0f / 3.0f;
typedef struct { int a; float b; } Pair;
static const Pair kPair = {7, 2.5f};
enum { kCount = sizeof(kTable) / sizeof(kTable[0]) };

__host__ __device__ static int folds(int x) {
  int r = 0;
  r += INT_MIN / 2 + (x & 1);        /* INT_MIN literal */
  r ^= (int)(0u - 1u);               /* unsigned wrap in a constant */
  r += (int)(1u << 31 >> 28);
  r += INT_MAX - x;
  r += -2147483647 - 1 + INT_MAX;    /* folds to -1 */
  r += (int)sizeof(Pair) + kCount;
  r += x / -1 + x % 7;
  r += x >> 31;
  return r;
}

__host__ __device__ static float consts(int x) {
  static const float local[3] = {0.25f, 0.5f, 0.75f}; /* function-scope constant */
  return local[x % 3] + kScale * (float)kTable[x & 7] + kPair.b * (float)kPair.a + 1e-3f;
}

__compute__ cwua_workgroup_size(64, 1, 1)
void k_consts(int *iout, float *fout, int n) {
  int i = cwua_global_id.x;
  if (i >= n) return;
  iout[i] = folds(i);
  fout[i] = consts(i);
}

int main(void) {
  enum { N = 100 };
  static int iout[N];
  static float fout[N];
  OK(cwua_init_default(NULL));
  int *di;
  float *df;
  OK(cwua_malloc((void **)&di, sizeof iout));
  OK(cwua_malloc((void **)&df, sizeof fout));
  OK(cwua_launch(k_consts, cwua_dim3_make((N + 63) / 64, 1, 1), di, df, N));
  OK(cwua_memcpy(iout, di, sizeof iout));
  OK(cwua_memcpy(fout, df, sizeof fout));
  for (int i = 0; i < N; ++i) {
    CHECK(iout[i] == folds(i));
    float e = consts(i);
    CHECK(fout[i] - e <= 1e-6f && e - fout[i] <= 1e-6f);
  }
  return 0;
}
