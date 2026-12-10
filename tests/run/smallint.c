/* char and short locals, parameters and return values in device code: held
 * in 32-bit variables that wrap on every assignment, as in C. The GPU result
 * must match the same __host__ __device__ code on the CPU. */
#include "../include/check.h"

__host__ __device__ static signed char twice(signed char c) { return c * 2; }
__host__ __device__ static unsigned short widen(unsigned char a, unsigned char b) { return (a << 8) | b; }

__host__ __device__ static int mix(int x, float f) {
  signed char sc = x;          /* wraps to [-128, 127] */
  unsigned char uc = x * 3;    /* wraps to [0, 255] */
  short s = x * 1000;
  unsigned short us = -x;
  char c = 'a' + (x & 15);
  sc += 100;
  uc -= 7;
  s *= 33;
  us <<= 3;
  ++sc;
  uc--;
  int post = us++;
  unsigned char fu = f;        /* float -> unsigned char: in range here */
  signed char t = twice(sc);
  unsigned short w = widen(uc, (unsigned char)sc);
  int r = (uc = sc) + (s = (short)(s + 12345));
  if (sc) r += 1;
  for (unsigned char i = 250; i != 4; ++i) r += i; /* wraps through 255 -> 0 */
  return r + sc + uc + s + us + c + post + fu + t + w;
}

__compute__ cwua_workgroup_size(64, 1, 1)
void k_mix(const int *x, const float *f, int *out, unsigned n) {
  unsigned i = cwua_global_id.x;
  if (i < n) out[i] = mix(x[i], f[i]);
}

int main(void) {
  enum { N = 4096 };
  static int x[N], out[N];
  static float f[N];
  for (int i = 0; i < N; ++i) {
    x[i] = (int)(i * 2654435761u) >> (i % 17);
    f[i] = (float)(i % 256) + 0.25f;
  }
  OK(cwua_init_default(NULL));
  int *dx, *dout;
  float *df;
  OK(cwua_malloc((void **)&dx, sizeof x));
  OK(cwua_malloc((void **)&df, sizeof f));
  OK(cwua_malloc((void **)&dout, sizeof out));
  OK(cwua_memcpy(dx, x, sizeof x));
  OK(cwua_memcpy(df, f, sizeof f));
  OK(cwua_launch(k_mix, cwua_dim3_make(N / 64, 1, 1), dx, df, dout, (unsigned)N));
  OK(cwua_memcpy(out, dout, sizeof out));
  for (int i = 0; i < N; ++i) {
    int want = mix(x[i], f[i]);
    if (out[i] != want) {
      printf("x=%d: gpu %d cpu %d\n", x[i], out[i], want);
      return 1;
    }
  }
  return 0;
}
