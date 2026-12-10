/* Pointers in device code: pointer variables and arithmetic, out-parameters
 * through addresses of locals, and functions taking pointers to buffers,
 * local arrays and workgroup arrays (instantiated per storage), including
 * calls between such functions and offset device pointers at launch. */
#include "../include/check.h"

#define WG 8
typedef struct { int key; float val; } Pair;

__device__ static int get(const int *p, int i) { return p[i]; }
__device__ static int sum3(const int *p) { return get(p, 0) + get(p, 1) + *(p + 2); }
__device__ static void swap(int *a, int *b) {
  int t = *a;
  *a = *b;
  *b = t;
}
__device__ static void divmod(int a, int b, int *q, int *r) {
  *q = a / b;
  *r = a % b;
}
__device__ static void fill(int *dst, int n, int v) {
  for (int *e = dst + n; dst != e;) *dst++ = v;
}
__device__ static float total(const Pair *ps, int n) {
  float s = 0.0f;
  for (const Pair *p = ps; p < ps + n; ++p) s += p->val * (float)p->key;
  return s;
}

__compute__ cw_workgroup_size(WG, 1, 1)
void k_pointers(const int *in, int *out, Pair *pairs, float *fout) {
  __workgroup__ int tile[WG + 2];
  unsigned g = cw_global_id.x, l = cw_local_index;
  tile[l] = in[g];
  if (l < 2) tile[WG + l] = in[g + WG];
  cw_workgroup_barrier();

  int local[4] = {1, 2, 3, 4};
  int x = (int)g, y = 100;
  swap(&x, &y);           /* address-taken locals */
  int q, r;
  divmod(y + 7, 3, &q, &r);
  fill(local + 1, 2, 9);  /* local[] = {1, 9, 9, 4} */
  const int *p = in + g;  /* pointer variable */
  int a = sum3(p);        /* buffer */
  int b = sum3(local);    /* local array */
  int c = sum3(&tile[l]); /* workgroup array */
  const int *s = (g & 1) ? &local[1] : local;
  int d = *s + p[1];
  int *o = out + g * 4;
  *o++ = a;
  *o++ = b + c;
  o[0] = x * 1000 + q * 10 + r;
  o[1] = d;

  Pair *pp = &pairs[g];
  pp->key += 1;
  pp->val *= 2.0f;
  cw_storage_barrier();
  fout[g] = total(pairs + (g & ~3u), 4) + (float)(pp->key > 0);
}

/* Offset device pointers: the kernel sees in + 3 as its base. */
__compute__ cw_workgroup_size(1, 1, 1)
void k_offset(const int *in, int *out) { out[0] = in[0] + in[1]; }

/* cw_size and cw_ptrdiff: 32-bit on both sides, so usable in a shared
 * struct; pointer differences convert to cw_ptrdiff. */
typedef struct { cw_size n; cw_ptrdiff step; } Span;
__device__ static cw_ptrdiff count_until(const int *p, cw_size n, int v) {
  const int *q = p;
  while (q < p + n && *q != v) ++q;
  return q - p;
}
__compute__ cw_workgroup_size(1, 1, 1)
void k_sizes(const int *in, Span s, cw_ptrdiff *out) {
  out[0] = count_until(in, s.n, 42) * s.step;
  const int *end = in + s.n;
  cw_ptrdiff d = end - in;
  out[1] = d;
}

int main(void) {
  enum { G = 2, N = G * WG };
  static int in[N + 2], out[N * 4];
  static Pair pairs[N];
  static float fout[N];
  for (int i = 0; i < N + 2; ++i) in[i] = i * i - 5;
  for (int i = 0; i < N; ++i) pairs[i].key = i, pairs[i].val = 0.5f * (float)i;
  OK(cw_init_default(NULL));
  int *din, *dout;
  Pair *dp;
  float *df;
  OK(cw_malloc((void **)&din, sizeof in));
  OK(cw_malloc((void **)&dout, sizeof out));
  OK(cw_malloc((void **)&dp, sizeof pairs));
  OK(cw_malloc((void **)&df, sizeof fout));
  OK(cw_memcpy(din, in, sizeof in));
  OK(cw_memcpy(dp, pairs, sizeof pairs));
  OK(cw_launch(k_pointers, cw_dim3_make(G, 1, 1), din, dout, dp, df));
  OK(cw_memcpy(out, dout, sizeof out));
  OK(cw_memcpy(pairs, dp, sizeof pairs));
  OK(cw_memcpy(fout, df, sizeof fout));
  for (int g = 0; g < N; ++g) {
    int l = g % WG, wg = g / WG * WG;
    int tile[WG + 2];
    for (int i = 0; i < WG + 2; ++i) tile[i] = in[wg + i];
    int a = in[g] + in[g + 1] + in[g + 2];
    int b = 1 + 9 + 9, c = tile[l] + tile[l + 1] + tile[l + 2];
    int d = ((g & 1) ? 9 : 1) + in[g + 1];
    CHECK(out[g * 4 + 0] == a);
    CHECK(out[g * 4 + 1] == b + c);
    CHECK(out[g * 4 + 2] == 100 * 1000 + (g + 7) / 3 * 10 + (g + 7) % 3);
    CHECK(out[g * 4 + 3] == d);
    CHECK(pairs[g].key == g + 1 && pairs[g].val == (float)g);
  }
  for (int g = 0; g < N; ++g) {
    float s = 0.0f;
    for (int k = g & ~3; k < (g & ~3) + 4; ++k) s += pairs[k].val * (float)pairs[k].key;
    CHECK(fout[g] == s + 1.0f);
  }
  int res;
  OK(cw_launch(k_offset, cw_dim3_make(1, 1, 1), din + 3, dout));
  OK(cw_memcpy(&res, dout, sizeof res));
  CHECK(res == in[3] + in[4]);

  int vals[16];
  for (int i = 0; i < 16; ++i) vals[i] = i == 9 ? 42 : i;
  cw_ptrdiff sres[2];
  int *dvals;
  cw_ptrdiff *dsres;
  OK(cw_malloc((void **)&dvals, sizeof vals));
  OK(cw_malloc((void **)&dsres, sizeof sres));
  OK(cw_memcpy(dvals, vals, sizeof vals));
  Span sp = {16, -3};
  OK(cw_launch(k_sizes, cw_dim3_make(1, 1, 1), dvals, sp, dsres));
  OK(cw_memcpy(sres, dsres, sizeof sres));
  CHECK(sres[0] == -27 && sres[1] == 16);
  return 0;
}
