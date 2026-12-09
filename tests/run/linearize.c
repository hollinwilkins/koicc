/* Side effects inside expressions: assignments, ++/--, the comma operator,
 * and ?:, && and || with side-effecting operands. Each function runs in a
 * kernel and on the CPU; the results must match exactly. */
#include "../include/check.h"

__host__ __device__ static int bump(int v) { return v * 3 + 1; }

__host__ __device__ static int chain(int x) {
  int a, b, c;
  a = b = c = x;           /* assignment as a value */
  a += b *= 2;             /* compound assignment as a value */
  int d = (c -= 1, c * 5); /* comma */
  int e = a++ + ++b;       /* post/pre increment values */
  int f = c-- - --d;
  return a * 7 + b * 11 + c * 13 + d * 17 + e * 19 + f * 23;
}

__host__ __device__ static int logic(int x) {
  int n = 0, r = 0;
  if (x > 3 && ++n > 0) r += 1;      /* ++n only when x > 3 */
  if (x < 2 || (n += 10) > 100) r += 2; /* n += 10 only when x >= 2 */
  r += (x & 1) ? (n *= 3) : (n -= 1);   /* ?: with side effects */
  int t = x > 5 ? n++ : n--;
  return r * 1000 + n * 10 + t;
}

__host__ __device__ static int loops(int x) {
  int i = 0, sum = 0, v = x;
  while ((v = v / 2) > 0) sum += v; /* assignment in a condition */
  for (i = 0; i++ < 5;) sum += i;   /* side effect in a for condition */
  int k = 0;
  do sum += k; while (++k < x % 4 + 2); /* in a do-while condition */
  int a[4] = {0, 0, 0, 0}, j = 0;
  a[j++] = 5; /* side effect in an index */
  a[j++] += 6;
  a[j] = j;
  ++j;
  return sum * 100 + a[0] + a[1] * 2 + a[2] * 3 + j;
}

typedef struct { int v[3]; float f; } Rec;
__host__ __device__ static float fields(int x) {
  Rec r = {{x, x + 1, x + 2}, 0.5f};
  int i = 0;
  r.v[i++] *= 4;           /* impure lvalue, compound */
  r.f += (float)(r.v[i++]++); /* float compound with a side effect inside */
  float g = r.f++;         /* float ++ */
  --r.f;
  return r.f + g * 2.0f + (float)(r.v[0] + r.v[1] * 10 + r.v[2] * 100 + i);
}

__compute__ cwua_workgroup_size(64, 1, 1)
void linearize(int *out_i, float *out_f, int *slots, int n) {
  int i = cwua_global_id.x;
  if (i >= n) return;
  out_i[4 * i] = chain(i);
  out_i[4 * i + 1] = logic(i);
  out_i[4 * i + 2] = loops(i);
  int k = 0;
  slots[i * 2 + k++] = bump(i); /* side effects in a buffer index */
  slots[i * 2 + k] += k;
  out_i[4 * i + 3] = k;
  out_f[i] = fields(i);
}

int main(void) {
  enum { N = 100 };
  static int oi[4 * N], slots[2 * N];
  static float of[N];
  OK(cwua_init_default(NULL));
  int *di, *ds;
  float *df;
  OK(cwua_malloc((void **)&di, sizeof oi));
  OK(cwua_malloc((void **)&df, sizeof of));
  OK(cwua_malloc((void **)&ds, sizeof slots));
  OK(cwua_memset(ds, 0, sizeof slots));
  OK(cwua_launch(linearize, cwua_dim3_make((N + 63) / 64, 1, 1), di, df, ds, N));
  OK(cwua_memcpy(oi, di, sizeof oi));
  OK(cwua_memcpy(of, df, sizeof of));
  OK(cwua_memcpy(slots, ds, sizeof slots));
  for (int i = 0; i < N; ++i) {
    CHECK(oi[4 * i] == chain(i));
    CHECK(oi[4 * i + 1] == logic(i));
    CHECK(oi[4 * i + 2] == loops(i));
    CHECK(oi[4 * i + 3] == 1);
    CHECK(slots[2 * i] == bump(i) && slots[2 * i + 1] == 1);
    CHECK(of[i] == fields(i));
  }
  return 0;
}
