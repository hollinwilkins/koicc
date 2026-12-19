/* Packed formats built from raw bits in device code: every packed type
 * (koi_unorm8x4 ... koi_float16x4) made by assigning p.bits (p.bits[0] and
 * p.bits[1] for the two-word types) and by a compound literal, then read back
 * whole and unpacked. The words must come back exactly, and the unpacked
 * values must match the host's. */
#include "koitest.h"
#include <math.h>
#include <string.h>

enum { NT = 9, NW = 4 }; /* packed types; words written per type and lane */

/* One-word type T: p.bits = a, and (T){ b }. */
#define ONE(k, T, V)                                                                                       \
  do {                                                                                                     \
    T p;                                                                                                   \
    p.bits = a;                                                                                            \
    T q = (T){b};                                                                                          \
    bits[base + (k) * NW + 0] = p.bits;                                                                    \
    bits[base + (k) * NW + 1] = q.bits;                                                                    \
    vals[(base + (k) * NW) / 2 + 0] = V(T##_unpack(p));                                                    \
    vals[(base + (k) * NW) / 2 + 1] = V(T##_unpack(q));                                                    \
  } while (0)
/* Two-word type T: p.bits[0] = a, p.bits[1] = b, and (T){ { b, a } }. */
#define TWO(k, T)                                                                                          \
  do {                                                                                                     \
    T p;                                                                                                   \
    p.bits[0] = a;                                                                                         \
    p.bits[1] = b;                                                                                         \
    T q = (T){{b, a}};                                                                                     \
    bits[base + (k) * NW + 0] = p.bits[0];                                                                 \
    bits[base + (k) * NW + 1] = p.bits[1];                                                                 \
    bits[base + (k) * NW + 2] = q.bits[0];                                                                 \
    bits[base + (k) * NW + 3] = q.bits[1];                                                                 \
    vals[(base + (k) * NW) / 2 + 0] = T##_unpack(p);                                                       \
    vals[(base + (k) * NW) / 2 + 1] = T##_unpack(q);                                                       \
  } while (0)

__host__ __device__ static koi_f32_4 v2(koi_f32_2 v) { return koi_f32_4_make(v.x, v.y, 0.0f, 0.0f); }
__host__ __device__ static koi_f32_4 v4(koi_f32_4 v) { return v; }

/* Lane i's words are w[2i] and w[2i + 1]; it writes NT * NW words to bits
 * and NT * 2 vectors to vals from base = i * NT * NW. */
__host__ __device__ static void build(const unsigned *w, unsigned *bits, koi_f32_4 *vals, int i) {
  unsigned a = w[2 * i], b = w[2 * i + 1];
  int base = i * NT * NW;
  ONE(0, koi_unorm8x4, v4);
  ONE(1, koi_snorm8x4, v4);
  ONE(2, koi_unorm16x2, v2);
  ONE(3, koi_snorm16x2, v2);
  ONE(4, koi_unorm10_10_10_2, v4);
  ONE(5, koi_float16x2, v2);
  TWO(6, koi_unorm16x4);
  TWO(7, koi_snorm16x4);
  TWO(8, koi_float16x4);
}

__compute__ koi_workgroup_size(32, 1, 1)
void k_packedbits(const unsigned *w, unsigned *bits, koi_f32_4 *vals, int n) {
  int i = koi_global_id.x;
  if (i < n) build(w, bits, vals, i);
}

/* The example from the bug report: a value built in a device function. */
__device__ static float first_half(unsigned h) {
  koi_float16x2 p;
  p.bits = h;
  return koi_float16x2_unpack(p).x;
}
__compute__ koi_workgroup_size(1, 1, 1)
void k_first_half(const unsigned *h, float *out) { out[0] = first_half(h[0]); }

static int close(float d, float h) {
  if (d != d || h != h) return d != d && h != h;
  if (d == h) return 1;
  float e = fabsf(d - h);
  return e <= 1e-6f * fabsf(h) || e <= 1e-7f;
}

void test_packedbits(void) {
  enum { N = 64 };
  static unsigned w[2 * N], bits[N * NT * NW], hbits[N * NT * NW];
  static koi_f32_4 vals[N * NT * 2], hvals[N * NT * 2];
  /* Fixed words first (extremes, halves' special values), then pseudo-random ones. */
  static const unsigned fixed[] = {0x00000000u, 0xffffffffu, 0x80008000u, 0x7fff7fffu, 0x3c00bc00u,
                                   0x7c00fc00u, 0x7bff0001u, 0x83ff0400u, 0x7e000000u, 0x12345678u};
  unsigned x = 0x9e3779b9u;
  for (int i = 0; i < 2 * N; ++i) {
    x ^= x << 13, x ^= x >> 17, x ^= x << 5;
    w[i] = i < (int)(sizeof fixed / sizeof fixed[0]) ? fixed[i] : x;
  }
  memset(bits, 0xa5, sizeof bits);
  koi_dptr(unsigned) dw, db;
  koi_dptr(koi_f32_4) dv;
  OK(koi_malloc(&dw, sizeof w));
  OK(koi_malloc(&db, sizeof bits));
  OK(koi_malloc(&dv, sizeof vals));
  OK(koi_memcpy(dw, w, sizeof w));
  OK(koi_memcpy(db, bits, sizeof bits)); /* unwritten words stay 0xa5a5a5a5 on both sides */
  OK(koi_launch(k_packedbits, koi_dim3_make(N / 32, 1, 1), dw, db, dv, N));
  OK(koi_memcpy(bits, db, sizeof bits));
  OK(koi_memcpy(vals, dv, sizeof vals));
  memset(hbits, 0xa5, sizeof hbits);
  for (int i = 0; i < N; ++i) build(w, hbits, hvals, i);
  static const char *names[NT] = {"unorm8x4",        "snorm8x4",    "unorm16x2",   "snorm16x2",  "unorm10_10_10_2",
                                  "float16x2",       "unorm16x4",   "snorm16x4",   "float16x4"};
  int bad = 0;
  for (int i = 0; i < N; ++i)
    for (int k = 0; k < NT; ++k) {
      int o = (i * NT + k) * NW, ok = 1;
      for (int j = 0; j < NW; ++j) ok &= bits[o + j] == hbits[o + j];
      for (int j = 0; j < 2; ++j) {
        koi_f32_4 d = vals[o / 2 + j], h = hvals[o / 2 + j];
        ok &= close(d.x, h.x) && close(d.y, h.y) && close(d.z, h.z) && close(d.w, h.w);
      }
      if (!ok && bad++ < 8)
        fprintf(stderr,
                "packedbits lane %d %s: words %08x %08x -> bits %08x %08x %08x %08x (host %08x %08x %08x %08x), "
                "p (%g %g %g %g) host (%g %g %g %g), q (%g %g %g %g) host (%g %g %g %g)\n",
                i, names[k], w[2 * i], w[2 * i + 1], bits[o], bits[o + 1], bits[o + 2], bits[o + 3], hbits[o],
                hbits[o + 1], hbits[o + 2], hbits[o + 3], vals[o / 2].x, vals[o / 2].y, vals[o / 2].z,
                vals[o / 2].w, hvals[o / 2].x, hvals[o / 2].y, hvals[o / 2].z, hvals[o / 2].w, vals[o / 2 + 1].x,
                vals[o / 2 + 1].y, vals[o / 2 + 1].z, vals[o / 2 + 1].w, hvals[o / 2 + 1].x, hvals[o / 2 + 1].y,
                hvals[o / 2 + 1].z, hvals[o / 2 + 1].w);
    }
  CHECK(bad == 0);

  unsigned h = 0x3c004900u; /* x = 10, y = 1 */
  float r = 0;
  koi_dptr(unsigned) dh;
  koi_dptr(float) dr;
  OK(koi_malloc(&dh, sizeof h));
  OK(koi_malloc(&dr, sizeof r));
  OK(koi_memcpy(dh, &h, sizeof h));
  OK(koi_launch(k_first_half, koi_dim3_make(1, 1, 1), dh, dr));
  OK(koi_memcpy(&r, dr, sizeof r));
  CHECK(r == 10.0f);
}
