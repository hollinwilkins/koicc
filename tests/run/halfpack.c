/* Half-float packing: koi_float16x2/x4 packed and unpacked on the device
 * (WGSL's pack2x16float and unpack2x16float, Metal's half2, SPIR-V's
 * PackHalf2x16) must match the host's C conversion bit for bit: rounding to
 * nearest even, signed zeros, subnormals both ways, the largest finite half,
 * overflow to infinity, infinities, NaN and HDR values above 1. */
#include "koitest.h"
#include <string.h>

__compute__ koi_workgroup_size(32, 1, 1)
void k_halfpack(const koi_f32_2 *f2, const koi_f32_4 *f4, koi_float16x2 *p2, koi_float16x4 *p4,
                const koi_float16x2 *h2, const koi_float16x4 *h4, koi_f32_2 *u2, koi_f32_4 *u4, int n) {
  int i = koi_global_id.x;
  if (i >= n) return;
  p2[i] = koi_float16x2_pack(f2[i]);
  p4[i] = koi_float16x4_pack(f4[i]);
  u2[i] = koi_float16x2_unpack(h2[i]);
  u4[i] = koi_float16x4_unpack(h4[i]);
}

static float fbits(unsigned u) { float f; memcpy(&f, &u, 4); return f; }
static unsigned ubits(float f) { unsigned u; memcpy(&u, &f, 4); return u; }

/* Floats to pack, as their bits (exact and independent of the compiler). */
static const unsigned FIN[] = {
  0x00000000u, 0x80000000u,                           /* +0, -0 */
  0x3f800000u, 0xbf800000u, 0x3f000000u, 0x3dcccccdu, /* 1, -1, 0.5, 0.1 */
  0x3eaaaaabu, 0xc0490fdbu,                           /* 1/3, -pi */
  0x3f801000u, 0x3f803000u, 0x3f800fffu,              /* 1 + 2^-11 (tie: even, 1), 1 + 3*2^-11 (tie: up), below */
  0x477fe000u, 0xc77fe000u,                           /* 65504, -65504: the largest finite half */
  0x477fefffu, 0x477ff000u, 0xc77ff000u,              /* just below 65520 (to 65504), 65520 and -65520 (to inf) */
  0x47c35000u, 0xc9742400u, 0x7f7fffffu,              /* 100000, -1e6, FLT_MAX: overflow to infinity */
  0x7f800000u, 0xff800000u, 0x7fc00000u,              /* inf, -inf, NaN */
  0x33800000u, 0xb3800000u,                           /* 2^-24, -2^-24: the smallest subnormal */
  0x387fc000u, 0x38800000u, 0x387ff000u,              /* the largest subnormal, the smallest normal, a subnormal rounding up to it */
  0x33000000u, 0xb3000000u, 0x33000001u,              /* 2^-25 (tie: to +0), -2^-25 (to -0), just above (to 2^-24) */
  0x33c00000u, 0x34200000u,                           /* 3*2^-25 (tie: up to 2*2^-24), 5*2^-25 (tie: down to 2*2^-24) */
  0x32800000u, 0xb2800000u, 0x2edbe6ffu, 0x00000001u, /* 2^-26, -2^-26, 1e-10, the smallest f32 subnormal: to ±0 */
  0x37000000u, 0x3a83126fu,                           /* 2^-17 (a subnormal half), 0.001 */
  0x40200000u, 0x41800000u, 0x447a1333u, 0x4588f59au, /* HDR: 2.5, 16, 1000.3, 4382.7 */
  0x42c80000u, 0x461c4000u, 0x4b189680u, 0xc2f6e979u, /* 100, 10000, 1e7, -123.456 */
};
/* Halves to unpack. */
static const unsigned short HIN[] = {
  0x0000, 0x8000, 0x3c00, 0xbc00, 0x3800, 0x2e66, 0x3555, /* ±0, ±1, 0.5, ~0.1, ~1/3 */
  0x0001, 0x8001, 0x0002, 0x0155, 0x03ff, 0x83ff,         /* subnormals */
  0x0400, 0x8400, 0x7bff, 0xfbff, 0x7bfe,                 /* smallest normal, ±65504, 65472 */
  0x7c00, 0xfc00, 0x7e00, 0xfe01,                         /* ±inf, NaN */
  0x4100, 0x4c00, 0x63d0, 0x6c48, 0x5640, 0xd7b7,         /* HDR: 2.5, 16, 1000, 4384, 100, -123.4 */
};
enum { NF = sizeof FIN / sizeof FIN[0], NH = sizeof HIN / sizeof HIN[0], N = 64 };

static int is_nan_half(unsigned h) { return (h & 0x7c00u) == 0x7c00u && (h & 0x3ffu); }
/* Bit-for-bit equal halves, or both NaN (WGSL leaves NaN payloads open). */
static int same_half(unsigned a, unsigned b) { return a == b || (is_nan_half(a) && is_nan_half(b)); }
static int same_float(float a, float b) {
  return ubits(a) == ubits(b) || (a != a && b != b);
}

void test_halfpack(void) {
  CHECK(sizeof(koi_float16x2) == 4 && sizeof(koi_float16x4) == 8 && _Alignof(koi_float16x4) == 8);
  /* Host spot checks against hand-computed bits: x in the low 16 bits. */
  koi_float16x2 a = koi_float16x2_pack(koi_f32_2_make(1.0f, -2.0f));
  CHECK(a.bits == 0xc0003c00u);
  koi_float16x4 b = koi_float16x4_pack(koi_f32_4_make(65504.0f, 65520.0f, fbits(0x33800000u), fbits(0x33000000u)));
  CHECK(b.bits[0] == 0x7c007bffu && b.bits[1] == 0x00000001u);
  koi_f32_2 c = koi_float16x2_unpack((koi_float16x2){0x83ff0001u});
  CHECK(ubits(c.x) == 0x33800000u && ubits(c.y) == 0xb87fc000u);
  koi_f32_4 d = koi_float16x4_unpack((koi_float16x4){{0xfc007c00u, 0x7bff4900u}});
  CHECK(d.x == 1.0f / 0.0f && d.y == -1.0f / 0.0f && d.z == 10.0f && d.w == 65504.0f);
  /* Round trips: every finite half unpacks and packs back to itself. */
  for (unsigned h = 0; h < 0x10000u; h += 2) {
    koi_float16x2 p = {h | ((h + 1) << 16)};
    koi_float16x2 q = koi_float16x2_pack(koi_float16x2_unpack(p));
    CHECK(same_half(q.bits & 0xffffu, h) && same_half(q.bits >> 16, h + 1));
  }

  /* The device against the host. Each lane packs FIN values starting at a
   * different offset, so every value lands in every component. */
  static koi_f32_2 f2[N], u2[N], hu2[N];
  static koi_f32_4 f4[N], u4[N], hu4[N];
  static koi_float16x2 p2[N], h2[N];
  static koi_float16x4 p4[N], h4[N];
  for (int i = 0; i < N; ++i) {
    f2[i] = koi_f32_2_make(fbits(FIN[i % NF]), fbits(FIN[(i + 7) % NF]));
    f4[i] = koi_f32_4_make(fbits(FIN[i % NF]), fbits(FIN[(i + 3) % NF]), fbits(FIN[(i + 11) % NF]),
                           fbits(FIN[(i + 19) % NF]));
    h2[i].bits = HIN[i % NH] | (unsigned)HIN[(i + 5) % NH] << 16;
    h4[i].bits[0] = HIN[i % NH] | (unsigned)HIN[(i + 3) % NH] << 16;
    h4[i].bits[1] = HIN[(i + 9) % NH] | (unsigned)HIN[(i + 17) % NH] << 16;
  }
  koi_dptr(koi_f32_2) df2, du2;
  koi_dptr(koi_f32_4) df4, du4;
  koi_dptr(koi_float16x2) dp2, dh2;
  koi_dptr(koi_float16x4) dp4, dh4;
  OK(koi_malloc(&df2, sizeof f2));
  OK(koi_malloc(&df4, sizeof f4));
  OK(koi_malloc(&dp2, sizeof p2));
  OK(koi_malloc(&dp4, sizeof p4));
  OK(koi_malloc(&dh2, sizeof h2));
  OK(koi_malloc(&dh4, sizeof h4));
  OK(koi_malloc(&du2, sizeof u2));
  OK(koi_malloc(&du4, sizeof u4));
  OK(koi_memcpy(df2, f2, sizeof f2));
  OK(koi_memcpy(df4, f4, sizeof f4));
  OK(koi_memcpy(dh2, h2, sizeof h2));
  OK(koi_memcpy(dh4, h4, sizeof h4));
  OK(koi_launch(k_halfpack, koi_dim3_make(N / 32, 1, 1), df2, df4, dp2, dp4, dh2, dh4, du2, du4, N));
  OK(koi_memcpy(p2, dp2, sizeof p2));
  OK(koi_memcpy(p4, dp4, sizeof p4));
  OK(koi_memcpy(u2, du2, sizeof u2));
  OK(koi_memcpy(u4, du4, sizeof u4));
  int bad = 0;
  for (int i = 0; i < N; ++i) {
    koi_float16x2 e2 = koi_float16x2_pack(f2[i]);
    koi_float16x4 e4 = koi_float16x4_pack(f4[i]);
    hu2[i] = koi_float16x2_unpack(h2[i]);
    hu4[i] = koi_float16x4_unpack(h4[i]);
    int ok = same_half(p2[i].bits & 0xffffu, e2.bits & 0xffffu) && same_half(p2[i].bits >> 16, e2.bits >> 16) &&
             same_half(p4[i].bits[0] & 0xffffu, e4.bits[0] & 0xffffu) &&
             same_half(p4[i].bits[0] >> 16, e4.bits[0] >> 16) &&
             same_half(p4[i].bits[1] & 0xffffu, e4.bits[1] & 0xffffu) &&
             same_half(p4[i].bits[1] >> 16, e4.bits[1] >> 16) && same_float(u2[i].x, hu2[i].x) &&
             same_float(u2[i].y, hu2[i].y) && same_float(u4[i].x, hu4[i].x) && same_float(u4[i].y, hu4[i].y) &&
             same_float(u4[i].z, hu4[i].z) && same_float(u4[i].w, hu4[i].w);
    if (!ok && bad++ < 8)
      fprintf(stderr,
              "halfpack lane %d: pack2 (%08x %08x) -> %08x, host %08x; pack4 (%08x %08x %08x %08x) -> %08x %08x, "
              "host %08x %08x; unpack2 %08x -> %08x %08x, host %08x %08x; unpack4 %08x %08x -> %08x %08x %08x "
              "%08x, host %08x %08x %08x %08x\n",
              i, ubits(f2[i].x), ubits(f2[i].y), p2[i].bits, e2.bits, ubits(f4[i].x), ubits(f4[i].y),
              ubits(f4[i].z), ubits(f4[i].w), p4[i].bits[0], p4[i].bits[1], e4.bits[0], e4.bits[1], h2[i].bits,
              ubits(u2[i].x), ubits(u2[i].y), ubits(hu2[i].x), ubits(hu2[i].y), h4[i].bits[0], h4[i].bits[1],
              ubits(u4[i].x), ubits(u4[i].y), ubits(u4[i].z), ubits(u4[i].w), ubits(hu4[i].x), ubits(hu4[i].y),
              ubits(hu4[i].z), ubits(hu4[i].w));
  }
  CHECK(bad == 0);
}
