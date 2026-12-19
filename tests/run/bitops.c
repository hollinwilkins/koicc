/* Bit operations: koi_count_one_bits, koi_first_trailing_bit,
 * koi_first_leading_bit, koi_reverse_bits, koi_extract_bits and
 * koi_insert_bits, on unsigned and int, on the device (WGSL's built-ins,
 * Metal's and GLSL's equivalents) against the host's C, bit for bit: zero,
 * one, the sign bit, all ones and other words, and offsets and counts at the
 * edges (count 0, offset + count = 32, and past 32, which WGSL clamps). */
#include "koitest.h"

static const unsigned XS[] = {0x00000000u, 0x00000001u, 0x80000000u, 0xffffffffu, 0x7fffffffu,
                              0x12345678u, 0x00f0f000u, 0xdeadbeefu, 0x00000100u, 0xfffffffeu};
/* (offset, count) */
static const unsigned OC[][2] = {{0, 0},  {5, 0},  {31, 0}, {32, 0}, {0, 32}, {1, 31}, {31, 1}, {16, 16},
                                 {4, 28}, {28, 4}, {0, 1},  {8, 8},  {3, 13}, {40, 3}, {20, 20}, {0, 40}};
enum { NX = sizeof XS / sizeof XS[0], NOC = sizeof OC / sizeof OC[0], PER = 8 + 4 * NOC, N = NX * 2 };

/* Lane i: every operation on x = xs[i] (as unsigned and as int), y = ys[i]
 * the insert source; writes PER words from out + i * PER. */
__host__ __device__ static void ops(const unsigned *xs, const unsigned *ys, const unsigned *oc, unsigned *out, int i) {
  unsigned x = xs[i], y = ys[i];
  int s = (int)x, t = (int)y;
  unsigned *o = out + i * PER;
  o[0] = koi_count_one_bits(x);
  o[1] = koi_first_trailing_bit(x);
  o[2] = koi_first_leading_bit(x);
  o[3] = koi_reverse_bits(x);
  o[4] = (unsigned)koi_count_one_bits(s);
  o[5] = (unsigned)koi_first_trailing_bit(s);
  o[6] = (unsigned)koi_first_leading_bit(s);
  o[7] = (unsigned)koi_reverse_bits(s);
  for (int k = 0; k < NOC; ++k) {
    unsigned off = oc[2 * k], cnt = oc[2 * k + 1];
    o[8 + 4 * k + 0] = koi_extract_bits(x, off, cnt);
    o[8 + 4 * k + 1] = (unsigned)koi_extract_bits(s, off, cnt);
    o[8 + 4 * k + 2] = koi_insert_bits(x, y, off, cnt);
    o[8 + 4 * k + 3] = (unsigned)koi_insert_bits(s, t, off, cnt);
  }
}

__compute__ koi_workgroup_size(32, 1, 1)
void k_bitops(const unsigned *xs, const unsigned *ys, const unsigned *oc, unsigned *out, int n) {
  int i = koi_global_id.x;
  if (i < n) ops(xs, ys, oc, out, i);
}

void test_bitops(void) {
  /* Hand-checked host values (WGSL's results). */
  CHECK(koi_count_one_bits(0u) == 0u && koi_count_one_bits(0xffffffffu) == 32u && koi_count_one_bits(-1) == 32);
  CHECK(koi_first_trailing_bit(0u) == 0xffffffffu && koi_first_trailing_bit(0) == -1);
  CHECK(koi_first_trailing_bit(0x80000000u) == 31u && koi_first_trailing_bit(1u) == 0u);
  CHECK(koi_first_leading_bit(0u) == 0xffffffffu && koi_first_leading_bit(1u) == 0u);
  CHECK(koi_first_leading_bit(0x80000000u) == 31u && koi_first_leading_bit(0) == -1 && koi_first_leading_bit(-1) == -1);
  CHECK(koi_first_leading_bit(-2) == 0 && koi_first_leading_bit((int)0x80000000u) == 30 && koi_first_leading_bit(5) == 2);
  CHECK(koi_reverse_bits(1u) == 0x80000000u && koi_reverse_bits(0x12345678u) == 0x1e6a2c48u);
  CHECK(koi_extract_bits(0xdeadbeefu, 0u, 32u) == 0xdeadbeefu && koi_extract_bits(0xdeadbeefu, 4u, 0u) == 0u);
  CHECK(koi_extract_bits(0xdeadbeefu, 28u, 4u) == 0xdu && koi_extract_bits((int)0xdeadbeefu, 28u, 4u) == -3);
  CHECK(koi_extract_bits(0xdeadbeefu, 31u, 1u) == 1u && koi_extract_bits((int)0xdeadbeefu, 31u, 1u) == -1);
  CHECK(koi_extract_bits(0xdeadbeefu, 20u, 20u) == 0xdeau && koi_extract_bits(0xdeadbeefu, 40u, 3u) == 0u);
  CHECK(koi_insert_bits(0xffffffffu, 0u, 0u, 32u) == 0u && koi_insert_bits(0xffffffffu, 0u, 4u, 0u) == 0xffffffffu);
  CHECK(koi_insert_bits(0u, 0xffffffffu, 28u, 4u) == 0xf0000000u && koi_insert_bits(0u, 3u, 30u, 9u) == 0xc0000000u);
  CHECK(koi_insert_bits(0x12345678u, 0xabu, 8u, 8u) == 0x1234ab78u);

  static unsigned xs[N], ys[N], oc[2 * NOC], out[N * PER], hout[N * PER];
  for (int i = 0; i < N; ++i) {
    xs[i] = XS[i % NX];
    ys[i] = i < NX ? 0xa5a5a5a5u : ~XS[i % NX]; /* two insert sources per x */
  }
  for (int k = 0; k < NOC; ++k) oc[2 * k] = OC[k][0], oc[2 * k + 1] = OC[k][1];
  koi_dptr(unsigned) dx, dy, doc, dout;
  OK(koi_malloc(&dx, sizeof xs));
  OK(koi_malloc(&dy, sizeof ys));
  OK(koi_malloc(&doc, sizeof oc));
  OK(koi_malloc(&dout, sizeof out));
  OK(koi_memcpy(dx, xs, sizeof xs));
  OK(koi_memcpy(dy, ys, sizeof ys));
  OK(koi_memcpy(doc, oc, sizeof oc));
  OK(koi_launch(k_bitops, koi_dim3_make((N + 31) / 32, 1, 1), dx, dy, doc, dout, N));
  OK(koi_memcpy(out, dout, sizeof out));
  for (int i = 0; i < N; ++i) ops(xs, ys, oc, hout, i);
  static const char *names[8] = {"count_one_bits(u)", "first_trailing_bit(u)", "first_leading_bit(u)", "reverse_bits(u)",
                                 "count_one_bits(i)", "first_trailing_bit(i)", "first_leading_bit(i)", "reverse_bits(i)"};
  static const char *xnames[4] = {"extract_bits(u)", "extract_bits(i)", "insert_bits(u)", "insert_bits(i)"};
  int bad = 0;
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < PER; ++j) {
      unsigned d = out[i * PER + j], h = hout[i * PER + j];
      if (d == h) continue;
      if (bad++ < 16) {
        if (j < 8)
          fprintf(stderr, "bitops: %s(0x%08x) = 0x%08x on the device, 0x%08x on the host\n", names[j], xs[i], d, h);
        else
          fprintf(stderr, "bitops: %s(0x%08x, y 0x%08x, offset %u, count %u) = 0x%08x on the device, 0x%08x on the host\n",
                  xnames[(j - 8) % 4], xs[i], ys[i], OC[(j - 8) / 4][0], OC[(j - 8) / 4][1], d, h);
      }
    }
  CHECK(bad == 0);
}
