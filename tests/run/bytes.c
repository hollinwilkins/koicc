/* Bytes and 16-bit values: loads through char and short pointers (signed
 * and unsigned), whole-word stores through packed types, packed component
 * reads and assignments, pack/unpack, and byte stores through _Atomic
 * unsigned char. */
#include "koitest.h"
#include <stdatomic.h>
#include <string.h>

__device__ static unsigned sum_bytes(const unsigned char *p, int n) {
  unsigned s = 0;
  for (int i = 0; i < n; ++i) s += p[i];
  return s;
}

__compute__ koi_workgroup_size(16, 1, 1)
void k_bytes(const unsigned char *ub, const signed char *sb, const unsigned short *uh, const short *sh,
             koi_u8_4 *packed, koi_i16_2 *pairs, int *out, _Atomic unsigned char *flags) {
  unsigned g = koi_global_id.x;
  int a = ub[g] + sb[g] * 1000;      /* sign extension */
  int b = uh[g] - sh[g];
  unsigned c = sum_bytes(ub + g, 4); /* template over a byte buffer */
  out[g * 3 + 0] = a;
  out[g * 3 + 1] = b;
  out[g * 3 + 2] = (int)c + (unsigned char)(ub[g] + 250) + (signed char)sb[g];

  koi_u8_4 v = koi_u8_4_make(g, g + 1, 300, ub[g]); /* 300 wraps to 44 */
  v.z = (unsigned char)(v.z + 1);
  koi_u32_4 w = koi_u8_4_unpack(v);
  packed[g] = koi_u8_4_pack(koi_u32_4_make(w.w, w.z, w.y, w.x)); /* reversed */
  packed[g].y += 2;

  koi_i16_2 s = pairs[g];
  int lo = s.x, hi = s.y;
  pairs[g] = koi_i16_2_make(hi, -lo);
  pairs[g].x = (short)(pairs[g].x * 2);

  unsigned before = atomic_load_explicit(&flags[g ^ 1u], memory_order_relaxed); /* 0xee or g^1 * 17 */
  atomic_store_explicit(&flags[g], (unsigned char)(g * 17), memory_order_relaxed);
  out[g * 3 + 1] += (int)(before != 0xeeu && before != (unsigned char)((g ^ 1u) * 17)) * 1000000;
}

void test_bytes(void) {
  enum { N = 16 };
  static unsigned char ub[N + 3], flags[N];
  memset(flags, 0xee, sizeof flags);
  static signed char sb[N];
  static unsigned short uh[N];
  static short sh[N];
  static koi_u8_4 packed[N];
  static koi_i16_2 pairs[N];
  static int out[N * 3];
  for (int i = 0; i < N + 3; ++i) ub[i] = (unsigned char)(i * 29 + 7);
  for (int i = 0; i < N; ++i) {
    sb[i] = (signed char)(i * 23 - 128);
    uh[i] = (unsigned short)(i * 4099 + 1);
    sh[i] = (short)(i * -2111 + 77);
    pairs[i] = koi_i16_2_make(i * 1000 - 9000, -i * 3);
  }
  koi_dptr(void) d[8];
  size_t sz[8] = {sizeof ub, sizeof sb, sizeof uh, sizeof sh, sizeof packed, sizeof pairs, sizeof out, sizeof flags};
  void *h[8] = {ub, sb, uh, sh, packed, pairs, out, flags};
  for (int i = 0; i < 8; ++i) {
    OK(koi_malloc(&d[i], sz[i]));
    OK(koi_memcpy(d[i], h[i], sz[i]));
  }
  KOITEST_OK_UNLESS_D3D12_LACKS(koi_launch(k_bytes, koi_dim3_make(1, 1, 1), d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]));
  for (int i = 4; i < 8; ++i) OK(koi_memcpy(h[i], d[i], sz[i]));
  for (int g = 0; g < N; ++g) {
    unsigned char ub0[N + 3];
    for (int i = 0; i < N + 3; ++i) ub0[i] = (unsigned char)(i * 29 + 7);
    signed char sbg = (signed char)(g * 23 - 128);
    CHECK(out[g * 3 + 0] == ub0[g] + sbg * 1000);
    CHECK(out[g * 3 + 1] == (unsigned short)(g * 4099 + 1) - (short)(g * -2111 + 77));
    CHECK(out[g * 3 + 2] == ub0[g] + ub0[g + 1] + ub0[g + 2] + ub0[g + 3] + (unsigned char)(ub0[g] + 250) + sbg);
    CHECK(packed[g].x == ub0[g] && packed[g].y == 45 + 2 && packed[g].z == (unsigned char)(g + 1) &&
          packed[g].w == (unsigned char)g);
    short lo = (short)(g * 1000 - 9000), hi = (short)(-g * 3);
    CHECK(pairs[g].x == (short)(hi * 2) && pairs[g].y == (short)-lo);
    CHECK(flags[g] == (unsigned char)(g * 17));
  }
}
