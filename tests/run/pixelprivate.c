/* __pixel_private__: a fragment shader's writes that only later draws'
 * fragments at the same pixel read keep the render pass on Metal (raster
 * order groups) and Vulkan (a by-region barrier before the next draw);
 * elsewhere the pass ends as without the promise. The results are the same
 * on every backend. */
#include "koitest.h"
#include <string.h>

#define W 16
#define H 16

typedef struct {
  koi_f32_4 pos __position__;
} PwVaryings;

/* The whole target, as one triangle. */
__vertex__ PwVaryings pwvs_full(void) {
  int i = (int)koi_vertex_index;
  PwVaryings o;
  o.pos = koi_f32_4_make(i == 1 ? 3.0f : -1.0f, i == 2 ? 3.0f : -1.0f, 0.0f, 1.0f);
  return o;
}

/* Writes its pixel's word (x + 100 y + k). */
__fragment__ void pwfs_write(PwVaryings in, __pixel_private__ unsigned *buf, unsigned k) {
  unsigned x = (unsigned)in.pos.x, y = (unsigned)in.pos.y;
  buf[y * W + x] = x + 100u * y + k;
}
/* Reads its pixel's word, adds k and writes it back. */
__fragment__ void pwfs_add(PwVaryings in, __pixel_private__ unsigned *buf, unsigned k) {
  unsigned x = (unsigned)in.pos.x, y = (unsigned)in.pos.y;
  buf[y * W + x] += k;
}
/* Reads its pixel's word into the target. */
typedef struct {
  unsigned v;
} PwOut;
__fragment__ PwOut pwfs_read(PwVaryings in, const unsigned *buf) {
  unsigned x = (unsigned)in.pos.x, y = (unsigned)in.pos.y;
  PwOut o = {buf[y * W + x]};
  return o;
}

/* A write, two read-modify-writes and a read; then the buffer as the host
 * sees it. */
void test_pixel_private(void) {
  if (koi_context_get_backend(NULL) == KOI_BACKEND_CPU) TEST_IGNORE_MESSAGE("no draws on the CPU runtime");
  if (koi_context_get_backend(NULL) == KOI_BACKEND_GLES20 || koi_context_get_backend(NULL) == KOI_BACKEND_GLES30)
    TEST_IGNORE_MESSAGE("OpenGL ES shaders don't write memory");
  koi_texture *rt;
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_UINT, .width = W, .height = H), &rt));
  koi_dptr(unsigned) buf;
  OK(koi_malloc(&buf, W * H * sizeof(unsigned)));
  OK(koi_memset(buf, 0, W * H * sizeof(unsigned)));
  OK(koi_draw(pwvs_full, pwfs_write,
              koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3), (), (buf, 7u)));
  OK(koi_draw(pwvs_full, pwfs_add, koi_draw_config(.color = {{rt}}, .vertex_count = 3), (),
              (buf, 1000u)));
  OK(koi_draw(pwvs_full, pwfs_add, koi_draw_config(.color = {{rt}}, .vertex_count = 3), (),
              (buf, 20000u)));
  OK(koi_draw(pwvs_full, pwfs_read, koi_draw_config(.color = {{rt}}, .vertex_count = 3), (), (buf)));
  static unsigned img[W * H], host[W * H];
  OK(koi_texture_read(rt, 0, 0, img, 0));
  OK(koi_memcpy(host, buf, sizeof host));
  int bad = 0;
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      unsigned want = (unsigned)(x + 100 * y) + 21007u;
      if ((img[y * W + x] != want || host[y * W + x] != want) && !bad++)
        printf("pixel (%d, %d): target %u, buffer %u, expected %u\n", x, y, img[y * W + x], host[y * W + x], want);
    }
  TEST_ASSERT_EQUAL_INT(0, bad);
  koi_free(buf);
  koi_texture_destroy(rt);
}
