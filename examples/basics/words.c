/* Bit-packed words in a shader: a list of 32-bit commands, each packing an
 * operation and a rectangle, is read by a fragment shader at every pixel,
 * which decodes them with shifts and masks, switches on the operation and
 * hashes with unsigned arithmetic into an r32uint target. The host runs the
 * same function (__host__ __device__) to check every pixel.
 *
 * It runs on the GPU backends and OpenGL ES 3.0 (WebGL 2), whose GLSL ES
 * 3.00 has unsigned integers, bitwise operators and switch; OpenGL ES 2.0
 * and the CPU runtime (no draws) report why they can't and skip. */
#include "common.h"

#define W 64
#define H 64

/* A command: the operation in bits 0-3, then the rectangle x0, y0, x1, y1
 * (inclusive) in 6 bits each. */
static unsigned command(unsigned op, unsigned x0, unsigned y0, unsigned x1, unsigned y1) {
  return op | x0 << 4 | y0 << 10 | x1 << 16 | y1 << 22;
}

/* One command applied to pixel (x, y)'s value v: shared by the shader and
 * the host. (Shaders index pointers themselves: on OpenGL ES a pointer
 * that device functions are passed can't be indexed.) */
__host__ __device__ static unsigned step(unsigned v, unsigned w, unsigned x, unsigned y) {
  unsigned x0 = (w >> 4) & 63u, y0 = (w >> 10) & 63u, x1 = (w >> 16) & 63u, y1 = (w >> 22) & 63u;
  if (x < x0 || x > x1 || y < y0 || y > y1) return v;
  switch (w & 15u) {
  case 0: v ^= w; break;
  case 1: v = (v << 3) | (v >> 29); break;
  case 2: v += x * 2654435761u + y; break;
  default: v = ~v;
  }
  return v * 16777619u;
}
static unsigned shade(const unsigned *cmds, unsigned n, unsigned x, unsigned y) {
  unsigned v = 0x811c9dc5u;
  for (unsigned i = 0; i < n; ++i) v = step(v, cmds[i], x, y);
  return v;
}

typedef struct {
  koi_f32_4 pos __position__;
} Out;
__vertex__ Out words_vs(void) {
  unsigned i = koi_vertex_index;
  Out o;
  o.pos = koi_f32_4_make((float)((i << 1) & 2u) * 2.0f - 1.0f, (float)(i & 2u) * 2.0f - 1.0f, 0.0f, 1.0f);
  return o;
}
typedef struct {
  unsigned v; /* (the r32uint target) */
} Pixel;
__fragment__ Pixel words_fs(Out in, const unsigned *cmds, unsigned n) {
  unsigned x = (unsigned)koi_frag_coord.x, y = (unsigned)koi_frag_coord.y;
  Pixel p = {0x811c9dc5u};
  for (unsigned i = 0; i < n; ++i) p.v = step(p.v, cmds[i], x, y);
  return p;
}

int main(void) {
  CHECK(koi_init(NULL, NULL));
  const char *backend = koi_backend_name(koi_context_get_backend(NULL));
  if (koi_kernel_supported(words_fs) != KOI_SUCCESS || koi_kernel_supported(words_vs) != KOI_SUCCESS) {
    printf("words: skipped on %s (%s)\n", backend, koi_get_error_string());
    return 0;
  }
  unsigned cmds[] = {command(0, 0, 0, 63, 63), command(2, 8, 4, 40, 50), command(1, 20, 0, 63, 31),
                     command(3, 0, 32, 31, 63), command(2, 30, 30, 33, 35), command(1, 0, 0, 5, 5)};
  unsigned n = sizeof cmds / sizeof *cmds;
  koi_dptr(unsigned) dcmds;
  CHECK(koi_malloc(&dcmds, sizeof cmds));
  CHECK(koi_memcpy(dcmds, cmds, sizeof cmds));
  koi_texture *target;
  CHECK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_UINT, .width = W, .height = H), &target));
  CHECK(koi_draw(words_vs, words_fs, koi_draw_config(.color = {{target}}, .vertex_count = 3), (), (dcmds, n)));
  static unsigned img[W * H];
  CHECK(koi_texture_read(target, 0, 0, img, 0));
  unsigned hash = 0;
  for (unsigned y = 0; y < H; ++y)
    for (unsigned x = 0; x < W; ++x) {
      unsigned want = shade(cmds, n, x, y);
      if (img[y * W + x] != want) {
        printf("words: pixel (%u, %u) is 0x%08x, expected 0x%08x (%s)\n", x, y, img[y * W + x], want, backend);
        return 1;
      }
      hash = (hash ^ want) * 16777619u;
    }
  printf("words: ok (%s), hash %08x\n", backend, hash);
  koi_texture_destroy(target);
  CHECK(koi_free(dcmds));
  return 0;
}
