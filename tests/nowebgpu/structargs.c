/* Structs passed by value in a build without WebGPU (nowebgpu.* tests). The
 * launch stub's signature reproduces them member by member: as an array of
 * bytes the calling convention passed them differently from the host's real
 * type (a koi_f32_4's floats in vector registers, bytes in integer ones), so
 * the arguments after them arrived in the wrong place. The draw is the
 * koivg case: a fragment shader taking its varyings struct, then a texture
 * (the texture arrived NULL). */
#include "../../examples/basics/common.h"
#include <string.h>

/* (16 bytes or less: larger structs go in memory either way.) */
typedef struct {
  float scale, offset;
  int n;
  float unused;
} Params;

__compute__ koi_workgroup_size(64, 1, 1)
void structargs_k(Params p, float *out, float bias) {
  int i = koi_global_id.x;
  if (i < p.n) out[i] = (float)i * p.scale + p.offset + bias;
}

typedef struct {
  koi_f32_4 pos __position__;
} Varyings;

__vertex__ Varyings structargs_vs(void) {
  int i = (int)koi_vertex_index;
  float x = i == 1 ? 2.0f : 0.0f, y = i == 2 ? 2.0f : 0.0f;
  Varyings o;
  o.pos = koi_f32_4_make(x * 2.0f - 1.0f, 1.0f - y * 2.0f, 0.5f, 1.0f);
  return o;
}
__fragment__ koi_f32_4 structargs_fs(Varyings in, koi_texture2d t, koi_sampler s, float k) {
  koi_f32_4 c = koi_texture2d_sample(t, s, koi_f32_2_make(in.pos.x / 4.0f, in.pos.y / 4.0f)); /* nearest, at texel centres */
  return k == 1.0f ? c : koi_f32_4_make(1.0f, 0.0f, 1.0f, 1.0f);
}

int main(void) {
  CHECK(koi_init(NULL, NULL));
  enum { N = 100 };
  koi_dptr(float) d;
  CHECK(koi_malloc(&d, N * sizeof(float)));
  Params p = {2.0f, 20.0f, N, 0.0f};
  CHECK(koi_launch(structargs_k, koi_dim3_make((N + 63) / 64, 1, 1), p, d, 0.5f));
  float out[N];
  CHECK(koi_memcpy(out, d, sizeof out));
  for (int i = 0; i < N; ++i)
    if (out[i] != (float)i * 2.0f + 20.5f) {
      printf("structargs: kernel: out[%d] is %g, expected %g\n", i, out[i], (float)i * 2.0f + 20.5f);
      return 1;
    }
  CHECK(koi_free(d));
  if (koi_context_get_backend(NULL) != KOI_BACKEND_CPU) { /* (no draws on the CPU runtime) */
    enum { W = 4 };
    koi_texture *src, *dst;
    koi_sampler nearest;
    CHECK(koi_sampler_create(NULL, &nearest));
    CHECK(koi_texture_create(koi_texture_desc(.width = W, .height = W), &src));
    CHECK(koi_texture_create(koi_texture_desc(.width = W, .height = W), &dst));
    unsigned char px[W * W * 4], img[W * W * 4];
    for (int i = 0; i < W * W * 4; ++i) px[i] = (unsigned char)(i * 2);
    CHECK(koi_texture_write(src, 0, 0, px, 0));
    CHECK(koi_draw(structargs_vs, structargs_fs, koi_draw_config(.color = {{dst}}, .vertex_count = 3), (), (src, nearest, 1.0f)));
    CHECK(koi_texture_read(dst, 0, 0, img, 0));
    if (memcmp(px, img, sizeof img)) {
      printf("structargs: draw: the target isn't the texture's copy\n");
      return 1;
    }
    koi_texture_destroy(src);
    koi_texture_destroy(dst);
    koi_sampler_destroy(nearest);
  }
  printf("structargs: ok\n");
  return 0;
}
