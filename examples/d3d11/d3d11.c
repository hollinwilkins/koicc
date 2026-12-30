/* The Direct3D 11 API (koid11_), developed on Linux through DXVK.
 *
 *  1. Pointers in memory: the host links nodes in device memory with their
 *     device addresses, and a __koid11_compute__ kernel walks the list
 *     through an __arena__ parameter (shader model 5.0 has no addresses:
 *     Koi keeps each binding's in the constant buffer).
 *  2. Generic code on the same context: a __compute__ kernel fills a
 *     koi_texture, and koi_texture_get_koid11 gives its koid11_texture.
 *  3. A vertex and a pixel shader sample it into a second texture, drawn
 *     with koid11_draw into the texture's render target view (and written
 *     as image.ppm if a file name is given).
 *
 * Linux only:  make CC=koicc && make run */
#include <koi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call)                                                                                              \
  do {                                                                                                           \
    koi_result r_ = (call);                                                                                      \
    if (r_ != KOI_SUCCESS) {                                                                                     \
      fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, koi_result_name(r_), koi_get_error_string());       \
      exit(1);                                                                                                   \
    }                                                                                                            \
  } while (0)

/* ---- 1. a linked list */
typedef struct Node {
  unsigned value;
  struct Node *next;
} Node;

__koid11_compute__ koi_workgroup_size(1, 1, 1)
void sum_list(__arena__ const Node *head, unsigned *sum, unsigned *count) {
  unsigned s = 0, n = 0;
  for (const Node *p = head; p != NULL; p = p->next) {
    s += p->value;
    ++n;
  }
  *sum = s;
  *count = n;
}

/* ---- 2. a checkerboard, written by generic code */
__compute__ koi_workgroup_size(8, 8, 1)
void checker(__texture_format__(rgba8unorm) koi_storage_texture2d tex) {
  koi_u32_3 g = koi_global_id;
  float c = ((g.x / 8 + g.y / 8) & 1) ? 1.0f : 0.25f;
  koi_storage_texture2d_store(tex, koi_i32_2_make((int)g.x, (int)g.y), koi_f32_4_make(c, c * 0.5f, 0.0f, 1.0f));
}

/* ---- 3. a triangle sampling it */
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} Varyings;

__koid11_vertex__ Varyings vs(float scale) {
  static const float px[3] = {0.0f, 1.0f, -1.0f}, py[3] = {1.0f, -1.0f, -1.0f};
  unsigned i = koi_vertex_index;
  Varyings o;
  o.pos = koi_f32_4_make(px[i] * scale, py[i] * scale, 0.0f, 1.0f);
  o.uv = koi_f32_2_make(px[i] * 0.5f + 0.5f, 0.5f - py[i] * 0.5f);
  return o;
}

__koid11_fragment__ koi_f32_4 fs(Varyings in, koid11_texture2d tex, koid11_sampler s) {
  return koi_texture2d_sample(tex, s, in.uv);
}

int main(int argc, char **argv) {
  koi_context *ctx;
  CHECK(koid11_init(&ctx));

  /* 1. Nodes in one allocation, linked with device addresses. */
  enum { NODES = 100 };
  Node host[NODES];
  koi_dptr(Node) nodes;
  koi_dptr(unsigned) sum;
  koi_dptr(unsigned) count;
  CHECK(koi_malloc(&nodes, sizeof host));
  CHECK(koi_malloc(&sum, sizeof(unsigned)));
  CHECK(koi_malloc(&count, sizeof(unsigned)));
  unsigned want = 0;
  for (int i = 0; i < NODES; ++i) {
    host[i].value = (unsigned)(i * i);
    host[i].next = i + 1 < NODES ? (Node *)nodes + i + 1 : NULL;
    want += host[i].value;
  }
  CHECK(koi_memcpy(nodes, host, sizeof host));
  CHECK(koid11_launch(sum_list, koi_dim3_make(1, 1, 1), nodes, sum, count));
  unsigned s, n;
  CHECK(koi_memcpy(&s, sum, sizeof s));
  CHECK(koi_memcpy(&n, count, sizeof n));
  if (n != NODES || s != want) {
    printf("d3d11: list sum %u over %u nodes, expected %u over %d\n", s, n, want, NODES);
    return 1;
  }
  printf("d3d11: a kernel walked a list of %u nodes the host linked (sum %u)\n", n, s);

  /* 2. A generic kernel's texture, and its Direct3D 11 views. */
  koi_texture *tex, *target;
  CHECK(koi_texture_create(koi_texture_desc(.width = 64, .height = 64), &tex));
  CHECK(koi_launch(checker, koi_dim3_make(8, 8, 1), tex));
  koid11_texture dtex = koi_texture_get_koid11(tex);
  printf("d3d11: a generic kernel filled a 64x64 texture (DXGI format %u)\n", dtex.format);

  /* 3. Drawn into a second texture's render target view. */
  enum { W = 128, H = 128 };
  CHECK(koi_texture_create(koi_texture_desc(.width = W, .height = H), &target));
  koid11_texture rt = koi_texture_get_koid11(target);
  koi_sampler smp;
  CHECK(koi_sampler_create(NULL, &smp));
  CHECK(koid11_draw(vs, fs,
                    koid11_draw_config(.color = {{rt.rtv, .clear = 1, .clear_color = {0, 0, 0.2f, 1}}},
                                       .vertex_count = 3),
                    (0.9f), (dtex.srv, koi_sampler_get_koid11(smp))));
  static unsigned char img[W * H * 4];
  CHECK(koid11_texture_read(&rt, 0, 0, img, 0));
  const unsigned char *center = img + ((H / 2) * W + W / 2) * 4, *corner = img;
  if (center[0] < 60 || center[2] != 0 || corner[2] < 40 || corner[0]) {
    printf("d3d11: unexpected pixels (center %u %u %u, corner %u %u %u)\n", center[0], center[1], center[2],
           corner[0], corner[1], corner[2]);
    return 1;
  }
  if (argc > 1) {
    FILE *f = fopen(argv[1], "wb");
    if (!f) {
      perror(argv[1]);
      return 1;
    }
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int i = 0; i < W * H; ++i) fwrite(img + 4 * i, 1, 3, f);
    fclose(f);
  }
  printf("d3d11: a triangle sampled it\n");

  printf("d3d11: ok\n");
  koi_sampler_destroy(smp);
  koi_texture_destroy(target);
  koi_texture_destroy(tex);
  CHECK(koi_free(nodes));
  CHECK(koi_free(sum));
  CHECK(koi_free(count));
  koi_context_destroy(ctx);
  return 0;
}
