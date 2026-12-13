/* The Vulkan API (koiv_): what Vulkan has beyond the generic API.
 *
 *  1. Real pointers and doubles: the host links nodes in device memory with
 *     plain pointers, and a __koiv_compute__ kernel walks the list, summing
 *     in double precision.
 *  2. A geometry shader turns points into squares, drawn into a koiv_texture
 *     (written as image.ppm if a file name is given).
 *  3. A cooperative matrix multiplies a tile on the GPU's matrix units, at a
 *     shape the device lists (16x16x16 on NVIDIA, 8x8x8 on lavapipe).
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

/* ---- 1. a list of doubles */
typedef struct Node {
  double value;
  struct Node *next;
} Node;

__koiv_compute__ koi_workgroup_size(1, 1, 1)
void sum_list(const Node *head, double *sum, long long *count) {
  double s = 0.0;
  long long n = 0;
  for (const Node *p = head; p != NULL; p = p->next) {
    s += p->value;
    ++n;
  }
  *sum = s;
  *count = n;
}

/* ---- 2. points to squares */
typedef struct {
  koi_f32_4 pos __position__;
} Point;
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 color;
} Corner;

__koiv_vertex__ Point point(const koi_f32_2 *centers) {
  Point o;
  koi_f32_2 c = centers[koi_vertex_index];
  o.pos = koi_f32_4_make(c.x, c.y, 0.0f, 1.0f);
  return o;
}

__koiv_geometry__ koiv_geometry_output(triangle_strip, 4)
void square(const Point in[1], float half) {
  float shade = 0.4f + 0.2f * (float)koiv_primitive_id;
  for (int i = 0; i < 4; ++i) {
    Corner o;
    o.pos = koi_f32_4_make(in[0].pos.x + ((i & 1) ? half : -half), in[0].pos.y + ((i & 2) ? half : -half), 0.0f, 1.0f);
    o.color = koi_f32_4_make(shade, 1.0f - shade, (i & 1) ? 1.0f : 0.0f, 1.0f);
    koiv_emit_vertex(o);
  }
  koiv_end_primitive();
}

__koiv_fragment__ koi_f32_4 shade(Corner in) { return in.color; }

/* ---- 3. a cooperative matrix tile: C = A * B */
#define TILE(n)                                                                                         \
  __koiv_compute__ koi_workgroup_size(32, 1, 1)                                                         \
  void tile##n(const koi_f16 *a, const koi_f16 *b, float *c) {                                          \
    koiv_coopmat_f16_##n##x##n##_a ma;                                                                  \
    koiv_coopmat_f16_##n##x##n##_b mb;                                                                  \
    koiv_coopmat_f32_##n##x##n##_acc mc;                                                                \
    koiv_coopmat_load(ma, a, n, KOIV_COOPMAT_ROW_MAJOR);                                                \
    koiv_coopmat_load(mb, b, n, KOIV_COOPMAT_ROW_MAJOR);                                                \
    koiv_coopmat_fill(mc, 0.0f);                                                                        \
    koiv_coopmat_mul_add(mc, ma, mb, mc);                                                               \
    koiv_coopmat_store(mc, c, n, KOIV_COOPMAT_ROW_MAJOR);                                               \
  }
TILE(8)
TILE(16)

/* The f16 x f16 + f32 shape of size n x n x n, if the device has it. */
static int has_shape(unsigned n) {
  koiv_coopmat_shape shapes[64];
  uint32_t count = 64;
  if (koiv_coopmat_shapes(shapes, &count) != KOI_SUCCESS) return 0;
  for (uint32_t i = 0; i < count; ++i)
    if (shapes[i].m == n && shapes[i].n == n && shapes[i].k == n && shapes[i].a == VK_COMPONENT_TYPE_FLOAT16_KHR &&
        shapes[i].b == VK_COMPONENT_TYPE_FLOAT16_KHR && shapes[i].c == VK_COMPONENT_TYPE_FLOAT32_KHR &&
        shapes[i].result == VK_COMPONENT_TYPE_FLOAT32_KHR)
      return 1;
  return 0;
}

int main(int argc, char **argv) {
  koi_context *ctx;
  CHECK(koiv_init(&ctx));

  /* 1. Nodes in one allocation, linked with device addresses. */
  enum { NODES = 100 };
  Node host[NODES];
  koi_dptr(Node) nodes;
  koi_dptr(double) sum;
  koi_dptr(long long) count;
  CHECK(koi_malloc(&nodes, sizeof host));
  CHECK(koi_malloc(&sum, sizeof(double)));
  CHECK(koi_malloc(&count, sizeof(long long)));
  for (int i = 0; i < NODES; ++i) {
    host[i].value = 1.0 / (double)((i + 1) * (i + 1)); /* toward pi^2 / 6 */
    host[i].next = i + 1 < NODES ? (Node *)nodes + i + 1 : NULL;
  }
  CHECK(koi_memcpy(nodes, host, sizeof host));
  CHECK(koiv_launch(sum_list, koi_dim3_make(1, 1, 1), nodes, sum, count));
  double s;
  long long n;
  CHECK(koi_memcpy(&s, sum, sizeof s));
  CHECK(koi_memcpy(&n, count, sizeof n));
  double want = 0.0;
  for (int i = 0; i < NODES; ++i) want += host[i].value;
  if (n != NODES || s != want) {
    printf("vulkan: list sum %.17g over %lld nodes, expected %.17g over %d\n", s, n, want, NODES);
    return 1;
  }
  printf("vulkan: list of %lld doubles sums to %.15f\n", n, s);

  /* 2. Two points, each a square. */
  enum { W = 128, H = 128 };
  koiv_texture rt;
  CHECK(koiv_texture_create(koiv_texture_desc(.format = VK_FORMAT_R8G8B8A8_UNORM, .width = W, .height = H), &rt));
  CHECK(koiv_texture_clear(&rt, &(VkClearValue){.color = {.float32 = {0, 0, 0, 1}}}));
  koi_f32_2 centers[2] = {{-0.5f, 0.5f}, {0.5f, -0.5f}};
  koi_dptr(koi_f32_2) dcenters;
  CHECK(koi_malloc(&dcenters, sizeof centers));
  CHECK(koi_memcpy(dcenters, centers, sizeof centers));
  CHECK(koiv_draw_geometry(point, square, Corner, shade,
                           koiv_draw_config(.color = {{rt.view}}, .vertex_count = 2,
                                            .topology = KOIV_TOPOLOGY_POINT_LIST),
                           (dcenters), (0.25f), ()));
  static unsigned char img[W * H * 4];
  CHECK(koiv_texture_read(&rt, 0, 0, img, 0));
  const unsigned char *in_first = img + ((H / 4) * W + W / 4) * 4, *between = img + ((H / 2) * W + W / 2) * 4;
  if (in_first[0] < 90 || in_first[1] < 140 || between[0] || between[1]) {
    printf("vulkan: unexpected pixels\n");
    return 1;
  }
  if (argc > 1) {
    FILE *f = fopen(argv[1], "wb");
    if (!f) { perror(argv[1]); return 1; }
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int i = 0; i < W * H; ++i) fwrite(img + 4 * i, 1, 3, f);
    fclose(f);
  }
  printf("vulkan: a geometry shader drew 2 squares\n");

  /* 3. One tile, at the size the device has. */
  unsigned t = has_shape(16) ? 16 : has_shape(8) ? 8 : 0;
  if (!t) {
    printf("vulkan: no f16 cooperative matrices on this device\n");
  } else {
    koi_f16 a[256], b[256];
    float c[256];
    for (unsigned i = 0; i < t * t; ++i) a[i] = (koi_f16)(float)(i % 3), b[i] = (koi_f16)(float)(i % 5 == 0);
    koi_dptr(koi_f16) da, db;
    koi_dptr(float) dc;
    CHECK(koi_malloc(&da, sizeof a));
    CHECK(koi_malloc(&db, sizeof b));
    CHECK(koi_malloc(&dc, sizeof c));
    CHECK(koi_memcpy(da, a, sizeof a));
    CHECK(koi_memcpy(db, b, sizeof b));
    if (t == 16) CHECK(koiv_launch(tile16, koi_dim3_make(1, 1, 1), da, db, dc));
    else CHECK(koiv_launch(tile8, koi_dim3_make(1, 1, 1), da, db, dc));
    CHECK(koi_memcpy(c, dc, sizeof c));
    for (unsigned i = 0; i < t; ++i)
      for (unsigned j = 0; j < t; ++j) {
        float e = 0.0f;
        for (unsigned k = 0; k < t; ++k) e += (float)a[i * t + k] * (float)b[k * t + j];
        if (c[i * t + j] != e) {
          printf("vulkan: tile[%u][%u] is %g, expected %g\n", i, j, c[i * t + j], e);
          return 1;
        }
      }
    printf("vulkan: the %ux%u cooperative matrix tile is right\n", t, t);
    CHECK(koi_free(da));
    CHECK(koi_free(db));
    CHECK(koi_free(dc));
  }

  printf("vulkan: ok\n");
  koiv_texture_destroy(&rt);
  CHECK(koi_free(dcenters));
  CHECK(koi_free(nodes));
  CHECK(koi_free(sum));
  CHECK(koi_free(count));
  koi_context_destroy(ctx);
  return 0;
}
