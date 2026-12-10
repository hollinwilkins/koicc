/* Microbenchmark (I10.1): the cost of arena (untyped array<u32>) access
 * against typed bindings, for streaming reads, struct reads and pointer
 * chasing. See docs/research/r7-arenas.md.
 *   koicc -O2 arena.c -o arena && ./arena */
#define _POSIX_C_SOURCE 199309L
#include <koi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { T = 1 << 16, K = 16, N = T * K, STEPS = 64 };

struct p4 { float x, y, z, w; };
struct node { float value; struct node *next; };

__compute__ koi_workgroup_size(64, 1, 1)
void seq_typed(const float *a, float *out) {
  unsigned i = koi_global_id.x;
  float s = 0;
  for (unsigned k = 0; k < K; ++k) s += a[i + k * T];
  out[i] = s;
}
__compute__ koi_workgroup_size(64, 1, 1)
void seq_arena(const void *arena, float *out) {
  const float *a = arena;
  unsigned i = koi_global_id.x;
  float s = 0;
  for (unsigned k = 0; k < K; ++k) s += a[i + k * T];
  out[i] = s;
}
__compute__ koi_workgroup_size(64, 1, 1)
void struct_typed(const struct p4 *a, float *out) {
  unsigned i = koi_global_id.x;
  float s = 0;
  for (unsigned k = 0; k < K / 4; ++k) {
    struct p4 p = a[i + k * T];
    s += p.x * p.y + p.z * p.w;
  }
  out[i] = s;
}
__compute__ koi_workgroup_size(64, 1, 1)
void struct_arena(const void *arena, float *out) {
  const struct p4 *a = arena;
  unsigned i = koi_global_id.x;
  float s = 0;
  for (unsigned k = 0; k < K / 4; ++k) {
    struct p4 p = a[i + k * T];
    s += p.x * p.y + p.z * p.w;
  }
  out[i] = s;
}
__compute__ koi_workgroup_size(64, 1, 1)
void chase_index(const int *next, const float *val, float *out) {
  unsigned i = koi_global_id.x;
  int j = (int)i;
  float s = 0;
  for (int k = 0; k < STEPS; ++k) {
    s += val[j];
    j = next[j];
  }
  out[i] = s;
}
__compute__ koi_workgroup_size(64, 1, 1)
void chase_arena(__arena__ const struct node *nodes, float *out) {
  unsigned i = koi_global_id.x;
  const struct node *n = nodes + i;
  float s = 0;
  for (int k = 0; k < STEPS; ++k) {
    s += n->value;
    n = n->next;
  }
  out[i] = s;
}

static double now_us(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

#define TIME(label, bytes, launch)                                                                 \
  do {                                                                                             \
    launch;                                                                                        \
    koi_device_synchronize();                                                                       \
    double t0 = now_us();                                                                          \
    for (int r = 0; r < reps; ++r) launch;                                                         \
    if (koi_device_synchronize()) return 1;                                                         \
    double us = (now_us() - t0) / reps;                                                            \
    printf("%-14s %9.1f us  %7.1f GB/s\n", label, us, (double)(bytes) / us / 1e3);                  \
  } while (0)

int main(int argc, char **argv) {
  int reps = argc > 1 ? atoi(argv[1]) : 20;
  if (koi_init_default(NULL)) return 1;
  float *a, *out, *val;
  int *next;
  struct node *nodes;
  if (koi_malloc((void **)&a, N * sizeof(float)) || koi_malloc((void **)&out, T * sizeof(float)) ||
      koi_malloc((void **)&next, N * sizeof(int)) || koi_malloc((void **)&val, N * sizeof(float)) ||
      koi_malloc((void **)&nodes, (size_t)N * sizeof(struct node)))
    return 1;
  float *h = malloc(N * sizeof(float));
  int *hn = malloc(N * sizeof(int));
  struct node *hnodes = malloc((size_t)N * sizeof(struct node));
  /* A random cycle through all elements. */
  int *perm = malloc(N * sizeof(int));
  for (int i = 0; i < N; ++i) perm[i] = i;
  srand(1);
  for (int i = N - 1; i > 0; --i) {
    int j = rand() % (i + 1), t = perm[i];
    perm[i] = perm[j];
    perm[j] = t;
  }
  for (int i = 0; i < N; ++i) h[i] = (float)(i % 7);
  for (int i = 0; i < N; ++i) {
    int from = perm[i], to = perm[(i + 1) % N];
    hn[from] = to;
    hnodes[from].value = h[from];
    hnodes[from].next = nodes + to;
  }
  koi_memcpy(a, h, N * sizeof(float));
  koi_memcpy(val, h, N * sizeof(float));
  koi_memcpy(next, hn, N * sizeof(int));
  koi_memcpy(nodes, hnodes, (size_t)N * sizeof(struct node));
  koi_dim3 g = koi_dim3_make(T / 64, 1, 1);
  printf("%d invocations, %d MiB streamed, %d dependent loads each, %d reps\n", T, (int)(N * 4 >> 20), STEPS, reps);
  TIME("(warm-up)", N * 4.0, koi_launch(seq_typed, g, a, out));
  TIME("seq typed", N * 4.0, koi_launch(seq_typed, g, a, out));
  TIME("seq arena", N * 4.0, koi_launch(seq_arena, g, a, out));
  TIME("struct typed", N * 4.0, koi_launch(struct_typed, g, (struct p4 *)a, out));
  TIME("struct arena", N * 4.0, koi_launch(struct_arena, g, a, out));
  TIME("chase index", (double)T * STEPS * 8, koi_launch(chase_index, g, next, val, out));
  TIME("chase arena", (double)T * STEPS * sizeof(struct node), koi_launch(chase_arena, g, nodes, out));
  /* Same answer from both chases. */
  float r1[4], r2[4];
  koi_launch(chase_index, g, next, val, out);
  koi_memcpy(r1, out, sizeof r1);
  koi_launch(chase_arena, g, nodes, out);
  koi_memcpy(r2, out, sizeof r2);
  float want[4];
  for (int i = 0; i < 4; ++i) {
    int j = i;
    want[i] = 0;
    for (int k = 0; k < STEPS; ++k) want[i] += h[j], j = hn[j];
  }
  if (memcmp(r1, want, sizeof r1) || memcmp(r2, want, sizeof r1)) {
    printf("want %g %g %g %g\n", want[0], want[1], want[2], want[3]);
    printf("chase results differ: %g %g %g %g vs %g %g %g %g\n", r1[0], r1[1], r1[2], r1[3], r2[0], r2[1], r2[2], r2[3]);
    return 1;
  }
  return 0;
}
