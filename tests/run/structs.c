/* Struct layout shared between host and device: vec3 fields, nested structs,
 * arrays, _Alignas, and structs passed to kernels by value (arrays force the
 * uniform-buffer path). */
#define _POSIX_C_SOURCE 200809L /* setenv, dup, fileno */
#include "koitest.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef __EMSCRIPTEN__
#include <unistd.h>
#endif

typedef struct {
  koi_f32_3 pos; /* 16-byte aligned, 12 bytes of data: next field at 16 on the host */
  float mass;
  int id;
  koi_f32_2 uv;
} Particle;

typedef struct {
  int tag;
  _Alignas(16) float wide; /* forces padding */
  Particle p;
  float hist[3];
  koi_f16 h; /* f16 storage */
} Big;

typedef struct { float scale; int bias[4]; koi_i32_3 off; } Params;

__host__ __device__ static Particle step(Particle p, float dt, Params q) {
  p.pos.x += dt * p.mass * q.scale;
  p.pos.y -= (float)q.bias[p.id & 3];
  p.pos.z += (float)q.off.z;
  p.uv.y = p.uv.x * 2.0f;
  p.id += q.off.x;
  return p;
}

__compute__ koi_workgroup_size(32, 1, 1)
void k_structs(Particle *ps, Big *bs, Params q, float dt, int n) {
  int i = koi_global_id.x;
  if (i >= n) return;
  ps[i] = step(ps[i], dt, q);
  Big b = bs[i];
  b.tag = b.tag * 2 + 1;
  b.wide += b.hist[0] + b.hist[1] + b.hist[2];
  b.p = step(b.p, dt, q);
  b.hist[i % 3] = 1.0f;
  bs[i] = b;
}

void test_structs(void) {
  CHECK(sizeof(Particle) == 32 && sizeof(Big) == 80 && sizeof(Params) == 48);
  enum { N = 70 };
  static Particle ps[N], pe[N];
  static Big bs[N], be[N];
  Params q = {0.5f, {1, 2, 3, 4}, {7, 8, 9}};
  for (int i = 0; i < N; ++i) {
    Particle p = {{(float)i, 1.0f, -2.0f}, 0.25f * (float)i, i, {0.5f * (float)i, 0.0f}};
    ps[i] = p;
    pe[i] = step(p, 0.125f, q);
    Big b;
    memset(&b, 0, sizeof b);
    b.tag = i;
    b.wide = 1.5f;
    b.p = p;
    b.hist[0] = 1.0f, b.hist[1] = 2.0f, b.hist[2] = (float)i;
    b.h = koi_f16_from_f32(0.5f);
    bs[i] = b;
    b.tag = i * 2 + 1;
    b.wide += 3.0f + (float)i;
    b.p = step(b.p, 0.125f, q);
    b.hist[i % 3] = 1.0f;
    be[i] = b;
  }
  koi_dptr(Particle) dp;
  koi_dptr(Big) db;
  OK(koi_malloc(&dp, sizeof ps));
  OK(koi_malloc(&db, sizeof bs));
  OK(koi_memcpy(dp, ps, sizeof ps));
  OK(koi_memcpy(db, bs, sizeof bs));
  KOITEST_OK_UNLESS_D3D12_LACKS(koi_launch(k_structs, koi_dim3_make((N + 31) / 32, 1, 1), dp, db, q, 0.125f, N));
  OK(koi_memcpy(ps, dp, sizeof ps));
  OK(koi_memcpy(bs, db, sizeof bs));
  for (int i = 0; i < N; ++i) {
    CHECK(ps[i].pos.x == pe[i].pos.x && ps[i].pos.y == pe[i].pos.y && ps[i].pos.z == pe[i].pos.z);
    CHECK(ps[i].mass == pe[i].mass && ps[i].id == pe[i].id && ps[i].uv.x == pe[i].uv.x && ps[i].uv.y == pe[i].uv.y);
    CHECK(bs[i].tag == be[i].tag && bs[i].wide == be[i].wide);
    CHECK(bs[i].p.pos.x == be[i].p.pos.x && bs[i].p.id == be[i].p.id && bs[i].p.uv.y == be[i].p.uv.y);
    CHECK(bs[i].hist[0] == be[i].hist[0] && bs[i].hist[1] == be[i].hist[1] && bs[i].hist[2] == be[i].hist[2]);
    CHECK(memcmp(&bs[i].h, &be[i].h, sizeof(koi_f16)) == 0);
  }
}

/* A struct local passed by pointer to device functions, and from one to
 * another: the only use of the struct before the kernel's body is in their
 * (lowered) parameters, so GLSL must declare it before them. */
typedef struct {
  float area[16];
  float cover[4];
  int winding;
} StCell;
__device__ static void st_cell_add(StCell *cell, float v, unsigned i) {
  cell->area[i & 15u] += v;
  cell->cover[i & 3u] += v;
  cell->winding += 1;
}
__device__ static void st_cell_build(StCell *cell, const float *src, unsigned n) {
  for (unsigned i = 0; i < 16; ++i) cell->area[i] = 0.0f;
  for (unsigned i = 0; i < 4; ++i) cell->cover[i] = 0.0f;
  cell->winding = 0;
  for (unsigned i = 0; i < n; ++i) st_cell_add(cell, src[i], i);
}
__compute__ koi_workgroup_size(32, 1, 1)
void k_struct_local_ptr(float *out, const float *src, unsigned n) {
  unsigned g = koi_global_id.x;
  if (g >= 32u) return;
  StCell cell;
  st_cell_build(&cell, src, n);
  out[g] = cell.area[g & 15u] + cell.cover[g & 3u] + (float)cell.winding;
}

void test_structs_local_by_pointer(void) {
  enum { N = 40 };
  float src[N], out[32];
  for (int i = 0; i < N; ++i) src[i] = (float)(i + 1);
  float area[16] = {0}, cover[4] = {0};
  for (int i = 0; i < N; ++i) area[i & 15] += src[i], cover[i & 3] += src[i];
  koi_dptr(float) ds, dout;
  OK(koi_malloc(&ds, sizeof src));
  OK(koi_malloc(&dout, sizeof out));
  OK(koi_memcpy(ds, src, sizeof src));
  OK(koi_launch(k_struct_local_ptr, koi_dim3_make(1, 1, 1), dout, ds, (unsigned)N));
  OK(koi_memcpy(out, dout, sizeof out));
  for (int g = 0; g < 32; ++g) TEST_ASSERT_EQUAL_FLOAT(area[g & 15] + cover[g & 3] + (float)N, out[g]);
  OK(koi_free(ds));
  OK(koi_free(dout));
}

/* Structs passed by value and WGSL's uniform layout rules: without
 * uniform_buffer_standard_layout (Firefox; KOI_NO_STD_UNIFORM=1 natively,
 * run.storage-args) only a block breaking them goes in a read-only storage
 * buffer, and KOI_DEBUG names why. Each is computed right either way. */
typedef struct { koi_f32_4 a; koi_i32_4 b; float s; int n; } UOk; /* meets the rules */
typedef struct { koi_f32_4 a; float w[2]; } UStride;               /* an array of stride 4 */
typedef struct { float x; } UInner;
typedef struct { float a; UInner in; } UNest;                      /* a struct at offset 4 */

__compute__ koi_workgroup_size(1, 1, 1)
void k_uargs_ok(float *out, float t, UOk u, int k) {
  out[0] = u.a.x + u.a.w + (float)u.b.y + (float)u.b.w + u.s * t + (float)(u.n + k);
}
__compute__ koi_workgroup_size(1, 1, 1)
void k_uargs_stride(float *out, UStride u) { out[0] = u.a.z + u.w[0] * 10.0f + u.w[1] * 100.0f; }
__compute__ koi_workgroup_size(1, 1, 1)
void k_uargs_nest(UNest u, float *out) { out[0] = u.a + u.in.x * 10.0f; }
__compute__ koi_workgroup_size(1, 1, 1)
void k_uargs_soon(UInner u, float t, float *out) { out[0] = u.x + t * 10.0f; } /* t 4 bytes after u */

void test_structs_uniform_args(void) {
  koi_dptr(float) d;
  OK(koi_malloc(&d, 4 * sizeof(float)));
  UOk ok = {{1, 2, 3, 4}, {5, 6, 7, 8}, 0.5f, 9};
  UStride st = {{1, 2, 3, 4}, {5, 6}};
  UNest ne = {1.5f, {2.5f}};
  UInner in = {3.0f};
#ifndef __EMSCRIPTEN__
  /* Native WebGPU: KOI_DEBUG's notes, made as each kernel's module is. */
  int note = koitest_webgpu();
  char path[] = "/tmp/koi-uargs-XXXXXX";
  int fd = -1, saved = -1;
  char *old = getenv("KOI_DEBUG") ? strdup(getenv("KOI_DEBUG")) : NULL;
  if (note) {
    CHECK((fd = mkstemp(path)) >= 0);
    fflush(stderr);
    saved = dup(fileno(stderr));
    CHECK(saved >= 0 && dup2(fd, fileno(stderr)) >= 0);
    setenv("KOI_DEBUG", "1", 1);
  }
#endif
  float out[4];
  koi_dptr(float) d1 = d + 1, d2 = d + 2, d3 = d + 3;
  OK(koi_launch(k_uargs_ok, koi_dim3_make(1, 1, 1), d, 2.0f, ok, 10));
  OK(koi_launch(k_uargs_stride, koi_dim3_make(1, 1, 1), d1, st));
  OK(koi_launch(k_uargs_nest, koi_dim3_make(1, 1, 1), ne, d2));
  OK(koi_launch(k_uargs_soon, koi_dim3_make(1, 1, 1), in, 0.5f, d3));
  OK(koi_memcpy(out, d, sizeof out));
#ifndef __EMSCRIPTEN__
  if (note) {
    fflush(stderr);
    dup2(saved, fileno(stderr));
    close(saved);
    if (old) setenv("KOI_DEBUG", old, 1);
    else unsetenv("KOI_DEBUG");
    static char log[16384];
    FILE *f = fdopen(fd, "r");
    CHECK(f != NULL);
    rewind(f);
    size_t n = fread(log, 1, sizeof log - 1, f);
    log[n] = 0;
    fclose(f);
    remove(path);
    TEST_ASSERT_NULL_MESSAGE(strstr(log, "k_uargs_ok: arguments in a read-only storage"), log);
    if (getenv("KOI_NO_STD_UNIFORM") && getenv("KOI_NO_IMMEDIATES")) {
      TEST_ASSERT_NOT_NULL_MESSAGE(strstr(log, "k_uargs_stride: arguments in a read-only storage buffer (no "
                                               "uniform_buffer_standard_layout): argument 'u'.w is an array with a "
                                               "stride of 4 bytes"), log);
      TEST_ASSERT_NOT_NULL_MESSAGE(strstr(log, "k_uargs_nest: arguments in a read-only storage buffer (no "
                                               "uniform_buffer_standard_layout): argument 'u'.in is at offset 4"), log);
      TEST_ASSERT_NOT_NULL_MESSAGE(strstr(log, "k_uargs_soon: arguments in a read-only storage buffer (no "
                                               "uniform_buffer_standard_layout): argument 'u' is followed by 't' 4 bytes"),
                                   log);
    }
  }
  free(old);
#endif
  TEST_ASSERT_EQUAL_FLOAT(1 + 4 + 6 + 8 + 1.0f + 19, out[0]);
  TEST_ASSERT_EQUAL_FLOAT(3 + 50 + 600, out[1]);
  TEST_ASSERT_EQUAL_FLOAT(1.5f + 25.0f, out[2]);
  TEST_ASSERT_EQUAL_FLOAT(3.0f + 5.0f, out[3]);
  OK(koi_free(d));
}

/* ------------------------------------------------------------- _Bool fields in locals */
/* A struct with _Bool fields (and a nested one) lives only in locals,
 * passed by value and by pointer to device functions, never in GPU memory:
 * every backend takes it. */
typedef struct {
  _Bool closed;
  int tag;
  float len;
} StSub;
typedef struct {
  StSub sub;
  _Bool flags[2];
  int n;
} StPath;
__device__ static float st_path_len(StPath p) { return p.sub.closed ? p.sub.len * 2.0f : p.sub.len; }
__device__ static void st_path_close(StPath *p, _Bool c) {
  p->sub.closed = c;
  p->flags[1] = !c;
}
__compute__ koi_workgroup_size(32, 1, 1)
void st_bool_locals(float *out, const int *in, int n) {
  int i = koi_global_id.x;
  if (i >= n) return;
  StPath p;
  p.sub.len = (float)in[i];
  p.sub.tag = i;
  p.flags[0] = in[i] > 2;
  p.n = i;
  st_path_close(&p, (in[i] & 1) != 0);
  out[i] = st_path_len(p) + (p.flags[0] ? 100.0f : 0.0f) + (p.flags[1] ? 1000.0f : 0.0f) + (float)p.sub.tag;
}

void test_structs_bool_locals(void) {
  enum { N = 40 };
  int hin[N];
  float hout[N];
  for (int i = 0; i < N; ++i) hin[i] = i % 7;
  koi_dptr(int) din;
  koi_dptr(float) dout;
  OK(koi_malloc(&din, sizeof hin));
  OK(koi_malloc(&dout, sizeof hout));
  OK(koi_memcpy(din, hin, sizeof hin));
  OK(koi_launch(st_bool_locals, koi_dim3_make((N + 31) / 32, 1, 1), dout, din, N));
  OK(koi_memcpy(hout, dout, sizeof hout));
  for (int i = 0; i < N; ++i) {
    int odd = hin[i] & 1;
    float want = (odd ? hin[i] * 2.0f : (float)hin[i]) + (hin[i] > 2 ? 100.0f : 0.0f) + (odd ? 0.0f : 1000.0f) + (float)i;
    TEST_ASSERT_EQUAL_FLOAT(want, hout[i]);
  }
  OK(koi_free(din));
  OK(koi_free(dout));
}
