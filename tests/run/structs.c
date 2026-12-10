/* Struct layout shared between host and device: vec3 fields, nested structs,
 * arrays, _Alignas, and structs passed to kernels by value (arrays force the
 * uniform-buffer path). */
#include "../include/check.h"
#include <string.h>

typedef struct {
  cw_float3 pos; /* 16-byte aligned, 12 bytes of data: next field at 16 on the host */
  float mass;
  int id;
  cw_float2 uv;
} Particle;

typedef struct {
  int tag;
  _Alignas(16) float wide; /* forces padding */
  Particle p;
  float hist[3];
  cw_half h; /* f16 storage */
} Big;

typedef struct { float scale; int bias[4]; cw_int3 off; } Params;

__host__ __device__ static Particle step(Particle p, float dt, Params q) {
  p.pos.x += dt * p.mass * q.scale;
  p.pos.y -= (float)q.bias[p.id & 3];
  p.pos.z += (float)q.off.z;
  p.uv.y = p.uv.x * 2.0f;
  p.id += q.off.x;
  return p;
}

__compute__ cw_workgroup_size(32, 1, 1)
void k_structs(Particle *ps, Big *bs, Params q, float dt, int n) {
  int i = cw_global_id.x;
  if (i >= n) return;
  ps[i] = step(ps[i], dt, q);
  Big b = bs[i];
  b.tag = b.tag * 2 + 1;
  b.wide += b.hist[0] + b.hist[1] + b.hist[2];
  b.p = step(b.p, dt, q);
  b.hist[i % 3] = 1.0f;
  bs[i] = b;
}

int main(void) {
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
    b.h = cw_half_from_float(0.5f);
    bs[i] = b;
    b.tag = i * 2 + 1;
    b.wide += 3.0f + (float)i;
    b.p = step(b.p, 0.125f, q);
    b.hist[i % 3] = 1.0f;
    be[i] = b;
  }
  OK(cw_init_default(NULL));
  Particle *dp;
  Big *db;
  OK(cw_malloc((void **)&dp, sizeof ps));
  OK(cw_malloc((void **)&db, sizeof bs));
  OK(cw_memcpy(dp, ps, sizeof ps));
  OK(cw_memcpy(db, bs, sizeof bs));
  OK(cw_launch(k_structs, cw_dim3_make((N + 31) / 32, 1, 1), dp, db, q, 0.125f, N));
  OK(cw_memcpy(ps, dp, sizeof ps));
  OK(cw_memcpy(bs, db, sizeof bs));
  for (int i = 0; i < N; ++i) {
    CHECK(ps[i].pos.x == pe[i].pos.x && ps[i].pos.y == pe[i].pos.y && ps[i].pos.z == pe[i].pos.z);
    CHECK(ps[i].mass == pe[i].mass && ps[i].id == pe[i].id && ps[i].uv.x == pe[i].uv.x && ps[i].uv.y == pe[i].uv.y);
    CHECK(bs[i].tag == be[i].tag && bs[i].wide == be[i].wide);
    CHECK(bs[i].p.pos.x == be[i].p.pos.x && bs[i].p.id == be[i].p.id && bs[i].p.uv.y == be[i].p.uv.y);
    CHECK(bs[i].hist[0] == be[i].hist[0] && bs[i].hist[1] == be[i].hist[1] && bs[i].hist[2] == be[i].hist[2]);
    CHECK(memcmp(&bs[i].h, &be[i].h, sizeof(cw_half)) == 0);
  }
  return 0;
}
