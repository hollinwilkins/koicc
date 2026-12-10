/* Vertex formats: one vertex with fields of many formats, drawn as a point;
 * the fragment shader writes what the vertex shader read into a buffer,
 * which must match the host conversions (cwua_vertex_unpack and the packed
 * types' _unpack). Matrices and packed types are attributes too. */
#include "../include/check.h"
#include <math.h>
#include <string.h>

typedef struct {
  cwua_float2 pos;
  cwua_vertex_field(uint8x2) u8;
  cwua_vertex_field(sint8x4) s8;
  cwua_vertex_field(unorm8) un8;
  cwua_vertex_field(snorm8x2) sn8;
  cwua_vertex_field(uint16) u16;
  cwua_vertex_field(sint16x2) s16;
  cwua_vertex_field(unorm16x4) un16;
  cwua_vertex_field(snorm16) sn16;
  cwua_vertex_field(float16x2) h2;
  cwua_vertex_field(float32x3) f3;
  cwua_vertex_field(uint32x2) u32;
  cwua_vertex_field(sint32) s32;
  cwua_vertex_field(unorm10_10_10_2) rgb10;
  cwua_vertex_field(unorm8x4_bgra) bgra;
  cwua_float2x2 m;      /* two float32x2 attributes */
  cwua_snorm16x2 wrap;  /* uint32, unpacked in the shader */
  cwua_uchar4 packed;   /* uint32 */
} Vertex;

#define NOUT 40
typedef struct {
  cwua_float4 pos __position__;
  cwua_float4 a, b, c, d, e, f, g, h, i, j;
} Out;

/* snorm10-10-10-2 on its own: Firefox 162 lacks it (CWUA_ERROR_UNSUPPORTED). */
typedef struct {
  cwua_float2 pos;
  cwua_vertex_field(snorm10_10_10_2) s10;
} Vertex10;
typedef struct {
  cwua_float4 pos __position__;
  cwua_float4 k;
} Out10;

__vertex__ Out vs(__vertex__ const Vertex *v) {
  Out o;
  o.pos = cwua_float4_make(v->pos.x, v->pos.y, 0.0f, 1.0f);
  cwua_uint2 u8 = cwua_vertex_unpack(v->u8);
  cwua_int4 s8 = cwua_vertex_unpack(v->s8);
  cwua_float2 sn8 = cwua_vertex_unpack(v->sn8);
  cwua_int2 s16 = cwua_vertex_unpack(v->s16);
  cwua_float2 h2 = cwua_vertex_unpack(v->h2);
  cwua_float3 f3 = cwua_vertex_unpack(v->f3);
  cwua_uint2 u32 = cwua_vertex_unpack(v->u32);
  cwua_float2 w = cwua_snorm16x2_unpack(v->wrap);
  o.a = cwua_float4_make((float)u8.x, (float)u8.y, (float)s8.x, (float)s8.w);
  o.b = cwua_float4_make(cwua_vertex_unpack(v->un8), sn8.x, sn8.y, (float)cwua_vertex_unpack(v->u16));
  o.c = cwua_float4_make((float)s16.x, (float)s16.y, cwua_vertex_unpack(v->sn16), h2.x);
  o.d = cwua_vertex_unpack(v->un16);
  o.e = cwua_float4_make(h2.y, f3.x, f3.y, f3.z);
  o.f = cwua_float4_make((float)u32.x, (float)u32.y, (float)cwua_vertex_unpack(v->s32), 0.0f);
  o.g = cwua_vertex_unpack(v->rgb10);
  o.h = cwua_vertex_unpack(v->bgra);
  o.i = cwua_float4_make(v->m.c[0].x, v->m.c[0].y, v->m.c[1].x, v->m.c[1].y);
  o.j = cwua_float4_make(w.x, w.y, (float)v->packed.y, (float)v->packed.w);
  return o;
}

__vertex__ Out10 vs10(__vertex__ const Vertex10 *v) {
  Out10 o;
  o.pos = cwua_float4_make(v->pos.x, v->pos.y, 0.0f, 1.0f);
  o.k = cwua_vertex_unpack(v->s10);
  return o;
}

__fragment__ void fs10(Out10 in, float *out) {
  out[0] = in.k.x;
  out[1] = in.k.y;
  out[2] = in.k.z;
  out[3] = in.k.w;
}

__fragment__ void fs(Out in, float *out) {
  cwua_float4 all[10] = {in.a, in.b, in.c, in.d, in.e, in.f, in.g, in.h, in.i, in.j};
  for (int k = 0; k < 10; ++k) {
    out[4 * k] = all[k].x;
    out[4 * k + 1] = all[k].y;
    out[4 * k + 2] = all[k].z;
    out[4 * k + 3] = all[k].w;
  }
}

int main(void) {
  OK(cwua_init_default(NULL));
  WGPULimits lim = WGPU_LIMITS_INIT;
  wgpuDeviceGetLimits(cwua_context_get_device(cwua_get_context()), &lim);
  if (lim.maxVertexAttributes < 20) { /* WebGPU guarantees 16 */
    printf("vformats skipped: %u vertex attributes\n", lim.maxVertexAttributes);
    return 0;
  }
  Vertex v;
  memset(&v, 0, sizeof v);
  v.pos = cwua_float2_make(0, 0);
  v.u8 = (cwua_vertex_uint8x2){{200, 7}};
  v.s8 = (cwua_vertex_sint8x4){{-5, 1, 2, 127}};
  v.un8 = (cwua_vertex_unorm8){51};
  v.sn8 = (cwua_vertex_snorm8x2){{-127, 64}};
  v.u16 = (cwua_vertex_uint16){60000};
  v.s16 = (cwua_vertex_sint16x2){{-30000, 12}};
  v.un16 = (cwua_vertex_unorm16x4){{0, 65535, 32768, 13107}};
  v.sn16 = (cwua_vertex_snorm16){-16384};
  v.h2 = (cwua_vertex_float16x2){{cwua_half_from_float(1.5f), cwua_half_from_float(-0.25f)}};
  v.f3 = (cwua_vertex_float32x3){{1.0f, 2.5f, -3.0f}};
  v.u32 = (cwua_vertex_uint32x2){{4000000000u, 9}};
  v.s32 = (cwua_vertex_sint32){-123456};
  v.rgb10 = (cwua_vertex_unorm10_10_10_2){1023u | (512u << 10) | (0u << 20) | (2u << 30)};
  v.bgra = (cwua_vertex_unorm8x4_bgra){{255, 0, 102, 51}}; /* b g r a */
  v.m.c[0] = cwua_float2_make(1, 2);
  v.m.c[1] = cwua_float2_make(3, 4);
  v.wrap = cwua_snorm16x2_pack(cwua_float2_make(-1.0f, 0.5f));
  v.packed = (cwua_uchar4){1, 2, 3, 4};

  /* What the host conversions give. */
  cwua_float4 want[10];
  {
    cwua_uint2 u8 = cwua_vertex_unpack(v.u8);
    cwua_int4 s8 = cwua_vertex_unpack(v.s8);
    cwua_float2 sn8 = cwua_vertex_unpack(v.sn8);
    cwua_int2 s16 = cwua_vertex_unpack(v.s16);
    cwua_float2 h2 = cwua_vertex_unpack(v.h2);
    cwua_float3 f3 = cwua_vertex_unpack(v.f3);
    cwua_uint2 u32 = cwua_vertex_unpack(v.u32);
    cwua_float2 w = cwua_snorm16x2_unpack(v.wrap);
    want[0] = cwua_float4_make((float)u8.x, (float)u8.y, (float)s8.x, (float)s8.w);
    want[1] = cwua_float4_make(cwua_vertex_unpack(v.un8), sn8.x, sn8.y, (float)cwua_vertex_unpack(v.u16));
    want[2] = cwua_float4_make((float)s16.x, (float)s16.y, cwua_vertex_unpack(v.sn16), h2.x);
    want[3] = cwua_vertex_unpack(v.un16);
    want[4] = cwua_float4_make(h2.y, f3.x, f3.y, f3.z);
    want[5] = cwua_float4_make((float)u32.x, (float)u32.y, (float)cwua_vertex_unpack(v.s32), 0.0f);
    want[6] = cwua_vertex_unpack(v.rgb10);
    want[7] = cwua_vertex_unpack(v.bgra);
    want[8] = cwua_float4_make(1, 2, 3, 4);
    want[9] = cwua_float4_make(w.x, w.y, 2.0f, 4.0f);
  }
  /* Spot checks of the host conversions themselves. */
  CHECK(want[0].x == 200.0f && want[0].z == -5.0f && want[1].y == -1.0f && want[1].w == 60000.0f);
  CHECK(fabsf(want[1].x - 0.2f) < 1e-6f && want[3].y == 1.0f && want[2].w == 1.5f && want[4].x == -0.25f);
  CHECK(want[6].x == 1.0f && fabsf(want[6].w - 2.0f / 3.0f) < 1e-6f && fabsf(want[7].x - 0.4f) < 1e-6f &&
        want[7].z == 1.0f);

  Vertex *dv;
  float *out, got[NOUT];
  OK(cwua_malloc((void **)&dv, sizeof v));
  OK(cwua_memcpy(dv, &v, sizeof v));
  OK(cwua_malloc((void **)&out, sizeof got));
  OK(cwua_memset(out, 0, sizeof got));
  cwua_texture t;
  OK(cwua_texture_create(&(cwua_texture_desc){.width = 1, .height = 1, .format = WGPUTextureFormat_R8Unorm}, &t));
  cwua_render_pass *pass;
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = t}}}, &pass));
  OK(cwua_draw(pass, vs, fs,
               cwua_draw_config(.vertex_count = 1, .primitive = {.topology = WGPUPrimitiveTopology_PointList}), (dv),
               (out)));
  OK(cwua_render_pass_end(pass));
  OK(cwua_memcpy(got, out, sizeof got));
  const float *w = &want[0].x;
  for (int i = 0; i < NOUT; ++i) {
    float tol = 1e-5f * (fabsf(w[i]) > 1 ? fabsf(w[i]) : 1);
    if (!(fabsf(got[i] - w[i]) <= tol)) {
      fprintf(stderr, "value %d: GPU %.9g, host %.9g\n", i, got[i], w[i]);
      return 1;
    }
  }

  Vertex10 v10 = {cwua_float2_make(0, 0), {0x201u | (256u << 10) | (0u << 20) | (3u << 30)}}; /* -511, 256, 0, -1 */
  cwua_float4 want10 = cwua_vertex_unpack(v10.s10);
  CHECK(want10.x == -1.0f && fabsf(want10.y - 256.0f / 511.0f) < 1e-6f && want10.z == 0.0f && want10.w == -1.0f);
  Vertex10 *dv10;
  OK(cwua_malloc((void **)&dv10, sizeof v10));
  OK(cwua_memcpy(dv10, &v10, sizeof v10));
  OK(cwua_memset(out, 0, sizeof got));
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = t}}}, &pass));
  cwua_result r10 = cwua_draw(pass, vs10, fs10,
                              cwua_draw_config(.vertex_count = 1, .primitive = {.topology = WGPUPrimitiveTopology_PointList}),
                              (dv10), (out));
  OK(cwua_render_pass_end(pass));
  if (r10 == CWUA_ERROR_UNSUPPORTED) {
    CHECK(strstr(cwua_get_error_string(), "snorm10_10_10_2"));
    printf("snorm10_10_10_2 not supported here\n");
  } else {
    OK(r10);
    OK(cwua_memcpy(got, out, 4 * sizeof(float)));
    for (int i = 0; i < 4; ++i)
      if (!(fabsf(got[i] - (&want10.x)[i]) <= 1e-5f)) {
        fprintf(stderr, "snorm10 value %d: GPU %.9g, host %.9g\n", i, got[i], (&want10.x)[i]);
        return 1;
      }
  }
  cwua_context_destroy(cwua_get_context());
  printf("vformats ok\n");
  return 0;
}
