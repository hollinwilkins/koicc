/* Direct3D 11 on the program's device and immediate context (M32's fourth
 * pull request, its done check): generic draws into the program's typeless
 * R8G8B8A8 texture, sampling its BC1 texture, both wrapped with
 * koi_texture_from_koid11; the program's pipeline state is left as it was
 * (SwapDeviceContextState); indirect draws. */
#include "koitest.h"
#include <stdint.h>
#include <string.h>
#ifndef __KOI_DEVICE__
#define COBJMACROS
#include <windows_base.h>
#include <d3d11_1.h>
#undef interface
#endif

#define W 16
#define H 16

typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} D11pVaryings;
__vertex__ D11pVaryings d11p_vs(void) {
  unsigned i = koi_vertex_index;
  koi_f32_2 p = koi_f32_2_make((float)((i << 1) & 2u), (float)(i & 2u));
  D11pVaryings o;
  o.pos = koi_f32_4_make(p.x * 2.0f - 1.0f, 1.0f - p.y * 2.0f, 0.0f, 1.0f);
  o.uv = p;
  return o;
}
__fragment__ koi_f32_4 d11p_fs(D11pVaryings in, koi_texture2d t, koi_sampler s) {
  return koi_texture2d_sample(t, s, in.uv);
}
__fragment__ koi_f32_4 d11p_solid(D11pVaryings in, koi_f32_4 c) { return c; }

#ifndef __KOI_DEVICE__
void test_d3d11_program_device(void) {
  ID3D11Device *dev = koid11_context_get_device(koi_get_context());
  ID3D11DeviceContext *imm = koid11_context_get_context(koi_get_context());
  TEST_ASSERT_NOT_NULL(dev);
  OK(koi_device_synchronize());
  /* The program's textures: a typeless R8G8B8A8 target and a BC1 one, all
   * red. */
  D3D11_TEXTURE2D_DESC td = {W, H, 1, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS, {1, 0}, D3D11_USAGE_DEFAULT,
                             D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE, 0, 0};
  ID3D11Texture2D *target = NULL, *bc = NULL;
  TEST_ASSERT_TRUE(SUCCEEDED(ID3D11Device_CreateTexture2D(dev, &td, NULL, &target)));
  unsigned char blocks[(W / 4) * (H / 4)][8];
  for (int i = 0; i < (W / 4) * (H / 4); ++i) {
    static const unsigned char red[8] = {0x00, 0xf8, 0x00, 0xf8, 0, 0, 0, 0}; /* (RGB565 red twice, index 0) */
    memcpy(blocks[i], red, 8);
  }
  D3D11_TEXTURE2D_DESC bd = {W, H, 1, 1, DXGI_FORMAT_BC1_UNORM, {1, 0}, D3D11_USAGE_DEFAULT,
                             D3D11_BIND_SHADER_RESOURCE, 0, 0};
  D3D11_SUBRESOURCE_DATA init = {blocks, (W / 4) * 8, 0};
  TEST_ASSERT_TRUE(SUCCEEDED(ID3D11Device_CreateTexture2D(dev, &bd, &init, &bc)));
  /* The program's state: a view bound to the pixel shader's t0, a
   * viewport, and its own render target. */
  D3D11_RENDER_TARGET_VIEW_DESC rv;
  memset(&rv, 0, sizeof rv);
  rv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  rv.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
  ID3D11RenderTargetView *mine = NULL;
  TEST_ASSERT_TRUE(SUCCEEDED(ID3D11Device_CreateRenderTargetView(dev, (ID3D11Resource *)target, &rv, &mine)));
  ID3D11ShaderResourceView *bcv = NULL;
  TEST_ASSERT_TRUE(SUCCEEDED(ID3D11Device_CreateShaderResourceView(dev, (ID3D11Resource *)bc, NULL, &bcv)));
  ID3D11DeviceContext_PSSetShaderResources(imm, 0, 1, &bcv);
  D3D11_VIEWPORT vp = {1, 2, 3, 4, 0, 1};
  ID3D11DeviceContext_RSSetViewports(imm, 1, &vp);
  ID3D11DeviceContext_OMSetRenderTargets(imm, 1, &mine, NULL);
  /* Koi on the program's device and context draws into the target. */
  koi_context *own = koi_get_context(), *prog;
  OK(koid11_context_create(dev, imm, &prog)); /* (made current) */
  koi_texture *rt = NULL, *src = NULL;
  OK(koi_texture_from_koid11(target, KOI_FORMAT_RGBA8_UNORM, &rt));
  OK(koi_texture_from_koid11(bc, KOI_FORMAT_BC1_RGBA_UNORM, &src));
  koi_sampler s;
  OK(koi_sampler_create(NULL, &s));
  OK(koi_draw(d11p_vs, d11p_fs, koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3), (), (src, s)));
  /* The program's state, as it was. */
  ID3D11ShaderResourceView *got = NULL;
  ID3D11DeviceContext_PSGetShaderResources(imm, 0, 1, &got);
  CHECK(got == bcv);
  if (got) ID3D11ShaderResourceView_Release(got);
  UINT nvp = 1;
  D3D11_VIEWPORT gvp;
  memset(&gvp, 0, sizeof gvp);
  ID3D11DeviceContext_RSGetViewports(imm, &nvp, &gvp);
  CHECK(nvp == 1 && gvp.TopLeftX == 1 && gvp.TopLeftY == 2 && gvp.Width == 3 && gvp.Height == 4);
  ID3D11RenderTargetView *grt = NULL;
  ID3D11DeviceContext_OMGetRenderTargets(imm, 1, &grt, NULL);
  CHECK(grt == mine);
  if (grt) ID3D11RenderTargetView_Release(grt);
  /* What Koi drew: the BC1 texture's red. */
  unsigned char img[W * H * 4];
  OK(koi_texture_read(rt, 0, 0, img, 0));
  CHECK(img[0] == 255 && img[1] == 0 && img[2] == 0 && img[3] == 255);
  CHECK(img[(H * W - 1) * 4] == 255 && img[(H * W - 1) * 4 + 1] == 0);
  koi_sampler_destroy(s);
  koi_texture_destroy(src);
  koi_texture_destroy(rt);
  koi_set_context(own);
  koi_context_destroy(prog);

  ID3D11DeviceContext_ClearState(imm);
  ID3D11ShaderResourceView_Release(bcv);
  ID3D11RenderTargetView_Release(mine);
  ID3D11Texture2D_Release(bc);
  ID3D11Texture2D_Release(target);
}

/* Indirect draws: the counts from device memory, plain and indexed, a call
 * per record. */
void test_d3d11_program_indirect(void) {
  koid11_texture rt;
  OK(koid11_texture_create(koid11_texture_desc(.format = DXGI_FORMAT_R8G8B8A8_UNORM, .width = W, .height = H), &rt));
  float c[4] = {0, 0, 0, 1};
  OK(koid11_texture_clear(&rt, c, 0, 0));
  D3D11_DRAW_INSTANCED_INDIRECT_ARGS da[2] = {{0, 1, 0, 0}, {3, 1, 0, 0}}; /* (an empty record, then the triangle) */
  koi_dptr(D3D11_DRAW_INSTANCED_INDIRECT_ARGS) dind;
  OK(koi_malloc(&dind, sizeof da));
  OK(koi_memcpy(dind, da, sizeof da));
  OK(koid11_draw(d11p_vs, d11p_solid, koid11_draw_config(.color = {{rt.rtv}}, .indirect = dind, .draw_count = 2), (),
                 (koi_f32_4_make(0, 1, 0, 1))));
  unsigned char img[W * H * 4];
  OK(koid11_texture_read(&rt, 0, 0, img, 0));
  CHECK(img[(7 * W + 7) * 4 + 1] == 255);
  /* Indexed. */
  uint16_t idx[3] = {0, 1, 2};
  koi_dptr(uint16_t) dx;
  OK(koi_malloc(&dx, sizeof idx));
  OK(koi_memcpy(dx, idx, sizeof idx));
  D3D11_DRAW_INDEXED_INSTANCED_INDIRECT_ARGS ia = {3, 1, 0, 0, 0};
  koi_dptr(D3D11_DRAW_INDEXED_INSTANCED_INDIRECT_ARGS) dia;
  OK(koi_malloc(&dia, sizeof ia));
  OK(koi_memcpy(dia, &ia, sizeof ia));
  OK(koid11_texture_clear(&rt, c, 0, 0));
  OK(koid11_draw(d11p_vs, d11p_solid, koid11_draw_config(.color = {{rt.rtv}}, .indices = dx, .indirect = dia), (),
                 (koi_f32_4_make(0, 0, 1, 1))));
  OK(koid11_texture_read(&rt, 0, 0, img, 0));
  CHECK(img[(7 * W + 7) * 4 + 2] == 255);
  /* Too few records. */
  EXPECT(KOI_ERROR_INVALID_VALUE, koid11_draw(d11p_vs, d11p_solid,
                                              koid11_draw_config(.color = {{rt.rtv}}, .indirect = dia, .indices = dx,
                                                                 .draw_count = 2),
                                              (), (koi_f32_4_make(0, 0, 1, 1))));
  OK(koi_free(dind));
  OK(koi_free(dia));
  OK(koi_free(dx));
  koid11_texture_destroy(&rt);
}
#endif
