/* Koi's own Direct3D 11 declarations (koi.h's d3d11 section: vtable slots,
 * structs, constants) against DXVK's headers. Compiled only: every check is
 * a static assertion. */
#define COBJMACROS
#include <windows_base.h>
#include <d3d11_1.h>
#undef interface
#define KOI_NO_D3D12 1
#define KOI_IMPLEMENTATION 1
#include "koi.h"
#include <stddef.h>

#ifndef KOI_D3D11
#  error "koi.h has no Direct3D 11 backend here"
#endif

#define SLOT(vt, m, k) _Static_assert(offsetof(vt, m) / sizeof(void *) == (k), #vt "." #m)
SLOT(ID3D11DeviceVtbl, AddRef, KOID11__ADDREF);
SLOT(ID3D11DeviceVtbl, Release, KOID11__RELEASE_);
SLOT(ID3D11DeviceVtbl, CreateBuffer, KOID11__CREATE_BUFFER);
SLOT(ID3D11DeviceVtbl, CreateShaderResourceView, KOID11__CREATE_SRV);
SLOT(ID3D11DeviceVtbl, CreateUnorderedAccessView, KOID11__CREATE_UAV);
SLOT(ID3D11DeviceVtbl, CreateComputeShader, KOID11__CREATE_CS);
SLOT(ID3D11DeviceVtbl, CreateQuery, KOID11__CREATE_QUERY);
SLOT(ID3D11DeviceVtbl, CheckFeatureSupport, KOID11__CHECK_FEATURE);
SLOT(ID3D11DeviceVtbl, GetFeatureLevel, KOID11__GET_FEATURE_LEVEL);
SLOT(ID3D11DeviceVtbl, GetDeviceRemovedReason, KOID11__GET_REMOVED);
SLOT(ID3D11DeviceVtbl, GetImmediateContext, KOID11__GET_IMMEDIATE);
SLOT(ID3D11DeviceContextVtbl, AddRef, KOID11__ADDREF);
SLOT(ID3D11DeviceContextVtbl, Release, KOID11__RELEASE_);
SLOT(ID3D11DeviceContextVtbl, Map, KOID11__MAP);
SLOT(ID3D11DeviceContextVtbl, Unmap, KOID11__UNMAP);
SLOT(ID3D11DeviceContextVtbl, End, KOID11__END);
SLOT(ID3D11DeviceContextVtbl, GetData, KOID11__GET_DATA);
SLOT(ID3D11DeviceContextVtbl, Dispatch, KOID11__DISPATCH);
SLOT(ID3D11DeviceContextVtbl, DispatchIndirect, KOID11__DISPATCH_INDIRECT);
SLOT(ID3D11DeviceContextVtbl, CopySubresourceRegion, KOID11__COPY_REGION);
SLOT(ID3D11DeviceContextVtbl, UpdateSubresource, KOID11__UPDATE);
SLOT(ID3D11DeviceContextVtbl, CSSetShaderResources, KOID11__CS_SRVS);
SLOT(ID3D11DeviceContextVtbl, CSSetUnorderedAccessViews, KOID11__CS_UAVS);
SLOT(ID3D11DeviceContextVtbl, CSSetShader, KOID11__CS_SHADER);
SLOT(ID3D11DeviceContextVtbl, CSSetConstantBuffers, KOID11__CS_CBS);
SLOT(ID3D11DeviceContextVtbl, Flush, KOID11__FLUSH);

#define SAME(a, b) _Static_assert(sizeof(a) == sizeof(b), #a " is " #b "'s size")
#define AT(a, f, b, g) _Static_assert(offsetof(a, f) == offsetof(b, g), #a "." #f " is at " #b "." #g)
SAME(koid11__hr_t, HRESULT);
SAME(koid11__buffer_desc, D3D11_BUFFER_DESC);
AT(koid11__buffer_desc, usage, D3D11_BUFFER_DESC, Usage);
AT(koid11__buffer_desc, bind, D3D11_BUFFER_DESC, BindFlags);
AT(koid11__buffer_desc, cpu, D3D11_BUFFER_DESC, CPUAccessFlags);
AT(koid11__buffer_desc, misc, D3D11_BUFFER_DESC, MiscFlags);
AT(koid11__buffer_desc, stride, D3D11_BUFFER_DESC, StructureByteStride);
SAME(koid11__box, D3D11_BOX);
AT(koid11__box, right, D3D11_BOX, right);
SAME(koid11__mapped, D3D11_MAPPED_SUBRESOURCE);
AT(koid11__mapped, row_pitch, D3D11_MAPPED_SUBRESOURCE, RowPitch);
SAME(koid11__query_desc, D3D11_QUERY_DESC);
SAME(koid11__srv_desc, D3D11_SHADER_RESOURCE_VIEW_DESC);
AT(koid11__srv_desc, u, D3D11_SHADER_RESOURCE_VIEW_DESC, Buffer.FirstElement);
_Static_assert(offsetof(D3D11_SHADER_RESOURCE_VIEW_DESC, Buffer.NumElements) == offsetof(koid11__srv_desc, u) + 4,
               "SRV NumElements");
SAME(koid11__uav_desc, D3D11_UNORDERED_ACCESS_VIEW_DESC);
AT(koid11__uav_desc, u, D3D11_UNORDERED_ACCESS_VIEW_DESC, Buffer.FirstElement);
_Static_assert(offsetof(D3D11_UNORDERED_ACCESS_VIEW_DESC, Buffer.NumElements) == offsetof(koid11__uav_desc, u) + 4,
               "UAV NumElements");
_Static_assert(offsetof(D3D11_UNORDERED_ACCESS_VIEW_DESC, Buffer.Flags) == offsetof(koid11__uav_desc, u) + 8,
               "UAV Flags");
SAME(int32_t, D3D11_FEATURE_DATA_DOUBLES);
SAME(int32_t, D3D_FEATURE_LEVEL);

#define EQ(a, b) _Static_assert((a) == (b), #a " == " #b)
EQ(KOID11__E_OUTOFMEMORY, E_OUTOFMEMORY);
EQ(KOID11__USAGE_DEFAULT, D3D11_USAGE_DEFAULT);
EQ(KOID11__USAGE_STAGING, D3D11_USAGE_STAGING);
EQ(KOID11__BIND_VERTEX, D3D11_BIND_VERTEX_BUFFER);
EQ(KOID11__BIND_INDEX, D3D11_BIND_INDEX_BUFFER);
EQ(KOID11__BIND_CONSTANT, D3D11_BIND_CONSTANT_BUFFER);
EQ(KOID11__BIND_SRV, D3D11_BIND_SHADER_RESOURCE);
EQ(KOID11__BIND_UAV, D3D11_BIND_UNORDERED_ACCESS);
EQ(KOID11__CPU_READ, D3D11_CPU_ACCESS_READ);
EQ(KOID11__MISC_DRAWINDIRECT, D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS);
EQ(KOID11__MAP_READ, D3D11_MAP_READ);
EQ(KOID11__QUERY_EVENT, D3D11_QUERY_EVENT);
EQ(KOID11__ASYNC_DONOTFLUSH, D3D11_ASYNC_GETDATA_DONOTFLUSH);
EQ(KOID11__FEATURE_DOUBLES, D3D11_FEATURE_DOUBLES);
EQ(KOID11__FL_11_0, D3D_FEATURE_LEVEL_11_0);
EQ(KOID11__FL_11_1, D3D_FEATURE_LEVEL_11_1);
EQ(KOID11__DRIVER_HARDWARE, D3D_DRIVER_TYPE_HARDWARE);
EQ(KOID11__SDK_VERSION, D3D11_SDK_VERSION);
EQ(KOID11__R32_UINT, DXGI_FORMAT_R32_UINT);
EQ(KOID11__SRV_BUFFER, D3D11_SRV_DIMENSION_BUFFER);
EQ(KOID11__UAV_BUFFER, D3D11_UAV_DIMENSION_BUFFER);
EQ(KOID11__MAX_GROUPS, D3D11_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION);
/* D3D11CreateDevice's type */
static PFN_D3D11_CREATE_DEVICE koi_abi_create_check;
_Static_assert(sizeof koi_abi_create_check == sizeof(koid11__create_fn), "D3D11CreateDevice");
