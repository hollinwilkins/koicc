/* builtins.c - the device built-ins on the host (cw_global_id, ...).
 *
 * cwua.h declares them `extern _Thread_local const`; the CPU runtime sets
 * them before each invocation, so this file defines them without const and
 * deliberately does not include cwua.h. The layouts match cw_uint3 and
 * cw_float4. */
typedef struct { _Alignas(16) unsigned x; unsigned y, z; } cw__u3;
typedef struct { _Alignas(16) float x; float y, z, w; } cw__f4;

_Thread_local cw__u3 __cw_builtin_global_id;
_Thread_local cw__u3 __cw_builtin_local_id;
_Thread_local cw__u3 __cw_builtin_workgroup_id;
_Thread_local cw__u3 __cw_builtin_num_workgroups;
_Thread_local unsigned __cw_builtin_local_index;
_Thread_local unsigned __cw_builtin_vertex_index;
_Thread_local unsigned __cw_builtin_instance_index;
_Thread_local cw__f4 __cw_builtin_frag_coord;
_Thread_local _Bool __cw_builtin_front_facing;
_Thread_local unsigned __cw_builtin_sample_index;
_Thread_local unsigned __cw_builtin_sample_mask;

void cw__set_invocation(const unsigned wg[3], const unsigned wid[3], const unsigned nwg[3], unsigned lidx);
void cw__set_invocation(const unsigned wg[3], const unsigned wid[3], const unsigned nwg[3], unsigned lidx) {
  unsigned lx = lidx % wg[0], ly = lidx / wg[0] % wg[1], lz = lidx / (wg[0] * wg[1]);
  __cw_builtin_local_id = (cw__u3){lx, ly, lz};
  __cw_builtin_workgroup_id = (cw__u3){wid[0], wid[1], wid[2]};
  __cw_builtin_num_workgroups = (cw__u3){nwg[0], nwg[1], nwg[2]};
  __cw_builtin_global_id = (cw__u3){wid[0] * wg[0] + lx, wid[1] * wg[1] + ly, wid[2] * wg[2] + lz};
  __cw_builtin_local_index = lidx;
}
