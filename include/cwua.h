/*
 * cwua.h - C/WebGPU Unified Architecture.
 *
 * Include this header in every C file that defines or launches GPU code.
 * The same header is read twice per file by cwuacc:
 *   - by the device pass (__CWUA_DEVICE__ defined), where the CWUA keywords
 *     are attributes understood by the CWUA Clang plugin, and
 *   - by the host pass (the user's own C compiler), where they are plain C.
 *
 * Function kinds:
 *   (no keyword)          host only
 *   __device__            device only (callable from GPU code)
 *   __host__ __device__   compiled for both
 *   __compute__           a kernel, launched from host code with cwua_launch
 *
 * Variables:
 *   __workgroup__ T name;  memory shared by the invocations of one workgroup
 *                          (WGSL var<workgroup>), at file scope or inside a
 *                          device function. No initializer; it starts as zero.
 *   static const T name = ...;  a constant usable from device code
 *
 * Runtime calls that can fail return a cwua_result. The message for the most
 * recent failure on the calling thread is available from
 * cwua_get_error_string().
 */
#ifndef CWUA_H
#define CWUA_H

#include <stddef.h>
#include <cwua/vec.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------- keywords */
#ifdef __CWUA_DEVICE__
#  define __device__   __attribute__((cwua_device))
#  define __host__     __attribute__((cwua_host))
#  define __compute__  __attribute__((cwua_compute))
#  define cwua_workgroup_size(x, y, z) __attribute__((cwua_workgroup_size(x, y, z)))
#  define __workgroup__ static __attribute__((cwua_workgroup))
#else
/* Host pass: device-only bodies compile as ordinary (dead) host code. All
 * host/device misuse is diagnosed by the device pass, which sees the whole
 * translation unit. */
#  define __device__   __attribute__((unused))
#  define __host__
#  define __compute__  __attribute__((unused))
#  define cwua_workgroup_size(x, y, z)
#  define __workgroup__ static
#endif

/* ------------------------------------------------------------- sizes */
/* 32-bit size and pointer-difference types, the same on the host and the
 * device, so they can be used in shared structs, buffers and kernel
 * parameters. size_t and ptrdiff_t are 64-bit on most hosts, and WebGPU has
 * no 64-bit integers. The difference of two device pointers converts to
 * cwua_ptrdiff (cwua_ptrdiff n = end - p;). */
typedef int cwua_ptrdiff;
typedef unsigned cwua_size;

/* ------------------------------------------------------------- built-ins */
/* Read-only values describing the current GPU invocation. Using them in host
 * code is a compile error. On the host they are thread-local variables in the
 * runtime, so device-only bodies still link. */
#ifdef __CWUA_DEVICE__
#  define CWUA__BUILTIN extern const
#else
#  define CWUA__BUILTIN extern _Thread_local const
#endif
CWUA__BUILTIN cwua_uint3 __cwua_builtin_global_id;
CWUA__BUILTIN cwua_uint3 __cwua_builtin_local_id;
CWUA__BUILTIN cwua_uint3 __cwua_builtin_workgroup_id;
CWUA__BUILTIN cwua_uint3 __cwua_builtin_num_workgroups;
CWUA__BUILTIN unsigned __cwua_builtin_local_index;
#define cwua_global_id     __cwua_builtin_global_id      /* workgroup_id * size + local_id */
#define cwua_local_id      __cwua_builtin_local_id       /* position within the workgroup */
#define cwua_workgroup_id  __cwua_builtin_workgroup_id   /* position of the workgroup in the grid */
#define cwua_num_workgroups __cwua_builtin_num_workgroups /* the grid passed to cwua_launch */
#define cwua_local_index   __cwua_builtin_local_index    /* local_id flattened to one number */

/* ------------------------------------------------------------- barriers */
/* Device only. cwua_workgroup_barrier() waits until every invocation in the
 * workgroup has reached it, and makes their __workgroup__ writes visible.
 * cwua_storage_barrier() orders buffer accesses within the workgroup. Both
 * must be reached by all invocations of a workgroup (uniform control flow);
 * the compiler reports an error otherwise. */
#ifdef __CWUA_DEVICE__
__attribute__((cwua_device, annotate("cwua_intrinsic:workgroupBarrier()"))) void cwua_workgroup_barrier(void);
__attribute__((cwua_device, annotate("cwua_intrinsic:storageBarrier()"))) void cwua_storage_barrier(void);
#else
static inline void cwua_workgroup_barrier(void) {}
static inline void cwua_storage_barrier(void) {}
#endif

/* ------------------------------------------------------------- atomics */
/* Device code uses C11 atomics from <stdatomic.h> on _Atomic int, unsigned
 * (any operation) and _Atomic unsigned char/short (load and store only),
 * with memory_order_relaxed, through the atomic_*_explicit functions.
 * C11 has no atomic min and max; these are WGSL's atomicMin/atomicMax:
 *   cwua_atomic_fetch_min_explicit(obj, value, order)
 *   cwua_atomic_fetch_max_explicit(obj, value, order) */
#if defined(__clang__)
#  define cwua_atomic_fetch_min_explicit(p, v, o) __c11_atomic_fetch_min(p, v, o)
#  define cwua_atomic_fetch_max_explicit(p, v, o) __c11_atomic_fetch_max(p, v, o)
#else /* host code with GCC: a compare-exchange loop */
#  define CWUA__ATOMIC_MINMAX(p, v, o, cmp)                                                                   \
    __extension__({                                                                                           \
      __typeof__(p) cwua_p_ = (p);                                                                            \
      __typeof__(atomic_load_explicit(cwua_p_, memory_order_relaxed)) cwua_v_ = (v),                          \
                                                                       cwua_o_ = atomic_load_explicit(cwua_p_, \
                                                                                         memory_order_relaxed); \
      while (cwua_v_ cmp cwua_o_ &&                                                                           \
             !atomic_compare_exchange_weak_explicit(cwua_p_, &cwua_o_, cwua_v_, o, memory_order_relaxed)) {   \
      }                                                                                                       \
      cwua_o_;                                                                                                \
    })
#  define cwua_atomic_fetch_min_explicit(p, v, o) CWUA__ATOMIC_MINMAX(p, v, o, <)
#  define cwua_atomic_fetch_max_explicit(p, v, o) CWUA__ATOMIC_MINMAX(p, v, o, >)
#endif

/* ------------------------------------------------------------- results */
typedef enum cwua_result {
  CWUA_SUCCESS = 0,
  CWUA_NOT_READY,              /* cwua_event_query: work still pending */
  CWUA_ERROR_INVALID_VALUE,    /* bad argument (null, unknown pointer, misaligned, ...) */
  CWUA_ERROR_OUT_OF_MEMORY,    /* allocation failed */
  CWUA_ERROR_NO_CONTEXT,       /* no current context on this thread */
  CWUA_ERROR_NO_DEVICE,        /* no WebGPU adapter/device could be created */
  CWUA_ERROR_LIMIT_EXCEEDED,   /* a device limit was exceeded (buffers per kernel, binding size) */
  CWUA_ERROR_UNSUPPORTED,      /* the device lacks a feature the program needs */
  CWUA_ERROR_INVALID_KERNEL,   /* kernel WGSL failed to compile or link (a CWUA bug) */
  CWUA_ERROR_VALIDATION,       /* WebGPU reported a validation error */
  CWUA_ERROR_DEVICE_LOST,      /* the device was lost */
  CWUA_ERROR_INTERNAL          /* anything else */
} cwua_result;

/* Message describing the most recent failure on the calling thread ("" if none). */
const char *cwua_get_error_string(void);
/* Name of a result code, e.g. "CWUA_ERROR_INVALID_VALUE". */
const char *cwua_result_name(cwua_result r);

/* ------------------------------------------------------------- contexts */
typedef struct cwua_context cwua_context;
typedef struct WGPUDeviceImpl *WGPUDevice; /* same typedef as <webgpu/webgpu.h> */

/* Creates an instance, adapter and device with the adapter's maximum buffer
 * limits, makes the new context current on this thread, and optionally
 * returns it. The CWUA_ADAPTER environment variable selects the adapter:
 * "high-performance" (default), "low-power" or "cpu" (software fallback). */
cwua_result cwua_init_default(cwua_context **out);
/* Wraps a device the program created itself. The context does not take
 * ownership of the device. */
cwua_result cwua_context_create(WGPUDevice device, cwua_context **out);
/* Makes ctx current on the calling thread (NULL clears it). */
void cwua_set_context(cwua_context *ctx);
cwua_context *cwua_get_context(void);
/* Waits for outstanding work and frees the context's resources. */
void cwua_context_destroy(cwua_context *ctx);
/* The context's WebGPU device, for interoperation with other WebGPU code. */
WGPUDevice cwua_context_get_device(cwua_context *ctx);

/* ------------------------------------------------------------- memory */
/* Device pointers can be offset and passed to kernels, but must never be
 * dereferenced on the host. */
cwua_result cwua_malloc(void **dptr, size_t size);
cwua_result cwua_free(void *dptr);
/* Copies n bytes. The direction (host to device, device to host, device to
 * device) is inferred from the pointers. Device-to-host copies block until
 * the data has arrived; host-to-device copies return once src has been read. */
cwua_result cwua_memcpy(void *dst, const void *src, size_t n);
cwua_result cwua_memset(void *dptr, int value, size_t n);

/* ------------------------------------------------------------- sync */
/* Blocks until all submitted GPU work has finished. Also reports errors from
 * earlier asynchronous work. */
cwua_result cwua_device_synchronize(void);

/* Events mark a point in the context's single queue of GPU work. WebGPU has
 * one queue per device, so there are no streams: an event completes when all
 * work submitted before it has finished. */
typedef struct cwua_event cwua_event;
/* Records an event after all work submitted so far (launches, copies). */
cwua_result cwua_event_record(cwua_event **out);
/* Like cwua_memcpy, but a device-to-host copy does not wait: dst is filled in
 * by the time *out completes (cwua_event_wait or cwua_event_query returns
 * CWUA_SUCCESS). dst must stay valid until then. Other directions behave as
 * in cwua_memcpy and return an event that completes with the copy. */
cwua_result cwua_memcpy_async(void *dst, const void *src, size_t n, cwua_event **out);
/* Blocks until the event completes; returns errors from the work before it. */
cwua_result cwua_event_wait(cwua_event *e);
/* CWUA_SUCCESS if complete, CWUA_NOT_READY if not, or an error. Never blocks.
 * On wasm, GPU results arrive through the JS event loop: an event only
 * becomes complete after control returns to it (between frames, or in
 * emscripten_sleep), so a loop that only polls never finishes. */
cwua_result cwua_event_query(cwua_event *e);
/* Frees the event. An incomplete event is waited for first. */
void cwua_event_destroy(cwua_event *e);

/* ------------------------------------------------------------- launch */
/* cwua_launch(kernel, groups, args...) launches `kernel` over `groups`
 * workgroups (a cwua_dim3) and returns a cwua_result without waiting for the
 * kernel to finish. Arguments are converted and type-checked exactly as in a
 * direct call to the kernel. */
void cwua__set_launch(cwua_dim3 groups);
cwua_result cwua__take_launch_result(void);
#define cwua_launch(kernel, groups, ...)                     \
  (__extension__({                                           \
    extern __typeof__(kernel) __cwua_stub_##kernel;          \
    cwua__set_launch(groups);                                \
    __cwua_stub_##kernel(__VA_ARGS__);                       \
    cwua__take_launch_result();                              \
  }))

#ifdef __cplusplus
}
#endif

/* <cwua/math.h>: the cwua_safe_ functions, and the implementations of the
 * <math.h> functions that have no WGSL built-in. Included for host and device
 * code alike, so both see the same declarations. */
#include <cwua/math.h>
#endif /* CWUA_H */
