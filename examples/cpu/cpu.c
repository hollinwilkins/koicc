/* The CPU runtime: kernels run on the host as their compiled C bodies, so
 * they can be stepped in a debugger, and device memory is host memory.
 *
 * A histogram kernel (workgroup memory, a barrier, C11 atomics and printf)
 * runs on a CPU context, then on the GPU backend koi_init starts, if there
 * is one, from the same source; the two results must match. To debug the
 * kernel, build with -g and
 *   gdb ./cpu -ex 'break histogram' -ex run
 * then step through it as C; built-ins are variables such as
 * __koi_builtin_local_index (koi_local_index is a macro). */
#include <koi.h>
#include <stdatomic.h>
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

enum { BINS = 16, N = 1 << 16, GROUP = 64 };

/* Each workgroup counts its values in workgroup memory, then adds its
 * counts to the global histogram. */
__compute__ koi_workgroup_size(64, 1, 1)
void histogram(const unsigned *values, unsigned n, _Atomic unsigned *bins) {
  __workgroup__ _Atomic unsigned local[BINS];
  unsigned i = koi_local_index;
  if (i < BINS) atomic_store_explicit(&local[i], 0u, memory_order_relaxed);
  koi_workgroup_barrier();
  for (unsigned j = koi_global_id.x; j < n; j += koi_num_workgroups.x * GROUP)
    atomic_fetch_add_explicit(&local[values[j] % BINS], 1u, memory_order_relaxed);
  koi_workgroup_barrier();
  if (i < BINS) atomic_fetch_add_explicit(&bins[i], atomic_load_explicit(&local[i], memory_order_relaxed),
                                          memory_order_relaxed);
  if (koi_global_id.x == 0) printf("histogram: %u workgroups of %u\n", koi_num_workgroups.x, (unsigned)GROUP);
}

/* Runs the kernel on the current context and returns its bins. */
static void run(const unsigned *values, unsigned *bins) {
  koi_dptr(unsigned) dv;
  koi_dptr(void) db; /* _Atomic unsigned bins */
  CHECK(koi_malloc(&dv, N * sizeof *values));
  CHECK(koi_malloc(&db, BINS * sizeof *bins));
  CHECK(koi_memcpy(dv, values, N * sizeof *values));
  CHECK(koi_memset(db, 0, BINS * sizeof *bins));
  CHECK(koi_launch(histogram, koi_dim3_make(32, 1, 1), dv, (unsigned)N, db));
  CHECK(koi_memcpy(bins, db, BINS * sizeof *bins)); /* waits, and prints the kernel's printf */
  CHECK(koi_free(dv));
  CHECK(koi_free(db));
}

int main(void) {
  static unsigned values[N];
  unsigned want[BINS] = {0};
  for (unsigned i = 0, x = 1; i < N; ++i) {
    x = x * 1664525u + 1013904223u;
    values[i] = x >> 20;
    ++want[values[i] % BINS];
  }

  koi_context *cpu, *gpu = NULL;
  CHECK(koi_init_host(&cpu)); /* the current context on this thread */
  unsigned on_cpu[BINS];
  run(values, on_cpu);
  if (memcmp(on_cpu, want, sizeof want)) {
    printf("cpu: wrong histogram\n");
    return 1;
  }
  printf("cpu: ok (%s), bin 0 has %u values\n", koi_backend_name(koi_context_get_backend(cpu)), on_cpu[0]);

  /* The same kernel on a GPU, beside the CPU context. */
  koi_backend gpus[] = {KOI_BACKEND_VULKAN, KOI_BACKEND_METAL, KOI_BACKEND_WEBGPU, KOI_BACKEND_NONE};
  if (koi_init(gpus, &gpu) == KOI_SUCCESS) {
    unsigned on_gpu[BINS];
    run(values, on_gpu);
    if (memcmp(on_gpu, on_cpu, sizeof on_cpu)) {
      printf("cpu: %s differs from the CPU\n", koi_backend_name(koi_context_get_backend(gpu)));
      return 1;
    }
    printf("cpu: %s agrees\n", koi_backend_name(koi_context_get_backend(gpu)));
    koi_context_destroy(gpu);
  } else {
    printf("cpu: no GPU backend (%s)\n", koi_get_error_string());
    koi_get_last_error();
  }
  koi_context_destroy(cpu);
  return 0;
}
