#include "blur.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(call)                                                                         \
  do {                                                                                      \
    cwua_result r_ = (call);                                                                \
    if (r_ != CWUA_SUCCESS) {                                                               \
      fprintf(stderr, "%s failed: %s: %s\n", #call, cwua_result_name(r_), cwua_get_error_string()); \
      return 1;                                                                             \
    }                                                                                       \
  } while (0)

int main(void) {
  enum { N = 4096, R = 3 };
  static float in[N], out[N], ref[N];
  for (int i = 0; i < N; ++i) in[i] = (float)((i * 37) % 101);

  CHECK(cwua_init_default(NULL));
  float *d_in, *d_out;
  CHECK(cwua_malloc((void **)&d_in, sizeof in));
  CHECK(cwua_malloc((void **)&d_out, sizeof out));
  CHECK(cwua_memcpy(d_in, in, sizeof in));
  CHECK(cwua_launch(blur, cwua_dim3_make((N + 63) / 64, 1, 1), d_out, d_in, N, R, 0.75f));
  CHECK(cwua_memcpy(out, d_out, sizeof out));

  blur_ref(ref, in, N, R, 0.75f);
  /* GPUs may fuse a multiply and an add into one rounding step, so compare
   * with a small tolerance. */
  int bad = 0;
  for (int i = 0; i < N; ++i)
    if (fabsf(out[i] - ref[i]) > 1e-4f * fabsf(ref[i]) + 1e-6f && bad++ < 5) printf("mismatch at %d: %g vs %g\n", i, out[i], ref[i]);
  printf("blur: %s\n", bad ? "FAIL" : "ok");
  return bad != 0;
}
