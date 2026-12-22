/* Runtime shader hooks: a kernel calls a hook point, and code given as a
 * string at run time replaces the hook point's body. Hooks need KOI_HOOKS
 * where the runtime is built: koicc -DKOI_HOOKS when linking. */
#include "common.h"

/* A hook point: a device function marked __hook__, whose body is the
 * default. A hook for it may use 16 bytes of uniforms. */
__hook__ koi_hook_uniforms(16) float shade(float x, int i) { return x; }

__compute__ koi_workgroup_size(64, 1, 1)
void shade_all(float *out, const float *in, int n) {
  int i = koi_global_id.x;
  if (i < n) out[i] = shade(in[i], i);
}

/* The user's code: Koi C, from a file, a text box, a network... */
static const char user_hook[] =
    "koi_hook_uniform float gain;\n"
    "\n"
    "float shade(float x, int i) {\n"
    "  return (i % 2 == 0 ? x : -x) * gain;\n"
    "}\n";

static void run(float *out, koi_dptr(float) dout, koi_dptr(float) din, int n) {
  CHECK(koi_launch(shade_all, koi_dim3_make((n + 63) / 64, 1, 1), dout, din, n));
  CHECK(koi_memcpy(out, dout, n * sizeof *out));
}

int main(void) {
  enum { N = 256 };
  float in[N], out[N];
  for (int i = 0; i < N; ++i) in[i] = (float)i;

  CHECK(koi_init(NULL, NULL));
  koi_dptr(float) din, dout;
  CHECK(koi_malloc(&din, sizeof in));
  CHECK(koi_malloc(&dout, sizeof out));
  CHECK(koi_memcpy(din, in, sizeof in));

  /* No hook bound: the default body. */
  run(out, dout, din, N);
  for (int i = 0; i < N; ++i)
    if (out[i] != in[i]) { printf("hooks: default wrong at %d\n", i); return 1; }

  /* Compile the user's hook; a mistake comes back with its line and column. */
  koi_hook *h;
  koi_hook_error err;
  if (koi_hook_create(shade, user_hook, &h, &err) != KOI_SUCCESS) {
    fprintf(stderr, "user hook:%d:%d: %s\n", err.line, err.column, err.message);
    return 1;
  }
  CHECK(koi_hook_set_f32(h, "gain", 3.0f)); /* setting a uniform never recompiles */
  CHECK(koi_hook_bind(shade, h));          /* later launches calling shade use it */
  run(out, dout, din, N);
  for (int i = 0; i < N; ++i)
    if (out[i] != (i % 2 == 0 ? 3.0f : -3.0f) * in[i]) { printf("hooks: hooked wrong at %d\n", i); return 1; }

  CHECK(koi_hook_bind(shade, NULL)); /* back to the default */
  koi_hook_destroy(h);
  printf("hooks: ok\n");
  CHECK(koi_free(din));
  CHECK(koi_free(dout));
  return 0;
}
