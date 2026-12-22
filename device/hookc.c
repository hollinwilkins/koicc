/* hookc.c - the hook compiler's front end in the device compiler: checks
 * that a hook point's default body is hook source (see "hooks" in koi.h). */
#define KOI__HOOKC
#define KOI_NO_WEBGPU
#define KOI_NO_VULKAN
#define KOI_NO_METAL
#define KOI_NO_GLES20
#include "../koi.h"

/* Compiles src as the hook of a point with this signature (no slots,
 * children or uniforms). Returns 0, or 1 with the error's place and
 * message. */
int koi__device_hook_check(const char *name, unsigned ret, unsigned nparams, const unsigned *params, const char *src,
                           int *line, int *col, char *msg, size_t n) {
  koi__hcsig sig;
  memset(&sig, 0, sizeof sig);
  sig.name = name;
  sig.ret = ret;
  sig.nparams = nparams;
  sig.params = params;
  sig.slots = "";
  sig.children = "";
  sig.loop_cap = 4096;
  koi__herr err;
  koi__hprog *g = koi__hcompile(&sig, src, &err);
  if (g) {
    koi__hprog_free(g);
    return 0;
  }
  *line = err.line;
  *col = err.col;
  snprintf(msg, n, "%s", err.msg);
  return 1;
}
