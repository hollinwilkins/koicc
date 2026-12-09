#include "blur.h"
#include "mathlib.h"

__compute__ cwua_workgroup_size(64, 1, 1)
void blur(float *out, const float *in, int n, int r, float amount) {
  int i = cwua_global_id.x;
  if (i >= n) return;
  float sum = 0.0f;
  for (int k = -r; k <= r; ++k) sum += in[clampi(i + k, 0, n - 1)];
  out[i] = lerp(in[i], sum / (float)(2 * r + 1), amount);
}

void blur_ref(float *out, const float *in, int n, int r, float amount) {
  for (int i = 0; i < n; ++i) {
    float sum = 0.0f;
    for (int k = -r; k <= r; ++k) sum += in[clampi(i + k, 0, n - 1)];
    out[i] = lerp(in[i], sum / (float)(2 * r + 1), amount);
  }
}
