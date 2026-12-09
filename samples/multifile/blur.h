#ifndef BLUR_H
#define BLUR_H
#include <cwua.h>

/* out[i] = average of in[i-r .. i+r] (clamped at the edges), blended with in[i]. */
__compute__ cwua_workgroup_size(64, 1, 1)
void blur(float *out, const float *in, int n, int r, float amount);

/* Host reference implementation. */
void blur_ref(float *out, const float *in, int n, int r, float amount);

#endif
