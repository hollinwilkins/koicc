/* mathlib.h - device functions shared by host and device code. */
#ifndef MATHLIB_H
#define MATHLIB_H
#include <cwua.h>

__host__ __device__ float lerp(float a, float b, float t);
__host__ __device__ int clampi(int x, int lo, int hi);
__host__ __device__ float window_sum(const float *in, int n, int i, int r);

#endif
