#include "mathlib.h"

__host__ __device__ float lerp(float a, float b, float t) { return a + (b - a) * t; }
