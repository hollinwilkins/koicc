#include "mathlib.h"

__host__ __device__ int clampi(int x, int lo, int hi) { return x < lo ? lo : x > hi ? hi : x; }
