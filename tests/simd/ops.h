/* tests/simd: the operation runner compiled twice (ops.c). */
#include <stddef.h>
typedef struct {
  const char *name;
  size_t off;
} koi__simd_mark;
const char *simd_ops(unsigned char *out, size_t *len, koi__simd_mark *marks, unsigned *nmarks);
const char *scalar_ops(unsigned char *out, size_t *len, koi__simd_mark *marks, unsigned *nmarks);
