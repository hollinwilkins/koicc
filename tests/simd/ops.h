/* tests/simd: the operation runner compiled twice (ops.c). */
#include <stddef.h>
typedef struct {
  const char *name;
  size_t off;
} cw__simd_mark;
const char *simd_ops(unsigned char *out, size_t *len, cw__simd_mark *marks, unsigned *nmarks);
const char *scalar_ops(unsigned char *out, size_t *len, cw__simd_mark *marks, unsigned *nmarks);
