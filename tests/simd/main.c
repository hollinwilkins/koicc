/* SIMD and plain C vec.h results, bit for bit (M15). Usage: simd EXPECTED,
 * where EXPECTED is the instruction set KOI_SIMD should name. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ops.h"

enum { CAP = 4 << 20, MARKS = 256 };

int main(int argc, char **argv) {
  unsigned char *a = malloc(CAP), *b = malloc(CAP);
  static koi__simd_mark ma[MARKS], mb[MARKS];
  size_t la, lb;
  unsigned na, nb;
  const char *set = simd_ops(a, &la, ma, &na), *none = scalar_ops(b, &lb, mb, &nb);
  printf("SIMD: %s; plain C: %s; %u operations, %zu bytes\n", set, none, na - 1, la);
  int bad = 0;
  if (argc > 1 && strcmp(set, argv[1])) {
    printf("FAIL: expected %s\n", argv[1]);
    bad = 1;
  }
  if (strcmp(none, "none") || la != lb || na != nb) {
    printf("FAIL: the runs differ in shape\n");
    return 1;
  }
  for (unsigned i = 0; i + 1 < na; ++i) {
    size_t lo = ma[i].off, hi = ma[i + 1].off;
    for (size_t j = lo; j < hi; j += 4)
      if (memcmp(a + j, b + j, 4)) {
        float fa, fb;
        int ia, ib;
        memcpy(&fa, a + j, 4), memcpy(&fb, b + j, 4), memcpy(&ia, a + j, 4), memcpy(&ib, b + j, 4);
        printf("FAIL: %s, value %zu: %a vs %a (%d vs %d)\n", ma[i].name, (j - lo) / 4, fa, fb, ia, ib);
        bad = 1;
        break;
      }
  }
  if (!bad) printf("PASS\n");
  free(a);
  free(b);
  return bad;
}
