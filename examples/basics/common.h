/* common.h - error checking shared by the examples. */
#ifndef EXAMPLES_COMMON_H
#define EXAMPLES_COMMON_H
#include <koi.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(call)                                                                  \
  do {                                                                               \
    koi_result r_ = (call);                                                         \
    if (r_ != KOI_SUCCESS) {                                                        \
      fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, koi_result_name(r_),   \
              koi_get_error_string());                                              \
      exit(1);                                                                       \
    }                                                                                \
  } while (0)
#endif
