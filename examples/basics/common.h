/* common.h - error checking shared by the examples. */
#ifndef EXAMPLES_COMMON_H
#define EXAMPLES_COMMON_H
#include <cwua.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(call)                                                                  \
  do {                                                                               \
    cw_result r_ = (call);                                                         \
    if (r_ != CW_SUCCESS) {                                                        \
      fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, cw_result_name(r_),   \
              cw_get_error_string());                                              \
      exit(1);                                                                       \
    }                                                                                \
  } while (0)
#endif
