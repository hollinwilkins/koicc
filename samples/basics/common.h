/* common.h - error checking shared by the samples. */
#ifndef SAMPLES_COMMON_H
#define SAMPLES_COMMON_H
#include <cwua.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(call)                                                                  \
  do {                                                                               \
    cwua_result r_ = (call);                                                         \
    if (r_ != CWUA_SUCCESS) {                                                        \
      fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, cwua_result_name(r_),   \
              cwua_get_error_string());                                              \
      exit(1);                                                                       \
    }                                                                                \
  } while (0)
#endif
