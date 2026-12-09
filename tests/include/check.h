/* check.h - tiny helpers for runtime tests. */
#ifndef CHECK_H
#define CHECK_H
#include <cwua.h>
#include <stdio.h>
#include <stdlib.h>

/* Aborts the test if a CWUA call does not return the expected result. */
#define EXPECT(expected, call)                                                        \
  do {                                                                                \
    cwua_result r_ = (call);                                                          \
    if (r_ != (expected)) {                                                           \
      fprintf(stderr, "%s:%d: %s returned %s, expected %s: %s\n", __FILE__, __LINE__, \
              #call, cwua_result_name(r_), cwua_result_name(expected),                \
              cwua_get_error_string());                                               \
      exit(1);                                                                        \
    }                                                                                 \
  } while (0)
#define OK(call) EXPECT(CWUA_SUCCESS, call)

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      exit(1);                                                            \
    }                                                                     \
  } while (0)
#endif
