/* cwtest.h - Unity assertions for CWUA calls, for the runtime tests.
 *
 * A test is a Unity test function, void test_<file>[_<case>](void).
 * tests/unity/gen_cases.py finds them, and tests/unity/runner.c runs them
 * with a context the tests share (made current in setUp), unless the binary
 * gives each test its own (errors, threads). */
#ifndef CWTEST_H
#define CWTEST_H
#include <cwua.h>
#include <stdio.h>
#include "unity.h"

/* Fails the test if a CWUA call does not return the expected result. */
#define EXPECT(expected, call)                                                              \
  do {                                                                                      \
    cw_result r_ = (call);                                                                  \
    if (r_ != (expected)) {                                                                 \
      char m_[1024];                                                                        \
      snprintf(m_, sizeof m_, "%s returned %s, expected %s: %s", #call, cw_result_name(r_), \
               cw_result_name(expected), cw_get_error_string());                            \
      TEST_FAIL_MESSAGE(m_);                                                                \
    }                                                                                       \
  } while (0)
#define OK(call) EXPECT(CW_SUCCESS, call)
#define CHECK(cond) TEST_ASSERT_MESSAGE(cond, #cond)
#endif
