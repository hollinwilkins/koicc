/* runner.c - main for the Unity test binaries.
 *
 *   tests [--shard I/N] [--filter PREFIX[,PREFIX...]] [--exclude PREFIX[,...]] [--list]
 *
 * Runs the generated test table (cases.h), or every Nth test from the Ith
 * with --shard (1-based), or the tests whose names start with a prefix
 * (--filter) or don't (--exclude, or KOI_TEST_EXCLUDE in the environment).
 * Tests share one context, created when the first test starts and made
 * current before each one: device setup costs about 0.2 s on a GPU, and the
 * driver serializes it. After a test, the runner synchronizes, so
 * asynchronous errors fail the test that caused them. A failed test's
 * context is destroyed, and the next test gets a fresh one. Exits non-zero
 * if any test failed. KOI_TEST_TIMES=1 prints each test's time, to find
 * the slow ones. */
#define _POSIX_C_SOURCE 200809L /* clock_gettime (and, on macOS, snprintf) */
#include "cases.h"
#include <koi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "unity.h"

static koi_context *shared;

koi_result cwt_shared_context(koi_context **out) {
  if (out) *out = koi_get_context();
  return koi_get_context() ? KOI_SUCCESS : KOI_ERROR_NO_CONTEXT;
}

void setUp(void) {
  if (cwt_own_context) return;
  if (!shared) {
    koi_result r = koi_init(NULL, &shared);
    if (r != KOI_SUCCESS) {
      char m[512];
      snprintf(m, sizeof m, "koi_init: %s", koi_get_error_string());
      shared = NULL;
      TEST_FAIL_MESSAGE(m);
    }
  }
  koi_set_context(shared);
}

void tearDown(void) {
  if (cwt_own_context || !shared) return;
  koi_result r = koi_device_synchronize();
  char m[512];
  snprintf(m, sizeof m, "after the test: %s: %s", koi_result_name(r), koi_get_error_string());
  if (r != KOI_SUCCESS || Unity.CurrentTestFailed) {
    koi_context_destroy(shared);
    shared = NULL;
  }
  if (r != KOI_SUCCESS) TEST_FAIL_MESSAGE(m);
}

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static int selected(const char *name, const char *filter) {
  if (!filter) return 1;
  for (const char *p = filter; *p;) {
    size_t n = strcspn(p, ",");
    if (n && strncmp(name, p, n) == 0) return 1;
    p += n + (p[n] == ',');
  }
  return 0;
}

int main(int argc, char **argv) {
  int shard = 1, shards = 1;
  const char *filter = NULL, *exclude = NULL;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--shard") && i + 1 < argc) {
      if (sscanf(argv[++i], "%d/%d", &shard, &shards) != 2 || shards < 1 || shard < 1 || shard > shards) {
        fprintf(stderr, "bad --shard %s\n", argv[i]);
        return 2;
      }
    } else if (!strcmp(argv[i], "--filter") && i + 1 < argc) {
      filter = argv[++i];
    } else if (!strcmp(argv[i], "--exclude") && i + 1 < argc) {
      exclude = argv[++i];
    } else if (!strcmp(argv[i], "--list")) {
      for (int k = 0; k < cwt_ncases; ++k) printf("%s\n", cwt_cases[k].name);
      return 0;
    } else {
      fprintf(stderr, "usage: %s [--shard I/N] [--filter PREFIX[,PREFIX...]] [--exclude PREFIX[,...]] [--list]\n", argv[0]);
      return 2;
    }
  }
  if (!exclude) exclude = getenv("KOI_TEST_EXCLUDE"); /* set by test variants (runner.py --env) */
  if (exclude && !*exclude) exclude = NULL;
  const char *times = getenv("KOI_TEST_TIMES");
  int timed = times && *times && strcmp(times, "0");
  UNITY_BEGIN();
  for (int k = 0, n = 0; k < cwt_ncases; ++k) {
    if (!selected(cwt_cases[k].name, filter) || (exclude && selected(cwt_cases[k].name, exclude))) continue;
    if (n++ % shards != shard - 1) continue;
    UnitySetTestFile(cwt_cases[k].file);
    double t0 = timed ? now_ms() : 0;
    UnityDefaultTestRun(cwt_cases[k].fn, cwt_cases[k].name, cwt_cases[k].line);
    if (timed) printf("time %s %.1f ms\n", cwt_cases[k].name, now_ms() - t0);
  }
  if (shared) koi_context_destroy(shared);
  return UNITY_END() ? 1 : 0;
}
