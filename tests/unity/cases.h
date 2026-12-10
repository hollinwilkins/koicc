/* cases.h - the test table gen_cases.py generates, read by runner.c. */
#ifndef CWT_CASES_H
#define CWT_CASES_H
typedef struct {
  const char *name;
  void (*fn)(void);
  const char *file;
  int line;
} cwt_case;
extern const cwt_case cwt_cases[];
extern const int cwt_ncases;
extern const int cwt_own_context; /* each test makes its own context */
#endif
