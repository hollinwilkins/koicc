// Device code that Clang itself rejects: only Clang's error is reported, and
// the device pass doesn't try to translate the broken expressions (it used
// to crash on compound assignments to them).
#include <koi.h>

__compute__ koi_workgroup_size(64, 1, 1)
void k(unsigned *p, int n) {
  p[koi_global_id().x] += 1;     // expected-error {{called object type 'koi_u32_3'}}
  p[koi_global_id().x] = 1;      // expected-error {{called object type 'koi_u32_3'}}
  p[0] = undeclared_value;      // expected-error {{use of undeclared identifier 'undeclared_value'}}
  unsigned v = p[n] * missing;  // expected-error {{use of undeclared identifier 'missing'}}
  v <<= missing_too;            // expected-error {{use of undeclared identifier 'missing_too'}}
  p[1] = v;
}
