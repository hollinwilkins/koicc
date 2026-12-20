// __pixel_local__ parameters that are rejected, with their messages.
#include <koi.h>

typedef struct { koi_f32_4 pos __position__; } V;
typedef struct { unsigned depth; float x; } Ok;
typedef struct { _Bool b; } HasBool;
typedef struct { koi_f16 h; } HasHalf;
typedef struct { double d; } HasDouble;
typedef struct { koi_f32_4x4 m; } HasMatrix;

__fragment__ void f_bool(V in, __pixel_local__ HasBool *s) {}       // expected-error {{a __pixel_local__ struct can't hold '_Bool'}}
__fragment__ void f_half(V in, __pixel_local__ HasHalf *s) {}       // expected-error {{a __pixel_local__ struct can't hold}}
__fragment__ void f_double(V in, __pixel_local__ HasDouble *s) {}   // expected-error {{a __pixel_local__ struct can't hold 'double'}}
__fragment__ void f_matrix(V in, __pixel_local__ HasMatrix *s) {}   // expected-error {{a __pixel_local__ struct can't hold 'koi_f32_4x4'}}
__fragment__ void f_value(V in, __pixel_local__ unsigned *s) {}     // expected-error {{is a pointer to a struct}}
__fragment__ void f_const(V in, __pixel_local__ const Ok *s) {}     // expected-error {{is a pointer to a struct}}
__fragment__ void f_third(V in, float k, __pixel_local__ Ok *s) {}  // expected-error {{is a fragment shader's second}}
__vertex__ koi_f32_4 v_pls(__pixel_local__ Ok *s) { return koi_f32_4_make(0, 0, 0, 1); } // expected-error {{is a fragment shader's second}}

__fragment__ void f_pp_const(V in, __pixel_private__ const unsigned *b) {}  // expected-error {{__pixel_private__ marks a fragment shader's pointer to memory it writes}}
__fragment__ void f_pp_value(V in, __pixel_private__ unsigned b) {}         // expected-error {{__pixel_private__ marks}}
__compute__ koi_workgroup_size(1, 1, 1) void k_pp(__pixel_private__ unsigned *b) {} // expected-error {{__pixel_private__ marks}}
