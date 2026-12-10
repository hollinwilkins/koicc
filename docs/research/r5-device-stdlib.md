# R5: Device standard library

> **Renamed:** CWUA was renamed to Koi in M19 (`cw_` → `koi_`, `cwua.h` → `koi.h`, `cwuacc` → `koicc`, `CWUA_*` → `KOI_*`). This document is history and keeps the old names; see the [plan](../planning/plan.md#m19-rename-to-koi).

**Status:** complete (2026-12-09)
**Question:** Which C math functions have the same semantics in WGSL? What does CWUA's own library (`<cwua/math.h>`) need to provide so that results have the same documented semantics and error bounds on CPU and GPU?
**Answer:** Very few functions match exactly. Only operations WGSL specifies as correctly rounded can keep their `<math.h>` names in device code. Everything else, including `sqrtf`, `sinf`, `expf` and `powf`, needs a CWUA implementation with one documented contract on both sides. Even C's own `/` is not correctly rounded on the GPU (2.5 ULP). Two WGSL rules shape the whole library: implementations may assume no NaN or infinity, and may reassociate or fuse operations.

## Contents

- [Decisions this builds on](#decisions-this-builds-on)
- [WGSL floating-point rules](#wgsl-floating-point-rules)
- [Accuracy: WGSL vs C](#accuracy-wgsl-vs-c)
- [Functions that keep their C names](#functions-that-keep-their-c-names)
- [What cwua/math.h provides](#what-cwuamathh-provides)
- [The contract CWUA can promise](#the-contract-cwua-can-promise)
- [Operators](#operators)
- [Other libc in device code](#other-libc-in-device-code)
- [Open questions](#open-questions)

## Decisions this builds on

- `<math.h>` names may be used in device code only where C and WebGPU semantics match. Where they don't, CWUA provides its own library that behaves the same across the CPU/GPU boundary. (User)
- "Consistent" means the same documented semantics and error bounds, not bit-identical results. (User)
- `double` is an error. (User)

## WGSL floating-point rules

From the spec (§15.7, Editor's Draft of 8 December 2026):

- **Finite Math Assumption:** "Implementations may assume that overflow, infinities, and NaNs are not present during shader execution." If they occur, the result is an indeterminate value. The spec notes that `min` and `max` may misbehave because of this. `isnan`-style checks on computed values can't be relied on.
- **Flush to zero:** subnormal inputs and outputs of the operations in the accuracy table may be flushed to zero.
- **Signed zero:** may be ignored.
- **Rounding mode:** not specified. Results may round up or down.
- **Reassociation:** "An implementation may reassociate operations." So `(a + b) + c` may become `a + (b + c)`. This can break error-compensating algorithms such as Kahan summation and double-float arithmetic.
- **Fusion:** allowed if at least as accurate. But `fma(x, y, z)` itself is only "inherited from `x * y + z`": it may round twice. **There is no guaranteed fused multiply-add**, so algorithms that depend on one won't work.
- **float → int:** clamps to the target range and truncates. NaN gives an indeterminate value.

## Accuracy: WGSL vs C

The WGSL column is the spec's f32 bound. The C column is the guarantee C itself makes. C requires correct rounding only for the basic operations and `sqrt`, and glibc's float functions are typically within about 1 ULP.

| Function | WGSL f32 accuracy | C (glibc typical) | Same semantics? |
|---|---|---|---|
| `+ - *`, comparisons, unary `-` | Correctly rounded / correct | Correctly rounded | **Yes**, apart from FTZ and finite math |
| `/` | 2.5 ULP for \|y\| in [2⁻¹²⁶, 2¹²⁶] | Correctly rounded | No |
| `sqrt` | Inherited from `1.0 / inverseSqrt(x)` (inverseSqrt is 2 ULP) | Correctly rounded | No |
| `fabs`, `floor`, `ceil`, `trunc`, `fmin`, `fmax` | Correctly rounded | Exact | Yes for finite values. C's `fminf`/`fmaxf` ignore a NaN argument, which WGSL doesn't guarantee. |
| `round` | Correctly rounded, **ties to even** | `roundf`: ties **away from zero** | **No.** WGSL `round` is C's `rintf`/`nearbyintf` (default rounding). |
| `ldexp`, `frexp`, `modf` | Correctly rounded | Exact | Yes |
| `sin`, `cos` | Absolute error ≤ 2⁻¹¹ for x in [−π, π]. **No bound outside.** | ≈1 ULP over the full range | No |
| `tan` | Inherited from `sin(x) / cos(x)` | ≈1 ULP | No |
| `asin`, `acos` | Worse of 6.8×10⁻⁵ absolute and the inherited bound | ≈1 ULP | No |
| `atan`, `atan2` | 4096 ULP | ≈1 ULP | No |
| `exp`, `exp2` | 3 + 2·\|x\| ULP | ≈1 ULP | No |
| `log`, `log2` | Absolute 2⁻²¹ on [0.5, 2], 3 ULP outside | ≈1 ULP | No |
| `pow` | Inherited from `exp2(y * log2(x))`: meaningless for x < 0 | ≈1 ULP, defined for x < 0 with integer y | No |
| `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` | Inherited from exp/log formulas (tanh: worse of 10⁻⁵ absolute and the inherited bound) | ≈1–2 ULP | No |
| `fma` | Inherited from `x * y + z` (may round twice) | Single rounding | No |

## Functions that keep their C names

Following the user's rule, only these `<math.h>` functions map straight to WGSL builtins in device code. Each matches for finite, non-subnormal values:

`fabsf`, `floorf`, `ceilf`, `truncf`, `rintf`, `nearbyintf`, `ldexpf`, `frexpf`, `modff`, `copysignf` (via bit operations), and `fminf`/`fmaxf` (finite arguments only).

Any other `<math.h>` call in device code is a compile error that names the `cwua_` replacement: "`sinf` has different accuracy on the GPU; use `cwua_sinf` from `<cwua/math.h>`."

## What cwua/math.h provides

Each function is written once as a `__host__ __device__` C function, so the same algorithm runs on both sides. Its documented bound holds under WGSL's rules: no true FMA, possible flush-to-zero, possible reassociation.

| Group | Functions | Approach |
|---|---|---|
| Correctly rounded or near, where WGSL is weak | `cwua_sqrtf`, `cwua_divf` | Start from `inverseSqrt` or `/`, then refine with Newton steps that use only correctly rounded `+ - *` |
| Trig over the full range | `cwua_sinf`, `cwua_cosf`, `cwua_tanf`, `cwua_sincosf` | Cody–Waite range reduction (multi-word π/2) plus minimax polynomials |
| Inverse trig | `cwua_asinf`, `cwua_acosf`, `cwua_atanf`, `cwua_atan2f` | Polynomial approximations |
| Exp and log | `cwua_expf`, `cwua_exp2f`, `cwua_expm1f`, `cwua_logf`, `cwua_log2f`, `cwua_log10f`, `cwua_log1pf`, `cwua_powf` | Range reduction through `ldexp`/`frexp`, which are exact, plus polynomials. `cwua_powf` handles x < 0 with integer y. |
| Hyperbolic | `cwua_sinhf`, `cwua_coshf`, `cwua_tanhf`, and the inverses | Built from the above, avoiding cancellation |
| Missing from WGSL | `cwua_roundf` (ties away from zero), `cwua_fmodf`, `cwua_remainderf`, `cwua_hypotf`, `cwua_cbrtf`, `cwua_erff`, `cwua_erfcf`, `cwua_tgammaf`, `cwua_lgammaf`, `cwua_nextafterf`, `cwua_fdimf` | Portable C |
| Classification | `cwua_isnanf`, `cwua_isinff`, `cwua_isfinitef`, `cwua_signbitf` | Bit tests on the value's bits (`bitcast<u32>`). Reliable for values loaded from memory; for computed values they inherit the finite-math caveat. |

Proposed target bounds, to be measured: ≤ 1 ULP for `sqrt` and `div`, ≤ 2 ULP for exp, log and pow, ≤ 2 ULP for trig over the full range, ≤ 4 ULP for the rest.

## The contract CWUA can promise

WGSL lets the GPU assume no NaN, no infinity and possible flush-to-zero, so the same documented semantics on both sides means CWUA's functions are specified as:

- **Domain:** finite, normal inputs that produce finite results. Outside that domain the result is unspecified, **on the host as well**, even though the host happens to give IEEE results.
- **Bounds:** the stated ULP bound applies on both CPU and GPU.
- **Subnormals:** may be flushed to zero on input and output.

One risk remains. Reassociation is permitted, and a GPU driver's compiler could reorder a carefully written polynomial or reduction step. Tint doesn't reassociate, but backend compilers with fast-math defaults might. CWUA's conformance tests should measure the bounds on real hardware (NVIDIA, AMD, Intel, Apple, and Chrome on each) and not rely only on analysis.

## Operators

C's `/` in device code runs at 2.5 ULP on the GPU and is correctly rounded on the CPU. Device code can't avoid division, so this can't be an error. CWUA documents it, and offers `cwua_divf` for code that needs matching results. The same applies to the finite-math and flush-to-zero rules for `+ - *`.

## Other libc in device code

| Function | Plan |
|---|---|
| `printf` | Later: device printf through a ring buffer the host drains at sync points, like CUDA's |
| `assert` | Later: through the same channel, as a device error flag reported at the next sync |
| `malloc`, `free`, I/O, `errno`, `<fenv.h>` | Rejected |
| `memcpy`, `memset` on local arrays | Possible later by expanding into loops |
| `abs`, `min`/`max` on integers | Map to WGSL `abs`, `min`, `max` (exact) |

## Open questions

| ID | Question | Notes |
|---|---|---|
| ~~R5-Q1~~ | **Decided (user):** strict. `<math.h>` functions outside the exact-match list are compile errors in device code that point to the `cwua_*` replacement. No flag maps C names to WGSL builtins. | |
| R5-Q2 | Should `cwua_*` functions also exist for pure host code, as plain C? | Yes: they are `__host__ __device__` |
| ~~R5-Q3~~ | **Decided (user):** the proposed targets (≤1 ULP sqrt/div, ≤2 ULP exp/log/pow/trig, ≤4 ULP the rest), confirmed by measurement in the math milestone | |
| ~~R5-Q4~~ | **Decided (user):** provide `cwua_fast_*` variants that map to WGSL builtins with WGSL's documented bounds. Each is `__host__ __device__`: the CPU version must meet the same documented contract, for example by calling the more accurate libm function. | |
