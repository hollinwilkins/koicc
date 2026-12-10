# R2: AST → WGSL translation

> **Renamed:** CWUA was renamed to Koi in M19 (`cw_` → `koi_`, `cwua.h` → `koi.h`, `cwuacc` → `koicc`, `CWUA_*` → `KOI_*`). This document is history and keeps the old names; see the [plan](../planning/plan.md#m19-rename-to-koi).

**Status:** complete (2026-12-09)
**Question:** How do C11 constructs map to WGSL when translating straight from Clang's AST? Which ones need lowering, and which must be rejected?
**Answer:** Most of the C subset maps directly or with local lowering. Pointers are the hard part. WGSL pointers can't be stored, can't be offset, and must match their parameter type exactly. Two pointers to the same buffer can't both be passed to a function if either is written. The workable model is to represent each C pointer as a (root, element offset) pair, and to specialize device functions by pointer root during device linking.

## Contents

- [Evidence](#evidence)
- [Types](#types)
- [Expressions](#expressions)
  - [Side effects and sequencing](#side-effects-and-sequencing)
  - [Integer and conversion semantics](#integer-and-conversion-semantics)
  - [Constant expressions](#constant-expressions)
- [Control flow](#control-flow)
- [Functions](#functions)
- [Pointers](#pointers)
  - [WGSL pointer rules](#wgsl-pointer-rules)
  - [Proposed model: root + offset, specialized by root](#proposed-model-root--offset-specialized-by-root)
  - [What is rejected](#what-is-rejected)
- [Globals, workgroup memory and built-ins](#globals-workgroup-memory-and-built-ins)
- [Uniformity](#uniformity)
- [Atomics](#atomics)
- [Out-of-bounds access](#out-of-bounds-access)
- [Open questions](#open-questions)

## Evidence

- **R1 spike emitter:** about 700 lines of plugin code. Its output passes naga and Tint, and runs correctly on an RTX 2080 SUPER through Dawn (see [R3](r3-kernel-abi.md#evidence)).
- **Tint experiments:** about 30 small WGSL modules were compiled with the `tint` CLI from the Dawn release used for CWUA. Results are cited inline as "(Tint)".
- **WGSL spec text:** the Editor's Draft of 8 December 2026, read from `wgsl/index.bs` in the gpuweb repository.

## Types

| C type | WGSL | Notes |
|---|---|---|
| `int`, `unsigned` | `i32`, `u32` | |
| `float` | `f32` | |
| `_Bool` | `bool` | Not allowed in buffers or in data shared with the host (not host-shareable) |
| `enum` | `i32` | Enumerators are emitted as literals |
| `long`, `unsigned long` | `i32`, `u32` on wasm32 | Rejected on 64-bit hosts (see R1-F4) |
| `double`, `long double` | — | Rejected (no f64 in WebGPU). Unsuffixed floating constants that make an expression `double` are also rejected (decided in R1). |
| `long long`, 64-bit integers | — | Rejected. Core WGSL has no 64-bit integers. |
| `char`, `short` (and the 8/16-bit `<stdint.h>` types) | — | Rejected as values. WGSL has no 8- or 16-bit integers (Tint: `i8` needs an experimental extension). Byte data in buffers is an [R3 open question](r3-kernel-abi.md#open-questions). |
| `_Float16` | `f16` | Possible with `enable f16;`. This is an optional adapter feature; the RTX 2080 and Dawn support it. |
| `struct` | `struct` | Named structurally ([R1](r1-toolchain.md#name-mangling)). Layout is matched to the host ([R3](r3-kernel-abi.md#struct-layout)). |
| Fixed array `T[N]` | `array<T, N>` | Dynamic indexing of local arrays works (Tint) |
| union, bit-field, VLA, flexible array member | — | Rejected |
| `cwua_uvec3` | `vec3<u32>` | Built-in type of the index variables |

WGSL has vector and matrix types (`vec4<f32>`, `mat4x4<f32>`) that C lacks. Graphics code ([R6](r6-graphics.md)) needs them, so how CWUA exposes them is an [open question](#open-questions).

## Expressions

WGSL has **no implicit conversions between concrete types** (spec §1.1). Clang's AST records every implicit conversion as an explicit `ImplicitCastExpr` node, so the emitter writes `f32(x)`, `i32(x)` and so on wherever C converts silently. The spike already does this.

| C construct | WGSL lowering |
|---|---|
| Comparison or logical operator used as an `int` | `select(0i, 1i, cond)`. When used as a condition, the WGSL `bool` is used directly. |
| `int` used as a condition (`if (n)`) | `(n != 0i)` |
| `-x` on `unsigned` | `0u - x`. WGSL rejects unary minus on `u32`. |
| `a << b`, `a >> b` | `b` converted to `u32`. WGSL takes the shift count modulo the bit width. Over-wide shifts are UB in C, so this is a valid choice. `>>` on signed values is arithmetic in WGSL; in C it is implementation-defined, and gcc and clang are arithmetic too. |
| Mixed bitwise and arithmetic operators | Always parenthesized. WGSL rejects unparenthesized mixes such as `a & b + c`. |
| `?:` | `select(f, t, c)` only when both arms are free of side effects and cheap. Otherwise lowered to `if` with a temporary. `select` evaluates both arms. |
| `sizeof`, `_Alignof`, integer constant expressions | Folded by Clang (`EvaluateAsInt`) and emitted as literals |
| Initializer lists, compound literals | Type constructors: `S(a, b)`. Implicit zero fill becomes `T()`. |
| `a.b` | `a.m_b`; `a->b` follows the [pointer model](#pointers) |
| Identifiers | Prefixed (`v_`, `f_`, `m_`, `S_`), because WGSL reserves many common words. In Tint, `fn get(...)` fails with "'get' is a reserved keyword". |

### Side effects and sequencing

In WGSL, assignment, `++` and `--` are statements, not expressions. C code like `a[i++] = x`, `x = y = 0`, `while ((c = next()) != 0)` and `f(i++, i)` needs **linearization**: side effects are hoisted into statements with temporaries, in C's evaluation order.

- WGSL evaluates call arguments left to right (§11.2). C leaves argument order unspecified, so left to right is valid.
- When a side effect sits inside a short-circuit operand (`a && (b = f())`) or a `?:` arm, the expression is lowered to `if`/`else` with a temporary. WGSL's own `&&` and `||` do short-circuit, so pure operands stay as they are.
- C's unsequenced modifications (`i++ + i++`) are UB, and Clang already warns about them. Any order is acceptable.

The spike rejects assignments used as values. Linearization is a self-contained pass in the emitter.

### Integer and conversion semantics

WGSL defines behavior for every case C leaves undefined, so emitting WGSL's operator directly is always a valid C translation:

| Case | C | WGSL (spec §8.8, §15.7.6) |
|---|---|---|
| Signed overflow | UB | Wraps modulo 2³² |
| `x / 0` (i32, u32) | UB | Result is `x` |
| `INT_MIN / -1` | UB | Result is `INT_MIN` |
| `x % 0` | UB | 0 |
| `INT_MIN % -1` | UB | 0 |
| Signed `%` sign | Truncating (C99+) | Truncating: the result has the sign of `e1`. Matches C. |
| Shift count ≥ width | UB | Count taken modulo the width |
| float → int, out of range | UB | Clamped to the target range, then truncated. NaN gives an indeterminate value. |

### Constant expressions

WGSL turns errors in constant expressions into **shader-creation errors**: constant division by zero, constant overflow, constant shifts that are too wide, and constant float overflow, infinity or NaN. In Tint, `var x = 2147483647 + 1;` fails with "value 2147483648 cannot be represented as 'i32'". In C these are warnings or UB at most.

The emitter must never write an erroring constant expression into the WGSL. It should fold constants itself through Clang, and report a C-level error when folding overflows, rather than letting the module fail at runtime.

## Control flow

| C | WGSL | Notes |
|---|---|---|
| `if`/`else` | `if`/`else` | The condition must be `bool` (see above) |
| `for (init; cond; inc)` | `{ init; loop { if !cond { break; } body; continuing { inc } } }` | `continue` goes to `continuing`, which matches C. The spike emits this and it validates. |
| `while` | `loop { if !cond { break; } body }` | |
| `do … while` | `loop { body; continuing { break if !cond; } }` | `break` isn't allowed inside `continuing`; `break if` is |
| `break`, `continue`, `return` | Same | `continue` inside a `switch` inside a loop is valid (Tint) |
| `switch` | `switch` | See below |
| `goto`, labels | — | Rejected. WGSL requires structured control flow. |

**`switch`.** WGSL has **no fallthrough**. It requires exactly one `default` clause, and case selectors must be constant expressions (§9.4.2). Lowering:

- Adjacent labels with no statements between them become `case 0, 1:`.
- A case that ends in `break`, `return` or `continue` maps directly.
- A missing `default` gets an empty `default: {}`.
- A case that falls into the next case after running statements has no direct form. Options: reject it with an error (recommended to start), or duplicate the following case's statements. Duplication is exact but grows code.

**Functions with a return type** must end every path in `return` in WGSL (§9.7.1). C allows falling off the end. When Clang's CFG says the end is reachable, the emitter adds a final `return <zero value>;`.

**Unbounded loops.** WGSL says a loop that would run forever is a dynamic error. That doesn't change any well-defined C program, since C11 also lets implementations assume such loops terminate.

## Functions

- **Parameters** are immutable in WGSL. They are copied into a `var` at entry, as in the spike.
- **Recursion**, direct or mutual, is rejected. The spike detects cycles within a file. Cycles across files are found at device link ([R1-F5](r1-toolchain.md#known-limitations-and-follow-ups)).
- **Variadic functions** and **function pointers** are rejected.
- **`inline` and `static`** have no effect on translation beyond naming.
- **Locals without initializers** are zero-initialized in WGSL. C leaves them indeterminate, so zero is a valid choice.

## Pointers

### WGSL pointer rules

Each of these was confirmed in Tint:

| Rule | Consequence for C |
|---|---|
| No pointer arithmetic | `p + k`, `p++` and `p[i]` on a moving pointer need a separate offset |
| Pointers can't be stored in a `var` or a struct field. `let p = &x;` is allowed. | "function-scope 'var' must have a constructible type". A C pointer variable can't be a WGSL variable. |
| A pointer parameter's type includes its address space, store type and access mode, and arguments must match exactly | A `read_write` storage pointer can't be passed to a `read` parameter (Tint: "type mismatch … expected 'ptr<storage, array<f32>, read>'"). The same function called with a buffer and with a local array needs two WGSL versions. |
| Two pointer arguments with the same root variable are an error if either is written (§11.4.1.2) | `axpy(y, x)` where `y` and `x` point into the same buffer fails ("invalid aliased pointer argument") |
| Storage pointers can be passed to user functions | Requires the `unrestricted_pointer_parameters` language feature. Chrome has shipped it since version 123; Dawn reports it; Firefox's status is unclear ([caniuse](https://caniuse.com/mdn-api_wgsllanguagefeatures_extension_unrestricted_pointer_parameters)). |
| `p.x` and `p[i]` work directly on pointers | Requires `pointer_composite_access` (Chrome 123+) |

### Proposed model: root + offset, specialized by root

1. **A C pointer is a pair: a root and an offset.**
   - The root is the WGSL variable the pointer points into. It can be a storage binding (a kernel pointer parameter, see [R3](r3-kernel-abi.md#binding-model)), a `var<workgroup>`, or a function-local `var`.
   - The offset is a `u32` element index.
   - `p + k` and `p++` change only the offset, and `p[i]` becomes `root[off + i]`. A pointer *variable* becomes a `let` root reference plus a mutable offset `var`.
2. **The root must be known when the code is compiled.** If a pointer can refer to different roots depending on control flow (`p = c ? a : b`, where `a` and `b` are different buffers), that is a compile-time error. This is the main cost of the buffer-per-allocation model. The later `void *` arena milestone would remove it, because every pointer would share one root.
3. **Device functions with pointer parameters are templates.** The device pass emits each such function with placeholders. At device link time, the runtime instantiates one copy per combination of roots used at the call sites:
   - **Storage roots** are referenced directly as module-scope bindings: `fn f_axpy__b0_b0(oy: u32, ox: u32) { b0[oy] += b0[ox]; }`. Tint accepts this. It avoids the alias rule and the access-mode mismatch, and doesn't need `unrestricted_pointer_parameters`.
   - **Function and workgroup roots** are passed as `ptr<function, T>` or `ptr<workgroup, T>` parameters plus an offset.

   Because recursion is banned, instantiation always terminates. The runtime already does device linking ([R1](r1-toolchain.md#device-linking-at-runtime)), so templating is an extension of the existing step.
4. **`&x` on a scalar or struct local** becomes `ptr<function, T>`. `&a[i]` becomes root `a` with offset `i`.
5. **`p->field`** works when `p`'s root is an array of structs: `root[off].m_field`. A pointer to a field inside a struct element (`&buf[i].x`) changes the element type relative to the root, so it is rejected at first and can be added later as a (root, element, field path) triple.

### What is rejected

- pointer comparison, subtraction, casts between pointer types, integer ↔ pointer conversions, and `NULL` checks
- pointers stored in structs or arrays
- pointers whose root depends on control flow
- `void *` in device code (reserved for the arena milestone)
- returning a pointer from a device function, unless its root is a parameter's root. Even that case is left out of the first version.

## Globals, workgroup memory and built-ins

| C | WGSL | Notes |
|---|---|---|
| `__workgroup__ float tile[64];` (proposed spelling, global or in a kernel) | `var<workgroup> tile: array<f32, 64>;` | Shared across a workgroup. Limit: `maxComputeWorkgroupStorageSize`, 16 KiB here. |
| `static const` global scalars and arrays | `const` | Folded |
| Mutable global variables | — | Rejected. `var<private>` is per invocation, which is not C's single shared global. |
| `cwua_global_id`, `cwua_local_id`, `cwua_workgroup_id` | Private globals set at entry from `@builtin` arguments | Already in the spike. To add: `cwua_num_workgroups`, `cwua_local_index`, `cwua_workgroup_size`. |
| `cwua_workgroup_barrier()`, `cwua_storage_barrier()` | `workgroupBarrier()`, `storageBarrier()` | Subject to [uniformity](#uniformity) |

## Uniformity

WGSL statically rejects some operations unless it can prove they run in uniform control flow (§15.2):

| Operations | Can the check be disabled? |
|---|---|
| Barriers (`workgroupBarrier`, `storageBarrier`, `textureBarrier`), `workgroupUniformLoad` | No |
| Derivatives, `textureSample`, `textureSampleBias`, `textureSampleCompare` | Yes: the `derivative_uniformity` diagnostic filter |
| Subgroup and quad operations | Yes: the `subgroup_uniformity` filter |

The analysis is conservative and runs over the whole call graph. In Tint, a barrier inside `if (a[g.x] > 0.0)` fails with "'workgroupBarrier' must only be called from uniform control flow". The error refers to WGSL line and column numbers, which a C programmer can't use.

Options:

1. **Map back to C.** The emitter records WGSL line → C source location for every statement it writes. The runtime, or the build-time check below, translates Tint's error back to `file.c:line`.
2. **Validate at build time.** Link Tint into `cwua-device` (it ships as static libraries in the Dawn release) and validate each kernel whose full device closure is in the same file. Uniformity errors then appear at compile time with C locations. Kernels that call into other files are validated at device link.
3. **Our own uniformity analysis in the plugin.** Most work. It would duplicate Tint and could disagree with it.

Recommendation: 1 + 2.

## Atomics

- WGSL has `atomic<i32>` and `atomic<u32>` only, in `storage` and `workgroup` memory. There are no float atomics (Tint: "'atomic' only supports 'i32', 'u32' or 'vec2u' types").
- Operations: `atomicLoad/Store/Add/Sub/Max/Min/And/Or/Xor/Exchange/CompareExchangeWeak`.
- **Every WGSL atomic is `relaxed`** (§17.8). There's no acquire, release or seq_cst. Atomics aren't allowed in vertex shaders.

**Decided (user, 2026-12-09): device atomics use standard `<stdatomic.h>`.** Clang represents every `<stdatomic.h>` operation as an `AtomicExpr` node that carries the operation and a constant memory order. That holds for both Clang's header (`__c11_atomic_*`) and gcc's (`__atomic_*`), verified with an AST dump, so the device pass recognizes them whatever the host compiler.

| C | WGSL | Rule |
|---|---|---|
| `_Atomic int *` / `_Atomic unsigned *` kernel parameter | `array<atomic<i32>>` / `array<atomic<u32>>` | The `_Atomic` type is what makes a binding atomic |
| `__workgroup__ _Atomic unsigned x;` | `var<workgroup> x: atomic<u32>;` | |
| `atomic_load/store/exchange/fetch_add/sub/and/or/xor_explicit(…, memory_order_relaxed)` | `atomicLoad/Store/Exchange/Add/Sub/And/Or/Xor` | Only `memory_order_relaxed` is accepted |
| `atomic_compare_exchange_weak_explicit` | `atomicCompareExchangeWeak` | The old value is written back to `*expected` |
| `atomic_compare_exchange_strong_explicit` | Loop around the weak form, retrying spurious failures | |
| Non-`_explicit` operations, `++`, `--`, `=` or compound assignment on an `_Atomic` object | — | Error: implicitly `seq_cst` |
| `atomic_thread_fence`, `atomic_signal_fence` | — | Error: WGSL has no fences |
| `_Atomic unsigned char *` / `_Atomic unsigned short *` with `atomic_store_explicit(…, relaxed)` | `atomicAnd` + `atomicOr` on the containing word of an `array<atomic<u32>>` | The opt-in for sub-word stores ([R3-Q1](r3-kernel-abi.md#open-questions)). Sub-word read-modify-write operations use a compare-exchange loop. |
| `_Atomic float` compare-exchange | `atomic<u32>` with bitcasts | Possible extension |

If the same allocation is passed as an `_Atomic T *` and a plain `T *` in one launch, the alias merge in [R3](r3-kernel-abi.md#aliasing) can't give both one WGSL type, so that is a launch error. Host-side `__host__ __device__` code uses the real `<stdatomic.h>`, with the same relaxed semantics.

## Out-of-bounds access

An out-of-bounds access in WGSL is a dynamic error, but a contained one (spec section "Out-of-Bounds Access"):
- the invocation may stop (trap);
- a load may return a value from elsewhere in the same buffer, or zero;
- a store may be dropped, or land elsewhere in the same buffer.

It never touches other allocations or host memory. C's undefined behavior here becomes bounded behavior. CWUA should document this rather than add bounds checks.

## Open questions

| ID | Question | Options |
|---|---|---|
| ~~R2-Q1~~ | **Decided (user):** CWUA defines its own vector and matrix types (`cwua_float4` etc.) as plain C, with alignment and usage the same on host and device. They map to WGSL `vecN`/`matCxR`, and the C side uses `_Alignas` so layouts match WGSL. | |
| ~~R2-Q2~~ | **Decided (user agreed with recommendation):** fallthrough after statements is a compile error for now | |
| ~~R2-Q3~~ | **Decided (user):** `<stdatomic.h>` with only explicit `memory_order_relaxed`; see [atomics](#atomics) | |
| ~~R2-Q4~~ | **Decided (user):** mutable globals in device code are rejected for now | |
| ~~R2-Q5~~ | **Decided (user):** support f16. On the device it uses `enable f16;`; the runtime checks the `shader-f16` adapter feature and reports an error when a kernel needs it and the device lacks it. On the CPU, users must at least be able to define and store f16 values: a `cwua_half` type (plus `cwua_halfN` vectors) that is `_Float16` where the host compiler supports it (gcc ≥ 12 and clang on x86_64, emscripten on wasm32), otherwise 16-bit storage with conversion functions. Full CPU arithmetic is not required. Native `array<f16>` stores don't have the sub-word race in R3-Q1, because f16 elements are their own memory locations in WGSL. | |
