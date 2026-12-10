# R7: Arenas

> **Renamed:** CWUA was renamed to Koi in M19 (`cw_` → `koi_`, `cwua.h` → `koi.h`, `cwuacc` → `koicc`, `CWUA_*` → `KOI_*`). This document is history and keeps the old names; see the [plan](../planning/plan.md#m19-rename-to-koi).

**Status:** complete; built in M10.
**Question:** How can device code use untyped buffers ("arenas") that hold data of any type and pointers between it, what does untyped access cost against typed bindings, and how does a kernel receive an arena allocator?
**Answer:** An arena binds as `array<u32>`. Every typed access becomes word loads, `bitcast`s and bit extraction, generated at compile time from the host layout. Pointers are byte offsets while code works with them, and device addresses (the host's own pointer values) when they are stored in memory. Converting between the two takes one subtraction or addition against the allocation's address, which is passed in the argument block. On the RTX 2080 and in Chrome, arena access costs the same as typed access to within run-to-run noise. Pointer chasing through an arena is as fast as chasing indices through typed arrays, or faster. On lavapipe it is about 1.7× slower. A `cw_arena_allocator` kernel parameter becomes two bindings, the arena and an `atomic<u32>` state buffer, and allocation is one `atomicAdd`.

## Contents

- [Constraints](#constraints)
- [Representation](#representation)
  - [Arena pointers in code](#arena-pointers-in-code)
  - [Pointers in memory](#pointers-in-memory)
  - [Which arena a pointer is in](#which-arena-a-pointer-is-in)
- [Typed access to u32 words](#typed-access-to-u32-words)
- [Declaring arenas](#declaring-arenas)
- [Allocators](#allocators)
- [Cost (I10.1)](#cost-i101)
- [Alternatives considered](#alternatives-considered)
- [Limits](#limits)

## Constraints

- WebGPU has no buffer device addresses and no bindless buffers. A shader reaches memory only through bindings fixed when the pipeline is created. So "which buffer" can't be a run-time value: each arena must be its own binding, and every pointer must be known at compile time to point into one of them. This is the same rule typed pointers already follow ([plan: pointer model](../planning/plan.md#pointer-model)).
- A storage binding has one element type. An arena holds mixed types, so it must be a type every value can be built from: `array<u32>`. WGSL has no byte addressing, so smaller values are bit fields of words.
- WGSL has no 64-bit integers, so offsets inside an arena are `u32`. This limits arenas to 4 GiB, which is above every device's `maxStorageBufferBindingSize` anyway.
- The host builds data too. Host pointers to device memory are CWUA device addresses (a reserved virtual range: 64-bit natively, 32-bit on wasm32), and the host writes them into structs before uploading.

## Representation

### Arena pointers in code

A pointer the code works with (a local variable, a parameter, the value of an expression) is a `u32` **byte offset** from the start of its allocation. That allocation is also the binding, because the runtime binds whole allocations. Null is `0xffffffff`. That value can't be a valid offset, since allocations are under 4 GiB and must be 4-byte aligned to be read. With byte offsets, any cast between pointer types is free, and arithmetic is `offset + i * sizeof(T)`.

Kernel parameters pass the offset of the argument within its allocation, exactly as typed buffers pass an element offset ([plan: argument block](../planning/plan.md#argument-block)).

### Pointers in memory

A pointer *stored* in memory (a struct field, an array element) is the device address, the same bits the host sees:
- `vec2<u32>` with 8-byte alignment when host pointers are 64-bit;
- `u32` on wasm32.

So struct layouts match the host's exactly. The host can build a linked list by writing `arena + k` into `next` fields, and read device-built structures back by subtracting the arena's address. (The plan had tentatively proposed offsets in memory. Offsets would have made host-built and host-read data awkward, which is the main reason to have untyped memory at all.)

Converting needs the allocation's address. For each arena parameter, the argument block carries the low and high words after the offset. The kernel prologue copies them into a module-scope `var<private> cw_bJ_base: vec2<u32>`, one per binding J. Then:

```wgsl
fn cw__arena_off(a: vec2<u32>, b: vec2<u32>) -> u32 {   // address -> offset
  return select(a.x - b.x, 0xffffffffu, a.x == 0u && a.y == 0u);
}
fn cw__arena_addr(o: u32, b: vec2<u32>) -> vec2<u32> {  // offset -> address
  let lo = b.x + o;
  return select(vec2<u32>(lo, b.y + select(0u, 1u, lo < b.x)), vec2<u32>(), o == 0xffffffffu);
}
```

Only the low words matter for the subtraction (it wraps correctly modulo 2³²), so reading a pointer costs one subtraction and a null test. Device functions name the base through their template parameter (`$pK$_base`), so instantiation, which replaces `$pK$` with the caller's binding, gives them the right one with no new mechanism.

### Which arena a pointer is in

The binding a pointer refers to must be fixed at compile time. CWUA tracks it from where the pointer value comes from, not from its C type:
- arena parameters (and an allocator's arena) are arenas;
- casts, arithmetic, `&p->field`, `&p[i]` and decayed arrays keep their arena;
- a pointer read from arena memory points into that arena (pointers never move between arenas);
- a pointer read from anywhere else (a typed buffer of pointers such as `struct node **heads`, a local array used as a stack, a local struct copy) points into **the function's only arena**, and is an error if there are several;
- `NULL` takes the arena of whatever it is compared with or assigned to (or the only arena).

Storing a pointer into an arena that it doesn't point into is an error. Following values rather than types means ordinary C works unchanged: `struct node *n = arena;`, `n = n->next`, `heads[i] = n`. An address-space qualifier on types was tried first. It made `struct node *p = arena` a C error, because Clang rejects implicit conversions between address spaces.

## Typed access to u32 words

The emitter generates every access from the host layout (`ASTRecordLayout`), so arenas need no WGSL struct layout matching. At byte address `A` in arena `S`:

| C type | Load | Store |
|---|---|---|
| `int`, `unsigned`, `float` | `bitcast<T>(S[A >> 2])` | `S[A >> 2] = bitcast<u32>(v)` |
| `char`, `short` (and fields) | `extractBits(S[A >> 2], (A & 3) * 8, 8)` | error: 32-bit writes would race with neighbors (as for typed buffers) |
| `cw_f16` | `unpack2x16float(S[A >> 2])[(A >> 1) & 1]` | error (lone 16-bit store); `cw_f16_2`/`cw_f16_4` pack whole words |
| vectors | component by component | component by component |
| packed (`cw_u8_4`, ...) | one word | one word |
| pointers | one or two words, then `cw__arena_off` | `cw__arena_addr`, then one or two words |
| structs, arrays ≤ 64 | built field by field / element by element | stored field by field |
| matrices, atomics, `_Bool` | error | error |

Field and element accesses compute the address and load only what is used. `p->a.b[i]` is one word load, not a struct copy. Whole-struct copies load every field.

## Declaring arenas

- A `void *` parameter of a kernel or device function is an arena. So is any pointer parameter marked `__arena__` (a declaration attribute; empty in the host pass).
- An arena kernel parameter is a buffer parameter with the runtime flag `CW__P_ARENA`. Its element type is `u32` and its slot is followed by the address words.
- A typed `unsigned *` parameter pointing into the same allocation shares the binding, because the element types match. Other typed parameters on the same allocation are errors, as before.
- Device functions with arena parameters are templates, like any function with pointer parameters. Device functions may return an arena pointer, which points into their first arena parameter.

## Allocators

`cw_arena_allocator` is a host struct `{ void *arena; unsigned *state; }`. `cw_arena_allocator_create(arena, size, &a)` allocates a 16-byte state buffer holding `next`, `end` and `start`, as byte offsets in the arena's allocation.

How a kernel receives it: a kernel parameter of type `cw_arena_allocator` expands into **two buffer parameters**:
1. the arena (`a.arena`, flag `CW__P_ARENA`);
2. the state (`a.state`, element `atomic<u32>`).

The launch stub passes `a.arena` and `a.state` as two pointers, so the runtime binds them like any others. No new runtime concept is needed. On the device, `cw_arena_alloc(a, size)`:

```wgsl
let sz = (size + 15u) & ~15u;
let o = atomicAdd(&state[0], sz);
let end = atomicLoad(&state[1]);
let p = select(0xffffffffu, o, o <= end && sz <= end - o);   // NULL when full
```

Allocations are 16-byte aligned, which suits every CWUA type including `cw_f32_4`. Memory is freed all at once with `cw_arena_allocator_reset`, which needs no device code. Failed allocations still advance `next`, so `_used` reports `min(next, end) - start`.

Alternatives: passing the allocator to device functions (it would need template parameters of struct type), and lock-free free lists. Both are left for later. A kernel can pass the allocator's arena to device functions.

## Cost (I10.1)

`tests/bench/arena.c`: 65,536 invocations. Each streams 16 floats or 4 `struct {float x, y, z, w}` (4 MiB in all), or walks 64 nodes of a random cycle through 1M elements. "chase index" uses two typed arrays (`next[]`, `val[]`). "chase arena" uses `struct node { float value; struct node *next; }`. Times are per launch, after warm-up.

| | RTX 2080 (Vulkan, native) | lavapipe | Chrome (JSPI, RTX 2080) | Firefox |
|---|---|---|---|---|
| seq typed | 21–25 µs | 295 µs | 42 µs | 2000 µs |
| seq arena | 25–26 µs | 278 µs | 48 µs | 2020 µs |
| struct typed | 17–22 µs | 274 µs | 72 µs | 2000 µs |
| struct arena | 17–18 µs | 252 µs | 80 µs | 2020 µs |
| chase index | 1530 µs | 4180 µs | 1544 µs | 2040 µs |
| chase arena | 1460–1500 µs | 6940 µs | 876 µs | 2060 µs |

- **Streaming:** arena and typed reads are the same to within run-to-run noise on the RTX 2080 and in Chrome. The address arithmetic (`>> 2`, `bitcast`) is free next to memory access.
- **Structs:** a field-by-field arena load is no slower than a typed struct load.
- **Pointer chasing:** an arena node (value and pointer in one 16-byte record) is at least as fast as two typed index arrays, since each step touches one cache line instead of two. The address-to-offset conversion is lost in the latency of the dependent load.
- **lavapipe** runs shaders on the CPU, and its per-word bounds checks show: chasing is about 1.7× slower through an arena. Streaming is unchanged.
- **Firefox** takes about 2 ms per launch whatever the kernel does (submission pacing), so these kernels can't be told apart there. Its results match.

Conclusion: arenas cost nothing measurable on GPUs, so no "fast path" back to typed bindings is needed. Typed buffers remain the default for clarity and for atomics.

## Alternatives considered

- **Offsets in memory** instead of addresses: simpler on the device, since there is no conversion. But host-built and host-read structures would have to translate every pointer. Rejected.
- **A typed binding per type used** (several `array<T>` views of one buffer): WGSL forbids aliasing writable bindings, and it doesn't solve sub-word or mixed layouts. Rejected.
- **Address-space qualified pointer types**: catches mixing at the type level, but rejects ordinary C conversions (see above). Rejected in favor of following values.
- **One global arena per program**: fewer bindings, but against the requirement that arenas are ordinary buffers and there can be several.

## Limits

- Arenas are kernel-only for now. Vertex and fragment shaders can't take arena parameters.
- No atomics in arena data. Byte, 16-bit, lone `cw_f16` and matrix stores are errors.
- Copying a whole struct out of an arena needs every field to be a device value type (no `char` fields). Accessing those fields one by one works.
- A function with several arenas can't read pointers from non-arena memory (it can't tell which arena they point into).
