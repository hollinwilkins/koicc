# R4: Synchronous semantics on native and wasm

> **Renamed:** CWUA was renamed to Koi in M19 (`cw_` → `koi_`, `cwua.h` → `koi.h`, `cwuacc` → `koicc`, `CWUA_*` → `KOI_*`). This document is history and keeps the old names; see the [plan](../planning/plan.md#m19-rename-to-koi).

**Status:** complete (2026-12-09). Not yet tested in a real browser; see [R4-Q4](#open-questions).
**Question:** Can CWUA give CUDA-like synchronous semantics (blocking device → host copies, blocking init) on native Dawn and on Emscripten/wasm, and what should the async API for power users look like?
**Answer:** Yes. The same C source blocks correctly on native Dawn (`wgpuInstanceWaitAny` with the `TimedWaitAny` instance feature) and on wasm through emdawnwebgpu, built with either JSPI or Asyncify. One limitation was found: under JSPI, a blocking call inside an `emscripten_set_main_loop` callback traps. A frame loop written inside `main` works, and so does Asyncify.

## Contents

- [Evidence](#evidence)
- [How blocking works](#how-blocking-works)
- [JSPI vs Asyncify](#jspi-vs-asyncify)
- [Main loops and callbacks](#main-loops-and-callbacks)
- [Threads](#threads)
- [Costs](#costs)
- [Proposed semantics and async API](#proposed-semantics-and-async-api)
- [Build requirements](#build-requirements)
- [Open questions](#open-questions)

## Evidence

The probe from [R3](r3-kernel-abi.md#evidence) is fully synchronous C: it requests an adapter and device, writes buffers, dispatches, and reads results back, all with blocking waits. It ran unchanged in three builds:

| Build | Result |
|---|---|
| Native, Dawn `v20261105.214757` | All tests pass |
| emdawnwebgpu (same Dawn version) + `-sJSPI`, node 24 with `--experimental-wasm-jspi` and the `webgpu` npm package | All tests pass |
| emdawnwebgpu + `-sASYNCIFY`, node 24 | All tests pass |
| JSPI, blocking readback inside an `emscripten_set_main_loop` callback | **Traps:** `SuspendError: trying to suspend without WebAssembly.promising` |
| JSPI, `for (;;) { frame(); cwua_wait_frame(); }` inside `main`, where `cwua_wait_frame` is an `EM_ASYNC_JS` wait on `requestAnimationFrame` | Works |
| Asyncify, blocking readback inside an `emscripten_set_main_loop` callback | Works |

## How blocking works

- **Native.** Create the instance with `WGPUInstanceFeatureName_TimedWaitAny`, then `wgpuInstanceWaitAny(instance, 1, &future, UINT64_MAX)` blocks the calling thread until the future completes. Every async WebGPU entry point returns a `WGPUFuture` when its callback mode is `WaitAnyOnly`: adapter and device requests, `mapAsync`, `popErrorScope`, `onSubmittedWorkDone`.
- **wasm.** emdawnwebgpu implements timed `WaitAny` by suspending the wasm stack and awaiting the JS promise. Its source (`webgpu.cpp`) **refuses to create an instance with `TimedWaitAny` unless the build has Asyncify or JSPI**: "timedWaitAnyEnable requested, but requires Asyncify or JSPI which is not available." While suspended, control returns to the browser event loop, so the main thread is never actually blocked.

## JSPI vs Asyncify

| | JSPI | Asyncify |
|---|---|---|
| Mechanism | Engine-level stack switching (WebAssembly JS Promise Integration) | A compile-time transform that instruments functions that may unwind |
| Probe wasm size | 63 KB | 95 KB (+50%) |
| Probe round trip | ≈410 µs | ≈460 µs |
| Blocking inside `emscripten_set_main_loop` callbacks | **Traps** | Works |
| Browser support | Chrome/Edge 137+ (May 2025). Firefox 153+ (July 2026). Safari 27 reported in [MDN browser-compat-data](https://github.com/mdn/browser-compat-data/pull/30552). See [V8's JSPI post](https://v8.dev/blog/jspi) and [web-platform-dx #521](https://github.com/web-platform-dx/developer-signals/issues/521). | All browsers |
| Node | 24 needs `--experimental-wasm-jspi` | Works |

Recommendation: JSPI by default. `cwuacc --cwua-wasm-async=asyncify` selects Asyncify for older browsers, or for code built around `emscripten_set_main_loop`.

## Main loops and callbacks

Under JSPI, wasm can only suspend when JS called into it through a "promising" export. Emscripten wraps `main` that way, but its main-loop runner calls the frame function as a plain function. So:

- **Works:** a frame loop inside `main` that waits for the next frame with a suspending import. CWUA should provide `cwua_wait_frame()`: on the web it awaits `requestAnimationFrame`, on native it is a no-op or vsync wait. A loop of `for (;;) { frame(); cwua_wait_frame(); }` then runs unchanged on native and web.
- **Traps:** any blocking CWUA call (device → host copy, synchronize, first-use pipeline creation if done synchronously) inside an `emscripten_set_main_loop` callback, or inside any other JS → C callback that isn't a JSPI export. CWUA should detect this, since there is no promising frame on the stack, and abort with a clear message rather than the raw `SuspendError`.
- With Asyncify, both styles work.

## Threads

- emdawnwebgpu doesn't proxy WebGPU objects between threads. On the web, a WebGPU object is a JS object owned by one worker. So **on wasm, a CWUA context and its allocations can only be used from the thread that created them.** Workers can create their own devices, since `navigator.gpu` exists in dedicated workers, but they can't share buffers.
- On native Dawn, objects are reference counted and Dawn has internal locking. Using one device from several threads was not tested.
- Proposal: keep the thread-local context model from the [abstract](../notes/abstract.md). On wasm, document that contexts are bound to the thread that created them. Cross-thread sharing on native stays unsupported until it's tested.

## Costs

Measured on an RTX 2080 SUPER:

| Operation | Native | wasm (JSPI) | wasm (Asyncify) |
|---|---|---|---|
| Blocking init (instance, adapter, device) | 388 ms | 226 ms | — |
| Queued dispatch, one wait at the end | 15 µs per dispatch | 53 µs | 57 µs |
| HtoD copy + dispatch + blocking DtoH copy | 345 µs | 407 µs | 460 µs |

For comparison, a blocking CUDA device → host copy typically costs 10–20 µs. Blocking readback here is about 20× more expensive, so the API should make it easy to avoid blocking on every launch.

## Proposed semantics and async API

These follow CUDA's default-stream semantics:

| Call | Behavior |
|---|---|
| `cwua_launch` | Asynchronous: enqueues and returns |
| `cwua_memcpy` host → device | Returns once the source has been copied (`writeBuffer` copies immediately), so the host buffer can be reused right away |
| `cwua_memcpy` device → host | **Blocks** until the data has arrived. Implicitly waits for earlier launches, because they are ordered on WebGPU's single queue. |
| `cwua_device_synchronize()` | Blocks until all submitted work is done (`onSubmittedWorkDone`) |
| `cwua_memcpy_async` device → host | Returns a `cwua_event`. `cwua_event_wait(e)` blocks and `cwua_event_query(e)` polls. |
| Errors | WebGPU validation errors arrive asynchronously. The runtime brackets work in error scopes and reports the first error at the next sync point. `cwua_get_last_error()` then returns it, sticky like CUDA's. |

WebGPU has one queue per device, so CUDA streams have nothing to map onto. Events (futures) are the only async primitive CWUA needs.

## Build requirements

- **The runtime needs a C++ link.** `libwebgpu_dawn.a` and emdawnwebgpu are C++, and emcc refuses: "emdawnwebgpu requires C++. Link using em++". So `cwuacc` link mode uses the C++ driver (`c++`/`em++`), or adds the C++ runtime, while compile mode stays C.
- **Emscripten link flags:** `--use-port=emdawnwebgpu`, plus `-sJSPI` (or `-sASYNCIFY`). Optionally `-sJSPI_EXPORTS=…` for C functions called from JS that may block.
- **Version pairing:** native Dawn and emdawnwebgpu should come from the same Dawn release. emsdk 7.0.4 bundles emdawnwebgpu `v20261105.214757`, and Dawn publishes native builds for each release tag on GitHub.

## Open questions

| ID | Question | Notes |
|---|---|---|
| ~~R4-Q1~~ | **Decided (user agreed with recommendation):** JSPI by default, Asyncify as an option | |
| ~~R4-Q2~~ | **Decided (user):** deferred to the graphics milestone | |
| ~~R4-Q3~~ | **Decided (user):** expected to work. Test it, and support it if it does. | |
| ~~R4-Q4~~ | **Decided (user):** a separate milestone after graphics. Until then, node with Dawn's bindings is the wasm test environment. | |
