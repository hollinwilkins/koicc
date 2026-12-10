# C/WebGPU Unified Architecture (CWUA)

> **Renamed:** CWUA was renamed to Koi in M19. This document is history and keeps the old name; see the [plan](../planning/plan.md#m19-rename-to-koi).

C/WebGPU Unified Architecture (CWUA) is a programming model for C programs that execute on the CPU and GPU. It is roughly based on NVIDIA's Compute Unified Device Architecture (CUDA). Users write programs in C, and specify whether functions execute on the CPU or GPU as compute/fragment/vertex shaders.

- Target C version is 11, which allows us to use thread locals.
- Programmer should configure and initialize the WebGPU runtime, then set the CWUA runtime using thread local contexts.
- A single source file defines both the CPU and GPU code.
- LLVM converts the GPU functions into WebGPU source that can be used by the host.
- LLVM converts calls to GPU functions into appropriate draw/compute dispatches.
