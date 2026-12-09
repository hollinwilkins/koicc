# Third-party notices

CWUA's source is under the zlib license (`LICENSE`). Builds of CWUA contain
or link the following third-party software, each under its own license.

| Component | Used in | License |
|---|---|---|
| [Dawn](https://dawn.googlesource.com/dawn) (WebGPU implementation, incl. Tint) | Linked into every program built with `cwuacc` (native); Tint is used by the tests | BSD-3-Clause |
| [LLVM / Clang](https://llvm.org) 21.1.8 | Statically linked into `cwua-device`; Clang's resource headers are installed with it | Apache-2.0 WITH LLVM-exception |
| [Zstandard](https://github.com/facebook/zstd) 1.5.7 | Statically linked into `cwua-device` (needed by LLVM) | BSD-3-Clause |
| [emdawnwebgpu](https://dawn.googlesource.com/dawn) (via Emscripten) | Linked into wasm programs | BSD-3-Clause |

Programs built with `cwuacc` therefore include Dawn and must carry Dawn's
BSD-3-Clause notice when distributed in binary form. The full license texts
are in each project's source distribution at the links above; release
packages of CWUA will include them.
