# Third-party notices

Koi's source is under the zlib license (`LICENSE`). Builds of Koi contain
or link the following third-party software, each under its own license.

| Component | Used in | License |
|---|---|---|
| [Dawn](https://dawn.googlesource.com/dawn) (WebGPU implementation, incl. Tint) | Linked into every program built with `koicc` (native); Tint is used by the tests | BSD-3-Clause |
| [LLVM / Clang](https://llvm.org) 21.1.8 | Statically linked into `koi-device`; Clang's resource headers are installed with it | Apache-2.0 WITH LLVM-exception |
| [Zstandard](https://github.com/facebook/zstd) 1.5.7 | Statically linked into `koi-device` (needed by LLVM) | BSD-3-Clause |
| [ANGLE](https://chromium.googlesource.com/angle/angle) (`libEGL.dylib`, `libGLESv2.dylib` from Chrome for Testing 151) | Installed with Koi on macOS; loaded by programs that make OpenGL ES 2.0 contexts | BSD-3-Clause |
| [emdawnwebgpu](https://dawn.googlesource.com/dawn) (via Emscripten) | Linked into wasm programs | BSD-3-Clause |

Programs built with `koicc` therefore include Dawn and must carry Dawn's
BSD-3-Clause notice when distributed in binary form. The full license texts
are in each project's source distribution at the links above; release
packages of Koi will include them.
