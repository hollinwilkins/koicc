#!/usr/bin/env bash
# Downloads Koi's pinned build dependencies into a shared cache.
#   KOI_DEPS   cache directory (default: ~/.cache/koi-deps)
# Usage: tools/fetch-deps.sh [llvm] [zstd] [dawn] [wgpu] [vulkan] [d3d12] [d3d11] [emsdk] [node] [unity] [cmake] [angle] [arm64] [browsers]
#   (default: all but arm64 and browsers; cmake and angle only on macOS, d3d12
#   and d3d11 only on Linux).
#   `angle` (macOS only) takes ANGLE's libEGL.dylib
#   and libGLESv2.dylib, for OpenGL ES 2.0, from Chrome for Testing
#   $ANGLE_CHROME, the last release to ship them as libraries (Chrome links
#   ANGLE in from 152), into angle-<version>/. `wgpu` fetches wgpu-native's
#   release (headers and libraries; the tests run Koi's WebGPU backend on it
#   too) into wgpu-native-<version>/. `vulkan` fetches glslang (its release build: koicc compiles
#   Vulkan kernels' GLSL to SPIR-V with it, on macOS for --koi-emit's
#   generated files) and, on Linux, the Vulkan headers. `d3d12` (Linux
#   only, after `vulkan`) fetches DXC's release (koicc's link step compiles
#   HLSL to DXIL with its libdxcompiler) into dxc-<version>/, llvm-mingw
#   (whose widl turns D3D12's IDL into C headers) into llvm-mingw-<version>/,
#   and vkd3d-proton's source, which it builds with CMake
#   (tools/vkd3d-proton) into vkd3d-proton-<version>/: D3D12 on Vulkan as
#   Linux libraries, which Koi's D3D12 backend loads. `d3d11` (Linux only,
#   after `vulkan`) builds DXVK (D3D11 on Vulkan, tools/dxvk) with SDL3
#   beside it into dxvk-<version>/, and vkd3d's libvkd3d-shader (HLSL to
#   DXBC, tools/vkd3d-shader, with its patches) into
#   vkd3d-shader-<version>-p2/, with bison and flex from conda-forge for its
#   parsers. Linux x86_64
#   and macOS arm64 get their own builds of LLVM, Dawn and CMake. `cmake`
#   fetches a pinned CMake (macOS has no package manager by default) into
#   cmake-<version>/. `arm64` (Linux only) fetches qemu-user and an
#   AArch64 sysroot from the host's apt archive (Debian or Ubuntu; not
#   pinned) into arm64-cross/, for the SIMD tests. `browsers` fetches the current stable Chrome
#   and Firefox (not pinned: browser tests run on current stable) into
#   chrome-<version>/ and firefox-<version>/, with chrome-stable and
#   firefox-stable links to the newest.
set -euo pipefail

LLVM_VERSION=21.1.8
DXC_VERSION=1.10.2611
DXC_ASSET=linux_dxc_2026_11_25.x86_x64.tar.gz
LLVM_MINGW_VERSION=20261215
VKD3D_PROTON_VERSION=3.2
DXVK_VERSION=2.7.1
SDL3_VERSION=3.2.28
VKD3D_VERSION=2.2
# bison and flex for vkd3d-shader's parsers: conda-forge's Linux builds.
CONDA_FORGE=https://conda.anaconda.org/conda-forge/linux-64
CONDA_TOOLS="m4-1.4.21-hebe6cf0_0.conda bison-3.8.2-h59595ed_0.conda flex-2.6.4-h58526e2_1004.tar.bz2"
DAWN_TAG=v20261105.214757
DAWN_SHA=dfc836b2dea35488fd0488302b27cd47f0ffcec1
EMSDK_VERSION=7.0.4
ZSTD_VERSION=1.5.7
LIBXML2_VERSION=2.13.9
UNITY_VERSION=2.7.0
CMAKE_VERSION=4.2.3
VULKAN_HEADERS_VERSION=1.4.341
GLSLANG_VERSION=16.7.0
ANGLE_CHROME=151.0.7922.138
WGPU_NATIVE_VERSION=29.0.1.1

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) OS=linux; LLVM_ASSET=Linux-X64; DAWN_ASSET=ubuntu-latest; WGPU_ASSET=linux-x86_64 ;;
  Darwin-arm64) OS=macos; LLVM_ASSET=macOS-ARM64; DAWN_ASSET=macos-latest; WGPU_ASSET=macos-aarch64 ;;
  *) echo "unsupported host: $(uname -s) $(uname -m) (Linux x86_64 and macOS arm64 are)" >&2; exit 1 ;;
esac
JOBS="$(getconf _NPROCESSORS_ONLN)"
TOOLS="$(cd "$(dirname "$0")" && pwd)"

DEPS="${KOI_DEPS:-$HOME/.cache/koi-deps}"
mkdir -p "$DEPS"
# One at a time: runs at once (CI's, a local build's) share the cache and
# its .tmp directories. (Without flock, as on macOS, no lock.)
if command -v flock >/dev/null; then
  exec 9>"$DEPS/.lock"
  flock 9
fi
what=("$@")
if [ ${#what[@]} -eq 0 ]; then
  what=(llvm zstd dawn wgpu emsdk node unity)
  what+=(vulkan)
  [ "$OS" = linux ] && what+=(d3d12 d3d11)
  [ "$OS" = macos ] && what+=(cmake angle)
fi

have() { [ -e "$1/.complete" ]; }
done_() { touch "$1/.complete"; }

for w in "${what[@]}"; do
  case "$w" in
  llvm)
    d="$DEPS/llvm-$LLVM_VERSION"
    if ! have "$d" && [ ! -x "$d/bin/clang" ]; then
      echo "fetching LLVM $LLVM_VERSION (about 2 GB download, 11 GB unpacked)"
      tmp="$d.tmp"; rm -rf "$tmp"; mkdir -p "$tmp"
      curl -fsSL "https://github.com/llvm/llvm-project/releases/download/llvmorg-$LLVM_VERSION/LLVM-$LLVM_VERSION-$LLVM_ASSET.tar.xz" \
        | tar xJ -C "$tmp" --strip-components=1
      mv "$tmp" "$d"
    fi
    # The release's lld needs libxml2.so.2 (only for Windows manifests), which
    # newer distributions no longer ship. Build it into the release's lib/,
    # which lld finds through its $ORIGIN/../lib runpath.
    if [ "$OS" = linux ] && [ ! -e "$d/lib/libxml2.so.2" ]; then
      echo "building libxml2 $LIBXML2_VERSION for lld"
      src="$DEPS/libxml2-$LIBXML2_VERSION.src"; rm -rf "$src"; mkdir -p "$src"
      curl -fsSL "https://download.gnome.org/sources/libxml2/${LIBXML2_VERSION%.*}/libxml2-$LIBXML2_VERSION.tar.xz" \
        | tar xJ -C "$src" --strip-components=1
      cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
        -DLIBXML2_WITH_PYTHON=OFF -DLIBXML2_WITH_ICONV=OFF -DLIBXML2_WITH_LZMA=OFF -DLIBXML2_WITH_ZLIB=OFF \
        -DLIBXML2_WITH_ICU=OFF -DLIBXML2_WITH_TESTS=OFF -DLIBXML2_WITH_PROGRAMS=OFF >/dev/null
      make -s -C "$src/build" -j"$JOBS" >/dev/null 2>&1
      cp -P "$src/build"/libxml2.so.2* "$d/lib/"
      rm -rf "$src"
    fi
    "$d/bin/ld.lld" --version >/dev/null
    done_ "$d"; echo "llvm:  $d" ;;
  zstd)
    # LLVM's static libraries need a static libzstd; build one so koi-device
    # does not depend on a system package.
    d="$DEPS/zstd-$ZSTD_VERSION"
    if ! have "$d"; then
      echo "building zstd $ZSTD_VERSION"
      tmp="$d.src"; rm -rf "$tmp" "$d"; mkdir -p "$tmp"
      curl -fsSL "https://github.com/facebook/zstd/releases/download/v$ZSTD_VERSION/zstd-$ZSTD_VERSION.tar.gz" \
        | tar xz -C "$tmp" --strip-components=1
      make -s -C "$tmp/lib" -j"$JOBS" libzstd.a CFLAGS="-O2 -fPIC" >/dev/null
      mkdir -p "$d/lib" "$d/include"
      cp "$tmp/lib/libzstd.a" "$d/lib/"
      cp "$tmp/lib/zstd.h" "$tmp/lib/zstd_errors.h" "$tmp/lib/zdict.h" "$d/include/"
      rm -rf "$tmp"
    fi
    done_ "$d"; echo "zstd:  $d" ;;
  dawn)
    d="$DEPS/dawn-$DAWN_TAG"
    if ! have "$d" && [ ! -f "$d/lib64/libwebgpu_dawn.a" ] && [ ! -f "$d/lib/libwebgpu_dawn.a" ]; then
      echo "fetching Dawn $DAWN_TAG"
      tmp="$d.tmp"; rm -rf "$tmp"; mkdir -p "$tmp"
      curl -fsSL "https://github.com/google/dawn/releases/download/$DAWN_TAG/Dawn-$DAWN_SHA-$DAWN_ASSET-Release.tar.gz" \
        | tar xz -C "$tmp" --strip-components=1
      mv "$tmp" "$d"
    fi
    done_ "$d"; echo "dawn:  $d" ;;
  vulkan)
    d="$DEPS/vulkan-headers-$VULKAN_HEADERS_VERSION"
    if ! have "$d"; then
      echo "fetching the Vulkan headers $VULKAN_HEADERS_VERSION"
      tmp="$d.tmp"; rm -rf "$tmp"; mkdir -p "$tmp"
      curl -fsSL "https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/v$VULKAN_HEADERS_VERSION.tar.gz" \
        | tar xz -C "$tmp" --strip-components=1
      rm -rf "$d"; mkdir -p "$d"; mv "$tmp/include" "$d/include"; cp "$tmp/LICENSE.md" "$d/"; rm -rf "$tmp"; done_ "$d"
    fi
    echo "vulkan headers: $d"
    d="$DEPS/glslang-$GLSLANG_VERSION"
    if ! have "$d"; then
      echo "fetching glslang $GLSLANG_VERSION"
      tmp="$d.tmp"; rm -rf "$tmp"; mkdir -p "$tmp"
      asset=linux-x86_64; [ "$OS" = macos ] && asset=macos-universal
      curl -fsSL "https://github.com/KhronosGroup/glslang/releases/download/$GLSLANG_VERSION/glslang-$GLSLANG_VERSION-$asset-release.tar.gz" \
        | tar xz -C "$tmp"
      rm -rf "$d"; mv "$tmp" "$d"; done_ "$d"
    fi
    echo "glslang: $d" ;;
  d3d12)
    [ "$OS" = linux ] || { echo "d3d12: Linux only (D3D12 on Windows comes with a later milestone)" >&2; exit 1; }
    d="$DEPS/dxc-$DXC_VERSION"
    if ! have "$d"; then
      echo "fetching DXC $DXC_VERSION"
      tmp="$d.tmp"; rm -rf "$tmp"; mkdir -p "$tmp"
      curl -fsSL "https://github.com/microsoft/DirectXShaderCompiler/releases/download/v$DXC_VERSION/$DXC_ASSET" \
        | tar xz -C "$tmp"
      rm -rf "$d"; mv "$tmp" "$d"; done_ "$d"
    fi
    echo "dxc: $d"
    mingw="$DEPS/llvm-mingw-$LLVM_MINGW_VERSION"
    if ! have "$mingw"; then
      echo "fetching llvm-mingw $LLVM_MINGW_VERSION (about 85 MB download)"
      tmp="$mingw.tmp"; rm -rf "$tmp"; mkdir -p "$tmp"
      curl -fsSL "https://github.com/mstorsjo/llvm-mingw/releases/download/$LLVM_MINGW_VERSION/llvm-mingw-$LLVM_MINGW_VERSION-ucrt-ubuntu-22.04-x86_64.tar.xz" \
        | tar xJ -C "$tmp" --strip-components=1
      rm -rf "$mingw"; mv "$tmp" "$mingw"; done_ "$mingw"
    fi
    echo "llvm-mingw: $mingw"
    d="$DEPS/vkd3d-proton-$VKD3D_PROTON_VERSION"
    if ! have "$d"; then
      glslang="$DEPS/glslang-$GLSLANG_VERSION/bin/glslang"
      [ -x "$glslang" ] || { echo "d3d12: needs glslang (tools/fetch-deps.sh vulkan)" >&2; exit 1; }
      echo "building vkd3d-proton $VKD3D_PROTON_VERSION"
      src="$d.src"; rm -rf "$src" "$d.build" "$d"
      git clone -q --depth 1 --branch "v$VKD3D_PROTON_VERSION" --recurse-submodules --shallow-submodules \
        https://github.com/HansKristian-Work/vkd3d-proton.git "$src" 2>/dev/null
      gen=; command -v ninja >/dev/null && gen="-G Ninja"
      cmake -S "$TOOLS/vkd3d-proton" -B "$d.build" $gen -DCMAKE_BUILD_TYPE=Release \
        -DVKD3D_SOURCE="$src" -DVKD3D_VERSION="$VKD3D_PROTON_VERSION.0" \
        -DWIDL="$mingw/bin/x86_64-w64-mingw32-widl" -DGLSLANG="$glslang" -DCMAKE_INSTALL_PREFIX="$d" >/dev/null
      cmake --build "$d.build" -j"$JOBS" >/dev/null
      cmake --install "$d.build" >/dev/null
      rm -rf "$src" "$d.build"; done_ "$d"
    fi
    echo "vkd3d-proton: $d" ;;
  d3d11)
    [ "$OS" = linux ] || { echo "d3d11: Linux only (D3D11 on Windows comes with a later milestone)" >&2; exit 1; }
    glslang="$DEPS/glslang-$GLSLANG_VERSION/bin/glslang"
    vkh="$DEPS/vulkan-headers-$VULKAN_HEADERS_VERSION/include"
    [ -x "$glslang" ] && [ -d "$vkh" ] || { echo "d3d11: needs glslang and the Vulkan headers (tools/fetch-deps.sh vulkan)" >&2; exit 1; }
    gen=; command -v ninja >/dev/null && gen="-G Ninja"
    d="$DEPS/dxvk-$DXVK_VERSION"
    v="$DEPS/vkd3d-shader-$VKD3D_VERSION-p2" # (-p2: with tools/vkd3d-shader's patches, and no traces)
    if ! have "$d" || ! have "$v"; then
      work="$DEPS/d3d11.tmp"; rm -rf "$work"; mkdir -p "$work"
      echo "building SDL3 $SDL3_VERSION (headers, and the library DXVK loads)"
      git clone -q --depth 1 --branch "release-$SDL3_VERSION" https://github.com/libsdl-org/SDL.git "$work/sdl" 2>/dev/null
      # A console build: DXVK's DXGI needs a window system only to start, and
      # SDL's offscreen video driver is enough for that.
      cmake -S "$work/sdl" -B "$work/sdl.build" $gen -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$work/sdl.inst" \
        -DCMAKE_INSTALL_LIBDIR=lib -DSDL_UNIX_CONSOLE_BUILD=ON -DSDL_TESTS=OFF -DSDL_EXAMPLES=OFF -DSDL_AUDIO=OFF \
        -DSDL_X11=OFF -DSDL_WAYLAND=OFF -DSDL_KMSDRM=OFF -DSDL_OPENGL=OFF -DSDL_OPENGLES=OFF >/dev/null
      cmake --build "$work/sdl.build" -j"$JOBS" >/dev/null
      cmake --install "$work/sdl.build" >/dev/null
      echo "fetching DXVK $DXVK_VERSION"
      git clone -q --depth 1 --branch "v$DXVK_VERSION" --recurse-submodules --shallow-submodules \
        https://github.com/doitsujin/dxvk.git "$work/dxvk" 2>/dev/null
      if ! have "$d"; then
        echo "building DXVK $DXVK_VERSION"
        rm -rf "$d"
        cmake -S "$TOOLS/dxvk" -B "$work/dxvk.build" $gen -DCMAKE_BUILD_TYPE=Release -DDXVK_SOURCE="$work/dxvk" \
          -DDXVK_VERSION="$DXVK_VERSION" -DSDL3_INCLUDE="$work/sdl.inst/include" -DGLSLANG="$glslang" \
          -DCMAKE_INSTALL_PREFIX="$d" >/dev/null
        cmake --build "$work/dxvk.build" -j"$JOBS" >/dev/null
        cmake --install "$work/dxvk.build" >/dev/null
        cp -P "$work/sdl.inst/lib"/libSDL3.so* "$d/lib/"
        cp "$work/dxvk/LICENSE" "$d/LICENSE"; cp "$work/sdl/LICENSE.txt" "$d/LICENSE.SDL3"
        done_ "$d"
      fi
      if ! have "$v"; then
        echo "fetching vkd3d $VKD3D_VERSION and bison and flex"
        mkdir -p "$work/tools" "$work/vkd3d"
        for p in $CONDA_TOOLS; do
          curl -fsSL -o "$work/$p" "$CONDA_FORGE/$p"
          case "$p" in
            *.conda) python3 -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$work/$p" "$work/c"
                     zstd -qdc "$work/c"/pkg-*.tar.zst | tar x -C "$work/tools"; rm -rf "$work/c" ;;
            *) tar xjf "$work/$p" -C "$work/tools" ;;
          esac
        done
        curl -fsSL "https://dl.winehq.org/vkd3d/source/vkd3d-$VKD3D_VERSION.tar.xz" | tar xJ -C "$work/vkd3d" --strip-components=1
        # Koi's fixes: vkd3d-shader 2.2 vectorizes casts of one value to different types into one.
        for p in "$TOOLS"/vkd3d-shader/*.patch; do (cd "$work/vkd3d" && git apply "$p"); done
        echo "building vkd3d-shader $VKD3D_VERSION"
        rm -rf "$v"
        M4="$work/tools/bin/m4" BISON_PKGDATADIR="$work/tools/share/bison" \
          cmake -S "$TOOLS/vkd3d-shader" -B "$work/vkd3d.build" $gen -DCMAKE_BUILD_TYPE=Release \
          -DVKD3D_SOURCE="$work/vkd3d" -DVKD3D_VERSION="$VKD3D_VERSION" -DSPIRV_HEADERS="$work/dxvk/include/spirv/include" \
          -DVULKAN_HEADERS="$vkh" -DBISON="$work/tools/bin/bison" -DFLEX="$work/tools/bin/flex" \
          -DCMAKE_INSTALL_PREFIX="$v" >/dev/null
        M4="$work/tools/bin/m4" BISON_PKGDATADIR="$work/tools/share/bison" cmake --build "$work/vkd3d.build" -j"$JOBS" >/dev/null
        cmake --install "$work/vkd3d.build" >/dev/null
        cp "$work/vkd3d/COPYING" "$v/COPYING"
        done_ "$v"
      fi
      rm -rf "$work"
    fi
    echo "dxvk: $d"
    echo "vkd3d-shader: $v" ;;
  emsdk)
    d="$DEPS/emsdk-$EMSDK_VERSION"
    if ! have "$d"; then
      [ -d "$d" ] || git clone -q https://github.com/emscripten-core/emsdk.git "$d"
      # emsdk needs Python 3.10 or newer; macOS's python3 is older.
      if [ -z "${EMSDK_PYTHON:-}" ]; then
        for py in python3 python3.14 python3.13 python3.12 python3.11 python3.10 /opt/homebrew/bin/python3; do
          if command -v "$py" >/dev/null && "$py" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
            export EMSDK_PYTHON="$(command -v "$py")"; break
          fi
        done
        [ -n "${EMSDK_PYTHON:-}" ] || { echo "emsdk: needs Python 3.10 or newer" >&2; exit 1; }
      fi
      (cd "$d" && ./emsdk install "$EMSDK_VERSION" >/dev/null && ./emsdk activate "$EMSDK_VERSION" >/dev/null)
    fi
    done_ "$d"; echo "emsdk: $d" ;;
  wgpu)
    d="$DEPS/wgpu-native-$WGPU_NATIVE_VERSION"
    if ! have "$d"; then
      echo "fetching wgpu-native $WGPU_NATIVE_VERSION"
      tmp="$d.tmp"; rm -rf "$tmp" "$d"; mkdir -p "$tmp"
      curl -fsSL "https://github.com/gfx-rs/wgpu-native/releases/download/v$WGPU_NATIVE_VERSION/wgpu-$WGPU_ASSET-release.zip" \
        -o "$tmp/wgpu.zip"
      (cd "$tmp" && unzip -q wgpu.zip && rm wgpu.zip)
      mv "$tmp" "$d"; done_ "$d"
    fi
    echo "wgpu-native: $d" ;;
  node)
    # Dawn's node bindings, used to run wasm tests without a browser.
    d="$DEPS/node-webgpu"
    if ! have "$d"; then
      mkdir -p "$d"
      npm_bin="$(ls -d "$DEPS"/emsdk-$EMSDK_VERSION/node/*/bin | head -1)"
      (cd "$d" && PATH="$npm_bin:$PATH" npm init -y >/dev/null && PATH="$npm_bin:$PATH" npm install --silent webgpu@0.6.2)
    fi
    done_ "$d"; echo "node:  $d" ;;
  unity)
    d="$DEPS/unity-$UNITY_VERSION"
    if ! have "$d"; then
      echo "fetching Unity $UNITY_VERSION"
      tmp="$d.tmp"; rm -rf "$tmp"; mkdir -p "$tmp"
      curl -fsSL "https://github.com/ThrowTheSwitch/Unity/archive/refs/tags/v$UNITY_VERSION.tar.gz" \
        | tar xz -C "$tmp" --strip-components=1
      rm -rf "$d"; mv "$tmp" "$d"; done_ "$d"
    fi
    echo "unity: $d" ;;
  cmake)
    d="$DEPS/cmake-$CMAKE_VERSION"
    if ! have "$d"; then
      echo "fetching CMake $CMAKE_VERSION"
      if [ "$OS" = macos ]; then a="macos-universal"; else a="linux-x86_64"; fi
      tmp="$d.tmp"; rm -rf "$tmp"; mkdir -p "$tmp"
      curl -fsSL "https://github.com/Kitware/CMake/releases/download/v$CMAKE_VERSION/cmake-$CMAKE_VERSION-$a.tar.gz" \
        | tar xz -C "$tmp" --strip-components=1
      # One bin/ on both systems (macOS's is inside CMake.app).
      [ -d "$tmp/CMake.app" ] && ln -s CMake.app/Contents/bin "$tmp/bin"
      rm -rf "$d"; mv "$tmp" "$d"; done_ "$d"
    fi
    echo "cmake: $d/bin/cmake" ;;
  arm64)
    [ "$OS" = linux ] || { echo "arm64: Linux only (macOS runs AArch64 natively)" >&2; exit 1; }
    # qemu-aarch64 and libc/libgcc for AArch64, unpacked without root: the
    # SIMD tests build static AArch64 programs with the pinned Clang and run
    # them under qemu-user.
    d="$DEPS/arm64-cross"
    if ! have "$d"; then
      command -v apt-get >/dev/null || { echo "arm64: needs apt-get (Debian or Ubuntu)" >&2; exit 1; }
      gccv="$(apt-cache pkgnames libgcc- | sed -n 's/^libgcc-\([0-9]*\)-dev-arm64-cross$/\1/p' | sort -n | tail -1)"
      [ -n "$gccv" ] || { echo "arm64: no libgcc-*-dev-arm64-cross package" >&2; exit 1; }
      echo "fetching qemu-user and an AArch64 sysroot (libgcc $gccv)"
      tmp="$d.tmp"; rm -rf "$tmp"; mkdir -p "$tmp/debs"
      (cd "$tmp/debs" && apt-get download -q qemu-user libc6-arm64-cross libc6-dev-arm64-cross \
         linux-libc-dev-arm64-cross "libgcc-$gccv-dev-arm64-cross" libgcc-s1-arm64-cross)
      for deb in "$tmp"/debs/*.deb; do dpkg -x "$deb" "$tmp/root"; done
      rm -rf "$tmp/debs"
      ln -sfn "$gccv" "$tmp/root/usr/lib/gcc-cross/aarch64-linux-gnu/current"
      rm -rf "$d"; mv "$tmp" "$d"; done_ "$d"
    fi
    echo "arm64: $d" ;;
  angle)
    [ "$OS" = macos ] || { echo "angle: macOS only (Linux uses the system's OpenGL ES)" >&2; exit 1; }
    d="$DEPS/angle-$ANGLE_CHROME"
    if ! have "$d"; then
      echo "fetching ANGLE from Chrome for Testing $ANGLE_CHROME (about 200 MB download)"
      tmp="$d.tmp"; rm -rf "$tmp"; mkdir -p "$tmp"
      curl -fsSL -o "$tmp/chrome.zip" \
        "https://storage.googleapis.com/chrome-for-testing-public/$ANGLE_CHROME/mac-arm64/chrome-mac-arm64.zip"
      (cd "$tmp" && unzip -q chrome.zip '*/Libraries/libEGL.dylib' '*/Libraries/libGLESv2.dylib' &&
         find . -name 'lib*.dylib' -exec mv {} . \; && rm -rf chrome.zip chrome-mac-arm64)
      [ -f "$tmp/libEGL.dylib" ] && [ -f "$tmp/libGLESv2.dylib" ] || { echo "angle: libraries not found" >&2; exit 1; }
      rm -rf "$d"; mv "$tmp" "$d"; done_ "$d"
    fi
    echo "angle: $d" ;;
  browsers)
    [ "$OS" = linux ] || { echo "browsers: Linux only for now" >&2; exit 1; }
    v="$(curl -fsSL 'https://versionhistory.googleapis.com/v1/chrome/platforms/linux/channels/stable/versions' \
         | sed -n 's/.*"version": "\([0-9.]*\)".*/\1/p' | sed -n 1p)"
    [ -n "$v" ] || { echo "cannot find the current stable Chrome version" >&2; exit 1; }
    d="$DEPS/chrome-$v"
    if ! have "$d"; then
      echo "fetching Chrome $v"
      tmp="$d.tmp"; rm -rf "$tmp"; mkdir -p "$tmp"
      curl -fsSL -o "$tmp/chrome.deb" https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb
      (cd "$tmp" && ar x chrome.deb data.tar.xz && tar xJf data.tar.xz ./opt/google/chrome && rm -f chrome.deb data.tar.xz)
      # The SUID sandbox helper cannot work unpacked without root; the tests
      # run Chrome with --no-sandbox (tests/runner.py).
      rm -f "$tmp/opt/google/chrome/chrome-sandbox"
      got="$("$tmp/opt/google/chrome/chrome" --version | sed 's/[^0-9.]//g')"
      [ "$got" = "$v" ] || echo "note: downloaded Chrome $got (version list said $v)" >&2
      rm -rf "$d"; mv "$tmp" "$d"; done_ "$d"
    fi
    ln -sfn "chrome-$v" "$DEPS/chrome-stable"
    echo "chrome: $d"
    url="$(curl -fsSI 'https://download.mozilla.org/?product=firefox-latest-ssl&os=linux64&lang=en-US' \
           | sed -n 's/^[Ll]ocation: *\([^[:space:]]*\).*/\1/p')"
    v="$(printf '%s' "$url" | sed -n 's|.*/releases/\([^/]*\)/.*|\1|p')"
    [ -n "$v" ] || { echo "cannot find the current stable Firefox version" >&2; exit 1; }
    d="$DEPS/firefox-$v"
    if ! have "$d"; then
      echo "fetching Firefox $v"
      tmp="$d.tmp"; rm -rf "$tmp"; mkdir -p "$tmp"
      curl -fsSL "$url" | tar xJ -C "$tmp" --strip-components=1
      rm -rf "$d"; mv "$tmp" "$d"; done_ "$d"
    fi
    ln -sfn "firefox-$v" "$DEPS/firefox-stable"
    echo "firefox: $d" ;;
  *) echo "unknown dependency: $w" >&2; exit 2 ;;
  esac
done
