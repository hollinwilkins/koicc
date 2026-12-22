#!/usr/bin/env bash
# Downloads Koi's pinned build dependencies into a shared cache.
#   KOI_DEPS   cache directory (default: ~/.cache/koi-deps)
# Usage: tools/fetch-deps.sh [llvm] [zstd] [dawn] [wgpu] [vulkan] [emsdk] [node] [unity] [cmake] [angle] [arm64] [browsers]
#   (default: all but arm64 and browsers; cmake and angle only on macOS).
#   `angle` (macOS only) takes ANGLE's libEGL.dylib
#   and libGLESv2.dylib, for OpenGL ES 2.0, from Chrome for Testing
#   $ANGLE_CHROME, the last release to ship them as libraries (Chrome links
#   ANGLE in from 152), into angle-<version>/. `wgpu` fetches wgpu-native's
#   release (headers and libraries; the tests run Koi's WebGPU backend on it
#   too) into wgpu-native-<version>/. `vulkan` fetches glslang (its release build: koicc compiles
#   Vulkan kernels' GLSL to SPIR-V with it, on macOS for --koi-emit's
#   generated files) and, on Linux, the Vulkan headers. Linux x86_64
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
    if [ "$OS" = linux ] && ! have "$d"; then
      echo "fetching the Vulkan headers $VULKAN_HEADERS_VERSION"
      tmp="$d.tmp"; rm -rf "$tmp"; mkdir -p "$tmp"
      curl -fsSL "https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/v$VULKAN_HEADERS_VERSION.tar.gz" \
        | tar xz -C "$tmp" --strip-components=1
      rm -rf "$d"; mkdir -p "$d"; mv "$tmp/include" "$d/include"; cp "$tmp/LICENSE.md" "$d/"; rm -rf "$tmp"; done_ "$d"
    fi
    [ "$OS" = linux ] && echo "vulkan headers: $d"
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
