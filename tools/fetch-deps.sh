#!/usr/bin/env bash
# Downloads CWUA's pinned build dependencies into a shared cache.
#   CWUA_DEPS   cache directory (default: ~/.cache/cwua-deps)
# Usage: tools/fetch-deps.sh [llvm] [zstd] [dawn] [emsdk] [node]   (default: all)
set -euo pipefail

LLVM_VERSION=21.1.8
DAWN_TAG=v20261105.214757
DAWN_SHA=dfc836b2dea35488fd0488302b27cd47f0ffcec1
EMSDK_VERSION=7.0.4
ZSTD_VERSION=1.5.7

DEPS="${CWUA_DEPS:-$HOME/.cache/cwua-deps}"
mkdir -p "$DEPS"
what=("$@")
[ ${#what[@]} -eq 0 ] && what=(llvm zstd dawn emsdk node)

have() { [ -e "$1/.complete" ]; }
done_() { touch "$1/.complete"; }

for w in "${what[@]}"; do
  case "$w" in
  llvm)
    d="$DEPS/llvm-$LLVM_VERSION"
    if ! have "$d" && [ ! -x "$d/bin/clang" ]; then
      echo "fetching LLVM $LLVM_VERSION (about 2 GB download, 11 GB unpacked)"
      tmp="$d.tmp"; rm -rf "$tmp"; mkdir -p "$tmp"
      curl -fsSL "https://github.com/llvm/llvm-project/releases/download/llvmorg-$LLVM_VERSION/LLVM-$LLVM_VERSION-Linux-X64.tar.xz" \
        | tar xJ -C "$tmp" --strip-components=1
      mv "$tmp" "$d"
    fi
    # The release's lld links against libxml2.so.2; newer distributions ship
    # only libxml2.so.16, which provides the same functions. cwua-device is
    # linked through this wrapper (lld only uses libxml2 for Windows manifests).
    w_="$d/cwua-ld"; mkdir -p "$w_"
    if ! ldconfig -p | grep -q 'libxml2.so.2 '; then
      sys="$(ldconfig -p | awk '/libxml2.so.[0-9]+ .*x86-64/ {print $NF; exit}')"
      [ -n "$sys" ] && ln -sf "$sys" "$w_/libxml2.so.2"
    fi
    cat > "$w_/ld.lld" <<WRAP
#!/bin/sh
err=\$(mktemp)
LD_LIBRARY_PATH="$w_\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}" "$d/bin/ld.lld" "\$@" 2>"\$err"
rc=\$?
grep -v 'no version information available' "\$err" >&2
rm -f "\$err"
exit \$rc
WRAP
    chmod +x "$w_/ld.lld"
    done_ "$d"; echo "llvm:  $d" ;;
  zstd)
    # LLVM's static libraries need a static libzstd; build one so cwua-device
    # does not depend on a system package.
    d="$DEPS/zstd-$ZSTD_VERSION"
    if ! have "$d"; then
      echo "building zstd $ZSTD_VERSION"
      tmp="$d.src"; rm -rf "$tmp" "$d"; mkdir -p "$tmp"
      curl -fsSL "https://github.com/facebook/zstd/releases/download/v$ZSTD_VERSION/zstd-$ZSTD_VERSION.tar.gz" \
        | tar xz -C "$tmp" --strip-components=1
      make -s -C "$tmp/lib" -j"$(nproc)" libzstd.a CFLAGS="-O2 -fPIC" >/dev/null
      mkdir -p "$d/lib" "$d/include"
      cp "$tmp/lib/libzstd.a" "$d/lib/"
      cp "$tmp/lib/zstd.h" "$tmp/lib/zstd_errors.h" "$tmp/lib/zdict.h" "$d/include/"
      rm -rf "$tmp"
    fi
    done_ "$d"; echo "zstd:  $d" ;;
  dawn)
    d="$DEPS/dawn-$DAWN_TAG"
    if ! have "$d" && [ ! -f "$d/lib64/libwebgpu_dawn.a" ]; then
      echo "fetching Dawn $DAWN_TAG"
      tmp="$d.tmp"; rm -rf "$tmp"; mkdir -p "$tmp"
      curl -fsSL "https://github.com/google/dawn/releases/download/$DAWN_TAG/Dawn-$DAWN_SHA-ubuntu-latest-Release.tar.gz" \
        | tar xz -C "$tmp" --strip-components=1
      mv "$tmp" "$d"
    fi
    done_ "$d"; echo "dawn:  $d" ;;
  emsdk)
    d="$DEPS/emsdk-$EMSDK_VERSION"
    if ! have "$d"; then
      [ -d "$d" ] || git clone -q https://github.com/emscripten-core/emsdk.git "$d"
      (cd "$d" && ./emsdk install "$EMSDK_VERSION" >/dev/null && ./emsdk activate "$EMSDK_VERSION" >/dev/null)
    fi
    done_ "$d"; echo "emsdk: $d" ;;
  node)
    # Dawn's node bindings, used to run wasm tests without a browser.
    d="$DEPS/node-webgpu"
    if ! have "$d"; then
      mkdir -p "$d"
      npm_bin="$(ls -d "$DEPS"/emsdk-$EMSDK_VERSION/node/*/bin | head -1)"
      (cd "$d" && PATH="$npm_bin:$PATH" npm init -y >/dev/null && PATH="$npm_bin:$PATH" npm install --silent webgpu@0.6.2)
    fi
    done_ "$d"; echo "node:  $d" ;;
  *) echo "unknown dependency: $w" >&2; exit 2 ;;
  esac
done
