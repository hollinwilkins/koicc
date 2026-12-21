#!/usr/bin/env bash
# Copies what programs need to use Koi at run time into the hw submodule
# (github.com/hollinwilkins/hw): koi.h at its top level, beside hw's other
# headers, and the runtime files for builds without koicc (runtime/koi.c,
# runtime/koi.m) in its koi/. Commits that to hw's main and pushes it, then
# commits the submodule's new commit here.
# Run it on main after each merge, before pushing main: hw's commit is on
# GitHub before koicc's main points at it.
#
# Usage: tools/sync-hw.sh [--no-push]
#   --no-push   commit in both repositories but push neither (to look first)
#   KOI_SYNC_TRAILER   lines appended to both commit messages (optional)
#
# The copies carry hw's license convention (an SPDX line at the top and,
# in koi.h, the Zlib license at the end); their code is koicc's unchanged.
# hw's koi.h and koi/ are only ever written by this script: edit Koi here,
# not in hw.
set -euo pipefail

push=1
for a in "$@"; do
  case "$a" in
    --no-push) push=0 ;;
    *) echo "usage: tools/sync-hw.sh [--no-push]" >&2; exit 2 ;;
  esac
done

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
hw="$root/dependencies/hw"
cd "$root"
[ "$(git rev-parse --abbrev-ref HEAD)" = main ] || { echo "sync-hw: run it on main (after the merge)" >&2; exit 1; }
[ -z "$(git status --porcelain --ignore-submodules=all)" ] || { echo "sync-hw: koicc has uncommitted changes" >&2; exit 1; }
[ -e "$hw/.git" ] || git submodule update -q --init dependencies/hw

# hw's main as it is on GitHub, with nothing of ours left over.
git -C "$hw" fetch -q origin main
[ -z "$(git -C "$hw" status --porcelain)" ] || { echo "sync-hw: $hw has uncommitted changes" >&2; exit 1; }
git -C "$hw" checkout -q -B main origin/main

spdx='// Copyright (C) 2026 Hollin Wilkins
// SPDX-License-Identifier: Zlib
'
mkdir -p "$hw/koi"
{
  printf '%s\n' "$spdx"
  cat koi.h
  printf '\n#ifndef KOI_LICENSE\n#define KOI_LICENSE\n\n/*\nZlib License\n\n'
  cat LICENSE
  printf '*/\n\n#endif // KOI_LICENSE\n'
} > "$hw/koi.h"
for f in koi.c koi.m; do
  { printf '%s\n' "$spdx"; cat "runtime/$f"; } > "$hw/koi/$f"
done
# hw's README lists its libraries: Koi's entry, once.
if ! grep -q '(./koi.h)' "$hw/README.md"; then
  python3 - "$hw/README.md" <<'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
anchor = "- [hw_strbuf.h](./hw_strbuf.h) - basic string buffer"
entry = ("- [koi.h](./koi.h) - [Koi](https://github.com/hollinwilkins/koicc): C for GPUs (WebGPU, Vulkan, "
         "Metal, OpenGL ES 2.0 and the CPU), copied from koicc. Programs built without `koicc` also compile "
         "[koi/koi.c](./koi/koi.c) ([koi/koi.m](./koi/koi.m) on macOS with Metal), with this directory on the "
         "include path")
if anchor not in s:
    sys.exit("sync-hw: hw's README has no hw_strbuf.h entry to put Koi's after")
open(p, "w").write(s.replace(anchor, anchor + "\n" + entry, 1))
EOF
fi

git -C "$hw" add koi.h koi README.md
if git -C "$hw" diff --cached --quiet; then
  echo "sync-hw: hw's Koi files are already koicc $(git rev-parse --short HEAD)'s"
else
  msg="Koi from koicc $(git rev-parse --short HEAD)

koi.h, koi/koi.c and koi/koi.m as of koicc's $(git rev-parse HEAD)
($(git log -1 --format=%s))."
  [ -n "${KOI_SYNC_TRAILER:-}" ] && msg="$msg

$KOI_SYNC_TRAILER"
  git -C "$hw" commit -q -m "$msg"
  [ "$push" = 1 ] && git -C "$hw" push -q origin main
fi

git add dependencies/hw
if git diff --cached --quiet; then
  echo "sync-hw: dependencies/hw is already hw's $(git -C "$hw" rev-parse --short HEAD)"
else
  msg="dependencies/hw: hw $(git -C "$hw" rev-parse --short HEAD), with Koi's files from this main"
  [ -n "${KOI_SYNC_TRAILER:-}" ] && msg="$msg

$KOI_SYNC_TRAILER"
  git commit -q -m "$msg"
  echo "sync-hw: committed; push koicc's main$([ "$push" = 1 ] || echo ' (and hw'"'"'s main)')"
fi
