#!/usr/bin/env bash
# Clone Patchwork++ at a pinned commit and build the baseline runner into work/thirdparty/build_pwpp.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$ROOT/work/thirdparty/patchwork-plusplus"
COMMIT=3e6903a1d5537a4cc2ace897b0bbb98a92d6014c
[[ -d "$SRC" ]] || git clone https://github.com/url-kaist/patchwork-plusplus.git "$SRC"
git -C "$SRC" fetch -q --depth 1 origin "$COMMIT" 2>/dev/null || true
git -C "$SRC" checkout -q "$COMMIT"
cmake -S "$ROOT/baselines/patchworkpp" -B "$ROOT/work/thirdparty/build_pwpp" -DPATCHWORK_SRC="$SRC"
cmake --build "$ROOT/work/thirdparty/build_pwpp" -j 16
