#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Compiles build/dxg_reserve.so (scripts/build.sh calls it inside WSL2). The interface header is Microsoft's (GPL-2.0 WITH
# Linux-syscall-note), so it is taken from its own repository, at a fixed revision, instead of being copied here.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."; mkdir -p build/dxg
REV=5cf9490c151001504dc61136137469d9ba4a69e1
SHA=00d7b0aaea43d0e2a1f4b06f4d3f55acd023ed17407567b5ec1552c99d54ccef
H=build/dxg/d3dkmthk.h
[ -f $H ] || curl -sSfL -o $H "https://raw.githubusercontent.com/microsoft/WSL2-Linux-Kernel/$REV/include/uapi/misc/d3dkmthk.h"
echo "$SHA  $H" | sha256sum -c --quiet - || { rm -f $H; echo "d3dkmthk.h is not the expected file" >&2; exit 1; }
gcc -O2 -Wall -shared -fPIC -Ibuild/dxg -o build/dxg_reserve.so wsl/dxg_reserve.c -ldl -lpthread
