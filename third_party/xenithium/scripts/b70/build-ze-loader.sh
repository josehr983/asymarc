#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech
#
# build-ze-loader.sh - OPTIONAL: build the Level Zero loader v1.34.0 (the one our numbers ran with) into a folder.
# No sudo, nothing installed. env-neo.sh picks it up from $HOME/ze-loader-1.34.0 by itself (or set ZE_LOADER_DIR).
# Without it the system loader is used (Xenithium's install-deps.sh pins 1.32; it honours ZE_ENABLE_ALT_DRIVERS, but
# our measurements were not made with it).
#
# Usage: scripts/b70/build-ze-loader.sh          (needs git, cmake, ninja, a C++ compiler)
set -euo pipefail
ZE_LOADER_DIR=$(realpath -m "${ZE_LOADER_DIR:-$HOME/ze-loader-1.34.0}")
SRC=${ZE_LOADER_DIR}.src
[ -d "$SRC" ] || git clone --depth 1 --branch v1.34.0 https://github.com/oneapi-src/level-zero.git "$SRC"
cmake -S "$SRC" -B "$SRC/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ZE_LOADER_DIR" \
  -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$SRC/build" -j "$(nproc)"
cmake --install "$SRC/build"
ls "$ZE_LOADER_DIR"/lib/libze_loader.so.1*
[ "$ZE_LOADER_DIR" = "$HOME/ze-loader-1.34.0" ] || echo "not the default folder: export ZE_LOADER_DIR=$ZE_LOADER_DIR in every shell that builds or serves"
