#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Step 3: compiles the engine, the image encoder and every GPU kernel into build/ (about 2 minutes).
#   JOBS=2 scripts/build.sh               with little RAM (each job takes 1 to 2 GB; the default is 4)
#   scripts/build.sh -DASYMARC_BENCH=ON   any CMake option can be added
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ASYMARC"; mkdir -p build/bin
ln -sf "$NEO_DIR/root/usr/bin/ocloc-26.44.1" build/bin/ocloc                # the kernels are compiled by the driver that will run them
PATH="$PWD/build/bin:$PATH" cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DASYMARC_LINK_JOBS="${JOBS:-4}" "$@"
PATH="$PWD/build/bin:$PATH" cmake --build build -j "${JOBS:-4}"
[ ! -e /dev/dxg ] || bash wsl/build.sh
echo "Step 3 done. Start it: scripts/serve.sh"
