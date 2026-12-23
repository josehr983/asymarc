#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Runs a command with everything the engine needs around it:
#   scripts/gpu.sh .venv/bin/python tests/test_engine.py   |   scripts/gpu.sh build/pfbench
source "$(dirname "${BASH_SOURCE[0]}")/env.sh" || exit 1
if [ -e /dev/dxg ] && [ -f "$ASYMARC/build/dxg_reserve.so" ]; then export DisableDeepBind=1 LD_PRELOAD="$ASYMARC/build/dxg_reserve.so"; fi   # docs/wsl2.md
exec "$@"
