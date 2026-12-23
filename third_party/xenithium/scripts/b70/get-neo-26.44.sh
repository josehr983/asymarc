#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nxtlvltech
#
# get-neo-26.44.sh - fetch Intel's compute-runtime 26.44.40734.8 (+ IGC 2.43.9, gmmlib 22.10.2) release .debs, check
# their sha256, and UNPACK them into a folder. Nothing is installed: no sudo, no apt, no system file changes. Only a
# process that sources env-neo.sh (and its children) uses this driver; everything else keeps the system one.
#
# Usage: NEO_DIR=$HOME/neo-26.44.40734.8 scripts/b70/get-neo-26.44.sh
# Needs: curl, sha256sum, dpkg-deb (Debian/Ubuntu).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NEO_DIR=$(realpath -m "${NEO_DIR:-$HOME/neo-26.44.40734.8}")
CR=https://github.com/intel/compute-runtime/releases/download/26.44.40734.8
IGC=https://github.com/intel/intel-graphics-compiler/releases/download/v2.43.9

# sha256 of the six files we run (equal to the sums published on the two release pages)
SUMS='552916f771d8ec69a04e88f7c5a760f29c9cb2302dbf721ebde2144eae94817f  intel-igc-core-2_2.43.9+23453_amd64.deb
aec09bf2e1f30f6bfb79597a42b3f7d9935c5835c5cfbf863f28ceff48fc88d6  intel-igc-opencl-2_2.43.9+23453_amd64.deb
fc73b67627c85682c2f9c47266f30fe20922801a65e62f863923af07fd67617e  intel-ocloc_26.44.40734.8-0_amd64.deb
9d54a23957cb695a9602d389e70d124b3734331a732e7e20074bb6894e221d22  intel-opencl-icd_26.44.40734.8-0_amd64.deb
053fceadb84a1d2f9a30a0d1bc9b16424b3f1a90cc49900fcd80aadcf25c8a4d  libigdgmm12_22.10.2_amd64.deb
9e0a335ffeee6d38974b275d074ef2a95c48ddddbd507af810418857278e8142  libze-intel-gpu1_26.44.40734.8-0_amd64.deb'
FILES=$(printf '%s\n' "$SUMS" | awk '{print $2}')

mkdir -p "$NEO_DIR/debs" "$NEO_DIR/root" "$NEO_DIR/ocd"
cd "$NEO_DIR/debs"
for f in $FILES; do
  case "$f" in intel-igc-*) base=$IGC ;; *) base=$CR ;; esac
  # a progress bar on a terminal; in a log (install.sh, cron) only errors
  if [ -t 2 ]; then prog=--progress-bar; else prog=-sS; fi
  if [ ! -f "$f" ]; then echo "downloading $f" >&2; curl -fL --retry 3 "$prog" -o "$f.part" "$base/${f//+/%2B}"; mv "$f.part" "$f"; fi
done
printf '%s\n' "$SUMS" > SHA256SUMS
sha256sum -c SHA256SUMS

# unpack exactly the six checked files
for f in $FILES; do dpkg-deb -x "$f" "$NEO_DIR/root"; done

# The packaged intel.icd names the SYSTEM driver path; write our own vendors dir that names the unpacked one.
echo "$NEO_DIR/root/usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl.so" > "$NEO_DIR/ocd/intel.icd"

for f in root/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1 root/usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl.so \
         root/usr/lib/x86_64-linux-gnu/libigdgmm.so.12 root/usr/local/lib/libigc.so.2 root/usr/bin/ocloc-26.44.1; do
  [ -e "$NEO_DIR/$f" ] || { echo "missing $NEO_DIR/$f" >&2; exit 1; }
done
printf 'unpacked into %s (not installed). Next: export NEO_DIR=%q; source %q/env-neo.sh\n' "$NEO_DIR" "$NEO_DIR" "$HERE"
[ "$NEO_DIR" = "$(realpath -m "$HOME/neo-26.44.40734.8")" ] ||
  printf 'not the default folder: export NEO_DIR=%q (export, not a plain NEO_DIR=... line) in every shell that builds or serves\n' "$NEO_DIR"
