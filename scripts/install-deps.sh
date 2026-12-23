#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Step 1: with apt (sudo), Intel's compiler and oneDNN and the system's GPU packages, all at tested versions: it adds two
# apt sources and pins those packages (/etc/apt/preferences.d/xenithium-deps.pref; delete it to let them upgrade again).
# Without sudo, what the engine really runs on: the GPU driver 26.44 in ~/neo-26.44.40734.8, the Level Zero loader in
# ~/ze-loader-1.34.0, and the server's Python packages in .venv.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
X=third_party/xenithium/scripts
sudo apt-get update -q
sudo apt-get install -y -q build-essential cmake ninja-build git curl gawk python3-venv
bash $X/install-deps.sh
bash $X/b70/get-neo-26.44.sh
bash $X/b70/build-ze-loader.sh
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install --quiet --disable-pip-version-check -r requirements.txt
echo "Step 1 done. Next: scripts/download-model.sh"
