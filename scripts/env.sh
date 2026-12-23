# SPDX-License-Identifier: MIT
# Source it: the compiler, the GPU driver and the settings the engine needs. Every other script does.
ASYMARC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; export ASYMARC
export ASYMARC_MODELS="${ASYMARC_MODELS:-$HOME/models}"
source "$ASYMARC/third_party/xenithium/scripts/oneapi-env.sh"
source "$ASYMARC/third_party/xenithium/scripts/b70/env-neo.sh" 2> /dev/null || { echo "the GPU driver is missing: run scripts/install-deps.sh" >&2; return 1; }
export LD_LIBRARY_PATH="$ASYMARC/build:$LD_LIBRARY_PATH"
# Which GPUs, and in which order: the card with more memory bandwidth first.
export ZE_FLAT_DEVICE_HIERARCHY=FLAT ZE_AFFINITY_MASK="${ZE_AFFINITY_MASK:-0,1}"
if [ -e /dev/dxg ]; then   # WSL2
  export NEOReadDebugKeys=1 ForcePreferredAllocationMethod=0 EnableDirectSubmission=1
fi
