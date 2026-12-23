#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Step 2: downloads Meta's official INT4 checkpoint (16 GB) and its DFlash-2 drafter (1.8 GB) from Hugging Face into
# $ASYMARC_MODELS (default ~/models) and checks every file. Interrupted? Run it again: it goes on where it stopped.
#   scripts/download-model.sh            download what is missing
#   scripts/download-model.sh --check    only say what is missing or damaged
set -uo pipefail
DIR="${ASYMARC_MODELS:-$HOME/models}"; CHECK=0; BAD=0
[ "${1:-}" = --check ] && CHECK=1
good() {  # file, size, sha256 or -
  [ -f "$1" ] && [ "$(stat -c %s "$1")" = "$2" ] && { [ "$3" = - ] || [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$3" ]; }
}
fetch() {  # repository
  local repo=$1 to="$DIR/${1##*/}" list path size sha
  mkdir -p "$to"; list=$(mktemp)
  curl -sSfL -m 60 -o "$list" "https://huggingface.co/api/models/$repo/tree/main?recursive=true" || { echo "cannot read the file list of $repo"; BAD=1; return; }
  while IFS=$'\t' read -r path size sha; do
    local f="$to/$path"; mkdir -p "$(dirname "$f")"
    if good "$f" "$size" "$sha"; then echo "ok       $path"; continue; fi
    if [ $CHECK = 1 ]; then echo "MISSING  $path ($((size / 1000000)) MB)"; BAD=1; continue; fi
    [ -f "$f" ] && [ "$(stat -c %s "$f")" -ge "$size" ] && rm -f "$f"      # complete, but not this file
    echo "getting  $path ($((size / 1000000)) MB)"
    for _ in 1 2 3 4 5 6; do curl -fL --progress-bar -C - --retry 5 --retry-delay 5 -o "$f" "https://huggingface.co/$repo/resolve/main/$path" && break; sleep 5; done
    if good "$f" "$size" "$sha"; then echo "ok       $path"; else echo "DAMAGED  $path"; BAD=1; fi
  done < <(python3 -I -c '
import json, sys
for x in json.load(open(sys.argv[1])):
    if x["type"] == "file" and ".." not in x["path"]: print(x["path"], x["size"], (x.get("lfs") or {}).get("oid", "-"), sep="\t")' "$list")
  rm -f "$list"
}
fetch meta-models/Muse-Glimmer-1.5-30B-INT4
fetch meta-models/Muse-Glimmer-1.5-30B-INT4-assistant
[ $BAD = 0 ] && echo "Step 2 done. Next: scripts/build.sh" || { echo "Some files are missing: run it again."; exit 1; }
