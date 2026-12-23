#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Starts the OpenAI-compatible server and waits until it answers:  scripts/serve.sh   |   scripts/serve.sh stop
# Settings: environment variables, or lines NAME=value in asymarc.env (docs/configuration.md).
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
LOG=server.log; PIDF=server.pid
if [ "${1:-}" = stop ]; then
  if [ -f $PIDF ] && kill -0 "$(cat $PIDF)" 2> /dev/null; then
    p=$(cat $PIDF); pkill -TERM -P "$p"; kill "$p"; for _ in $(seq 60); do kill -0 "$p" 2> /dev/null || break; sleep 0.5; done
  fi
  rm -f $PIDF; echo stopped; exit 0
fi
source scripts/env.sh || exit 1
if [ -f asymarc.env ]; then set -a; source asymarc.env; set +a; fi
export GLIM_HOST=${GLIM_HOST:-127.0.0.1} GLIM_PORT=${GLIM_PORT:-8000} GLIM_CTX=${GLIM_CTX:-303104} GLIM_EFFORT=${GLIM_EFFORT:-low}
export GLIM_NAME=${GLIM_NAME:-muse-glimmer-1.5-30b} GLIM_MODEL=${GLIM_MODEL:-$ASYMARC_MODELS/Muse-Glimmer-1.5-30B-INT4}
DRAFT=${GLIM_DRAFTER-$ASYMARC_MODELS/Muse-Glimmer-1.5-30B-INT4-assistant}
[ -x build/asymarc-engine ] || { echo "not compiled yet: run scripts/build.sh"; exit 1; }
[ -f "$GLIM_MODEL/tokenizer.json" ] || { echo "no model in $GLIM_MODEL: run scripts/download-model.sh"; exit 1; }
if curl -s -m 2 "http://127.0.0.1:$GLIM_PORT/v1/models" > /dev/null; then echo "a server is already running on port $GLIM_PORT"; exit 0; fi
S=$'\x1f'; args=(build/asymarc-engine --model "$GLIM_MODEL" --serve 1 --ctx "$GLIM_CTX" --ctx1 "${GLIM_CTX1:-$GLIM_CTX}" --i60 "${GLIM_SPLIT:-13312}" --batch 1536 --wave 768
                 --a8 1 --kvq4 "${GLIM_KVQ4:-1}" --cal data/muse-glimmer-1.5-30b-int4.cal)
[ -z "$DRAFT" ] || args+=(--dflash "$DRAFT")
[ -z "${GLIM_ENGINE_ARGS:-}" ] || args+=($GLIM_ENGINE_ARGS)
GLIM_CMD=$(IFS=$S; echo "${args[*]}"); export GLIM_CMD
[ "${GLIM_VISION:-1}" != 1 ] || export GLIM_VIS_CMD="build/asymarc-vision${S}--model${S}$GLIM_MODEL"
[ ! -e /dev/dxg ] || export GLIM_ENGINE_ENV="{\"DisableDeepBind\": \"1\", \"LD_PRELOAD\": \"$ASYMARC/build/dxg_reserve.so\"}"
nohup .venv/bin/python server/glimmer_server.py > $LOG 2>&1 &
echo $! > $PIDF
for _ in $(seq 300); do
  if grep -q '^listening on' $LOG; then grep '^listening on' $LOG; exit 0; fi
  kill -0 "$(cat $PIDF)" 2> /dev/null || break
  sleep 1
done
echo "It did not start. The end of $LOG:"; tail -25 $LOG; exit 1
