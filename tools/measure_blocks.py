#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""How long each card takes for a block of the prompt: the table of plan_blocks() in engine/run.cpp, which decides which card reads what.
Needed for other cards than B60 + B50 (docs/other-cards.md). Stop the server first:
    scripts/gpu.sh .venv/bin/python tools/measure_blocks.py 0      the first card, blocks of 64 to 1600 rows
    scripts/gpu.sh .venv/bin/python tools/measure_blocks.py 1 64 128 256
It prints milliseconds per block, without the global layers' attention (the planner adds it, by depth)."""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/tests')
from engine import ROOT, Engine
import glimmer_server as gs
card = int(sys.argv[1]); sizes = [int(x) for x in sys.argv[2:]] or [64 * i for i in range(1, 25 if card == 0 else 13)]
ids = gs.tok.encode(open(ROOT + '/engine/run.cpp', encoding='utf-8').read(), add_special_tokens=False).ids; ids = ids * (40000 // len(ids) + 1)
glob = lambda R, p: math.ceil(2 * math.ceil(R / 32) / (16 if card else 20)) * (.077 if card else .044) * (p + R) * 1e-3
e = Engine(45056, GLIM_NOREUSE='1', GLIM_NOSTOP='1'); out = []
for z, R in enumerate(sizes):
    k = min(24, max(3, round((4600 if card else 9000) / R)))
    e.tell('ENV GLIM_PLAN=%d:%d' % (card, R)); e.until('OK')
    ms = min(e.ask([200000] + ids[7 * z + 3 * i:][:k * R - 1], 1)[1]['read_ms'] for i in range(2)); g = sum(13 * glob(R, i * R) for i in range(k)); out.append((ms - g) / k)
    print('card %d, %5d rows: %7.1f ms per block, %.0f tok/s' % (card, R, out[-1], k * R / ms * 1e3), flush=True)
print('{' + ', '.join('%.0f' % m for m in out) + '}'); e.close()
