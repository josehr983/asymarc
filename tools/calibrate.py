#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Finds the outlier channels of the activations: the file that --cal takes (data/*.cal). Only needed for other weights: a fine-tuned
model, for example. Stop the server first, and give it a few files of the kind of text the model will read, 50 KB or more in all:
    scripts/gpu.sh .venv/bin/python tools/calibrate.py --out data/mine.cal book.txt code.py chats.txt

An INT8 activation shares its scale with the others of its group of 256, so one channel far above the rest takes away their precision.
For each of the five matrices of a layer this picks the 16 channels whose absence lowers the scales the most, over all the rows seen.
The engine keeps those apart, in 16-bit floats. The file: int32 [52 layers][5 matrices][16 channels]."""
import argparse, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/tests')
import numpy as np
from engine import command
import glimmer_server as gs

LAYERS, ROWS, HIDDEN, FFN, CUT = 52, 64, 6656, 19968, 14080     # the FFN's channels are picked in two parts, cut here
WIDTHS = [HIDDEN, 4096, HIDDEN, CUT, FFN - CUT]                 # the inputs of q|k|v|gate, o, gate|up, and down (two parts)

def pick(a):
    """a [rows][channels] -> the 16 channels that lower the sum of the squared scales the most, four at a time."""
    a = a / np.sqrt((a ** 2).mean(1, keepdims=True)); b = np.abs(a).reshape(len(a), -1, 256).copy(); out = []
    while len(out) < 16:
        i = b.argmax(2)[..., None]; top = np.take_along_axis(b, i, 2)
        np.put_along_axis(b, i, 0, 2); second = b.max(2, keepdims=True); np.put_along_axis(b, i, top, 2)
        gain = np.zeros(a.shape[1]); np.add.at(gain, (i[..., 0] + np.arange(b.shape[1]) * 256).ravel(), (top ** 2 - second ** 2).ravel())
        for c in np.argsort(-gain)[:4]: out.append(int(c)); b[:, c // 256, c % 256] = 0
    return sorted(out)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('text', nargs='+'); ap.add_argument('--out', required=True); ap.add_argument('--tokens', type=int, default=24000, help='most tokens to read')
o = ap.parse_args()
ids = [200000]
for f in o.text: ids += gs.tok.encode(open(f, encoding='utf-8', errors='replace').read(), add_special_tokens=False).ids[:o.tokens // len(o.text)]
if len(ids) < 2048: sys.exit('only %d tokens: give it more text' % len(ids))
with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(o.out))) as d:
    open(d + '/ids', 'w').write(' '.join(map(str, ids))); cmd = command(len(ids) // 256 * 256 + 512, '--prompt', d + '/ids', '--gen', '1')
    cut = int(cmd[cmd.index('--i60') + 1]); del cmd[cmd.index('--cal'):cmd.index('--cal') + 2]
    # GLIM_EVAL: without it, only the last block goes through the last layer's MLP
    subprocess.run(cmd, env=dict(os.environ, GLIM_DUMP=d + '/act', GLIM_EVAL=d + '/loss'), check=True, stdout=subprocess.DEVNULL)
    x = np.memmap(d + '/act', np.uint16, 'r').reshape(-1, LAYERS, ROWS, 2 * HIDDEN + 4096 + FFN); print('%d tokens, %d blocks' % (len(ids), len(x)))
    parts = [HIDDEN, 4096, HIDDEN, cut, FFN - cut]; at = np.cumsum([0] + parts) * ROWS; res = np.zeros((LAYERS, 5, 16), np.int32)
    for l in range(LAYERS):
        raw = (np.asarray(x[:, l]).reshape(len(x), -1).astype(np.uint32) << 16).view(np.float32)     # bf16 -> fp32, [block][matrix after matrix, 64 rows each]
        m = [raw[:, at[i]:at[i + 1]].reshape(-1, parts[i]) for i in range(5)]; m[3:] = np.split(np.concatenate(m[3:], 1), [CUT], 1)
        res[l] = [pick(a[::3]) for a in m]; print('\rlayer %d' % l, end='', flush=True)
res.tofile(o.out); print('\n' + o.out)