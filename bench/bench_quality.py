#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""What the INT8 activations and the 4-bit KV cache cost in quality, measured on your own texts: the model's loss on every token,
against the same engine computing on 16-bit activations with a 16-bit KV cache. Stop the server first.

    scripts/gpu.sh .venv/bin/python bench/bench_quality.py book.txt program.py
    scripts/gpu.sh .venv/bin/python bench/bench_quality.py --after 100000 long_book.txt      # only what comes after 100,000 tokens

A difference within two standard errors of zero means that this much text cannot tell the two apart."""
import argparse, json, math, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/tests')
from engine import command
import glimmer_server as gs

def losses(ids, after, exact):
    """[(loss, most probable token)] of every token after the first `after`, from reading ids once."""
    with tempfile.TemporaryDirectory() as d:
        open(d + '/ids', 'w').write(' '.join(map(str, ids)))
        cmd = command(len(ids) // 256 * 256 + 512, '--prompt', d + '/ids', '--gen', '1')
        if exact:
            cmd[cmd.index('--a8') + 1] = cmd[cmd.index('--kvq4') + 1] = '0'
            del cmd[cmd.index('--cal'):cmd.index('--cal') + 2]
            cmd += ['--a8dec', '0']
        p = subprocess.run(cmd, env=dict(os.environ, GLIM_EVAL=d + '/loss', GLIM_EVAL_FROM=str(after)), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if p.returncode: sys.exit('the engine failed:\n' + p.stderr[-1500:])
        return [(float(a), int(b)) for a, b in (x.split() for x in open(d + '/loss'))]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('text', nargs='+'); ap.add_argument('--tokens', type=int, default=8192, help='tokens to measure per text')
ap.add_argument('--after', type=int, default=0, help='tokens of the text to read before the ones that are measured'); ap.add_argument('--json')
o = ap.parse_args(); every, same, rows = [], 0, []
def report(name, d, eq, loss):
    m = sum(d) / len(d); se = math.sqrt(sum((x - m) ** 2 for x in d)) / len(d)
    rows.append({'text': name, 'tokens': len(d), 'loss': loss, 'difference': m, 'error': se, 'same': eq / len(d)})
    print('%-24s %6d tokens | loss %.4f in 16 bits, %+.4f +- %.4f as shipped | same most probable token: %.1f %%' % (name, len(d), loss, m, se, 100 * eq / len(d)), flush=True)
for f in o.text:
    ids = [200000] + gs.tok.encode(open(f, encoding='utf-8', errors='replace').read(), add_special_tokens=False).ids[:o.after + o.tokens]
    if len(ids) < o.after + 1024: sys.exit('%s: only %d tokens' % (f, len(ids)))
    a, b = losses(ids, o.after, True), losses(ids, o.after, False)
    d = [y[0] - x[0] for x, y in zip(a, b)]; eq = sum(x[1] == y[1] for x, y in zip(a, b))
    report(os.path.basename(f), d, eq, sum(x[0] for x in a) / len(a)); every += d; same += eq
if len(o.text) > 1: report('all', every, same, sum(r['loss'] * r['tokens'] for r in rows) / len(every))
if o.json: json.dump(rows, open(o.json, 'w'), indent=1)