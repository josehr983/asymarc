#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""What every change to the kernels must keep, checked on the engine itself (stop the server first: both cards are needed):
  rows    each row of a step gives the same bits alone and among others, for 1 to 32 rows and for the branches of a draft tree
  draft   the drafter and the copies change the speed, not one token of the text
  keep    going on from the kept context gives the tokens that reading everything again gives
    scripts/gpu.sh .venv/bin/python tests/test_engine.py [rows] [draft] [keep]"""
import os, subprocess, sys, tempfile
from engine import DRAFTER, ROOT, Engine, command
import glimmer_server as gs

what = sys.argv[1:] or ['rows', 'draft', 'keep']; bad = 0; CTX = 32768
def ids(text): return gs.render([{'role': 'user', 'content': text}], None, 'low')[0]
def check(name, fine, more=''):
    global bad; bad += not fine; print('ok  ' if fine else 'FAIL', name, more, flush=True)
def same(a, b): return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))
code = open(ROOT + '/engine/run.cpp', encoding='utf-8').read()
long, longer = ids(code[:9000] + '\n\nExplain what this part of the program does.'), ids(code[20000:44000] + '\n\nList the functions above and what each one is for.')
TEXTS = {'JSON': ids('Write a JSON array with 12 fictional employees: name, age, city, role and a list of three skills.'),
         'code': ids('Write a Python class for an LRU cache with get, put, a maximum size and unit tests.'),
         'Spanish': ids('Cuéntame cómo era la vida en un pueblo minero de los Andes hace cien años.'),
         'mixed': ids('Explain in two paragraphs what a hash table is, then implement one in C with open addressing and comment on its cost.'),
         'long': long}

if 'rows' in what:
    with tempfile.NamedTemporaryFile('w', suffix='.txt') as f:
        f.write(' '.join(map(str, long))); f.flush()
        o = subprocess.run(command(16384, '--dflash', DRAFTER, '--prompt', f.name, '--gen', '2'), env=dict(os.environ, GLIM_ROWCHK='1'), capture_output=True, text=True).stdout
    diff = [x for x in o.splitlines() if 'first difference' in x]
    check('rows of a step, 1 to 32', 'sizes 1..32 done' in o and not diff, '| ' + diff[0] if diff else '')
    check('branches of a draft tree', 'branches done, 0 rows differ' in o)
if 'draft' in what:
    r = {}
    for tag, more in (('with', ('--dflash', DRAFTER)), ('without', ('--a8dec', '1'))):   # a8dec: the arithmetic the drafter's steps use
        e = Engine(CTX, *more)
        for n, p in TEXTS.items():
            out, t = e.ask(p, 300); r[tag, n] = out
            if tag == 'without':
                at = same(r['with', n], out); check('%-8s with the drafter = without' % n, at is None, '%d tokens' % len(out) if at is None else '| token %d of %d differs' % (at, len(out)))
            else: print('     %-8s %6.0f tok/s reading, %5.1f tok/s writing, %.2f tokens per step' % (n, t['read'] / t['read_ms'] * 1e3, (len(out) - 1) / t['write_ms'] * 1e3, (len(out) - 1) / t['steps']), flush=True)
        e.close()
if 'keep' in what:
    x = [1, 2, 3, 4, 5]; r = []
    for env in ({}, {'GLIM_NOREUSE': '1'}):
        e = Engine(CTX, '--dflash', DRAFTER, **env); v = []
        a = e.ask(long, 256 - len(long) % 256); v.append(('a prompt', a))      # ends on a block's edge: the last token written has no keys yet
        b = e.ask(long + a[0] + x, 60); v.append(('its next turn, from a block edge', b))
        c = e.ask(long + a[0] + x + b[0] + x, 60); v.append(('one more turn', c))
        d = e.ask(longer, 40); v.append(('another chat', d))
        v.append(('its next turn', e.ask(longer + d[0] + x, 60))); v.append(('the first chat again', e.ask(long, 40)))
        r.append(v); e.close()
    for (n, (a, t)), (_, (b, _)) in zip(*r): check('%-34s kept %5d, read %5d' % (n, t['kept'], t['read']), a == b, '' if a == b else '| token %d differs' % same(a, b))
print('%d failed' % bad if bad else 'all passed'); sys.exit(bool(bad))
