#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reading and writing speed through the HTTP API, on real text, at several context sizes. Standard library only.

    python3 bench/bench_server.py                          # 2K, 8K and 30K tokens of context
    python3 bench/bench_server.py --context 30000 110000 --gen 512 --json out.json

For every size the first request is a cold read (a random first line keeps the server from reusing an earlier prompt).
The other tasks ask something else about the same context, so they only add their question and measure writing.
The default text is this repository's own source code: real and not repetitive. Repetitive text would flatter an
engine that drafts or copies tokens."""
import argparse, glob, json, os, sys, time, urllib.request, uuid

TASKS = [
    ('prose', 'In three paragraphs, explain to a new contributor what this code does and how it is organised.'),
    ('code', 'Write a self-contained Python 3 module that models the cost of the scheduling decisions this code makes, with type hints, docstrings and a small command line.'),
    ('JSON', 'List twelve functions or classes defined above as a JSON array of objects with the keys "name", "purpose", "inputs" and "returns". Only the JSON.'),
    ('Spanish', 'Explica en español, en cinco párrafos cortos, las decisiones de diseño más importantes de este código y sus riesgos.'),
    ('review', 'Review the code above. Give the five most important findings, each with the function it is in, why it matters and a suggested change.'),
    ('tests', 'Write a Python test file (pytest) for a port of three helper functions from the code above. Include edge cases.'),
    ('rewrite', 'Take the first long function in the code above and return it whole, unchanged except for more descriptive local variable names.'),
    ('chat', 'What would you improve first here, and why? Answer as you would to a colleague over coffee.'),
]

def call(url, model, prompt, gen):
    """One streamed request -> (seconds to the first token, seconds in all, the server's usage)."""
    body = json.dumps({'model': model, 'stream': True, 'max_tokens': gen, 'messages': [{'role': 'user', 'content': prompt}]}).encode()
    req = urllib.request.Request(url + '/chat/completions', body, {'Content-Type': 'application/json'})
    t0, first, usage = time.perf_counter(), None, None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if not line.startswith(b'data: ') or line.startswith(b'data: [DONE]'): continue
            o = json.loads(line[6:])
            d = o['choices'][0]['delta'] if o.get('choices') else {}
            if first is None and (d.get('content') or d.get('reasoning_content')): first = time.perf_counter() - t0
            usage = o.get('usage') or usage
    return first, time.perf_counter() - t0, usage

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--url', default='http://127.0.0.1:%s/v1' % os.environ.get('GLIM_PORT', '8000'))
    ap.add_argument('--context', type=int, nargs='+', default=[2000, 8000, 30000], help='tokens of context (approximate; the exact count is printed)')
    ap.add_argument('--gen', type=int, default=400, help='most tokens to write per task')
    ap.add_argument('--text', nargs='*', help="files to use as context (default: this repository's sources)")
    ap.add_argument('--json', help='also write every measurement to this file')
    a = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = a.text or [os.path.join(root, 'engine', 'run.cpp')] + sorted(glob.glob(os.path.join(root, 'engine', 'glimmer_*.cpp')))
    text = ''.join('\n===== %s =====\n%s' % (os.path.basename(f), open(f, encoding='utf-8', errors='replace').read()) for f in files if os.path.exists(f))
    if not text: sys.exit('no text: use --text FILE...')
    model = json.load(urllib.request.urlopen(a.url + '/models', timeout=10))['data'][0]['id']
    call(a.url, model, 'Say hi.', 16)                                                             # the first request after a start is slower
    sample = call(a.url, model, text[:24000], 1)[2]['prompt_tokens']
    rows = []
    for n in a.context:
        per_token = 24000 / sample
        for _ in range(3):                                                                        # the text's characters per token vary: aim, look, correct
            head = 'Run %s\n%s' % (uuid.uuid4(), text[:int(n * per_token)])
            if n > 60000:                                                                         # too long to read only to count it: eight slices of it
                part = '\n'.join(head[i * (len(head) // 8):][:4000] for i in range(8)); per_token = len(part) / call(a.url, model, part, 1)[2]['prompt_tokens']
            else:
                got = call(a.url, model, head + '\n\n=====\n' + TASKS[0][1], 1)[2]['prompt_tokens']
                if abs(got - n) < 0.02 * n: break
                per_token *= n / got
        if len(text) < n * per_token: print('note: the text ends before %d tokens; add files with --text' % n, file=sys.stderr)
        head = 'Run %s\n%s' % (uuid.uuid4(), text[:int(n * per_token)])
        for kind, ask in TASKS:
            first, total, us = call(a.url, model, head + '\n\n=====\n' + ask, a.gen)
            tm = us.get('timings') or {}
            r = {'context': n, 'task': kind, 'prompt_tokens': us['prompt_tokens'], 'cached': (us.get('prompt_tokens_details') or {}).get('cached_tokens', 0),
                 'first_token_s': first, 'total_s': total, 'written': us['completion_tokens'], 'write_ms': tm.get('predicted_ms') or (total - first) * 1e3}
            rows.append(r)
            print('%7d ctx  %-8s %6d prompt (%6d kept)  first token %7.2f s  %4d written  %6.1f tok/s' % (
                n, kind, r['prompt_tokens'], r['cached'], first, r['written'], (r['written'] - 1) / r['write_ms'] * 1e3), flush=True)
    print('\n| Context | First token, cold | Reading | Writing, all tasks | ' + ' | '.join(k for k, _ in TASKS) + ' |\n' + '|---' * (4 + len(TASKS)) + '|')
    for n in a.context:
        rs = [r for r in rows if r['context'] == n]
        c = rs[0]
        rate = lambda q: sum(r['written'] - 1 for r in q) / sum(r['write_ms'] for r in q) * 1e3
        print('| %s | %.2f s | %s tok/s | **%.0f tok/s** | %s |' % (format(c['prompt_tokens'], ','), c['first_token_s'], format(round((c['prompt_tokens'] - c['cached']) / c['first_token_s']), ','),
              rate(rs), ' | '.join('%.0f' % rate([r]) for r in rs)))
    if a.json: json.dump(rows, open(a.json, 'w'), indent=1)

if __name__ == '__main__': main()