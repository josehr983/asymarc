# SPDX-License-Identifier: MIT
"""The engine as a child process, for the tests and tools: Engine(...).ask(ids, n) -> (tokens, times)."""
import os, subprocess, sys, tempfile, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.expanduser(os.environ.get('GLIM_MODEL') or os.environ.get('ASYMARC_MODELS', '~/models') + '/Muse-Glimmer-1.5-30B-INT4')
DRAFTER = os.path.expanduser(os.environ.get('GLIM_DRAFTER') or MODEL + '-assistant')
os.environ['GLIM_MODEL'] = MODEL
sys.path.insert(0, ROOT + '/server')

def command(ctx, *more):
    return [ROOT + '/build/asymarc-engine', '--model', MODEL, '--ctx', str(ctx), '--ctx1', str(ctx), '--batch', '1536', '--wave', '768', '--i60', os.environ.get('GLIM_SPLIT', '13312'),
            '--a8', '1', '--kvq4', '1', '--cal', ROOT + '/data/muse-glimmer-1.5-30b-int4.cal', *more]

class Engine:
    def __init__(self, ctx, *more, **env):
        self.err = tempfile.NamedTemporaryFile('w+', suffix='.log')
        self.p = subprocess.Popen(command(ctx, '--serve', '1', *more), env=dict(os.environ, **env), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, bufsize=1)
        self.until('READY')
    def line(self):
        s = self.p.stdout.readline()
        if not s: self.err.seek(0); sys.exit('the engine ended:\n' + self.err.read()[-1500:])
        return s
    def until(self, *start):
        while True:
            s = self.line()
            if s.startswith(start): return s
    def tell(self, s): self.p.stdin.write(s + '\n'); self.p.stdin.flush()
    def ask(self, ids, n):
        """times: read = tokens read now, kept = tokens already in the context, read_ms, write_ms, steps."""
        self.tell('%d %s' % (n, ' '.join(map(str, ids)))); out = []
        while True:
            s = self.line()
            if s.startswith('T '): out.append(int(s[2:]))
            elif s.startswith('ERR'): sys.exit(s)
            elif s.startswith('END'):
                _, prompt, _, rd, wr, steps, kept = s.split()
                return out, {'read': int(prompt) - int(kept), 'kept': int(kept), 'read_ms': float(rd), 'write_ms': float(wr), 'steps': int(steps)}
    def close(self): self.p.stdin.close(); self.p.wait(); time.sleep(1)   # the cards' memory is free only when the process is gone
