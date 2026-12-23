#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""OpenAI-compatible server for asymarc-engine (--serve): /v1/models, /v1/chat/completions (stream or not, tools,
reasoning_content, images). One request at a time; decoding is greedy (temperature and top_p are ignored).
scripts/serve.sh starts it; docs/configuration.md lists its settings (the environment variables below)."""
import hmac, json, os, re, select, signal, socket, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from tokenizers import Tokenizer
from jinja2.sandbox import ImmutableSandboxedEnvironment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try: import glimmer_vision as vision
except ImportError as e: vision = None; print('images off:', e, flush=True)   # Pillow is missing: text only

MODEL_DIR = os.path.expanduser(os.environ.get('GLIM_MODEL', '~/models/Muse-Glimmer-1.5-30B-INT4'))
NAME = os.environ.get('GLIM_NAME', 'muse-glimmer-1.5-30b')
HOST, PORT = os.environ.get('GLIM_HOST', '127.0.0.1'), int(os.environ.get('GLIM_PORT', '8000'))
KEY = os.environ.get('GLIM_API_KEY', '')   # empty: no key is asked for
EFFORT = os.environ.get('GLIM_EFFORT', 'low')
CTX = int(os.environ.get('GLIM_CTX', '8192'))
DEFAULT_MAX_TOKENS = int(os.environ.get('GLIM_MAX_TOKENS', '16384'))
BOS, EOT, EOS = 200000, 200008, 200001

STATS_LOCK = threading.Lock()
STATS = {
    'state': 'idle',
    'model': NAME,
    'context_length': CTX,
    'queue_waiting': 0,
    'prompt_tokens': 0,
    'cached_tokens': 0,
    'prefill_done': 0,
    'prefill_total': 0,
    'prefill_new': 0,
    'prefill_tps': 0.0,
    'prefill_ms': 0.0,
    'decode_tokens': 0,
    'decode_tps': 0.0,
    'decode_ms': 0.0,
    'last_prompt_tokens': 0,
    'last_cached_tokens': 0,
    'last_prefill_new': 0,
    'last_prefill_tps': 0.0,
    'last_prefill_ms': 0.0,
    'last_decode_tokens': 0,
    'last_decode_tps': 0.0,
    'last_decode_ms': 0.0,
    'last_steps': 0,
    'last_cancelled': False,
    'updated_at': time.time(),
}

def stats_update(**kw):
    with STATS_LOCK:
        STATS.update(kw)
        STATS['updated_at'] = time.time()

def stats_snapshot():
    with STATS_LOCK:
        return dict(STATS)

tok = Tokenizer.from_file(os.path.join(MODEL_DIR, 'tokenizer.json')).compile()
def raise_exception(m): raise ValueError(m)
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.filters['tojson'] = lambda x, indent=None: json.dumps(x, ensure_ascii=False, indent=indent)
env.globals.update(raise_exception=raise_exception, strftime_now=lambda f: time.strftime(f))
src = open(os.path.join(MODEL_DIR, 'chat_template.jinja'), encoding='utf-8').read()
template = env.from_string(re.sub(r'\{%-?\s*(end)?generation\s*-?%\}', '', src))

def render(messages, tools, effort):
    msgs = []
    for m in messages:
        m = dict(m)
        if m.get('tool_calls'):
            tcs = []
            for tc in m['tool_calls']:
                fn = dict(tc.get('function') or {})
                a = fn.get('arguments')
                if isinstance(a, str):
                    try: a = json.loads(a) if a.strip() else {}
                    except Exception: a = {'input': a}
                fn['arguments'] = a if isinstance(a, dict) else {}
                tcs.append({'id': tc.get('id'), 'type': 'function', 'function': fn})
            m['tool_calls'] = tcs
        msgs.append(m)
    text = template.render(messages=msgs, tools=tools or None, add_generation_prompt=True, reasoning_effort=effort)
    ids = tok.encode(text, add_special_tokens=False).ids
    ids = ids if ids and ids[0] == BOS else [BOS] + ids
    if vision is None:
        if any(isinstance(p, dict) and 'image' in p.get('type', '') for m in messages if isinstance(m.get('content'), list) for p in m['content']):
            raise ValueError('images are off in this server')
        return ids, []
    return vision.expand(ids, vision.collect(messages))

PARAM = re.compile(r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>', re.S)
INVOKE = re.compile(r'<atem:invoke name="([^"]*)">(.*?)(?:</atem:invoke>|$)', re.S)
def unesc(s): return s.replace('&quot;', '"').replace('&#39;', "'").replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&')

def parse(text, tools, final):
    """The generated text (it starts after '<|start|>assistant') -> reasoning, content, tool calls."""
    reasoning, content, calls = '', '', []
    types = {}
    for t in tools or []:
        fn = t.get('function') or {}
        types[fn.get('name')] = {k: (v or {}).get('type') for k, v in ((fn.get('parameters') or {}).get('properties') or {}).items()}
    for seg in text.split('<|start|>assistant'):
        head, sep, body = seg.partition('<|message|>')
        if not sep: continue
        body = body.split('<|eom|>')[0].split('<|eot|>')[0].split('<|end_of_text|>')[0]
        to = head.strip()
        to = to[3:] if to.startswith('to=') else to
        if to == 'self': reasoning += body
        elif to in ('user', 'commentary', ''): content += body
        elif final:
            for name, inner in INVOKE.findall(body):
                args = {}
                for k, v in PARAM.findall(inner):
                    ty = types.get(unesc(name), {}).get(unesc(k))
                    if ty != 'string':
                        try: v = json.loads(v)
                        except Exception: pass
                    args[unesc(k)] = v
                calls.append({'id': 'call_' + uuid.uuid4().hex[:24], 'type': 'function', 'function': {'name': unesc(name), 'arguments': json.dumps(args, ensure_ascii=False)}})
    return reasoning, content, calls

class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        cmd = os.environ['GLIM_CMD'].split('\x1f')
        env = dict(os.environ); env.update(json.loads(os.environ.get('GLIM_ENGINE_ENV', '{}')))
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
        for line in self.p.stdout:
            if line.startswith('READY'): break
        else: raise RuntimeError('the engine ended before READY')
        print('engine ready', flush=True)
    def cancel(self):
        try:
            if self.p and self.p.poll() is None:
                os.kill(self.p.pid, signal.SIGUSR1)
                return True
        except Exception:
            pass
        return False
    def run(self, ids, max_new, images=()):
        """Yields ('PF', stats) / ('T', id) ..., then ('END', stats) or ('ERR', text). Caller holds the lock.
        images: [(position, picture)]. The engine asks (NEED k) for the vectors of those its kept context lacks."""
        for at, pic in images: self.p.stdin.write('IMG %d %d %s\n' % (at, pic.n, pic.hash))
        self.p.stdin.write(str(max_new) + ' ' + ' '.join(map(str, ids)) + '\n'); self.p.stdin.flush()
        why, files = None, {}
        for line in self.p.stdout:
            if line.startswith('NEED '):
                pic = images[int(line[5:])][1]
                try: files[pic.hash] = files.get(pic.hash) or VIS.encode(pic)
                except Exception as e: why = str(e); print('image failed:', why, flush=True)
                self.p.stdin.write(files.get(pic.hash, '-') + '\n'); self.p.stdin.flush()
                continue
            for f in files.values(): os.remove(f)                    # read by now
            files = {}
            if line.startswith('T '): yield 'T', int(line[2:])
            elif line.startswith('PF '): yield 'PF', line.split()[1:]
            elif line.startswith('END'): yield 'END', line.split()[1:]; return
            elif line.startswith('ERR'): yield 'ERR', why or line[4:].strip(); return
        yield 'ERR', 'the engine stopped'

def gone(sock):
    """The client closed the connection (it sends nothing while it waits for the answer)."""
    try: return bool(select.select([sock], [], [], 0)[0]) and sock.recv(1, socket.MSG_PEEK) == b''
    except OSError: return True

class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, f, *a): print(time.strftime('%H:%M:%S'), self.address_string(), f % a, flush=True)
    def send_json(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(b)))
        self.send_header('Access-Control-Allow-Origin', '*'); self.end_headers(); self.wfile.write(b)
    def allowed(self):
        if not KEY or hmac.compare_digest(self.headers.get('Authorization', '').encode('latin-1', 'replace'), b'Bearer ' + KEY.encode()): return True
        self.close_connection = True                              # the body was not read
        self.send_json(401, {'error': {'message': 'wrong or missing API key', 'type': 'invalid_request_error', 'code': 'invalid_api_key'}})
        return False
    def do_OPTIONS(self):
        self.send_response(204); self.send_header('Access-Control-Allow-Origin', '*'); self.send_header('Access-Control-Allow-Headers', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS'); self.send_header('Content-Length', '0'); self.end_headers()
    def do_GET(self):
        p = self.path.rstrip('/')
        if p in ('/health', ''): return self.send_json(200, {'status': 'ok', 'model': NAME})
        if not self.allowed(): return
        if p in ('/v1/models', '/models'):
            self.send_json(200, {'object': 'list', 'data': [{'id': NAME, 'object': 'model', 'created': 0, 'owned_by': 'local', 'context_length': CTX, 'input_modalities': ['text', 'image'] if vision else ['text']}]})
        elif p in ('/v1/stats', '/stats'):
            self.send_json(200, stats_snapshot())
        else: self.send_json(404, {'error': {'message': 'not found'}})
    def do_POST(self):
        p = self.path.rstrip('/')
        if not self.allowed(): return
        if p in ('/v1/cancel', '/cancel'):
            cancelled = ENG.cancel()
            print(time.strftime('%H:%M:%S'), 'cancel requested via API ->', cancelled, flush=True)
            return self.send_json(200, {'cancelled': cancelled})
        if p not in ('/v1/chat/completions', '/chat/completions'):
            return self.send_json(404, {'error': {'message': 'not found'}})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))) or b'{}')
            tools = req.get('tools')
            effort = {'minimal': 'low', 'none': 'low'}.get(req.get('reasoning_effort'), req.get('reasoning_effort')) or EFFORT
            ids, images = render(req.get('messages') or [], tools, effort)
        except Exception as e:
            return self.send_json(400, {'error': {'message': 'bad request: %s' % e, 'type': 'invalid_request_error'}})
        if len(ids) + 16 > CTX:
            return self.send_json(400, {'error': {'message': 'the prompt has %d tokens; the context is %d' % (len(ids), CTX), 'type': 'invalid_request_error', 'code': 'context_length_exceeded'}})
        req_max = req.get('max_completion_tokens') or req.get('max_tokens')
        max_new = int(req_max) if req_max is not None else DEFAULT_MAX_TOKENS
        max_new = max(1, min(max_new, CTX - len(ids) - 1))
        stream = bool(req.get('stream'))
        rid, created = 'chatcmpl-' + uuid.uuid4().hex[:24], int(time.time())
        def chunk(delta, finish=None, usage=None):
            o = {'id': rid, 'object': 'chat.completion.chunk', 'created': created, 'model': NAME, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}
            if usage: o['usage'] = usage
            d = ('data: ' + json.dumps(o, ensure_ascii=False) + '\n\n').encode()
            self.wfile.write(b'%x\r\n' % len(d) + d + b'\r\n'); self.wfile.flush()
        def sse_comment(txt):
            d = (': ' + txt + '\n\n').encode()
            self.wfile.write(b'%x\r\n' % len(d) + d + b'\r\n'); self.wfile.flush()
        out, sent_r, sent_c, stats, err, alive, cancelled = [], 0, 0, None, None, True, False
        t_dec0 = None
        with STATS_LOCK:
            STATS['queue_waiting'] += 1
        try:
            with ENG.lock:
                with STATS_LOCK:
                    STATS['queue_waiting'] = max(0, STATS['queue_waiting'] - 1)
                stats_update(
                    state='prefill',
                    prompt_tokens=len(ids),
                    cached_tokens=0,
                    prefill_done=0,
                    prefill_total=len(ids),
                    prefill_new=0,
                    prefill_tps=0.0,
                    prefill_ms=0.0,
                    decode_tokens=0,
                    decode_tps=0.0,
                    decode_ms=0.0,
                )
                if stream:
                    self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.send_header('Cache-Control', 'no-cache')
                    self.send_header('Transfer-Encoding', 'chunked'); self.send_header('Access-Control-Allow-Origin', '*'); self.end_headers()
                    try: chunk({'role': 'assistant', 'content': ''})
                    except Exception:
                        alive = False
                        cancelled = True
                        ENG.cancel()
                for kind, v in ENG.run(ids, max_new, images):
                    if kind == 'END': stats = v
                    elif kind == 'ERR': err = v
                    elif kind == 'PF':
                        done = int(v[0]); total = int(v[1]); kept = int(v[2]); ms = float(v[3])
                        pnew = max(done - kept, 0)
                        ptps = pnew / max(ms / 1e3, 1e-3) if ms > 0 else 0.0
                        stats_update(
                            state='prefill',
                            cached_tokens=kept,
                            prefill_done=done,
                            prefill_total=total,
                            prefill_new=pnew,
                            prefill_tps=ptps,
                            prefill_ms=ms,
                        )
                        if stream and alive:
                            try: sse_comment('pf %d/%d' % (done, total))
                            except Exception:
                                alive = False
                                cancelled = True
                                ENG.cancel()
                        elif alive and gone(self.connection): alive, cancelled = False, True; ENG.cancel()
                    else:
                        if t_dec0 is None:
                            t_dec0 = time.monotonic()
                        out.append(v)
                        dms = (time.monotonic() - t_dec0) * 1e3
                        dtps = max(len(out) - 1, 0) / max(dms / 1e3, 1e-3) if dms > 0 else 0.0
                        stats_update(state='decode', decode_tokens=len(out), decode_ms=dms, decode_tps=dtps)
                        if not stream and alive and len(out) % 32 == 0 and gone(self.connection): alive, cancelled = False, True; ENG.cancel()
                        if stream and alive:
                            text = tok.decode(out, skip_special_tokens=False)
                            if text.endswith('\ufffd'): continue
                            r, c, _ = parse(text, tools, False)
                            try:
                                if len(r) > sent_r: chunk({'reasoning_content': r[sent_r:]}); sent_r = len(r)
                                if len(c) > sent_c: chunk({'content': c[sent_c:]}); sent_c = len(c)
                            except Exception:
                                alive = False
                                cancelled = True
                                ENG.cancel()
        finally:
            if stats:
                pf, dc = float(stats[2]), float(stats[3])
                kept = int(stats[5]) if len(stats) > 5 else 0
                pnew = max(len(ids) - kept, 0)
                ptps = pnew / max(pf / 1e3, 1e-3) if pnew > 0 else 0.0
                dtps = max(len(out) - 1, 0) / max(dc / 1e3, 1e-3) if len(out) > 1 else 0.0
                stats_update(
                    state='idle',
                    cached_tokens=kept,
                    prefill_done=len(ids) if not cancelled else STATS['prefill_done'],
                    prefill_total=len(ids),
                    prefill_new=pnew,
                    prefill_tps=ptps,
                    prefill_ms=pf,
                    decode_tokens=len(out),
                    decode_tps=dtps,
                    decode_ms=dc,
                    last_prompt_tokens=len(ids),
                    last_cached_tokens=kept,
                    last_prefill_new=pnew,
                    last_prefill_tps=ptps,
                    last_prefill_ms=pf,
                    last_decode_tokens=len(out),
                    last_decode_tps=dtps,
                    last_decode_ms=dc,
                    last_steps=int(stats[4]),
                    last_cancelled=cancelled or (len(out) == 0 and err is None),
                )
            else:
                stats_update(state='idle', last_cancelled=cancelled)
        text = tok.decode(out, skip_special_tokens=False)
        r, c, calls = parse(text, tools, True)
        ended = bool(out) and out[-1] in (EOT, EOS)
        finish = 'tool_calls' if calls else 'stop' if ended else 'length'
        usage = {'prompt_tokens': len(ids), 'completion_tokens': len(out), 'total_tokens': len(ids) + len(out)}
        if stats:
            pf, dc = float(stats[2]), float(stats[3])
            kept = int(stats[5]) if len(stats) > 5 else 0   # the prompt's prefix that was already in the KV cache
            pnew = max(len(ids) - kept, 0)
            usage['prompt_tokens_details'] = {'cached_tokens': kept}
            print('  %d kept (%d new),' % (kept, pnew), end='')
            print('  %d prompt tokens in %.2f s (%.0f tok/s new) | %d tokens in %.2f s (%.1f tok/s), %s steps%s' % (
                len(ids), pf / 1e3, pnew / max(pf, 1e-3) * 1e3, len(out), dc / 1e3, max(len(out) - 1, 0) / max(dc, 1e-3) * 1e3, stats[4],
                ' [CANCELLED]' if cancelled else ''), flush=True)
            usage['timings'] = {'prompt_n': pnew, 'cache_n': kept, 'prompt_ms': pf, 'predicted_ms': dc, 'predicted_per_second': max(len(out) - 1, 0) / max(dc, 1e-3) * 1e3}
        if not alive: return
        if err and not stream: return self.send_json(500, {'error': {'message': err}})
        if not stream:
            msg = {'role': 'assistant', 'content': c if (c or not calls) else None}
            if r: msg['reasoning_content'] = r
            if calls: msg['tool_calls'] = calls
            return self.send_json(200, {'id': rid, 'object': 'chat.completion', 'created': created, 'model': NAME, 'choices': [{'index': 0, 'message': msg, 'finish_reason': finish}], 'usage': usage})
        try:
            if err:                                               # the answer has begun: the error goes in the stream
                d = ('data: ' + json.dumps({'error': {'message': err}}, ensure_ascii=False) + '\n\n').encode()
                self.wfile.write(b'%x\r\n' % len(d) + d + b'\r\n')
            if len(r) > sent_r: chunk({'reasoning_content': r[sent_r:]})
            if len(c) > sent_c: chunk({'content': c[sent_c:]})
            if calls: chunk({'tool_calls': [dict(tc, index=i) for i, tc in enumerate(calls)]})
            chunk({}, finish, usage)
            self.wfile.write(b'10\r\ndata: [DONE]\n\n\r\n\r\n0\r\n\r\n'); self.wfile.flush()
        except Exception: pass

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--render':   # the prompt of a one-message chat, for checking
        ids, _ = render([{'role': 'user', 'content': sys.argv[2]}], None, EFFORT); print(len(ids), ids[:12]); print(repr(tok.decode(ids, skip_special_tokens=False))[:1500]); sys.exit(0)
    if vision:
        ve = json.loads(os.environ.get('GLIM_ENGINE_ENV', '{}'))
        if os.environ.get('GLIM_VIS_CMD'): VIS = vision.Encoder(os.environ['GLIM_VIS_CMD'].split('\x1f'), ve)
        else: vision = None; print('images off: no encoder (GLIM_VIS_CMD)', flush=True)
    ENG = Engine()
    srv = ThreadingHTTPServer((HOST, PORT), H); srv.daemon_threads = True
    print('listening on http://%s:%d/v1 as %s (context %d, reasoning %s)' % (HOST, PORT, NAME, CTX, EFFORT), flush=True)
    srv.serve_forever()