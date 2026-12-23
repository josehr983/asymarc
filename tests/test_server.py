#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The HTTP server without a GPU: a stand-in for the engine and the image encoder (this same file) answers through the
real protocol. It needs the model's tokenizer and chat template (scripts/download-model.sh), not its weights:
    .venv/bin/python tests/test_server.py"""
import base64, io, json, os, signal, socket, subprocess, sys, threading, time, urllib.error, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.expanduser(os.environ.get('GLIM_MODEL') or os.environ.get('ASYMARC_MODELS', '~/models') + '/Muse-Glimmer-1.5-30B-INT4')
PORT, KEY, CTX = int(os.environ.get('TEST_PORT', '8765')), 'secret-é', 4096
CALL = ('to=weather<|message|><atem:function_calls>\n<atem:invoke name="weather">\n<atem:parameter name="city">Potosí & Sucre</atem:parameter>\n'
        '<atem:parameter name="days">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>')
ANSWERS = {  # a word of the prompt -> what the model writes (its text starts after "<|start|>assistant")
    'PLAIN': ' to=user<|message|>Hello, ñandú 🦩!<|eot|>',
    'THINK': ' to=self<|message|>Two and two.<|eom|><|start|>assistant to=user<|message|>Four.<|eot|>',
    'TOOL': ' ' + CALL,
}

def engine():
    from tokenizers import Tokenizer
    tok, stop = Tokenizer.from_file(MODEL + '/tokenizer.json').compile(), []
    signal.signal(signal.SIGUSR1, lambda *_: stop.append(1))
    say = lambda s: print(s, flush=True)
    say('READY'); images = []
    for line in sys.stdin:
        if line.startswith('IMG '): images.append(line.split()[1:]); continue
        head, *ids = map(int, line.split()); stop.clear(); text = tok.decode(ids, skip_special_tokens=False)
        note = ''
        for k, (at, n, _) in enumerate(images):
            say('NEED %d' % k); path = sys.stdin.readline().strip()
            whole = path != '-' and os.path.getsize(path) == int(n) * 6656 * 4 and set(ids[int(at):int(at) + int(n)]) == {200092}
            note += ' image %d: %s tokens, %s.' % (k + 1, n, 'fine' if whole else 'WRONG')
            if path == '-': break
        if images and path == '-': say('ERR no vectors'); images = []; continue
        images = []
        word = next((w for w in ANSWERS if w in text), None)
        out = tok.encode(ANSWERS[word] if word else ' to=user<|message|>' + (note or ' word' * 100000), add_special_tokens=False).ids
        if note: out.append(200008)
        for i in range(4): say('PF %d %d 0 %.1f' % (len(ids) * (i + 1) // 4, len(ids), 5. * (i + 1))); time.sleep(.005 if word or note else .05)
        done = 0
        for t in out[:head]:
            if stop: break
            say('T %d' % t); done += 1
            if not word and not note: time.sleep(.002)
        say('END %d %d 20.0 %.1f %d 0' % (len(ids), done, 1. + done, max(done, 1)))

def encoder():
    print('READY', flush=True)
    for line in sys.stdin:
        _, src, w, h, dst = line.split(); n = int(w) * int(h) // 784
        assert os.path.getsize(src) == int(w) * int(h) * 3
        with open(dst, 'wb') as f: f.truncate(n * 6656 * 4)
        print('OK %d %d %d 1.0' % (n, int(w) // 28, int(h) // 28), flush=True)

if sys.argv[1:] == ['--engine']: engine(); sys.exit()
if sys.argv[1:] == ['--encoder']: encoder(); sys.exit()

bad = 0
def check(name, fine, got=''):
    global bad; bad += not fine; print('ok  ' if fine else 'FAIL', name, '' if fine else '| ' + str(got)[:300], flush=True)
def call(path, body=None, key=KEY, raw=None):
    data = raw if raw is not None else json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request('http://127.0.0.1:%d%s' % (PORT, path), data, {'Content-Type': 'application/json', **({'Authorization': 'Bearer ' + key} if key.isascii() else {})})
    if not key.isascii(): r.add_header('Authorization', ('Bearer ' + key).encode().decode('latin-1'))
    try:
        with urllib.request.urlopen(r, timeout=60) as f: return f.status, json.loads(f.read()) if not (body or {}).get('stream') else f.read().decode()
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())
def chat(content, **kw): return call('/v1/chat/completions', dict({'model': 'any', 'messages': [{'role': 'user', 'content': content}]}, **kw))
def events(text): return [json.loads(x[6:]) for x in text.split('\n\n') if x.startswith('data: {')]
def picture(w, h, fmt='PNG'):
    from PIL import Image
    b = io.BytesIO(); Image.new('RGB', (w, h), 'red').save(b, fmt)
    return {'type': 'image_url', 'image_url': {'url': 'data:image/%s;base64,%s' % (fmt.lower(), base64.b64encode(b.getvalue()).decode())}}
def leave(stream):  # sends a request whose answer never ends and closes the connection
    body = json.dumps({'model': 'x', 'stream': stream, 'max_tokens': 3000, 'messages': [{'role': 'user', 'content': 'go on for ever'}]}).encode()
    s = socket.create_connection(('127.0.0.1', PORT))
    s.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer ' + KEY.encode() + b'\r\nContent-Length: %d\r\n\r\n' % len(body) + body); time.sleep(1.2); s.close()

if not os.path.exists(MODEL + '/tokenizer.json'): sys.exit('no model in %s: run scripts/download-model.sh, or set GLIM_MODEL' % MODEL)
S = '\x1f'
env = dict(os.environ, GLIM_MODEL=MODEL, GLIM_PORT=str(PORT), GLIM_HOST='127.0.0.1', GLIM_CTX=str(CTX), GLIM_API_KEY=KEY, GLIM_NAME='stand-in', GLIM_ENGINE_ENV='{}',
           GLIM_CMD=S.join((sys.executable, os.path.abspath(__file__), '--engine')), GLIM_VIS_CMD=S.join((sys.executable, os.path.abspath(__file__), '--encoder')))
srv = subprocess.Popen([sys.executable, ROOT + '/server/glimmer_server.py'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
log = []
for line in srv.stdout:
    log.append(line)
    if line.startswith('listening'): break
else: sys.exit('the server ended:\n' + ''.join(log)[-1500:])
threading.Thread(target=lambda: log.extend(srv.stdout), daemon=True).start()
try:
    c, j = call('/v1/models'); check('models', c == 200 and j['data'][0]['id'] == 'stand-in' and j['data'][0]['context_length'] == CTX, j)
    check('health needs no key', call('/health', key='')[0] == 200)
    check('no key, wrong key: 401', [call('/v1/models', key=k)[0] for k in ('', 'secret')] == [401, 401])
    check('unknown path: 404', call('/v1/nothing')[0] == 404 and call('/v1/nothing', {})[0] == 404)
    c, j = chat('PLAIN'); m = j['choices'][0]
    check('answer', c == 200 and m['message'] == {'role': 'assistant', 'content': 'Hello, ñandú 🦩!'} and m['finish_reason'] == 'stop', j)
    check('usage', j['usage']['total_tokens'] == j['usage']['prompt_tokens'] + j['usage']['completion_tokens'] and j['usage']['timings']['prompt_ms'] == 20, j['usage'])
    c, t = chat('PLAIN', stream=True); e = events(t); text = ''.join(x['choices'][0]['delta'].get('content', '') for x in e)
    check('streamed answer', text == 'Hello, ñandú 🦩!' and e[-1]['choices'][0]['finish_reason'] == 'stop' and e[-1]['usage'] and t.rstrip().endswith('data: [DONE]'), t[-400:])
    check('no half characters in the stream', '\ufffd' not in t and '\\ufffd' not in t)
    c, j = chat('THINK'); m = j['choices'][0]['message']; check('reasoning apart from the answer', m['reasoning_content'] == 'Two and two.' and m['content'] == 'Four.', m)
    tools = [{'type': 'function', 'function': {'name': 'weather', 'description': 'd', 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}}}}}]
    want = {'city': 'Potosí & Sucre', 'days': 3}
    c, j = chat('TOOL', tools=tools); m = j['choices'][0]; f = (m['message'].get('tool_calls') or [{}])[0]
    check('tool call', m['finish_reason'] == 'tool_calls' and f['function']['name'] == 'weather' and json.loads(f['function']['arguments']) == want, m)
    e = events(chat('TOOL', tools=tools, stream=True)[1]); f = [x for x in e if x['choices'][0]['delta'].get('tool_calls')]
    check('tool call, streamed', len(f) == 1 and json.loads(f[0]['choices'][0]['delta']['tool_calls'][0]['function']['arguments']) == want, e[-3:])
    again = [{'role': 'user', 'content': 'x'}, {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'a', 'type': 'function', 'function': {'name': 'weather', 'arguments': '{"city": "Oruro"}'}}]},
             {'role': 'tool', 'tool_call_id': 'a', 'content': '12 C'}, {'role': 'user', 'content': 'PLAIN'}]
    check('a chat with a tool result', call('/v1/chat/completions', {'messages': again, 'tools': tools})[0] == 200)
    c, j = chat('PLAIN', max_tokens=3); check('max_tokens', j['choices'][0]['finish_reason'] == 'length' and j['usage']['completion_tokens'] == 3, j)
    c, j = chat('word ' * 5000); check('longer than the context: 400', c == 400 and j['error']['code'] == 'context_length_exceeded', j)
    check('broken request: 400', call('/v1/chat/completions', raw=b'{"messages": [')[0] == 400)
    c, j = chat([picture(560, 420), {'type': 'text', 'text': 'and'}, picture(281, 99, 'JPEG'), {'type': 'text', 'text': 'what are they?'}])
    check('two images', c == 200 and j['choices'][0]['message']['content'].strip() == 'image 1: 300 tokens, fine. image 2: 44 tokens, fine.', j)
    for name, url in (('an image link', 'https://example.com/a.png'), ('damaged base64', 'data:image/png;base64,@@@'), ('not an image', 'data:image/png;base64,aGVsbG8=')):
        c, j = chat([{'type': 'image_url', 'image_url': {'url': url}}, {'type': 'text', 'text': 'x'}]); check(name + ': 400', c == 400, j)
    check('video: 400', chat([{'type': 'video_url', 'video_url': {'url': 'x'}}])[0] == 400)
    got = []; ths = [threading.Thread(target=lambda w=w: got.append(chat(w)[1]['choices'][0]['message']['content'])) for w in ('PLAIN', 'THINK', 'PLAIN')]
    [x.start() for x in ths]; [x.join() for x in ths]; check('three requests at once', sorted(got) == ['Four.', 'Hello, ñandú 🦩!', 'Hello, ñandú 🦩!'], got)
    for stream in (True, False):
        leave(stream); time.sleep(.4); s = call('/v1/stats')[1]
        check('a client that leaves %s: the engine stops' % ('mid-stream' if stream else 'without streaming'), s['state'] == 'idle' and s['last_cancelled'] and 0 < s['last_decode_tokens'] < 3000, s)
        check('  and the next request is answered', chat('PLAIN')[0] == 200)
    th = threading.Thread(target=lambda: got.append(chat('go on', max_tokens=3000)[1])); th.start(); time.sleep(.8); call('/v1/cancel', {}); th.join()
    check('cancel', 0 < got[-1]['usage']['completion_tokens'] < 3000 and got[-1]['choices'][0]['finish_reason'] == 'length', got[-1])
finally:
    srv.terminate(); srv.wait()
trace = [x for x in log if 'Traceback' in x or 'Error' in x]; check('nothing broke in the log', not trace, ''.join(log[-30:]))
print('%d failed' % bad if bad else 'all passed'); sys.exit(bool(bad))
