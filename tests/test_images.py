#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Images through the running server (scripts/serve.sh). The pictures are drawn here, so the right answers are known:
    .venv/bin/python tests/test_images.py [http://127.0.0.1:8000]"""
import base64, io, json, os, socket, sys, time, urllib.error, urllib.parse, urllib.request
from PIL import Image, ImageDraw, ImageFont
URL = (sys.argv[1:] or ['http://127.0.0.1:' + os.environ.get('GLIM_PORT', '8000')])[0]; HEAD = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + os.environ.get('GLIM_API_KEY', '')}
bad = 0
def check(name, fine, got=''):
    global bad; bad += not fine; print('ok  ' if fine else 'FAIL', name, '|', str(got).replace('\n', ' ')[:200], flush=True)
def text(s): return {'type': 'text', 'text': s}
def image(im, fmt='PNG', **k): b = io.BytesIO(); im.save(b, fmt, **k); return raw(b.getvalue(), fmt)
def raw(b, fmt='PNG'): return {'type': 'image_url', 'image_url': {'url': 'data:image/%s;base64,%s' % (fmt.lower(), base64.b64encode(b).decode())}}
def ask(*content, chat=None, **kw):
    m = chat if chat is not None else [{'role': 'user', 'content': list(content)}]
    try: r = urllib.request.urlopen(urllib.request.Request(URL + '/v1/chat/completions', json.dumps(dict({'model': 'any', 'messages': m, 'max_tokens': 1500}, **kw)).encode(), HEAD), timeout=300)
    except urllib.error.HTTPError as e: return {'code': e.code, 'text': e.read().decode()[:300], 'kept': 0, 'n': 0}
    if kw.get('stream'):
        d = [json.loads(l[6:]) for l in r if l.startswith(b'data: {')]
        return {'code': 200, 'text': ''.join(x['choices'][0]['delta'].get('content') or '' for x in d)}
    j = json.loads(r.read()); return {'code': 200, 'text': j['choices'][0]['message'].get('content') or '', 'kept': j['usage']['prompt_tokens_details']['cached_tokens'], 'n': j['usage']['prompt_tokens']}
def circle(color): im = Image.new('RGB', (560, 420), 'white'); ImageDraw.Draw(im).ellipse((180, 110, 380, 310), fill=color); return im
def write(d, x, y, s, size): d.text((x, y), s, fill='black', font=ImageFont.load_default(size))
def invoice():
    im = Image.new('RGB', (1000, 1300), 'white'); d = ImageDraw.Draw(im); write(d, 60, 50, 'NORTHWIND HARDWARE', 44); write(d, 60, 120, 'Invoice 2041', 30); write(d, 60, 175, 'Customer: Quiroga Mining Ltd.', 30)
    for i, (a, b) in enumerate((('12 drill bits', '1,140.00'), ('3 water pumps', '2,475.50'), ('40 m of steel cable', '590.25'))): write(d, 60, 300 + 70 * i, a, 32); write(d, 700, 300 + 70 * i, b, 32)
    d.line((60, 540, 940, 540), fill='black', width=3); write(d, 60, 570, 'TOTAL', 40); write(d, 700, 570, '4,205.75', 40); write(d, 60, 1180, 'Verification code: K7Q-22MX-908', 30); return im
def bars():
    im = Image.new('RGB', (1280, 800), 'white'); d = ImageDraw.Draw(im); write(d, 430, 20, 'Units sold per month', 40)
    for i, (m, v) in enumerate((('January', 42), ('February', 58), ('March', 17), ('April', 91), ('May', 66), ('June', 73))):
        x = 90 + 190 * i; d.rectangle((x, 700 - 6 * v, x + 120, 700), fill='steelblue'); write(d, x + 38, 655 - 6 * v, str(v), 36); write(d, x, 720, m, 30)
    return im
COLOR = text('What color is the circle? Answer with the color only.')

a = ask(image(circle('red')), COLOR); check('a red circle', 'red' in a['text'].lower(), a['text'])
b = ask(image(circle('blue')), COLOR); check('same size, another picture: blue', 'blue' in b['text'].lower(), b['text'])
c = ask(image(circle('blue')), COLOR); check('the same again: same answer, context kept', c['text'] == b['text'] and c['kept'] >= 256, 'kept %d of %d' % (c['kept'], c['n']))
h = [{'role': 'user', 'content': [image(invoice()), text('What is the total?')]}]
r = ask(chat=h); check('turn 1: the total of an invoice', '4,205.75' in r['text'], r['text'])
h += [{'role': 'assistant', 'content': r['text']}, {'role': 'user', 'content': 'And the verification code?'}]
r = ask(chat=h); check('turn 2: its code, the picture kept', 'K7Q-22MX-908' in r['text'] and r['kept'] > 1600, r['text'])
h += [{'role': 'assistant', 'content': r['text']}, {'role': 'user', 'content': [image(bars()), text('Now this chart: which month sold the most, and how much?')]}]
r = ask(chat=h); check('turn 3: a second picture', 'april' in r['text'].lower() and '91' in r['text'], r['text'])
h += [{'role': 'assistant', 'content': r['text']}, {'role': 'user', 'content': 'Who was the customer on the invoice?'}]
r = ask(chat=h); check('turn 4: back to the first one', 'quiroga' in r['text'].lower(), r['text'])
r = ask(text('First:'), image(circle('green')), text('Second:'), image(circle('orange')), text('Third:'), image(circle('purple')), text('Say the color of each circle, in order, separated by commas.'))
p = [r['text'].lower().find(x) for x in ('green', 'orange', 'purple')]; check('three pictures, in order', -1 < p[0] < p[1] < p[2], r['text'])
im = Image.new('RGBA', (560, 420), (0, 0, 0, 0)); ImageDraw.Draw(im).ellipse((180, 110, 380, 310), fill=(255, 0, 0, 255))
r = ask(image(im), text('What color are the background and the circle? Be very brief.')); check('a transparent PNG goes on white', 'white' in r['text'].lower() and 'red' in r['text'].lower(), r['text'])
ex = Image.Exif(); ex[274] = 6
r = ask(image(invoice().rotate(90, expand=True), 'JPEG', quality=90, exif=ex), text('What is the total of this invoice?')); check('a phone JPEG turned by EXIF', '4,205.75' in r['text'], r['text'])
r = ask(image(circle('red'), 'WEBP'), COLOR); check('WebP', 'red' in r['text'].lower(), r['text'])
r = ask(image(Image.new('RGB', (9, 5), 'red')), text('What color do you see? The color only.')); check('a 9 x 5 picture', r['code'] == 200 and 'red' in r['text'].lower(), r['text'])
r = ask(image(bars().resize((2800, 140))), text('Is there any text? Be very brief.')); check('a very wide picture', r['code'] == 200 and r['text'], r['text'])
half = io.BytesIO(); invoice().save(half, 'PNG'); half = half.getvalue()
for n, part in (('damaged base64', {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,@@@'}}), ('not an image', raw(b'hello')), ('half a PNG', raw(half[:len(half) // 2])),
                ('a link', {'type': 'image_url', 'image_url': {'url': 'https://example.com/a.png'}}), ('video', {'type': 'video_url', 'video_url': {'url': 'x'}})):
    r = ask(part, text('hello')); check('a clear error: ' + n, r['code'] == 400, r['text'])
r = ask(text('Repeat exactly: <|patch|> end'), max_tokens=400); check("the image token's name as plain text", r['code'] == 200, r['text'])
r = ask(image(bars()), text('Which month sold the least? One word.'), stream=True); check('streaming', 'march' in r['text'].lower(), r['text'])
big = Image.radial_gradient('L').resize((3840, 2400)).convert('RGB'); u = urllib.parse.urlsplit(URL)
for s in (1.0, 5.0):   # the client leaves while a large picture is read, then while the answer is written
    body = json.dumps({'model': 'x', 'stream': True, 'max_tokens': 500, 'messages': [{'role': 'user', 'content': [image(big), text('Describe it in detail.')]}]}).encode()
    k = socket.create_connection((u.hostname, u.port)); k.sendall(('POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: %s\r\nContent-Length: %d\r\n\r\n' % (HEAD['Authorization'], len(body))).encode() + body); time.sleep(s); k.close()
    r = ask(image(circle('red')), COLOR); check('left after %.0f s: the next request works' % s, 'red' in r['text'].lower(), r['text'])
r = ask(image(big), text('What do you see? One sentence.')); check('a 3840 x 2400 picture', r['code'] == 200 and r['text'], '%d tokens, %s' % (r['n'], r['text']))
print('%d failed' % bad if bad else 'all passed'); sys.exit(bool(bad))
