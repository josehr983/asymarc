# SPDX-License-Identifier: MIT
"""Images for glimmer_server.py: finds them in a chat request, sizes them as Glimmer's image processor does and has asymarc-vision
turn them into the vectors that take their place in the prompt. The encoder starts with the first image and ends when idle."""
import base64, binascii, hashlib, io, math, os, subprocess, tempfile, threading, time
from PIL import Image, ImageOps

CELL = 28                                                        # 14-pixel patches merged 2 x 2: one token
MAX_TOKENS = int(os.environ.get('GLIM_VIS_MAX_TOKENS', '4096'))   # per image; the model's own limit is 4096
IDLE = float(os.environ.get('GLIM_VIS_IDLE', '600'))              # seconds without images before the encoder frees its memory
MAX_BYTES, MAX_PIXELS = 64 << 20, 120_000_000
IMAGE_START, IMAGE_END, PATCH = 200080, 200081, 200092
Image.MAX_IMAGE_PIXELS = None                                    # checked below, before the pixels are read

def grid(w, h, max_tokens=MAX_TOKENS):
    """Columns and rows of tokens: the closest aspect ratio within the limit (transformers' get_aspect_ratio_preserving_size)."""
    nh, nw = h / CELL, w / CELL
    ratio = nw / nh
    if nh * nw > max_tokens:
        nh = math.sqrt(max_tokens / ratio); nw = nh * ratio
    best = None
    for a in (math.floor(nh), math.ceil(nh)):
        for b in (math.floor(nw), math.ceil(nw)):
            if a < 1 or b < 1 or a * b > max_tokens: continue
            d = abs(a / b - h / w)
            if best is None or d < best[0] or (d == best[0] and a * b > best[1] * best[2]): best = (d, a, b)
    a, b = (best[1], best[2]) if best else (max(1, round(nh)), max(1, round(nw)))
    a, b = min(a, max_tokens), min(b, max_tokens)
    return b, a

def _bytes(part):
    v = part.get('image_url', part.get('image', part.get('source')))
    if isinstance(v, dict): v = v.get('url') or v.get('data')
    if not isinstance(v, str) or not v: raise ValueError('an image without data')
    if v.startswith('data:'):
        head, _, v = v.partition(',')
        if ';base64' not in head: raise ValueError('an image must come as base64')
    elif '://' in v[:12]:
        raise ValueError('send the image itself (data:image/...;base64,...): this server does not download image links')
    if len(v) > MAX_BYTES * 4 // 3 + 4: raise ValueError('an image over %d MB' % (MAX_BYTES >> 20))
    try: return base64.b64decode(''.join(v.split()), validate=True)
    except (binascii.Error, ValueError): raise ValueError('an image with damaged base64')

def _open(data):
    try:
        im = Image.open(io.BytesIO(data))
        if im.size[0] * im.size[1] > MAX_PIXELS: raise ValueError('an image over %d megapixels' % (MAX_PIXELS // 1_000_000))
        im = ImageOps.exif_transpose(im)                          # phones store the turn apart from the pixels
        if im.mode in ('RGBA', 'LA', 'PA') or 'transparency' in im.info:
            im = im.convert('RGBA'); im = Image.alpha_composite(Image.new('RGBA', im.size, 'white'), im)
        return im.convert('RGB')
    except ValueError: raise
    except Exception as e: raise ValueError('an image that cannot be read (PNG, JPEG, WebP, GIF or BMP): %s' % type(e).__name__)

class Picture:
    def __init__(self, data):
        im = _open(data)
        self.nx, self.ny = grid(*im.size)
        self.n = self.nx * self.ny
        size = (self.nx * CELL, self.ny * CELL)
        if im.size != size: im = im.resize(size, Image.Resampling.LANCZOS)
        self.size, self.rgb = size, im.tobytes()
        self.hash = hashlib.sha256(b'%d %d ' % size + self.rgb).hexdigest()[:16]   # of the pixels the encoder sees

_seen, _seen_lock = {}, threading.Lock()                          # the last requests' pictures: a chat sends all of them on every turn
def picture(data):
    k = hashlib.sha256(data).digest()
    with _seen_lock:
        p = _seen.pop(k, None)
        if p: _seen[k] = p; return p
    p = Picture(data)
    with _seen_lock:
        _seen[k] = p
        while len(_seen) > 1 and sum(len(x.rgb) for x in _seen.values()) > (96 << 20): _seen.pop(next(iter(_seen)))
    return p

def collect(messages):
    """The request's images in the order the template writes them; ValueError for what the engine cannot take."""
    out = []
    for m in messages:
        c = m.get('content')
        if not isinstance(c, list): continue
        for part in c:
            t = part.get('type', '') if isinstance(part, dict) else ''
            if t in ('image', 'input_image', 'image_url'): out.append(picture(_bytes(part)))
            elif t in ('video', 'input_video', 'video_url'): raise ValueError('video is not supported yet: send images')
            elif t in ('audio', 'input_audio'): raise ValueError('this model does not take audio')
    return out

def expand(ids, pics):
    """Each <|patch|> the template wrote -> <|image_start|> n x <|patch|> <|image_end|>; returns the ids and [(position, picture)]."""
    if not pics: return ids, []                                   # a chat may write the token's name as plain text
    if ids.count(PATCH) != len(pics): raise ValueError('%d images for %d places in the prompt' % (len(pics), ids.count(PATCH)))
    out, at, it = [], [], iter(pics)
    for t in ids:
        if t != PATCH: out.append(t); continue
        p = next(it)
        out.append(IMAGE_START); at.append((len(out), p)); out += [PATCH] * p.n; out.append(IMAGE_END)
    return out, at

class Encoder:
    """asymarc-vision, one image at a time (the caller holds the engine's lock)."""
    def __init__(self, cmd, env=None):
        self.cmd, self.env, self.p, self.lock, self.last = cmd, env, None, threading.Lock(), 0.0
        self.dir = tempfile.mkdtemp(prefix='asymarc_vision_')
        threading.Thread(target=self._reaper, daemon=True).start()
    def _reaper(self):
        while True:
            time.sleep(5)
            with self.lock:
                if self.p and time.monotonic() - self.last > IDLE: self._stop(); print('image encoder: idle, memory freed', flush=True)
    def _stop(self):
        p, self.p = self.p, None
        if p:
            try: p.stdin.close(); p.wait(5)
            except Exception: p.kill(); p.wait()
    def _start(self):
        t = time.monotonic()
        self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=dict(os.environ, **(self.env or {})))
        for line in self.p.stdout:
            if line.startswith('READY'): break
            if line.startswith('ERR'): self._stop(); raise RuntimeError(line[4:].strip())
        else: self._stop(); raise RuntimeError('the image encoder did not start')
        print('image encoder: loaded in %.1f s' % (time.monotonic() - t), flush=True)
    def encode(self, pic):
        """The picture's vectors as a file (remove it after use)."""
        with self.lock:
            src, dst = os.path.join(self.dir, 'in.rgb'), os.path.join(self.dir, pic.hash + '.f32')
            with open(src, 'wb') as f: f.write(pic.rgb)
            try:
                for attempt in (0, 1):                             # a dead process is started again once
                    try:
                        if not self.p or self.p.poll() is not None: self._stop(); self._start()
                        self.p.stdin.write('ENC %s %d %d %s\n' % (src, *pic.size, dst)); self.p.stdin.flush()
                        r = self.p.stdout.readline().split(None, 5)
                        if r: break
                        raise OSError('the image encoder ended')
                    except OSError:
                        self._stop()
                        if attempt: raise RuntimeError('the image encoder stopped')
                if r[0] != 'OK' or int(r[1]) != pic.n: raise RuntimeError('image encoder: ' + ' '.join(r))
                print('  image %dx%d: %d tokens in %.0f ms' % (*pic.size, pic.n, float(r[4])), flush=True)
                return dst
            finally:
                self.last = time.monotonic(); os.remove(src)