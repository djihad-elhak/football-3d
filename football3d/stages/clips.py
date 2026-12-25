"""Open the clips, undo mirroring and interlacing, read frames in order.

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
import cv2, json, re, shutil, time, numpy as np
from pathlib import Path

clips = sorted(p for p in Path(VIDEO_DIR).rglob('*') if p.suffix.lower() in VID and '__MACOSX' not in p.parts)
assert clips, f'No video found in {VIDEO_DIR}. Check the download above.'
meta = []
for c, p in enumerate(clips):
    v = cv2.VideoCapture(str(p))
    ok, im = v.read()
    assert ok, f'OpenCV cannot read {p.name}. Convert it to mp4 first.'
    meta.append(
        dict(
            camera=c,
            file=p.name,
            width=im.shape[1],
            height=im.shape[0],
            fps=v.get(cv2.CAP_PROP_FPS),
            frames=int(v.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    )
    num = re.findall(r'ID-(\d+)', p.stem) or re.findall(r'(\d+)$', p.stem)
    meta[-1]['number'] = int(num[-1]) if num and int(num[-1]) <= 6 else c + 1
    meta[-1]['flipped'] = meta[-1]['number'] in FLIP
    v.release()
    print(meta[-1])
if len({round(m['fps'], 2) for m in meta}) > 1:
    print('WARNING: different frame rates, the clips will not stay synchronized')

if len({m['frames'] for m in meta}) > 1:
    print('Note: the clips have different lengths, the shortest one decides.')
LAST = min([START + N_FRAMES] + [m['frames'] for m in meta if m['frames'] > 0])
assert LAST > START, f'START = {START} is after the end of the clips.'
FPS = meta[0]['fps'] if 5 < meta[0]['fps'] < 121 else 25.0


def comb(im, before):
    'measured on moving pixels only. About 1 or less: progressive; clearly above 1: interlaced (moving edges look like a comb)'
    g, h = (cv2.cvtColor(z, cv2.COLOR_BGR2GRAY).astype(np.int16) for z in (im, before))
    mv = np.abs(g - h)[1:-1] > 20
    a = np.abs(g[1:-1] - g[:-2])
    b = np.abs(g[2:] - g[:-2])
    m = mv & (np.maximum(a, b) > 25)
    return float(a[m].mean() / (b[m].mean() + 1e-6)) if m.sum() > 100 else 0.0


for c, p in enumerate(clips):
    v = cv2.VideoCapture(str(p))
    q = []
    old = None
    for f in range(START + 5):
        if not v.grab():
            break
        if f >= START:
            im = v.retrieve()[1]
            if old is not None:
                q.append(comb(im, old))
            old = im
    v.release()
    meta[c]['interlaced'] = bool(q) and float(np.median(q)) > 1.3
    print(
        f"{p.name}: comb score {np.median(q) if q else 0:.2f}",
        '-> de-interlacing' if meta[c]['interlaced'] else '-> progressive, nothing to do',
    )


def clean(c, im):
    'all preprocessing of one image, always in the same order'
    if meta[c]['interlaced']:
        im[1:-1:2] = cv2.addWeighted(im[:-2:2], 0.5, im[2::2], 0.5, 0)[: len(im[1:-1:2])]
    return cv2.flip(im, 1) if meta[c]['flipped'] else im


OPEN = {}


def read(c, a, b):
    'images a to b-1 of camera c; frames are counted one by one because jumping inside AVI files is not exact'
    v, pos = OPEN.pop(c, (None, None))  # the next chunk continues where the last one stopped
    if pos != a:
        if v is not None:
            v.release()
        v, pos = cv2.VideoCapture(str(clips[c])), 0
    for f in range(pos, b):
        if not v.grab():
            break
        if f >= a:
            yield f, clean(c, v.retrieve()[1])
    OPEN[c] = (v, b)
