"""Save the detections and a preview video.

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
out = Path(OUT_DIR)
out.mkdir(exist_ok=True, parents=True)
np.savez_compressed(
    out / 'detections.npz',
    **{'player_' + k: v for k, v in P.items()},
    **{'ball_' + k: v for k, v in B.items()},
    joints=np.array(JOINTS),
    pose_model=POSE,
    meta=json.dumps(meta),
)
COL = {0: (0, 230, 255), 1: (255, 60, 255), -1: (200, 200, 200)}
fps = FPS
cols = 1 if len(clips) == 1 else 2 if len(clips) <= 4 else 3
TW = 1280 if cols == 1 else 960 if cols == 2 else 640
TH = int(TW * 9 / 16) // 2 * 2
rows = -(-len(clips) // cols)


def tile(c, f, im):
    im = im.copy()
    w = max(1, im.shape[1] // 960)
    for i in np.where((P['cam'] == c) & (P['frame'] == f))[0]:
        K, S, col = P['kp'][i], P['score'][i], COL[int(P['team'][i])]
        for a, b in BONES:
            if S[a] > 0.2 and S[b] > 0.2:
                cv2.line(im, tuple(int(z) for z in K[a]), tuple(int(z) for z in K[b]), col, w, cv2.LINE_AA)
    for i in np.where((B['cam'] == c) & (B['frame'] == f))[0]:
        cv2.circle(im, tuple(int(z) for z in B['xy'][i]), 9 * w, (255, 255, 255), w, cv2.LINE_AA)
    s = min(TW / im.shape[1], TH / im.shape[0])
    q = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)[:TH, :TW]
    o = np.zeros((TH, TW, 3), np.uint8)
    o[: q.shape[0], : q.shape[1]] = q
    cv2.putText(o, f"camera {meta[c]['number']}", (12, 28), 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return o


pr = subprocess.Popen(
    [
        'ffmpeg',
        '-y',
        '-loglevel',
        'error',
        '-f',
        'rawvideo',
        '-pix_fmt',
        'bgr24',
        '-s',
        f'{TW*cols}x{TH*rows}',
        '-r',
        str(fps),
        '-i',
        '-',
        '-c:v',
        'libx264',
        '-pix_fmt',
        'yuv420p',
        '-crf',
        '21',
        str(out / 'preview.mp4'),
    ],
    stdin=subprocess.PIPE,
)
PREVIEW = min(LAST, START + 250)  # the preview shows at most 10 s
for items in zip(*[read(c, START, PREVIEW) for c in range(len(clips))]):
    g = np.zeros((TH * rows, TW * cols, 3), np.uint8)
    for c, (f, im) in enumerate(items):
        y, x = c // cols * TH, c % cols * TW
        g[y : y + TH, x : x + TW] = tile(c, f, im)
        first = g if items[0][0] == START else first
    pr.stdin.write(g.tobytes())
pr.stdin.close()
assert pr.wait() == 0, 'ffmpeg failed'
import matplotlib.pyplot as plt

plt.figure(figsize=(16, 9 * rows / cols * 0.95))
plt.imshow(first[..., ::-1])
plt.axis('off')
plt.show()
