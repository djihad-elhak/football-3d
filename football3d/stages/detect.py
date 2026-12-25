"""Detect people, joints and ball candidates, chunk by chunk, resumable.

Runs inside the shared namespace of `football3d.pipeline`.
"""


# ruff: noqa: F821
def on_grass(im, b):
    h = b[3] - b[1]
    x0, x1 = int(max(0, b[0] - 0.3 * h)), int(b[2] + 0.3 * h)
    y0, y1 = int(max(0, b[3] - 0.1 * h)), int(b[3] + 0.2 * h)
    p = im[y0:y1, x0:x1]
    if p.size == 0:
        return True  # feet at the image border
    q = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    return ((q[..., 0] > 30) & (q[..., 0] < 90) & (q[..., 1] > 40)).mean() > 0.35


def shirt(im, K):
    'median Lab colour of the inside of the torso'
    q = K[[3, 11, 15, 7]]
    if np.isnan(q).any():
        return np.full(3, np.nan)
    c = q.mean(0)
    q = np.round(c + 0.65 * (q - c)).astype(np.int32)
    m = np.zeros(im.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, q, 1)
    x, y, w, h = cv2.boundingRect(q)
    x, y = max(x, 0), max(y, 0)
    p, mm = im[y : y + h, x : x + w], m[y : y + h, x : x + w] > 0
    if mm.sum() < 6:
        return np.full(3, np.nan)
    return np.median(cv2.cvtColor(p.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)[mm], 0)


def kit_colours(im, K, S):
    'Lab colour of the shorts (upper thigh) and of the socks (lower leg)'
    o = []
    for a, b, u in ((7, 8, 0.3), (8, 9, 0.6)):
        c = []
        for s in (0, 8):
            if S[a + s] > 0.3 and S[b + s] > 0.3:
                x, y = np.round(K[a + s] + u * (K[b + s] - K[a + s])).astype(int)
                q = im[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
                if q.size:
                    c.append(
                        np.median(
                            cv2.cvtColor(q.astype(np.float32) / 255, cv2.COLOR_BGR2LAB).reshape(-1, 3), 0
                        )
                    )
        o.append(np.mean(c, 0) if c else np.full(3, np.nan))
    return np.concatenate(o)


cdir = Path(OUT_DIR) / 'chunks'
cdir.mkdir(parents=True, exist_ok=True)
TAG = f"{DET_MODEL.split('.')[0]}_{DET_SIZE}_{POSE}_{PLAYER_CONF}_{BALL_CONF}_{int(ONLY_PITCH)}_{BALL_PX[1]}_{RTM_SIZE[1]}_kit_{len(clips)}cam"  # other settings = other chunks
BG = {}


def background(c):
    'median of 25 images spread over the clip: the empty pitch'
    if c not in BG:
        want = set(np.linspace(START, LAST - 1, min(25, LAST - START)).astype(int).tolist())
        BG[c] = np.median(np.stack([im for f, im in read(c, START, LAST) if f in want]), 0).astype(np.uint8)
    return BG[c]


def moving_balls(im, bg, boxes):
    d = cv2.absdiff(im, bg).max(2)
    m = (d > 30).astype(np.uint8)
    for x0, y0, x1, y1 in boxes:
        h = 0.06 * (y1 - y0)
        m[max(0, int(y0 - h)) : int(y1 + h), max(0, int(x0 - h)) : int(x1 + h)] = 0  # not on players
    k, lab, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
    o = []
    lo, hi = BALL_PX
    for i in range(1, k):
        x, y, w, h, area = st[i]
        if not (
            lo <= max(w, h) <= 1.5 * hi
            and lo * 0.7 <= min(w, h) <= hi
            and area > 0.5 * w * h
            and max(w, h) < 2.2 * min(w, h)
        ):
            continue
        r = 9
        ring = m[max(0, y - r) : y + h + r, max(0, x - r) : x + w + r]
        if ring.sum() - area > 0.25 * area:
            continue  # part of something bigger, such as a player the detector missed
        px = im[y : y + h, x : x + w][lab[y : y + h, x : x + w] == i].astype(int)
        b_ = bg[y : y + h, x : x + w][lab[y : y + h, x : x + w] == i].astype(int)
        if px.mean() < b_.mean() + 25:
            continue  # the ball is brighter than the grass, shadows are darker
        o.append((0.05 + 0.10 * area / (w * h) * min(w, h) / max(w, h), ce[i]))
    return sorted(o, key=lambda z: -z[0])[:5]


def run_chunk(a, b):
    P = dict(cam=[], frame=[], box=[], conf=[], kp=[], score=[], lab=[], kit=[])
    B = dict(cam=[], frame=[], xy=[], conf=[])
    T = [0, 0, 0]
    for c in range(len(clips)):
        for f, im in read(c, a, b):
            t0 = time.time()
            r = det.predict(
                im,
                imgsz=DET_SIZE,
                conf=min(PLAYER_CONF, BALL_CONF),
                iou=0.6,
                classes=[0, 32],
                verbose=False,
                device=DEV,
            )[0].boxes
            xy, cl, cf = r.xyxy.cpu().numpy(), r.cls.cpu().numpy(), r.conf.cpu().numpy()
            t1 = time.time()
            bx = [
                (q, s)
                for q, k, s in zip(xy, cl, cf)
                if k == 0 and s > PLAYER_CONF and (not ONLY_PITCH or on_grass(im, q))
            ]
            ps = poses(im, [q for q, _ in bx])
            t2 = time.time()
            T[0] += t1 - t0
            T[1] += t2 - t1
            T[2] += 1
            for (q, s), (K, S) in zip(bx, ps):
                for k, v in zip(P, (c, f, q, s, K, S, shirt(im, K), kit_colours(im, K, S))):
                    P[k].append(v)
            cand = sorted(
                [(s, (q[:2] + q[2:]) / 2) for q, k, s in zip(xy, cl, cf) if k == 32 and s > BALL_CONF],
                key=lambda z: -z[0],
            )[:3]
            cand += [
                (s, q)
                for s, q in moving_balls(im, background(c), [q for q, _ in bx])
                if all(np.linalg.norm(q - z) > 12 for _, z in cand)
            ]
            for s, q in cand:
                for k, v in zip(B, (c, f, q, s)):
                    B[k].append(v)
    shp = dict(
        cam=(0,),
        frame=(0,),
        box=(0, 4),
        conf=(0,),
        kp=(0, 19, 2),
        score=(0, 19),
        lab=(0, 3),
        kit=(0, 6),
        xy=(0, 2),
    )
    arr = lambda D: {
        k: np.array(v) if v else np.zeros(shp[k], int if k in ('cam', 'frame') else float)
        for k, v in D.items()
    }
    return arr(P), arr(B), T


for c in range(len(clips)):
    if not all((cdir / f'{TAG}_{a}_{min(a + CHUNK, LAST)}.npz').exists() for a in range(START, LAST, CHUNK)):
        background(c)
det.predict(
    np.zeros((64, 64, 3), np.uint8), imgsz=DET_SIZE, verbose=False, device=DEV
)  # warm-up, so that the speed is honest
files = []
t00 = time.time()
starts = list(range(START, LAST, CHUNK))
for i, a in enumerate(starts):
    b = min(a + CHUNK, LAST)
    fn = cdir / f'{TAG}_{a}_{b}.npz'
    files.append(fn)
    if (
        not fn.exists() and Path('/kaggle/input').exists()
    ):  # results of an earlier run, added with Add Input, are used again
        old = list(Path('/kaggle/input').rglob(fn.name))
        if old:
            shutil.copy(old[0], fn)
    if fn.exists():
        print(f'{fn.name}: already done, skipped')
        continue
    p_, b_, T = run_chunk(a, b)
    tmp = fn.with_name('tmp_' + fn.name)
    np.savez_compressed(
        tmp,
        **{'P_' + k: v for k, v in p_.items()},
        **{'B_' + k: v for k, v in b_.items()},
        T=np.array(T),
        unmirrored=1,
    )
    tmp.rename(fn)
    print(
        f'chunk {i+1}/{len(starts)}: frames {a}-{b-1}, {len(p_["cam"])} players, {len(b_["cam"])} ball candidates, {T[2]/(T[0]+T[1]):.1f} images/s, {(time.time()-t00)/60:.1f} min so far',
        flush=True,
    )
Z = [np.load(f) for f in files]
wrong, wrongB = [
    np.concatenate([np.full(len(z[q]), 'unmirrored' not in z.files) for z in Z]) for q in ('P_cam', 'B_cam')
]
P = {
    k: np.concatenate([z['P_' + k] for z in Z])
    for k in ('cam', 'frame', 'box', 'conf', 'kp', 'score', 'lab', 'kit')
}
B = {k: np.concatenate([z['B_' + k] for z in Z]) for k in ('cam', 'frame', 'xy', 'conf')}
SW_ = list(range(3)) + list(range(11, 19)) + list(range(3, 11))
for m in meta:  # the first version did not un-mirror cameras 2 and 6: do it now
    if not m['flipped']:
        continue
    i, j, w_ = (
        np.where(wrong & (P['cam'] == m['camera']))[0],
        np.where(wrongB & (B['cam'] == m['camera']))[0],
        m['width'] - 1,
    )
    P['kp'][i] = P['kp'][i][:, SW_]
    P['kp'][i, :, 0] = w_ - P['kp'][i, :, 0]
    P['score'][i] = P['score'][i][:, SW_]
    P['box'][i] = np.c_[w_ - P['box'][i, 2], P['box'][i, 1], w_ - P['box'][i, 0], P['box'][i, 3]]
    B['xy'][j, 0] = w_ - B['xy'][j, 0]
T_det, T_pose, n = np.sum([z['T'] for z in Z], 0)
got = {c: len(set(P['frame'][P['cam'] == c])) for c in range(len(clips))}
print('frames with players, per camera:', got)
assert len(P['cam']), 'No player found. Try ONLY_PITCH = False or a lower PLAYER_CONF.'
