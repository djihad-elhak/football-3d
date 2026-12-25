"""Match the detections of one player between cameras.

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
GATE = 2.0  # metres: largest distance between two views of one player
LEFT, RIGHT = list(range(3, 11)), list(range(11, 19))
SWAP = list(range(3)) + RIGHT + LEFT
P['w'] = np.where((P['score'] > 0.3) & ~np.isnan(P['kp'][..., 0]), np.clip(P['score'], 0, 1), 0.0)
P['w'][:, [6, 14]] = np.where(P['w'][:, [5, 13]] > 0, 0.3 * P['w'][:, [5, 13]], 0)


def feet():
    G = np.zeros((len(P['cam']), 2))
    for c in range(len(clips)):
        i = np.where(P['cam'] == c)[0]
        if len(i) == 0:
            continue
        bt = np.c_[(P['box'][i, 0] + P['box'][i, 2]) / 2, P['box'][i, 3]]
        G[i] = on_plane(c, bt)
        a = np.nan_to_num(P['kp'][i][:, [9, 17]]).mean(1)
        ok = (P['w'][i][:, [9, 17]] > 0).all(1)
        G[i[ok]] = on_plane(c, a[ok], 0.12)
    return G


IDX = {}
for i, (c, f) in enumerate(zip(P['cam'], P['frame'])):
    IDX.setdefault((int(f), int(c)), []).append(i)


def groups(f, G):
    'groups of detection numbers that show the same player, at most one per camera'
    cl = []
    for c in range(len(clips)):
        D = [i for i in IDX.get((f, c), []) if abs(G[i, 0]) < 54.5 and abs(G[i, 1]) < 36]
        m = {}
        if cl and D:
            d = np.array(
                [[np.linalg.norm((G[k].mean(0) - G[i]) * [1.25, 0.62]) for k in cl] for i in D]
            )  # cameras facing each other: precise along the pitch, less across it (lifted feet)
            tm = np.array(
                [
                    [
                        (P['team'][i] != P['team'][k[0]])
                        * (0.4 if -1 in (P['team'][i], P['team'][k[0]]) else 1.0)
                        for k in cl
                    ]
                    for i in D
                ]
            )  # a different shirt colour costs 1 m
            r, q = linear_sum_assignment(np.minimum(d + tm, GATE + 1))
            m = {a: b for a, b in zip(r, q) if d[a, b] + 0.5 * tm[a, b] < GATE}
        for a, i in enumerate(D):
            if a in m:
                cl[m[a]].append(i)
            else:
                cl.append([i])
    return cl


FRAMES = range(START, LAST)
G = feet()

TORSO = [1, 2, 3, 11, 7, 15]


def pairs(fr):
    out = []
    for f in fr:
        for k in groups(f, G):
            for a in range(len(k)):
                for b in range(a):
                    i, j = k[b], k[a]
                    w = P['w'][i] * P['w'][j] > 0
                    if w[[1, 2, 9, 17]].all() and P['team'][i] == P['team'][j]:
                        out.append((i, j))
    return out
