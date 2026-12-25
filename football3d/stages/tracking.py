"""Link the players over time.

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
# ---- tracking on the merged sequence
NF = len(FRAMES)
tracks = []
for f, ob in enumerate(OBS):
    act = [t for t in tracks if f - t['last'] <= 2 * FPS]
    pred = [t['x'] + t['v'] * min(f - t['last'], FPS / 2) for t in act]
    m = {}
    if act and ob:
        C = np.array(
            [
                [np.linalg.norm(p - o[0]) + 0.8 * (max(t['tm'], key=t['tm'].get) not in o[1]) for o in ob]
                for t, p in zip(act, pred)
            ]
        )
        lim = np.array([1.5 + min(1.5, 0.06 * (f - t['last'])) for t in act])
        r, q = linear_sum_assignment(np.minimum(C, 4))
        m = {b: a for a, b in zip(r, q) if C[a, b] < lim[a]}
    for b, o in enumerate(ob):
        if b in m:
            t = act[m[b]]
            dt = f - t['last']
            e = o[0] - pred[m[b]]
            t['x'] = pred[m[b]] + 0.5 * e
            t['v'] = np.clip(t['v'] + 0.08 * e / dt, -9 / FPS, 9 / FPS)
            t['last'] = f
        elif o[3] < 2:
            continue
        else:
            t = dict(x=o[0], v=np.zeros(2), last=f, ob={}, kp={}, tm={}, ix={})
            tracks.append(t)
        t['ob'][f] = o[0]
        t['kp'][f] = o[2]
        t['ix'][f] = o[4]
        for z in o[1]:
            t['tm'][z] = t['tm'].get(z, 0) + 1


def lab_of(t):
    q = P['feat'][[i for k in t['ix'].values() for i in k]]
    q = q[~np.isnan(q).any(1)]
    return np.median(q, 0) if len(q) else np.full(9, np.nan)


def colour_gap(a, b):
    d = lab_of(a) - lab_of(b)
    return 0.0 if np.isnan(d).any() else float(np.linalg.norm(d))


while True:  # join tracks that continue each other
    best = None
    for a in tracks:
        ea = max(a['ob'])
        for b in tracks:
            sb = min(b['ob'])
            g = sb - ea
            if a is b or not -2.5 * FPS < g <= 3 * FPS or max(b['ob']) <= ea or min(a['ob']) >= sb:
                continue
            if g <= 0:
                both = [q for q in a['ob'] if q in b['ob']]
                d = (
                    np.mean([np.linalg.norm(a['ob'][q] - b['ob'][q]) for q in both])
                    if both
                    else np.linalg.norm(a['ob'][ea] - b['ob'][sb])
                ) * 0.8 + 0.02 * colour_gap(a, b)
                if d < 2.2 and (best is None or d < best[0]):
                    best = (d, a, b)
                continue
            la, lb = [q for q in sorted(a['ob']) if q > ea - 0.4 * FPS], [
                q for q in sorted(b['ob']) if q < sb + 0.4 * FPS
            ]
            if min(len(la), len(lb)) < 6:
                la, lb = [q for q in sorted(a['ob']) if q > ea - 1.2 * FPS], [
                    q for q in sorted(b['ob']) if q < sb + 1.2 * FPS
                ]  # seen only now and then: a longer window for the speed
            va = (a['ob'][la[-1]] - a['ob'][la[0]]) / max(la[-1] - la[0], 1)
            vb = (b['ob'][lb[-1]] - b['ob'][lb[0]]) / max(lb[-1] - lb[0], 1)
            d = np.linalg.norm(a['ob'][ea] + (va + vb) / 2 * g - b['ob'][sb]) / (
                1 + 0.04 * g
            ) + 0.04 * colour_gap(a, b)
            side_ = (
                all(abs(z['ob'][q][1]) > HW - 3 for z, q in ((a, ea), (b, sb)))
                and a['ob'][ea][1] * b['ob'][sb][1] > 0
            )  # assistant referee: alone on his touchline, he may change speed while nobody films him
            if d < (4.0 if side_ else 1.8) and (best is None or d < best[0]):
                best = (d, a, b)
    if best is None:
        break
    _, a, b = best
    for q in ('ob', 'kp', 'ix'):
        a[q] = {
            **b[q],
            **{f: v for f, v in a[q].items() if f not in b[q] or len(a['ix'][f]) >= len(b['ix'].get(f, []))},
        }
    for z, n_ in b['tm'].items():
        a['tm'][z] = a['tm'].get(z, 0) + n_
    tracks = [t for t in tracks if t is not b]


def side_by_side(a, b):
    'mean distance while both exist, share of these frames where both are really seen'
    s, e = max(min(a['ob']), min(b['ob'])), min(max(a['ob']), max(b['ob']))
    if e - s < 3:
        return 9.0, 1.0
    r = np.arange(s, e + 1)
    q = [
        np.stack([np.interp(r, sorted(t['ob']), [t['ob'][z][d] for z in sorted(t['ob'])]) for d in (0, 1)], 1)
        for t in (a, b)
    ]
    return float(np.linalg.norm(q[0] - q[1], axis=1).mean()), len(
        [f for f in r if f in a['ob'] and f in b['ob']]
    ) / len(r)


done = False
memo = {}
while (
    not done
):  # one player that jumps between two tracks: close together, but almost never seen at the same time
    done = True
    for a in tracks:
        for b in tracks:
            if a is b:
                continue
            if max(b['ob']) < min(a['ob']) or max(a['ob']) < min(b['ob']):
                continue
            key = (id(a), len(a['ob']), id(b), len(b['ob']))
            if key not in memo:
                memo[key] = memo[(key[2], key[3], key[0], key[1])] = side_by_side(a, b)
            d, both = memo[key]
            if d < (3.0 if both < 0.1 else 1.8) and both < 0.4 and colour_gap(a, b) < 30:
                for q in ('ob', 'kp', 'ix'):
                    a[q] = {
                        **b[q],
                        **{
                            f: v
                            for f, v in a[q].items()
                            if f not in b[q] or len(a['ix'][f]) >= len(b['ix'].get(f, []))
                        },
                    }
                for z, n_ in b['tm'].items():
                    a['tm'][z] = a['tm'].get(z, 0) + n_
                tracks = [t for t in tracks if t is not b]
                done = False
                break
        if not done:
            break
drop = set()  # two tracks on the same player: keep the longer one
for i, a in enumerate(tracks):
    for j, b in enumerate(tracks):
        if i == j or len(a['ob']) > len(b['ob']) or (len(a['ob']) == len(b['ob']) and i < j) or j in drop:
            continue
        pa, pb = [
            np.stack(
                [
                    np.interp(
                        sorted(a['ob']),
                        sorted(t['ob']),
                        [t['ob'][q][d] for q in sorted(t['ob'])],
                        left=1e3,
                        right=1e3,
                    )
                    for d in (0, 1)
                ],
                1,
            )
            for t in (a, b)
        ]
        if (np.linalg.norm(pa - pb, axis=1) < 1.6).mean() > 0.5 and colour_gap(a, b) < 30:
            drop.add(i)
tracks = [t for i, t in enumerate(tracks) if i not in drop]
nmv = lambda t: sum((~np.isnan(k[:, 0])).sum() >= 10 for k in t['kp'].values())
tracks = [t for t in tracks if len(t['ob']) >= min(FPS, NF / 2) and nmv(t) >= 5]
NT = len(tracks)
assert NT, 'No stable track.'
LABS = np.stack([lab_of(t) for t in tracks])
TEAM = []
for t, q in zip(tracks, LABS):  # one team per track, from its median shirt colour
    if centres is None or np.isnan(q).any():
        TEAM.append(max(t['tm'], key=t['tm'].get))
        continue
    d = np.linalg.norm(centres - q, axis=1)
    TEAM.append(int(d.argmin()) if d.min() < 0.5 * np.linalg.norm(centres[0] - centres[1]) else -1)
odd = lambda n, L: max(3, min(n, L if L % 2 else L - 1))


def smooth(y, n):
    n = odd(n, len(y))
    return savgol_filter(y, n, min(2, n - 1), axis=0) if len(y) >= 3 else y


W = lambda sec: int(sec * FPS) // 2 * 2 + 1

for t in tracks:  # clip edge: a player seen a moment too late, or lost a moment too early, was there
    for edge, near, step in ((0, min(t['ob']), 1), (NF - 1, max(t['ob']), -1)):
        if 0 < abs(near - edge) <= 0.6 * FPS:
            o_ = sorted(t['ob'], key=lambda z: abs(z - near))[: int(0.4 * FPS)]
            v_ = (t['ob'][o_[-1]] - t['ob'][near]) / max(abs(o_[-1] - near), 1)
            t['ob'][edge] = t['ob'][near] - v_ * abs(near - edge)
            t['kp'][edge] = np.full((19, 3), np.nan)
            t['ix'][edge] = []
