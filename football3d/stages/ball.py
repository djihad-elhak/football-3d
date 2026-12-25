"""Ball path with events: flight, roll, touch, bounce (paper, Sec. 3.4).

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
# white spots of the pitch look like a ball: remove what stays at the same place in the image for a large part of the clip
okb = np.ones(len(B['cam']), bool)
for c in range(len(clips)):
    i = np.where(B['cam'] == c)[0]
    if len(i) == 0:
        continue
    same = np.linalg.norm(B['xy'][i][:, None] - B['xy'][i][None], axis=2) < 6
    share = np.array([len(set(B['frame'][i[r]])) for r in same]) / NF
    marks = project(PM[c], np.array([[41.5, 0, 0], [-41.5, 0, 0], [0, 0, 0.0]]))
    on_mark = np.min(np.linalg.norm(B['xy'][i][:, None] - marks[None], axis=2), 1) < 12
    okb[i[(share > 0.4) | (on_mark & (share > 0.12))]] = False
print(f'false balls removed (penalty spots and other fixed marks): {(~okb).sum()} of {len(okb)}')
B3 = {k: v[okb] for k, v in B.items()}
hyp = []
BI = {}
for i, (c, f) in enumerate(zip(B3['cam'], B3['frame'])):
    BI.setdefault(int(f), []).append(i)
for f in FRAMES:
    q = BI.get(f, [])
    for a in range(len(q)):
        for b in range(a):
            i, j = q[a], q[b]
            if B3['cam'][i] == B3['cam'][j]:
                continue
            X = triangulate(
                [B3['cam'][i], B3['cam'][j]],
                np.stack([B3['xy'][i][None], B3['xy'][j][None]]),
                np.ones((2, 1)),
            )[0]
            e = max(np.linalg.norm(project(PM[B3['cam'][z]], X) - B3['xy'][z]) for z in (i, j))
            if e < 15 and -0.7 < X[2] < 25 and abs(X[0]) < 56 and abs(X[1]) < 38:
                hyp.append((f - START, X, 0.3 + min(B3['conf'][i], 0.5) + min(B3['conf'][j], 0.5) - e / 30))
    for i in q:
        g_ = on_plane(int(B3['cam'][i]), B3['xy'][i][None], 0.11)[0]
        if abs(g_[0]) < 53.5 and abs(g_[1]) < 35:
            hyp.append((f - START, np.array([*g_, 0.11]), 0.6 * min(B3['conf'][i], 0.5)))
# ---- physical path of the ball: free flight (gravity) or rolling between a few sharp events (kick, touch, bounce)
G_ = 9.81


def line_fit(s, y, w, sg):
    'robust straight line y = a + b s, returns the normalised residuals'
    ww = w
    for _ in range(3):
        W0 = ww * ww
        S0, S1, S2 = W0.sum(), (W0 * s).sum(), (W0 * s * s).sum()
        D = S0 * S2 - S1 * S1 + 1e-12
        Y0, Y1 = (W0 * y).sum(), (W0 * s * y).sum()
        b = (S0 * Y1 - S1 * Y0) / D
        a = (Y0 - b * S1) / S0
        z = (y - a - b * s) / sg
        ww = w / np.sqrt(1 + z * z / 4)
    return np.minimum(z * z, 9) * w * w


def ball_events(r, Y, V, pen=9.0):
    'r: frames, Y: 3D points, V: how sure -> numbers of the points where the motion changes, and flying (1) or rolling (0) in between (dynamic programming)'
    n = len(r)
    t = r / FPS
    best = np.full(n, 1e18)
    best[0] = 0
    back = np.zeros(n, int)
    kind = np.zeros(n, int)
    for b in range(1, n):
        for a in range(b - 1, -1, -1):
            if t[b] - t[a] > 2.4 and b - a > 1:
                break
            s = t[a : b + 1] - t[a]
            w = V[a : b + 1]
            y = Y[a : b + 1]
            c = (
                [0.0, 0.0]
                if len(s) == 2
                else [
                    float((line_fit(s, y[:, 0] + 0.4 * s * 0, w, 0.10) + line_fit(s, y[:, 1], w, 0.16)).sum())
                ]
                * 2
            )
            c[1] += float(line_fit(s, y[:, 2] + 0.5 * G_ * s * s, w, 0.06).sum()) + 0.5
            c[0] += float((np.minimum(((y[:, 2] - 0.11) / 0.08) ** 2, 9) * w * w).sum())
            k = int(c[1] < c[0])
            v = best[a] + c[k] + pen
            if v < best[b]:
                best[b], back[b], kind[b] = v, a, k
    o, kd = [n - 1], []
    while o[-1] > 0:
        kd.append(int(kind[o[-1]]))
        o.append(int(back[o[-1]]))
    return o[::-1], kd[::-1]


def ball_path(N_, C_, t):
    'N_: time, x, y, z of the events; C_: per segment the bend in x, y, z (gravity) and how the bend changes (air drag) -> positions and speeds at times t'
    i = np.clip(np.searchsorted(N_[:, 0], t, side='right') - 1, 0, len(N_) - 2)
    T_ = np.maximum(N_[i + 1, 0] - N_[i, 0], 1e-3)[:, None]
    s = (t - N_[i, 0])[:, None]
    m = (N_[i + 1, 1:] - N_[i, 1:]) / T_
    A_, D_ = C_[i, :3], C_[i, 3:]
    g = s * (T_ - s)
    h = s - T_ / 2
    return N_[i, 1:] + m * s + g * (A_ + h * D_), m + (T_ - 2 * s) * (A_ + h * D_) + g * D_


def refine_ball(r, Y, ev, kd, obs):
    'all events and bends together, against the image positions. obs: rows of frame, camera, u, v'
    n = len(ev)
    t0_ = r[ev] / FPS
    N0 = np.c_[t0_, Y[ev]]
    kd = np.array(kd)
    tf, cam_, uv_ = obs[:, 0] / FPS, obs[:, 1].astype(int), obs[:, 2:]
    M = PM[cam_]
    g0 = np.where(kd == 1, 0.5 * G_, 0.0)
    cs = np.array([1.2, 1.2])
    fly = np.r_[kd[0], np.maximum(kd[:-1], kd[1:]), kd[-1]] if n > 2 else np.array([kd[0]] * 2)

    def unpack(p):
        return (
            np.c_[t0_ + p[:n] / FPS, N0[:, 1:] + p[n : 4 * n].reshape(n, 3)],
            np.c_[
                p[4 * n : 6 * n - 2].reshape(n - 1, 2) * cs,
                g0 + p[6 * n - 2 : 7 * n - 3] * np.where(kd == 1, 0.35, 0.1),
                p[7 * n - 3 :].reshape(n - 1, 3) * np.where(np.diff(t0_) > 0.8, 1.0, 0.02)[:, None],
            ],
        )

    def res(p):
        N_, C_ = unpack(p)
        X, _ = ball_path(N_, C_, tf)
        h = np.einsum('nab,nb->na', M[:, :, :3], X) + M[:, :, 3]
        e = (h[:, :2] / h[:, 2:] - uv_) / 1.5
        q = np.linalg.norm(e, axis=1)
        e = e * (np.sqrt(np.log1p(q * q / 9) * 9) / (q + 1e-9))[:, None]
        gap = np.diff(N_[:, 0]) * FPS
        T_ = np.diff(t0_)[:, None]
        return np.r_[
            e.ravel(),
            p[:n] / 2.5,
            p[n : 4 * n] / 6,
            p[4 * n :],
            np.minimum(N_[:, 3] - 0.11, 0) / 0.01,
            np.where(fly == 0, (N_[:, 3] - 0.11) / 0.02, 0),
            np.minimum(gap - 1, 0) * 5,
        ]

    kw = {}
    if n > 25:  # long clips: say which numbers influence which residual, this is much faster
        from scipy.sparse import lil_matrix

        m_ = len(obs)
        node = lambda i: [i, n + 3 * i, n + 3 * i + 1, n + 3 * i + 2]
        sg_ = lambda i: [
            4 * n + 2 * i,
            4 * n + 2 * i + 1,
            6 * n - 2 + i,
            *range(7 * n - 3 + 3 * i, 7 * n + 3 * i),
        ]
        A_ = lil_matrix((len(res(np.zeros(10 * n - 6))), 10 * n - 6), dtype=np.int8)
        for a, i in enumerate(np.clip(np.searchsorted(t0_, tf, side='right') - 1, 0, n - 2)):
            c = [z for j in (i - 1, i, i + 1) if 0 <= j < n - 1 for z in (*node(j), *node(j + 1), *sg_(j))]
            A_[2 * a, c] = 1
            A_[2 * a + 1, c] = 1
        o_ = 2 * m_
        for z in range(n):
            A_[o_ + z, z] = 1
        for z in range(3 * n):
            A_[o_ + n + z, n + z] = 1
        q0 = o_ + 4 * n + 6 * n - 6
        for z in range(6 * n - 6):
            A_[o_ + 4 * n + z, 4 * n + z] = 1
        for i in range(n):
            A_[q0 + i, n + 3 * i + 2] = 1
            A_[q0 + n + i, n + 3 * i + 2] = 1
        for i in range(n - 1):
            A_[q0 + 2 * n + i, [i, i + 1]] = 1
        kw = dict(jac_sparsity=A_, tr_solver='lsmr')
    p = least_squares(
        res,
        np.zeros(10 * n - 6),
        x_scale=np.r_[np.full(n, 0.5), np.full(3 * n, 0.1), np.ones(6 * (n - 1))],
        max_nfev=60,
        **kw,
    ).x
    e = res(p)[: 2 * len(obs)].reshape(-1, 2)
    return (*unpack(p), e)


def solve_ball(r, Y, V, RJ_, obs_of):
    'events that no physics can explain (a turn in the air with nobody near) are removed, then everything is fitted again'
    ev, kd = ball_events(r, Y, V)
    for _ in range(60):
        ob_ = obs_of(r, Y, ev, kd)
        if len(ob_) < 4:
            return None, None, None, None
        N_, C_, e = refine_ball(r, Y, ev, kd, ob_)
        found = []
        for i in range(1, len(ev) - 1):
            a, b = (
                ball_path(N_, C_, np.array([N_[i, 0] - 1e-4]))[1][0],
                ball_path(N_, C_, np.array([N_[i, 0] + 1e-4]))[1][0],
            )
            dv = np.linalg.norm(b - a)
            f = int(np.clip(round(N_[i, 0] * FPS), 0, NF - 1))
            near = np.nan_to_num(
                np.linalg.norm(RJ_[:, max(0, f - 1) : f + 2] - N_[i, 1:], axis=3), nan=99
            ).min()
            bounce = N_[i, 3] < 0.35 and a[2] < -0.4 and b[2] > a[2] + 0.8
            bad = (
                0
                if bounce
                else (
                    100 - dv
                    if near > 0.8 and N_[i, 3] > 0.35
                    else 50 - dv if dv < 1.6 and (kd[i - 1] == kd[i]) else 0
                )
            )
            if bad > 0:
                found.append((bad, i))
        if not found:
            break
        out_i = []  # the worst first; in long clips several at once, if they are not neighbours
        for _, i in sorted(found, reverse=True):
            if len(out_i) < max(1, len(ev) // 15) and all(abs(i - z) > 2 for z in out_i):
                out_i.append(i)
        for i in sorted(out_i, reverse=True):
            ev = ev[:i] + ev[i + 1 :]
            kd = kd[: i - 1] + [max(kd[i - 1], kd[i])] + kd[i + 1 :]
    return N_, C_, kd, e


BALL = np.full((NF, 3), np.nan)
BVEL = BALL.copy()
FLIGHT, TOUCH, BOUNCE = [], [], []


def ball_at(f):
    'ball at any moment, also between two frames'
    for N_, C_ in FLIGHT:
        if N_[0, 0] - 1e-6 <= f / FPS <= N_[-1, 0] + 1e-6 or (
            f < NF and have[int(f)] and abs(f / FPS - np.clip(f / FPS, N_[0, 0], N_[-1, 0])) < 0.1
        ):
            q = ball_path(N_, C_, np.array([f / FPS]))[0][0]
            return np.r_[q[:2], max(q[2], 0.11)]
    return np.full(3, np.nan)


if hyp:
    S_, prev = [], []
    for i, (f, X, s) in enumerate(hyp):
        best, p = s, -1
        for j in range(i - 1, -1, -1):
            g = f - hyp[j][0]
            if g > 2.5 * FPS:
                break
            if g < 1:
                continue
            dd = np.linalg.norm(X - hyp[j][1])
            val = S_[j] + s - 0.02 * (g - 1) - 0.15 * dd / g * 25 / FPS
            if dd < 0.7 + 38 * g / FPS and (g <= FPS or max(X[2], hyp[j][1][2]) > 2.0) and val > best:
                best, p = val, j
        S_.append(best)
        prev.append(p)
    i = int(np.argmax(S_))
    path = []
    while i >= 0:
        path.append(i)
        i = prev[i]
    path = path[::-1]
    ff = np.array([hyp[i][0] for i in path])
    XX = np.array([hyp[i][1] for i in path])
    # islands: a few points far from the flight between their neighbours are false targets
    while len(ff) > 6:
        jump = [
            i
            for i in range(1, len(ff))
            if ff[i] - ff[i - 1] > 4
            or np.linalg.norm(XX[i] - XX[i - 1]) > 0.5 + 1.0 * (ff[i] - ff[i - 1]) * 25 / FPS
        ]
        cutp = [0] + jump + [len(ff)]
        kill = None
        for a in range(1, len(cutp) - 2):
            i, j = cutp[a], cutp[a + 1]
            for b in range(a, min(a + 4, len(cutp) - 2)):  # one or several neighbouring islands
                j = cutp[b + 1]
                u, v = i - 1, j
                T_ = (ff[v] - ff[u]) / FPS
                if ff[j - 1] - ff[i] > FPS or T_ > 2.5 or np.linalg.norm(XX[v] - XX[u]) / T_ > 35:
                    continue
                s_ = (ff[i:j] - ff[u]) / FPS
                q = XX[u] + (XX[v] - XX[u]) * (s_ / T_)[:, None]
                air = max(XX[u, 2], XX[v, 2]) > 1.0
                q[:, 2] += 4.905 * s_ * (T_ - s_) if air else 0
                if (
                    np.median(np.linalg.norm(XX[i:j] - q, axis=1)) > (3.0 if air else 2.0)
                    and j - i < 0.6 * FPS * T_
                ):
                    kill = (i, j)
        if kill is None:
            break
        ff = np.delete(ff, np.s_[kill[0] : kill[1]])
        XX = np.delete(XX, np.s_[kill[0] : kill[1]], 0)
    seg = [s for s in np.split(np.arange(len(ff)), np.where(np.diff(ff) > 2.4 * FPS)[0] + 1) if len(s) > 3]
    raw_ = {int(f): x for f, x in zip(ff, XX)}

    def obs_of(r, Y, ev, kd):
        'the image points that belong to the ball: close to its projected path'
        Xi = ball_path(
            np.c_[r[ev] / FPS, Y[ev]],
            np.c_[np.zeros((len(kd), 2)), np.array(kd) * 0.5 * G_, np.zeros((len(kd), 3))],
            np.arange(r[0], r[-1] + 1) / FPS,
        )[0]
        o = []
        for i, (c, f) in enumerate(zip(B3['cam'], B3['frame'])):
            f = int(f) - START
            if r[0] <= f <= r[-1] and np.linalg.norm(
                project(PM[int(c)], (raw_[f] if f in raw_ else Xi[f - r[0]])[None])[0] - B3['xy'][i]
            ) < (14 if f in raw_ else 25):
                o.append((f, int(c), *B3['xy'][i]))
        return np.array(o)

    px_ = []
    for s in seg:
        N_, C_, kd_, e_ = solve_ball(
            ff[s], XX[s], np.where(np.abs(XX[s, 2] - 0.11) < 1e-9, 0.3, 1.0), RJ, obs_of
        )
        if N_ is None:
            continue
        FLIGHT.append((N_, C_))
        px_.append(np.linalg.norm(e_ * 1.5, axis=1))
        r = np.arange(ff[s[0]], ff[s[-1]] + 1)
        BALL[r], BVEL[r] = ball_path(N_, C_, r / FPS)
        BALL[r, 2] = np.maximum(BALL[r, 2], 0.11)
        for q in range(1, len(N_) - 1):
            t_, b_ = N_[q, 0], N_[q, 1:]
            v0, v1 = [ball_path(N_, C_, np.array([t_ + z]))[1][0] for z in (-1e-4, 1e-4)]
            dv = v1 - v0
            f = int(np.clip(round(t_ * FPS), 0, NF - 1))
            near = []
            for k in range(NT):
                if np.isnan(RJ[k, f, 2, 0]):
                    continue
                X_ = RJ[k, f]
                pts = np.concatenate(
                    [
                        np.concatenate(
                            [
                                X_[[0, 1, 2, 7, 8, 9, 10, 15, 16, 17, 18]],
                                [
                                    (X_[x] + X_[y]) / 2
                                    for x, y in (
                                        (1, 2),
                                        (7, 8),
                                        (8, 9),
                                        (15, 16),
                                        (16, 17),
                                        (3, 7),
                                        (11, 15),
                                        (9, 10),
                                        (17, 18),
                                    )
                                ],
                            ]
                        )
                        for X_ in [
                            RJ[k, g]
                            for g in range(max(0, f - 1), min(NF, f + 2))
                            if not np.isnan(RJ[k, g, 2, 0])
                        ]
                    ]
                )
                d_ = float(np.linalg.norm(pts - b_, axis=1).min())
                away = float(dv[:2] @ (b_ - X_[2])[:2]) / (
                    np.linalg.norm(dv[:2]) * np.linalg.norm((b_ - X_[2])[:2]) + 1e-6
                )
                near.append((d_ - 0.25 * away, d_, k))  # a player pushes the ball away from himself
            _, d_, k = min(near) if near else (9, 9, -1)
            bounce = b_[2] < 0.35 and v0[2] < -0.4 and v1[2] > v0[2] + 0.8
            if d_ < (0.8 if b_[2] < 0.35 else 1.1) and not (
                bounce and np.linalg.norm(dv[:2]) < 3 and d_ > 0.35
            ):
                TOUCH.append((float(t_), k, b_))
                print(
                    f'  {t_:5.2f} s  touch by player {k+1:2d}: {np.linalg.norm(v0)*3.6:3.0f} -> {np.linalg.norm(v1)*3.6:3.0f} km/h, height {b_[2]:.2f} m'
                )
            elif bounce:
                BOUNCE.append(float(t_))
    TOUCH[:] = [
        t
        for i, t in enumerate(TOUCH)
        if not (i + 1 < len(TOUCH) and TOUCH[i + 1][1] == t[1] and TOUCH[i + 1][0] - t[0] < 0.12)
    ]  # two events of one kick
    print(
        f'path of the ball: {len(TOUCH)} touches, {len(BOUNCE)} bounces, {np.median(np.concatenate(px_)):.1f} px from the ball in the images'
    )
have = ~np.isnan(BALL[:, 0])
print(f'ball reconstructed in {100*have.mean():.0f}% of the frames')
metrics = dict(ball_coverage=float(have.mean()), joint_reprojection_px=float(np.nanmedian(ERR)), tracks=NT)
try:  # comparison with the published annotations
    A = pd.read_csv(fetch('ISSIA-3D.csv'))
    num = [m['number'] for m in meta]
    hit = {}
    dt_ = {
        (int(f), int(c)): B['xy'][(B['frame'] == f) & (B['cam'] == c)]
        for f, c in set(zip(B['frame'], B['cam']))
    }
    rows = {int(r['frame']): r for r in A.to_dict('records')}

    # do the annotations and the videos count frames in the same way? look for the best offset
    def dist(s):
        return np.array(
            [
                np.min(
                    np.linalg.norm(
                        q - np.array([rows[f + s][f'x_cam{num[c]}'], rows[f + s][f'y_cam{num[c]}']]), axis=1
                    )
                )
                for (f, c), q in dt_.items()
                if f + s in rows and rows[f + s][f'x_cam{num[c]}'] == rows[f + s][f'x_cam{num[c]}']
            ]
        )

    sc = {s: (dist(s) < 12).sum() for s in range(-50, 51)}
    s = max(sc, key=lambda z: (sc[z], -abs(z)))
    D = dist(s)
    if sc[s] < 15:
        print('not enough ball detections to compare with the annotations')
    else:
        print(
            f'annotation frame offset: {s}; ball candidates within 12 px of the annotation: {100*(D < 12).mean():.0f}%'
        )
        E3 = []
        E2 = []  # the annotated image points, triangulated with the same cameras
        for f in FRAMES:
            if not have[f - START] or f + s not in rows:
                continue
            r = rows[f + s]
            cs = [c for c in range(len(num)) if r[f'x_cam{num[c]}'] == r[f'x_cam{num[c]}']]
            uv = [undistort(np.array([[r[f'x_cam{num[c]}'], r[f'y_cam{num[c]}']]]), c) for c in cs]
            E2 += [float(np.linalg.norm(project(PM[c], BALL[f - START][None]) - u)) for c, u in zip(cs, uv)]
            if len(cs) > 1:
                E3.append(
                    float(
                        np.linalg.norm(
                            BALL[f - START] - triangulate(cs, np.stack(uv), np.ones((len(cs), 1)))[0]
                        )
                    )
                )
        if E3:
            metrics['ball_3d_error_m'] = float(np.median(E3))
            print(
                f'3D ball against the annotated ball: median {np.median(E3):.2f} m, 90th percentile {np.percentile(E3, 90):.2f} m, {len(E3)} frames; in the images {np.median(E2):.1f} px'
            )
except Exception as e:
    print('comparison skipped:', repr(e)[:150])
(out / 'metrics.json').write_text(json.dumps(metrics, indent=1))
print(metrics)
