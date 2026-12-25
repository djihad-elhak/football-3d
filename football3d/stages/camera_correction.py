"""Correct all cameras together with lines, players and the ground (paper, Sec. 3.2).

Runs inside the shared namespace of `football3d.pipeline`.
"""


# ruff: noqa: F821
# ---- one common solution for all cameras: painted lines + players seen by two cameras + size of the pitch
def line_map(img):
    'distance from every pixel to the nearest painted line, in pixels of a 1920 image'
    H_, W_ = img.shape[:2]
    u = W_ / 1920
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = max(3, int(17 * u) | 1)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((k, k), np.uint8))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    grass = (
        cv2.blur(
            ((hsv[..., 0] > 25) & (hsv[..., 0] < 95) & (hsv[..., 1] > 40)).astype(np.float32),
            (int(60 * u) | 1,) * 2,
        )
        > 0.55
    )
    loc = cv2.blur(th.astype(np.float32), (int(80 * u) | 1,) * 2)
    w = ((th > 9) & (th > 2.5 * loc) & grass).astype(np.uint8)
    n_, lab, st, _ = cv2.connectedComponentsWithStats(w, connectivity=8)
    w[np.isin(lab, np.where(np.maximum(st[:, 2], st[:, 3]) < 45 * u)[0])] = 0
    return cv2.distanceTransform(1 - w, cv2.DIST_L2, 5) / u


def pitch_lines(HL, HW, step=0.5):
    'points on the lines; only the outer lines depend on the size of the pitch'
    L = [((-HL, -HW), (HL, -HW)), ((-HL, HW), (HL, HW)), ((0, -HW), (0, HW))]
    for s in (-1, 1):
        L += [
            ((s * HL, -HW), (s * HL, HW)),
            ((s * HL, -20.16), (s * (HL - 16.5), -20.16)),
            ((s * (HL - 16.5), -20.16), (s * (HL - 16.5), 20.16)),
            ((s * (HL - 16.5), 20.16), (s * HL, 20.16)),
            ((s * HL, -9.16), (s * (HL - 5.5), -9.16)),
            ((s * (HL - 5.5), -9.16), (s * (HL - 5.5), 9.16)),
            ((s * (HL - 5.5), 9.16), (s * HL, 9.16)),
        ]
    N_ = [212, 212, 138] + [138, 34, 82, 34, 12, 38, 12] * 2
    o = [np.outer(1 - u, a) + np.outer(u, b) for (a, b), n in zip(L, N_) for u in [np.linspace(0, 1, n)]]
    q = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    o.append(np.c_[9.15 * np.cos(q), 9.15 * np.sin(q)])
    a_ = np.arccos(5.5 / 9.15)
    q = np.linspace(-a_, a_, 40)
    for s in (-1, 1):
        o.append(np.c_[s * (HL - 11 - 9.15 * np.cos(q)), 9.15 * np.sin(q)])
    o = np.concatenate(o)
    return np.c_[o, np.zeros(len(o))]


def adjust(CAM, DTs, pr, rounds=(25.0, 12.0, 6.0, 4.0), wp=0.5, wg=1.0):
    'CAM: published cameras; DTs: line maps (any size); pr: pairs of detections of the same player in two cameras'
    n = len(CAM)
    i, j = np.array(pr).T
    JJ = [1, 2, 3, 7, 11, 15, 8, 16]
    ci, cj = P['cam'][i], P['cam'][j]
    ua, ub = P['kp'][i][:, JJ], P['kp'][j][:, JJ]
    wt = np.sqrt(P['w'][i][:, JJ] * P['w'][j][:, JJ])
    ua, ub = np.nan_to_num(ua), np.nan_to_num(ub)
    C0 = [-R.T @ t for _, R, t in CAM]
    sc = [D.shape[1] / 1920 for D in DTs]
    sig = np.r_[np.tile([0.006, 0.006, 0.006, 0.015, 0.6, 0.6, 0.6, 0.03], n), 3.0, 1.5]

    def unpack(p):
        M, k1 = [], []
        for c, (K, R, t) in enumerate(CAM):
            q = p[8 * c : 8 * c + 8]
            k = K.copy()
            k[0, 0] *= np.exp(q[3])
            k[1, 1] *= np.exp(q[3])
            r = cv2.Rodrigues(q[:3].copy())[0] @ R
            M.append((k, r, -r @ (C0[c] + q[4:7])))
            k1.append(q[7])
        return M, np.array(k1), 52.5 + p[-2], 34 + p[-1]

    rad = lambda z, K: ((z - K[:2, 2]) ** 2).sum(-1, keepdims=True) / 1100.0**2

    def lines(p, cap):
        M, k1, HL_, HW_ = unpack(p)
        X = pitch_lines(HL_, HW_)
        o = []
        for c, (K, R, t) in enumerate(M):
            q = X @ R.T + t
            z = q @ K.T
            z = z[:, :2] / np.maximum(z[:, 2:], 1e-6)
            z = z + (z - K[:2, 2]) * k1[c] * np.minimum(rad(z, K), 4)
            H_, W_ = DTs[c].shape
            m = (z * sc[c] + (sc[c] - 1) / 2).astype(np.float32)
            ok = (q[:, 2] > 1) & (m[:, 0] > 2) & (m[:, 0] < W_ - 3) & (m[:, 1] > 2) & (m[:, 1] < H_ - 3)
            d = cv2.remap(DTs[c].astype(np.float32), m[:, :1], m[:, 1:], cv2.INTER_LINEAR)[:, 0]
            o.append(np.where(ok, np.minimum(d, cap), 0.0))
        return np.concatenate(o)

    def players(p):
        M, k1, _, _ = unpack(p)
        PMn = np.stack([K @ np.c_[R, t] for K, R, t in M])
        pp = np.stack([K[:2, 2] for K, _, _ in M])
        und = lambda z, c: z - (z - pp[c][:, None]) * k1[c][:, None, None] * np.minimum(
            ((z - pp[c][:, None]) ** 2).sum(-1, keepdims=True) / 1100.0**2, 4
        )
        a, b = und(ua, ci), und(ub, cj)
        rows = lambda c, u: np.stack(
            [
                u[..., :1] * PMn[c][:, None, 2] - PMn[c][:, None, 0],
                u[..., 1:] * PMn[c][:, None, 2] - PMn[c][:, None, 1],
            ],
            2,
        )
        A = np.concatenate([rows(ci, a), rows(cj, b)], 2) / 5000
        N, y = A[..., :3], A[..., 3:]
        Nt = np.swapaxes(N, -1, -2)
        X = np.linalg.solve(Nt @ N + 1e-12 * np.eye(3), -(Nt @ y))[..., 0]
        r = []
        for c, u in ((ci, a), (cj, b)):
            h = np.einsum('nab,njb->nja', PMn[c][:, :, :3], X) + PMn[c][:, None, :, 3]
            r.append((h[..., :2] / h[..., 2:] - u) * wt[..., None])
        return np.concatenate(r, -1)

    fa, fb = np.nan_to_num(P['kp'][i][:, [9, 17]]), np.nan_to_num(P['kp'][j][:, [9, 17]])
    fw_ = (P['w'][i][:, [9, 17]] * P['w'][j][:, [9, 17]] > 0).all(1)
    kind = np.minimum(ci, cj) * 10 + np.maximum(ci, cj)
    wk = np.array([1 / np.sqrt((kind == q).sum()) for q in kind]) * 12 * fw_

    def ground(p):
        'metres: height of the lower ankle, and distance between the positions given by two cameras'
        M, k1, _, _ = unpack(p)
        PMn = np.stack([K @ np.c_[R, t] for K, R, t in M])
        pp = np.stack([K[:2, 2] for K, _, _ in M])
        und = lambda z, c: z - (z - pp[c][:, None]) * k1[c][:, None, None] * np.minimum(
            ((z - pp[c][:, None]) ** 2).sum(-1, keepdims=True) / 1100.0**2, 4
        )
        a, b = und(fa, ci), und(fb, cj)
        rows = lambda c, u: np.stack(
            [
                u[..., :1] * PMn[c][:, None, 2] - PMn[c][:, None, 0],
                u[..., 1:] * PMn[c][:, None, 2] - PMn[c][:, None, 1],
            ],
            2,
        )
        Ra, Rb = rows(ci, a), rows(cj, b)
        A = np.concatenate([Ra, Rb], 2) / 5000
        N, y = A[..., :3], A[..., 3:]
        Nt = np.swapaxes(N, -1, -2)
        z = np.linalg.solve(Nt @ N + 1e-12 * np.eye(3), -(Nt @ y))[..., 2, 0].min(1)
        g = [
            np.linalg.solve(Q[..., :2], -(Q[..., 3:] + Q[..., 2:3] * 0.12))[..., 0].mean(1) for Q in (Ra, Rb)
        ]
        return z, g[0] - g[1]

    side = lambda c: np.array([np.sign(C0[q][1]) for q in c])
    same_side = side(ci) == side(cj)

    def physics(p):
        z, d = ground(p)
        e = z - 0.10
        e = np.where(e > 0, 0.035 * np.tanh(e / 0.035), e)
        return np.r_[e / 0.03 * wk * ~same_side, d[:, 0] / 0.15 * wk, d[:, 1] / 0.4 * wk * same_side]

    p = np.zeros(8 * n + 2)
    kp_ = 1 / np.sqrt(len(pr) * len(JJ) / 1500)
    for cap in rounds:
        p = least_squares(
            lambda x: np.r_[lines(x, cap), players(x).ravel() * kp_ * wp, physics(x) * wg, 3 * x / sig],
            p,
            x_scale=sig,
            diff_step=1e-3,
            loss='soft_l1',
            f_scale=1.5,
            max_nfev=25,
        ).x
    f = lambda x: (
        float(np.mean(np.minimum(lines(x, 12.0)[lines(x, 1e9) > 0], 12))),
        float(np.median(np.linalg.norm(players(x).reshape(-1, 2), axis=1))),
    )
    return unpack(p), f(np.zeros_like(p)), f(p)


def line_images():
    return [
        cv2.resize(z, (640, round(z.shape[0] * 640 / z.shape[1])), interpolation=cv2.INTER_AREA)
        for z in map(background, range(len(clips)))
    ]  # small images: the grain of the grass disappears, the lines stay


num_ = {m['number']: m['camera'] for m in meta}
HL, HW, K1 = 52.5, 34.0, np.zeros(len(meta))  # half length and half width of the pitch, lens distortion


def undistort(z, c, cams=None, k1=None):
    k1 = K1 if k1 is None else k1
    pp = (CAM if cams is None else cams)[c][0][:2, 2]
    d = z - pp
    return z - d * k1[c] * np.minimum((d**2).sum(-1, keepdims=True) / 1100.0**2, 4)


def distort(z, c):
    pp = CAM[c][0][:2, 2]
    d = z - pp
    return z + d * K1[c] * np.minimum((d**2).sum(-1, keepdims=True) / 1100.0**2, 4)


def balanced(q, m):
    'the same number of examples for every pair of cameras'
    d = {}
    for a in np.random.default_rng(0).permutation(len(q)):
        d.setdefault(tuple(sorted((int(P['cam'][q[a][0]]), int(P['cam'][q[a][1]])))), []).append(q[a])
    return [z for v in d.values() if len(v) >= 10 for z in v[:m]]


P['kp_img'], P['box_img'], B['xy_img'] = (
    P['kp'].copy(),
    P['box'].copy(),
    B['xy'].copy(),
)  # what was seen in the images, for the videos
GP = G.copy()
own = np.zeros(len(meta))
if set(num_) >= {1, 2, 3, 4, 5, 6}:
    own[[num_[1], num_[2]]], own[[num_[5], num_[6]]] = (
        1.8,
        -1.55,
    )  # first guess, only to find the same players in neighbouring cameras
G = GP + np.c_[own[P['cam']], np.zeros(len(GP))]
pr_ = balanced(pairs(list(FRAMES)[:: max(1, len(FRAMES) // 130)]), 260)
G = GP
# focal lengths, image centre, rotation vector, translation and lens distortion of the six ISSIA cameras, solved once for all (players 0.7 px, 107.0 x 68.3 m pitch)
GOOD = dict(
    size=(53.52, 34.172),
    cams={
        1: [
            5043.268,
            5043.268,
            959.5,
            543.5,
            1.82922019,
            -0.00332371,
            0.00660656,
            -36.04771,
            -2.6935,
            96.58341,
            0.014922,
        ],
        2: [
            4815.797,
            4815.797,
            959.5,
            539.5,
            0.00209033,
            -2.4843703,
            1.9121889,
            36.21925,
            -2.75216,
            91.74069,
            0.017158,
        ],
        3: [
            5076.526,
            5076.526,
            959.5,
            539.5,
            1.83043882,
            -0.00392503,
            0.00294224,
            -0.31111,
            -2.73262,
            96.89465,
            0.024749,
        ],
        4: [
            4905.926,
            4905.926,
            959.5,
            539.5,
            -0.00054344,
            -2.4913309,
            1.90742094,
            -0.1801,
            -2.76202,
            94.73602,
            0.028651,
        ],
        5: [
            5135.546,
            5135.546,
            959.5,
            538.5,
            1.82818432,
            0.00391339,
            -0.01143217,
            36.18343,
            -2.71905,
            96.32006,
            0.016242,
        ],
        6: [
            4691.846,
            4691.846,
            959.5,
            539.5,
            0.00411478,
            -2.49016502,
            1.91451834,
            -35.88771,
            -2.84175,
            91.29241,
            0.014324,
        ],
    },
)


def use_cameras(new, k1, hl_, hw_):
    'take these cameras, but only if they match at least as many players as before'
    global CAM, K1, HL, HW, PM, G
    old = (CAM, K1, HL, HW, PM, G, P['kp'].copy(), P['box'].copy(), B['xy'].copy())
    fr_ = list(FRAMES)[:: max(1, len(FRAMES) // 30)]
    seen_ = lambda: sum(len(k) > 1 for f in fr_ for k in groups(f, G))
    n0_ = seen_()
    CAM, K1, HL, HW = new, k1, float(hl_), float(hw_)
    PM = np.stack([K @ np.c_[R, t] for K, R, t in CAM])
    for c in range(len(meta)):
        i = P['cam'] == c
        P['kp'][i] = undistort(P['kp_img'][i], c)
        q = P['box_img'][i]
        P['box'][i] = np.c_[undistort(q[:, :2], c), undistort(q[:, 2:], c)]
        j = B['cam'] == c
        B['xy'][j] = undistort(B['xy_img'][j], c)
    G = feet()
    n1_ = seen_()
    print(f'players matched between cameras: {n0_/len(fr_):.1f} -> {n1_/len(fr_):.1f} per frame')
    if n1_ < 0.97 * n0_:
        print('fewer matches: these cameras are not used')
        CAM, K1, HL, HW, PM, G, P['kp'], P['box'], B['xy'] = old
        return False
    return True


FIXED = False
if (
    DATA_URL
    and sorted(num_) == [1, 2, 3, 4, 5, 6]
    and all(m['width'] == 1920 and m['height'] in (1080, 1088) for m in meta)
):
    z = [GOOD['cams'][m['number']] for m in meta]
    print('stored camera correction, pitch %.1f x %.1f m' % (2 * GOOD['size'][0], 2 * GOOD['size'][1]))
    FIXED = use_cameras(
        [
            (
                np.array([[a[0], 0, a[2]], [0, a[1], a[3]], [0, 0, 1.0]]),
                cv2.Rodrigues(np.array(a[4:7]))[0],
                np.array(a[7:10]),
            )
            for a in z
        ],
        np.array([a[10] for a in z]),
        *GOOD['size'],
    )
if not FIXED and len(pr_) > 60:
    DTS = [line_map(z) for z in line_images()]
    (NEW, k_, hl_, hw_), e0_, e1_ = adjust(CAM, DTS, pr_)
    print(
        f'cameras solved together: players {e0_[1]:.2f} -> {e1_[1]:.2f} px, painted lines {e0_[0]:.2f} -> {e1_[0]:.2f} px, pitch {2*hl_:.1f} x {2*hw_:.1f} m'
    )
    if e1_[1] < e0_[1] and e1_[0] < e0_[0] + 1.5 and 48 < hl_ < 57 and 30 < hw_ < 38:
        use_cameras(NEW, k_, hl_, hw_)
    else:
        print('not better: the published cameras are kept')


# ---- do the cameras agree?
def pair_res(M, pr):
    'signed reprojection residuals of the neck and pelvis, in pixels, for all pairs together'
    i, j = np.array(pr).T
    J2 = [1, 2]
    ci, cj = P['cam'][i], P['cam'][j]
    ua, ub = P['kp'][i][:, J2], P['kp'][j][:, J2]

    def rows(c, u):
        m = M[c][:, None]
        return np.stack(
            [u[..., :1] * m[..., 2, :] - m[..., 0, :], u[..., 1:] * m[..., 2, :] - m[..., 1, :]], 2
        )

    A = np.concatenate([rows(ci, ua), rows(cj, ub)], 2) / 5000
    N, b = A[..., :3], A[..., 3:]
    Nt = np.swapaxes(N, -1, -2)
    X = np.linalg.solve(Nt @ N + 1e-12 * np.eye(3), -(Nt @ b))[..., 0]
    r = []
    for c, u in ((ci, ua), (cj, ub)):
        m = M[c][:, None]
        h = np.einsum('naij,naj->nai', np.broadcast_to(m[..., :3], (*X.shape[:2], 3, 3)), X) + m[..., 3]
        r.append(h[..., :2] / h[..., 2:] - u)
    return np.concatenate(r, -1)


med = lambda M, pr: float(np.median(np.linalg.norm(pair_res(M, pr).reshape(-1, 2), axis=1)))
te = pairs(list(FRAMES)[:: max(1, len(FRAMES) // 60)])
if te:
    print(
        f'agreement of the cameras: neck and pelvis of the same player {med(PM, te):.1f} px apart from the 3D point (under 5 is good)'
    )
