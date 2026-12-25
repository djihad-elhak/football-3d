"""Render the videos.

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
RENDER_MAX = 500  # frames in the videos
CLEAN_VIDEO = True  # also make the full-screen 3D video
PROOF_VIDEO = True  # real picture and 3D scene side by side, through the same camera
LABELS = True  # numbers above the players in football_3d.mp4
MESH_C = (ASSETS / 'mesh.c').read_text()

import ctypes, tempfile, shutil
from multiprocessing.pool import ThreadPool
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

if shutil.which('gcc') is None:
    subprocess.run('apt-get -qq update && apt-get -qq install -y gcc libc6-dev', shell=True)
tmpd = Path(tempfile.mkdtemp())
(tmpd / 'mesh.c').write_text(MESH_C)
subprocess.run(
    [
        'gcc',
        '-O3',
        '-march=native',
        '-ffast-math',
        '-shared',
        '-fPIC',
        str(tmpd / 'mesh.c'),
        '-o',
        str(tmpd / 'mesh.so'),
        '-lm',
    ],
    check=True,
)
ML = ctypes.CDLL(str(tmpd / 'mesh.so'))
ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
cf = ctypes.c_float
MV, MF, MWI, MWW, MM = (
    (MESH['v'] / 16000).astype(np.float32),
    MESH['f'].copy(),
    MESH['wi'].copy(),
    MESH['ww'].copy(),
    MESH['m'].copy(),
)
SH = 4
fx = lambda p: np.round(np.clip(p, -9e3, 9e3) * 16).astype(np.int32)
SUN = np.array([-0.45, -0.45, 0.77])
SUN /= np.linalg.norm(SUN)


def look(C, tgt, f, cx, cy):
    C = np.array(C, float)
    z = np.array(tgt, float) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]), R, -R @ C


def proj(cam, X):
    K, R, t = cam
    c = np.atleast_2d(X) @ R.T + t
    p = c @ K.T
    return p[:, :2] / p[:, 2:], c[:, 2]


def poly(img, cam, X, col):
    K, R, t = cam
    c = np.asarray(X, float) @ R.T + t
    o = []
    for a, b in zip(c, np.roll(c, -1, 0)):
        if a[2] > 0.5:
            o.append(a)
        if (a[2] > 0.5) != (b[2] > 0.5):
            o.append(a + (b - a) * (0.5 - a[2]) / (b[2] - a[2]))
    if len(o) > 2:
        p = np.array(o) @ K.T
        cv2.fillPoly(img, [fx(p[:, :2] / p[:, 2:])], col, cv2.LINE_AA, SH)


def pline(img, cam, X, w=0.12):
    X = np.asarray(X, float)
    for a, b in zip(X[:-1], X[1:]):
        d = b - a
        q = np.array([-d[1], d[0], 0]) * w / 2 / np.linalg.norm(d)
        poly(img, cam, [a + q, b + q, b - q, a - q], (236, 242, 236))


def arc(cx, cy, r, a, b, m=40):
    q = np.linspace(a, b, m)
    return np.c_[cx + r * np.cos(q), cy + r * np.sin(q), 0 * q]


rg = np.random.default_rng(0)
PPM = 20
GR = np.zeros((80 * PPM, 120 * PPM, 3), np.float32)
GR[:] = (40, 96, 54)  # grass seen from above, 20 px per metre
for k in range(14):
    x_ = int((7.5 + k * 7.5) * PPM)
    GR[6 * PPM : 74 * PPM, x_ : x_ + int(7.5 * PPM)] = (47, 112, 62) if k % 2 else (54, 126, 70)
nz = sum(
    cv2.resize(
        rg.normal(0, a, (max(2, 80 * PPM // q), max(2, 120 * PPM // q))).astype(np.float32),
        (120 * PPM, 80 * PPM),
        interpolation=cv2.INTER_CUBIC,
    )
    for q, a in ((1, 5), (4, 4), (30, 2.5), (160, 3))
)
GR = np.clip(GR + nz[..., None] * [0.8, 1, 0.7], 0, 255).astype(np.uint8)


def pitch(img, cam):
    h, w = img.shape[:2]
    img[:] = (np.linspace(0, 1, h)[:, None, None] * [16, 20, 24] + [14, 19, 27]).astype(np.uint8)
    K, R, t = cam
    H = K @ np.c_[R[:, 0], R[:, 1], t] @ np.array([[1 / PPM, 0, -60], [0, 1 / PPM, -40], [0, 0, 1]])
    m = np.zeros((h, w, 3), np.uint8)
    poly(m, cam, [(-60, -40, 0), (60, -40, 0), (60, 40, 0), (-60, 40, 0)], (255, 255, 255))
    g = cv2.warpPerspective(GR, H, (w, h), flags=cv2.INTER_LINEAR)
    cv2.copyTo(g, m[..., 0], img)
    Q = lambda a, b, c, d: [(a, b, 0), (c, b, 0), (c, d, 0), (a, d, 0), (a, b, 0)]
    for r in (Q(-HL, -HW, HL, HW), [(0, -HW, 0), (0, HW, 0)], arc(0, 0, 9.15, 0, 2 * np.pi, 72)):
        pline(img, cam, r)
    for s in (-1, 1):
        pline(img, cam, Q(s * HL, -20.16, s * (HL - 16.5), 20.16))
        pline(img, cam, Q(s * HL, -9.16, s * (HL - 5.5), 9.16))
        poly(img, cam, arc(s * (HL - 11), 0, 0.2, 0, 6.2, 12), (236, 242, 236))
        q = 0.925
        h_ = np.pi if s > 0 else 0
        pline(img, cam, arc(s * (HL - 11), 0, 9.15, h_ - q, h_ + q))


def at(A, f):
    'value at a time between two frames (for the 50 images/s video)'
    i = int(f)
    u = f - i
    if u < 1e-6 or i + 1 >= len(A):
        return A[i]
    v = (1 - u) * A[i] + u * A[i + 1]
    return v if not np.isnan(v).any() else A[i]


def seg3(img, cam, a, b, col, w):
    p, d = proj(cam, [a, b])
    if min(d) > 0.5:
        cv2.line(img, *map(tuple, fx(p).tolist()), col, w, cv2.LINE_AA, SH)


def goals(img, cam, w):
    for s in (-1, 1):
        x, e = s * HL, s * 2
        for y in np.linspace(-3.66, 3.66, 13):
            seg3(img, cam, (x, y, 2.44), (x + e, y, 0), (150, 165, 165), 1)
        for z in np.linspace(0, 1, 6):
            seg3(
                img,
                cam,
                (x + e * (1 - z), -3.66, 2.44 * z),
                (x + e * (1 - z), 3.66, 2.44 * z),
                (150, 165, 165),
                1,
            )
        for a, b in (
            ((x, -3.66, 0), (x, -3.66, 2.44)),
            ((x, 3.66, 0), (x, 3.66, 2.44)),
            ((x, -3.66, 2.44), (x, 3.66, 2.44)),
        ):
            seg3(img, cam, a, b, (250, 250, 250), w)


SUN = np.array([-0.5, -0.45, 0.74])
SUN = (SUN / np.linalg.norm(SUN)).astype(np.float32)


def lab2rgb(lab):
    return np.clip(cv2.cvtColor(np.float32([[lab]]), cv2.COLOR_LAB2RGB)[0, 0], 0, 1)


def vivid(c):
    m_ = max(c.max(), 0.12)
    if m_ - c.min() > 0.35 * m_:
        c = (
            m_ - (m_ - c) * 1.35
        )  # a real colour, not white or grey: haze of the video removed, so navy stays navy
    return np.clip(
        c * min(1.5 if m_ > 0.55 else 1.12, 0.84 / m_) if m_ > 0.22 else c, 0.03, 1
    )  # remove the darkness of the video, keep black black


def main_colour(z, like=None):
    'the most frequent colour, not the average: the average of a striped shirt is a colour that does not exist'
    z = z[~np.isnan(z).any(1)]
    if len(z) < 6:
        return np.full(3, np.nan)
    m_ = KMeans(2, n_init=5, random_state=0).fit(z)
    c = m_.cluster_centers_
    n_ = np.bincount(m_.labels_)
    best = n_.argmax()
    if like is not None and not np.isnan(like).any() and n_.min() > 0.2 * n_.sum():
        best = np.linalg.norm(
            c - like, axis=1
        ).argmin()  # stripes, numbers and sponsors: keep the colour that goes with the shorts
    return np.median(z, 0) if np.linalg.norm(c[0] - c[1]) < 18 else np.median(z[m_.labels_ == best], 0)


def kit_of(ks):
    'measured colours of shirt, shorts and socks for a group of tracks'
    ix = [i for k in ks for v in tracks_[k]['ix'].values() for i in v]
    sh_ = main_colour(P['kit'][ix, :3])
    L_ = [main_colour(P['lab'][ix], sh_), sh_, main_colour(P['kit'][ix, 3:], sh_)]
    s_ = vivid(lab2rgb(L_[0])) if not np.isnan(L_[0]).any() else np.array([0.5, 0.5, 0.5])
    return [s_] + [
        vivid(lab2rgb(z)) if not np.isnan(z).any() else d
        for z, d in zip(L_[1:], (np.array([0.9, 0.9, 0.9]), s_))
    ]


def palette(kit):
    col = [
        (0.77, 0.575, 0.455),
        *kit,
        (0.12, 0.12, 0.13),
        (0.17, 0.12, 0.095),
        (0.88, 0.87, 0.84),
        (0.2, 0.125, 0.09),
        (0.85, 0.85, 0.85),
        (0.67, 0.39, 0.35),
    ]
    gl = [0.10, 0.03, 0.03, 0.02, 0.25, 0.12, 0.5, 0.5, 0, 0.1]
    return np.array([[*(np.array(c) ** 2.2), g] for c, g in zip(col, gl)], np.float32)


tracks_ = tracks
grp = {g: kit_of([k for k in range(NT) if TEAM[k] == g]) for g in set(TEAM) if g >= 0}
PALS = [palette(grp[TEAM[k]] if TEAM[k] >= 0 else kit_of([k])) for k in range(NT)]


# a round ball with dark patches
def ball_mesh():
    g_ = (1 + 5**0.5) / 2
    v = np.array(
        [(a, b * g_, 0) for a in (-1, 1) for b in (-1, 1)]
        + [(0, a, b * g_) for a in (-1, 1) for b in (-1, 1)]
        + [(b * g_, 0, a) for a in (-1, 1) for b in (-1, 1)],
        float,
    )
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    hull = ConvexHull(v)
    ico = v.copy()
    T_ = [
        v[s] if np.dot(np.cross(v[s[1]] - v[s[0]], v[s[2]] - v[s[0]]), v[s].mean(0)) > 0 else v[s[::-1]]
        for s in hull.simplices
    ]
    for _ in range(3):
        T_ = [
            np.array(t)
            for a, b, c in T_
            for ab, bc, ca in [[(x + y) / np.linalg.norm(x + y) for x, y in ((a, b), (b, c), (c, a))]]
            for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
        ]
    V_ = np.concatenate(T_)
    return (
        V_.astype(np.float32),
        np.arange(len(V_), dtype=np.uint16).reshape(-1, 3),
        ((V_ @ ico.T).max(1) > 0.93).astype(np.uint8),
    )


BM_V, BM_F, BM_M = ball_mesh()
BALL_PAL = np.array([[0.86, 0.86, 0.84, 0.3], [0.02, 0.02, 0.025, 0.3]], np.float32)

NR = min(NF, RENDER_MAX)
UP = 2 if FPS < 40 else 1


def between(A, f):
    i = int(f)
    u = f - i
    if u < 1e-6 or i + 1 >= len(A):
        return A[i]
    v = (1 - u) * A[i] + u * A[i + 1]
    return v if not np.isnan(v).any() else A[i]


MATS = {}  # bone matrices of every player for every drawn moment
for i in range((NR - 1) * UP + 1):
    f = i / UP
    ks = [k for k in range(NT) if ON[k, int(f)]]
    if not ks:
        MATS[i] = {}
        continue
    q = np.stack([between(ANG[k], f) for k in ks])
    s_ = torch.tensor(SIZE[ks])
    with torch.no_grad():
        G_, p_, _ = kinematics(torch.tensor(q), s_)
    MATS[i] = {
        k: np.stack(
            [
                np.c_[
                    G_[g][j].numpy() @ AL[g] * SIZE[k],
                    p_[g][j].numpy() - G_[g][j].numpy() @ AL[g] * SIZE[k] @ JP[ORG[g]],
                ]
                for g in SEG
            ]
        ).astype(np.float32)
        for j, k in enumerate(ks)
    }
SPIN = [np.eye(3)]  # the ball rolls
for f in range(1, NF):
    d = np.nan_to_num(BALL[f] - BALL[f - 1])
    ax_ = np.cross([0, 0, 1.0], d)
    n_ = np.linalg.norm(ax_)
    SPIN.append(cv2.Rodrigues(ax_ / n_ * min(n_ / 0.11, 1.2))[0] @ SPIN[-1] if n_ > 1e-4 else SPIN[-1])
mid = np.stack(
    [np.nanmedian(RJ[:, f, 2][ON[:, f]], axis=0) if ON[:, f].any() else [np.nan] * 3 for f in range(NF)]
)
foc = np.where(have[:, None], BALL, mid)
foc = pd.DataFrame(foc).interpolate(limit_direction='both').fillna(0).values
exact = foc.copy()
foc = gaussian_filter1d(foc, 0.8 * FPS, axis=0, mode='nearest')
lag = foc - exact
foc = exact + lag * np.minimum(1, 3.5 / (np.linalg.norm(lag, axis=1, keepdims=True) + 1e-9))
foc = gaussian_filter1d(
    foc, 0.2 * FPS, axis=0, mode='nearest'
)  # calm camera, but the ball never leaves the picture
foc2 = gaussian_filter1d(exact, 0.4 * FPS, axis=0, mode='nearest')
lag = foc2 - exact
foc2 = gaussian_filter1d(
    exact + lag * np.minimum(1, 1.8 / (np.linalg.norm(lag, axis=1, keepdims=True) + 1e-9)),
    0.1 * FPS,
    axis=0,
    mode='nearest',
)
shown = [next((c[2] for c in CTRL if c[0] <= f <= c[1]), -1) for f in range(NF)]
TC_RGB = {0: (37, 125, 224), 1: (244, 114, 48), -1: (150, 150, 150)}


def scene(img, cam, i, labels=False, SS=2):
    f = i / UP
    H_, W_ = img.shape[:2]
    K, R, t = cam
    Rf, tf, eye = R.astype(np.float32).copy(), t.astype(np.float32), (-R.T @ t).astype(np.float32)
    goals(img, cam, 2)
    sh = np.zeros((H_, W_), np.uint8)
    L_ = []
    if labels and shown[int(f)] >= 0 and ON[shown[int(f)], int(f)]:  # ring under the player with the ball
        k = shown[int(f)]
        c = between(RJ[k], f)[2, :2]
        z = img.copy()
        poly(
            z,
            cam,
            np.concatenate([arc(*c, 0.85, 0, 2 * np.pi, 48), arc(*c, 0.68, 2 * np.pi, 0, 48)]),
            TC_RGB[SQUAD[k]],
        )
        img[:] = cv2.addWeighted(img, 0.15, z, 0.85, 0)
    for k, M in MATS[i].items():
        c = R @ (between(RJ[k], f)[2]) + t
        if (
            c[2] < 2.0
            or not -1.6 * K[0, 0] / c[2] < K[0, 0] * c[0] / c[2] + K[0, 2] < W_ + 1.6 * K[0, 0] / c[2]
        ):
            continue  # outside the picture, with a margin for arms and shadow
        o, n = np.zeros_like(MV), np.zeros_like(MV)
        ML.skin(ptr(MV), ptr(MWI), ptr(MWW), len(MV), ptr(M), ptr(MF), len(MF), ptr(o), ptr(n))
        L_.append((o, n, MM, MF, PALS[k], 384))
    b = ball_at(f)
    if not np.isnan(b[0]):
        S_ = SPIN[int(f)]
        n = (BM_V @ S_.T).astype(np.float32)
        L_.append(((n * 0.112 + b).astype(np.float32), n, BM_M, BM_F, BALL_PAL, 64))
    for o, n, mt, F_, pal, S in L_:
        g = o - SUN * (o[:, 2:] / SUN[2])
        c = g @ R.T + t
        if c[:, 2].min() > 0.3:
            q = ((c @ K.T)[:, :2] / c[:, 2:]).astype(np.float32).copy()
            ML.mask(ptr(sh), W_, H_, ptr(q), ptr(F_), len(F_))
    sh = cv2.GaussianBlur(sh, (0, 0), max(0.8, K[0, 0] / 1300))
    img[:] = cv2.multiply(img, cv2.merge([255 - (sh * 0.6).astype(np.uint8)] * 3), scale=1 / 255)
    if not np.isnan(b[0]):
        T_ = [ball_at(g / 2) for g in range(max(0, 2 * int(f) - int(FPS)), int(2 * f) + 1)]
        for a in range(1, len(T_)):
            if not np.isnan(T_[a - 1][0] + T_[a][0]) and np.linalg.norm(T_[a] - T_[a - 1]) * FPS * 2 > 5:
                u = a / len(T_)
                z = img.copy() if False else img
                seg3(
                    z,
                    cam,
                    T_[a - 1],
                    T_[a],
                    (int(90 + 165 * u), int(150 + 75 * u), int(80 + 20 * u)),
                    1 + int(2 * u),
                )
    for t_, k, q_ in TOUCH if labels else []:  # a short ring where the ball is really touched
        u = f / FPS - t_
        if 0 <= u < 0.36:
            z = img.copy()
            r_ = 0.16 + 0.9 * u
            cen, d_ = proj(cam, q_)
            K_ = K[0, 0] / max(d_[0], 1.0)
            cv2.circle(z, tuple(fx(cen[0]).tolist()), int(r_ * K_ * 16), (255, 244, 150), 3, cv2.LINE_AA, SH)
            img[:] = cv2.addWeighted(img, u / 0.36, z, 1 - u / 0.36, 0)
    rgb, zb = np.zeros((H_ * SS, W_ * SS, 3), np.float32), np.full((H_ * SS, W_ * SS), 1e9, np.float32)
    for o, n, mt, F_, pal, S in L_:
        ML.draw(
            ptr(rgb),
            ptr(zb),
            W_ * SS,
            H_ * SS,
            ptr(Rf),
            ptr(tf),
            cf(K[0, 0] * SS),
            cf(K[0, 2] * SS),
            cf(K[1, 2] * SS),
            ptr(eye),
            ptr(o),
            ptr(n),
            ptr(mt),
            len(o),
            ptr(F_),
            len(F_),
            ptr(pal),
            ptr(SUN),
            S,
        )
    img = img.copy()
    ML.resolve(ptr(img), W_, H_, ptr(rgb), ptr(zb), SS)
    if labels:
        for k in MATS[i]:
            p, d = proj(cam, between(RJ[k], f)[0] + [0, 0, 0.30])
            if d[0] < 1 or not (5 < p[0][0] < W_ - 5 and 5 < p[0][1] < H_ - 5):
                continue
            s_ = NAME[k] + (
                f'  {SPD[k, int(f)]*KMH:.0f} km/h'
                if k == shown[int(f)] and SPD[k, int(f)] == SPD[k, int(f)]
                else ''
            )
            (w, _), _ = cv2.getTextSize(s_, 0, 0.5, 1)
            q = (int(p[0][0] - w / 2), int(p[0][1]))
            cv2.putText(img, s_, q, 0, 0.5, (10, 20, 14), 4, cv2.LINE_AA)
            cv2.putText(img, s_, q, 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


font = lambda n_, bold=False: ImageFont.truetype(
    str(Path(plt.matplotlib.get_data_path()) / f"fonts/ttf/DejaVuSans{'-Bold' if bold else ''}.ttf"), n_
)
F1, F2, F3, F4 = font(24, True), font(19), font(17), font(30, True)
W1, W2, D1 = (240, 244, 248), (165, 176, 188), (15, 19, 24)
see = [
    sum(
        (
            (project(PM[c], foc[:NR]) > 0)
            & (project(PM[c], foc[:NR]) < [meta[c]['width'], meta[c]['height']])
        ).all(1)
    )
    for c in range(len(clips))
]
show = sorted(np.argsort(see)[::-1][:2])
CUM = np.nan_to_num(SPD).cumsum(1) * dt
TEAM_CUM = {g: CUM[[k for k in range(NT) if SQUAD[k] == g]].sum(0) for g in (0, 1)}


def radar(f, w=560, h=300):
    z = 5.0
    im = Image.new('RGB', (w, h), (22, 28, 34))
    D = ImageDraw.Draw(im)
    X = lambda x, y: (w / 2 + x * z, h / 2 - 12 * 0 - y * z * 0.80)
    L_ = (70, 82, 92)
    D.rectangle([*X(-HL, HW), *X(HL, -HW)], outline=L_)
    D.line([X(0, HW), X(0, -HW)], fill=L_)
    D.ellipse([*X(-9.15, 9.15), *X(9.15, -9.15)], outline=L_)
    for s in (-1, 1):
        a, b = sorted((s * HL, s * (HL - 16.5)))
        D.rectangle([*X(a, 20.16), *X(b, -20.16)], outline=L_)
    for k in range(NT):
        if ON[k, f]:
            x, y = X(*PS[k, f]) if PS[k, f, 0] == PS[k, f, 0] else X(*POS[k, f])
            r = 6
            D.ellipse(
                [x - r, y - r, x + r, y + r],
                fill=TC_RGB[SQUAD[k]],
                outline=(255, 255, 255) if k == shown[f] else None,
                width=2,
            )
    if have[f]:
        x, y = X(*BALL[f, :2])
        D.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(255, 250, 225))
    return np.asarray(im)


def compose(args):
    f, ims = args
    o = Image.new('RGB', (1920, 1080), D1)
    D = ImageDraw.Draw(o)
    D.text((12, 18), 'Match cameras', font=F1, fill=W1)
    D.text((588, 18), '3D reconstruction', font=F1, fill=W1)
    D.text((1908, 24), f'{f*dt:.1f} s', font=F2, fill=W2, anchor='ra')
    D.text((12, 704), 'Positions', font=F1, fill=W1)
    # statistics strip
    y0 = 880
    p_ = [(last[: f + 1] == g).sum() for g in (0, 1)]
    tot = max(1, sum(p_))
    x0, x1 = 588, 1010
    D.text((x0, y0), 'Possession', font=F2, fill=W2)
    if sum(p_):
        xm = x0 + (x1 - x0) * p_[0] / tot
        D.rectangle([x0, y0 + 30, max(x0, xm - 1), y0 + 52], fill=TC_RGB[0])
        D.rectangle([min(x1, xm + 1), y0 + 30, x1, y0 + 52], fill=TC_RGB[1])
    for g, x, an in ((0, x0, 'la'), (1, x1, 'ra')):
        D.text((x, y0 + 60), f'{TEAM_NAMES[g]}  {100*p_[g]/tot:.0f}%', font=F1, fill=W1, anchor=an)
        done_ = [e for e in PAS if e['team'] == g and e['frame'] <= f]
        D.text(
            (x, y0 + 96),
            f'{len(done_)} passes, {sum(e["result"] == "completed" for e in done_)} completed',
            font=F3,
            fill=W2,
            anchor=an,
        )
        D.text((x, y0 + 120), f'{TEAM_CUM[g][f]:.0f} m run in total', font=F3, fill=W2, anchor=an)
    D.text((1070, y0), 'Ball', font=F2, fill=W2)
    D.text(
        (1070, y0 + 28),
        f'{BS[f]*KMH:.0f} km/h' if BS[f] == BS[f] else 'not visible',
        font=F4 if BS[f] == BS[f] else F1,
        fill=W1,
    )
    D.text((1070, y0 + 70), f'height {BALL[f, 2]:.1f} m' if have[f] else '', font=F3, fill=W2)
    D.text((1330, y0), 'Last events', font=F2, fill=W2)
    for j, e in enumerate([e for e in EV if e['frame'] <= f][::-1][:3]):
        y = y0 + 32 + j * 42
        D.rectangle([1330, y + 3, 1336, y + 33], fill=TC_RGB[e['team']])
        a = f"{e['type'].capitalize()}  {NAME[e['player']]}" + (
            f" to {NAME[e['receiver']]}"
            if e['type'] == 'pass' and e['receiver'] >= 0 and e['result'] == 'completed'
            else ''
        )
        D.text((1346, y - 2), a, font=F2, fill=W1 if j == 0 else W2)
        D.text(
            (1346, y + 19),
            (
                f"{e['frame']*dt:.1f} s   {e['distance_m']:.0f} m   {e['speed_kmh']:.0f} km/h   {e['result']}"
                if e['frame'] + e['duration_s'] * FPS <= f
                else f"{e['frame']*dt:.1f} s   {e['speed_kmh']:.0f} km/h"
            ),
            font=font(14),
            fill=W2,
        )
    o = np.array(o)
    for r, c in enumerate(show):
        im = ims[r].copy()
        for i in IDX.get((f + START, c), []):
            for a, b in BONES:
                if P['w'][i][a] > 0 and P['w'][i][b] > 0:
                    cv2.line(
                        im,
                        *[tuple(int(z) for z in P['kp_img'][i][q]) for q in (a, b)],
                        COL[int(P['team'][i])],
                        3,
                        cv2.LINE_AA,
                    )
        o[56 + r * 320 : 56 + r * 320 + 314, 8:568] = cv2.resize(
            im, (560, 315), interpolation=cv2.INTER_AREA
        )[:314, :, ::-1]
    o[740:1040, 8:568] = radar(f)
    x, y = foc[f, :2]
    an = 0.22 * np.sin(2 * np.pi * f / (16 * FPS))
    cam = look((x + 27 * np.sin(an), y - 27 * np.cos(an), 10.5), (x, y + 0.5, 0.9), 1750, 666, 400)
    g = np.zeros((800, 1332, 3), np.uint8)
    pitch(g, cam)
    o[56:856, 580:1912] = scene(g, cam, f * UP, LABELS)
    return o.tobytes()


def full(i):
    f = i / UP
    x, y = between(foc, f)[:2]
    an = 0.25 * np.sin(2 * np.pi * f / (18 * FPS))
    cam = look((x + 24 * np.sin(an), y - 24 * np.cos(an), 8.5), (x, y + 0.5, 1.1), 2650, 960, 530)
    g = np.zeros((1080, 1920, 3), np.uint8)
    pitch(g, cam)
    return scene(g, cam, i).tobytes()


def write(name, fps_, jobs, fn, total):
    tmp = out / ('tmp_' + name)
    keep_ = {0, total // 2}
    snaps = []
    pr = subprocess.Popen(
        [
            'ffmpeg',
            '-y',
            '-loglevel',
            'error',
            '-f',
            'rawvideo',
            '-pix_fmt',
            'rgb24',
            '-s',
            '1920x1080',
            '-r',
            str(fps_),
            '-i',
            '-',
            '-c:v',
            'libx264',
            '-crf',
            '17',
            '-preset',
            'fast',
            '-pix_fmt',
            'yuv420p',
            '-movflags',
            '+faststart',
            str(tmp),
        ],
        stdin=subprocess.PIPE,
    )
    n_ = max(1, os.cpu_count() or 1)
    cv2.setNumThreads(1)  # one image per thread; the drawing code in C runs in parallel
    with ThreadPool(n_) as pool:
        wait = []
        for i, j in enumerate(jobs):  # a short queue, so that memory stays small
            wait.append((i, pool.apply_async(fn, (j,))))
            while len(wait) > 2 * n_ or (wait and i == total - 1):
                a, r = wait.pop(0)
                z = r.get()
                pr.stdin.write(z)
                a in keep_ and snaps.append(np.frombuffer(z, np.uint8).reshape(1080, 1920, 3))
        for a, r in wait:
            pr.stdin.write(r.get())
    pr.stdin.close()
    assert pr.wait() == 0, 'ffmpeg failed'
    tmp.rename(out / name)
    return snaps


see_c = np.stack(
    [
        ((z := project(PM[c], foc[:NR]))[:, 0] > 0)
        & (z[:, 0] < meta[c]['width'])
        & (z[:, 1] > 0)
        & (z[:, 1] < meta[c]['height'])
        for c in range(len(clips))
    ]
)
near_side = [c for c in range(len(clips)) if CAM[c][1].T[1] @ CAM[c][2] > 0] or list(range(len(clips)))
PROOF = []  # the camera of every frame: the one that sees the ball best, changed as rarely as possible
for f in range(NR):
    q_ = [
        min(z[0], meta[c]['width'] - z[0]) if see_c[c, f] else -1e3
        for c in near_side
        for z in [project(PM[c], foc2[f][None])[0]]
    ]
    b_ = near_side[int(np.argmax(q_))]
    PROOF.append(
        PROOF[-1] if PROOF and PROOF[-1] in near_side and q_[near_side.index(PROOF[-1])] > 120 else b_
    )


def crop_of(c, f):
    'the part of the image around the ball, 560 x 595 pixels, and the same part as a camera matrix'
    p = distort(project(PM[c], foc2[f][None]), c)[0]
    w_, h_ = 560, 595
    x0 = float(np.clip(p[0] - w_ / 2, 0, meta[c]['width'] - w_))
    y0 = float(np.clip(p[1] - h_ / 2, 0, meta[c]['height'] - h_))
    return x0, y0, 958 / w_


def proof(args):
    f, im = args
    c = PROOF[f]
    x0, y0, z = crop_of(c, f)
    o = np.zeros((1080, 1920, 3), np.uint8)
    o[:] = D1
    H_ = 1018
    real = cv2.warpAffine(
        im, np.float32([[z, 0, -x0 * z], [0, z, -y0 * z]]), (958, H_), flags=cv2.INTER_CUBIC
    )[:, :, ::-1]
    K, R, t = CAM[c]
    mid_ = np.array([[x0 + 280, y0 + 297]])
    sh_ = (undistort(mid_, c) - mid_)[0]
    cam = (
        np.array(
            [
                [K[0, 0] * z, 0, (K[0, 2] - x0 - sh_[0]) * z],
                [0, K[1, 1] * z, (K[1, 2] - y0 - sh_[1]) * z],
                [0, 0, 1.0],
            ]
        ),
        R,
        t,
    )
    g = np.zeros((H_, 958, 3), np.uint8)
    pitch(g, cam)
    g = scene(g, cam, f * UP, False)
    o[62:, :958], o[62:, 962:] = real, g
    q = Image.fromarray(o)
    D = ImageDraw.Draw(q)
    D.text((16, 16), f"Real camera {meta[c]['number']}", font=F1, fill=W1)
    D.text((978, 16), '3D reconstruction, same camera, same moment', font=F1, fill=W1)
    D.text((1904, 20), f'{f*dt:.2f} s', font=F2, fill=W2, anchor='ra')
    return np.asarray(q).tobytes()


def proof_images():
    its = {c: read(c, START, START + NR) for c in sorted(set(PROOF))}
    for f in range(NR):
        z = {c: next(it)[1] for c, it in its.items()}
        yield f, z[PROOF[f]]


import os

t0 = time.time()
os.environ['OMP_NUM_THREADS'] = '1'
SN = write(
    'football_3d.mp4',
    FPS,
    ((f, [im for _, im in its]) for f, its in enumerate(zip(*[read(c, START, START + NR) for c in show]))),
    compose,
    NR,
)
if CLEAN_VIDEO:
    SN += write('football_3d_clean.mp4', FPS * UP, iter(range((NR - 1) * UP + 1)), full, (NR - 1) * UP + 1)
if PROOF_VIDEO:
    SN += write('football_3d_proof.mp4', FPS, proof_images(), proof, NR)
print(f'videos made in {(time.time() - t0)/60:.1f} min')
for z in SN[1::2]:
    plt.figure(figsize=(16, 9))
    plt.imshow(z)
    plt.axis('off')
    plt.show()
print(
    'Done. In the Output panel: football_3d_clean.mp4, football_3d.mp4, football_3d_proof.mp4, match_report.png, stats_players.csv, stats_teams.csv, events.csv, stats.json, preview.mp4, metrics.json'
)
