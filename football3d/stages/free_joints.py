"""First optimisation of all 3D joints, without a body model.

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
# ---- first guess of the skeletons
TYP = {
    b: l * 1.8 for b, l in zip(BONES, [0.29, 0.13] + [0.11, 0.17, 0.15, 0.05, 0.055, 0.245, 0.24, 0.11] * 2)
}
EXTRA = {(3, 11): 0.36, (7, 15): 0.2, (3, 7): 0.47, (11, 15): 0.47}
LINKS = BONES + list(EXTRA)
TYP.update(EXTRA)


def facing(Q):
    l = np.nan_to_num(Q[:, 3] - Q[:, 11]) + np.nan_to_num(Q[:, 7] - Q[:, 15])
    l[:, 2] = 0
    n_ = np.linalg.norm(l, axis=1, keepdims=True)
    return np.where(n_ > 0.05, l / (n_ + 1e-9), 0)


Q0 = np.full((NT, NF, 19, 3), np.nan)
SEEN = np.zeros((NT, NF, 19), bool)
LEN = np.zeros((NT, len(LINKS)))
for k, t in enumerate(tracks):
    fs = np.array(sorted(t['ob']))
    a, b = fs[0], fs[-1]
    r = np.arange(a, b + 1)
    o = np.array([t['ob'][x] for x in fs])
    root = np.c_[
        smooth(
            np.stack(
                [
                    pd.Series(np.interp(r, fs, o[:, d]))
                    .rolling(5, center=True, min_periods=1)
                    .median()
                    .values
                    for d in (0, 1)
                ],
                1,
            ),
            W(0.6),
        ),
        np.zeros(len(r)),
    ]
    Q = np.full((len(r), 19, 3), np.nan)
    for x in fs:
        Q[x - a] = t['kp'][x]
    Q -= root[:, None]
    Q[(np.linalg.norm(Q[..., :2], axis=2) > 1.3) | (Q[..., 2] < -0.4) | (Q[..., 2] > 2.4)] = np.nan
    SEEN[k, a : b + 1] = ~np.isnan(Q[..., 0])
    v = np.gradient(root[:, :2], axis=0) * FPS if len(r) > 2 else np.zeros((len(r), 2))
    v = np.c_[v, np.zeros(len(r))]
    ok = [
        i for i in range(len(r)) if (~np.isnan(Q[i][[3, 7, 11, 15], 0])).all()
    ]  # left/right over time: Viterbi with two states
    if ok:

        def unary(i, s):
            sp_ = np.linalg.norm(v[i])
            q = Q[i][SWAP] if s else Q[i]
            fw = np.cross(facing(q[None])[0], [0, 0, 1.0])
            return 0.6 * s + (0.25 * min(sp_, 4) / 4 * (1 - fw @ v[i] / sp_) if sp_ > 1.2 else 0)

        c_ = np.array([unary(ok[0], 0), unary(ok[0], 1)])
        bk = []
        for p, i in zip(ok[:-1], ok[1:]):
            T4 = [3, 7, 11, 15]
            d0 = np.linalg.norm(Q[i][T4] - Q[p][T4], axis=1).mean()
            d1 = np.linalg.norm(Q[i][SWAP][T4] - Q[p][T4], axis=1).mean()
            g = 4 / (1 + 0.15 * (i - p))
            tr_ = np.array([[d0, d1], [d1, d0]]) * g
            z = c_[:, None] + tr_
            bk.append(z.argmin(0))
            c_ = z.min(0) + [unary(i, 0), unary(i, 1)]
        s = int(c_.argmin())
        st_ = [s]
        for q in bk[::-1]:
            s = int(q[s])
            st_.append(s)
        for i, s in zip(ok, st_[::-1]):
            if s:
                Q[i] = Q[i][SWAP]
    for q, (u, w_) in enumerate(LINKS):
        d = np.linalg.norm(Q[:, u] - Q[:, w_], axis=1)
        d = d[~np.isnan(d)]
        LEN[k, q] = (
            (len(d) * np.clip(np.median(d), 0.75 * TYP[(u, w_)], 1.25 * TYP[(u, w_)]) + 15 * TYP[(u, w_)])
            / (len(d) + 15)
            if len(d)
            else TYP[(u, w_)]
        )
    for j in range(19):
        ok = ~np.isnan(Q[:, j, 0])
        if ok.sum() < 3:
            Q[:, j] = np.nan
            continue
        for d in range(3):
            y = np.interp(r, r[ok], Q[ok, j, d])
            m = pd.Series(y).rolling(5, center=True, min_periods=1).median().values
            Q[:, j, d] = smooth(np.where(abs(y - m) > 0.2, m, y), W(0.3))
    if np.isnan(Q[:, [1, 2]]).any():
        continue
    if np.isnan(Q[:, 0]).any():
        Q[:, 0] = Q[:, 1] + [0, 0, 0.23]
    lat = facing(Q)
    lat = np.where(np.abs(lat).sum(1, keepdims=True) > 0, lat, [0, 1.0, 0])
    fwd = np.cross(lat, [0, 0, 1.0])
    down = np.array([0, 0, -1.0])
    for o_, sg in ((0, 1), (8, -1)):  # joints that were never triangulated: neutral position
        for j, base, off in (
            (3, 1, lat * sg * 0.19 + down * 0.06),
            (4, 3, down * 0.3),
            (5, 4, down * 0.2 + fwd * 0.17),
            (6, 5, down * 0.05 + fwd * 0.07),
            (7, 2, lat * sg * 0.1),
            (8, 7, down * 0.44),
            (9, 8, down * 0.43),
            (10, 9, fwd * 0.19 + down * 0.05),
        ):
            if np.isnan(Q[:, j + o_]).any():
                Q[:, j + o_] = Q[:, base + o_ if base > 2 else base] + off
    Q0[k, a : b + 1] = Q + root[:, None]
for q, (u, w_) in enumerate(LINKS):  # left and right limbs have the same length
    if u >= 11 or w_ >= 11:
        z = (u - 8 if u >= 11 else u, w_ - 8)
        if z in LINKS:
            i = LINKS.index(z)
            LEN[:, q] = LEN[:, i] = (LEN[:, q] + LEN[:, i]) / 2


# ---- optimization of all joints, all frames, all players together
def optimize(Q0, steps=450):
    dev = torch.device('cuda' if CUDA else 'cpu')
    ten = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)
    on = ~np.isnan(Q0[..., 2, 0])
    V = 3
    uv = np.zeros((NT, NF, V, 19, 2))
    w = np.zeros((NT, NF, V, 19))
    cam = np.zeros((NT, NF, V), int)
    for k, t in enumerate(tracks):
        for f, ix in t['ix'].items():
            for v, i in enumerate(ix[:V]):
                uv[k, f, v] = np.nan_to_num(P['kp'][i])
                w[k, f, v] = P['w'][i] * on[k, f]
                cam[k, f, v] = P['cam'][i]
    M = ten(PM / np.linalg.norm(PM[:, 2, :3], axis=1)[:, None, None])[torch.tensor(cam, device=dev)]
    uv, w = ten(uv), ten(w)
    sw = torch.tensor(SWAP, device=dev)
    X = ten(np.nan_to_num(Q0)).requires_grad_(True)
    m1 = ten(on)
    a_, b_ = torch.tensor(LINKS, device=dev).T
    L0 = ten(LEN)[:, None]
    sl = ten([0.012] * len(BONES) + [0.03] * len(EXTRA))
    sa = ten([0.02, 0.012, 0.012] + [0.018, 0.04, 0.06, 0.07, 0.015, 0.04, 0.06, 0.07] * 2) * (25 / FPS) ** 2
    m3 = m1[:, 2:] * m1[:, 1:-1] * m1[:, :-2]
    m2 = m1[:, 1:] * m1[:, :-1]

    def px(X):
        h = torch.einsum('kfvab,kfjb->kfvja', M[..., :3], X) + M[..., None, :, 3]
        return h[..., :2] / h[..., 2:].clamp(min=1.0)

    def rho(r2):
        return r2 / (1 + r2 / 16)  # robust: more than 4 sigma has little effect

    opt = torch.optim.Adam([X], lr=0.02)
    U, Wt = uv, w
    for s in range(steps):
        for g in opt.param_groups:
            g['lr'] = 0.02 * (1 - s / steps) + 0.001
        if s % 75 == 0:  # is left/right swapped in this view?
            with torch.no_grad():
                p = px(X)
                e0 = (w * rho(((p - uv) ** 2).sum(-1) / 25)).sum(-1)
                e1 = (w[..., sw] * rho(((p - uv[..., sw, :]) ** 2).sum(-1) / 25)).sum(-1)
                z = (e1 + 2 < e0)[..., None]
                U = torch.where(z[..., None], uv[..., sw, :], uv)
                Wt = torch.where(z, w[..., sw], w)
                swapped = float((z[..., 0] & (w.sum(-1) > 0)).float().sum() / (w.sum(-1) > 0).float().sum())
        E = (Wt * rho(((px(X) - U) ** 2).sum(-1) / 9)).sum()
        E = E + ((((X[:, :, a_] - X[:, :, b_]).norm(dim=-1) - L0) / sl) ** 2 * m1[..., None]).sum() * 0.5
        E = E + ((((X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]) ** 2).sum(-1) / sa**2) * m3[..., None]).sum() * 0.6
        ft = X[:, :, [9, 17, 10, 18]]
        fl = ten([0.09, 0.09, 0.045, 0.045])
        E = E + (torch.relu(fl - ft[..., 2]) ** 2 / 0.02**2 * m1[..., None]).sum()
        touch = torch.sigmoid((fl + 0.03 - ft[:, 1:, :, 2]) / 0.01).detach()
        E = (
            E
            + (
                touch
                * ((ft[:, 1:, :, :2] - ft[:, :-1, :, :2]) ** 2).sum(-1)
                / (0.05 * 25 / FPS) ** 2
                * m2[..., None]
            ).sum()
            * 0.3
        )  # a foot on the grass does not slide
        l_ = X[:, :, 3] - X[:, :, 11] + X[:, :, 7] - X[:, :, 15]
        fw = torch.stack([l_[..., 1], -l_[..., 0]], -1)
        fw = (fw / (fw.norm(dim=-1, keepdim=True) + 0.05)).detach()
        dot = lambda j, a, b: ((X[:, :, j, :2] - (X[:, :, a, :2] + X[:, :, b, :2]) / 2) * fw).sum(-1)
        for o_ in (0, 8):
            E = (
                E
                + (
                    (
                        torch.relu(-0.005 - dot(8 + o_, 7 + o_, 9 + o_)) ** 2
                        + torch.relu(dot(4 + o_, 3 + o_, 5 + o_) - 0.02) ** 2
                        + torch.relu(0.05 - ((X[:, :, 10 + o_, :2] - X[:, :, 9 + o_, :2]) * fw).sum(-1)) ** 2
                        * 0.3
                    )
                    / 0.03**2
                    * m1
                ).sum()
            )
        opt.zero_grad()
        E.backward()
        opt.step()
    Y = X.detach().cpu().numpy().astype(float)
    Y[~on] = np.nan
    return Y, swapped


t0 = time.time()
RJ, swp = optimize(Q0)
print(f'pose optimization: {time.time()-t0:.0f} s, left/right corrected in {100*swp:.0f}% of the views')
keep = [k for k in range(NT) if not np.isnan(RJ[k]).all()]
RJ, SEEN, TEAM, LABS, LEN, tracks = (
    RJ[keep],
    SEEN[keep],
    [TEAM[k] for k in keep],
    LABS[keep],
    LEN[keep],
    [tracks[k] for k in keep],
)
NT = len(keep)
ON = ~np.isnan(RJ[..., 2, 0])
sp = np.linalg.norm(np.diff(RJ[:, :, 2, :2], axis=1), axis=2) * FPS
print(
    f'{NT} tracks, {ON.sum()/NF:.1f} players per frame, top speed {np.nanpercentile(sp, 99):.1f} m/s (over 10 would be suspicious)'
)
print(
    f'joints seen by 2+ cameras: {100*SEEN[ON].mean():.0f}% (the others come from one camera and the motion model)'
)
