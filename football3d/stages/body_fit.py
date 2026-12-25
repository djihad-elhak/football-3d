"""Fit the bodies, with planted feet and ball contact (paper, Sec. 3.5).

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
SMOOTH = 2.0  # higher = calmer motion, lower = follows the detections more closely
# ---- fit the player model: joint angles instead of free points
RAD = np.pi / 180


def fit_model(RJ, steps=(250, 450, 450), dev='cpu'):
    dev = torch.device(dev)
    ten = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)
    dt = 1 / FPS
    r2 = (25 / FPS) ** 2
    on = ~np.isnan(RJ[..., 2, 0])
    J_ = np.nan_to_num(RJ)
    m1 = ten(on)
    m2 = m1[:, 1:] * m1[:, :-1]
    m3 = m1[:, 2:] * m1[:, 1:-1] * m1[:, :-2]
    # one body size per player, from the limb lengths
    with torch.no_grad():
        X0 = kinematics(torch.zeros(1, ND, dtype=torch.float64), torch.ones(1, dtype=torch.float64))[2][
            0, :19
        ].numpy()
    L0 = np.array([np.linalg.norm(X0[a] - X0[b]) for a, b in LINKS])
    use = [
        i
        for i, l in enumerate(LINKS)
        if l in ((7, 8), (8, 9), (15, 16), (16, 17), (3, 4), (4, 5), (11, 12), (12, 13), (3, 7), (11, 15))
    ]
    size = np.clip(np.median(LEN[:, use] / L0[use], 1), 0.90, 1.12)
    size = 1 + (size - 1) * 0.8
    ls = ten(np.log(1 + (size - 1) * 0.3)).requires_grad_(True)  # refined below, together with the pose
    # first guess: position, heading, upright body
    q = np.zeros((NT, NF, ND))
    q[..., :3] = J_[..., 2, :]
    l = J_[..., 3, :2] - J_[..., 11, :2] + J_[..., 7, :2] - J_[..., 15, :2]
    yaw = np.arctan2(-l[..., 0], l[..., 1])
    v = np.zeros((NT, NF, 2))
    for k in range(NT):
        i = np.where(on[k])[0]
        if len(i):
            q[k, i, 3] = smooth(np.unwrap(yaw[k, i])[:, None], W(0.4))[:, 0]
            v[k, i] = smooth(np.gradient(J_[k, i, 2, :2], axis=0) * FPS, W(0.5)) if len(i) > 5 else 0
    sp = np.linalg.norm(v, axis=2)
    sp_t = ten(sp)
    run = ten(np.clip(sp / 4, 0, 1.3))
    q[..., D_L + 3] = q[..., D_R + 3] = 0.4
    q[..., D_L + 7] = q[..., D_R + 7] = 0.4
    q[..., D_L + 5] = q[..., D_R + 5] = -0.2
    # what is normal for a human: mean and spread of every angle, then hard limits
    mu = torch.zeros(NT, NF, ND, device=dev)
    sd = torch.full((ND,), 1e3, device=dev)
    mu[..., 4] = 0.03 + 0.03 * run * 4
    sd[3] = 1e3
    sd[4] = 9 * RAD
    sd[5] = 5 * RAD
    sd[6:9] = ten([6, 9, 14]) * RAD
    mu[..., 7] = 0.05
    sd[9:12] = ten([8, 14, 28]) * RAD
    lo = torch.full((ND,), -1e3, device=dev)
    hi = -lo
    lo[4], hi[4], lo[5], hi[5] = -0.35, 0.6, -0.3, 0.3
    lo[6:9], hi[6:9] = ten([-0.35, -0.35, -0.7]), ten([0.35, 0.7, 0.7])
    lo[9:12], hi[9:12] = ten([-0.4, -0.7, -1.2]), ten([0.4, 0.7, 1.2])
    for d, g in ((D_L, 1.0), (D_R, -1.0)):
        mu[..., d] = g * 0.13
        sd[d : d + 3] = ten([24, 38, 16]) * RAD
        mu[..., d + 3] = 0.35 + 1.0 * run.clamp(max=1)
        sd[d + 3] = 32 * RAD
        mu[..., d + 4] = g * 0.04
        mu[..., d + 5] = -0.15
        sd[d + 4 : d + 7] = ten([8, 32, 9]) * RAD
        mu[..., d + 7] = 0.35
        sd[d + 7] = 42 * RAD
        sd[d + 8] = 13 * RAD
        a, b = sorted((-0.25 * g, 2.6 * g))
        lo[d], hi[d] = a, b
        lo[d + 1], hi[d + 1] = -3.0, 1.1
        lo[d + 2], hi[d + 2] = -0.7, 0.7
        lo[d + 3], hi[d + 3] = 0.05, 2.5
        a, b = sorted((-0.45 * g, 0.8 * g))
        lo[d + 4], hi[d + 4] = a, b
        lo[d + 5], hi[d + 5] = -1.9, 0.6
        lo[d + 6], hi[d + 6] = -0.6, 0.6
        lo[d + 7], hi[d + 7] = 0.03, 2.4
        lo[d + 8], hi[d + 8] = -0.85, 0.5
    sa = torch.full((ND,), 7 * RAD, device=dev)
    sa[:2] = 0.010
    sa[2] = 0.010
    sa[3:6] = ten([3, 1.2, 1.2]) * RAD
    sa[6:12] = ten([1.5, 1.5, 2, 1.5, 1.5, 2.5]) * RAD
    for d in (D_L, D_R):
        sa[d : d + 4] = ten([3, 5, 2.5, 5]) * RAD
        sa[d + 4 : d + 9] = ten([2, 6, 2, 8, 7]) * RAD
    sa = sa * r2
    ti = ten(J_)
    wj = ten([1, 1, 2] + [1, 1, 1, 0.4, 1.5, 1.5, 1.5, 0.8] * 2)
    # image observations
    V = 3
    uv = np.zeros((NT, NF, V, 19, 2))
    w = np.zeros((NT, NF, V, 19))
    cam = np.zeros((NT, NF, V), int)
    h = np.full((NT, NF, V), 90.0)
    for k, t in enumerate(tracks):
        for f, ix in t['ix'].items():
            for a, i in enumerate(ix[:V]):
                uv[k, f, a] = np.nan_to_num(P['kp'][i])
                w[k, f, a] = P['w'][i] * on[k, f]
                cam[k, f, a] = P['cam'][i]
                h[k, f, a] = np.clip(P['box'][i, 3] - P['box'][i, 1], 30, 400)
    M = ten(PM / np.linalg.norm(PM[:, 2, :3], axis=1)[:, None, None])[torch.tensor(cam, device=dev)]
    uv, w = ten(uv), ten(w) * wj
    sw = torch.tensor(SWAP, device=dev)
    sig = ten(0.03 * h)[..., None]

    def px(X):
        o = torch.einsum('kfvab,kfjb->kfvja', M[..., :3], X) + M[..., None, :, 3]
        return o[..., :2] / o[..., 2:].clamp(min=1.0)

    rho = lambda e: e / (1 + e / 12)
    Q = ten(q).requires_grad_(True)
    U, Wt = uv, w
    lock = None
    touch = []
    keep_ = [i for i, g in enumerate(SEG) if not g.startswith(('uarm', 'farm', 'hand'))]
    V0 = MESH['v'] / 16000.0
    vs_ = MESH['wi'][np.arange(len(V0)), MESH['ww'].argmax(1)]
    vi_ = np.where(np.isin(vs_, keep_))[0][::2]
    BL = ten(np.nan_to_num(BALL, nan=99.0))
    rad = ten([0.12, 0.10, 0.14] + [0.07, 0.05, 0.04, 0.05, 0.10, 0.07, 0.05, 0.05] * 2)
    far_ = np.ones((NT, NF))
    for t_, k, _ in TOUCH:
        far_[k, max(0, int(t_ * FPS) - 1) : int(t_ * FPS) + 3] = 0
    far_ = ten(far_)[..., None]

    def spot(G_, p_, s_, g, a):
        return p_ + (G_ @ ten(AL[g] @ (a - JP[ORG[g]]))) * s_

    for stage, n in enumerate(steps):
        opt = torch.optim.Adam([dict(params=[Q]), dict(params=[ls], lr=0.002 * (stage > 0))])
        for i in range(n):
            opt.param_groups[0]['lr'] = (0.03, 0.015, 0.012)[stage] * (1 - 0.9 * i / n)
            s = (0.09 * torch.tanh(ls / 0.09)).exp()[:, None].expand(NT, NF)
            G_, p_, X = kinematics(Q, s)
            sole = X[:, :, 19:]
            if stage and i % 150 == 0:
                with torch.no_grad():
                    p = px(X[:, :, :19])
                    e0 = (w * rho(((p - uv) ** 2).sum(-1) / sig**2)).sum(-1)
                    ws = w[..., sw]
                    us = uv[..., sw, :]
                    e1 = (ws * rho(((p - us) ** 2).sum(-1) / sig**2)).sum(-1)
                    z = (e1 + 1.5 < e0)[..., None]
                    U = torch.where(z[..., None], us, uv)
                    Wt = torch.where(z, ws, w)
            if stage == 0:
                E = (((X[:, :, :19] - ti) ** 2).sum(-1) / 0.05**2 * wj * m1[..., None]).clamp(
                    max=60
                ).sum() * 0.3
            else:
                E = (Wt * rho(((px(X[:, :, :19]) - U) ** 2).sum(-1) / sig**2)).sum()
            E = E + ((ls / 0.04) ** 2 * m1.sum(1)).sum() * 0.3
            E = (
                E
                + (((Q - mu) / sd) ** 2 * m1[..., None]).sum() * 0.35
                + (((torch.relu(lo - Q) + torch.relu(Q - hi)) / (3 * RAD)) ** 2 * m1[..., None]).sum()
            )
            E = E + (((Q[:, 2:] - 2 * Q[:, 1:-1] + Q[:, :-2]) / sa) ** 2 * m3[..., None]).sum() * SMOOTH
            E = E + ((torch.relu(-sole[..., 2]) / 0.01) ** 2 * m1[..., None]).sum()  # not through the grass
            low = sole[..., 2].min(-1).values
            E = (
                E + ((torch.relu(low - 0.06 * (sp_t > 2.2)) / 0.02) ** 2 * m1).sum()
            )  # somebody has to carry the weight: no floating
            com = 0.5 * X[:, :, 2, :2] + 0.4 * X[:, :, 1, :2] + 0.1 * X[:, :, 0, :2]
            sup = (sole[:, :, :2, :2].mean(2) + sole[:, :, 2:, :2].mean(2)) / 2
            E = (
                E + (((com - sup) ** 2).sum(-1) / 0.10**2 * torch.relu(1 - sp_t / 1.2) * m1).sum() * 0.5
            )  # balance when standing or walking slowly
            if lock is not None:
                on_, xy = lock
                ball_ = X[:, :, [20, 22]]
                E = (
                    E
                    + (
                        on_ * (((ball_[..., :2] - xy) ** 2).sum(-1) / 0.008**2 + (ball_[..., 2] / 0.008) ** 2)
                    ).sum()
                    * 0.5
                )
            if stage == 2 and i in (
                60,
                200,
            ):  # which part of the body touches the ball? the nearest point of the skin, arms excluded
                touch = []
                with torch.no_grad():
                    for t_, k, b_ in TOUCH:
                        f0 = int(np.clip(t_ * FPS, 0, NF - 2))
                        u_ = t_ * FPS - f0
                        best = None
                        if not (on[k, f0] and on[k, f0 + 1]):
                            continue
                        for g_ in keep_:
                            v_ = vi_[vs_[vi_] == g_]
                            g = SEG[g_]
                            if len(v_) == 0:
                                continue
                            z = sum(
                                c_
                                * (
                                    p_[g][k, f_].cpu().numpy()
                                    + (V0[v_] - JP[ORG[g]])
                                    @ AL[g].T
                                    @ G_[g][k, f_].cpu().numpy().T
                                    * float(s[k, 0])
                                )
                                for c_, f_ in ((1 - u_, f0), (u_, f0 + 1))
                            )
                            d_ = np.linalg.norm(z - b_, axis=1)
                            a = int(d_.argmin())
                            c_ = d_[a] + (0 if g.startswith('foot') or b_[2] > 0.7 else 0.10)
                            if best is None or c_ < best[0]:
                                best = (c_, d_[a], g, V0[v_[a]])
                        if best[1] < 1.0:
                            touch.append((k, f0, u_, best[2], best[3], ten(b_)))
            for k, f0, u_, g, a, b_ in touch:
                z = (1 - u_) * spot(G_[g][k, f0], p_[g][k, f0], s[k, 0], g, a) + u_ * spot(
                    G_[g][k, f0 + 1], p_[g][k, f0 + 1], s[k, 0], g, a
                )
                E = E + 3 * (((z - b_).norm() - 0.115) / 0.012) ** 2 * 0.5
            if stage == 2:
                E = (
                    E
                    + (
                        (torch.relu(rad + 0.115 - (X[:, :, :19] - BL[None, :, None]).norm(dim=-1)) / 0.03)
                        ** 2
                        * far_
                        * m1[..., None]
                    ).sum()
                )  # no touch: the ball stays outside the body
            opt.zero_grad()
            E.backward()
            opt.step()
        if stage == 1:  # which foot is planted, and where? it must then stay exactly there
            with torch.no_grad():
                b = X[:, :, [20, 22]].cpu().numpy()
            on_ = np.zeros(b.shape[:3])
            xy = np.zeros((*b.shape[:3], 2))
            nlock = 0
            for k in range(NT):
                i = np.where(on[k])[0]
                if len(i) < 6:
                    continue
                for g in range(2):
                    c = b[k, i, g]
                    vv = np.linalg.norm(np.gradient(c[:, :2], axis=0), axis=1) * FPS
                    ok = (c[:, 2] < 0.05) & (vv < 0.45 + 0.38 * sp[k, i])
                    a = 0
                    while a < len(ok):
                        if not ok[a]:
                            a += 1
                            continue
                        e = a
                        while (
                            e + 1 < len(ok)
                            and ok[e + 1]
                            and np.linalg.norm(c[e + 1, :2] - np.median(c[a : e + 1, :2], 0)) < 0.16
                        ):
                            e += 1
                        if e - a >= max(1, int(0.06 * FPS)):
                            on_[k, i[a : e + 1], g] = 1
                            xy[k, i[a : e + 1], g] = np.median(c[a : e + 1, :2], 0)
                            nlock += 1
                        a = e + 1
            lock = (ten(on_), ten(xy))
    with torch.no_grad():
        size = (0.09 * torch.tanh(ls / 0.09)).exp().cpu().numpy().astype(float)
        X = kinematics(Q, s)[2].cpu().numpy().astype(float)
        Qn = Q.detach().cpu().numpy().astype(float)
    X[~on] = np.nan
    Qn[~on] = np.nan
    return Qn, size, X[:, :, :19], X[:, :, 19:], on_, nlock


t0 = time.time()
torch.cuda.empty_cache() if CUDA else None
try:
    ANG, SIZE, RJ, SOLE, PLANT, nl_ = fit_model(
        RJ, dev='cuda' if CUDA and NT * NF > 15000 else 'cpu'
    )  # short clips: the processor is fast enough
except Exception as e:
    print('the GPU could not do this step, the processor does it:', repr(e)[:300])
    ANG, SIZE, RJ, SOLE, PLANT, nl_ = fit_model(RJ, dev='cpu')
slide = np.linalg.norm(np.diff(SOLE[:, :, [1, 3], :2], axis=1), axis=3) * FPS
sl_ = slide[(PLANT[:, 1:] > 0) & (PLANT[:, :-1] > 0)]
print(
    f'player model fitted in {time.time()-t0:.0f} s: {nl_} foot plants, planted feet slide at {100*np.nanmean(sl_) if len(sl_) else 0:.1f} cm/s, body heights {(180*SIZE).round().astype(int).tolist()} cm'
)
np.savez_compressed(out / 'player_model.npz', angles=ANG, size=SIZE, planted=PLANT)
metrics['touches'] = len(TOUCH)
np.savez_compressed(
    out / 'reconstruction.npz',
    joints3d=RJ,
    triangulated=SEEN,
    team=np.array(TEAM),
    ball=BALL,
    fps=FPS,
    first_frame=START,
    joint_names=np.array(JOINTS),
    projection=PM,
)
