"""Cluster the kit colours into two teams.

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
from sklearn.cluster import KMeans

P['feat'] = np.c_[
    P['lab'] * [0.35, 0.7, 0.7], P['kit'][:, :3] * [0.6, 0.8, 0.8], P['kit'][:, 3:] * [0.4, 0.6, 0.6]
]  # shirt, shorts, socks
ok = ~np.isnan(P['feat']).any(1)
X = P['feat'][ok]
team = np.full(len(ok), -1)
centres = None
if ok.sum() >= 20:
    km = KMeans(min(8, ok.sum() // 3), n_init=10, random_state=0).fit(X)
    cc, size = km.cluster_centers_, np.bincount(km.labels_).astype(float)
    # the two teams are the two groups that are both large and clearly different (the referee is different, but alone)
    near = np.linalg.norm(cc[:, None] - cc[None], axis=2)
    mass = np.array([size[near[i] < 25].sum() for i in range(len(cc))])
    a, b = max(
        ((i, j) for i in range(len(cc)) for j in range(i)),
        key=lambda z: min(mass[z[0]], mass[z[1]]) / mass.max() * min(near[z], 60),
    )
    a, b = cc[a], cc[b]
    for _ in range(15):  # refine, without the people who fit neither team
        d = np.stack([np.linalg.norm(X - a, axis=1), np.linalg.norm(X - b, axis=1)], 1)
        l = d.argmin(1)
        gap = np.linalg.norm(a - b)
        g_ = d.min(1) < 0.6 * gap
        if (g_ & (l == 0)).sum() > 5 and (g_ & (l == 1)).sum() > 5:
            a, b = np.median(X[g_ & (l == 0)], 0), np.median(X[g_ & (l == 1)], 0)
    l[d.min(1) > 0.75 * gap] = -1
    team[ok] = l
    centres = np.stack([a, b])
    print('distance between the two kits:', round(float(gap), 1), '(under 25 is risky)')
P['team'] = team
print({t: int((team == t).sum()) for t in (0, 1, -1)}, '(-1 = other or unknown)')
