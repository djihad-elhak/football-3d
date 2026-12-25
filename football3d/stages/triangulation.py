"""Triangulate the joints of every player in every frame.

Runs inside the shared namespace of `football3d.pipeline`.
"""


# ruff: noqa: F821
# ---- triangulation of every player in every frame
def pose3d(k):
    k = k[:3]
    cs = P['cam'][k]
    uv = P['kp'][k].copy()
    w = P['w'][k].copy()
    best = None
    o = int(np.argmax(w[:, 3:].sum(1)))
    for flip in range(2 ** (len(k) - 1)):  # try left/right swapped in the other views
        u, v = uv.copy(), w.copy()
        b = 0
        for a in range(len(k)):
            if a == o:
                continue
            if flip >> b & 1:
                u[a], v[a] = u[a][SWAP], v[a][SWAP]
            b += 1
        X = triangulate(cs, u, v)
        e = np.stack([np.linalg.norm(project(PM[c], X) - q, axis=1) for c, q in zip(cs, u)])
        e[v == 0] = np.nan
        z = np.nanmean(np.minimum(np.nan_to_num(e[:, 3:], nan=np.nan), 40)) if (v[:, 3:] > 0).sum() else 40
        z += 1.5 * bin(flip).count('1')  # swap only when it is clearly better
        if best is None or z < best[0]:
            best = (z, X, e, flip)
    _, X, e, flip = best
    bad = np.nanmax(np.where(np.isnan(e), 0, e), 0) > 25
    X[bad] = np.nan
    return X, e, flip


OBS = []
ERR = []
nswap = nmulti = 0
import warnings

warnings.simplefilter('ignore', RuntimeWarning)
for f in FRAMES:
    ob = []
    cl = groups(f, G)
    for k in cl:
        if len(k) > 1:
            X, e, fl = pose3d(k)
            nmulti += 1
            nswap += fl > 0
            ERR.append(np.nanmean(e, 0))
            g = G[k].mean(0)
            if not np.isnan(X[[9, 17], 0]).any():
                g = X[[9, 17], :2].mean(0)
            ob.append((g, [int(P['team'][i]) for i in k], X, len(k), k))
    for k in cl:
        if len(k) == 1 and all(np.linalg.norm(o[0] - G[k[0]]) > 1.5 for o in ob):
            ob.append((G[k[0]], [int(P['team'][k[0]])], np.full((19, 3), np.nan), 1, k))
    OBS.append(ob)
ERR = np.array(ERR) if ERR else np.full((1, 19), np.nan)
print(
    f'players seen by 2+ cameras: {nmulti/len(FRAMES):.1f} per frame, by one camera only: {sum(o[3]==1 for ob in OBS for o in ob)/len(FRAMES):.1f}'
)
print(
    f'median joint reprojection error: {np.nanmedian(ERR):.1f} px, left/right corrected in {100*nswap/max(nmulti,1):.0f}% of the poses'
)
assert nmulti, 'No player was matched between two cameras. Look at preview.mp4 and at the team colours.'
