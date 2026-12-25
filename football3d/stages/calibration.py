"""Read the published calibration; projection and triangulation.

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
import pandas as pd
from scipy.optimize import linear_sum_assignment, least_squares
from scipy.signal import savgol_filter


def fetch(name):
    p = Path(VIDEO_DIR) / name
    if not p.exists():
        p.write_bytes(
            urllib.request.urlopen(
                urllib.request.Request(CALIB_URL + name, headers={'User-Agent': 'Mozilla/5.0'}), timeout=60
            ).read()
        )
    return p


cal = json.loads(fetch('issia_calibration.json').read_text())
FL = np.diag([1.0, -1, -1])
CAM = []
for m in meta:
    q = cal[f"cam{m['number']}"]
    px, py = q['principal_point']
    K = np.array([[q['x_focal_length'], 0, px], [0, q['y_focal_length'], py], [0, 0, 1]])
    R = np.array(q['rotation_matrix']) @ FL
    CAM.append((K, R, -R @ FL @ np.array(q['position_meters'])))
    if abs(2 * px + 1 - m['width']) > 12 or abs(2 * py + 1 - m['height']) > 12:
        print(
            f"WARNING camera {m['number']}: video is {m['width']}x{m['height']}, calibration expects {2*px+1:.0f}x{2*py+1:.0f}"
        )
PM = np.stack([K @ np.c_[R, t] for K, R, t in CAM])


def project(M, X):
    x = X @ M[:, :3].T + M[:, 3]
    return x[..., :2] / x[..., 2:]


def on_plane(c, uv, z=0.0):
    'image point of camera c -> pitch position, for a point at height z'
    K, R, t = CAM[c]
    C = -R.T @ t
    r = (np.linalg.inv(K) @ np.c_[uv, np.ones(len(uv))].T).T @ R
    return (C + r * ((z - C[2]) / r[:, 2:]))[:, :2]


def triangulate(cs, uv, w, M=None):
    'uv: views x points x 2, w: views x points (0 = not seen) -> points x 3, nan with fewer than 2 views'
    M = PM if M is None else M
    A = np.stack(
        [
            np.stack([u[:, :1] * M[c][2] - M[c][0], u[:, 1:] * M[c][2] - M[c][1]], 1)
            / np.linalg.norm(M[c][0, :3])
            for c, u in zip(cs, np.nan_to_num(uv))
        ]
    )
    A = (A * w[:, :, None, None]).transpose(1, 0, 2, 3).reshape(uv.shape[1], -1, 4)
    out = np.full((uv.shape[1], 3), np.nan)
    g = (w > 0).sum(0) > 1
    if g.any():
        N, b = A[g][:, :, :3], A[g][:, :, 3:]
        Nt = N.transpose(0, 2, 1)
        out[g] = np.linalg.solve(Nt @ N + 1e-12 * np.eye(3), -(Nt @ b))[:, :, 0]
    return out


print('camera positions (m):', {m['number']: (-R.T @ t).round(0).tolist() for m, (K, R, t) in zip(meta, CAM)})
