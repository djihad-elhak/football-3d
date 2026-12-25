"""Skeleton with 30 parameters and its skin.

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
import base64, io

MESH = np.load(ASSETS / 'player_mesh.npz')
# ---- player model: mesh, skeleton, forward kinematics (uses player_mesh.npz data in MESH)
JP = {str(k): v.astype(float) for k, v in zip(MESH['jn'], MESH['jp'])}
SEG = [str(s) for s in MESH['seg']]


def align(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + a @ b)


AL = {s: np.eye(3) for s in SEG}  # from the pose of the mesh file to a relaxed standing pose
for z, sg in (('L', 1), ('R', -1)):
    U_ = align(JP['elb' + z] - JP['sho' + z], np.array([0.02, sg * 0.13, -1.0]))
    AL['uarm' + z] = U_
    AL['farm' + z] = AL['hand' + z] = (
        align(U_ @ (JP['wri' + z] - JP['elb' + z]), np.array([0.10, sg * 0.05, -1.0])) @ U_
    )
    AL['thigh' + z] = align(JP['knee' + z] - JP['hip' + z], np.array([0.03, sg * 0.045, -1.0]))
    AL['shin' + z] = align(JP['ankle' + z] - JP['knee' + z], np.array([-0.05, sg * 0.03, -1.0]))
ORG = dict(
    pelvis='hip',
    belly='belly',
    chest='chest',
    neck='neck',
    head='skull',
    **{
        a + z: b + z
        for z in 'LR'
        for a, b in (
            ('uarm', 'sho'),
            ('farm', 'elb'),
            ('hand', 'wri'),
            ('thigh', 'hip'),
            ('shin', 'knee'),
            ('foot', 'ankle'),
        )
    },
)
PAR = dict(
    belly='pelvis',
    chest='belly',
    neck='chest',
    head='neck',
    **{
        a + z: (b if b in ('chest', 'pelvis') else b + z)
        for z in 'LR'
        for a, b in (
            ('uarm', 'chest'),
            ('farm', 'uarm'),
            ('hand', 'farm'),
            ('thigh', 'pelvis'),
            ('shin', 'thigh'),
            ('foot', 'shin'),
        )
    },
)
# the 19 detected joints and the sole points, each fixed to a body segment
PTS = [('head', JP['skull'] + [-0.01, 0, 0.02]), ('chest', np.array([0.01, 0, 1.50])), ('pelvis', JP['hip'])]
for z in 'LR':
    PTS += [
        ('uarm' + z, JP['sho' + z]),
        ('farm' + z, JP['elb' + z]),
        ('hand' + z, JP['wri' + z]),
        ('hand' + z, JP['hand' + z]),
        ('thigh' + z, JP['hip' + z]),
        ('shin' + z, JP['knee' + z]),
        ('foot' + z, JP['ankle' + z]),
        ('foot' + z, np.array([0.235, JP['ankle' + z][1] - (0.015 if z == 'L' else -0.015), 0.03])),
    ]
for z in 'LR':
    PTS += [
        ('foot' + z, np.array([-0.055, JP['ankle' + z][1], 0.0])),
        ('foot' + z, np.array([0.165, JP['ankle' + z][1], 0.0])),
    ]
# where the detector really puts its joints on the body, measured on 25 real players (forward, outward, up, in metres)
DET_OFF = dict(
    head=(0.03, 0, 0),
    neck=(0.06, 0, 0.061),
    pelvis=(0.009, 0, -0.030),
    sho=(-0.004, -0.050, -0.008),
    elb=(0.012, 0, 0),
    wri=(-0.035, -0.019, -0.004),
    hand=(-0.070, -0.023, 0.004),
    hip=(0.002, -0.015, -0.035),
    knee=(-0.023, 0, -0.023),
    ankle=(0.028, 0.004, 0.015),
    toe=(-0.043, 0, -0.003),
)
PTS_BODY = list(PTS)
for i_, n_ in enumerate(
    ['head', 'neck', 'pelvis'] + ['sho', 'elb', 'wri', 'hand', 'hip', 'knee', 'ankle', 'toe'] * 2
):
    o_ = np.array(DET_OFF[n_], float) * ([1, 1, 1] if i_ < 11 else [1, -1, 1])
    PTS[i_] = (PTS[i_][0], PTS[i_][1] + o_)
# 30 numbers per player and frame: position 3, yaw/pitch/roll 3, chest 3, head 3, then for left and right: shoulder 3, elbow, hip 3, knee, ankle
D_L, D_R = 12, 21
ND = 30


def rotvec(v):
    th = (v**2).sum(-1, keepdim=True).clamp(min=1e-12).sqrt()
    k = v / th
    x, y, z = k.unbind(-1)
    o = torch.zeros_like(x)
    K = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).view(*v.shape[:-1], 3, 3)
    th = th[..., None]
    return torch.eye(3, dtype=v.dtype, device=v.device) + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def axrot(t, ax):
    v = torch.zeros(*t.shape, 3, dtype=t.dtype, device=t.device)
    v[..., ax] = 1.0
    return rotvec(v * t[..., None] + 1e-9)


def kinematics(q, s):
    'q: (..., 30), s: body scale (...,) -> rotation and position of every segment, 23 points'
    c = lambda a: torch.as_tensor(np.array(a), dtype=q.dtype, device=q.device)
    G = {}
    p = {}
    G['pelvis'] = axrot(q[..., 3], 2) @ axrot(q[..., 4], 1) @ axrot(q[..., 5], 0)
    G['belly'] = G['pelvis'] @ rotvec(q[..., 6:9] / 2 + 1e-9)
    G['chest'] = G['pelvis'] @ rotvec(q[..., 6:9] + 1e-9)
    G['neck'] = G['chest'] @ rotvec(q[..., 9:12] / 2 + 1e-9)
    G['head'] = G['chest'] @ rotvec(q[..., 9:12] + 1e-9)
    for z, d in (('L', D_L), ('R', D_R)):
        G['uarm' + z] = G['chest'] @ rotvec(q[..., d : d + 3] + 1e-9)
        G['farm' + z] = G['hand' + z] = G['uarm' + z] @ axrot(-q[..., d + 3], 1)
        G['thigh' + z] = G['pelvis'] @ rotvec(q[..., d + 4 : d + 7] + 1e-9)
        G['shin' + z] = G['thigh' + z] @ axrot(q[..., d + 7], 1)
        G['foot' + z] = G['shin' + z] @ axrot(-q[..., d + 8], 1)
    p['pelvis'] = q[..., :3]
    for g in SEG:
        if g in PAR:
            u = PAR[g]
            p[g] = p[u] + (G[u] @ c(AL[u] @ (JP[ORG[g]] - JP[ORG[u]]))) * s[..., None]
    X = torch.stack([p[g] + (G[g] @ c(AL[g] @ (a - JP[ORG[g]]))) * s[..., None] for g, a in PTS], -2)
    return G, p, X


def skin_matrices(q, s):
    'numpy version for drawing: (30,), scale -> 15 matrices 3x4'
    with torch.no_grad():
        G, p, _ = kinematics(
            torch.as_tensor(q, dtype=torch.float64), torch.as_tensor(float(s), dtype=torch.float64)
        )
    o = []
    for g in SEG:
        R = G[g].numpy() @ AL[g] * s
        o.append(np.c_[R, p[g].numpy() - R @ JP[ORG[g]]])
    return np.array(o, np.float32)
