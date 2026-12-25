"""Load the person/ball detector and the pose network; map keypoints to 19 joints.

Runs inside the shared namespace of `football3d.pipeline`.
"""

# ruff: noqa: F821
from ultralytics import YOLO

DEV = 0 if CUDA else 'cpu'
try:
    det = YOLO(DET_MODEL)
except Exception as e:
    print('using yolo11x instead:', repr(e)[:120])
    DET_MODEL = 'yolo11x.pt'
    det = YOLO(DET_MODEL)
JOINTS = [
    'head',
    'neck',
    'pelvis',
    'L_shoulder',
    'L_elbow',
    'L_wrist',
    'L_hand',
    'L_hip',
    'L_knee',
    'L_ankle',
    'L_toe',
    'R_shoulder',
    'R_elbow',
    'R_wrist',
    'R_hand',
    'R_hip',
    'R_knee',
    'R_ankle',
    'R_toe',
]
BONES = [(2, 1), (1, 0)] + [
    b
    for o in (0, 8)
    for b in (
        (1, 3 + o),
        (3 + o, 4 + o),
        (4 + o, 5 + o),
        (5 + o, 6 + o),
        (2, 7 + o),
        (7 + o, 8 + o),
        (8 + o, 9 + o),
        (9 + o, 10 + o),
    )
]

if POSE == 'rtmpose':
    try:
        import onnxruntime as ort

        if CUDA and hasattr(ort, 'preload_dlls'):
            ort.preload_dlls()
        from rtmlib import RTMPose

        rtm = RTMPose(
            RTM_MODEL, model_input_size=RTM_SIZE, backend='onnxruntime', device='cuda' if CUDA else 'cpu'
        )
        where = rtm.session.get_providers()[0]
        print('RTMPose runs on', where)
        if CUDA and 'CUDA' not in where:
            raise RuntimeError('it fell back to the CPU, which is much slower')
    except Exception as e:
        print('RTMPose not available, using YOLO pose instead:', repr(e)[:200])
        POSE = 'yolo'
if POSE == 'yolo':
    ypose = YOLO('yolo26x-pose.pt')


def to19(k, s):
    'k: points (17 or 26, 2), s: scores -> 19 joints and scores'
    K = np.full((19, 2), np.nan)
    S = np.zeros(19)

    def put(j, ids):
        if min(s[i] for i in ids) > 0:
            K[j] = np.mean([k[i] for i in ids], 0)
            S[j] = min(s[i] for i in ids)

    for o, sh in ((3, 5), (11, 6)):  # left, right
        for a, b in ((0, 0), (1, 2), (2, 4), (4, 6), (5, 8), (6, 10)):
            put(o + a, [sh + b])
        w, e = o + 2, o + 1  # hand = forearm extended by 35 %
        if S[w] > 0 and S[e] > 0:
            K[o + 3] = K[w] + 0.35 * (K[w] - K[e])
            S[o + 3] = 0.5 * min(S[w], S[e])
    put(2, [11, 12])
    ears = [i for i in (3, 4) if s[i] > 0.3]
    put(0, ears if ears else [0])
    if len(k) == 26:
        put(1, [18])
        put(10, [20])
        put(18, [21])
    else:
        put(1, [5, 6])
    return K, S


BATCH = True


def poses(im, boxes):
    if len(boxes) == 0:
        return []
    if POSE == 'rtmpose':
        global BATCH
        if BATCH:
            try:
                pre = [rtm.preprocess(im, list(b)) for b in boxes]
                x = np.stack([p[0] for p in pre]).transpose(0, 3, 1, 2).astype(np.float32)
                n8 = -len(x) % 8
                x = np.concatenate(
                    [x, np.zeros((n8, *x.shape[1:]), np.float32)]
                )  # always 8 at a time: every new size would make the GPU prepare again
                r_ = [
                    rtm.session.run(None, {rtm.session.get_inputs()[0].name: x[i : i + 8]})
                    for i in range(0, len(x), 8)
                ]
                sx, sy = [np.concatenate([q[k] for q in r_])[: len(boxes)] for k in (0, 1)]
                assert len(sx) == len(boxes)
                o = [
                    rtm.postprocess((sx[i : i + 1], sy[i : i + 1]), pre[i][1], pre[i][2])
                    for i in range(len(boxes))
                ]
                return [to19(k[0], s[0]) for k, s in o]
            except Exception:
                BATCH = False  # this model file only accepts one player at a time
        k, s = rtm(im, boxes)
        return [to19(a, b) for a, b in zip(k, s)]
    H, W = im.shape[:2]
    crops, org = [], []
    for x0, y0, x1, y1 in boxes:
        m = 0.15 * (y1 - y0)
        a, b, c, d = int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(W, x1 + m)), int(min(H, y1 + m))
        crops.append(im[b:d, a:c])
        org.append((a, b))
    out = []
    for i in range(0, len(crops), 32):
        for r, o, cr in zip(
            ypose.predict(crops[i : i + 32], imgsz=320, conf=0.05, verbose=False, device=DEV),
            org[i : i + 32],
            crops[i : i + 32],
        ):
            if r.keypoints is None or len(r.keypoints) == 0:
                out.append((np.full((19, 2), np.nan), np.zeros(19)))
                continue
            bx = r.boxes.xywh.cpu().numpy()
            mid = np.array([cr.shape[1], cr.shape[0]]) / 2  # the person in the middle of the crop
            j = int(np.argmin(np.linalg.norm(bx[:, :2] - mid, axis=1) / np.sqrt(bx[:, 3])))
            out.append(to19(r.keypoints.xy[j].cpu().numpy() + o, r.keypoints.conf[j].cpu().numpy()))
    return out
