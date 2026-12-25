"""Shared by all experiment scripts: saved detections in, one reconstruction out, with optional ablations."""

import contextlib
import io
import json
from pathlib import Path

import numpy as np

from football3d.config import Config
from football3d.pipeline import RECONSTRUCTION, base_namespace, functions, source

HERE = Path(__file__).parent
RESULTS = HERE / 'results'
LEGS = [9, 10, 17, 18]  # ankles and toes
HANDS = [6, 14]

# an ablation is a list of (stage, text in the stage, replacement); a text that is not found is an error
ABLATIONS = {
    'published': [
        ('camera_correction', '    DATA_URL\n', '    False\n'),
        ('camera_correction', 'if not FIXED and len(pr_) > 60:', 'if False:'),
    ],
    'nooffset': [('body_model', 'PTS[i_] = (PTS[i_][0], PTS[i_][1] + o_)', 'pass')],
    'nolock': [('body_fit', 'lock = (ten(on_), ten(xy))', 'lock = None')],
    'nocontact': [
        ('body_fit', 'for t_, k, b_ in TOUCH:', 'for t_, k, b_ in []:'),
        ('body_fit', '                        * far_\n', '                        * far_ * 0\n'),
    ],
}
HIDE = (
    'matching',
    '    IDX.setdefault((int(f), int(c)), []).append(i)',
    '    i in HIDDEN or IDX.setdefault((int(f), int(c)), []).append(i)',
)


def load_detections(folder, config):
    """The namespace after the detection stages, rebuilt from the files that they saved."""
    space = base_namespace(config)
    z = np.load(Path(folder) / 'detections.npz')
    meta = json.loads(str(z['meta']))
    names = functions('models')
    space.update(
        meta=meta,
        clips=[Path(m['file']) for m in meta],
        FPS=meta[0]['fps'],
        LAST=config.START + config.N_FRAMES,
        out=Path(config.OUT_DIR),
        JOINTS=[str(j) for j in z['joints']],
        BONES=bones(),
        to19=names['to19'],
        P={k[7:]: z[k] for k in z.files if k.startswith('player_')},
        B={k[5:]: z[k] for k in z.files if k.startswith('ball_')},
    )
    Path(config.OUT_DIR).mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(source('teams'), 'teams', 'exec'), space)
    return space


def bones():
    return [(2, 1), (1, 0)] + [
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


def reconstruct(space, ablation='ours', hidden=None, stages=RECONSTRUCTION):
    """Runs the reconstruction stages. `hidden`: numbers of detections that must not exist for any stage."""
    edits = list(ABLATIONS.get(ablation, []))
    if hidden is not None:
        edits.append(HIDE)
        space['HIDDEN'] = set(hidden)
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        for stage in stages:
            code = source(stage)
            for s, old, new in edits:
                if s == stage:
                    assert old in code, f'{ablation}: text not found in {stage}: {old!r}'
                    code = code.replace(old, new)
            exec(compile(code, stage, 'exec'), space)
            if stage == 'free_joints':
                space['RJ_FREE'] = space['RJ'].copy()
    return text.getvalue()


def view_error(space, points, views, kp, seen, strict=False):
    """Error in one view, in cm at the depth of the player. views: (track, frame, detection)."""
    swap, rows, who = space['SWAP'], [], []
    for k, f, i in views:
        if np.isnan(points[k, f, 2, 0]):
            continue
        c = space['P']['cam'][i]
        intrinsics, r, t = space['CAM'][c]
        depth = (points[k, f] @ r.T + t)[:, 2] / intrinsics[0, 0] * 100
        u, q = space['project'](space['PM'][c], points[k, f]), kp[i].copy()
        q[~seen[i]] = np.nan
        a, b = [np.linalg.norm(u - z, axis=1) * depth for z in (q, q[swap])]
        rows.append(
            a if strict or not np.nanmean(b) < np.nanmean(a) else b
        )  # left and right may be exchanged
        who.append(k)
    return np.array(rows), np.array(who)


def config_for(out):
    return Config.load(HERE.parent / 'configs/issia.yaml', OUT_DIR=str(out))
