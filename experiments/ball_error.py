"""Paper, Table 4: error of the ball path against the triangulated annotations, near events and elsewhere.

Needs the state of `full_run.py` for the ablation `ours`.
"""

import pickle

import numpy as np
import pandas as pd
from calibration_ball import views_of
from common import RESULTS, config_for

from football3d.pipeline import functions


def annotated_ball(state, table, start, n, limit=25):
    """Triangulated annotations; frames whose two annotations contradict each other are dropped."""
    geo = functions('calibration', 'camera_correction', CAM=state['CAM'], PM=state['PM'], K1=state['K1'])
    out = np.full((n, 3), np.nan)
    for row in table.to_dict('records'):
        f, uv = int(row['frame']) - start, views_of(row)
        if 0 <= f < n and len(uv) > 1:
            cs = list(uv)
            z = np.stack([geo['undistort'](uv[c][None], c) for c in cs])
            x = geo['triangulate'](cs, z, np.ones((len(cs), 1)))
            if max(np.linalg.norm(geo['project'](state['PM'][c], x) - u) for c, u in zip(cs, z)) < limit:
                out[f] = x[0]
    return out


def main():
    cfg = config_for(RESULTS / 'work')
    with open(RESULTS / 'state_ours.pkl', 'rb') as f:
        state = pickle.load(f)
    truth = annotated_ball(state, pd.read_csv(f'{cfg.VIDEO_DIR}/ISSIA-3D.csv'), cfg.START, cfg.N_FRAMES)
    e = 100 * np.linalg.norm(state['BALL'] - truth, axis=1)
    events = 25 * np.array([t for t, _, _ in state['TOUCH']] + list(state['BOUNCE']))
    near = np.array([np.abs(events - f).min() <= 3 for f in range(len(e))])
    ok = ~np.isnan(e)
    for name, m in (('all frames', ok), ('within 3 frames of an event', ok & near)):
        print(
            f'{name:28s} n = {m.sum():3d}   median {np.median(e[m]):5.1f} cm   90th percentile {np.percentile(e[m], 90):5.1f} cm'
        )


if __name__ == '__main__':
    main()
