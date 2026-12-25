"""Paper, Table 1 and Figure 5a: reprojection error of the annotated ball outside the clip, for two sets of cameras.

Needs the states of `full_run.py` for the ablations `ours` and `published`.
"""

import pickle

import numpy as np
import pandas as pd
from common import RESULTS, config_for

from football3d.pipeline import functions


def views_of(row):
    return {
        c: np.array([row[f'x_cam{c+1}'], row[f'y_cam{c+1}']])
        for c in range(6)
        if row[f'x_cam{c+1}'] == row[f'x_cam{c+1}']
    }


def pair_errors(state, table, clip):
    """Rows of (camera, camera, error in pixels) for every pair of views of the same annotated ball."""
    geo = functions('calibration', 'camera_correction', CAM=state['CAM'], PM=state['PM'], K1=state['K1'])
    out = []
    for row in table.to_dict('records'):
        if clip[0] <= row['frame'] < clip[1]:
            continue
        uv = {c: geo['undistort'](u[None], c) for c, u in views_of(row).items()}
        for a in uv:
            for b in uv:
                if a < b:
                    x = geo['triangulate']([a, b], np.stack([uv[a], uv[b]]), np.ones((2, 1)))
                    e = np.mean([np.linalg.norm(geo['project'](state['PM'][c], x) - uv[c]) for c in (a, b)])
                    out.append((a + 1, b + 1, e))
    return pd.DataFrame(out, columns=['a', 'b', 'px'])


def main():
    cfg = config_for(RESULTS / 'work')
    table = pd.read_csv(f'{cfg.VIDEO_DIR}/ISSIA-3D.csv')
    clip = (cfg.START, cfg.START + cfg.N_FRAMES)
    for name in ('published', 'ours'):
        with open(RESULTS / f'state_{name}.pkl', 'rb') as f:
            e = pair_errors(pickle.load(f), table, clip)
        g = e.groupby(['a', 'b']).px.agg(n='size', median='median', p90=lambda v: np.percentile(v, 90))
        print(
            f'\n{name}: all {len(e)} pairs, median {e.px.median():.2f} px, 90th percentile {np.percentile(e.px, 90):.1f} px'
        )
        print(g[g.n > 20].round(2).to_string())


if __name__ == '__main__':
    main()
