"""Paper, Figure 5b: correct the cameras on the first half of the clip and measure the second half.

python experiments/calibration_split.py outputs/issia      (needs the videos, for the painted lines)
"""

import argparse

import numpy as np
from common import RESULTS, config_for, load_detections

from football3d.pipeline import run_stage, source


def ground_position(space, cams, c, uv, height=0.12):
    k, r, t = cams[c]
    centre, ray = -r.T @ t, np.linalg.inv(k) @ np.r_[uv, 1] @ r
    return (centre + ray * ((height - centre[2]) / ray[2]))[:2]


def measure(space, cams, k1, pairs):
    """Per pair of cameras: reprojection error of neck and pelvis (px), offset along the pitch (m)."""
    pm, out = np.stack([k @ np.c_[r, t] for k, r, t in cams]), {}
    p = space['P']
    for i, j in pairs:
        i, j = sorted((i, j), key=lambda z: p['cam'][z])
        cs = [int(p['cam'][i]), int(p['cam'][j])]
        uv = np.stack([space['undistort'](p['kp_img'][z], c, cams, k1) for z, c in zip((i, j), cs)])
        x = space['triangulate'](cs, uv, np.ones((2, 19)), pm)
        px = np.mean([np.linalg.norm(space['project'](pm[c], x[[1, 2]]) - u[[1, 2]], axis=1) for c, u in zip(cs, uv)])
        a, b = [ground_position(space, cams, c, u[[9, 17]].mean(0)) for c, u in zip(cs, uv)]
        out.setdefault((cs[0] + 1, cs[1] + 1), []).append((px, a[0] - b[0]))
    return {k: np.array(v) for k, v in out.items()}


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('detections', help='output folder of a finished run')
    cfg = config_for(RESULTS / 'work')
    space = load_detections(a.parse_args().detections, cfg)
    for stage in ('download', 'clips', 'calibration', 'matching'):
        run_stage(stage, space)
    detect = source('detect')  # only the function that computes the empty pitch
    exec(detect[detect.index('BG = {}') : detect.index('def moving_balls')], space)
    correction = source('camera_correction')
    exec(correction[: correction.index('# focal lengths, image centre')], space)  # up to the solver, without the stored solution
    g, p, half = space['G'], space['P'], cfg.START + cfg.N_FRAMES // 2
    first_guess = np.array([1.8, 1.8, 0, 0, -1.55, -1.55])  # only to find the same player in neighbouring cameras
    space['G'] = g + np.c_[first_guess[p['cam']], np.zeros(len(g))]
    train = space['balanced'](space['pairs'](range(cfg.START, half)), 260)
    test = space['pairs'](range(half, cfg.START + cfg.N_FRAMES, 2))
    lines = [space['line_map'](z) for z in space['line_images']()]
    (cams, k1, hl, hw), before, after = space['adjust'](space['CAM'], lines, train)
    print(f'{len(train)} training pairs, {len(test)} test pairs, pitch {2*hl:.1f} x {2*hw:.1f} m')
    print(f'training: lines {before[0]:.2f} -> {after[0]:.2f} px, players {before[1]:.2f} -> {after[1]:.2f} px')
    for name, c, k in (('published', space['CAM'], np.zeros(6)), ('first half', cams, k1)):
        r = measure(space, c, k, test)
        print(f'{name}: median {np.median(np.concatenate(list(r.values()))[:, 0]):.2f} px')
        for q in ((1, 3), (2, 4), (3, 5), (4, 6)):
            if q in r:
                print(f'   cameras {q}: n = {len(r[q])}, offset along the pitch {np.median(r[q][:, 1]):+.2f} m')


if __name__ == '__main__':
    main()
