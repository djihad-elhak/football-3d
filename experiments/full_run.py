"""Paper, Sections 4.4 and 4.5: one reconstruction without hidden views; prints the summary and saves the state.

python experiments/full_run.py outputs/issia --ablation nocontact
"""

import argparse
import json
import pickle

import numpy as np
from common import ABLATIONS, RESULTS, config_for, load_detections, reconstruct

KEEP = 'RJ RJ_FREE BALL BVEL FLIGHT TOUCH BOUNCE ANG SIZE PLANT SOLE CAM PM K1 HL HW TEAM'.split()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('detections', help='output folder of a finished run')
    p.add_argument('--ablation', default='ours', choices=['ours', *ABLATIONS])
    a = p.parse_args()
    space = load_detections(a.detections, config_for(RESULTS / 'work'))
    log = reconstruct(space, a.ablation)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f'state_{a.ablation}.pkl', 'wb') as f:
        pickle.dump({k: space[k] for k in KEEP}, f)
    print(log)
    print(
        json.dumps(
            dict(
                tracks=space['NT'],
                people_per_frame=float(space['ON'].sum() / space['NF']),
                joint_reprojection_px=float(np.nanmedian(space['ERR'])),
                touches=[(round(t, 3), k + 1) for t, k, _ in space['TOUCH']],
                bounces=len(space['BOUNCE']),
                ball_error_m=space['metrics'].get('ball_3d_error_m'),
            ),
            indent=1,
        )
    )


if __name__ == '__main__':
    main()
