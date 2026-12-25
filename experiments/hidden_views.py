"""Paper, Table 2 and Figure 6: hide one camera of a person for five frames, reconstruct, and look into the hidden view.

python experiments/hidden_views.py outputs/issia --ablation ours --seed 0
"""

import argparse
import json

import numpy as np
from common import ABLATIONS, HANDS, LEGS, RESULTS, config_for, load_detections, reconstruct, view_error


def choose(tracks, cam, n_frames, seed):
    """Blocks of five frames; in one block out of three, one of the cameras of a person is hidden."""
    r, out = np.random.default_rng(100 + seed), []
    for k, t in enumerate(tracks):
        for b in range(0, n_frames, 5):
            if r.random() < 1 / 3:
                cs = [
                    c
                    for c in range(6)
                    if sum(cam[i] == c for f in range(b, b + 5) for i in t['ix'].get(f, []))
                ]
                if len(cs) < 2:
                    continue
                c = int(r.choice(cs))
                out += [
                    (k, f, int(i))
                    for f in range(b, b + 5)
                    if len(t['ix'].get(f, [])) > 1
                    for i in t['ix'][f]
                    if cam[i] == c
                ]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('detections', help='output folder of a finished run')
    p.add_argument('--ablation', default='ours', choices=['ours', *ABLATIONS])
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    cfg = config_for(RESULTS / 'work')

    # which person is seen where: from the full reconstruction, up to the tracks
    full = load_detections(a.detections, cfg)
    raw = {k: full['P'][k].copy() for k in ('kp', 'score')}
    reconstruct(
        full,
        stages=['calibration', 'matching', 'camera_correction', 'triangulation', 'tracking', 'free_joints'],
    )
    seen = (raw['score'] > 0.3) & ~np.isnan(raw['kp'][..., 0])
    seen[:, HANDS] = False
    ix = [t['ix'] for t in full['tracks']]
    hidden = choose(full['tracks'], full['P']['cam'], full['NF'], a.seed)

    space = load_detections(a.detections, cfg)
    reconstruct(space, a.ablation, hidden=[i for _, _, i in hidden])
    # the same person again: the track that holds the detection of the other camera
    own = {(f, i): k for k, t in enumerate(space['tracks']) for f, q in t['ix'].items() for i in q}
    views = []
    for k, f, i in hidden:
        j = [own[(f, z)] for z in ix[k][f] if z != i and (f, z) in own]
        if j:
            views.append((j[0], f, i))
    res = dict(ablation=a.ablation, seed=a.seed, views=len(views), missed=len(hidden) - len(views))
    kp = space['P']['kp']
    for name, x in (('body', space['RJ']), ('free', space['RJ_FREE'])):
        for strict in (False, True):
            e, _ = view_error(space, x, views, kp, seen, strict)
            res[name + '_strict' * strict] = dict(
                median=np.nanmedian(e),
                p90=np.nanpercentile(e, 90),
                leg_median=np.nanmedian(e[:, LEGS]),
                leg_p90=np.nanpercentile(e[:, LEGS], 90),
            )
    res = json.loads(json.dumps(res, default=float))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f'hidden_{a.ablation}_{a.seed}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
