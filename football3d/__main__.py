"""python -m football3d --config configs/issia.yaml"""

import argparse

from .config import Config
from .pipeline import STAGES, run


def main() -> None:
    p = argparse.ArgumentParser(prog='football3d', description=__doc__)
    p.add_argument('--config', help='YAML file with settings, see configs/')
    p.add_argument('--out', dest='OUT_DIR', help='output folder')
    p.add_argument('--start', dest='START', type=int, help='first frame')
    p.add_argument('--frames', dest='N_FRAMES', type=int, help='number of frames per camera')
    p.add_argument('--until', choices=STAGES, help='stop after this stage')
    a = vars(p.parse_args())
    until, path = a.pop('until'), a.pop('config')
    run(Config.load(path, **a), STAGES[: STAGES.index(until) + 1] if until else None)


if __name__ == '__main__':
    main()
