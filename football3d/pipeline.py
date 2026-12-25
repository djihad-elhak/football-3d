"""Runs the stages one after the other.

The stages started as cells of a notebook and share one namespace: each file in `stages/` reads the
variables of the earlier ones. This keeps the package and the Kaggle notebook identical, line by line.
The table below is therefore the best map of the code.
"""

from __future__ import annotations

import ast
import contextlib
import io
import sys
import time
from pathlib import Path

from .config import Config

HERE = Path(__file__).parent
ASSETS = HERE / 'assets'
DETECTION = ['download', 'clips', 'models', 'detect', 'teams', 'preview', 'detection_report']
RECONSTRUCTION = [
    'calibration',
    'matching',
    'camera_correction',
    'triangulation',
    'tracking',
    'free_joints',
    'ball',
    'body_model',
    'body_fit',
]
OUTPUT = ['statistics', 'match_report', 'render']
STAGES = DETECTION + RECONSTRUCTION + OUTPUT


class Tee(io.TextIOBase):
    """Writes to the screen and to the log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def source(stage: str) -> str:
    return (HERE / 'stages' / f'{stage}.py').read_text()


def base_namespace(config: Config | None = None) -> dict:
    """What the first stage finds: the settings, the assets, and the imports that all stages share."""
    import matplotlib

    matplotlib.use('Agg')
    import torch

    space = {
        '__name__': 'football3d',
        'ASSETS': ASSETS,
        'CUDA': torch.cuda.is_available(),
        'display': lambda *a: None,
    }
    exec(
        'import json, os, re, shutil, subprocess, sys, time\nimport cv2, torch\nimport numpy as np\nimport matplotlib.pyplot as plt\nfrom pathlib import Path',
        space,
    )
    space.update((config or Config()).namespace())
    return space


def run_stage(stage: str, space: dict) -> None:
    """Runs one stage inside the shared namespace; errors show the file and the line of the stage."""
    path = HERE / 'stages' / f'{stage}.py'
    exec(compile(source(stage), str(path), 'exec'), space)


def run(config: Config, stages: list[str] | None = None) -> dict:
    """Runs the pipeline and returns the namespace with all results."""
    out = Path(config.OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    space = base_namespace(config)
    with open(out / 'log.txt', 'a', buffering=1) as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
        for stage in stages or STAGES:
            t0 = time.time()
            print(f'\n== {stage}')
            run_stage(stage, space)
            print(f'-- {stage}: {time.time() - t0:.1f} s')
    return space


def functions(*stages: str, **constants) -> dict:
    """Only the functions, constants and imports of some stages, without running them. For tests and analysis."""
    space = base_namespace()
    space.update(constants)
    for stage in stages:
        body = []
        for node in ast.parse(source(stage)).body:
            simple = isinstance(node, ast.Assign) and isinstance(node.value, (ast.Constant, ast.Lambda))
            if isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom)) or simple:
                body.append(node)
        exec(compile(ast.Module(body, []), stage, 'exec'), space)
    space.update(constants)
    return space
