import pytest

from football3d.config import Config
from football3d.pipeline import STAGES, source


def test_yaml_and_overrides(tmp_path):
    p = tmp_path / 'c.yaml'
    p.write_text('N_FRAMES: 50\nBALL_PX: [5, 9]\n')
    c = Config.load(p, START=7, OUT_DIR=None)
    assert (c.N_FRAMES, c.START, c.BALL_PX, c.OUT_DIR) == (50, 7, (5, 9), 'outputs')


def test_unknown_setting_is_an_error(tmp_path):
    p = tmp_path / 'c.yaml'
    p.write_text('N_FRAME: 50\n')
    with pytest.raises(ValueError):
        Config.load(p)


def test_every_stage_compiles():
    for s in STAGES:
        compile(source(s), s, 'exec')
