"""Projection, triangulation and lens distortion must be consistent with each other."""

import numpy as np
import pytest

from football3d.pipeline import functions


def camera(centre, target=(0, 0, 0), f=4000):
    z = np.array(target, float) - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    r = np.stack([x, np.cross(z, x), z])
    return np.array([[f, 0, 959.5], [0, f, 539.5], [0, 0, 1.0]]), r, -r @ np.array(centre, float)


@pytest.fixture(scope='module')
def geo():
    cams = [camera((0, -90, 21)), camera((0, 90, 21))]
    pm = np.stack([k @ np.c_[r, t] for k, r, t in cams])
    return functions('calibration', 'camera_correction', CAM=cams, PM=pm, K1=np.array([0.02, 0.015]))


def test_triangulation_inverts_projection(geo):
    x = np.random.default_rng(0).uniform([-15, -10, 0], [15, 10, 2], (19, 3))
    uv = np.stack([geo['project'](m, x) for m in geo['PM']])
    assert np.allclose(geo['triangulate']([0, 1], uv, np.ones((2, 19))), x, atol=1e-6)


def test_one_view_gives_no_point(geo):
    x = np.zeros((1, 3))
    uv = np.stack([geo['project'](m, x) for m in geo['PM']])
    assert np.isnan(geo['triangulate']([0, 1], uv, np.array([[1.0], [0.0]]))).all()


def test_ground_position(geo):
    x = np.array([[3.0, -2.0, 0.0]])
    assert np.allclose(geo['on_plane'](0, geo['project'](geo['PM'][0], x)), x[:, :2], atol=1e-6)


def test_distortion_round_trip(geo):
    u = np.random.default_rng(1).uniform([0, 0], [1920, 1080], (200, 2))
    assert np.abs(geo['undistort'](geo['distort'](u, 0), 0) - u).max() < 1.5  # pixels, first-order inverse
