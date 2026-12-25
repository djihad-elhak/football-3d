"""The ball model must find a kick between two frames and must not invent events."""

import numpy as np
import pytest

from football3d.pipeline import functions

FPS = 25.0
G = 9.81


@pytest.fixture(scope='module')
def ball():
    return functions('ball', FPS=FPS)


def rolling_then_kick(t, kick=1.013):
    """Rolls towards +x, is kicked at t = kick (between two frames), then flies."""
    before = np.c_[-4 + 3 * t, 0 * t, 0 * t + 0.11]
    s = np.maximum(t - kick, 0)
    after = np.c_[-4 + 3 * kick + 14 * s, 5 * s, 0.11 + 7 * s - G / 2 * s**2]
    return np.where((t < kick)[:, None], before, after)


def test_finds_one_kick(ball):
    r = np.arange(0, 45)
    y = rolling_then_kick(r / FPS) + np.random.default_rng(0).normal(0, 0.02, (45, 3))
    events, kinds = ball['ball_events'](r, y, np.ones(45))
    assert len(events) == 3
    assert abs(r[events[1]] / FPS - 1.013) < 0.05
    assert kinds == [0, 1]  # rolling, then flying


def test_free_flight_has_no_event(ball):
    r = np.arange(0, 40)
    t = r / FPS
    y = np.c_[10 * t, 2 * t, 0.3 + 7.5 * t - G / 2 * t**2] + np.random.default_rng(1).normal(0, 0.03, (40, 3))
    events, _ = ball['ball_events'](r, y, np.ones(40))
    assert list(events) == [0, 39]


def test_path_is_continuous_and_reaches_its_events(ball):
    n = np.array([[0.0, 0, 0, 0.11], [0.8, 8, 1, 0.11], [1.5, 9, 1, 0.11]])
    c = np.array([[0.2, 0, G / 2, 0, 0, 0.1], [0, 0, G / 2, 0, 0, 0]])
    for i in range(3):
        for eps in (-1e-6, 1e-6):
            t = np.clip(n[i, 0] + eps, 0, 1.5)
            assert np.allclose(ball['ball_path'](n, c, np.array([t]))[0][0], n[i, 1:], atol=1e-3)


def test_velocity_is_the_derivative(ball):
    n = np.array([[0.0, 0, 0, 0.11], [1.2, 9, 3, 1.4]])
    c = np.array([[0.3, -0.2, G / 2, 0.1, 0.2, -0.3]])
    t = np.linspace(0.1, 1.1, 21)
    h = 1e-5
    p1, _ = ball['ball_path'](n, c, t + h)
    p0, _ = ball['ball_path'](n, c, t - h)
    assert np.allclose((p1 - p0) / (2 * h), ball['ball_path'](n, c, t)[1], atol=1e-4)
