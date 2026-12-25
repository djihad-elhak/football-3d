"""The skeleton must have human proportions, and scale and position must act as expected."""

import numpy as np
import torch

from football3d.pipeline import base_namespace, run_stage


def test_skeleton():
    space = base_namespace()
    run_stage('body_model', space)
    q = torch.zeros(1, space['ND'], dtype=torch.float64)
    one = torch.ones(1, dtype=torch.float64)
    x = space['kinematics'](q, one)[2][0].numpy()
    thigh, shin = np.linalg.norm(x[7] - x[8]), np.linalg.norm(x[8] - x[9])
    assert 0.36 < thigh < 0.50 and 0.36 < shin < 0.50
    assert np.allclose(x[7:9, 0], x[15:17, 0], atol=0.02)  # left and right are symmetric
    big = space['kinematics'](q, 1.1 * one)[2][0].numpy()
    assert np.isclose(np.linalg.norm(big[7] - big[8]), 1.1 * thigh)
    q[0, :3] = torch.tensor([3.0, -2.0, 1.0])
    assert np.allclose(space['kinematics'](q, one)[2][0].numpy(), x + [3, -2, 1])


def test_skin_follows_the_skeleton():
    space = base_namespace()
    run_stage('body_model', space)
    m = space['skin_matrices'](np.zeros(space['ND']), 1.0)
    assert m.shape == (len(space['SEG']), 3, 4)
    assert np.allclose([abs(np.linalg.det(a[:, :3])) for a in m], 1, atol=1e-4)
