import math

import torch

from wpr.eval import references as ref


def test_blur_preserves_mean_and_smooths():
    torch.manual_seed(0)
    x = torch.rand(1, 3, 64, 64)
    b = ref.gaussian_blur(x, 2.0)
    assert b.shape == x.shape
    assert abs(float(b.mean() - x.mean())) < 1e-2
    assert float(b.std()) < 0.5 * float(x.std())


def test_camera_motion():
    p0 = torch.eye(4, dtype=torch.float64)
    p1 = torch.eye(4, dtype=torch.float64)
    a = math.radians(3.0)
    p1[:3, :3] = torch.tensor([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    tr, rot = ref.camera_motion(p0, p1)
    assert tr < 1e-9 and abs(rot - 3.0) < 1e-6
    p2 = torch.eye(4, dtype=torch.float64)
    p2[2, 3] = -0.5
    tr, rot = ref.camera_motion(p0, p2)
    assert abs(tr - 0.5) < 1e-9 and rot < 1e-6


def test_oracle_k():
    row = {"seed_floor": 0.1, "step_k1": 0.5, "step_k2": 0.12, "step_k3": 0.08, "step_k4": 0.04}
    ks = (1, 2, 3, 4)
    assert ref.oracle_k(row, 1.0, ks) == 3
    assert ref.oracle_k(row, 0.5, ks) == 4
    assert ref.oracle_k(row, 2.0, ks) == 2
    assert ref.oracle_k(row, 0.1, ks) == 10


def test_bootstrap_ci_contains_rho():
    import numpy as np

    rng = np.random.default_rng(0)
    x = rng.normal(size=150)
    y = x + rng.normal(size=150)
    rho = ref.spearman(x, y)
    lo, hi = ref.block_bootstrap_ci(x, y, n_boot=300)
    assert lo < rho < hi and rho > 0.4
