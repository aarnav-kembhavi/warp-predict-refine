import pytest
import torch

from wpr.eval import metrics


def test_psnr_identical_is_inf_and_known_value():
    a = torch.rand(3, 16, 16)
    assert metrics.psnr(a, a) == float("inf")
    b = (a + 0.1).clamp(0, 1)
    c = a.clone()
    c[:] = 0.0
    d = c.clone()
    d[:] = 0.1
    assert abs(metrics.psnr(c, d) - 20.0) < 1e-4  # mse 0.01


def test_ssim_identical_is_one_and_drops_with_noise():
    a = torch.rand(3, 32, 32)
    assert abs(metrics.ssim(a, a) - 1.0) < 1e-5
    n = (a + 0.2 * torch.randn_like(a)).clamp(0, 1)
    assert metrics.ssim(a, n) < 0.9


def test_masked_psnr_uses_only_the_mask():
    a = torch.zeros(3, 8, 8)
    b = torch.zeros(3, 8, 8)
    b[:, :, 4:] = 1.0
    m = torch.zeros(8, 8, dtype=torch.bool)
    m[:, :4] = True
    assert metrics.psnr(a, b, m) == float("inf")
    assert abs(metrics.psnr(a, b, ~m) - 0.0) < 1e-6
