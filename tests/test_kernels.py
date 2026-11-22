"""CUDA kernels vs PyTorch references. G-K1 (reproject), G-K2 (GTAA). Skipped without CUDA / nvcc."""
import pytest
import torch

pytest.importorskip("wpr.kernels.ops")
if not torch.cuda.is_available():
    pytest.skip("no CUDA", allow_module_level=True)

from test_reproject import H, W, K, pose, render_planes  # noqa: E402
from wpr.kernels import ops  # noqa: E402
from wpr.reproject.gtaa_ref import gtaa_ref, resolve_ref  # noqa: E402
from wpr.reproject.reproject import reproject  # noqa: E402

dev = "cuda"


def scene(tx=0.15, yaw=3.0, planes=((3.0, 0.0), (8.0, -1e9))):
    p0, p1 = pose(), pose(tx=tx, yaw_deg=yaw)
    return (p0, p1, render_planes(p0, list(planes)).to(dev), render_planes(p1, list(planes)).to(dev))


@pytest.mark.parametrize("tx,yaw", [(0.0, 0.0), (0.15, 0.0), (-0.3, 0.0), (0.1, 6.0), (0.0, 10.0)])
def test_reproject_matches_reference(tx, yaw):
    p0, p1, g0, g1 = scene(tx, yaw)
    prev = torch.rand(3, H, W, device=dev)
    ref = reproject(prev, g0, g1, p0, p1, K())
    warped, valid, reason, motion = ops.reproject_cuda(prev, g0, g1, p0, p1, K())
    assert float((warped - ref.warped).abs().max()) <= 1e-4
    assert float((valid == ref.valid).float().mean()) >= 0.999
    assert torch.equal(reason, ref.reason)
    assert float((motion - ref.motion).abs().max()) < 1e-3


@pytest.mark.parametrize("smem", [True, False])
@pytest.mark.parametrize("alpha", [0.1, 0.4])
def test_gtaa_matches_reference(smem, alpha):
    p0, p1, g0, g1 = scene(0.12, 2.0)
    cur, hist = torch.rand(3, H, W, device=dev), torch.rand(3, H, W, device=dev)
    ref, rvalid, _ = gtaa_ref(cur, hist, g0, g1, p0, p1, K(), alpha)
    out, valid, _ = ops.gtaa_cuda(cur, hist, g0, g1, p0, p1, K(), alpha, smem=smem)
    assert torch.equal(valid, rvalid)
    assert float((out - ref).abs().max()) <= 1e-3


def test_unfused_equals_fused():
    p0, p1, g0, g1 = scene(0.12, 2.0)
    cur, hist = torch.rand(3, H, W, device=dev), torch.rand(3, H, W, device=dev)
    a, _, _ = ops.gtaa_cuda(cur, hist, g0, g1, p0, p1, K(), 0.1)
    b, _, _ = ops.gtaa_unfused_cuda(cur, hist, g0, g1, p0, p1, K(), 0.1)
    assert float((a - b).abs().max()) <= 1e-6


def test_gtaa_rejected_pixels_take_current_frame():
    p0, p1, g0, g1 = scene(-0.3, 0.0)
    cur, hist = torch.rand(3, H, W, device=dev), torch.rand(3, H, W, device=dev)
    out, valid, _ = ops.gtaa_cuda(cur, hist, g0, g1, p0, p1, K(), 0.1)
    assert (~valid).any()
    assert torch.equal(out[:, ~valid], cur[:, ~valid])


def test_clamp_pulls_history_into_neighbourhood():
    p = pose()
    g = render_planes(p, [(5.0, -1e9)]).to(dev)
    cur = torch.full((3, H, W), 0.5, device=dev)
    hist = torch.ones(3, H, W, device=dev)  # far outside the (constant) neighbourhood box
    out, valid, _ = ops.gtaa_cuda(cur, hist, g, g, p, p, K(), 0.1)
    assert bool(valid.all())
    assert float((out - 0.5).abs().max()) < 1e-6  # clamped to the box, so the blend equals the current frame
