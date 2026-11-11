"""Exact-answer tests for the PyTorch reference reprojection (docs/INTERFACES.md v1, OpenCV camera).

Scenes are analytic: fronto-parallel planes whose base colour is a smooth function of world position,
so the G-buffer of any camera can be computed exactly and the warp has a known answer.
"""

import math

import pytest
import torch

from wpr.reproject.reproject import REASON, GBuffer, reproject

H = W = 64
F = 60.0


def K():
    return torch.tensor([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]], dtype=torch.float64)


def pose(tx=0.0, ty=0.0, yaw_deg=0.0):
    """World to camera. Camera at (tx, ty, 0), rotated by yaw about world -Y (OpenCV +Y is down)."""
    a = math.radians(yaw_deg)
    r = torch.tensor([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]], dtype=torch.float64)
    c = torch.tensor([tx, ty, 0.0], dtype=torch.float64)
    p = torch.eye(4, dtype=torch.float64)
    p[:3, :3] = r
    p[:3, 3] = -r @ c
    return p


def texture(x, y):
    """Smooth colour pattern on world (x, y). Low frequency so bilinear resampling is accurate."""
    return torch.stack([0.5 + 0.4 * torch.sin(1.3 * x), 0.5 + 0.4 * torch.cos(1.1 * y), 0.5 + 0.3 * torch.sin(0.7 * (x + y))])


def render_planes(w2c, planes):
    """planes: list of (z_world, x_min) - plane at world Z = z covering world x >= x_min, facing -Z.
    Returns a GBuffer for a pinhole camera (ray cast, nearest plane wins)."""
    k = K()
    v, u = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
    d_cam = torch.stack([(u + 0.5 - k[0, 2]) / k[0, 0], (v + 0.5 - k[1, 2]) / k[1, 1], torch.ones_like(u)])  # Z = 1
    r, t = w2c[:3, :3], w2c[:3, 3]
    origin = -r.T @ t
    d_world = torch.einsum("ij,jhw->ihw", r.T, d_cam)
    best = torch.full((H, W), float("inf"), dtype=torch.float64)
    hit_xy = torch.zeros(2, H, W, dtype=torch.float64)
    for z_plane, x_min in planes:
        s = (z_plane - origin[2]) / d_world[2]  # ray parameter; camera depth Z_cam = s since d_cam.z = 1
        x = origin[0] + s * d_world[0]
        y = origin[1] + s * d_world[1]
        ok = (s > 0) & (x >= x_min) & (s < best)
        best = torch.where(ok, s, best)
        hit_xy = torch.where(ok[None], torch.stack([x, y]), hit_xy)
    mask = torch.isfinite(best)
    depth = torch.where(mask, best, torch.zeros_like(best)).float()
    base = texture(hit_xy[0], hit_xy[1]).float() * mask
    normal = torch.zeros(3, H, W)
    normal[2] = -1.0
    normal = normal * mask
    return GBuffer(depth=depth, normal=normal, basecolor=base, roughness=torch.full((1, H, W), 0.5) * mask,
                   metallic=torch.zeros(1, H, W), mask=mask)


def psnr(a, b, m):
    mse = ((a - b) ** 2).mean(0)[m].mean()
    return float(10 * torch.log10(1.0 / mse))


def test_static_camera_is_all_valid_and_exact():
    p = pose()
    gb = render_planes(p, [(5.0, -1e9)])
    prev = torch.rand(3, H, W)
    res = reproject(prev, gb, gb, p, p, K())
    assert bool(res.valid.all())
    assert torch.allclose(res.warped, prev, atol=1e-5)
    assert float(res.motion.abs().max()) < 1e-4
    assert bool((res.reason == REASON["valid"]).all())


def test_translation_warp_matches_rendered_basecolor():
    p0, p1 = pose(), pose(tx=0.15)
    g0 = render_planes(p0, [(5.0, -1e9)])
    g1 = render_planes(p1, [(5.0, -1e9)])
    res = reproject(g0.basecolor, g0, g1, p0, p1, K(), tau_c=float("inf"))
    assert res.valid.float().mean() > 0.9
    assert psnr(res.warped, g1.basecolor, res.valid) > 35.0
    # Motion of a plane at Z = 5 under a 0.15 shift: F * 0.15 / 5 = 1.8 px everywhere.
    assert torch.allclose(res.motion[res.valid], torch.tensor(1.8), atol=1e-3)


def test_out_of_bounds_strip_width_for_a_turn():
    p0, p1 = pose(), pose(yaw_deg=10.0)
    g0 = render_planes(p0, [(5.0, -1e9)])
    g1 = render_planes(p1, [(5.0, -1e9)])
    res = reproject(g0.basecolor, g0, g1, p0, p1, K(), tau_c=float("inf"))
    oob = res.reason == REASON["out_of_bounds"]
    # Centre row only: away from it, rotated rays also leave the previous frame vertically.
    cols = oob[H // 2].nonzero().flatten()
    assert len(cols) > 0
    # Pure rotation: a column at angle phi from the axis maps to phi - 10 deg (or + 10). The strip of
    # current pixels whose ray falls outside the previous frustum is contiguous and touches one border.
    assert int(cols.min()) == 0 or int(cols.max()) == W - 1
    edge_angle = math.degrees(math.atan((W / 2) / F))  # half field of view
    expected = sum(1 for i in range(W) if abs(math.degrees(math.atan((i + 0.5 - W / 2) / F)) + (10.0 if cols.max() == W - 1 else -10.0)) > edge_angle)
    assert abs(len(cols) - expected) <= 1


def test_disocclusion_behind_an_edge_is_flagged():
    # Near plane covers x >= 0 at Z = 3; far plane everywhere at Z = 8. Moving right reveals far plane.
    planes = [(3.0, 0.0), (8.0, -1e9)]
    p0, p1 = pose(), pose(tx=-0.3)
    g0 = render_planes(p0, planes)
    g1 = render_planes(p1, planes)
    res = reproject(g0.basecolor, g0, g1, p0, p1, K(), tau_c=float("inf"))
    dis = res.reason == REASON["disoccluded"]
    assert int(dis.sum()) > 0
    # Every valid pixel really matches the rendered base colour.
    assert psnr(res.warped, g1.basecolor, res.valid) > 35.0


def test_sky_is_invalid():
    p = pose()
    gb = render_planes(p, [(5.0, 0.0)])  # left half sky
    res = reproject(torch.rand(3, H, W), gb, gb, p, p, K())
    assert bool((res.reason[~gb.mask] == REASON["sky"]).all())
    assert not bool(res.valid[~gb.mask].any())


@pytest.mark.gpu
def test_runs_on_gpu():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    p0, p1 = pose(), pose(tx=0.1)
    g0 = render_planes(p0, [(5.0, -1e9)]).to("cuda")
    g1 = render_planes(p1, [(5.0, -1e9)]).to("cuda")
    res = reproject(g0.basecolor, g0, g1, p0, p1, K())
    assert res.warped.is_cuda and res.valid.is_cuda
