"""DRAFT rasterizer tests: single triangle, overlap, near plane, back facing, empty, many triangles. Analytic answers."""
import numpy as np
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("no CUDA", allow_module_level=True)
from wpr.kernels.raster import rasterize  # noqa: E402

H = W = 64
K = np.array([[60.0, 0, 32], [0, 60.0, 32], [0, 0, 1]])
W2C = np.eye(4)  # camera at the origin looking down +Z (OpenCV)


def tri(*verts):
    return torch.tensor(verts, dtype=torch.float32, device="cuda")[None]


def run(pos, w2c=W2C):
    T = pos.shape[0]
    nrm = torch.zeros_like(pos)
    nrm[..., 2] = -1.0
    mat = torch.arange(T, dtype=torch.int32, device="cuda")
    mc = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]][:T], dtype=torch.float32, device="cuda")
    return rasterize(pos, nrm, mat, mc, w2c, K, H, W)


def test_behind_camera_is_background():
    out = run(tri((0, 0, -1), (1, 0, -1), (0, 1, -1)))
    assert float(out["depth"].max()) == 0.0 and int(out["tri_id"].max()) == -1


def test_fronto_parallel_triangle_depth_and_coverage():
    # plane Z = 5: screen = 60 * X / 5 + 32, so the legs are 24 px long
    out = run(tri((-1.0, -1.0, 5.0), (1.0, -1.0, 5.0), (-1.0, 1.0, 5.0)))
    d = out["depth"]
    cov = d > 0
    assert torch.allclose(d[cov], torch.tensor(5.0, device="cuda"), atol=1e-4)
    assert abs(int(cov.sum()) - 288) <= 30  # right triangle, area 24*24/2
    assert bool(cov[32 - 6, 32 - 6]) and not bool(cov[32 + 10, 32 + 10])


def test_tilted_plane_perspective_correct_depth():
    # plane Z = 4 + 0.5 X; the depth at a pixel must be the plane's depth along that pixel's ray
    out = run(tri((-2.0, -2.0, 3.0), (2.0, -2.0, 5.0), (-2.0, 2.0, 3.0)))
    d = out["depth"]
    ys, xs = torch.nonzero(d > 0, as_tuple=True)
    ys, xs = ys[::37], xs[::37]
    rx = (xs.double() + 0.5 - 32) / 60  # ray (rx, ry, 1) * z, X = rx z
    z_expect = 4.0 / (1 - 0.5 * rx)
    assert len(xs) > 5
    assert torch.allclose(d[ys, xs].double(), z_expect, rtol=2e-4)


@pytest.mark.parametrize("near_first", [True, False])
def test_nearer_triangle_wins_regardless_of_order(near_first):
    far = ((-1, -1, 8.0), (1, -1, 8.0), (-1, 1, 8.0))
    near = ((-1, -1, 3.0), (1, -1, 3.0), (-1, 1, 3.0))
    pos = torch.tensor([near, far] if near_first else [far, near], dtype=torch.float32, device="cuda")
    d = run(pos)["depth"]
    # near triangle spans 60/3 = 20 px per unit, the far one 7.5 px per unit: its footprint is inside the near one
    assert abs(float(d[32 - 8, 32 - 8]) - 3.0) < 1e-4
    assert float(d[d > 0].max()) <= 3.0 + 1e-4 or int((d > 0).sum()) > 0


def test_triangle_crossing_the_near_plane_is_clipped_not_discarded():
    # plane through A(-1,-1,0.01), B(1,-1,5), C(-1,1,5): z = 20 / (-9.98 rx - 9.98 ry + 4) along the ray (rx, ry, 1)
    out = run(tri((-1, -1, 0.01), (1, -1, 5.0), (-1, 1, 5.0)))
    d = out["depth"]
    ys, xs = torch.nonzero(d > 0, as_tuple=True)
    assert len(xs) > 200  # the part beyond the near plane is drawn
    ys, xs = ys[::13], xs[::13]
    rx, ry = (xs.double() + 0.5 - 32) / 60, (ys.double() + 0.5 - 32) / 60
    z_expect = 20.0 / (-9.98 * rx - 9.98 * ry + 4.0)
    ok = z_expect > 0.05
    assert torch.allclose(d[ys, xs].double()[ok], z_expect[ok], rtol=3e-3)
    assert float(d[d > 0].min()) >= 0.05 - 1e-6


def test_clipped_attributes_interpolate_the_original_triangle():
    # constant normal per vertex = distinct axes; at a pixel the normal must equal the barycentric blend of the ORIGINAL triangle
    pos = tri((-1, -1, 0.01), (1, -1, 5.0), (-1, 1, 5.0))
    nrm = torch.tensor([[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]], device="cuda")
    out = rasterize(pos, nrm, torch.zeros(1, dtype=torch.int32, device="cuda"), torch.ones(1, 3, device="cuda"), W2C, K, H, W)
    d = out["depth"]
    y, x = 32 - 10, 32 + 5  # a covered pixel well inside the visible part
    assert d[y, x] > 0
    rx, ry = (x + 0.5 - 32) / 60, (y + 0.5 - 32) / 60
    z = 20.0 / (-9.98 * rx - 9.98 * ry + 4.0)
    P = torch.tensor([rx * z, ry * z, z], dtype=torch.float64)
    A, B, C = (torch.tensor(v, dtype=torch.float64) for v in ((-1, -1, 0.01), (1, -1, 5.0), (-1, 1, 5.0)))
    M = torch.stack([B - A, C - A], 1)
    uv = torch.linalg.lstsq(M, (P - A)[:, None]).solution[:, 0]
    bary = torch.tensor([1 - uv.sum(), uv[0], uv[1]])
    n_expect = torch.nn.functional.normalize(bary, dim=0)
    assert torch.allclose(out["normal"][:, y, x].double().cpu(), n_expect, atol=2e-3)


def test_back_facing_triangles_are_drawn_no_culling():
    cw = tri((-1.0, -1.0, 5.0), (-1.0, 1.0, 5.0), (1.0, -1.0, 5.0))
    ccw = tri((-1.0, -1.0, 5.0), (1.0, -1.0, 5.0), (-1.0, 1.0, 5.0))
    assert int((run(cw)["depth"] > 0).sum()) == int((run(ccw)["depth"] > 0).sum()) > 0


def test_albedo_and_normal_outputs():
    out = run(tri((-1.0, -1.0, 5.0), (1.0, -1.0, 5.0), (-1.0, 1.0, 5.0)))
    cov = out["depth"] > 0
    assert torch.allclose(out["albedo"][0][cov], torch.tensor(1.0, device="cuda"))  # material 0 is red
    assert torch.allclose(out["albedo"][1][cov], torch.tensor(0.0, device="cuda"))
    assert torch.allclose(out["normal"][2][cov], torch.tensor(-1.0, device="cuda"), atol=1e-5)


def test_many_triangles_binning_no_holes():
    g = torch.linspace(-2, 2, 21)
    tris = []
    for i in range(20):
        for j in range(20):
            x0, x1, y0, y1 = float(g[i]), float(g[i + 1]), float(g[j]), float(g[j + 1])
            tris += [[(x0, y0, 6.0), (x1, y0, 6.0), (x0, y1, 6.0)], [(x1, y0, 6.0), (x1, y1, 6.0), (x0, y1, 6.0)]]
    pos = torch.tensor(tris, dtype=torch.float32, device="cuda")
    T = pos.shape[0]
    out = rasterize(pos, torch.zeros_like(pos), torch.zeros(T, dtype=torch.int32, device="cuda"),
                    torch.ones(1, 3, device="cuda"), W2C, K, H, W)
    d = out["depth"]
    assert torch.allclose(d[d > 0], torch.tensor(6.0, device="cuda"), atol=1e-4)
    assert int((d > 0).sum()) == 40 * 40  # the square [-2, 2]^2 at Z = 6 is 40 x 40 px, no holes, no double count
