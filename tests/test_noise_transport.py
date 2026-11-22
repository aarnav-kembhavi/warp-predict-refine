import torch

from wpr.diffusion import noise_transport as nt


def test_latent_noise_is_standard_gaussian():
    ids = nt.fresh_ids(512, 512, 0, "cpu")
    e = nt.latent_noise(ids)
    assert e.shape == (1, 4, 64, 64)
    assert abs(float(e.mean())) < 0.03
    assert abs(float(e.std()) - 1.0) < 0.03
    # neighbouring latent pixels are uncorrelated
    c = float((e[..., :-1] * e[..., 1:]).mean())
    assert abs(c) < 0.03


def test_unit_variance_with_duplicated_ids():
    # every ID repeated over a 4x4 patch: 4 distinct IDs per 8x8 block
    small = nt.fresh_ids(128, 128, 1, "cpu")
    ids = small.repeat_interleave(4, 0).repeat_interleave(4, 1)
    e = nt.latent_noise(ids)
    assert abs(float(e.std()) - 1.0) < 0.03


def test_deterministic_and_frame_dependent():
    a = nt.latent_noise(nt.fresh_ids(256, 256, 3, "cpu"))
    b = nt.latent_noise(nt.fresh_ids(256, 256, 3, "cpu"))
    c = nt.latent_noise(nt.fresh_ids(256, 256, 4, "cpu"))
    assert torch.equal(a, b)
    assert float((a * c).mean().abs()) < 0.1


def test_identity_warp_keeps_noise_and_invalid_gets_fresh():
    H = W = 64
    ids = nt.fresh_ids(H, W, 0, "cpu")
    v, u = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    grid = torch.stack([2 * (u + 0.5) / W - 1, 2 * (v + 0.5) / H - 1], -1).float()
    valid = torch.ones(H, W, dtype=torch.bool)
    assert torch.equal(nt.warp_ids(ids, grid, valid, 1), ids)
    valid[:, :32] = False
    w = nt.warp_ids(ids, grid, valid, 1)
    assert torch.equal(w[:, 32:], ids[:, 32:])
    assert not torch.equal(w[:, :32], ids[:, :32])


def test_world_ids_follow_the_surface():
    # fronto-parallel plane at z = 2, camera shifts by exactly 8 pixels' worth along x
    H = W = 64
    fx = 64.0
    K = torch.tensor([[fx, 0, 32.0], [0, fx, 32.0], [0, 0, 1]], dtype=torch.float64)
    depth = torch.full((H, W), 2.0)
    mask = torch.ones(H, W, dtype=torch.bool)
    p0 = torch.eye(4, dtype=torch.float64)
    p1 = torch.eye(4, dtype=torch.float64)
    p1[0, 3] = -8 * 2.0 / fx  # camera moves +x, so content moves 8 px to the left
    a = nt.world_ids(depth, p0, K, mask)
    b = nt.world_ids(depth, p1, K, mask)
    assert float((a[:, 8:] == b[:, :-8]).float().mean()) > 0.95
