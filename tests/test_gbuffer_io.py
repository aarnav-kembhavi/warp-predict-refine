"""Tests for the conversion from internal float buffers to FrameDiffuser input conventions."""

import numpy as np
import pytest
import torch

from wpr.raster import gbuffer_io as gio


def _frame(h=4, w=4):
    """A synthetic raw frame: everything hit, floor normals, mid grey."""
    return {
        "depth": torch.full((h, w), 3.0),
        "hit": torch.ones(h, w, dtype=torch.bool),
        "normal": torch.tensor([0.0, 1.0, 0.0]).expand(h, w, 3).clone(),  # glTF +Y = up
        "basecolor": torch.full((h, w, 3), 0.5),
        "roughness": torch.full((h, w), 0.25),
        "metallic": torch.full((h, w), 0.75),
        "w2c": torch.eye(4, dtype=torch.float64),
    }


def test_floor_normal_is_pure_blue_in_unreal_clip_convention():
    ch = gio.to_fd_channels(_frame(), gio.FDConvention())
    n = ch["normals"]
    assert n.shape == (3, 4, 4)
    assert torch.allclose(n[:, 0, 0], torch.tensor([0.0, 0.0, 1.0]))


def test_negative_normal_components_clip_to_black():
    f = _frame()
    f["normal"][...] = torch.tensor([-1.0, 0.0, 0.0])
    ch = gio.to_fd_channels(f, gio.FDConvention())
    assert torch.all(ch["normals"] == 0)


def test_half_remap_option():
    f = _frame()
    f["normal"][...] = torch.tensor([-1.0, 0.0, 0.0])
    ch = gio.to_fd_channels(f, gio.FDConvention(normal_remap="half"))
    assert torch.allclose(ch["normals"][:, 0, 0], torch.tensor([0.0, 0.5, 0.5]))


def test_camera_space_normals_use_the_pose():
    f = _frame()
    # Camera rotated to look straight down: world +Y (up) faces the camera, i.e. camera +Z.
    w2c = torch.eye(4, dtype=torch.float64)
    w2c[:3, :3] = torch.tensor([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]], dtype=torch.float64)
    f["w2c"] = w2c
    ch = gio.to_fd_channels(f, gio.FDConvention(normal_space="camera", normal_axes="gltf"))
    assert torch.allclose(ch["normals"][:, 0, 0], torch.tensor([0.0, 0.0, 1.0]))


def test_depth_linear_inverted_near_is_bright_sky_is_black():
    f = _frame()
    f["depth"][0, 0] = 0.0
    f["depth"][0, 1] = 15.0
    f["hit"][3, 3] = False
    f["depth"][3, 3] = 1e10
    ch = gio.to_fd_channels(f, gio.FDConvention(depth_mode="linear_inv", depth_far=30.0))
    d = ch["depth"][0]
    assert d[0, 0] == 1.0
    assert torch.isclose(d[0, 1], torch.tensor(0.5))
    assert d[3, 3] == 0.0


def test_depth_modes_are_monotone_decreasing():
    f = _frame(1, 5)
    # Inside (depth_d0, depth_far) = (2, 30) m, where no mode saturates.
    f["depth"][0] = torch.tensor([2.5, 4.0, 8.0, 20.0, 29.0])
    for mode in ("linear_inv", "reciprocal", "log_inv"):
        d = gio.to_fd_channels(f, gio.FDConvention(depth_mode=mode))["depth"][0, 0]
        assert torch.all(d[1:] < d[:-1]), mode
        assert d.min() >= 0 and d.max() <= 1


def test_sky_pixels_are_zero_in_every_channel():
    f = _frame()
    f["hit"][1, 2] = False
    ch = gio.to_fd_channels(f, gio.FDConvention())
    for name, t in ch.items():
        assert torch.all(t[:, 1, 2] == 0), name


def test_basecolor_srgb_encoding():
    ch = gio.to_fd_channels(_frame(), gio.FDConvention(srgb_basecolor=True))
    # Linear 0.5 -> sRGB 0.7354
    assert torch.allclose(ch["basecolor"], torch.full((3, 4, 4), 0.7354), atol=1e-3)
    ch = gio.to_fd_channels(_frame(), gio.FDConvention(srgb_basecolor=False))
    assert torch.allclose(ch["basecolor"], torch.full((3, 4, 4), 0.5))


def test_irradiance_matches_frame_diffuser_reference():
    """Same numbers as FrameDiffuser's compute_irradiance_map on 8 bit inputs."""
    rng = np.random.default_rng(0)
    final8 = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    albedo8 = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    albedo8[0, 0] = 0  # exercises the invalid-albedo branch

    # Reference, transcribed from third_party/FrameDiffuser/inference.py:95-135.
    ft = torch.from_numpy(final8).float() / 255.0
    at = torch.from_numpy(albedo8).float() / 255.0
    fg = 0.299 * ft[..., 0] + 0.587 * ft[..., 1] + 0.114 * ft[..., 2]
    ag = 0.299 * at[..., 0] + 0.587 * at[..., 1] + 0.114 * at[..., 2]
    valid = ag > 0.01
    irr = torch.ones_like(ag)
    irr[valid] = fg[valid] / (ag[valid] + 1e-6)
    irr[~valid] = 2.0
    ref = (torch.clamp(irr, 0, 2) / 2.0 * 255).numpy().astype(np.uint8).astype(np.float32) / 255.0

    ours = gio.irradiance(
        torch.from_numpy(final8).permute(2, 0, 1).float() / 255.0,
        torch.from_numpy(albedo8).permute(2, 0, 1).float() / 255.0,
        quantize=True,
    )
    assert ours.shape == (1, 8, 8)
    assert np.allclose(ours[0].numpy(), ref, atol=1e-6)


def test_assemble_gbuffer_layout_and_range():
    ch = gio.to_fd_channels(_frame(), gio.FDConvention())
    irr = torch.full((1, 4, 4), 0.5)
    g = gio.assemble_gbuffer(ch, irr)
    assert g.shape == (1, 10, 4, 4)
    assert g.min() >= -1 and g.max() <= 1
    # Channel order: BaseColor(3) Normals(3) Depth Roughness Metallic Irradiance, mapped x*2-1.
    assert torch.allclose(g[0, 7], torch.full((4, 4), 0.25 * 2 - 1))
    assert torch.allclose(g[0, 8], torch.full((4, 4), 0.75 * 2 - 1))
    assert torch.allclose(g[0, 9], torch.zeros(4, 4))


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        gio.to_fd_channels(_frame(), gio.FDConvention(depth_mode="nope"))
