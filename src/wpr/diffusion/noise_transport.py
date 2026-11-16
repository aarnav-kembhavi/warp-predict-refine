"""Geometry transported initial noise. EXPLORATORY (branch exp/noise-transport).

The baseline draws independent noise for every frame, so it regenerates fine detail every frame
(Track E diagnosis, 2026-11). Here the initial latent noise is tied to the scene geometry instead, so
that the same surface point sees (nearly) the same noise in consecutive frames.

Everything goes through an integer ID field at pixel resolution, ids [H, W] int64. Each ID stands for
one independent standard Gaussian vector (4 channels), obtained by hashing. The latent noise of an
8x8 block is

    eps = sum_p g(id_p) / sqrt(sum_p count_p)

where count_p is how many pixels of the block share id_p. With distinct IDs i.i.d. N(0, 1), eps is
exactly N(0, 1) per latent pixel whatever the duplication pattern (the denominator is
sqrt(sum_v c_v^2)). Blocks that share IDs across a block border are correlated; this is small when IDs
are about one pixel in size.

Policies for the ID field:
  iid       fresh IDs every frame (equivalent in distribution to the baseline).
  fixed     the same screen space IDs every frame.
  warp      IDs of the previous frame gathered (nearest) along the exact reprojection; fresh IDs where
            the reprojection is invalid.
  world     IDs = hash of the quantised world position, voxel size = one pixel footprint rounded to a
            power of two. No history, random access, revisits get the same noise.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_M1 = -7046029254386353131  # 0x9E3779B97F4A7C15 as int64
_M2 = -4658895280553007687  # 0xBF58476D1CE4E5B9
_M3 = -7723592293110705685  # 0x94D049BB133111EB


def _mix(x: torch.Tensor) -> torch.Tensor:
    """splitmix64 finaliser on int64 tensors (wrapping arithmetic, logical shifts emulated)."""
    def lsr(v, s):
        return (v >> s) & ((1 << (64 - s)) - 1)
    x = x + _M1
    x = (x ^ lsr(x, 30)) * _M2
    x = (x ^ lsr(x, 27)) * _M3
    return x ^ lsr(x, 31)


def gaussian_of_ids(ids: torch.Tensor, channels: int = 4, seed: int = 0) -> torch.Tensor:
    """ids [...] int64 -> [channels, ...] float32 standard Gaussians (Box-Muller on hashed uniforms)."""
    out = []
    for c in range(channels):
        h1 = _mix(ids * 8 + 2 * c + seed * 1_000_003)
        h2 = _mix(h1 + 0x632BE5AB)
        u1 = ((h1 >> 11) & ((1 << 53) - 1)).double() / float(1 << 53)
        u2 = ((h2 >> 11) & ((1 << 53) - 1)).double() / float(1 << 53)
        out.append((torch.sqrt(-2.0 * torch.log(u1.clamp(min=1e-300))) * torch.cos(2 * math.pi * u2)).float())
    return torch.stack(out)


def latent_noise(ids: torch.Tensor, factor: int = 8, seed: int = 0) -> torch.Tensor:
    """ids [H, W] int64 -> (1, 4, H/f, W/f) float32, exactly unit variance per latent pixel."""
    H, W = ids.shape
    g = gaussian_of_ids(ids, seed=seed)  # [4, H, W]
    num = F.avg_pool2d(g[None], factor)[0] * (factor * factor)  # sum over the block
    blocks = ids.reshape(H // factor, factor, W // factor, factor).permute(0, 2, 1, 3).reshape(-1, factor * factor)
    counts = (blocks[:, :, None] == blocks[:, None, :]).sum(-1).float()  # [B, f*f] count of own ID
    den = counts.sum(-1).sqrt().reshape(H // factor, W // factor)
    return (num / den)[None]


def fresh_ids(H: int, W: int, frame: int, device) -> torch.Tensor:
    base = torch.arange(H * W, device=device, dtype=torch.int64).reshape(H, W)
    return _mix(base + (frame + 1) * 1_000_000_007)


def warp_ids(prev_ids: torch.Tensor, grid: torch.Tensor, valid: torch.Tensor, frame: int) -> torch.Tensor:
    """Nearest gather of the previous IDs along the reprojection grid ([H, W, 2], normalised)."""
    H, W = prev_ids.shape
    x = ((grid[..., 0] + 1) * 0.5 * W).floor().clamp(0, W - 1).long()
    y = ((grid[..., 1] + 1) * 0.5 * H).floor().clamp(0, H - 1).long()
    return torch.where(valid, prev_ids[y, x], fresh_ids(H, W, frame, prev_ids.device))


def world_ids(depth: torch.Tensor, pose_w2c: torch.Tensor, K: torch.Tensor, mask: torch.Tensor,
              scale: float = 1.0) -> torch.Tensor:
    """IDs from the world position of each pixel, quantised to a voxel of about `scale` pixel
    footprints (rounded down to a power of two per pixel). Sky pixels get screen space IDs."""
    dev = depth.device
    H, W = depth.shape
    K = K.to(dev, torch.float64)
    P = pose_w2c.to(dev, torch.float64)
    v, u = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float64),
                          torch.arange(W, device=dev, dtype=torch.float64), indexing="ij")
    z = depth.double()
    xc = torch.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z])
    xw = torch.einsum("ij,jhw->ihw", P[:3, :3].T, xc - P[:3, 3][:, None, None])
    foot = (z / K[0, 0] * scale).clamp(min=1e-9)
    lod = torch.floor(torch.log2(foot))
    q = torch.floor(xw / torch.pow(2.0, lod)[None]).long()
    ids = _mix(_mix(_mix(q[0]) + q[1]) + q[2]) + lod.long() * 0x1F123BB5
    ids = _mix(ids)
    screen = torch.arange(H * W, device=dev, dtype=torch.int64).reshape(H, W) + 0x5C2EE7
    return torch.where(mask, ids, _mix(screen))
