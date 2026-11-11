"""PyTorch reference reprojection (TEAM_PLAN.md Section 3, trick 2). PROVISIONAL.

Slow and simple on purpose. It is the test oracle for Track G's CUDA kernel, which must match it
within tolerance. Conventions are those of docs/INTERFACES.md v1: OpenCV camera, 4x4 world-to-camera
poses, depth along +Z (0 = sky), world space normals, images [C, H, W] in [0, 1].

Reverse (gather) reprojection, one evaluation per current pixel:
  current pixel + current depth -> world -> previous camera -> previous pixel (u', v')
  bilinear sample of the previous output and previous base colour at (u', v')
  tests: in bounds, depth consistent on all 4 bilinear taps, normal consistent, base colour consistent
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F

REASON = {"valid": 0, "out_of_bounds": 1, "disoccluded": 2, "normal": 3, "color": 4, "sky": 5}

# Default thresholds. PROVISIONAL: to be tuned on training trajectories only (PLAN.md rule 9).
TAU_D = 0.02  # relative depth error
TAU_N_DEG = 30.0  # normal angle
TAU_C = 0.08  # Euclidean base colour distance (linear, [0, 1])


@dataclass
class GBuffer:
    depth: torch.Tensor  # [H, W] float32, along +Z, 0 = sky
    normal: torch.Tensor  # [3, H, W] world space unit vectors
    basecolor: torch.Tensor  # [3, H, W] linear, [0, 1]
    roughness: torch.Tensor  # [1, H, W]
    metallic: torch.Tensor  # [1, H, W]
    mask: torch.Tensor  # [H, W] bool, covered pixels

    def to(self, device):
        return GBuffer(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})


@dataclass
class WarpResult:
    warped: torch.Tensor  # [3, H, W]
    valid: torch.Tensor  # [H, W] bool
    reason: torch.Tensor  # [H, W] uint8, see REASON
    motion: torch.Tensor  # [H, W] pixels
    depth_grad: torch.Tensor  # [H, W] local relative depth gradient
    spec_risk: torch.Tensor  # [H, W] (1 - roughness) * view angle change (radians)
    grid: torch.Tensor  # [H, W, 2] normalised sampling grid into the previous frame (for latent warps)


def _sample(img: torch.Tensor, grid: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
    return F.grid_sample(img[None], grid[None], mode=mode, padding_mode="border", align_corners=False)[0]


def camera_center(w2c: torch.Tensor) -> torch.Tensor:
    return -w2c[:3, :3].T @ w2c[:3, 3]


@torch.no_grad()
def reproject(prev_out, gb_prev: GBuffer, gb_cur: GBuffer, pose_prev, pose_cur, K,
              tau_d: float = TAU_D, tau_n_deg: float = TAU_N_DEG, tau_c: float = TAU_C) -> WarpResult:
    dev = gb_cur.depth.device
    H, W = gb_cur.depth.shape
    K = torch.as_tensor(K, dtype=torch.float64, device=dev)
    pose_prev = torch.as_tensor(pose_prev, dtype=torch.float64, device=dev)
    pose_cur = torch.as_tensor(pose_cur, dtype=torch.float64, device=dev)

    # Back project current pixels (float64 for the geometry, float32 for images).
    v, u = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float64),
                          torch.arange(W, device=dev, dtype=torch.float64), indexing="ij")
    z = gb_cur.depth.to(torch.float64)
    x_cam = torch.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z])  # [3, H, W]
    r_c, t_c = pose_cur[:3, :3], pose_cur[:3, 3]
    x_world = torch.einsum("ij,jhw->ihw", r_c.T, x_cam - t_c[:, None, None])
    r_p, t_p = pose_prev[:3, :3], pose_prev[:3, 3]
    x_prev = torch.einsum("ij,jhw->ihw", r_p, x_world) + t_p[:, None, None]
    z_prev = x_prev[2]
    safe_z = torch.where(z_prev > 1e-6, z_prev, torch.ones_like(z_prev))
    up = K[0, 0] * x_prev[0] / safe_z + K[0, 2]  # continuous pixel coordinate (pixel centres at i + 0.5)
    vp = K[1, 1] * x_prev[1] / safe_z + K[1, 2]

    grid = torch.stack([2.0 * up / W - 1.0, 2.0 * vp / H - 1.0], dim=-1).to(torch.float32)  # [H, W, 2]
    in_bounds = (z_prev > 1e-6) & (up >= 0) & (up < W) & (vp >= 0) & (vp < H)

    warped = _sample(prev_out.float(), grid)
    base_w = _sample(gb_prev.basecolor.float(), grid)

    # Depth test on every bilinear tap with non zero weight: all taps must lie on the same surface.
    cx, cy = up - 0.5, vp - 0.5
    x0, y0 = torch.floor(cx), torch.floor(cy)
    fx, fy = cx - x0, cy - y0
    depth_ok = torch.ones(H, W, dtype=torch.bool, device=dev)
    d_prev = gb_prev.depth.to(torch.float64)
    m_prev = gb_prev.mask
    for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi = (x0 + dx).clamp(0, W - 1).long()
        yi = (y0 + dy).clamp(0, H - 1).long()
        dt = d_prev[yi, xi]
        tap_ok = m_prev[yi, xi] & ((dt - z_prev).abs() <= tau_d * z_prev.abs())
        depth_ok &= tap_ok | (wt <= 1e-6)

    # Normal test with the nearest previous pixel.
    xn = up.floor().clamp(0, W - 1).long()
    yn = vp.floor().clamp(0, H - 1).long()
    n_prev = gb_prev.normal[:, yn, xn].float()
    cosang = (n_prev * gb_cur.normal.float()).sum(0)
    normal_ok = cosang >= math.cos(math.radians(tau_n_deg))

    color_ok = (base_w - gb_cur.basecolor.float()).norm(dim=0) <= tau_c

    sky = ~gb_cur.mask
    reason = torch.zeros(H, W, dtype=torch.uint8, device=dev)
    reason = torch.where(~color_ok, torch.full_like(reason, REASON["color"]), reason)
    reason = torch.where(~normal_ok, torch.full_like(reason, REASON["normal"]), reason)
    reason = torch.where(~depth_ok, torch.full_like(reason, REASON["disoccluded"]), reason)
    reason = torch.where(~in_bounds, torch.full_like(reason, REASON["out_of_bounds"]), reason)
    reason = torch.where(sky, torch.full_like(reason, REASON["sky"]), reason)
    valid = reason == REASON["valid"]

    motion = torch.sqrt((up - (u + 0.5)) ** 2 + (vp - (v + 0.5)) ** 2).float()

    # Local relative depth gradient: largest absolute difference to the 4 neighbours, over depth.
    zf = gb_cur.depth.float()
    pad = F.pad(zf[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    nb = torch.stack([pad[1:-1, :-2], pad[1:-1, 2:], pad[:-2, 1:-1], pad[2:, 1:-1]])
    depth_grad = torch.where(gb_cur.mask, (nb - zf).abs().amax(0) / zf.clamp(min=1e-6), torch.zeros_like(zf))

    # Specular risk: (1 - roughness) * angle between the directions from the point to the two cameras.
    c_cur, c_prev = camera_center(pose_cur), camera_center(pose_prev)
    v_cur = c_cur[:, None, None] - x_world
    v_prev = c_prev[:, None, None] - x_world
    cosv = (v_cur * v_prev).sum(0) / (v_cur.norm(dim=0) * v_prev.norm(dim=0)).clamp(min=1e-12)
    view_angle = torch.arccos(cosv.clamp(-1, 1)).float()
    spec_risk = torch.where(gb_cur.mask, (1 - gb_cur.roughness[0].float()) * view_angle, torch.zeros_like(view_angle))

    return WarpResult(warped=warped, valid=valid, reason=reason, motion=motion, depth_grad=depth_grad,
                      spec_risk=spec_risk, grid=grid)
