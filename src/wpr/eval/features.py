"""Frame-level geometry features used by Track E controllers."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from ..reproject.reproject import REASON, WarpResult, camera_center

FEATURE_NAMES = (
    "frac_valid",
    "frac_disoccluded",
    "frac_out_of_bounds",
    "motion_mean",
    "motion_p95",
    "depth_edge_density",
    "spec_risk_mean_valid",
    "camera_translation",
    "camera_rotation",
    "frames_since_refresh",
    "previous_steps",
    "runtime_residual",
)


def _mean(values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is not None:
        values = values[mask]
    return values.float().mean() if values.numel() else values.new_tensor(0.0)


def _p95(values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is not None:
        values = values[mask]
    return torch.quantile(values.float(), 0.95) if values.numel() else values.new_tensor(0.0)


def _rotation_angle(previous_pose: torch.Tensor, current_pose: torch.Tensor) -> torch.Tensor:
    r_prev = previous_pose[:3, :3].to(torch.float64)
    r_cur = current_pose[:3, :3].to(torch.float64)
    relative = r_cur @ r_prev.T
    cosine = ((torch.trace(relative) - 1.0) / 2.0).clamp(-1.0, 1.0)
    return torch.arccos(cosine).float()


def frame_features(
    warp: WarpResult,
    previous_pose: torch.Tensor,
    current_pose: torch.Tensor,
    state: Mapping[str, float] | None = None,
) -> torch.Tensor:
    """Return the frozen feature vector described in ``docs/INTERFACES.md``.

    The output order is ``FEATURE_NAMES`` and is always finite. Empty valid or
    covered masks contribute zero to their corresponding aggregate.
    """
    state = state or {}
    reason = warp.reason
    covered = reason != REASON["sky"]
    valid = warp.valid
    non_sky = covered
    return torch.stack((
        valid.float().mean(),
        (reason == REASON["disoccluded"]).float().mean(),
        (reason == REASON["out_of_bounds"]).float().mean(),
        _mean(warp.motion, non_sky),
        _p95(warp.motion, non_sky),
        (warp.depth_grad > 0.05).float().mean(),
        _mean(warp.spec_risk, valid),
        (camera_center(current_pose) - camera_center(previous_pose)).norm().float(),
        _rotation_angle(previous_pose, current_pose),
        warp.motion.new_tensor(float(state.get("frames_since_refresh", 0.0))),
        warp.motion.new_tensor(float(state.get("previous_steps", 10.0))),
        warp.motion.new_tensor(float(state.get("runtime_residual", 0.0))),
    )).float()
