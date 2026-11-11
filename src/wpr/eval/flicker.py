"""Temporal stability metrics. PROVISIONAL.

flicker_l1: mean absolute difference between the current output and the previous output warped into
the current view by the geometry (reference reprojection), over geometrically valid pixels. A
perfectly stable, view consistent result scores near 0 (up to view dependent shading). It needs no
ground truth.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def flicker_l1(out: torch.Tensor, prev_out_warped: torch.Tensor, valid: torch.Tensor) -> float:
    """out, prev_out_warped: (1, 3, H, W) or (3, H, W) in [0, 1]; valid: [H, W] bool."""
    a = out.reshape(3, *valid.shape).float()
    b = prev_out_warped.reshape(3, *valid.shape).float()
    if not valid.any():
        return float("nan")
    return float((a - b).abs().mean(0)[valid].mean())
