"""PyTorch reference for GTAA (geometry-aware temporal accumulation). The oracle for kernels/gtaa.cu (G-K2).

1. reproject the history with the exact depth and camera motion (reference reprojection)
2. reject history where validity = 0 (alpha = 1 there)
3. clamp the warped history to the 3x3 neighbourhood min/max of the CURRENT frame in YCoCg
4. exponential blend out = alpha * cur + (1 - alpha) * clamped_history   (alpha default 0.1)
Image values in [0, 1], [3, H, W]; the neighbourhood uses replicate padding at the frame border.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from wpr.reproject.reproject import reproject


def to_ycocg(x: torch.Tensor) -> torch.Tensor:
    r, g, b = x[0], x[1], x[2]
    return torch.stack([0.25 * r + 0.5 * g + 0.25 * b, 0.5 * r - 0.5 * b, -0.25 * r + 0.5 * g - 0.25 * b])


def from_ycocg(y: torch.Tensor) -> torch.Tensor:
    Y, co, cg = y[0], y[1], y[2]
    return torch.stack([Y + co - cg, Y + cg, Y - co - cg])


def neighbourhood_box(cur: torch.Tensor):
    yc = to_ycocg(cur.float())
    pad = F.pad(yc[None], (1, 1, 1, 1), mode="replicate")[0]
    H, W = yc.shape[1:]
    nb = torch.stack([pad[:, dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)])  # [9, 3, H, W]
    return nb.amin(0), nb.amax(0)


@torch.no_grad()
def resolve_ref(cur, warped, valid, alpha: float = 0.1):
    lo, hi = neighbourhood_box(cur)
    h = from_ycocg(torch.minimum(torch.maximum(to_ycocg(warped.float()), lo), hi))
    blend = (alpha * cur.float() + (1 - alpha) * h).clamp(0, 1)
    return torch.where(valid[None], blend, cur.float())


@torch.no_grad()
def gtaa_ref(cur, hist, gb_prev, gb_cur, pose_prev, pose_cur, K, alpha: float = 0.1, **kw):
    w = reproject(hist, gb_prev, gb_cur, pose_prev, pose_cur, K, **kw)
    return resolve_ref(cur, w.warped, w.valid, alpha), w.valid, w.reason


@torch.no_grad()
def taa_plain(cur, warped, valid, alpha: float):
    """Existing plain TAA (scripts/decoder_eval.py), unchanged: blend on valid pixels, current frame elsewhere."""
    m = valid[None].float()
    return (m * (alpha * cur + (1 - alpha) * warped) + (1 - m) * cur).clamp(0, 1)
