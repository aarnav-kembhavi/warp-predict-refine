"""Load a sequence in the docs/INTERFACES.md v1 format onto the GPU. PROVISIONAL (shared, any track)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .raster import gbuffer_io as gio
from .reproject.reproject import GBuffer


@dataclass
class PackSequence:
    gb: list  # list[GBuffer] on the device
    poses: torch.Tensor  # [T, 4, 4] float64, world to camera, OpenCV
    K: torch.Tensor  # [3, 3] float64
    frame0_image: torch.Tensor  # [1, 3, H, W] display encoded, the frame 0 stand-in
    exposure: float
    meta: dict
    path: Path


def load_pack(path, n_frames: int | None = None, device="cpu") -> PackSequence:
    """G-buffers are loaded to `device` (default CPU; move frames to the GPU as needed). The frame 0
    stand-in image always goes to CUDA if available."""
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    intr = json.loads((path / "intrinsics.json").read_text())
    poses = torch.from_numpy(np.load(path / "poses.npy")).to(torch.float64)
    n = len(poses) if n_frames is None else min(n_frames, len(poses))
    gbs = []
    for i in range(n):
        ld = lambda d: torch.from_numpy(np.load(path / d / f"{i:05d}.npy").astype(np.float32))  # noqa: E731
        depth = ld("depth")
        gbs.append(GBuffer(depth=depth, normal=ld("normal"), basecolor=ld("basecolor"),
                           roughness=ld("roughness")[None], metallic=ld("metallic")[None],
                           mask=depth > 0).to(device))
    k = torch.tensor([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]], dtype=torch.float64)
    ref = torch.from_numpy(np.load(path / "reference" / "00000.npy")).to("cuda" if torch.cuda.is_available() else "cpu")
    exposure = float(meta["reference_exposure"])
    frame0 = gio.linear_to_srgb(ref * exposure)[None].contiguous()
    return PackSequence(gb=gbs, poses=poses[:n], K=k, frame0_image=frame0, exposure=exposure, meta=meta, path=path)


def to_raw_frame(gb: GBuffer, w2c_cv: torch.Tensor) -> dict:
    """GBuffer -> the internal 'raw frame' dict that gbuffer_io.to_fd_channels expects."""
    gl_to_cv = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float64))
    return {
        "depth": gb.depth,
        "hit": gb.mask,
        "normal": gb.normal.permute(1, 2, 0),
        "basecolor": gb.basecolor.permute(1, 2, 0),
        "roughness": gb.roughness[0],
        "metallic": gb.metallic[0],
        "w2c": (gl_to_cv @ w2c_cv.cpu()),  # back to the OpenGL pose the Phase 0 code uses (camera normal space only)
    }
