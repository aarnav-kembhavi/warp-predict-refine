"""Internal float G-buffers <-> FrameDiffuser input conventions.

Internal ("raw") frame, all torch tensors on one device:
  depth      (H, W)     linear view depth in metres
  hit        (H, W)     bool coverage mask (False = sky / nothing rendered)
  normal     (H, W, 3)  unit world space normal, glTF frame (+Y up)
  basecolor  (H, W, 3)  linear base colour in [0, 1]
  roughness  (H, W), metallic (H, W)  in [0, 1]
  w2c        (4, 4)     world-to-camera (see wpr.raster.camera)
  final      (H, W, 3)  optional lit reference, linear scene referred

FrameDiffuser side: see docs/CONVENTIONS.md. Fields of `FDConvention` that are not yet verified
are the ones perturbed in Phase 0C.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class FDConvention:
    # Depth: FrameDiffuser depth is bright near the camera, darker far away, black for sky.
    depth_mode: str = "linear_inv"  # linear_inv | reciprocal | log_inv | linear
    depth_far: float = 30.0  # metres; mapped to 0 (linear_inv / log_inv) or 1 (linear)
    depth_d0: float = 2.0  # metres; scale of the reciprocal curve, near plane of log_inv
    # Normals: raw world space components with negatives clipped, Unreal axes (Z up, left handed).
    normal_space: str = "world"  # world | camera
    normal_axes: str = "unreal"  # unreal: (x, z, y) of glTF | gltf: (x, y, z)
    normal_remap: str = "clip"  # clip: saturate(n) | half: n * 0.5 + 0.5
    srgb_normals: bool = False
    srgb_basecolor: bool = True


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.pow(1.0 / 2.4) - 0.055)


def _encode_depth(depth: torch.Tensor, conv: FDConvention) -> torch.Tensor:
    if conv.depth_mode == "linear_inv":
        return (1.0 - depth / conv.depth_far).clamp(0.0, 1.0)
    if conv.depth_mode == "linear":
        return (depth / conv.depth_far).clamp(0.0, 1.0)
    if conv.depth_mode == "reciprocal":
        return (conv.depth_d0 / (conv.depth_d0 + depth)).clamp(0.0, 1.0)
    if conv.depth_mode == "log_inv":
        d = depth.clamp(min=conv.depth_d0 * 1e-3)
        t = torch.log(d / conv.depth_d0) / np.log(conv.depth_far / conv.depth_d0)
        return (1.0 - t).clamp(0.0, 1.0)
    raise ValueError(f"unknown depth_mode {conv.depth_mode!r}")


def to_fd_channels(frame: dict, conv: FDConvention) -> dict:
    """Raw frame -> dict of (C, H, W) tensors in [0, 1]: basecolor, normals, depth, roughness, metallic."""
    hit = frame["hit"]
    n = frame["normal"]
    if conv.normal_space == "camera":
        r = frame["w2c"][:3, :3].to(n.dtype).to(n.device)
        n = n @ r.T
    elif conv.normal_space != "world":
        raise ValueError(f"unknown normal_space {conv.normal_space!r}")
    if conv.normal_axes == "unreal":
        n = n[..., [0, 2, 1]]
    elif conv.normal_axes != "gltf":
        raise ValueError(f"unknown normal_axes {conv.normal_axes!r}")
    if conv.normal_remap == "clip":
        n = n.clamp(0.0, 1.0)
    elif conv.normal_remap == "half":
        n = n * 0.5 + 0.5
    else:
        raise ValueError(f"unknown normal_remap {conv.normal_remap!r}")
    if conv.srgb_normals:
        n = linear_to_srgb(n)

    base = frame["basecolor"].clamp(0.0, 1.0)
    if conv.srgb_basecolor:
        base = linear_to_srgb(base)

    m = hit.to(base.dtype)
    out = {
        "basecolor": (base * m[..., None]).permute(2, 0, 1),
        "normals": (n * m[..., None]).permute(2, 0, 1),
        "depth": (_encode_depth(frame["depth"], conv) * m)[None],
        "roughness": (frame["roughness"].clamp(0.0, 1.0) * m)[None],
        "metallic": (frame["metallic"].clamp(0.0, 1.0) * m)[None],
    }
    return {k: v.contiguous() for k, v in out.items()}


def irradiance(prev_final: torch.Tensor, prev_albedo: torch.Tensor, quantize: bool = True) -> torch.Tensor:
    """FrameDiffuser irradiance channel, (1, H, W) in [0, 1].

    Inputs are (3, H, W) in [0, 1], display encoded as FrameDiffuser sees them (the generated image
    and the base colour PNG). Follows third_party/FrameDiffuser/inference.py:95-135; `quantize`
    reproduces its 8 bit round trip (truncation).
    """
    w = torch.tensor([0.299, 0.587, 0.114], dtype=prev_final.dtype, device=prev_final.device)[:, None, None]
    fg = (prev_final * w).sum(0)
    ag = (prev_albedo * w).sum(0)
    irr = torch.where(ag > 0.01, fg / (ag + 1e-6), torch.full_like(ag, 2.0))
    irr = irr.clamp(0.0, 2.0) / 2.0
    if quantize:
        irr = torch.floor(irr * 255.0) / 255.0
    return irr[None]


def assemble_gbuffer(ch: dict, irr: torch.Tensor) -> torch.Tensor:
    """(1, 10, H, W) ControlNet input in [-1, 1]: BaseColor, Normals, Depth, Roughness, Metallic, Irradiance."""
    g = torch.cat([ch["basecolor"], ch["normals"], ch["depth"], ch["roughness"], ch["metallic"], irr], dim=0)
    return (g * 2.0 - 1.0)[None]


def inject_sky(basecolor: torch.Tensor, depth: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """FrameDiffuser sky fill: where base colour and depth are both < 10/255, copy `source` pixels."""
    thr = 10.0 / 255.0
    mask = (basecolor < thr).all(0) & (depth[0] < thr)
    return torch.where(mask[None], source, basecolor)


# --------------------------------------------------------------------------------------
# Loading raw frames written by scripts/blender_export_gbuffer.py (dataset I/O, never timed).
# --------------------------------------------------------------------------------------


def read_exr(path: str) -> np.ndarray:
    """EXR -> float32 array (H, W, C). Handles the 'RGB', 'X/Y/Z' and 'V' layouts Blender writes."""
    import OpenEXR

    with OpenEXR.File(path) as f:
        ch = f.channels()
        if "RGB" in ch:
            return np.asarray(ch["RGB"].pixels, dtype=np.float32)
        if "RGBA" in ch:
            return np.asarray(ch["RGBA"].pixels, dtype=np.float32)[..., :3]
        if all(k in ch for k in "XYZ"):
            return np.stack([np.asarray(ch[k].pixels, dtype=np.float32) for k in "XYZ"], axis=-1)
        if "V" in ch:
            return np.asarray(ch["V"].pixels, dtype=np.float32)[..., None]
        raise ValueError(f"unexpected EXR channels in {path}: {list(ch)}")


def _blender_to_gltf(v: np.ndarray) -> np.ndarray:
    # Inverse of the glTF importer's (x, y, z) -> (x, -z, y).
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], axis=-1)


def load_blender_meta(directory: str) -> dict:
    with open(os.path.join(directory, "meta.json")) as f:
        return json.load(f)


def load_blender_frame(directory: str, idx: int, meta: dict, device="cpu", with_position: bool = False) -> dict:
    """One raw frame from a Blender export directory, converted to the internal layout."""

    def rd(name):
        return read_exr(os.path.join(directory, f"{name}_{idx:04d}.exr"))

    depth = rd("depth")[..., 0]
    hit = depth < 1e9
    normal = _blender_to_gltf(rd("normal"))
    norm = np.linalg.norm(normal, axis=-1, keepdims=True)
    normal = np.where(norm > 1e-6, normal / np.maximum(norm, 1e-6), 0.0).astype(np.float32)
    frame = {
        "depth": torch.from_numpy(np.where(hit, depth, 0.0).astype(np.float32)),
        "hit": torch.from_numpy(hit),
        "normal": torch.from_numpy(normal),
        "basecolor": torch.from_numpy(rd("basecolor")),
        "roughness": torch.from_numpy(rd("roughness")[..., 0]),
        "metallic": torch.from_numpy(rd("metallic")[..., 0]),
        "w2c": torch.tensor(meta["w2c"][idx], dtype=torch.float64),
    }
    if with_position:
        frame["position"] = torch.from_numpy(_blender_to_gltf(rd("position")).astype(np.float32))
    final_path = os.path.join(directory, f"final_{idx:04d}.exr")
    if os.path.exists(final_path):
        frame["final"] = torch.from_numpy(read_exr(final_path))
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in frame.items()}
