"""DRAFT python wrapper for kernels/raster.cu (CUDA tile rasterizer). Label: DRAFT, see docs/COURSE_STATUS.md."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

_ext = None


def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load
        d = Path(os.environ.get("WPR_KBUILD", Path.home() / ".cache" / "wpr_kbuild")) / "raster"
        d.mkdir(parents=True, exist_ok=True)
        src = Path(__file__).resolve().parents[3] / "kernels" / "raster.cu"
        _ext = load(name="wpr_raster", sources=[str(src)], extra_cuda_cflags=["-O3", "-lineinfo"], build_directory=str(d))
    return _ext


@torch.no_grad()
def rasterize(pos, nrm, mat, mat_color, w2c, K, H, W, near=0.05, uv=None, mat_nmap=None, nmap=None):
    """pos, nrm [T,3,3] float32 cuda (world, glTF frame); mat [T] int32; mat_color [M,3]; w2c 4x4 (OpenCV camera); K 3x3.
    Returns dict depth [H,W] (planar, 0 = nothing), normal [3,H,W] world, albedo [3,H,W], tri_id [H,W] (-1 = nothing)."""
    w2c = np.asarray(w2c, np.float64)
    K = np.asarray(K, np.float64)
    cam = [*w2c[:3, :3].reshape(-1).tolist(), *w2c[:3, 3].tolist(), float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])]
    e = torch.empty(0, device=pos.device)
    d, n, a, i, cnt = ext().raster(pos.contiguous(), nrm.contiguous(), mat.contiguous(), mat_color.contiguous(), cam, H, W, near,
                                   uv.contiguous() if uv is not None else e,
                                   mat_nmap.contiguous() if mat_nmap is not None else torch.empty(0, dtype=torch.int32, device=pos.device),
                                   nmap.contiguous() if nmap is not None else torch.empty(0, dtype=torch.uint8, device=pos.device))
    return {"depth": d, "normal": n, "albedo": a, "tri_id": i, "tile_count": cnt}
