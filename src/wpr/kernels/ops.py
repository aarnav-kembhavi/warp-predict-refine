"""Python side of kernels/*.cu: JIT build (torch.utils.cpp_extension.load) and thin wrappers.

Needs nvcc matching torch's CUDA (12.1): `source scripts/wsl_cuda_env.sh` first.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch

from wpr.reproject.reproject import TAU_C, TAU_D, TAU_N_DEG, GBuffer, WarpResult

_KDIR = Path(__file__).resolve().parents[3] / "kernels"
_ext = None


def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load
        _ext = load(name="wpr_kernels", sources=[str(_KDIR / f) for f in ("bindings.cpp", "reproject.cu", "gtaa.cu")],
                    extra_cuda_cflags=["-O3", "--fmad=false", "-lineinfo"], build_directory=_build_dir(), verbose=False)
    return _ext


def _build_dir():
    import os
    d = Path(os.environ.get("WPR_KBUILD", Path.home() / ".cache" / "wpr_kbuild"))
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


def geo_params(pose_prev, pose_cur, K) -> list[float]:
    """A = R_p R_c^T, b = t_p - A t_c, then fx fy cx cy; computed in float64 on the CPU."""
    P = torch.as_tensor(pose_prev, dtype=torch.float64).cpu()
    C = torch.as_tensor(pose_cur, dtype=torch.float64).cpu()
    K = torch.as_tensor(K, dtype=torch.float64).cpu()
    A = P[:3, :3] @ C[:3, :3].T
    b = P[:3, 3] - A @ C[:3, 3]
    return [*A.reshape(-1).tolist(), *b.tolist(), K[0, 0].item(), K[1, 1].item(), K[0, 2].item(), K[1, 2].item()]


def _c(x):
    return x.contiguous()


def _gb(gb: GBuffer):
    return _c(gb.depth.float()), _c(gb.normal.float()), _c(gb.basecolor.float()), _c(gb.mask)


@torch.no_grad()
def reproject_cuda(prev_out, gb_prev, gb_cur, pose_prev, pose_cur, K, params=None,
                   tau_d=TAU_D, tau_n_deg=TAU_N_DEG, tau_c=TAU_C, fp64=True, naive=False):
    """Same contract as reproject.reproject (warped, valid, reason, motion; no depth_grad/spec_risk/grid)."""
    p = params or geo_params(pose_prev, pose_cur, K)
    warped, reason, motion = ext().reproject(_c(prev_out.float()), *_gb(gb_prev), *_gb(gb_cur), p, tau_d, tau_n_deg, tau_c, fp64, naive)
    return warped, reason == 0, reason, motion


@torch.no_grad()
def gtaa_cuda(cur, hist, gb_prev, gb_cur, pose_prev, pose_cur, K, alpha=0.1, params=None, smem=True,
              tau_d=TAU_D, tau_n_deg=TAU_N_DEG, tau_c=TAU_C, fp64=True):
    """Fused reproject + YCoCg 3x3 clamp + blend. cur, hist: [3, H, W] float32 in [0, 1]."""
    p = params or geo_params(pose_prev, pose_cur, K)
    out, reason = ext().gtaa_fused(_c(cur.float()), _c(hist.float()), *_gb(gb_prev), *_gb(gb_cur), p, alpha,
                                   tau_d, tau_n_deg, tau_c, smem, fp64)
    return out, reason == 0, reason


@torch.no_grad()
def gtaa_unfused_cuda(cur, hist, gb_prev, gb_cur, pose_prev, pose_cur, K, alpha=0.1, params=None):
    warped, valid, reason, _ = reproject_cuda(hist, gb_prev, gb_cur, pose_prev, pose_cur, K, params)
    return ext().gtaa_resolve(_c(cur.float()), warped, reason, alpha), valid, reason
