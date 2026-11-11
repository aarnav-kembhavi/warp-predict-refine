"""Experiment config loading shared by the scripts."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import yaml

from .raster.gbuffer_io import FDConvention

REPO = Path(__file__).resolve().parents[2]

DTYPES = {"fp16": torch.float16, "fp32": torch.float32}


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("convention", {})
    cfg.setdefault("exposure", "auto")
    cfg.setdefault("precision", "fp16")
    cfg.setdefault("steps", 10)
    cfg.setdefault("seed", 0)
    return cfg


def convention(cfg: dict) -> FDConvention:
    return FDConvention(**(cfg.get("convention") or {}))


def sequence_dir(cfg: dict) -> str:
    p = Path(cfg["sequence"])
    return str(p if p.is_absolute() else REPO / p)


def models_dir() -> str:
    return os.environ.get("WPR_MODELS", os.path.expanduser("~/wpr_models"))


def build_frame_diffuser(cfg: dict):
    from .diffusion.fd_wrapper import FrameDiffuser

    return FrameDiffuser(
        env_dir=os.path.join(models_dir(), cfg["env"]),
        prompt=cfg["prompt"],
        dtype=DTYPES[cfg["precision"]],
    )
