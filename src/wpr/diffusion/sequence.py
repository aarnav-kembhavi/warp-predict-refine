"""Sequence level helpers: load a raw G-buffer sequence onto the GPU and run a method closed loop."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..raster import gbuffer_io as gio
from .fd_wrapper import FrameDiffuser
from .profiler import StageTimer

_NULL_TIMER = StageTimer(enabled=False)


@dataclass
class Sequence:
    raw: list  # raw frames (dicts of tensors on the device)
    frame0_image: torch.Tensor  # (1, 3, H, W) in [0, 1], the stand-in for FrameDiffuser's ground truth frame 0
    exposure: float
    meta: dict


def frame_seed(seed: int, frame_idx: int) -> int:
    """Explicit per frame noise seed."""
    return seed * 1_000_003 + frame_idx


def load_sequence(directory: str, n_frames: int, device="cuda", exposure: float | str = "auto") -> Sequence:
    meta = gio.load_blender_meta(directory)
    n = min(n_frames, len(meta["w2c"]))
    raw = [gio.load_blender_frame(directory, i, meta, device=device) for i in range(n)]
    final0 = raw[0].get("final")
    if final0 is None:
        raise ValueError("sequence has no lit reference for frame 0")
    if exposure == "auto":
        # Scale so that the median luminance of frame 0 is mid grey (0.18 linear).
        lum = (final0 * torch.tensor([0.2126, 0.7152, 0.0722], device=final0.device)).sum(-1)
        exposure = float(0.18 / lum.median().clamp(min=1e-6))
    frame0 = gio.linear_to_srgb(final0 * float(exposure)).permute(2, 0, 1)[None].contiguous()
    return Sequence(raw=raw, frame0_image=frame0, exposure=float(exposure), meta=meta)


def quantize8(image01: torch.Tensor) -> torch.Tensor:
    """8 bit round trip of an image, on the GPU (stock inference passes frames as 8 bit PIL images)."""
    return torch.round(image01.clamp(0, 1) * 255.0) / 255.0


@torch.no_grad()
def run_closed_loop(
    fd: FrameDiffuser,
    seq: Sequence,
    conv: gio.FDConvention,
    steps: int,
    seed: int,
    frame_indices: list[int] | None = None,
    timer: StageTimer = _NULL_TIMER,
    prev_images: list[torch.Tensor] | None = None,
    quantize_prev: bool = True,
    on_frame=None,
    sky_inject: str = "none",
) -> list[torch.Tensor]:
    """Baseline (B0 for steps=10, B1 otherwise): from noise, unaligned previous frame conditioning.

    Each frame is conditioned on this run's own previous output. If `prev_images` is given, frame i
    is instead conditioned on `prev_images[i - 1]` (used to isolate per frame seed noise).
    `frame_indices` lets a timing run revisit frames; the previous frame is always the previous
    entry of that list.
    `sky_inject`: FrameDiffuser fills sky pixels (black base colour and depth) of the base colour
    channel from the ground truth frame, which we do not have. "prev" fills them from the frame 0
    stand-in at frame 0 and from this run's previous output afterwards (unaligned). "none" leaves
    them black.
    """
    if sky_inject not in ("none", "prev"):
        raise ValueError(f"unknown sky_inject {sky_inject!r}")
    idxs = frame_indices if frame_indices is not None else list(range(len(seq.raw)))
    outputs: list[torch.Tensor] = []
    prev_image = seq.frame0_image
    prev_albedo = None
    for k, i in enumerate(idxs):
        timer.begin_frame()
        with timer.stage("gbuffer_prep"):
            ch = gio.to_fd_channels(seq.raw[i], conv)
            if sky_inject == "prev":
                ch["basecolor"] = gio.inject_sky(ch["basecolor"], ch["depth"], prev_image[0])
            if prev_albedo is None:
                prev_albedo = ch["basecolor"]  # frame 0: "self irradiance", as in stock inference
            irr = gio.irradiance(prev_image[0], prev_albedo, quantize=True)
            gbuffer = gio.assemble_gbuffer(ch, irr)
        image, _ = fd.render_frame(gbuffer, prev_image, steps, frame_seed(seed, k), timer)
        timer.end_frame(steps=steps)
        outputs.append(image)
        if on_frame is not None:
            on_frame(k, i, image)
        nxt = prev_images[k] if prev_images is not None else image
        prev_image = quantize8(nxt) if quantize_prev else nxt
        prev_albedo = ch["basecolor"]
    return outputs
