"""Closed loop runner for the Phase 3 methods on an INTERFACES v1 sequence pack. PROVISIONAL.

Methods (all closed loop: each method's previous frame is its own previous output):
  B0                       10 steps from noise, unaligned conditioning (the baseline)
  B1 k                     k steps from noise on a k step schedule
  B2 N, mode               warp start, last N steps of the 10 step schedule (see warp_start.py)

Frame 0 is the same for every method: the B0 frame 0 output (10 steps from noise, conditioned on the
frame 0 stand-in). Methods diverge from frame 1 on. Every frame t uses frame_seed(seed, t).

Timing: the G-buffers of frames t-1 and t are moved to the GPU before the timer starts (they stand in
for the rasterizer's output, which is already on the GPU). The timed region covers G-buffer encoding,
reprojection (warp methods only), VAE encode(s), denoising and VAE decode. Metrics are computed
outside it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from ..raster import gbuffer_io as gio
from ..reproject.reproject import reproject
from ..seqio import PackSequence, to_raw_frame
from .fd_wrapper import FrameDiffuser
from .sequence import frame_seed, quantize8
from .warp_start import fill_invalid, render_warp_start


@dataclass(frozen=True)
class Method:
    name: str
    kind: str  # "noise" or "warp"
    steps: int
    mode: str = ""  # warp modes: pixel_aligned | pixel_unaligned | latent_aligned | latent_noisy
    anchor_strength: float = 0.0
    anchor_valid: bool = True
    start_blend: float = 1.0
    anchor_start_index: int | None = None
    controllora_scale: float = 1.0
    condition: str = "previous"
    deterministic_start: bool = False
    keyframe_interval: int | None = None


def gbuffer_tensor(gb, w2c, conv, prev_image, prev_base_display):
    ch = gio.to_fd_channels(to_raw_frame(gb, w2c), conv)
    irr = gio.irradiance(prev_image[0], prev_base_display, quantize=True)
    return gio.assemble_gbuffer(ch, irr), ch["basecolor"]


@torch.no_grad()
def frame0(fd: FrameDiffuser, seq: PackSequence, conv, seed: int):
    """The shared frame 0: B0 from the frame 0 stand-in ("self irradiance", as in stock inference)."""
    dev = fd.device
    gb0 = seq.gb[0].to(dev)
    ch0 = gio.to_fd_channels(to_raw_frame(gb0, seq.poses[0]), conv)
    g0 = gio.assemble_gbuffer(ch0, gio.irradiance(seq.frame0_image[0].to(dev), ch0["basecolor"]))
    return fd.render_frame(g0, seq.frame0_image.to(dev), 10, frame_seed(seed, 0))


@torch.no_grad()
def run_method(fd: FrameDiffuser, seq: PackSequence, conv, method: Method, seed: int, frame0_output,
               frame0_latent, on_frame=None, n_frames: int | None = None):
    """Runs frames 1..T-1 closed loop. on_frame(t, image, latent, warp_result, seconds) is called after
    each frame, outside the timed region."""
    dev = fd.device
    T = len(seq.gb) if n_frames is None else min(n_frames, len(seq.gb))
    prev_image = quantize8(frame0_output)
    prev_latent = frame0_latent
    gb_prev = seq.gb[0].to(dev)
    prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[0]), conv)["basecolor"]
    for t in range(1, T):
        s = frame_seed(seed, t)
        gb_cur = seq.gb[t].to(dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gbuf, base_disp = gbuffer_tensor(gb_cur, seq.poses[t], conv, prev_image, prev_base)
        is_keyframe = False
        if method.kind == "noise":
            condition_image = prev_image
            if method.condition == "warped":
                warp = reproject(prev_image[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
                condition_image = fill_invalid(warp.warped, warp.valid, base_disp)[None]
            image, latent = fd.render_frame(
                gbuf, prev_image, method.steps, s,
                conditioning_image=condition_image,
                controllora_scale=method.controllora_scale,
            )
        else:
            # The reprojection is part of the warp methods' cost, so it is inside the timed region.
            is_keyframe = (
                method.keyframe_interval is not None
                and method.keyframe_interval > 0
                and t % method.keyframe_interval == 0
            )
            if is_keyframe:
                image, latent = fd.render_frame(
                    gbuf, prev_image, 10, s,
                    conditioning_image=prev_image,
                    controllora_scale=method.controllora_scale,
                )
            else:
                warp = reproject(prev_image[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
                filled = fill_invalid(warp.warped, warp.valid, base_disp)[None]
                condition_image = prev_image
                if method.condition == "warped":
                    condition_image = filled
                image, latent = render_warp_start(
                    fd, gbuf, prev_image, method.steps, s, method.mode,
                    warped_filled=filled, prev_latent=prev_latent,
                    grid=warp.grid, valid=warp.valid,
                    anchor_strength=method.anchor_strength,
                    anchor_valid=method.anchor_valid,
                    start_blend=method.start_blend,
                    anchor_start_index=method.anchor_start_index,
                    controllora_scale=method.controllora_scale,
                    conditioning_image=condition_image,
                    deterministic_start=method.deterministic_start,
                )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if method.kind == "noise" or is_keyframe:  # metrics only, outside timed region
            warp = reproject(prev_image[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
        if on_frame is not None:
            on_frame(t, image, latent, warp, dt)
        prev_image = quantize8(image)
        prev_latent = latent
        prev_base = base_disp
        gb_prev = gb_cur
