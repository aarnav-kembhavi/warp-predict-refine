"""Warp start denoising (PLAN.md Phase 3 task 2). PROVISIONAL.

Start from the previous output warped into the current view, noise it with the scheduler's own
`add_noise` to the timestep where N steps remain on the 10 step schedule, and run those last N steps.

Modes:
  pixel_aligned    z0 = encode(warped); ControlLoRA condition = the same latent (one VAE encode).
  pixel_unaligned  ControlLoRA condition = encode(previous output, unwarped) as in the baseline;
                   z0 = encode(warped) (two VAE encodes).
  latent_aligned   z0 = the previous frame's final latent, warped at 1/8 resolution with the pixel
                   grid averaged over 8x8 blocks; condition = the same latent (no VAE encode).
  latent_noisy     noise the previous frame's final latent at the restart timestep, warp that noisy
                   latent at 1/8 resolution, and use the unwarped previous image as condition.

Choices (logged in docs/NIGHT_LOG.md):
- Invalid pixels of the warped image are filled with the current base colour (display encoded) times a
  scalar gain = median over valid pixels of luminance(warped) / luminance(base colour). In latent mode,
  latent pixels whose 8x8 block is not fully valid get z0 = 0 before noising.
- The irradiance channel is unchanged from the baseline (previous output over previous base colour,
  unaligned).
- N = 10 means the full schedule: the start is pure noise and z0 is ignored. That path is the
  baseline's code path, which is what sanity check (a) verifies.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .fd_wrapper import FrameDiffuser
from .profiler import StageTimer

_NULL_TIMER = StageTimer(enabled=False)
TOTAL_STEPS = 10
_LUMA = torch.tensor([0.2126, 0.7152, 0.0722])


def fill_invalid(warped: torch.Tensor, valid: torch.Tensor, base_display: torch.Tensor) -> torch.Tensor:
    """warped, base_display: [3, H, W] in [0, 1]; valid: [H, W] bool. Returns [3, H, W]."""
    w = _LUMA.to(warped.device)[:, None, None]
    lw = (warped * w).sum(0)
    lb = (base_display * w).sum(0)
    sel = valid & (lb > 0.05)
    gain = (lw[sel] / lb[sel]).median() if sel.any() else torch.tensor(1.0, device=warped.device)
    fill = (base_display * gain).clamp(0, 1)
    return torch.where(valid[None], warped, fill)


def latent_grid(grid: torch.Tensor, valid: torch.Tensor, factor: int = 8):
    """Pixel sampling grid [H, W, 2] and validity -> latent grid [H/8, W/8, 2] and block validity."""
    g = F.avg_pool2d(grid.permute(2, 0, 1)[None], factor)[0].permute(1, 2, 0)
    v = F.avg_pool2d(valid.float()[None, None], factor)[0, 0] >= 0.999
    return g, v


@torch.no_grad()
def render_warp_start(
    fd: FrameDiffuser,
    gbuffer: torch.Tensor,
    prev_image: torch.Tensor,
    n_steps: int,
    seed: int,
    mode: str = "pixel_aligned",
    warped_filled: torch.Tensor | None = None,
    prev_latent: torch.Tensor | None = None,
    grid: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
    anchor_strength: float = 0.0,
    anchor_valid: bool = True,
    start_blend: float = 1.0,
    anchor_start_index: int | None = None,
    controllora_scale: float = 1.0,
    conditioning_image: torch.Tensor | None = None,
    deterministic_start: bool = False,
    timer: StageTimer = _NULL_TIMER,
):
    """One frame of warp start. Returns (image (1, 3, H, W) float32 in [0, 1], final latent).

    prev_image: (1, 3, H, W), the unwarped previous output. warped_filled: (1, 3, H, W), the warped
    previous output with invalid pixels filled (pixel modes). prev_latent, grid, valid: latent mode.
    """
    if not 1 <= n_steps <= TOTAL_STEPS:
        raise ValueError("n_steps must be in 1..10")
    if not 0.0 <= start_blend <= 1.0:
        raise ValueError("start_blend must be in [0, 1]")
    noise_gen, vae_gen = fd.generators(seed)
    h, w = gbuffer.shape[-2:]

    with timer.stage("vae_encode"):
        if mode == "pixel_aligned":
            cond_latent = fd.encode_image(warped_filled, generator=vae_gen)
            z0 = (
                cond_latent
                if not deterministic_start
                else fd.encode_image(warped_filled, generator=vae_gen, sample_posterior=False)
            )
        elif mode == "pixel_unaligned":
            cond_source = prev_image if conditioning_image is None else conditioning_image
            cond_latent = fd.encode_image(cond_source, generator=vae_gen)
            z0 = (
                fd.encode_image(
                    warped_filled,
                    generator=vae_gen,
                    sample_posterior=not deterministic_start,
                )
                if n_steps < TOTAL_STEPS
                else None
            )
        elif mode == "latent_aligned":
            lg, lv = latent_grid(grid, valid)
            zw = F.grid_sample(prev_latent.float(), lg[None], mode="bilinear", padding_mode="border", align_corners=False)
            z0 = torch.where(lv[None, None], zw, torch.zeros_like(zw)).to(prev_latent.dtype)
            cond_latent = z0
        elif mode == "latent_noisy":
            if prev_latent is None or grid is None or valid is None:
                raise ValueError("prev_latent, grid, and valid are required for latent_noisy mode")
            cond_latent = fd.encode_image(prev_image, generator=vae_gen)
            z0 = prev_latent
        else:
            raise ValueError(f"unknown mode {mode!r}")
    with timer.stage("noise_init"):
        noise = fd.initial_noise(noise_gen, h, w)
        timesteps = fd.schedule(TOTAL_STEPS)
        start = TOTAL_STEPS - n_steps
        if n_steps == TOTAL_STEPS:
            sample = noise * fd.scheduler.init_noise_sigma
        elif mode == "latent_noisy":
            lg, lv = latent_grid(grid, valid)
            t_start = timesteps[start : start + 1]
            noisy_prev = fd.scheduler.add_noise(z0.to(noise.dtype), noise, t_start)
            warped_noisy = F.grid_sample(
                noisy_prev.float(),
                lg[None],
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            fresh = fd.scheduler.add_noise(
                torch.zeros_like(z0, dtype=noise.dtype),
                noise,
                t_start,
            )
            sample = torch.where(lv[None, None], warped_noisy, fresh).to(noise.dtype)
        else:
            t_start = timesteps[start : start + 1]
            sample = fd.scheduler.add_noise(z0.to(noise.dtype), noise, t_start)
            if start_blend < 1.0:
                fresh = noise * fd.scheduler.init_noise_sigma
                blend = torch.full_like(sample, start_blend)
                if valid is not None and grid is not None:
                    _, lv = latent_grid(grid, valid)
                    blend = blend * lv[None, None].to(blend.dtype)
                sample = blend * sample + (1.0 - blend) * fresh
    latent_valid = None
    if anchor_strength and anchor_valid:
        if grid is None or valid is None:
            raise ValueError("grid and valid are required for validity-masked anchoring")
        _, latent_valid = latent_grid(grid, valid)
    fd.unet.set_extra_condition_scale(controllora_scale)
    latents = fd.denoise_from(
        gbuffer,
        cond_latent,
        TOTAL_STEPS,
        sample,
        start,
        timer,
        anchor_latent=z0 if anchor_strength else None,
        anchor_noise=noise if anchor_strength else None,
        anchor_strength=anchor_strength,
        anchor_valid=latent_valid,
        anchor_start_index=anchor_start_index,
    )
    with timer.stage("vae_decode"):
        image = fd.decode_latent(latents)
    return image, latents


@torch.no_grad()
def render_oracle_start(
    fd: FrameDiffuser,
    gbuffer: torch.Tensor,
    prev_image: torch.Tensor,
    target_image: torch.Tensor,
    n_steps: int,
    seed: int,
    timer: StageTimer = _NULL_TIMER,
):
    """Start from the B0 current-frame image, without reprojection error."""
    if not 1 <= n_steps < TOTAL_STEPS:
        raise ValueError("oracle start requires n_steps in 1..9")
    noise_gen, vae_gen = fd.generators(seed)
    with timer.stage("vae_encode"):
        cond_latent = fd.encode_image(prev_image, generator=vae_gen)
        start_latent = fd.encode_image(target_image, generator=vae_gen)
    with timer.stage("noise_init"):
        noise = fd.initial_noise(noise_gen, *gbuffer.shape[-2:])
        timesteps = fd.schedule(TOTAL_STEPS)
        start = TOTAL_STEPS - n_steps
        sample = fd.scheduler.add_noise(
            start_latent.to(noise.dtype), noise, timesteps[start : start + 1]
        )
    latents = fd.denoise_from(gbuffer, cond_latent, TOTAL_STEPS, sample, start, timer)
    with timer.stage("vae_decode"):
        image = fd.decode_latent(latents)
    return image, latents
