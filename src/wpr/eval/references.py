"""Reference measurements for every fidelity and temporal claim (docs/EVAL_PROTOCOL.md).

All comparisons are made against a reference produced from the SAME history, so that a method is
never penalised for the closed loop divergence of a stochastic baseline:

  history h_t      = B0's own previous output (8 bit), B0 = 10 steps from noise, seed 0, closed loop
  reference B0_t   = 10 steps, seed 0, history h_t   (this IS the closed loop B0 frame)
  seed floor       = LPIPS(10 steps seed 1 on h_t, B0_t)                      per frame
  step effect k    = LPIPS(k steps seed 0 on h_t, B0_t), k in KS              per frame
  R_k              = step effect k / seed floor                              per frame
  FREEZE           = LPIPS(h_t, B0_t): output = previous output
  BLUR             = LPIPS(gaussian_blur(B0_t, sigma 2 px), B0_t)
  decoder reference: the full SD VAE decode of the same latent (decoder_reference()); here also
                   TAESD's decode of B0's latent against it, as a calibration point
Temporal metrics (valid pixels of the exact reprojection t-1 -> t):
  flicker          = mean |out_t - warp(out_{t-1})| over valid pixels (L1, [0, 1] scale, mean of RGB)
  tLPIPS           = spatial LPIPS map between out_t and warp(out_{t-1}), averaged over valid pixels
  flicker floor    = flicker of the base colour (display encoded) itself: what resampling alone costs
Seed choice: every method uses frame_seed(seed, t) for noise and for the VAE posterior sample; the
seed floor uses frame_seed(seed_alt, t). Within one frame the k step runs reuse the seed 0 condition
latent and the seed 0 noise, exactly as render_frame() would draw them.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from ..raster import gbuffer_io as gio
from ..reproject.reproject import REASON, camera_center, reproject
from ..seqio import to_raw_frame
from ..diffusion.sequence import frame_seed, quantize8
from . import metrics
from .flicker import flicker_l1

KS = (1, 2, 3, 4, 6, 8)
THRESHOLDS = (0.5, 1.0, 2.0)
FEATURES = ("frac_valid", "frac_disoccluded", "frac_out_of_bounds", "motion_mean", "motion_p95",
            "spec_risk_mean_valid", "depth_edge_density", "camera_translation", "camera_rotation_deg")


def gaussian_blur(img: torch.Tensor, sigma: float = 2.0) -> torch.Tensor:
    """(1, 3, H, W) -> same, separable Gaussian, radius 3 sigma, reflect padding."""
    r = int(math.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, device=img.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = (k / k.sum()).to(img.dtype)
    c = img.shape[1]
    y = F.pad(img, (r, r, 0, 0), mode="reflect")
    y = F.conv2d(y, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    y = F.pad(y, (0, 0, r, r), mode="reflect")
    return F.conv2d(y, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


@torch.no_grad()
def tlpips(out: torch.Tensor, warped_prev: torch.Tensor, valid: torch.Tensor) -> float:
    """Spatial LPIPS between out (1, 3, H, W) and the warped previous output, mean over valid pixels."""
    if not valid.any():
        return float("nan")
    m = metrics.lpips_map(out, warped_prev.reshape(out.shape))
    return float(m[valid].mean())


def temporal(out, warped_prev, valid) -> dict:
    return {"flicker": flicker_l1(out, warped_prev, valid), "tlpips": tlpips(out, warped_prev, valid)}


def decoder_reference(fd, latent: torch.Tensor) -> torch.Tensor:
    """The fidelity reference for any decoder claim: the full SD VAE decode of the same latent."""
    return fd.decode_latent(latent)


def camera_motion(pose_prev, pose_cur) -> tuple[float, float]:
    """(translation in metres, rotation in degrees) between two world-to-camera poses."""
    pp = torch.as_tensor(pose_prev, dtype=torch.float64)
    pc = torch.as_tensor(pose_cur, dtype=torch.float64)
    tr = float((camera_center(pc) - camera_center(pp)).norm())
    r = pc[:3, :3] @ pp[:3, :3].T
    c = (float(torch.trace(r)) - 1) / 2
    sn = 0.5 * math.sqrt(float((r[2, 1] - r[1, 2]) ** 2 + (r[0, 2] - r[2, 0]) ** 2 + (r[1, 0] - r[0, 1]) ** 2))
    ang = math.degrees(math.atan2(sn, c))
    return tr, ang


def frame_features(warp, pose_prev, pose_cur) -> dict:
    """Geometry features of one frame transition (no controller state: runtime residual and the
    previous step count do not exist in an open loop oracle)."""
    sky = warp.reason == REASON["sky"]
    cov = ~sky
    tr, rot = camera_motion(pose_prev, pose_cur)
    mot = warp.motion[cov].float() if cov.any() else torch.zeros(1, device=warp.motion.device)
    return {
        "frac_valid": float(warp.valid.float().mean()),
        "frac_disoccluded": float((warp.reason == REASON["disoccluded"]).float().mean()),
        "frac_out_of_bounds": float((warp.reason == REASON["out_of_bounds"]).float().mean()),
        "motion_mean": float(mot.mean()),
        "motion_p95": float(torch.quantile(mot[::7], 0.95)),
        "spec_risk_mean_valid": metrics.masked_mean(warp.spec_risk, warp.valid),
        "depth_edge_density": float((warp.depth_grad > 0.05).float().mean()),
        "camera_translation": tr,
        "camera_rotation_deg": rot,
    }


def gbuffer_for(gb, w2c, conv, prev_image, prev_base, sky_inject: str = "none"):
    """Assemble the 10 channel input, as methods.gbuffer_tensor, with optional sky injection from
    the previous output (sequence.run_closed_loop semantics). Returns (gbuffer, base colour display)."""
    ch = gio.to_fd_channels(to_raw_frame(gb, w2c), conv)
    if sky_inject == "prev":
        ch["basecolor"] = gio.inject_sky(ch["basecolor"], ch["depth"], prev_image[0])
    irr = gio.irradiance(prev_image[0], prev_base, quantize=True)
    return gio.assemble_gbuffer(ch, irr), ch["basecolor"]


@torch.no_grad()
def sample(fd, gbuf, cond, noise, steps):
    lat = fd.denoise(gbuf, cond, steps, noise)
    return fd.decode_latent(lat), lat


@torch.no_grad()
def measure_sequence(fd, seq, conv, seed: int = 0, seed_alt: int = 1, ks=KS, n_frames=None,
                     sky_inject: str = "none", taesd=None, on_frame=None):
    """Runs B0 closed loop and, on every frame, the seed floor, the step effects, FREEZE and BLUR from
    the same history. Returns a list of per frame dicts (raw LPIPS, PSNR, temporal metrics, features).
    on_frame(t, row, images) is called with images = {"B0", "alt", "k<k>", "freeze", "blur"} on CPU
    (half) for the caller to save what it wants."""
    from ..diffusion.methods import frame0

    dev = fd.device
    T = len(seq.gb) if n_frames is None else min(n_frames, len(seq.gb))
    img0, _ = frame0(fd, seq, conv, seed)
    h = quantize8(img0)
    gb_prev = seq.gb[0].to(dev)
    prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[0]), conv)["basecolor"]
    rows = []
    for t in range(1, T):
        gb_cur = seq.gb[t].to(dev)
        gbuf, base = gbuffer_for(gb_cur, seq.poses[t], conv, h, prev_base, sky_inject)
        ng0, vg0 = fd.generators(frame_seed(seed, t))
        ng1, vg1 = fd.generators(frame_seed(seed_alt, t))
        cond0 = fd.encode_image(h, generator=vg0)
        noise0 = fd.initial_noise(ng0, *gbuf.shape[-2:])
        b0, lat0 = sample(fd, gbuf, cond0, noise0, 10)
        cond1 = fd.encode_image(h, generator=vg1)
        alt, _ = sample(fd, gbuf, cond1, fd.initial_noise(ng1, *gbuf.shape[-2:]), 10)
        warp = reproject(h[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
        wbase = reproject(prev_base, gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
        wh = warp.warped[None]
        row = {"frame": t, **frame_features(warp, seq.poses[t - 1], seq.poses[t])}
        floor = metrics.lpips_distance(alt, b0)
        row["seed_floor"] = floor
        row["seed_floor_psnr"] = metrics.psnr(alt, b0)
        imgs = {"B0": b0, "alt": alt}
        for k in ks:
            img_k, _ = sample(fd, gbuf, cond0, noise0, k)
            e = metrics.lpips_distance(img_k, b0)
            row[f"step_k{k}"] = e
            row[f"R_k{k}"] = e / floor if floor > 0 else float("nan")
            row[f"psnr_k{k}"] = metrics.psnr(img_k, b0)
            row[f"flicker_k{k}"] = flicker_l1(img_k, wh, warp.valid)
            imgs[f"k{k}"] = img_k
        blur = gaussian_blur(b0, 2.0)
        row["freeze"] = metrics.lpips_distance(h, b0)
        row["blur"] = metrics.lpips_distance(blur, b0)
        row["R_freeze"] = row["freeze"] / floor if floor > 0 else float("nan")
        row["R_blur"] = row["blur"] / floor if floor > 0 else float("nan")
        row["psnr_freeze"] = metrics.psnr(h, b0)
        row["psnr_blur"] = metrics.psnr(blur, b0)
        for name, img in (("B0", b0), ("alt", alt), ("blur", blur)):
            tm = temporal(img, wh, warp.valid)
            row[f"flicker_{name}"], row[f"tlpips_{name}"] = tm["flicker"], tm["tlpips"]
        tm = temporal(h, wh, warp.valid)  # FREEZE: the unwarped previous output shown again
        row["flicker_freeze"], row["tlpips_freeze"] = tm["flicker"], tm["tlpips"]
        row["flicker_floor"] = flicker_l1(base, wbase.warped, wbase.valid)
        if taesd is not None:
            td = (taesd.decode(lat0.to(taesd.dtype)).sample.float() / 2 + 0.5).clamp(0, 1)
            row["taesd_vs_vae"] = metrics.lpips_distance(td, decoder_reference(fd, lat0))
        rows.append(row)
        if on_frame is not None:
            imgs.update(freeze=h, blur=blur)
            on_frame(t, row, imgs)
        h, prev_base, gb_prev = quantize8(b0), base, gb_cur
    return rows


def oracle_k(row: dict, mult: float, ks=KS) -> int:
    """Smallest k whose step effect is within mult x this frame's seed floor (10 if none)."""
    for k in sorted(ks):
        if row[f"step_k{k}"] <= mult * row["seed_floor"]:
            return k
    return 10


def spearman(x, y) -> float:
    from scipy.stats import spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return float("nan")
    return float(spearmanr(x, y, nan_policy="omit").correlation)


def block_bootstrap_ci(x, y, block: int = 10, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """95% interval of Spearman's rho with a moving block bootstrap over frames (consecutive frames are
    correlated, so frames are resampled in blocks of `block`)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 2 * block:
        block = max(1, n // 4)
    rng = np.random.default_rng(seed)
    starts = np.arange(0, n - block + 1)
    nb = int(math.ceil(n / block))
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, nb)])[:n]
        r = spearman(x[idx], y[idx])
        if r == r:
            vals.append(r)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))
