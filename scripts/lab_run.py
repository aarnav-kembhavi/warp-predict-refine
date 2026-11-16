"""EXPLORATORY lab runner: closed loop variants with noise policies and deep feature caching.

  python scripts/lab_run.py configs/x_lab_cache.yaml [--trajectory fast_turn] [--frames 50] [--check]

Each variant (config `variants`) is a dict:
  name, steps, plan (one letter per step: F full, S same-frame cache, X previous-frame warped cache),
  noise (iid | warp | world | fixed), alpha (weight of the transported noise, rest is fresh; default 1),
  vae (taesd = tiny autoencoder for the previous frame encode and the decode; gdec = TAESD encode and the
  trained G-buffer guided decoder, path in config `gdec`), cond (latent = reuse the previous final latent as the
  ControlLoRA condition instead of encoding the previous image),
  warp_start (N: start from the warped previous output and run the last N of 10 steps, unaligned),
  refresh (every R-th frame runs an all-F plan; 0 = never), min_valid (frames whose valid fraction is
  below this run all-F: the geometry driven refresh rule).
The reference is the variant named B0 (10 steps, all F, iid), run first. Per frame: LPIPS / PSNR / SSIM
against B0, flicker, seconds (GPU synchronised; reprojection included for X plans and transported
noise), and whether the frame was a refresh.
--check verifies that the manual full forward equals the stock wrapper (max abs latent difference).
"""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from wpr import config as C
from wpr import runlog
from wpr.diffusion import noise_transport as nt
from wpr.diffusion.cached_unet import denoise_plan
from wpr.diffusion.methods import frame0, gbuffer_tensor
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.diffusion.warp_start import TOTAL_STEPS, fill_invalid, latent_grid
from wpr.eval import metrics
from wpr.eval.flicker import flicker_l1
from wpr.raster import gbuffer_io as gio
from wpr.reproject.reproject import reproject
from wpr.seqio import load_pack, to_raw_frame


def to_u8(img):
    return (img[0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)


_TAESD = []


def taesd(fd):
    """Tiny autoencoder for SD latents (madebyollin/taesd). Latents are in the scaled SD latent space."""
    if not _TAESD:
        from diffusers import AutoencoderTiny
        _TAESD.append(AutoencoderTiny.from_pretrained("madebyollin/taesd").to(fd.device, fd.vae.dtype).eval())
    return _TAESD[0]


_GDEC = {}


def guided(fd, path):
    """The trained G-buffer guided decoder (wpr/diffusion/gdec.py)."""
    if path not in _GDEC:
        from wpr.diffusion import gdec
        _GDEC[path] = gdec.load(path, fd.device, fd.vae.dtype)
    return _GDEC[path]


def check(fd, seq, conv, seed):
    dev = fd.device
    img0, _ = frame0(fd, seq, conv, seed)
    gb0, gb1 = seq.gb[0].to(dev), seq.gb[1].to(dev)
    base0 = gio.to_fd_channels(to_raw_frame(gb0, seq.poses[0]), conv)["basecolor"]
    gbuf, _ = gbuffer_tensor(gb1, seq.poses[1], conv, quantize8(img0), base0)
    ng, vg = fd.generators(1)
    cond = fd.encode_image(quantize8(img0), generator=vg)
    noise = fd.initial_noise(ng)
    a = fd.denoise(gbuf, cond, 4, noise)
    b, _ = denoise_plan(fd, gbuf, cond, 4, noise, "FFFF")
    print(f"check: manual full forward vs stock, max abs latent diff {float((a - b).abs().max()):.3e} "
          f"(latent abs mean {float(a.abs().mean()):.3f})", flush=True)


def run(cfg, cfg_path, traj, fd, conv, n_frames):
    seed = cfg["seed"]
    run_dir = runlog.new_run(f"{cfg['name']}_{traj}", dict(cfg, trajectory=traj, frames=n_frames), cfg_path)
    (run_dir / "frames").mkdir(exist_ok=True)
    seq = load_pack(C.REPO / cfg["pack"] / traj, n_frames=n_frames)
    dev = fd.device
    img0, _ = frame0(fd, seq, conv, seed)
    H, W = img0.shape[-2:]
    T = len(seq.gb)
    ref, summary = {}, {}
    for v in cfg["variants"]:
        name, steps, plan = v["name"], v["steps"], v.get("plan") or "F" * v["steps"]
        policy, alpha = v.get("noise", "iid"), float(v.get("alpha", 1.0))
        refresh, min_valid = int(v.get("refresh", 0)), float(v.get("min_valid", 0.0))
        ws = int(v.get("warp_start", 0))  # N: start from the warped previous output, last N of 10 steps (unaligned)
        need_warp = policy in ("warp",) or "X" in plan or ws > 0 or bool(v.get("temporal", False))
        prev_image = quantize8(img0)
        gb_prev = seq.gb[0].to(dev)
        prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[0]), conv)["basecolor"]
        ids = nt.fresh_ids(H, W, 0, dev)
        prev_caches, rows, prev_latent = None, [], None
        for t in range(1, T):
            gb_cur = seq.gb[t].to(dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            gbuf, base_disp = gbuffer_tensor(gb_cur, seq.poses[t], conv, prev_image, prev_base)
            warp = None
            if need_warp:
                warp = reproject(prev_image[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
            if policy == "iid":
                ids = nt.fresh_ids(H, W, t, dev)
            elif policy == "warp":
                ids = nt.warp_ids(ids, warp.grid, warp.valid, t)
            elif policy == "world":
                ids = nt.world_ids(gb_cur.depth, seq.poses[t], seq.K, gb_cur.mask, cfg.get("world_scale", 1.0))
            noise = nt.latent_noise(ids, seed=seed)
            if policy != "iid" and alpha < 1.0:
                fresh = nt.latent_noise(nt.fresh_ids(H, W, t, dev), seed=seed + 17)
                noise = alpha * noise + (1 - alpha * alpha) ** 0.5 * fresh
            _, vae_gen = fd.generators(frame_seed(seed, t))
            vae = v.get("vae", "sd")
            if v.get("cond") == "latent" and prev_latent is not None:
                cond = prev_latent  # no VAE encode: the previous frame's final latent is the condition
            elif vae in ("taesd", "gdec"):
                cond = taesd(fd).encode(prev_image.to(fd.vae.dtype) * 2 - 1).latents
            else:
                cond = fd.encode_image(prev_image, generator=vae_gen)
            is_refresh = (prev_caches is None or not any(c is not None for c in prev_caches) or (refresh and t % refresh == 0)
                          or (warp is not None and float(warp.valid.float().mean()) < min_valid))
            p = plan.replace("X", "F") if is_refresh else plan
            warp_fn = None
            if "X" in p:
                lg, _ = latent_grid(warp.grid, warp.valid)
                warp_fn = lambda c: F.grid_sample(c.float(), lg[None], mode="bilinear", padding_mode="border",  # noqa: E731
                                                  align_corners=False).to(c.dtype)
            if ws:
                filled = fill_invalid(warp.warped, warp.valid, base_disp)[None]
                z0 = fd.encode_image(filled, generator=vae_gen)
                ts = fd.schedule(TOTAL_STEPS)
                nz = noise.to(z0.dtype)
                sample = fd.scheduler.add_noise(z0, nz, ts[TOTAL_STEPS - ws:TOTAL_STEPS - ws + 1])
                lat, caches = fd.denoise_from(gbuf, cond, TOTAL_STEPS, sample, TOTAL_STEPS - ws), None
            else:
                lat, caches = denoise_plan(fd, gbuf, cond, steps, noise, p, prev_caches, warp_fn)
            if vae == "taesd":
                image = (taesd(fd).decode(lat.to(fd.vae.dtype)).sample.float() / 2 + 0.5).clamp(0, 1)
            elif vae == "gdec":
                gd = guided(fd, C.REPO / v.get("gdec", cfg.get("gdec")))
                dt_ = fd.vae.dtype
                if gd.temporal:
                    vm = warp.valid[None, None].to(dt_)
                    image = gd(lat.to(dt_), gbuf[:, :9].to(dt_), warp.warped[None].to(dt_) * vm, vm).float().clamp(0, 1)
                else:
                    image = gd(lat.to(dt_), gbuf[:, :9].to(dt_)).float().clamp(0, 1)
            else:
                image = fd.decode_latent(lat)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if "X" in plan:
                prev_caches = caches
            if warp is None:
                warp = reproject(prev_image[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
            row = {"frame": t, "variant": name, "steps": steps, "plan": p, "refresh": int(is_refresh), "seconds": dt,
                   "frac_valid": float(warp.valid.float().mean()), "motion_mean": float(warp.motion.mean()),
                   "flicker_l1": flicker_l1(image, warp.warped, warp.valid)}
            # Perceptual temporal error, and the resampling floor of the flicker metric (base colour only).
            row["tlpips"] = metrics.lpips_distance(image, fill_invalid(warp.warped, warp.valid, image[0])[None])
            wb = reproject(prev_base, gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
            row["flicker_floor"] = flicker_l1(base_disp, wb.warped, wb.valid)
            if name == "B0":
                ref[t] = image.half().cpu()
            else:
                fid = metrics.fidelity(image, ref[t].to(dev).float(), warp.valid)
                row.update({k: fid[k] for k in ("lpips", "psnr", "ssim", "lpips_valid", "lpips_invalid")})
            rows.append(row)
            if t in cfg["contact_frames"]:
                Image.fromarray(to_u8(image)).save(run_dir / "frames" / f"{name}_{t:04d}.jpg", quality=92)
            prev_image, prev_base, gb_prev, prev_latent = quantize8(image), base_disp, gb_cur, lat
        runlog.write_frames_csv(run_dir, rows, name=f"{name}.csv")
        mean = lambda k: float(np.nanmean([r[k] for r in rows if k in r] or [np.nan]))  # noqa: E731
        s = {k: mean(k) for k in ("lpips", "psnr", "ssim", "flicker_l1", "tlpips", "flicker_floor", "refresh")}
        s["ms_p50"] = float(np.percentile([r["seconds"] for r in rows[2:]], 50) * 1e3)
        s["ms_mean"] = float(np.mean([r["seconds"] for r in rows[2:]]) * 1e3)
        if name != "B0":
            lp = [r["lpips"] for r in rows]
            s["within_primary"] = float(np.mean([x <= cfg["deltas"]["primary"] for x in lp]))
            s["within_strict"] = float(np.mean([x <= cfg["deltas"]["strict"] for x in lp]))
            s["lpips_last10"] = float(np.mean(lp[-10:]))
        s["gpu"] = torch.cuda.get_device_name(0)
        summary[name] = s
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        print(f"[{traj}] {name:22s} lpips {s['lpips']:.4f} (last10 {s.get('lpips_last10', float('nan')):.4f}) "
              f"flicker {s['flicker_l1']:.4f} ms mean {s['ms_mean']:.0f} refresh {s['refresh']:.2f}", flush=True)
    print(f"[{traj}] run dir: {run_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--trajectory", default=None)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    assert cfg["precision"] == "fp16"
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    if args.check:
        seq = load_pack(C.REPO / cfg["pack"] / cfg["trajectories"][0], n_frames=2)
        check(fd, seq, conv, cfg["seed"])
        return
    for traj in ([args.trajectory] if args.trajectory else cfg["trajectories"]):
        run(cfg, args.config, traj, fd, conv, args.frames or cfg["frames"])


if __name__ == "__main__":
    with torch.inference_mode():
        main()
