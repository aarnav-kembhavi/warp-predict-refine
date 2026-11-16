"""EXPLORATORY: does geometry transported initial noise make the previous frame a usable start?

  python scripts/noise_transport_run.py configs/x_noise_transport.yaml [--trajectory fast_turn] [--frames 50]

For every noise policy P (see wpr/diffusion/noise_transport.py) and trajectory, closed loop:
  B0     10 steps from the policy's noise (the reference for this policy)
  B1_k   k steps from the same noise
  B2_N   warp start: encode(warped previous output), add the policy's noise at the timestep where N
         steps remain, run the last N steps. Conditioning unaligned (u) or aligned (a).
Logged per frame: LPIPS / PSNR / SSIM against the policy's own B0, flicker against the warped previous
output, and for B0 the "start error": LPIPS between the warped (filled) previous output and the
current output. That is the quantity the Track E diagnosis says limits warp start.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from wpr import config as C
from wpr import runlog
from wpr.diffusion import noise_transport as nt
from wpr.diffusion.methods import frame0, gbuffer_tensor
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.diffusion.warp_start import TOTAL_STEPS, fill_invalid
from wpr.eval import metrics
from wpr.eval.flicker import flicker_l1
from wpr.raster import gbuffer_io as gio
from wpr.reproject.reproject import reproject
from wpr.seqio import load_pack, to_raw_frame


def to_u8(img):
    return (img[0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)


def render(fd, gbuf, prev_image, noise, vae_gen, steps, kind, warped_filled=None, aligned=False):
    noise = noise.to(fd.prompt_embeds.dtype)
    if kind == "noise":
        cond = fd.encode_image(prev_image, generator=vae_gen)
        lat = fd.denoise(gbuf, cond, steps, noise)
    else:
        z0 = fd.encode_image(warped_filled, generator=vae_gen)
        cond = z0 if aligned else fd.encode_image(prev_image, generator=vae_gen)
        ts = fd.schedule(TOTAL_STEPS)
        start = TOTAL_STEPS - steps
        sample = fd.scheduler.add_noise(z0.to(noise.dtype), noise, ts[start:start + 1])
        lat = fd.denoise_from(gbuf, cond, TOTAL_STEPS, sample, start)
    return fd.decode_latent(lat)


def run(cfg, cfg_path, traj, fd, conv, n_frames):
    seed = cfg["seed"]
    run_dir = runlog.new_run(f"{cfg['name']}_{traj}", dict(cfg, trajectory=traj, frames=n_frames), cfg_path)
    (run_dir / "frames").mkdir(exist_ok=True)
    seq = load_pack(C.REPO / cfg["pack"] / traj, n_frames=n_frames)
    dev = fd.device
    img0, _ = frame0(fd, seq, conv, seed)
    H, W = img0.shape[-2:]
    T = len(seq.gb)
    summary = {}
    for policy in cfg["policies"]:
        ref = {}
        for m in cfg["methods"]:
            name, kind, steps, aligned = m["name"], m["kind"], m["steps"], m.get("aligned", False)
            prev_image = quantize8(img0)
            gb_prev = seq.gb[0].to(dev)
            prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[0]), conv)["basecolor"]
            ids = nt.fresh_ids(H, W, 0, dev) if policy != "world" else None
            rows = []
            for t in range(1, T):
                gb_cur = seq.gb[t].to(dev)
                gbuf, base_disp = gbuffer_tensor(gb_cur, seq.poses[t], conv, prev_image, prev_base)
                warp = reproject(prev_image[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
                filled = fill_invalid(warp.warped, warp.valid, base_disp)[None]
                if policy == "iid":
                    ids = nt.fresh_ids(H, W, t, dev)
                elif policy == "warp":
                    ids = nt.warp_ids(ids, warp.grid, warp.valid, t)
                elif policy == "world":
                    ids = nt.world_ids(gb_cur.depth, seq.poses[t], seq.K, gb_cur.mask, cfg.get("world_scale", 1.0))
                # policy == "fixed": ids unchanged
                noise = nt.latent_noise(ids, seed=seed)
                _, vae_gen = fd.generators(frame_seed(seed, t) if policy == "iid" else frame_seed(seed, 0))
                image = render(fd, gbuf, prev_image, noise, vae_gen, steps, kind, filled, aligned)
                row = {"frame": t, "policy": policy, "method": name, "steps": steps,
                       "frac_valid": float(warp.valid.float().mean()),
                       "noise_std": float(noise.std()),
                       "flicker_l1": flicker_l1(image, warp.warped, warp.valid)}
                st = metrics.fidelity(image, filled, warp.valid)
                row.update(start_lpips=st["lpips"], start_lpips_valid=st["lpips_valid"], start_psnr=st["psnr"],
                           prev_lpips=metrics.lpips_distance(image, prev_image))
                if name == "B0":
                    ref[t] = image.half().cpu()
                else:
                    fid = metrics.fidelity(image, ref[t].to(dev).float(), warp.valid)
                    row.update({k: fid[k] for k in ("lpips", "psnr", "ssim", "lpips_valid", "lpips_invalid")})
                rows.append(row)
                if t in cfg["contact_frames"]:
                    Image.fromarray(to_u8(image)).save(run_dir / "frames" / f"{policy}_{name}_{t:04d}.jpg", quality=92)
                prev_image, prev_base, gb_prev = quantize8(image), base_disp, gb_cur
            runlog.write_frames_csv(run_dir, rows, name=f"{policy}_{name}.csv")
            mean = lambda k: float(np.nanmean([r[k] for r in rows if k in r] or [np.nan]))  # noqa: E731
            s = {k: mean(k) for k in ("lpips", "psnr", "ssim", "lpips_valid", "flicker_l1", "start_lpips",
                                      "start_lpips_valid", "prev_lpips", "noise_std")}
            if name != "B0":
                lp = [r["lpips"] for r in rows]
                s["within_primary"] = float(np.mean([v <= cfg["deltas"]["primary"] for v in lp]))
                s["within_strict"] = float(np.mean([v <= cfg["deltas"]["strict"] for v in lp]))
            summary[f"{policy}/{name}"] = s
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
            print(f"[{traj}] {policy:5s} {name:8s} lpips_vs_B0 {s['lpips']:.4f} flicker {s['flicker_l1']:.4f} "
                  f"start_lpips {s['start_lpips']:.4f} (valid {s['start_lpips_valid']:.4f}) prev_lpips {s['prev_lpips']:.4f}",
                  flush=True)
    print(f"[{traj}] run dir: {run_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--trajectory", default=None)
    ap.add_argument("--frames", type=int, default=None)
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    assert cfg["precision"] == "fp16"
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    for traj in ([args.trajectory] if args.trajectory else cfg["trajectories"]):
        run(cfg, args.config, traj, fd, conv, args.frames or cfg["frames"])


if __name__ == "__main__":
    with torch.inference_mode():
        main()
