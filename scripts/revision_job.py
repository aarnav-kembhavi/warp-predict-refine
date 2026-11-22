"""Paper revision, jobs E1 + E2 + E3 + (data for E4) for ONE trajectory (docs/PREREG_REVISION.md).

  python scripts/revision_job.py <config> --trajectory <name> --dec <gdec_nog.gdec> [--frames 150] [--skip-e3]

Stage 1 (E1, E2): B0 closed loop (seed 0, as references.measure_sequence). On every frame t (history h_t = B0 output t-1):
  floors f^(s) for s = 1..10 (10 steps, noise and VAE posterior from frame_seed(s, t)), k = 3 step image (seed 0 condition and noise),
  FREEZE and BLUR, each scored with LPIPS (AlexNet), DISTS and linear space RMSE against B0_t.
  Also the fast configuration raw latent from B0's history (3 steps, TAESD encode condition, seed 0) for E4.
  Saves b0a_u8.npy [T, H, W, 3] and fast_lat.npy [T, 4, 64, 64] float16.
Stage 2 (E3): a second independent B0 closed loop b (seed 1, frame 0 with seed 1) and the fast configuration closed loop
  (3 steps, gdec decoder, TAESD encode of its own previous displayed frame, plain accumulation a = 0.4); scored against B0 loop a.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from wpr import config as C
from wpr import runlog
from wpr.diffusion.methods import frame0
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.eval import metrics
from wpr.eval import references as ref
from wpr.raster import gbuffer_io as gio
from wpr.reproject.gtaa_ref import taa_plain
from wpr.reproject.reproject import reproject
from wpr.seqio import load_pack, to_raw_frame

sys.path.insert(0, str(C.REPO / "scripts"))
from decoder_eval import gdec, taesd  # noqa: E402

SEEDS = list(range(1, 11))
A_FAST = 0.4


def srgb_to_lin(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def u8(x):
    return (x[0].clamp(0, 1).permute(1, 2, 0) * 255).round().to(torch.uint8)


def sample_grid(img, grid):
    return F.grid_sample(img[None], grid[None], mode="bilinear", padding_mode="border", align_corners=False)[0]


def ensure_dists_weights():
    """DISTS_pytorch loads sys.prefix/weights.pt; on Kaggle pip does not put it there, so copy or download it."""
    import glob
    import os
    import shutil
    import urllib.request
    dst = os.path.join(sys.prefix, "weights.pt")
    if os.path.exists(dst):
        return
    cands = glob.glob("/usr/local/**/DISTS_pytorch/**/weights.pt", recursive=True) + glob.glob("/usr/local/weights.pt") + glob.glob("/usr/**/weights.pt", recursive=False)
    if cands:
        shutil.copy(cands[0], dst)
        print("DISTS weights copied from", cands[0], flush=True)
    else:
        urllib.request.urlretrieve("https://github.com/dingkeyan93/DISTS/raw/master/DISTS_pytorch/weights.pt", dst)
        print("DISTS weights downloaded", flush=True)


class Scorer:
    def __init__(self, dev):
        ensure_dists_weights()
        from DISTS_pytorch import DISTS
        self.dists = DISTS().to(dev).eval()

    @torch.no_grad()
    def __call__(self, a, b):
        a, b = a.float().clamp(0, 1), b.float().clamp(0, 1)
        return {"lpips": metrics.lpips_distance(a, b),
                "dists": float(self.dists(a, b, require_grad=False, batch_average=True)),
                "rmse": float(((srgb_to_lin(a) - srgb_to_lin(b)) ** 2).mean().sqrt())}


@torch.no_grad()
def stage1(fd, seq, conv, cfg, T, scorer, tae, out_dir):
    dev, dt = fd.device, fd.vae.dtype
    sky = cfg.get("sky_inject", "none")
    seed = cfg["seed"]
    img0, _ = frame0(fd, seq, conv, seed)
    h = quantize8(img0)
    gb_prev = seq.gb[0].to(dev)
    prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[0]), conv)["basecolor"]
    frames = [u8(h)]
    lats = [np.zeros((4, 64, 64), np.float16)]
    rows = []
    t0 = time.time()
    for t in range(1, T):
        gb_cur = seq.gb[t].to(dev)
        gbuf, base = ref.gbuffer_for(gb_cur, seq.poses[t], conv, h, prev_base, sky)
        ng0, vg0 = fd.generators(frame_seed(seed, t))
        cond0 = fd.encode_image(h, generator=vg0)
        noise0 = fd.initial_noise(ng0, *gbuf.shape[-2:])
        b0, _ = ref.sample(fd, gbuf, cond0, noise0, 10)
        row = {"frame": t}
        for s in SEEDS:
            ngs, vgs = fd.generators(frame_seed(s, t))
            conds = fd.encode_image(h, generator=vgs)
            alt, _ = ref.sample(fd, gbuf, conds, fd.initial_noise(ngs, *gbuf.shape[-2:]), 10)
            for m, v in scorer(alt, b0).items():
                row[f"f_{m}_s{s}"] = v
        k3, _ = ref.sample(fd, gbuf, cond0, noise0, 3)
        for m, v in scorer(k3, b0).items():
            row[f"k3_{m}"] = v
        for m, v in scorer(h, b0).items():
            row[f"freeze_{m}"] = v
        for m, v in scorer(ref.gaussian_blur(b0, 2.0), b0).items():
            row[f"blur_{m}"] = v
        ngf, _ = fd.generators(frame_seed(seed, t))
        condf = tae.encode(h.to(dt) * 2 - 1).latents
        latf = fd.denoise(gbuf, condf, 3, fd.initial_noise(ngf, *gbuf.shape[-2:]))
        lats.append(latf[0].float().cpu().numpy().astype(np.float16))
        rows.append(row)
        h, prev_base, gb_prev = quantize8(b0), base, gb_cur
        frames.append(u8(h))  # B0_t as 8 bit (the history of the next frame)
        if t % 10 == 0:
            print(f"stage1 t={t} elapsed {time.time() - t0:.0f}s f_lpips_s1 {row['f_lpips_s1']:.4f} k3 {row['k3_lpips']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "floors.csv", index=False)
    b0u8 = torch.stack(frames).cpu().numpy()
    np.save(out_dir / "b0a_u8.npy", b0u8)
    np.save(out_dir / "fast_lat.npy", np.stack(lats))
    return b0u8


@torch.no_grad()
def b0_loop(fd, seq, conv, cfg, T, seed):
    dev = fd.device
    sky = cfg.get("sky_inject", "none")
    img0, _ = frame0(fd, seq, conv, seed)
    h = quantize8(img0)
    gb_prev = seq.gb[0].to(dev)
    prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[0]), conv)["basecolor"]
    out = [h]
    for t in range(1, T):
        gb_cur = seq.gb[t].to(dev)
        gbuf, base = ref.gbuffer_for(gb_cur, seq.poses[t], conv, h, prev_base, sky)
        ng, vg = fd.generators(frame_seed(seed, t))
        b0, _ = ref.sample(fd, gbuf, fd.encode_image(h, generator=vg), fd.initial_noise(ng, *gbuf.shape[-2:]), 10)
        h, prev_base, gb_prev = quantize8(b0), base, gb_cur
        out.append(h)
    return out


@torch.no_grad()
def stage2(fd, seq, conv, cfg, T, tae, dec, b0a_u8, out_dir):
    """E3. b0a_u8[t] is the 8 bit B0 (loop a) frame, == quantize8(b0) up to the float to uint8 rounding used by quantize8."""
    dev, dt = fd.device, fd.vae.dtype
    sky = cfg.get("sky_inject", "none")
    seed = cfg["seed"]
    t0 = time.time()
    loop_b = b0_loop(fd, seq, conv, cfg, T, 1)
    print(f"stage2 loop b done {time.time() - t0:.0f}s", flush=True)
    img0, _ = frame0(fd, seq, conv, seed)
    h = quantize8(img0)
    gb_prev = seq.gb[0].to(dev)
    prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[0]), conv)["basecolor"]
    rows, shown = [], [u8(h)]
    for t in range(1, T):
        gb_cur = seq.gb[t].to(dev)
        gbuf, base = ref.gbuffer_for(gb_cur, seq.poses[t], conv, h, prev_base, sky)
        ng, _ = fd.generators(frame_seed(seed, t))
        cond = tae.encode(h.to(dt) * 2 - 1).latents
        lat = fd.denoise(gbuf, cond, 3, fd.initial_noise(ng, *gbuf.shape[-2:]))
        raw = dec(lat.to(dt), gbuf[:, :9].to(dt) * dec.gscale).float().clamp(0, 1)
        warp = reproject(h[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
        out = taa_plain(raw[0], sample_grid(h[0], warp.grid), warp.valid, A_FAST)[None]
        a = (torch.from_numpy(b0a_u8[t]).to(dev).permute(2, 0, 1).float() / 255)[None]
        b = loop_b[t]
        fl = metrics.lpips_distance(a, b)
        rows.append({"frame": t, "lpips_fast_b0a": metrics.lpips_distance(out, a), "lpips_fast_b0b": metrics.lpips_distance(out, b),
                     "floor_cl_a_b": fl, "lpips_raw_fast_b0a": metrics.lpips_distance(raw, a), "frac_valid": float(warp.valid.float().mean())})
        h, prev_base, gb_prev = quantize8(out), base, gb_cur
        shown.append(u8(h))
        if t % 10 == 0:
            print(f"stage2 t={t} elapsed {time.time() - t0:.0f}s fast {rows[-1]['lpips_fast_b0a']:.4f} floor {fl:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "e3.csv", index=False)
    np.save(out_dir / "fast_closed_u8.npy", torch.stack(shown).cpu().numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--trajectory", required=True)
    ap.add_argument("--dec", required=True)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--pack", default=None, help="override cfg pack (local runs)")
    ap.add_argument("--skip-e3", action="store_true")
    ap.add_argument("--skip-e1", action="store_true")
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    if args.pack:
        cfg["pack"] = args.pack
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    run_dir = runlog.new_run(f"rev_{cfg['scene']}_{args.trajectory}", dict(cfg, trajectory=args.trajectory, dec=args.dec, seeds=SEEDS, a_fast=A_FAST, frames=args.frames), args.config)
    seq = load_pack(C.REPO / cfg["pack"] / args.trajectory, n_frames=args.frames)
    T = len(seq.gb)
    scorer = Scorer(fd.device)
    tae, dec = taesd(fd), gdec(fd, args.dec)
    if not args.skip_e1:
        b0u8 = stage1(fd, seq, conv, cfg, T, scorer, tae, run_dir)
    else:
        raise SystemExit("--skip-e1 needs b0a_u8.npy; not supported in this job")
    if not args.skip_e3:
        stage2(fd, seq, conv, cfg, T, tae, dec, b0u8, run_dir)
    (run_dir / "summary.json").write_text(json.dumps({"scene": cfg["scene"], "trajectory": args.trajectory, "frames": T - 1, "gpu": torch.cuda.get_device_name(0),
                                                         "seeds": SEEDS, "dec": args.dec}, indent=1))
    print("run dir", run_dir, flush=True)


if __name__ == "__main__":
    main()
