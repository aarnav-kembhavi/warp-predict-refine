"""E9: closed loop ablation of the fast configuration for ONE path (docs/PREREG_CODEC.md).

  python scripts/codec_job_e9.py <config> --trajectory <name> --dec ckpt/gdec_nog.gdec [--pack <override>]

B0 loop a is recomputed (bit identical to the earlier runs); then each arm is a separate closed loop from the shared frame 0:
  A1 steps only      3 steps, SD VAE decode, SD VAE encode of the history, no accumulation
  A2 decoder only    10 steps, gdec_nog decode, SD VAE encode, no accumulation
  A3 accumulation    10 steps, SD VAE decode, SD VAE encode, accumulation a = 0.4, accumulated frame fed back (as the fast configuration)
  A4 raw feedback    fast configuration (3 steps, gdec_nog, TAESD encode, a = 0.4) but the RAW generated frame is the next history
  A5 encoder only    10 steps, SD VAE decode, TAESD encode of the history, no accumulation
Per frame the LPIPS between the displayed frame and B0 loop a is stored (q is formed offline with the E3 closed loop floor).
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

# name: (steps, cond encoder, decoder, accumulate, history fed back: "acc" = displayed frame, "raw" = raw generated frame)
ARMS = {"A1_steps": (3, "sd", "vae", False, "raw"), "A2_decoder": (10, "sd", "tiny", False, "raw"), "A3_accum": (10, "sd", "vae", True, "acc"),
        "A4_fast_rawfeedback": (3, "tae", "tiny", True, "raw"), "A5_encoder": (10, "tae", "vae", False, "raw")}
A_ACC = 0.4


def sample_grid(img, grid):
    return F.grid_sample(img[None], grid[None], mode="bilinear", padding_mode="border", align_corners=False)[0]


def u8(x):
    return (x[0].clamp(0, 1).permute(1, 2, 0) * 255).round().to(torch.uint8)


@torch.no_grad()
def b0_loop(fd, seq, conv, cfg, T):
    dev = fd.device
    sky = cfg.get("sky_inject", "none")
    seed = cfg["seed"]
    img0, _ = frame0(fd, seq, conv, seed)
    h = quantize8(img0)
    h0 = h.clone()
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
    return out, h0


@torch.no_grad()
def arm_loop(name, spec, fd, seq, conv, cfg, T, tae, dec, h0, b0):
    steps, cond_kind, dec_kind, acc, feed = spec
    dev, dt = fd.device, fd.vae.dtype
    sky = cfg.get("sky_inject", "none")
    seed = cfg["seed"]
    h, disp = h0.clone(), h0.clone()
    gb_prev = seq.gb[0].to(dev)
    prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[0]), conv)["basecolor"]
    rows = []
    t0 = time.time()
    for t in range(1, T):
        gb_cur = seq.gb[t].to(dev)
        gbuf, base = ref.gbuffer_for(gb_cur, seq.poses[t], conv, h, prev_base, sky)
        ng, vg = fd.generators(frame_seed(seed, t))
        cond = fd.encode_image(h, generator=vg) if cond_kind == "sd" else tae.encode(h.to(dt) * 2 - 1).latents
        lat = fd.denoise(gbuf, cond, steps, fd.initial_noise(ng, *gbuf.shape[-2:]))
        raw = fd.decode_latent(lat) if dec_kind == "vae" else dec(lat.to(dt), gbuf[:, :9].to(dt) * dec.gscale).float().clamp(0, 1)
        if acc:
            warp = reproject(disp[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
            out = taa_plain(raw[0], sample_grid(disp[0], warp.grid), warp.valid, A_ACC)[None]
        else:
            out = raw
        rows.append({"frame": t, "lpips_disp_b0a": metrics.lpips_distance(out, b0[t])})
        disp = quantize8(out)
        h = disp if feed == "acc" else quantize8(raw)
        prev_base, gb_prev = base, gb_cur
        if t % 25 == 0:
            print(f"{name} t={t} elapsed {time.time() - t0:.0f}s {rows[-1]['lpips_disp_b0a']:.4f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--trajectory", required=True)
    ap.add_argument("--dec", required=True)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--pack", default=None)
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    if args.pack:
        cfg["pack"] = args.pack
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    run_dir = runlog.new_run(f"codec_e9_{cfg['scene']}_{args.trajectory}", dict(cfg, trajectory=args.trajectory, dec=args.dec, arms={k: list(v) for k, v in ARMS.items()}, a_acc=A_ACC), args.config)
    seq = load_pack(C.REPO / cfg["pack"] / args.trajectory, n_frames=args.frames)
    T = len(seq.gb)
    tae, dec = taesd(fd), gdec(fd, args.dec)
    b0, h0 = b0_loop(fd, seq, conv, cfg, T)
    np.save(run_dir / "b0a_u8.npy", torch.stack([u8(x) for x in b0]).cpu().numpy())
    res = {}
    for name, spec in ARMS.items():
        rows = arm_loop(name, spec, fd, seq, conv, cfg, T, tae, dec, h0, b0)
        pd.DataFrame(rows).to_csv(run_dir / f"{name}.csv", index=False)
        res[name] = float(np.median([r["lpips_disp_b0a"] for r in rows]))
    (run_dir / "summary.json").write_text(json.dumps({"trajectory": args.trajectory, "gpu": torch.cuda.get_device_name(0), "median_lpips": res, "frames": T - 1}, indent=1))
    print("run dir", run_dir, flush=True)


if __name__ == "__main__":
    main()
