"""E6: relative latency of the fast stack vs B0 on a Kaggle T4 (docs/PREREG_REVISION.md). T4 numbers only, never compared with the 3070.

  python scripts/revision_t4_latency.py configs/m2_speed.yaml --dec ckpt/gdec_nog.gdec

Interior fast_turn, closed loop, 149 frames per pass, 20 warm up dropped, 129 timed, passes alternate B0, fast, B0, fast.
Fast stack: 3 steps, TAESD encode of the previous displayed frame, gdec_nog decode, plain accumulation a = 0.4 (eager).
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from wpr import config as C
from wpr import runlog
from wpr.diffusion.methods import frame0
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.eval import references as ref
from wpr.raster import gbuffer_io as gio
from wpr.reproject.gtaa_ref import taa_plain
from wpr.reproject.reproject import reproject
from wpr.seqio import load_pack, to_raw_frame

sys.path.insert(0, str(C.REPO / "scripts"))
from decoder_eval import gdec, taesd  # noqa: E402


def sample_grid(img, grid):
    return F.grid_sample(img[None], grid[None], mode="bilinear", padding_mode="border", align_corners=False)[0]


@torch.no_grad()
def one_pass(fd, seq, conv, kind, seed, tae, dec):
    dev, dt = fd.device, fd.vae.dtype
    img0, _ = frame0(fd, seq, conv, seed)
    h = quantize8(img0)
    gb_prev = seq.gb[0].to(dev)
    prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[0]), conv)["basecolor"]
    ms = []
    for t in range(1, len(seq.gb)):
        gb_cur = seq.gb[t].to(dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gbuf, base = ref.gbuffer_for(gb_cur, seq.poses[t], conv, h, prev_base, "none")
        ng, vg = fd.generators(frame_seed(seed, t))
        if kind == "B0":
            out, _ = ref.sample(fd, gbuf, fd.encode_image(h, generator=vg), fd.initial_noise(ng, *gbuf.shape[-2:]), 10)
        else:
            lat = fd.denoise(gbuf, tae.encode(h.to(dt) * 2 - 1).latents, 3, fd.initial_noise(ng, *gbuf.shape[-2:]))
            raw = dec(lat.to(dt), gbuf[:, :9].to(dt) * dec.gscale).float().clamp(0, 1)
            warp = reproject(h[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
            out = taa_plain(raw[0], sample_grid(h[0], warp.grid), warp.valid, 0.4)[None]
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) * 1000)
        h, prev_base, gb_prev = quantize8(out), base, gb_cur
    return ms[20:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--dec", required=True)
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    seq = load_pack(C.REPO / cfg["pack"] / "fast_turn", n_frames=150)
    tae, dec = taesd(fd), gdec(fd, args.dec)
    run_dir = runlog.new_run("rev_e6_t4_latency", dict(cfg, dec=args.dec), args.config)
    res = {"gpu": torch.cuda.get_device_name(0), "passes": []}
    for kind in ("B0", "fast", "B0", "fast"):
        ms = one_pass(fd, seq, conv, kind, cfg["seed"], tae, dec)
        res["passes"].append({"kind": kind, "n": len(ms), "p50": float(np.median(ms)), "p99": float(np.percentile(ms, 99))})
        print(res["passes"][-1], flush=True)
    b0 = [p["p50"] for p in res["passes"] if p["kind"] == "B0"]
    fa = [p["p50"] for p in res["passes"] if p["kind"] == "fast"]
    res["ratio_pairs"] = [b / f for b, f in zip(b0, fa)]
    res["ratio_median"] = float(np.median(res["ratio_pairs"]))
    (run_dir / "latency_t4.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
