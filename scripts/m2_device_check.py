"""Robustness check: does the render device (local CUDA vs Kaggle CPU Blender) matter? Not part of the preregistered verdict.

  python scripts/m2_device_check.py features <local pack> <cpu pack> <n_frames>
      the 3 preregistered features (+ the others in references.FEATURES) per frame t = 1..n-1 for both sources with
      identical code: Spearman/Pearson correlation and max abs difference per feature. Light, runs on CPU.
  python scripts/m2_device_check.py lpips <local pack> <cpu pack> <config> <n_frames>
      FrameDiffuser (B0, 10 steps, seed 0) on frames 1..n-1 with the SAME history (the local source's own closed loop
      output, shown to both) and the same per frame noise: LPIPS(out_local, out_cpu) next to the seed floor
      (LPIPS(out_local seed 0, out_local seed 1), same history), per frame. Needs the GPU (Kaggle).
"""
import json
import sys

import numpy as np
import torch

from wpr import runlog
from wpr.eval import metrics
from wpr.eval import references as ref
from wpr.reproject.reproject import reproject
from wpr.seqio import load_pack


def features(pa, pb, n):
    sa, sb = load_pack(pa, n_frames=n), load_pack(pb, n_frames=n)
    n = min(len(sa.gb), len(sb.gb), n)
    rows = []
    for t in range(1, n):
        r = {"frame": t}
        for tag, s in (("local", sa), ("cpu", sb)):
            w = reproject(torch.zeros(3, *s.gb[t].depth.shape), s.gb[t - 1], s.gb[t], s.poses[t - 1], s.poses[t], s.K)
            for k, v in ref.frame_features(w, s.poses[t - 1], s.poses[t]).items():
                r[f"{k}__{tag}"] = v
        rows.append(r)
    out = {}
    for f in ref.FEATURES:
        x = np.array([r[f"{f}__local"] for r in rows])
        y = np.array([r[f"{f}__cpu"] for r in rows])
        out[f] = {"spearman": ref.spearman(x, y),
                  "pearson": float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan"),
                  "max_abs_diff": float(np.abs(x - y).max()), "mean_abs_diff": float(np.abs(x - y).mean()),
                  "range_local": [float(x.min()), float(x.max())]}
        print(f"{f:22s} spearman {out[f]['spearman']:+.4f} pearson {out[f]['pearson']:+.4f} "
              f"max|d| {out[f]['max_abs_diff']:.3e} mean|d| {out[f]['mean_abs_diff']:.3e} local range {out[f]['range_local']}")
    d = runlog.new_run("m2_device_check_features", {"local": str(pa), "cpu": str(pb), "frames": n})
    runlog.write_frames_csv(d, rows)
    (d / "summary.json").write_text(json.dumps(out, indent=1))
    print("run dir:", d)


@torch.no_grad()
def lpips_check(pa, pb, cfg_path, n):
    from wpr import config as C
    from wpr.diffusion.methods import frame0
    from wpr.diffusion.sequence import frame_seed, quantize8
    from wpr.raster import gbuffer_io as gio_
    from wpr.seqio import to_raw_frame

    cfg = C.load_config(cfg_path)
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    dev = fd.device
    sa, sb = load_pack(pa, n_frames=n), load_pack(pb, n_frames=n)
    seed, alt = cfg["seed"], cfg["seed_alt"]
    img0, _ = frame0(fd, sa, conv, seed)
    h = quantize8(img0)  # history: the local source's own closed loop output, shown to both sources
    prev_base = gio_.to_fd_channels(to_raw_frame(sa.gb[0].to(dev), sa.poses[0]), conv)["basecolor"]
    rows = []
    for t in range(1, n):
        gbs = []
        for s in (sa, sb):
            g, base = ref.gbuffer_for(s.gb[t].to(dev), s.poses[t], conv, h, prev_base, cfg.get("sky_inject", "none"))
            gbs.append((g, base))
        ng, vg = fd.generators(frame_seed(seed, t))
        ng1, vg1 = fd.generators(frame_seed(alt, t))
        cond = fd.encode_image(h, generator=vg)
        noise = fd.initial_noise(ng, *gbs[0][0].shape[-2:])
        out_a, _ = ref.sample(fd, gbs[0][0], cond, noise, 10)
        out_b, _ = ref.sample(fd, gbs[1][0], cond, noise, 10)
        cond1 = fd.encode_image(h, generator=vg1)
        alt_a, _ = ref.sample(fd, gbs[0][0], cond1, fd.initial_noise(ng1, *gbs[0][0].shape[-2:]), 10)
        d_dev = metrics.lpips_distance(out_b, out_a)
        floor = metrics.lpips_distance(alt_a, out_a)
        rows.append({"frame": t, "lpips_local_vs_cpu": d_dev, "seed_floor": floor,
                     "ratio": d_dev / floor if floor > 0 else float("nan"),
                     "psnr_local_vs_cpu": metrics.psnr(out_b, out_a)})
        print(f"t={t} device LPIPS {d_dev:.4f}  seed floor {floor:.4f}  ratio {rows[-1]['ratio']:.3f}", flush=True)
        h, prev_base = quantize8(out_a), gbs[0][1]  # closed loop on the local source
    r = np.array([x["ratio"] for x in rows])
    summ = {"frames": len(rows), "ratio_median": float(np.median(r)), "ratio_max": float(r.max()),
            "device_lpips_mean": float(np.mean([x["lpips_local_vs_cpu"] for x in rows])),
            "seed_floor_mean": float(np.mean([x["seed_floor"] for x in rows]))}
    d = runlog.new_run("m2_device_check_lpips", {"local": str(pa), "cpu": str(pb), "config": cfg_path, "frames": n})
    runlog.write_frames_csv(d, rows)
    (d / "summary.json").write_text(json.dumps(summ, indent=1))
    print(summ, flush=True)
    print("run dir:", d, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "features":
        features(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        lpips_check(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
