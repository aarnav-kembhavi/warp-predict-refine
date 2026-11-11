"""PROVISIONAL oracle preview (overnight Step 7).

  python scripts/oracle_preview.py configs/gate3_bistro_int.yaml runs/<gate3 slow_forward dir> [more dirs] [--stride 2]

For each frame t (every `stride`-th, from 1): previous frame = the B0 output of frame t-1 from the Gate 3
run (B0 is closed loop, so this is the baseline's own history). Warp it into frame t, then run warp start
(pixel, aligned conditioning) with N in {2, 4, 6, 8, 10} from that same start and the same seed, and
store LPIPS of each against the B0 output of frame t (the 10 step reference). N = 10 is the full
schedule from pure noise with aligned conditioning. Labels: smallest N whose LPIPS <= delta, for each
delta; frames where no N qualifies are labelled ">10".

Also stores the geometry features of the warp (fraction valid, disoccluded, out of bounds, motion) and
reports their Spearman correlation with the oracle N per trajectory.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import spearmanr

from wpr import config as C
from wpr import runlog
from wpr.diffusion.methods import frame0, gbuffer_tensor
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.diffusion.warp_start import fill_invalid, render_warp_start
from wpr.eval import metrics
from wpr.raster import gbuffer_io as gio
from wpr.reproject.reproject import REASON, reproject
from wpr.seqio import load_pack, to_raw_frame

NS = (2, 4, 6, 8, 10)


def label(lp: dict, delta: float):
    for n in NS:
        if lp[n] <= delta:
            return n
    return 12  # stands for ">10"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("gate3_dirs", nargs="+")
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    conv = C.convention(cfg)
    deltas = cfg["deltas"]
    fd = C.build_frame_diffuser(cfg)
    dev = fd.device
    seed = cfg["seed"]
    run_dir = runlog.new_run("oracle_preview", dict(cfg, stride=args.stride, gate3_dirs=args.gate3_dirs), args.config)
    report = {}
    for gdir in map(Path, args.gate3_dirs):
        gcfg = yaml.safe_load((gdir / "config.yaml").read_text())
        traj = gcfg["trajectory"]
        b0 = torch.load(gdir / "b0_outputs.pt")
        seq = load_pack(C.REPO / cfg["pack"] / traj, n_frames=gcfg["frames"])
        img0, _ = frame0(fd, seq, conv, seed)
        rows = []
        for t in range(1, len(seq.gb), args.stride):
            if t not in b0:
                continue
            prev = quantize8(img0 if t == 1 else b0[t - 1].to(dev).float())
            ref = b0[t].to(dev).float()
            gb_prev, gb_cur = seq.gb[t - 1].to(dev), seq.gb[t].to(dev)
            base_prev = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[t - 1]), conv)["basecolor"]
            gbuf, base_disp = gbuffer_tensor(gb_cur, seq.poses[t], conv, prev, base_prev)
            warp = reproject(prev[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
            filled = fill_invalid(warp.warped, warp.valid, base_disp)[None]
            lp = {}
            for n in NS:
                img, _ = render_warp_start(fd, gbuf, prev, n, frame_seed(seed, t), "pixel_aligned", warped_filled=filled)
                lp[n] = metrics.lpips_distance(img, ref)
            notsky = warp.reason != REASON["sky"]
            row = {"frame": t, **{f"lpips_N{n}": lp[n] for n in NS},
                   "oracle_N_primary": label(lp, deltas["primary"]), "oracle_N_strict": label(lp, deltas["strict"]),
                   "frac_valid": float(warp.valid.float().mean()),
                   "frac_disoccluded": float((warp.reason == REASON["disoccluded"]).float().mean()),
                   "frac_oob": float((warp.reason == REASON["out_of_bounds"]).float().mean()),
                   "motion_mean": float(warp.motion[notsky].mean()),
                   "motion_p95": float(torch.quantile(warp.motion[notsky].float()[::7], 0.95))}
            rows.append(row)
            if t % 20 == 1:
                print(f"[{traj}] frame {t}: " + " ".join(f"N{n}={lp[n]:.3f}" for n in NS), flush=True)
        df = pd.DataFrame(rows)
        runlog.write_frames_csv(run_dir, rows, name=f"oracle_{traj}.csv")
        rep = {"frames": len(df)}
        for dname in ("primary", "strict"):
            col = df[f"oracle_N_{dname}"]
            dist = {(">10" if n == 12 else str(n)): float((col == n).mean()) for n in (*NS, 12)}
            corr = {}
            for feat in ("frac_valid", "frac_disoccluded", "frac_oob", "motion_mean", "motion_p95"):
                if df[feat].nunique() > 1 and col.nunique() > 1:
                    r, p = spearmanr(df[feat], col)
                    corr[feat] = {"spearman": float(r), "p": float(p)}
                else:
                    corr[feat] = {"spearman": None, "note": "constant feature or label"}
            rep[dname] = {"delta": deltas[dname], "distribution": dist, "frac_N8_or_more": float((col >= 8).mean()),
                          "spearman": corr}
        rep["lpips_mean_by_N"] = {str(n): float(df[f"lpips_N{n}"].mean()) for n in NS}
        report[traj] = rep
        print(json.dumps({traj: rep}, indent=1), flush=True)
        (run_dir / "report.json").write_text(json.dumps(report, indent=1))
    runlog.write_summary(run_dir, report)
    runlog.append_index(run_dir, config=args.config, gpu=torch.cuda.get_device_name(0), precision=cfg["precision"],
                        scene=cfg["scene"], method="oracle_preview", seed=seed, notes=f"PROVISIONAL stride {args.stride}")
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
