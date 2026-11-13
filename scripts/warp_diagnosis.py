"""Diagnose first-frame warp-start error using B0 history.

Usage:
  python scripts/warp_diagnosis.py configs/p0c_warp_unaligned.yaml runs/<gate3-run-dir>
"""

import json
import sys
from pathlib import Path

import torch
import yaml

from wpr import config as C
from wpr import runlog
from wpr.diffusion.methods import frame0, gbuffer_tensor
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.diffusion.warp_start import render_oracle_start
from wpr.eval import metrics
from wpr.raster import gbuffer_io as gio
from wpr.reproject.reproject import reproject
from wpr.seqio import load_pack, to_raw_frame


def main():
    cfg_path, gate_dir = sys.argv[1:3]
    cfg = C.load_config(cfg_path)
    gate_dir = Path(gate_dir)
    gate_cfg = yaml.safe_load((gate_dir / "config.yaml").read_text())
    traj = gate_cfg["trajectory"]
    b0 = torch.load(gate_dir / "b0_outputs.pt")
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    dev = fd.device
    seq = load_pack(C.REPO / cfg["pack"] / traj, n_frames=gate_cfg["frames"])
    img0, _ = frame0(fd, seq, conv, cfg["seed"])
    run_dir = runlog.new_run("warp_diagnosis", dict(cfg, trajectory=traj, source_run=str(gate_dir)), cfg_path)
    rows = []
    for t in range(1, len(seq.gb)):
        if t not in b0:
            continue
        prev = quantize8(img0 if t == 1 else b0[t - 1].to(dev).float())
        ref = b0[t].to(dev).float()
        gb_prev = seq.gb[t - 1].to(dev)
        gb_cur = seq.gb[t].to(dev)
        prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[t - 1]), conv)["basecolor"]
        gbuf, _ = gbuffer_tensor(gb_cur, seq.poses[t], conv, prev, prev_base)
        warp = reproject(prev[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
        warp_image = warp.warped[None]
        warp_map = metrics.lpips_map(warp_image, ref)
        unwarped_lpips = metrics.lpips_distance(prev, ref)
        warp_lpips = metrics.lpips_distance(warp_image, ref)
        valid_lpips = metrics.masked_mean(warp_map, warp.valid)
        denoised, _ = render_oracle_start(
            fd, gbuf, prev, prev, 4, frame_seed(cfg["seed"], t)
        )
        rows.append({
            "frame": t,
            "unwarped_prev_lpips": unwarped_lpips,
            "warp_lpips": warp_lpips,
            "warp_valid_lpips": valid_lpips,
            "unwarped_prev_denoised_lpips": metrics.lpips_distance(denoised, ref),
        })
        if t % 20 == 1:
            print(
                f"[{traj}] frame {t}: "
                f"unwarped {unwarped_lpips:.4f} warp {warp_lpips:.4f} "
                f"valid {valid_lpips:.4f} denoised {rows[-1]['unwarped_prev_denoised_lpips']:.4f}",
                flush=True,
            )
    runlog.write_frames_csv(run_dir, rows, name="warp_diagnosis.csv")
    summary = {"method": "warp_diagnosis", "frames": len(rows)}
    for key in rows[0]:
        if key != "frame":
            vals = [r[key] for r in rows]
            summary[f"{key}_mean"] = float(sum(vals) / len(vals))
            summary[f"{key}_median"] = float(torch.tensor(vals).median())
    runlog.write_summary(run_dir, summary)
    runlog.append_index(
        run_dir, config=cfg_path, gpu=torch.cuda.get_device_name(0),
        precision=cfg["precision"], scene=cfg["scene"], trajectory=traj,
        method="warp_diagnosis", seed=cfg["seed"],
        notes="B0 temporal, warp, valid warp, and unwarped-start checks",
    )
    print(json.dumps(summary, indent=1))
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
