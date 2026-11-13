"""Run C: pass B0's current frame through the warp resampler with zero motion.

Usage:
  python scripts/oracle_resample.py configs/p0c_warp_unaligned.yaml runs/<gate3-run-dir>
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
    run_dir = runlog.new_run("oracle_resample", dict(cfg, trajectory=traj, source_run=str(gate_dir)), cfg_path)
    rows = []
    for t in range(1, len(seq.gb)):
        if t not in b0:
            continue
        ref = b0[t].to(dev).float()
        prev = quantize8(img0 if t == 1 else b0[t - 1].to(dev).float())
        gb_cur = seq.gb[t].to(dev)
        base_cur = gio.to_fd_channels(to_raw_frame(gb_cur, seq.poses[t]), conv)["basecolor"]
        gbuf, _ = gbuffer_tensor(gb_cur, seq.poses[t], conv, prev, base_cur)
        identity = reproject(
            ref[0], gb_cur, gb_cur, seq.poses[t], seq.poses[t], seq.K
        )
        image, _ = render_oracle_start(
            fd, gbuf, prev, identity.warped[None], 4, frame_seed(cfg["seed"], t)
        )
        rows.append({
            "frame": t,
            "lpips": metrics.lpips_distance(image, ref),
            "psnr": metrics.psnr(image, ref),
            "ssim": metrics.ssim(image, ref),
        })
        if t % 20 == 1:
            print(f"[{traj}] frame {t}: LPIPS {rows[-1]['lpips']:.4f}", flush=True)
    runlog.write_frames_csv(run_dir, rows, name="oracle_resample.csv")
    vals = [r["lpips"] for r in rows]
    summary = {
        "method": "oracle_resample_N4",
        "frames": len(rows),
        "lpips_mean": float(sum(vals) / len(vals)),
        "lpips_median": float(torch.tensor(vals).median()),
        "psnr_mean": float(sum(r["psnr"] for r in rows) / len(rows)),
        "ssim_mean": float(sum(r["ssim"] for r in rows) / len(rows)),
    }
    runlog.write_summary(run_dir, summary)
    runlog.append_index(
        run_dir, config=cfg_path, gpu=torch.cuda.get_device_name(0),
        precision=cfg["precision"], scene=cfg["scene"], trajectory=traj,
        method="oracle_resample_N4", seed=cfg["seed"],
        notes="B0 current frame through zero-motion reprojection sampler",
    )
    print(json.dumps(summary, indent=1))
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
