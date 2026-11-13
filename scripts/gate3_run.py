"""PROVISIONAL Gate 3 runs (overnight Step 6): B0, B1 k, B2 N and the N = 4 ablations, closed loop, on
each trajectory of the standard pack.

  python scripts/gate3_run.py configs/gate3_bistro_int.yaml [--trajectory slow_forward] [--resume runs/<dir>]
       [--frames 150] [--methods B0,B2_N4]

One run directory per trajectory. Per method: <method>.csv with per frame metrics; frames listed in
`contact_frames` saved as PNG. B0 runs first; its outputs are the fidelity reference for every other
method (same frame, same seed). A method that raises is logged in failures.json and skipped.
"""

import argparse
import json
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from wpr import config as C
from wpr import runlog
from wpr.diffusion.methods import Method, frame0, run_method
from wpr.eval import metrics
from wpr.eval.flicker import flicker_l1
from wpr.reproject.reproject import REASON
from wpr.seqio import load_pack


def to_u8(img):
    return (img[0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)


def pct(x, q):
    x = [v for v in x if v == v]
    return float(np.percentile(x, q)) if x else float("nan")


def run_trajectory(cfg, cfg_path, traj, fd, conv, args):
    seed = cfg["seed"]
    n_frames = args.frames or cfg["frames"]
    if args.resume:
        run_dir = Path(args.resume)
    else:
        run_dir = runlog.new_run(f"{cfg['name']}_{traj}", dict(cfg, trajectory=traj, frames=n_frames), cfg_path)
    (run_dir / "frames").mkdir(exist_ok=True)
    seq = load_pack(C.REPO / cfg["pack"] / traj, n_frames=n_frames)
    img0, lat0 = frame0(fd, seq, conv, seed)
    Image.fromarray(to_u8(img0)).save(run_dir / "frames" / "frame0_shared.png")

    methods = [
        Method(
            m["name"], m["kind"], m["steps"], m.get("mode", ""),
            float(m.get("anchor_strength", 0.0)), bool(m.get("anchor_valid", True)),
            float(m.get("start_blend", 1.0)),
            m.get("anchor_start_index"),
            float(m.get("controllora_scale", 1.0)),
            m.get("condition", "previous"),
            bool(m.get("deterministic_start", False)),
            m.get("keyframe_interval"),
        )
        for m in cfg["methods"]
    ]
    if args.methods:
        keep = set(args.methods.split(","))
        methods = [m for m in methods if m.name in keep or m.name == "B0"]
    failures = json.loads((run_dir / "failures.json").read_text()) if (run_dir / "failures.json").exists() else {}

    b0_out = {}
    b0_csv = run_dir / "B0.csv"
    if b0_csv.exists() and (run_dir / "b0_outputs.pt").exists():
        b0_out = torch.load(run_dir / "b0_outputs.pt")
    deltas = cfg["deltas"]
    for m in methods:
        csv_path = run_dir / f"{m.name}.csv"
        if csv_path.exists() and (m.name != "B0" or b0_out):
            print(f"[{traj}] {m.name}: already done, skipping", flush=True)
            continue
        rows = []

        def on_frame(t, image, latent, warp, dt):
            if m.name == "B0":
                b0_out[t] = image.half().cpu()
                ref = image
            else:
                ref = b0_out[t].to(image.device).float()
            fid = metrics.fidelity(image, ref, warp.valid)
            vis = warp.valid
            rows.append({
                "frame": t, "method": m.name, "steps": m.steps, "seconds": dt,
                **fid,
                "flicker_l1": flicker_l1(image, warp.warped, vis),
                "frac_oob": float((warp.reason == REASON["out_of_bounds"]).float().mean()),
                "frac_disoccluded": float((warp.reason == REASON["disoccluded"]).float().mean()),
                "frac_normal_fail": float((warp.reason == REASON["normal"]).float().mean()),
                "frac_color_fail": float((warp.reason == REASON["color"]).float().mean()),
                "frac_sky": float((warp.reason == REASON["sky"]).float().mean()),
                "motion_mean": float(warp.motion[~(warp.reason == REASON["sky"])].mean()),
                "motion_p95": float(torch.quantile(warp.motion[~(warp.reason == REASON["sky"])].float()[::7], 0.95)),
                "spec_risk_mean_valid": metrics.masked_mean(warp.spec_risk, vis),
                "depth_edge_density": float((warp.depth_grad > 0.05).float().mean()),
            })
            if t in cfg["contact_frames"]:
                Image.fromarray(to_u8(image)).save(run_dir / "frames" / f"{m.name}_{t:04d}.png")

        try:
            print(f"[{traj}] {m.name}: running", flush=True)
            run_method(fd, seq, conv, m, seed, img0, lat0, on_frame=on_frame, n_frames=n_frames)
        except Exception as e:  # log, skip, keep going (overnight rule)
            failures[m.name] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            (run_dir / "failures.json").write_text(json.dumps(failures, indent=1))
            print(f"[{traj}] {m.name}: FAILED {e}", flush=True)
            torch.cuda.empty_cache()
            continue
        runlog.write_frames_csv(run_dir, rows, name=f"{m.name}.csv")
        if m.name == "B0":
            torch.save(b0_out, run_dir / "b0_outputs.pt")
        lp = [r["lpips"] for r in rows]
        secs = [r["seconds"] for r in rows[2:]]  # frames 1 and 2 are warm up
        summ = {
            "method": m.name, "kind": m.kind, "steps": m.steps, "mode": m.mode, "frames": len(rows),
            "lpips_mean": float(np.mean(lp)), "lpips_median": pct(lp, 50),
            "frac_frames_within_delta_primary": float(np.mean([v <= deltas["primary"] for v in lp])),
            "frac_frames_within_delta_strict": float(np.mean([v <= deltas["strict"] for v in lp])),
            "psnr_mean": float(np.mean([r["psnr"] for r in rows if r["psnr"] != float("inf")] or [float("inf")])),
            "ssim_mean": float(np.mean([r["ssim"] for r in rows])),
            "lpips_valid_mean": float(np.nanmean([r["lpips_valid"] for r in rows])),
            "lpips_invalid_mean": float(np.nanmean([r["lpips_invalid"] for r in rows])),
            "flicker_mean": float(np.nanmean([r["flicker_l1"] for r in rows])),
            "ms_p50": pct(secs, 50) * 1e3, "ms_p99": pct(secs, 99) * 1e3,
        }
        (run_dir / f"{m.name}_summary.json").write_text(json.dumps(summ, indent=1))
        runlog.append_index(
            run_dir, config=cfg_path, gpu=torch.cuda.get_device_name(0), precision=cfg["precision"],
            scene=cfg["scene"], trajectory=traj, resolution=cfg["resolution"], method=m.name,
            N_or_controller=m.steps, seed=seed, mean_steps=m.steps, lpips=round(summ["lpips_mean"], 4),
            psnr=round(summ["psnr_mean"], 2), ssim=round(summ["ssim_mean"], 4), flicker=round(summ["flicker_mean"], 5),
            ms_p50=round(summ["ms_p50"], 1), ms_p99=round(summ["ms_p99"], 1),
            vram_mb=round(torch.cuda.max_memory_reserved() / 2**20), notes="PROVISIONAL gate3 overnight",
        )
        print(f"[{traj}] {m.name}: lpips mean {summ['lpips_mean']:.4f} within0.126 {summ['frac_frames_within_delta_primary']:.2f} "
              f"within0.063 {summ['frac_frames_within_delta_strict']:.2f} flicker {summ['flicker_mean']:.4f} "
              f"ms p50 {summ['ms_p50']:.0f}", flush=True)
    print(f"[{traj}] run dir: {run_dir}", flush=True)
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--trajectory", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--methods", default=None)
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    assert cfg["precision"] == "fp16"
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    trajs = [args.trajectory] if args.trajectory else cfg["trajectories"]
    for traj in trajs:
        run_trajectory(cfg, args.config, traj, fd, conv, args)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
