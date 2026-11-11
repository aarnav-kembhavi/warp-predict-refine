"""Phase 0B: seed noise floor of the 10 step baseline.

  python scripts/noise_floor.py configs/p0_hillside_sponza_fp16.yaml

Three runs over the same frames:
  A  closed loop, seed_a
  B  closed loop, seed_b                      -> A vs B: what PLAN.md asks for ("run the baseline twice
                                                 with different noise seeds"); includes accumulated divergence
  C  seed_b, but every frame conditioned on   -> A vs C: per frame seed noise with identical inputs
     A's previous output                         (the situation of the Phase 4 oracle, which compares
                                                 step counts from the same start)
Also A vs A' (seed_a repeated) to confirm the pipeline is deterministic for a fixed seed.
"""

import sys

import numpy as np
import torch

from wpr import config as C
from wpr import runlog
from wpr.diffusion.sequence import load_sequence, run_closed_loop
from wpr.eval import metrics


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return {"mean": float(x.mean()), "median": float(np.median(x)), "p10": float(np.percentile(x, 10)),
            "p90": float(np.percentile(x, 90)), "min": float(x.min()), "max": float(x.max())}


def main():
    cfg_path = sys.argv[1]
    cfg = C.load_config(cfg_path)
    nf = cfg["noise_floor"]
    steps = cfg["steps"]
    run_dir = runlog.new_run(cfg["name"] + "_noise_floor", cfg, cfg_path)
    conv = C.convention(cfg)
    seq = load_sequence(C.sequence_dir(cfg), nf["frames"], exposure=cfg["exposure"])
    fd = C.build_frame_diffuser(cfg)

    a = run_closed_loop(fd, seq, conv, steps, nf["seed_a"])
    a2 = run_closed_loop(fd, seq, conv, steps, nf["seed_a"])
    b = run_closed_loop(fd, seq, conv, steps, nf["seed_b"])
    c = run_closed_loop(fd, seq, conv, steps, nf["seed_b"], prev_images=a)

    rows = []
    for k in range(len(a)):
        rows.append({
            "frame": k,
            "lpips_closed_loop": metrics.lpips_distance(a[k], b[k]),
            "psnr_closed_loop": metrics.psnr(a[k], b[k]),
            "lpips_same_prev": metrics.lpips_distance(a[k], c[k]),
            "psnr_same_prev": metrics.psnr(a[k], c[k]),
            "lpips_repeat": metrics.lpips_distance(a[k], a2[k]),
            "max_abs_repeat": float((a[k] - a2[k]).abs().max()),
        })
    runlog.write_frames_csv(run_dir, rows)

    def col(n):
        return [r[n] for r in rows]

    # Frame 0 of run C has the same inputs as run B's frame 0 (both start from the reference image).
    summary = {
        "frames": len(rows), "steps": steps, "precision": cfg["precision"], "lpips_net": "alex",
        "seed_a": nf["seed_a"], "seed_b": nf["seed_b"],
        "closed_loop": {"lpips": stats(col("lpips_closed_loop")), "psnr": stats(col("psnr_closed_loop"))},
        "same_prev": {"lpips": stats(col("lpips_same_prev")), "psnr": stats(col("psnr_same_prev"))},
        "repeat_same_seed": {"lpips_max": float(max(col("lpips_repeat"))), "max_abs_diff": float(max(col("max_abs_repeat")))},
        "closed_loop_lpips_first10_mean": float(np.mean(col("lpips_closed_loop")[:10])),
        "closed_loop_lpips_last10_mean": float(np.mean(col("lpips_closed_loop")[-10:])),
    }
    runlog.write_summary(run_dir, summary)
    runlog.append_index(
        run_dir, config=cfg_path, gpu=torch.cuda.get_device_name(0), precision=cfg["precision"],
        scene=cfg.get("scene", ""), trajectory=cfg.get("trajectory", ""), resolution=cfg.get("resolution", ""),
        method="B0 vs B0", N_or_controller=steps, seed=f"{nf['seed_a']}/{nf['seed_b']}", mean_steps=steps,
        lpips=round(summary["closed_loop"]["lpips"]["mean"], 4), psnr=round(summary["closed_loop"]["psnr"]["mean"], 2),
        notes=f"seed noise floor; same-prev lpips mean {summary['same_prev']['lpips']['mean']:.4f}",
    )
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    main()
