"""Phase 0C: run the baseline under one-at-a-time convention perturbations.

  python scripts/perturb_conventions.py configs/p0c_perturbations.yaml [variant ...]

For each variant: a run directory with the resolved config, the output frames, and the LPIPS / PSNR
of each output against the exposure matched Cycles render of the same frame. The Cycles image is
NOT ground truth for FrameDiffuser (different lighting model); it is only a same-geometry reference
that lets variants be ranked by how much scene structure survives. The human judges plausibility.
"""

import copy
import sys

import numpy as np
import torch
from PIL import Image

from wpr import config as C
from wpr import runlog
from wpr.diffusion.sequence import load_sequence, run_closed_loop
from wpr.eval import metrics
from wpr.raster import gbuffer_io as gio

sys.path.insert(0, str(C.REPO / "scripts"))
from run_sequence import apply_overrides, to_u8  # noqa: E402


def main():
    sweep_path = sys.argv[1]
    only = set(sys.argv[2:])
    import yaml

    with open(sweep_path) as f:
        sweep = yaml.safe_load(f)
    base = C.load_config(str(C.REPO / sweep["base"]))
    base["frames"] = sweep["frames"]

    seq = None
    fd = None
    fd_key = None
    results = []
    for vname, overrides in sweep["variants"].items():
        if only and vname not in only:
            continue
        cfg = copy.deepcopy(base)
        apply_overrides(cfg, [f"{k}={v!r}" if isinstance(v, str) else f"{k}={v}" for k, v in overrides.items()])
        cfg["variant"] = vname
        run_dir = runlog.new_run(f"p0c_{vname}", cfg, sweep_path)
        conv = C.convention(cfg)
        if seq is None:
            seq = load_sequence(C.sequence_dir(cfg), cfg["frames"], exposure=cfg["exposure"])
        key = (cfg["env"], cfg["prompt"], cfg["precision"])
        if key != fd_key:
            del fd
            torch.cuda.empty_cache()
            fd = C.build_frame_diffuser(cfg)
            fd_key = key

        outputs = run_closed_loop(fd, seq, conv, cfg["steps"], cfg["seed"])
        (run_dir / "frames").mkdir()
        rows = []
        for k, img in enumerate(outputs):
            Image.fromarray(to_u8(img[0])).save(run_dir / "frames" / f"frame_{k:04d}.png")
            ref = gio.linear_to_srgb(seq.raw[k]["final"] * seq.exposure).permute(2, 0, 1)[None]
            rows.append({"frame": k, "lpips_vs_cycles": metrics.lpips_distance(img, ref), "psnr_vs_cycles": metrics.psnr(img, ref)})
        runlog.write_frames_csv(run_dir, rows)
        lp = float(np.mean([r["lpips_vs_cycles"] for r in rows[1:]]))
        ps = float(np.mean([r["psnr_vs_cycles"] for r in rows[1:]]))
        summary = {"variant": vname, "overrides": overrides, "frames": len(rows), "convention": conv.__dict__,
                   "lpips_vs_cycles_mean_frames1plus": lp, "psnr_vs_cycles_mean_frames1plus": ps,
                   "lpips_vs_cycles_frame0": rows[0]["lpips_vs_cycles"], "lpips_vs_cycles_last": rows[-1]["lpips_vs_cycles"],
                   "note": "Cycles render is a same-geometry proxy, not ground truth"}
        runlog.write_summary(run_dir, summary)
        runlog.append_index(
            run_dir, config=sweep_path, gpu=torch.cuda.get_device_name(0), precision=cfg["precision"],
            scene=cfg.get("scene", ""), trajectory=cfg.get("trajectory", ""), resolution=cfg.get("resolution", ""),
            method="B0", N_or_controller=cfg["steps"], seed=cfg["seed"], mean_steps=cfg["steps"],
            lpips=round(lp, 4), psnr=round(ps, 2), notes=f"0C perturbation {vname}; metrics are vs Cycles proxy",
        )
        results.append((vname, lp, ps, rows[-1]["lpips_vs_cycles"], run_dir.name))
        print(f"{vname:20s} lpips_vs_cycles={lp:.4f} psnr={ps:.2f} last_frame_lpips={rows[-1]['lpips_vs_cycles']:.4f}  {run_dir.name}", flush=True)

    print("\nranked by LPIPS vs Cycles proxy (lower = more structure kept):")
    for r in sorted(results, key=lambda x: x[1]):
        print(f"  {r[0]:20s} {r[1]:.4f}  psnr {r[2]:.2f}  {r[4]}")


if __name__ == "__main__":
    main()
