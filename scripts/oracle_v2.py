"""Step 1 / 2 / 3b of the measurement-v2 session: per frame seed floor, step effects, FREEZE, BLUR and
temporal metrics, from the same history (wpr/eval/references.py, docs/EVAL_PROTOCOL.md).

  python scripts/oracle_v2.py configs/m2_oracle_bistro_int.yaml [--trajectory fast_turn] [--frames 150]
  python scripts/oracle_v2.py --analyze runs/<dir> [runs/<dir> ...]

One run directory per trajectory: frames.csv (every raw number), contact frames as JPEG, summary.json.
--analyze prints and writes analysis.json per run: R_k distributions, oracle k at 0.5 / 1 / 2 x the
seed floor, the kill criterion check, FREEZE and BLUR placement, Spearman of every feature with oracle
k and with R_3 (95% moving block bootstrap intervals).
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from wpr.eval import references as ref


def to_u8(img):
    return (img[0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)


def run(cfg, cfg_path, traj, fd, conv, n_frames, taesd):
    from wpr import config as C
    from wpr import runlog
    from wpr.seqio import load_pack

    run_dir = runlog.new_run(f"{cfg['name']}_{traj}", dict(cfg, trajectory=traj, frames=n_frames), cfg_path)
    (run_dir / "frames").mkdir(exist_ok=True)
    seq = load_pack(C.REPO / cfg["pack"] / traj, n_frames=n_frames)
    contact = set(cfg.get("contact_frames", []))

    def on_frame(t, row, imgs):
        if t in contact:
            for k, im in imgs.items():
                Image.fromarray(to_u8(im)).save(run_dir / "frames" / f"{t:04d}_{k}.jpg", quality=92)
        if t % 10 == 0:
            print(f"[{traj}] t={t} floor {row['seed_floor']:.3f} R_k3 {row['R_k3']:.2f} freeze {row['R_freeze']:.2f} "
                  f"blur {row['R_blur']:.2f}", flush=True)

    rows = ref.measure_sequence(fd, seq, conv, cfg["seed"], cfg["seed_alt"], tuple(cfg["ks"]), n_frames,
                                cfg.get("sky_inject", "none"), taesd, on_frame)
    runlog.write_frames_csv(run_dir, rows, name="frames.csv")
    summ = analyze_rows(rows, tuple(cfg["ks"]))
    summ["gpu"] = torch.cuda.get_device_name(0)
    (run_dir / "summary.json").write_text(json.dumps(summ, indent=1))
    print(f"[{traj}] run dir: {run_dir}", flush=True)
    return run_dir


def q(x, p):
    x = [v for v in x if v == v]
    return float(np.percentile(x, p)) if x else float("nan")


def analyze_rows(rows, ks=ref.KS):
    out = {"frames": len(rows)}
    fl = [r["seed_floor"] for r in rows]
    out["seed_floor"] = {"mean": float(np.mean(fl)), "p10": q(fl, 10), "median": q(fl, 50), "p90": q(fl, 90)}
    out["R"] = {}
    for k in ks:
        rk = [r[f"R_k{k}"] for r in rows]
        out["R"][f"k{k}"] = {"p10": q(rk, 10), "median": q(rk, 50), "p90": q(rk, 90),
                             "frac_below_1": float(np.mean([v < 1 for v in rk])),
                             "step_effect_mean": float(np.mean([r[f"step_k{k}"] for r in rows]))}
    for s in ("freeze", "blur"):
        rs = [r[f"R_{s}"] for r in rows]
        out[s] = {"lpips_mean": float(np.mean([r[s] for r in rows])), "R_p10": q(rs, 10), "R_median": q(rs, 50),
                  "R_p90": q(rs, 90),
                  "passes": {f"{m}x": float(np.mean([v <= m for v in rs])) for m in ref.THRESHOLDS}}
    out["oracle"], kill = {}, True
    for m in ref.THRESHOLDS:
        ok = [ref.oracle_k(r, m, ks) for r in rows]
        vals, cnt = np.unique(ok, return_counts=True)
        top = float(cnt.max() / len(ok))
        out["oracle"][f"{m}x"] = {"hist": {int(v): int(c) for v, c in zip(vals, cnt)}, "mode_share": top,
                                  "constant": top >= 0.9}
        kill = kill and top >= 0.9
    out["kill_criterion_constant_at_all_thresholds"] = bool(kill)
    out["spearman"] = {}
    for f in ref.FEATURES:
        x = [r[f] for r in rows]
        e = {}
        for m in ref.THRESHOLDS:
            ok = [ref.oracle_k(r, m, ks) for r in rows]
            e[f"oracle_{m}x"] = [ref.spearman(x, ok), *ref.block_bootstrap_ci(x, ok)]
        r3 = [r["R_k3"] for r in rows] if "R_k3" in rows[0] else None
        if r3:
            e["R_k3"] = [ref.spearman(x, r3), *ref.block_bootstrap_ci(x, r3)]
        out["spearman"][f] = e
    out["features_not_measured"] = {"runtime_residual": "no controller in an open loop oracle"}
    temporal = {}
    for name in ("B0", "alt", "blur", "freeze"):
        temporal[name] = {"flicker": float(np.nanmean([r[f"flicker_{name}"] for r in rows])),
                          "tlpips": float(np.nanmean([r[f"tlpips_{name}"] for r in rows]))}
    temporal["base_colour_floor"] = {"flicker": float(np.nanmean([r["flicker_floor"] for r in rows]))}
    for k in ks:
        temporal[f"k{k}"] = {"flicker": float(np.nanmean([r[f"flicker_k{k}"] for r in rows]))}
    out["temporal"] = temporal
    if "taesd_vs_vae" in rows[0]:
        out["taesd_vs_vae_lpips_mean"] = float(np.mean([r["taesd_vs_vae"] for r in rows]))
    return out


def load_rows(run_dir):
    with open(Path(run_dir) / "frames.csv") as f:
        return [{k: (float(v) if v not in ("", "nan") else float("nan")) for k, v in r.items()} for r in csv.DictReader(f)]


def report(run_dir):
    rows = load_rows(run_dir)
    ks = tuple(int(c[6:]) for c in rows[0] if c.startswith("step_k"))
    a = analyze_rows(rows, ks)
    (Path(run_dir) / "analysis.json").write_text(json.dumps(a, indent=1))
    print(f"\n== {run_dir}  ({a['frames']} frames)")
    print(f"seed floor LPIPS: mean {a['seed_floor']['mean']:.4f} median {a['seed_floor']['median']:.4f} "
          f"p10 {a['seed_floor']['p10']:.4f} p90 {a['seed_floor']['p90']:.4f}")
    print("R_k = step effect / seed floor:   p10 / median / p90   frac < 1   mean step effect")
    for k, v in a["R"].items():
        print(f"  {k:4s} {v['p10']:6.2f} {v['median']:6.2f} {v['p90']:6.2f}   {v['frac_below_1']:5.2f}   {v['step_effect_mean']:.4f}")
    for s in ("freeze", "blur"):
        v = a[s]
        print(f"  {s:6s} LPIPS {v['lpips_mean']:.4f}  R median {v['R_median']:.2f} (p10 {v['R_p10']:.2f})  passes "
              + " ".join(f"{m}: {p:.2f}" for m, p in v["passes"].items()))
    for m, v in a["oracle"].items():
        print(f"  oracle k at {m}: {v['hist']}  mode share {v['mode_share']:.2f}  constant {v['constant']}")
    print(f"  KILL (constant at all three): {a['kill_criterion_constant_at_all_thresholds']}")
    print("  Spearman [rho, lo, hi]  vs oracle 0.5x | 1x | 2x | R_k3")
    for f, e in a["spearman"].items():
        print(f"  {f:22s} " + " | ".join(" ".join(f"{x:+.2f}" for x in e[c]) for c in e))
    print("  temporal (flicker / tLPIPS): " + "; ".join(f"{k} {v.get('flicker', float('nan')):.4f}/{v.get('tlpips', float('nan')):.4f}"
                                                         for k, v in a["temporal"].items()))
    if "taesd_vs_vae_lpips_mean" in a:
        print(f"  TAESD vs full VAE on B0's latent: {a['taesd_vs_vae_lpips_mean']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?")
    ap.add_argument("--trajectory", default=None)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--analyze", nargs="+", default=None)
    args = ap.parse_args()
    if args.analyze:
        for d in args.analyze:
            report(d)
        return
    from wpr import config as C

    cfg = C.load_config(args.config)
    assert cfg["precision"] == "fp16"
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    taesd = None
    if cfg.get("taesd_calibration", True):
        from diffusers import AutoencoderTiny
        taesd = AutoencoderTiny.from_pretrained("madebyollin/taesd").to(fd.device, fd.vae.dtype).eval()
    for traj in ([args.trajectory] if args.trajectory else cfg["trajectories"]):
        d = run(cfg, args.config, traj, fd, conv, args.frames or cfg["frames"], taesd)
        report(d)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
