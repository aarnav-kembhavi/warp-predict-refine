"""Phase 0B: per stage timing of the unmodified 10 step baseline.

  python scripts/profile_baseline.py configs/p0_hillside_sponza_fp16.yaml

Protocol (PLAN.md "Laptop timing hygiene"): warm up frames discarded, median and p99 over the
timed frames, GPU temperature recorded at start and end. Two passes are run:
  1. instrumented: torch.cuda.synchronize() around every stage -> stage breakdown, t_fixed, t_step, f
  2. uninstrumented: one synchronize per frame -> end to end frame time
Frames are preloaded on the GPU; nothing in the timed path touches the CPU or disk.
"""

import sys
import time

import numpy as np
import torch

from wpr import config as C
from wpr import runlog
from wpr.diffusion.profiler import STEP_STAGES, StageTimer, gpu_status, split_fixed_and_step
from wpr.diffusion.sequence import load_sequence, run_closed_loop


def ping_pong(n_source: int, n_total: int) -> list[int]:
    """0..n-1, n-2..1, 0.. so that consecutive entries are always neighbouring frames."""
    period = list(range(n_source)) + list(range(n_source - 2, 0, -1))
    return [period[i % len(period)] for i in range(n_total)]


def pct(x, q):
    return float(np.percentile(np.asarray(x), q))


def main():
    cfg_path = sys.argv[1]
    cfg = C.load_config(cfg_path)
    tcfg = cfg["timing"]
    warm, timed = tcfg["warmup_frames"], tcfg["timed_frames"]
    steps = cfg["steps"]
    run_dir = runlog.new_run(cfg["name"] + "_profile", cfg, cfg_path)
    conv = C.convention(cfg)

    seq = load_sequence(C.sequence_dir(cfg), cfg["frames"], exposure=cfg["exposure"])
    fd = C.build_frame_diffuser(cfg)
    idxs = ping_pong(len(seq.raw), warm + timed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    status_start = gpu_status()

    # Pass 1: instrumented.
    timer = StageTimer(enabled=True)
    totals = []
    t_last = [None]

    def on_frame_inst(k, i, image):
        torch.cuda.synchronize()
        now = time.perf_counter()
        totals.append(now - t_last[0])
        t_last[0] = now

    torch.cuda.synchronize()
    t_last[0] = time.perf_counter()
    run_closed_loop(fd, seq, conv, steps, cfg["seed"], frame_indices=idxs, timer=timer, on_frame=on_frame_inst)
    status_mid = gpu_status()

    # Pass 2: uninstrumented end to end.
    e2e = []
    t_last[0] = None

    def on_frame_e2e(k, i, image):
        torch.cuda.synchronize()
        now = time.perf_counter()
        e2e.append(now - t_last[0])
        t_last[0] = now

    torch.cuda.synchronize()
    t_last[0] = time.perf_counter()
    run_closed_loop(fd, seq, conv, steps, cfg["seed"], frame_indices=idxs, on_frame=on_frame_e2e)
    status_end = gpu_status()

    recs = timer.frames[warm:]
    totals = totals[warm:]
    e2e = e2e[warm:]
    stages = sorted({k for r in recs for k in r if k != "steps"})

    rows = []
    for j, r in enumerate(recs):
        fixed, step = split_fixed_and_step(r, steps)
        row = {"frame": j, "source_frame": idxs[warm + j], "steps": steps}
        row.update({f"{s}_ms": r.get(s, 0.0) * 1e3 for s in stages})
        row.update({"t_fixed_ms": fixed * 1e3, "t_step_ms": step * 1e3, "total_instrumented_ms": totals[j] * 1e3,
                    "total_uninstrumented_ms": e2e[j] * 1e3})
        rows.append(row)
    runlog.write_frames_csv(run_dir, rows)

    def col(name):
        return [r[name] for r in rows]

    t_fixed = pct(col("t_fixed_ms"), 50)
    t_step = pct(col("t_step_ms"), 50)
    f = t_fixed / (t_fixed + steps * t_step)
    summary = {
        "precision": cfg["precision"],
        "steps": steps,
        "warmup_frames": warm,
        "timed_frames": len(rows),
        "gpu": torch.cuda.get_device_name(0),
        "stage_ms_median": {s: pct(col(f"{s}_ms"), 50) for s in stages},
        "stage_ms_p99": {s: pct(col(f"{s}_ms"), 99) for s in stages},
        "per_step_ms_median": {s: pct(col(f"{s}_ms"), 50) / steps for s in STEP_STAGES},
        "t_fixed_ms": t_fixed,
        "t_step_ms": t_step,
        "f_fixed_fraction": f,
        "speedup_ceiling_at_3_steps": (t_fixed + steps * t_step) / (t_fixed + 3 * t_step),
        "frame_ms_instrumented_p50": pct(totals, 50) * 1e3,
        "frame_ms_instrumented_p99": pct(totals, 99) * 1e3,
        "frame_ms_uninstrumented_p50": pct(e2e, 50) * 1e3,
        "frame_ms_uninstrumented_p99": pct(e2e, 99) * 1e3,
        "stage_sum_vs_total_ms": [t_fixed + steps * t_step, pct(totals, 50) * 1e3],
        "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
        "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 2**20,
        "gpu_status_start": status_start,
        "gpu_status_after_instrumented": status_mid,
        "gpu_status_end": status_end,
        "torch": torch.__version__,
    }
    runlog.write_summary(run_dir, summary)
    runlog.append_index(
        run_dir, config=cfg_path, gpu=summary["gpu"], precision=cfg["precision"], scene=cfg.get("scene", ""),
        trajectory=cfg.get("trajectory", ""), resolution=cfg.get("resolution", ""), method="B0", N_or_controller=steps,
        seed=cfg["seed"], mean_steps=steps, ms_p50=round(summary["frame_ms_uninstrumented_p50"], 1),
        ms_p99=round(summary["frame_ms_uninstrumented_p99"], 1), vram_mb=round(summary["peak_vram_reserved_mb"]),
        notes=f"profile; f={f:.3f}; temp {status_start.get('temp_c')}->{status_end.get('temp_c')} C",
    )
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    main()
