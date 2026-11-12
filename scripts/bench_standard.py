"""Run the frozen Track E standard benchmark.

Usage:
  python scripts/bench_standard.py configs/gate3_bistro_int.yaml
  python scripts/bench_standard.py configs/gate3_bistro_int.yaml --trajectory static --frames 20

The heavy frame outputs remain under ``runs/``. A compact result manifest is
written to ``results/person2/`` for review and pull requests.
"""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

from wpr import config as C
from wpr import runlog
from wpr.scripts_gate3 import run_trajectory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--trajectory", choices=("slow_forward", "fast_turn", "static"))
    parser.add_argument("--frames", type=int)
    parser.add_argument("--methods")
    args = parser.parse_args()

    cfg = C.load_config(args.config)
    if cfg["precision"] != "fp16":
        raise ValueError("the standard benchmark is fp16-only")
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    trajectories = [args.trajectory] if args.trajectory else cfg["trajectories"]
    runner_args = SimpleNamespace(
        frames=args.frames,
        resume=None,
        methods=args.methods,
    )
    run_dirs = [
        run_trajectory(cfg, args.config, trajectory, fd, conv, runner_args)
        for trajectory in trajectories
    ]

    result_id = run_dirs[0].name.rsplit("_", 1)[0] + "_standard"
    result_dir = C.REPO / "results" / "person2"
    result_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config": args.config,
        "commit": runlog.git_commit(),
        "scene": cfg["scene"],
        "trajectories": {},
        "thresholds": cfg["deltas"],
    }
    for run_dir in run_dirs:
        trajectory = run_dir.name.rsplit("_", 1)[-1]
        summaries = {}
        for summary_path in sorted(run_dir.glob("*_summary.json")):
            summaries[summary_path.stem.removesuffix("_summary")] = json.loads(summary_path.read_text())
        manifest["trajectories"][trajectory] = {
            "run_dir": str(run_dir.relative_to(C.REPO)),
            "methods": summaries,
        }
    output = result_dir / f"{result_id}.json"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite result file: {output}")
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"result manifest: {output}")


if __name__ == "__main__":
    main()
