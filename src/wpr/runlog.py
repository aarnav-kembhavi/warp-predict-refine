"""Run directories and the experiment index (PLAN.md rule 4 and Section 7).

Every experiment writes `runs/<date>_<time>_<name>/` with the config, the git commit, a per frame
CSV and a summary JSON, and appends one row to `runs/index.csv`. A run directory is never reused.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"

INDEX_COLUMNS = [
    "run_id", "date", "commit", "config", "gpu", "precision", "scene", "trajectory", "resolution",
    "method", "N_or_controller", "seed", "mean_steps", "lpips", "psnr", "ssim", "flicker",
    "ms_p50", "ms_p99", "vram_mb", "notes",
]  # fmt: skip


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", str(REPO), *args],
        capture_output=True, text=True, timeout=120, check=True,
    ).stdout.strip()  # fmt: skip


def git_commit() -> str:
    """HEAD hash, with '-dirty' appended if tracked files differ from HEAD."""
    try:
        head = _git("rev-parse", "HEAD")
        dirty = _git("status", "--porcelain", "--untracked-files=no")
        return head + ("-dirty" if dirty else "")
    except Exception as e:
        return f"unknown ({type(e).__name__})"


def new_run(name: str, config: dict, config_path: str | None = None) -> Path:
    now = dt.datetime.now()
    run_dir = RUNS / f"{now:%Y-%m-%d}_{now:%H%M%S}_{name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (run_dir / "commit.txt").write_text(git_commit() + "\n")
    if config_path:
        (run_dir / "config_path.txt").write_text(str(config_path) + "\n")
    return run_dir


def write_frames_csv(run_dir: Path, rows: list[dict], name: str = "frames.csv"):
    if not rows:
        return
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(run_dir / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def write_summary(run_dir: Path, summary: dict):
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))


def append_index(run_dir: Path, **fields):
    row = {c: "" for c in INDEX_COLUMNS}
    row.update({"run_id": run_dir.name, "date": run_dir.name[:10], "commit": (run_dir / "commit.txt").read_text().strip()})
    unknown = set(fields) - set(INDEX_COLUMNS)
    if unknown:
        raise KeyError(f"not index columns: {sorted(unknown)}")
    row.update(fields)
    index = RUNS / "index.csv"
    new = not index.exists()
    with open(index, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
