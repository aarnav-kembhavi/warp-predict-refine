"""Per stage GPU timing.

`StageTimer.stage(name)` brackets a region with `torch.cuda.synchronize()` so the measured time is
the time of the work inside it, not of whatever was still queued. With `enabled=False` it does
nothing (no synchronisation either), so the same code path can be timed end to end.
"""

from __future__ import annotations

import subprocess
import time
from collections import defaultdict
from contextlib import contextmanager

import torch

# Stages that run once per denoising step. Everything else is fixed per frame cost.
STEP_STAGES = ("controlnet", "unet", "scheduler")


class StageTimer:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.frames: list[dict] = []
        self._cur: dict | None = None

    def begin_frame(self):
        self._cur = defaultdict(float)

    def end_frame(self, **extra):
        rec = dict(self._cur)
        rec.update(extra)
        self.frames.append(rec)
        self._cur = None

    @contextmanager
    def stage(self, name: str):
        if not self.enabled or self._cur is None:
            yield
            return
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            self._cur[name] += time.perf_counter() - t0


def split_fixed_and_step(rec: dict, steps: int) -> tuple[float, float]:
    """(t_fixed, t_step) in seconds for one frame record."""
    step_total = sum(rec.get(s, 0.0) for s in STEP_STAGES)
    fixed = sum(v for k, v in rec.items() if k not in STEP_STAGES and k not in ("total", "steps"))
    return fixed, step_total / steps


def gpu_status() -> dict:
    """Temperature, memory and power from nvidia-smi (call outside timed regions)."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,memory.used,power.draw,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
        t, m, p, u = [x.strip() for x in out.split(",")]

        def num(x):
            try:
                return float(x)
            except ValueError:
                return None

        return {"temp_c": num(t), "mem_used_mb": num(m), "power_w": num(p), "util_pct": num(u)}
    except Exception as e:  # nvidia-smi missing or unparsable
        return {"error": str(e)}
