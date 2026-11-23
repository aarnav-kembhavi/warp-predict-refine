"""E8 (d): decomposition magnitudes of the stored RGB<->X outputs with the same code (RGB<->X is NOT rerun). Local.

  python scripts/codec_local_rgbx.py

Config (i) (also run 1: identical to 3 decimals) = data/rgbx/<traj>/seed0_img; config (ii) with irradiance = runs/rgbx_c2_local/<traj>/seed0_img.
Baseline radius 8, eps 1e-3, every frame pair 1..149. Output: runs/<ts>_codec_rgbx/pairs_baseline.csv
"""
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

from wpr import config as C
from wpr import runlog
from wpr.seqio import load_pack

sys.path.insert(0, str(C.REPO / "scripts"))
from codec_job_e78 import Meter  # noqa: E402

SRC = {"rgbx_c1": "data/rgbx", "rgbx_c2": "runs/rgbx_c2_local"}


def main():
    cfg = C.load_config("configs/x_gdec.yaml")
    run_dir = runlog.new_run("codec_rgbx", {"sources": SRC, "protocol": "docs/PREREG_CODEC.md E8 (d)"}, "configs/x_gdec.yaml")
    rows = []
    for traj in ("slow_forward", "fast_turn", "static"):
        seq = load_pack(C.REPO / cfg["pack"] / traj, n_frames=150)
        for name, root in SRC.items():
            files = sorted((C.REPO / root / traj / "seed0_img").glob("*.png"))
            frames = [torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1).half() for f in files]
            assert len(frames) >= 150, (name, traj, len(frames))
            m = Meter(seq, frames[:150])
            for t in range(1, 150):
                r = m.pair(t)
                r.update(seq=name, traj=traj, radius=8, eps=1e-3)
                rows.append(r)
            print(name, traj, "done", files[0].name, files[-1].name, flush=True)
            pd.DataFrame(rows).to_csv(run_dir / "pairs_baseline.csv", index=False)
    print("run dir", run_dir, flush=True)


if __name__ == "__main__":
    main()
