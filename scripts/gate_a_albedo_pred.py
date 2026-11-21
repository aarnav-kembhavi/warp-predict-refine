"""EXPLORATORY (not a gate). Gate A decomposition with the albedo that RGB<->X itself predicts from the output (RGB -> X) instead of the supplied base colour.
  GATEA_ROOT=data/rgbx_c1 ALBEDO_DIR=data/rgbx_c1_albedo GATEA_NAME=gate_a_demod_rgbx_c1_predalbedo python scripts/gate_a_albedo_pred.py configs/x_gdec.yaml
Everything of scripts/gate_a_demod.py is reused unchanged; only the G-buffer base colour is replaced by the predicted albedo (linear = png ** 2.2, the inverse of the
RGB->X output gamma, see docs/MOVE2_CONVENTIONS.md). The prediction was made from the seed 0 output of each frame and is used for both seeds of that frame."""
import copy, os, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import gate_a_demod as G  # noqa: E402

orig_load_pack = G.load_pack
ALB = Path(os.environ["ALBEDO_DIR"])


def load_pack_pred(path, n_frames=None, device="cpu"):
    seq = orig_load_pack(path, n_frames=n_frames, device=device)
    tr = Path(path).name
    new = []
    for t, gb in enumerate(seq.gb):
        f = ALB / tr / f"{t:05d}.png"
        g2 = copy.copy(gb)
        if f.exists():
            a = torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1) ** 2.2
            g2.basecolor = a.to(gb.basecolor.device)
        new.append(g2)
    seq.gb = new
    return seq


G.load_pack = load_pack_pred
if __name__ == "__main__":
    sys.argv = [sys.argv[0]] + sys.argv[1:]
    G.main()
