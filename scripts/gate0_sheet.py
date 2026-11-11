"""Gate 0 evidence image: 6 evenly spaced output frames of a run, with the matching base colour
and the Cycles stand-in reference below each.

  python scripts/gate0_sheet.py runs/<viewing_run> docs/img/gate0_frames.png
"""

import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from wpr import config as C
from wpr.raster import gbuffer_io as gio


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    frames = sorted((run / "frames").glob("frame_*.png"))
    picks = np.linspace(0, len(frames) - 1, 6).round().astype(int)
    meta = gio.load_blender_meta(C.sequence_dir(cfg))
    conv = C.convention(cfg)
    import json

    exposure = json.loads((run / "summary.json").read_text())["exposure"]
    cols = []
    for k in picks:
        raw = gio.load_blender_frame(C.sequence_dir(cfg), int(k), meta)
        ch = gio.to_fd_channels(raw, conv)
        base = (ch["basecolor"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        ref = (gio.linear_to_srgb(raw["final"] * exposure).numpy() * 255).round().astype(np.uint8)
        outp = np.asarray(Image.open(frames[k]).convert("RGB"))
        cols.append(np.concatenate([outp, base, ref], axis=0))
    out.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.concatenate(cols, axis=1))
    img.thumbnail((3072, 3072))
    img.save(out)
    print("wrote", out, "frames", picks.tolist())


if __name__ == "__main__":
    main()
