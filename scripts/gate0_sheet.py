"""Gate 0 evidence image: for each run, 6 evenly spaced output frames with the matching base colour
and normals (FrameDiffuser encoding) below them. Several runs are stacked vertically.

  python scripts/gate0_sheet.py docs/img/gate0_frames.png runs/<run_a> [runs/<run_b> ...]
"""

import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from wpr import config as C
from wpr.raster import gbuffer_io as gio


def to_u8(t):
    return (t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def block(run: Path):
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    frames = sorted((run / "frames").glob("frame_*.png"))
    picks = np.linspace(0, len(frames) - 1, 6).round().astype(int)
    seq_dir = C.sequence_dir(cfg)
    meta = gio.load_blender_meta(seq_dir)
    conv = C.convention(cfg)
    cols = []
    for k in picks:
        raw = gio.load_blender_frame(seq_dir, int(k), meta)
        ch = gio.to_fd_channels(raw, conv)
        outp = np.asarray(Image.open(frames[k]).convert("RGB"))
        cols.append(np.concatenate([outp, to_u8(ch["basecolor"]), to_u8(ch["normals"])], axis=0))
    return np.concatenate(cols, axis=1), picks.tolist()


def main():
    out, runs = Path(sys.argv[1]), [Path(r) for r in sys.argv[2:]]
    blocks = []
    for r in runs:
        b, picks = block(r)
        blocks.append(b)
        print(f"{r.name}: frames {picks}")
    sep = np.full((16, blocks[0].shape[1], 3), 255, np.uint8)
    img = blocks[0]
    for b in blocks[1:]:
        img = np.concatenate([img, sep, b], axis=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(img)
    im.thumbnail((3072, 3072))
    im.save(out, optimize=True)
    print("wrote", out, im.size)


if __name__ == "__main__":
    main()
