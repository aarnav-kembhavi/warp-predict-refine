"""Debug helper: horizontal strip of selected output frames from one or more run directories.

  python scripts/make_strip.py out.png 0,5,15,29 runs/<run_a> [runs/<run_b> ...]

One row per run, one column per frame index.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    out, idxs, runs = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3:]
    rows = []
    for r in runs:
        rows.append(np.concatenate([np.asarray(Image.open(Path(r) / "frames" / f"frame_{i:04d}.png").convert("RGB")) for i in idxs], axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(out)
    print("wrote", out, "rows:", [Path(r).name for r in runs])


if __name__ == "__main__":
    main()
