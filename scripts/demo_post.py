"""Post-process demo frames (no GPU): frame-to-frame change heatmaps and per-frame change values.

Reads demo/frames/<traj>/<variant>/<t>.jpg, writes demo/diff/<traj>/<variant>/<t>.jpg and demo/diff.js.
The change is |frame_t - frame_{t-1}| averaged over RGB, without reprojection: on the static path it is pure
flicker, on moving paths it also contains camera motion.

Usage: python scripts/demo_post.py
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

DEMO = Path(__file__).resolve().parent.parent / "demo"
GAIN = 6.0


def inferno_lut() -> np.ndarray:
    # Anchor colours of an inferno-like ramp, interpolated to 256 entries.
    anchors = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66],
                        [245, 125, 21], [250, 193, 39], [252, 255, 164]], dtype=np.float32)
    x = np.linspace(0, 1, len(anchors))
    xi = np.linspace(0, 1, 256)
    return np.stack([np.interp(xi, x, anchors[:, c]) for c in range(3)], 1).astype(np.uint8)


def main():
    lut = inferno_lut()
    out = {}
    for traj_dir in sorted((DEMO / "frames").iterdir()):
        out[traj_dir.name] = {}
        for var_dir in sorted(traj_dir.iterdir()):
            files = sorted(var_dir.glob("*.jpg"))
            prev = None
            vals = [0.0]
            for f in files:
                cur = np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255.0
                if prev is not None:
                    d = np.abs(cur - prev).mean(2)
                    vals.append(round(float(d.mean()), 5))
                    idx = np.clip(d * GAIN * 255, 0, 255).astype(np.uint8)
                    dst = DEMO / "diff" / traj_dir.name / var_dir.name / f.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(lut[idx]).save(dst, quality=85)
                prev = cur
            out[traj_dir.name][var_dir.name] = vals
    (DEMO / "diff.js").write_text("window.DEMO_DIFF = " + json.dumps(out) + ";\n")
    print("wrote", DEMO / "diff.js")


if __name__ == "__main__":
    main()
