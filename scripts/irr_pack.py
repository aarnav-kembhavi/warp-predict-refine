"""Closeout step 2b: Blender irradiance EXR -> the tensor RGB<->X's official EXR loader produces (tonemapping=True, clamp=True), stored uint16 [H,W,3] npy.
  python scripts/irr_pack.py <exr_dir> <out_dir> [--stats]
Uses the official x2rgb/load_image.py (downloaded), unchanged."""
import os, sys, urllib.request
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
from pathlib import Path
import numpy as np
import torch

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
d = Path("/tmp/rgbx_x2rgb"); d.mkdir(exist_ok=True)
if not (d / "load_image.py").exists():
    urllib.request.urlretrieve("https://raw.githubusercontent.com/zheng95z/rgbx/main/x2rgb/load_image.py", d / "load_image.py")
sys.path.insert(0, str(d))
from load_image import load_exr_image  # noqa: E402
dst.mkdir(parents=True, exist_ok=True)
stats = []
for f in sorted(src.glob("irradiance_*.exr")):
    i = int(f.stem.split("_")[1])
    t = load_exr_image(str(f), tonemapping=True, clamp=True)  # (C,H,W) in [0,1]
    a = t.permute(1, 2, 0).numpy()
    np.save(dst / f"{i:05d}.npy", np.round(a * 65535).astype(np.uint16))
    stats.append((float(a.min()), float(np.median(a)), float(a.mean()), float(a.max())))
s = np.array(stats)
print(len(s), "frames; per-frame median of medians %.3f, mean of means %.3f, max %.3f" % (np.median(s[:, 1]), s[:, 2].mean(), s[:, 3].max()))
