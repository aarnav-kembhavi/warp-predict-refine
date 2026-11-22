"""EXPLORATORY: how much of LPIPS(method, B0) is global tone drift? Uses saved contact JPEGs of a run."""
import sys, glob, numpy as np, torch, lpips
from PIL import Image
d = sys.argv[1] + "/frames/"
net = lpips.LPIPS(net="alex", verbose=False)
ld = lambda n: torch.from_numpy(np.asarray(Image.open(d + n).convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)
def match(a, b):  # per channel mean/std of a -> b
    return ((a - a.mean((1, 2), keepdim=True)) / a.std((1, 2), keepdim=True) * b.std((1, 2), keepdim=True) + b.mean((1, 2), keepdim=True)).clamp(0, 1)
for pol in sys.argv[2].split(","):
    for f in sorted(glob.glob(d + f"{pol}_B0_*.jpg")):
        t = f[-8:-4]; b0 = ld(f"{pol}_B0_{t}.jpg")
        for m in sys.argv[3].split(","):
            x = ld(f"{pol}_{m}_{t}.jpg")
            raw = float(net(x[None] * 2 - 1, b0[None] * 2 - 1)); tm = float(net(match(x, b0)[None] * 2 - 1, b0[None] * 2 - 1))
            print(f"{pol} {m} t={t} lpips {raw:.3f} tone-matched {tm:.3f} mean_lum {float(x.mean()):.3f} vs B0 {float(b0.mean()):.3f}")
