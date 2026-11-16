"""EXPLORATORY: train the G-buffer guided decoder on data from gdec_make_data.py.

  python scripts/gdec_train.py configs/x_gdec.yaml [--iters 3000] [--out data/gdec/gdec.pt] [--no-gbuffer]

Loss: L1 + 0.5 LPIPS (VGG) against the full SD VAE decode of the same latent. Random 256x256 crops
(32x32 latent crops). --no-gbuffer zeroes the G-buffer input: the control that separates "fine tuned
TAESD" from "the G-buffer helps". Validation: full frames of `val_trajectories` (held out), LPIPS
(AlexNet) and PSNR against the target, compared with stock TAESD on the same frames.
"""
import argparse
import json
import random
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from wpr import config as C
from wpr.diffusion import gdec


def index(root, trajs, seeds):
    items = []
    for tr in trajs:
        for s in seeds:
            for f in sorted((root / tr / f"seed{s}_lat").glob("*.npy")):
                items.append((f, root / tr / f"seed{s}_img" / (f.stem + ".png"), root / tr / "g" / f.name))
    return items


def load(item, dev):
    lat = torch.from_numpy(np.load(item[0]).astype(np.float32))
    img = torch.from_numpy(np.asarray(Image.open(item[1]), dtype=np.float32) / 255).permute(2, 0, 1)
    g = torch.from_numpy(np.load(item[2]).astype(np.float32) / 127)
    return lat.to(dev), img.to(dev), g.to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--out", default="data/gdec/gdec.pt")
    ap.add_argument("--no-gbuffer", action="store_true")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    dev = "cuda"
    root = C.REPO / "data" / "gdec"
    train = index(root, cfg["train_trajectories"], cfg["data_seeds"])
    val = index(root, cfg["val_trajectories"], cfg["data_seeds"][:1])[:: cfg.get("val_stride", 5)]
    print(f"train {len(train)} frames, val {len(val)} frames", flush=True)
    cache = [load(it, "cpu") for it in train]
    model = gdec.build(temporal=False, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-4, total_steps=args.iters, pct_start=0.05)
    lp_vgg = lpips.LPIPS(net="vgg", verbose=False).to(dev)
    lp_alex = lpips.LPIPS(net="alex", verbose=False).to(dev)
    gscale = 0.0 if args.no_gbuffer else 1.0

    @torch.no_grad()
    def validate(m):
        res = {"lpips": [], "psnr": []}
        for it in val:
            lat, img, g = load(it, dev)
            out = m(lat[None], g[None] * gscale).clamp(0, 1)
            res["lpips"].append(float(lp_alex(out * 2 - 1, img[None] * 2 - 1)))
            res["psnr"].append(float(-10 * torch.log10(F.mse_loss(out, img[None]))))
        return {k: float(np.mean(v)) for k, v in res.items()}

    model.eval()
    base = validate(model)  # zero initialised injections: this is stock TAESD
    print(f"TAESD (untrained gdec) val: lpips {base['lpips']:.4f} psnr {base['psnr']:.2f}", flush=True)
    t0 = time.time()
    c8 = 32
    v = base
    for it in range(args.iters):
        model.train()
        lats, imgs, gs = [], [], []
        for _ in range(args.batch):
            lat, img, g = random.choice(cache)
            y, x = random.randrange(0, 64 - c8 + 1), random.randrange(0, 64 - c8 + 1)
            lats.append(lat[:, y:y + c8, x:x + c8])
            imgs.append(img[:, y * 8:(y + c8) * 8, x * 8:(x + c8) * 8])
            gs.append(g[:, y * 8:(y + c8) * 8, x * 8:(x + c8) * 8])
        lat, img, g = (torch.stack(b).to(dev) for b in (lats, imgs, gs))
        out = model(lat, g * gscale)
        loss = F.l1_loss(out, img) + 0.5 * lp_vgg(out * 2 - 1, img * 2 - 1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (it + 1) % 500 == 0 or it + 1 == args.iters:
            model.eval()
            v = validate(model)
            print(f"it {it + 1} loss {float(loss):.4f} val lpips {v['lpips']:.4f} psnr {v['psnr']:.2f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    out = C.REPO / args.out
    torch.save({"state_dict": model.state_dict(), "temporal": False, "gscale": gscale, "val": v,
                "val_taesd": base, "iters": args.iters}, out)
    Path(str(out) + ".json").write_text(json.dumps(
        {"val": v, "val_taesd": base, "iters": args.iters, "train_frames": len(train), "val_frames": len(val),
         "no_gbuffer": args.no_gbuffer}, indent=1))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
