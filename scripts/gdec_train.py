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
    ap.add_argument("--temporal", action="store_true", help="history input (warped previous output) + temporal loss")
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the temporal loss")
    args = ap.parse_args()
    if args.temporal:
        return main_temporal(args)
    cfg = C.load_config(args.config)
    dev = "cuda"
    root = C.REPO / "data" / "gdec"
    train = index(root, cfg["train_trajectories"], cfg["data_seeds"])
    val = index(root, cfg["val_trajectories"], cfg["data_seeds"][:1])[:: cfg.get("val_stride", 5)]
    print(f"train {len(train)} frames, val {len(val)} frames", flush=True)
    # Compact in-memory cache (latent float16, image uint8, G-buffer int8): about 3 MB per frame instead
    # of 12.5 MB in float32; the float32 cache made the previous session run out of host memory.
    cache = []
    for it in train:
        lat = torch.from_numpy(np.load(it[0]))
        img = torch.from_numpy(np.asarray(Image.open(it[1]), dtype=np.uint8)).permute(2, 0, 1).contiguous()
        g = torch.from_numpy(np.load(it[2]))
        cache.append((lat, img, g))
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
            lat, img, g = lat.float(), img.float() / 255, g.float() / 127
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
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "temporal": False, "gscale": gscale, "val": v,
                "val_taesd": base, "iters": args.iters}, out)
    Path(str(out) + ".json").write_text(json.dumps(
        {"val": v, "val_taesd": base, "iters": args.iters, "train_frames": len(train), "val_frames": len(val),
         "no_gbuffer": args.no_gbuffer}, indent=1))
    print("saved", out, flush=True)


def warp_table(cfg, trajs, dev):
    """(traj, t) -> (grid [H, W, 2] float16, valid [H, W] bool) of the exact reprojection t-1 -> t."""
    from wpr.reproject.reproject import reproject
    from wpr.seqio import load_pack
    table = {}
    for tr in trajs:
        seq = load_pack(C.REPO / cfg["pack"] / tr, n_frames=cfg.get("data_frames"))
        dummy = torch.zeros(3, *seq.gb[0].depth.shape, device=dev)
        for t in range(1, len(seq.gb)):
            w = reproject(dummy, seq.gb[t - 1].to(dev), seq.gb[t].to(dev), seq.poses[t - 1], seq.poses[t], seq.K)
            table[(tr, t)] = (w.grid.half().cpu(), w.valid.cpu())
    return table


def wsample(img, grid):
    return F.grid_sample(img, grid.float(), mode="bilinear", padding_mode="border", align_corners=False)


def main_temporal(args):
    """Temporal variant. For a pair of consecutive frames (t-1, t) of one seed:
      h   = warp(model(lat[t-1], g[t-1], no history)).detach()   the history, as at inference
      out = model(lat[t], g[t], h, valid)
      loss = L1 + 0.5 LPIPS against the full VAE decode of lat[t]  +  lam * |out - h| on valid pixels
    Validation (held out trajectory, decoder rolled out closed loop over the stored latents): LPIPS and
    PSNR against the targets and flicker = mean |out[t] - warp(out[t-1])| on valid pixels, for the model,
    for stock TAESD and for the targets themselves (the full VAE)."""
    cfg = C.load_config(args.config)
    dev = "cuda"
    root = C.REPO / "data" / "gdec"
    seeds = cfg["data_seeds"]
    table = warp_table(cfg, cfg["train_trajectories"] + cfg["val_trajectories"], dev)

    def path(tr, s, t):
        return (root / tr / f"seed{s}_lat" / f"{t:05d}.npy", root / tr / f"seed{s}_img" / f"{t:05d}.png",
                root / tr / "g" / f"{t:05d}.npy")

    pairs = [(tr, s, t) for tr in cfg["train_trajectories"] for s in seeds for (tr2, t) in table
             if tr2 == tr and t >= 2 and path(tr, s, t)[0].exists()]
    print(f"train pairs {len(pairs)}", flush=True)
    model = gdec.build(temporal=True, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-4, total_steps=args.iters, pct_start=0.05)
    lp_vgg = lpips.LPIPS(net="vgg", verbose=False).to(dev)
    lp_alex = lpips.LPIPS(net="alex", verbose=False).to(dev)

    @torch.no_grad()
    def validate(m, mode):
        res = {"lpips": [], "psnr": [], "flicker": []}
        for tr in cfg["val_trajectories"]:
            prev = None
            for t in sorted(t for (tr2, t) in table if tr2 == tr):
                if not path(tr, seeds[0], t)[0].exists():
                    continue
                lat, img, g = load(path(tr, seeds[0], t), dev)
                grid, valid = table[(tr, t)]
                grid, valid = grid.to(dev)[None], valid.to(dev)[None, None].float()
                if mode == "target":
                    out = img[None]
                elif mode == "taesd" or prev is None:
                    zero = torch.zeros_like(img[None])
                    out = m(lat[None], g[None] * (0 if mode == "taesd" else 1), zero, torch.zeros_like(valid)).clamp(0, 1)
                else:
                    out = m(lat[None], g[None], wsample(prev, grid) * valid, valid).clamp(0, 1)
                if prev is not None:
                    d = (out - wsample(prev, grid)).abs().mean(1, keepdim=True)
                    res["flicker"].append(float((d * valid).sum() / valid.sum().clamp(min=1)))
                    res["lpips"].append(float(lp_alex(out * 2 - 1, img[None] * 2 - 1)))
                    res["psnr"].append(float(-10 * torch.log10(F.mse_loss(out, img[None]).clamp(min=1e-10))))
                prev = out
        return {k: float(np.mean(x)) for k, x in res.items()}

    model.eval()
    ref = {"taesd": validate(model, "taesd"), "target_full_vae": validate(model, "target")}
    print("val reference:", json.dumps(ref), flush=True)
    t0 = time.time()
    v = None
    bsz = max(1, args.batch // 4)
    for it in range(args.iters):
        model.train()
        batch = [random.choice(pairs) for _ in range(bsz)]
        cur = [load(path(tr, s, t), dev) for tr, s, t in batch]
        prv = [load(path(tr, s, t - 1), dev) for tr, s, t in batch]
        grid = torch.stack([table[(tr, t)][0] for tr, s, t in batch]).to(dev)
        valid = torch.stack([table[(tr, t)][1] for tr, s, t in batch]).to(dev)[:, None].float()
        lat, img, g = (torch.stack(x) for x in zip(*cur))
        plat, _, pg = (torch.stack(x) for x in zip(*prv))
        with torch.no_grad():
            pout = model(plat, pg, torch.zeros_like(img), torch.zeros_like(valid)).clamp(0, 1)
            h = wsample(pout, grid) * valid
        out = model(lat, g, h, valid)
        fid = F.l1_loss(out, img) + 0.5 * lp_vgg(out * 2 - 1, img * 2 - 1).mean()
        tmp = ((out - h).abs().mean(1, keepdim=True) * valid).sum() / valid.sum().clamp(min=1)
        loss = fid + args.lam * tmp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (it + 1) % 500 == 0 or it + 1 == args.iters:
            model.eval()
            v = validate(model, "model")
            print(f"it {it + 1} fid {float(fid):.4f} tmp {float(tmp):.4f} val {json.dumps(v)} ({time.time() - t0:.0f}s)", flush=True)
    out = C.REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "temporal": True, "gscale": 1.0, "val": v, "val_ref": ref,
                "iters": args.iters, "lam": args.lam}, out)
    Path(str(out) + ".json").write_text(json.dumps({"val": v, "val_ref": ref, "iters": args.iters, "lam": args.lam,
                                                    "train_pairs": len(pairs)}, indent=1))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
