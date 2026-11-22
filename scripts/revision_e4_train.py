"""E4 (training half): fine tune the TAESD decoder on EXTERIOR frames only (docs/PREREG_REVISION.md).

  python scripts/revision_e4_train.py [configs/m2_oracle_bistro_ext.yaml]

1. Merge the exterior slow_forward and static packs from the mounted Kaggle datasets into data/seq/bistro_exterior_train.
2. Data like scripts/gdec_make_data.py (closed loop, 4 steps from noise, full SD VAE, seeds 0 and 1, 149 frames) for exterior
   slow_forward and static with DowntownWest weights and sky injection from the previous output (the protocol used by the exterior
   evaluation runs). Saved as data/gdec/ext_<traj>/seed<S>_lat, seed<S>_img, g.
3. Train with scripts/gdec_train.py --no-gbuffer, 3000 iterations, batch 8 (identical to gdec_nog). None of the exterior turns
   A, B, C is used. The validation printed by the script is on a training path (logging only; the final model is used).
"""
import glob
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from wpr import config as C
from wpr.diffusion.methods import frame0
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.eval import references as ref
from wpr.raster import gbuffer_io as gio
from wpr.seqio import load_pack, to_raw_frame

TRAJS = ["slow_forward", "static"]
SEEDS = [0, 1]


def merge_packs():
    dst = C.REPO / "data" / "seq" / "bistro_exterior_train"
    dst.mkdir(parents=True, exist_ok=True)
    for tr in TRAJS:
        hits = [h for h in glob.glob(f"/kaggle/input/**/bistro_exterior/{tr}", recursive=True) if os.path.isdir(h)]
        if not hits:  # local test: use the repo packs
            hits = [str(C.REPO / "data" / "seq" / "bistro_exterior" / tr)]
        link = dst / tr
        if not link.exists():
            os.symlink(hits[0], link)
        print("pack", tr, "->", hits[0], flush=True)
    return dst


@torch.no_grad()
def make_data(cfg, conv, fd, out):
    dev = fd.device
    sky = cfg.get("sky_inject", "prev")
    for tr in TRAJS:
        seq = load_pack(C.REPO / cfg["pack"] / tr, n_frames=150)
        root = out / f"ext_{tr}"
        (root / "g").mkdir(parents=True, exist_ok=True)
        for seed in SEEDS:
            dl, di = root / f"seed{seed}_lat", root / f"seed{seed}_img"
            dl.mkdir(exist_ok=True), di.mkdir(exist_ok=True)
            img0, _ = frame0(fd, seq, conv, seed)
            prev_image = quantize8(img0)
            prev_base = gio.to_fd_channels(to_raw_frame(seq.gb[0].to(dev), seq.poses[0]), conv)["basecolor"]
            for t in range(1, len(seq.gb)):
                gbuf, base = ref.gbuffer_for(seq.gb[t].to(dev), seq.poses[t], conv, prev_image, prev_base, sky)
                image, lat = fd.render_frame(gbuf, prev_image, 4, frame_seed(seed, t))
                np.save(dl / f"{t:05d}.npy", lat[0].float().cpu().numpy().astype(np.float16))
                Image.fromarray((image[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(di / f"{t:05d}.png")
                g = root / "g" / f"{t:05d}.npy"
                if not g.exists():
                    np.save(g, (gbuf[0, :9].float().clamp(-1, 1) * 127).round().cpu().numpy().astype(np.int8))
                prev_image, prev_base = quantize8(image), base
                if t % 25 == 0:
                    print(f"data {tr} seed {seed} t={t}", flush=True)


def main():
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "configs/m2_oracle_bistro_ext.yaml"
    cfg = C.load_config(cfg_path)
    merge_packs()
    cfg["pack"] = "data/seq/bistro_exterior_train"
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    with torch.inference_mode():
        make_data(cfg, conv, fd, C.REPO / "data" / "gdec")
    del fd
    torch.cuda.empty_cache()
    r = subprocess.run([sys.executable, "scripts/gdec_train.py", "configs/rev_e4_train.yaml", "--iters", "3000", "--no-gbuffer", "--out", "runs/gdec/gdec_ext_nog.gdec"], cwd=C.REPO)
    print("train exit", r.returncode, flush=True)


if __name__ == "__main__":
    main()
