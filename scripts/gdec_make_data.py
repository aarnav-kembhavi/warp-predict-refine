"""EXPLORATORY: training data for the G-buffer guided decoder (src/wpr/diffusion/gdec.py).

  python scripts/gdec_make_data.py configs/x_gdec.yaml

For every trajectory and seed in the config: closed loop, `data_steps` steps from noise (i.i.d. noise),
full SD VAE. Saved per frame under data/gdec/<traj>/: seed<S>_lat/<t>.npy (final latent, float16),
seed<S>_img/<t>.png (the full VAE decode: the training target) and, once per trajectory, g/<t>.npy
(the first 9 FrameDiffuser G-buffer channels as int8, [-1, 1] * 127).
"""
import sys

import numpy as np
import torch
from PIL import Image

from wpr import config as C
from wpr.diffusion.methods import frame0, gbuffer_tensor
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.raster import gbuffer_io as gio
from wpr.seqio import load_pack, to_raw_frame


def main():
    cfg = C.load_config(sys.argv[1])
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    dev = fd.device
    out = C.REPO / "data" / "gdec"
    for traj in cfg["data_trajectories"]:
        seq = load_pack(C.REPO / cfg["pack"] / traj, n_frames=cfg.get("data_frames"))
        (out / traj / "g").mkdir(parents=True, exist_ok=True)
        for seed in cfg["data_seeds"]:
            dl, di = out / traj / f"seed{seed}_lat", out / traj / f"seed{seed}_img"
            if (dl / f"{len(seq.gb) - 1:05d}.npy").exists():
                continue
            dl.mkdir(exist_ok=True), di.mkdir(exist_ok=True)
            img0, _ = frame0(fd, seq, conv, seed)
            prev_image = quantize8(img0)
            prev_base = gio.to_fd_channels(to_raw_frame(seq.gb[0].to(dev), seq.poses[0]), conv)["basecolor"]
            for t in range(1, len(seq.gb)):
                gbuf, base = gbuffer_tensor(seq.gb[t].to(dev), seq.poses[t], conv, prev_image, prev_base)
                image, lat = fd.render_frame(gbuf, prev_image, cfg["data_steps"], frame_seed(seed, t))
                np.save(dl / f"{t:05d}.npy", lat[0].float().cpu().numpy().astype(np.float16))
                u8 = (image[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                Image.fromarray(u8).save(di / f"{t:05d}.png")
                g = out / traj / "g" / f"{t:05d}.npy"
                if not g.exists():
                    np.save(g, (gbuf[0, :9].float().clamp(-1, 1) * 127).round().cpu().numpy().astype(np.int8))
                prev_image, prev_base = quantize8(image), base
            print(f"{traj} seed {seed}: {len(seq.gb) - 1} frames", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
