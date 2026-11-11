"""Run a fixed step baseline closed loop over a sequence and save the frames (Phase 0C viewing).

  python scripts/run_sequence.py configs/p0_hillside_sponza_fp16.yaml [--set key=value ...] [--tag t]

`--set convention.depth_mode=reciprocal` style overrides are recorded in the run's config.yaml, so
a perturbation is still "one config plus one seed".
"""

import argparse

import numpy as np
import torch
import yaml
from PIL import Image

from wpr import config as C
from wpr import runlog
from wpr.diffusion.sequence import load_sequence, run_closed_loop
from wpr.raster import gbuffer_io as gio


def apply_overrides(cfg: dict, overrides: list[str]):
    for ov in overrides:
        key, val = ov.split("=", 1)
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(val)


def to_u8(img: torch.Tensor) -> np.ndarray:
    """(3, H, W) or (1, H, W) in [0, 1] -> HxWx3 uint8 (debug output only)."""
    if img.shape[0] == 1:
        img = img.expand(3, -1, -1)
    return (img.clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cfg = C.load_config(args.config)
    apply_overrides(cfg, args.set)
    name = cfg["name"] + (f"_{args.tag}" if args.tag else "")
    run_dir = runlog.new_run(name, cfg, args.config)
    conv = C.convention(cfg)

    seq = load_sequence(C.sequence_dir(cfg), cfg["frames"], exposure=cfg["exposure"])
    fd = C.build_frame_diffuser(cfg)
    torch.cuda.reset_peak_memory_stats()

    (run_dir / "frames").mkdir()
    rows = []

    def on_frame(k, i, image):
        Image.fromarray(to_u8(image[0])).save(run_dir / "frames" / f"frame_{k:04d}.png")
        rows.append({"frame": k, "source_frame": i, "steps": cfg["steps"], "mean": float(image.mean()), "std": float(image.std())})

    outputs = run_closed_loop(fd, seq, conv, cfg["steps"], cfg["seed"], on_frame=on_frame,
                              sky_inject=cfg.get("sky_inject", "none"))

    # Contact sheet: 6 evenly spaced frames; rows = output, base colour, normals, depth.
    n = len(outputs)
    picks = sorted(set(np.linspace(0, n - 1, 6).round().astype(int).tolist()))
    cols = []
    for k in picks:
        ch = gio.to_fd_channels(seq.raw[k], conv)
        cols.append(np.concatenate([to_u8(outputs[k][0]), to_u8(ch["basecolor"]), to_u8(ch["normals"]), to_u8(ch["depth"])], axis=0))
    Image.fromarray(np.concatenate(cols, axis=1)).save(run_dir / "contact_sheet.png")
    Image.fromarray(to_u8(seq.frame0_image[0])).save(run_dir / "frame0_reference.png")

    runlog.write_frames_csv(run_dir, rows)
    vram = torch.cuda.max_memory_allocated() / 2**20
    runlog.write_summary(run_dir, {
        "frames": n, "contact_sheet_frames": picks, "exposure": seq.exposure,
        "convention": conv.__dict__, "peak_vram_allocated_mb": vram,
        "gpu": torch.cuda.get_device_name(0),
    })
    runlog.append_index(
        run_dir, config=args.config, gpu=torch.cuda.get_device_name(0), precision=cfg["precision"],
        scene=cfg.get("scene", ""), trajectory=cfg.get("trajectory", ""), resolution=cfg.get("resolution", ""),
        method="B0" if cfg["steps"] == 10 else "B1", N_or_controller=cfg["steps"], seed=cfg["seed"],
        mean_steps=cfg["steps"], vram_mb=round(vram), notes=f"viewing run {args.tag} {' '.join(args.set)}".strip(),
    )
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    main()
