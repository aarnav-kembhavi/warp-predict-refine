"""Gate 0, Part 2: which G-buffer inputs does the model actually use on our scene?

  python scripts/input_sensitivity.py configs/p0_input_sensitivity.yaml

Protocol:
- Reference: the unmodified baseline, run closed loop with `seed` (outputs R_0..R_{n-1}).
- Each variant replaces ONE input with a constant and re-renders every frame k with
  * the same per frame noise seed as the reference (frame_seed(seed, k)),
  * the same previous frame as the reference (R_{k-1}; frame 0 uses the frame 0 image),
  * every other channel unchanged (the irradiance channel is computed from the unmodified inputs).
  LPIPS(variant_k, R_k) is the effect of removing that input's spatial information.
- Seed-only row: unmodified inputs, same previous frames, a different seed. This is the same
  protocol as the "same previous frame" noise floor, measured on these exact frames.
Constants: base colour = mid grey 0.5 (as specified); every other input = its mean over covered
pixels of that frame. Sky pixels stay 0, as in the unmodified input.
"""

import sys

import numpy as np
import torch
import yaml

from wpr import config as C
from wpr import runlog
from wpr.diffusion.sequence import frame_seed, load_sequence, quantize8
from wpr.eval import metrics
from wpr.raster import gbuffer_io as gio

# Channel slices in the 10 channel ControlNet input.
SLICES = {
    "basecolor": slice(0, 3),
    "normals": slice(3, 6),
    "depth": slice(6, 7),
    "roughness": slice(7, 8),
    "metallic": slice(8, 9),
    "irradiance": slice(9, 10),
}


def constant_variant(gbuffer: torch.Tensor, hit: torch.Tensor, name: str) -> torch.Tensor:
    g = gbuffer.clone()
    sl = SLICES[name]
    x01 = (g[0, sl] + 1.0) / 2.0  # (c, H, W) in [0, 1]
    m = hit.to(x01.dtype)[None]
    if name == "basecolor":
        const = torch.full((x01.shape[0], 1, 1), 0.5, dtype=x01.dtype, device=x01.device)
    else:
        const = (x01 * m).sum(dim=(1, 2), keepdim=True) / m.sum().clamp(min=1)
    new01 = const * m + x01 * (1 - m)  # covered pixels -> constant, sky unchanged
    g[0, sl] = new01 * 2.0 - 1.0
    return g


def main():
    cfg_path = sys.argv[1]
    cfg = C.load_config(cfg_path)
    assert cfg["precision"] == "fp16", "fp16 everywhere (Gate 0 decision 3)"
    run_dir = runlog.new_run(cfg["name"], cfg, cfg_path)
    conv = C.convention(cfg)
    seq = load_sequence(C.sequence_dir(cfg), cfg["frames"], exposure=cfg["exposure"])
    fd = C.build_frame_diffuser(cfg)
    steps, seed, seed_alt = cfg["steps"], cfg["seed"], cfg["seed_alt"]
    n = len(seq.raw)

    # Unmodified inputs per frame, built along the reference closed loop.
    gbuffers, refs = [], []
    prev_image, prev_albedo = seq.frame0_image, None
    for k in range(n):
        ch = gio.to_fd_channels(seq.raw[k], conv)
        if prev_albedo is None:
            prev_albedo = ch["basecolor"]
        irr = gio.irradiance(prev_image[0], prev_albedo, quantize=True)
        g = gio.assemble_gbuffer(ch, irr)
        img, _ = fd.render_frame(g, prev_image, steps, frame_seed(seed, k))
        gbuffers.append((g, prev_image))
        refs.append(img)
        prev_image = quantize8(img)
        prev_albedo = ch["basecolor"]

    variants = ["seed_only"] + cfg["inputs"]
    rows = []
    for k in range(n):
        g, prev = gbuffers[k]
        row = {"frame": k}
        for v in variants:
            if v == "seed_only":
                img, _ = fd.render_frame(g, prev, steps, frame_seed(seed_alt, k))
            else:
                img, _ = fd.render_frame(constant_variant(g, seq.raw[k]["hit"], v), prev, steps, frame_seed(seed, k))
            row[f"lpips_{v}"] = metrics.lpips_distance(img, refs[k])
            row[f"psnr_{v}"] = metrics.psnr(img, refs[k])
        rows.append(row)
        print(f"frame {k}: " + " ".join(f"{v}={row[f'lpips_{v}']:.3f}" for v in variants), flush=True)
    runlog.write_frames_csv(run_dir, rows)

    floor = cfg["floor_lpips"]
    table = {}
    for v in variants:
        lp = np.array([r[f"lpips_{v}"] for r in rows])
        ps = np.array([r[f"psnr_{v}"] for r in rows])
        table[v] = {
            "lpips_mean": float(lp.mean()), "lpips_median": float(np.median(lp)),
            "lpips_p10": float(np.percentile(lp, 10)), "lpips_p90": float(np.percentile(lp, 90)),
            "psnr_mean": float(ps.mean()), "ratio_to_floor": float(lp.mean() / floor),
            "frac_frames_above_floor": float((lp > floor).mean()),
        }
    summary = {"frames": n, "steps": steps, "seed": seed, "seed_alt": seed_alt, "floor_lpips": floor,
               "lpips_net": "alex", "table": table}
    runlog.write_summary(run_dir, summary)
    for v in variants:
        runlog.append_index(
            run_dir, config=cfg_path, gpu=torch.cuda.get_device_name(0), precision=cfg["precision"],
            scene=cfg.get("scene", ""), trajectory=cfg.get("trajectory", ""), resolution=cfg.get("resolution", ""),
            method=f"B0 const:{v}", N_or_controller=steps, seed=seed, mean_steps=steps,
            lpips=round(table[v]["lpips_mean"], 4), psnr=round(table[v]["psnr_mean"], 2),
            notes="input sensitivity vs unmodified output, same prev frame",
        )
    print(yaml.safe_dump(table, sort_keys=False))
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    main()
