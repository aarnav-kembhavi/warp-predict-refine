"""Check that wpr's denoising loop reproduces the stock FrameDiffuser pipeline call.

Both are given the same G-buffer, previous frame, seed and step count. The stock pipeline encodes
the previous frame with the global RNG, so the global RNG is seeded identically before each side.

  python scripts/check_stock_equivalence.py configs/p0_hillside_sponza_fp16.yaml
"""

import sys

import torch

from wpr import config as C
from wpr import runlog
from wpr.diffusion.sequence import load_sequence
from wpr.eval import metrics
from wpr.raster import gbuffer_io as gio


def main():
    cfg = C.load_config(sys.argv[1])
    run_dir = runlog.new_run(cfg["name"] + "_stock_equivalence", cfg, sys.argv[1])
    conv = C.convention(cfg)
    seq = load_sequence(C.sequence_dir(cfg), 2, exposure=cfg["exposure"])
    fd = C.build_frame_diffuser(cfg)

    ch = gio.to_fd_channels(seq.raw[0], conv)
    irr = gio.irradiance(seq.frame0_image[0], ch["basecolor"])
    gbuffer = gio.assemble_gbuffer(ch, irr)
    prev = seq.frame0_image
    steps, seed = cfg["steps"], 1234

    # Stock call.
    torch.manual_seed(seed)
    gen = torch.Generator(device=fd.device).manual_seed(seed)
    stock_latents = fd.pipe(
        fd.prompt,
        lora_images=prev.to(fd.device),
        controlnet_images=gbuffer,
        num_inference_steps=steps,
        generator=gen,
        guidance_scale=1.0,
        controlnet_conditioning_scale=1.0,
        extra_condition_scale=1.0,
        output_type="latent",
    ).images

    # Ours, with the ControlLoRA latent drawn from the global RNG exactly as stock does.
    torch.manual_seed(seed)
    cond_latent = fd.encode_image(prev, generator=None)
    gen = torch.Generator(device=fd.device).manual_seed(seed)
    ours_latents = fd.denoise(gbuffer, cond_latent, steps, fd.initial_noise(gen))

    diff = (stock_latents.float() - ours_latents.float()).abs()
    img_stock = fd.decode_latent(stock_latents)
    img_ours = fd.decode_latent(ours_latents)
    summary = {
        "steps": steps,
        "precision": cfg["precision"],
        "latent_max_abs_diff": float(diff.max()),
        "latent_mean_abs_diff": float(diff.mean()),
        "latent_abs_mean_magnitude": float(stock_latents.float().abs().mean()),
        "image_psnr_db": metrics.psnr(img_stock, img_ours),
        "image_lpips": metrics.lpips_distance(img_stock, img_ours),
        "bit_identical": bool(torch.equal(stock_latents, ours_latents)),
    }
    runlog.write_summary(run_dir, summary)
    runlog.append_index(run_dir, config=sys.argv[1], precision=cfg["precision"], method="check", N_or_controller=steps,
                        seed=seed, notes="wpr loop vs stock pipeline, one frame")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    main()
