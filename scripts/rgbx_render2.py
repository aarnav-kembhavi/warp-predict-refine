"""Closeout version of rgbx_render.py: normals in the convention fixed by docs/MOVE2_CONVENTIONS.md (--sign) and optional irradiance (--irr-dir).

Move 2 (run 1): render a Bistro interior trajectory with RGB<->X (X -> RGB direction), per frame, two seeds.

  python scripts/rgbx_render.py --traj fast_turn [--frames 150] [--steps 30]

Inputs per frame from the INTERFACES v1 pack: albedo = base colour (linear), normal = world normal rotated into the
camera frame (x right, y up, z toward the viewer: ASSUMED convention [U], see docs/MOVE2_RESULTS.md), roughness and
metallic replicated to 3 channels, irradiance = None (the pipeline passes zero latents, as its demo does).
The model is per frame (no history): every frame draws its own noise, generator seed frame_seed(seed, t), seeds 0 and 1.
Output: runs/rgbx/<traj>/seed{0,1}_img/%05d.png (8 bit display encoded), same layout as data/gdec so
scripts/gate_a_demod.py reads it unchanged. Skips frames already present (resume).
Environment: the RGB<->X repo pins diffusers 0.20 but those pins do not build on Python 3.13 (Kaggle); the script patches one import and uses the installed diffusers.
"""
import argparse, os, subprocess, sys, time, urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image

RAW = "https://raw.githubusercontent.com/zheng95z/rgbx/main/x2rgb/"
PROMPT = "Interior of a modern apartment at night, bright ambient lighting from lamps, contemporary furniture, warm atmosphere"


def fetch_code(dst="/tmp/rgbx_code"):
    os.makedirs(dst, exist_ok=True)
    for f in ("pipeline_x2rgb.py", "load_image.py"):
        p = Path(dst) / f
        if not p.exists():
            urllib.request.urlretrieve(RAW + f, p)
    # the repo targets diffusers 0.20; with a modern diffusers only the randn_tensor import moved
    q = Path(dst) / "pipeline_x2rgb.py"
    src = q.read_text()
    src = src.replace("from diffusers.utils import CONFIG_NAME, BaseOutput, deprecate, logging, randn_tensor",
                      "from diffusers.utils import CONFIG_NAME, BaseOutput, deprecate, logging\nfrom diffusers.utils.torch_utils import randn_tensor")
    q.write_text(src)
    sys.path.insert(0, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--pack", default="data/seq/bistro_interior")
    ap.add_argument("--out", default="runs/rgbx")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--sign", default="1,-1,-1", help="diagonal sign matrix S applied to the OpenCV camera space normal (run 1 assumed 1,-1,-1)")
    ap.add_argument("--irr-dir", default=None, help="dir of uint16 arrays %05d.npy [H,W,3] = irradiance after the official EXR loader (tonemapping + clamp), 512x512x3 in [0,1]")
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--image-guidance", type=float, default=1.5)
    args = ap.parse_args()
    fetch_code()
    from diffusers import DDIMScheduler
    from pipeline_x2rgb import StableDiffusionAOVDropoutPipeline
    from wpr.diffusion.sequence import frame_seed
    from wpr.seqio import load_pack

    pipe = StableDiffusionAOVDropoutPipeline.from_pretrained("zheng95z/x-to-rgb", torch_dtype=torch.float16).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, rescale_betas_zero_snr=True, timestep_spacing="trailing")
    pipe.set_progress_bar_config(disable=True)
    seq = load_pack(args.pack + "/" + args.traj, n_frames=args.frames)
    dev = "cuda"
    seeds = [int(s) for s in args.seeds.split(",")]
    for s in seeds:
        os.makedirs(f"{args.out}/{args.traj}/seed{s}_img", exist_ok=True)
    t0 = time.time()
    for t in range(len(seq.gb)):
        gb = seq.gb[t].to(dev)
        R = seq.poses[t][:3, :3].to(dev).float()
        n_cv = torch.einsum("ij,jhw->ihw", R, gb.normal.float())
        sg = [float(x) for x in args.sign.split(",")]
        n_cam = torch.nn.functional.normalize(n_cv * torch.tensor(sg, device=dev)[:, None, None], dim=0, eps=1e-6)
        irr = None
        if args.irr_dir:
            irr = torch.from_numpy(np.load(f"{args.irr_dir}/{t:05d}.npy").astype(np.float32) / 65535.0).permute(2, 0, 1).to(dev)
        rough = gb.roughness.float().expand(3, -1, -1)
        metal = gb.metallic.float().expand(3, -1, -1)
        for s in seeds:
            p = Path(f"{args.out}/{args.traj}/seed{s}_img/{t:05d}.png")
            if p.exists():
                continue
            gen = torch.Generator(device="cuda").manual_seed(frame_seed(s, t))
            img = pipe(prompt=PROMPT, albedo=gb.basecolor.float(), normal=n_cam, roughness=rough, metallic=metal,
                       irradiance=irr, num_inference_steps=args.steps, height=512, width=512, generator=gen,
                       required_aovs=["albedo", "normal", "roughness", "metallic", "irradiance"],
                       guidance_scale=args.guidance, image_guidance_scale=args.image_guidance, guidance_rescale=0.7,
                       output_type="np").images[0]
            Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8)).save(p)
        if t % 10 == 0:
            print(f"[{args.traj}] frame {t} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
