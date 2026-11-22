"""RGB -> X with the official RGB<->X pipeline (zheng95z/rgb-to-x). Closeout step 2 (convention test) and 2d (predicted albedo).

  python scripts/rgbx_rgb2x.py conv   --out runs/rgbx_conv                      # the preregistered normal-axis procedure
  python scripts/rgbx_rgb2x.py albedo --src data/rgbx_c2/fast_turn/seed0_img --out runs/rgbx_albedo/fast_turn [--frames 150]

Official call (rgb2x/gradio_demo_rgb2x.py): DDIM rescale_betas_zero_snr + trailing, fp16, prompt per AOV, required_aovs=[aov], seed.
Deviations (logged): 512 x 512 input is used as is (the demo resizes the long side to 1000); steps default 50 for conv, 30 for albedo.
The repo targets diffusers 0.20; with the installed diffusers only the `randn_tensor` import is patched.
"""
import argparse, json, os, sys, urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image

RAW = "https://raw.githubusercontent.com/zheng95z/rgbx/main/rgb2x/"
PROMPTS = {"albedo": "Albedo (diffuse basecolor)", "normal": "Camera-space Normal"}


def fetch_code(dst="/tmp/rgb2x_code"):
    os.makedirs(dst, exist_ok=True)
    for f in ("pipeline_rgb2x.py", "load_image.py"):
        p = Path(dst) / f
        if not p.exists():
            urllib.request.urlretrieve(RAW + f, p)
    q = Path(dst) / "pipeline_rgb2x.py"
    s = q.read_text()
    s = s.replace("from diffusers.utils import CONFIG_NAME, BaseOutput, deprecate, logging, randn_tensor",
                  "from diffusers.utils import CONFIG_NAME, BaseOutput, deprecate, logging\nfrom diffusers.utils.torch_utils import randn_tensor")
    q.write_text(s)
    sys.path.insert(0, dst)


def build():
    from diffusers import DDIMScheduler
    from pipeline_rgb2x import StableDiffusionAOVMatEstPipeline
    pipe = StableDiffusionAOVMatEstPipeline.from_pretrained("zheng95z/rgb-to-x", torch_dtype=torch.float16).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, rescale_betas_zero_snr=True, timestep_spacing="trailing")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def predict(pipe, photo, aov, steps, seed):
    """photo [3,H,W] float in [0,1] as the official loader returns it (linear after **2.2). Returns [3,H,W] in [0,1] as the pipeline outputs."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    out = pipe(prompt=PROMPTS[aov], photo=photo.to("cuda"), num_inference_steps=steps, height=photo.shape[1], width=photo.shape[2],
               generator=gen, required_aovs=[aov], output_type="np" if False else "pil").images[0][0]
    return torch.from_numpy(np.asarray(out, dtype=np.float32) / 255.0).permute(2, 0, 1)


def load_ldr(path):
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(img).permute(2, 0, 1) ** 2.2  # official load_ldr_image(from_srgb=True)


def srgb_enc(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def conv(args):
    from wpr.seqio import load_pack
    pipe = build()
    rows = {}
    signs = [(sx, sy, sz) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]
    os.makedirs(args.out, exist_ok=True)
    for tr in ("fast_turn", "slow_forward", "static"):
        seq = load_pack(Path(args.pack) / tr, n_frames=1)
        ref = torch.from_numpy(np.load(Path(args.pack) / tr / "reference" / "00000.npy")).float()
        img = srgb_enc(ref * seq.exposure)  # display encoded, as the packs' frame 0 stand-in
        Image.fromarray((img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(f"{args.out}/{tr}_lit.png")
        photo = load_ldr(f"{args.out}/{tr}_lit.png")
        pred = predict(pipe, photo, "normal", args.steps, 0)
        n_pred = torch.nn.functional.normalize(pred * 2 - 1, dim=0, eps=1e-6)
        Image.fromarray((pred.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(f"{args.out}/{tr}_pred_normal.png")
        gb = seq.gb[0]
        R = seq.poses[0][:3, :3].float()
        n_cv = torch.einsum("ij,jhw->ihw", R, gb.normal)  # OpenCV camera frame
        cov = gb.depth > 0
        sc = {}
        for s in signs:
            n_s = n_cv * torch.tensor(s, dtype=torch.float32)[:, None, None]
            cos = (n_pred * n_s).sum(0)[cov]
            sc[str(s)] = {"median": float(cos.median()), "mean": float(cos.mean())}
        rows[tr] = sc
        best = max(sc, key=lambda k: sc[k]["median"])
        print(tr, "best", best, sc[best], flush=True)
    pooled = {k: float(np.median([rows[t][k]["median"] for t in rows])) for k in rows["fast_turn"]}
    order = sorted(pooled, key=pooled.get, reverse=True)
    best, second = order[0], order[1]
    best_each = {t: max(rows[t], key=lambda k: rows[t][k]["median"]) for t in rows}
    accept = (all(b == best for b in best_each.values()) and pooled[best] - pooled[second] >= 0.10 and pooled[best] >= 0.3)
    res = {"per_image": rows, "pooled_median_cos": pooled, "best": best, "second": second, "best_per_image": best_each,
           "accepted": bool(accept), "steps": args.steps}
    json.dump(res, open(f"{args.out}/conv_result.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_image"}, indent=1))


def albedo(args):
    pipe = build()
    os.makedirs(args.out, exist_ok=True)
    files = sorted(Path(args.src).glob("*.png"))[: args.frames]
    for i, f in enumerate(files):
        dst = Path(args.out) / f.name
        if dst.exists():
            continue
        pred = predict(pipe, load_ldr(f), "albedo", args.steps, 0)
        Image.fromarray((pred.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(dst)
        if i % 10 == 0:
            print("albedo", i, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["conv", "albedo"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--src")
    ap.add_argument("--pack", default="data/seq/bistro_interior")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--steps", type=int, default=50)
    a = ap.parse_args()
    fetch_code()
    conv(a) if a.mode == "conv" else albedo(a)
