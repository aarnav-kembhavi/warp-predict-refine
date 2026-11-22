"""measurement-v2 Step 4: decoders and TAA in closed loop at k steps, against the same latent reference.

  python scripts/decoder_eval.py configs/m2_decoders_bistro_int.yaml [--trajectory fast_turn] [--frames 150]

Every variant runs k steps from noise, closed loop (its displayed output is the next frame's history),
seed frame_seed(seed, t) for every variant. Variant keys:
  dec     sd (full SD VAE decode) | taesd (stock tiny decoder) | <path to a gdec checkpoint>
  enc     sd | taesd: encoder for the ControlLoRA condition (default: sd for dec sd, taesd otherwise)
  cond    image (encode the previous displayed output) | latent (reuse the previous final latent)
  taa     alpha: weight of the current frame in an exponential blend with the reprojected previous
          displayed output on valid pixels (invalid pixels: current frame only). Absent = no TAA.
Per frame: LPIPS / PSNR of the displayed frame against the full SD VAE decode of the SAME latent
(docs/EVAL_PROTOCOL.md, decoder reference), flicker, tLPIPS on valid pixels, flicker floor.
"""

import argparse
import json

import numpy as np
import torch
from PIL import Image

from wpr import config as C
from wpr import runlog
from wpr.diffusion.methods import frame0
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.eval import metrics
from wpr.eval import references as ref
from wpr.eval.flicker import flicker_l1
from wpr.raster import gbuffer_io as gio
from wpr.reproject.reproject import reproject
from wpr.seqio import load_pack, to_raw_frame

_TAESD, _GDEC = [], {}


def taesd(fd):
    if not _TAESD:
        from diffusers import AutoencoderTiny
        _TAESD.append(AutoencoderTiny.from_pretrained("madebyollin/taesd").to(fd.device, fd.vae.dtype).eval())
    return _TAESD[0]


def gdec(fd, path):
    if path not in _GDEC:
        from wpr.diffusion import gdec as G
        _GDEC[path] = G.load(C.REPO / path, fd.device, fd.vae.dtype)
    return _GDEC[path]


def to_u8(img):
    return (img[0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)


def decode(fd, v, lat, gbuf, warp, dt):
    d = v.get("dec", "sd")
    if d == "sd":
        return fd.decode_latent(lat)
    if d == "taesd":
        return (taesd(fd).decode(lat.to(dt)).sample.float() / 2 + 0.5).clamp(0, 1)
    m = gdec(fd, d)
    g = gbuf[:, :9].to(dt) * m.gscale
    if m.temporal:
        vm = warp.valid[None, None].to(dt)
        return m(lat.to(dt), g, warp.warped[None].to(dt) * vm, vm).float().clamp(0, 1)
    return m(lat.to(dt), g).float().clamp(0, 1)


def run(cfg, cfg_path, traj, fd, conv, n_frames):
    seed, k = cfg["seed"], cfg["k"]
    run_dir = runlog.new_run(f"{cfg['name']}_{traj}", dict(cfg, trajectory=traj, frames=n_frames), cfg_path)
    (run_dir / "frames").mkdir(exist_ok=True)
    seq = load_pack(C.REPO / cfg["pack"] / traj, n_frames=n_frames)
    dev, dt = fd.device, fd.vae.dtype
    img0, lat_0 = frame0(fd, seq, conv, seed)
    T = len(seq.gb)
    summary = {}
    for v in cfg["variants"]:
        name = v["name"]
        enc = v.get("enc", "sd" if v.get("dec", "sd") == "sd" else "taesd")
        prev, prev_lat = quantize8(img0), lat_0
        gb_prev = seq.gb[0].to(dev)
        prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[0]), conv)["basecolor"]
        rows = []
        for t in range(1, T):
            gb_cur = seq.gb[t].to(dev)
            gbuf, base = ref.gbuffer_for(gb_cur, seq.poses[t], conv, prev, prev_base, cfg.get("sky_inject", "none"))
            ng, vg = fd.generators(frame_seed(seed, t))
            warp = reproject(prev[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
            if v.get("cond", "image") == "latent":
                cond = prev_lat
            elif enc == "taesd":
                cond = taesd(fd).encode(prev.to(dt) * 2 - 1).latents
            else:
                cond = fd.encode_image(prev, generator=vg)
            lat = fd.denoise(gbuf, cond, k, fd.initial_noise(ng, *gbuf.shape[-2:]))
            raw = decode(fd, v, lat, gbuf, warp, dt)
            out = raw
            if "taa" in v:
                a = float(v["taa"])
                m = warp.valid[None, None].float()
                out = (m * (a * raw + (1 - a) * warp.warped[None]) + (1 - m) * raw).clamp(0, 1)
            refimg = raw if v.get("dec", "sd") == "sd" else fd.decode_latent(lat)
            wb = reproject(prev_base, gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
            row = {"frame": t, "variant": name,
                   "lpips_vs_vae": metrics.lpips_distance(out, refimg), "psnr_vs_vae": metrics.psnr(out, refimg),
                   "flicker": flicker_l1(out, warp.warped[None], warp.valid),
                   "tlpips": ref.tlpips(out, warp.warped[None], warp.valid),
                   "flicker_floor": flicker_l1(base, wb.warped, wb.valid),
                   "frac_valid": float(warp.valid.float().mean())}
            rows.append(row)
            if t in cfg.get("contact_frames", []):
                Image.fromarray(to_u8(out)).save(run_dir / "frames" / f"{name}_{t:04d}.jpg", quality=92)
            prev, prev_lat, prev_base, gb_prev = quantize8(out), lat, base, gb_cur
        runlog.write_frames_csv(run_dir, rows, name=f"{name}.csv")
        s = {}
        for key in ("lpips_vs_vae", "psnr_vs_vae", "flicker", "tlpips", "flicker_floor"):
            x = [r[key] for r in rows if r[key] == r[key] and r[key] != float("inf")]
            s[key] = float(np.mean(x)) if x else float("nan")
            s[key + "_median"] = float(np.median(x)) if x else float("nan")
        s["gpu"] = torch.cuda.get_device_name(0)
        summary[name] = s
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        print(f"[{traj}] {name:24s} lpips_vs_vae {s['lpips_vs_vae']:.4f} psnr {s['psnr_vs_vae']:.2f} "
              f"flicker {s['flicker']:.4f} tlpips {s['tlpips']:.4f} (floor {s['flicker_floor']:.4f})", flush=True)
    print(f"[{traj}] run dir: {run_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--trajectory", default=None)
    ap.add_argument("--frames", type=int, default=None)
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    assert cfg["precision"] == "fp16"
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    for traj in ([args.trajectory] if args.trajectory else cfg["trajectories"]):
        run(cfg, args.config, traj, fd, conv, args.frames or cfg["frames"])


if __name__ == "__main__":
    with torch.inference_mode():
        main()
