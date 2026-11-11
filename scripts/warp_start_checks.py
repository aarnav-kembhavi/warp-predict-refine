"""Sanity checks for warp start before any real run (overnight Step 5). PROVISIONAL.

  python scripts/warp_start_checks.py configs/gate3_bistro_int.yaml

(a)  N = 10 through the warp start code path with a full noise start must reproduce the baseline
     (render_frame) bit for bit for the same seed and inputs.
(a2) Informative: N = 10 with add_noise applied to the warped start at timesteps[0] (not pure noise),
     LPIPS against the baseline.
(a3) Mid schedule restart: run the baseline loop to step s, take its latent x_s, and restart from it
     with a fresh scheduler at start_index s. If the timestep bookkeeping were off by one, the result
     would be visibly noisy or blurred. Reported as LPIPS against the uninterrupted baseline, for
     s = 2, 4, 6, 8 (N = 8, 6, 4, 2). Only the solver order of the first restarted step differs.
(b)  Static trajectory, N = 2, aligned: each output stays close to its previous output.
"""

import json
import sys

import numpy as np
import torch

from wpr import config as C
from wpr import runlog
from wpr.diffusion.methods import frame0, gbuffer_tensor
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.diffusion.warp_start import fill_invalid, render_warp_start
from wpr.eval import metrics
from wpr.raster import gbuffer_io as gio
from wpr.reproject.reproject import reproject
from wpr.seqio import load_pack, to_raw_frame


def main():
    cfg_path = sys.argv[1]
    cfg = C.load_config(cfg_path)
    run_dir = runlog.new_run("warp_start_checks", cfg, cfg_path)
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    dev = fd.device
    seed = cfg["seed"]
    out = {}

    seq = load_pack(C.REPO / cfg["pack"] / "slow_forward", n_frames=2)
    img0, _ = frame0(fd, seq, conv, seed)
    prev = quantize8(img0)
    gb0, gb1 = seq.gb[0].to(dev), seq.gb[1].to(dev)
    base0 = gio.to_fd_channels(to_raw_frame(gb0, seq.poses[0]), conv)["basecolor"]
    gbuf, base_disp = gbuffer_tensor(gb1, seq.poses[1], conv, prev, base0)
    warp = reproject(prev[0], gb0, gb1, seq.poses[0], seq.poses[1], seq.K)
    filled = fill_invalid(warp.warped, warp.valid, base_disp)[None]
    s = frame_seed(seed, 1)

    # (a)
    base_img, base_lat = fd.render_frame(gbuf, prev, 10, s)
    a_img, a_lat = render_warp_start(fd, gbuf, prev, 10, s, "pixel_unaligned", warped_filled=filled)
    out["a_bit_identical"] = bool(torch.equal(base_lat, a_lat))
    out["a_max_abs_latent_diff"] = float((base_lat.float() - a_lat.float()).abs().max())

    # (a2) add_noise at the first timestep of the warped start.
    noise_gen, vae_gen = fd.generators(s)
    cond = fd.encode_image(prev, generator=vae_gen)
    z0 = fd.encode_image(filled, generator=vae_gen)
    noise = fd.initial_noise(noise_gen)
    ts = fd.schedule(10)
    out["schedule_timesteps"] = [int(x) for x in ts]
    x = fd.scheduler.add_noise(z0.to(noise.dtype), noise, ts[0:1])
    a2 = fd.decode_latent(fd.denoise_from(gbuf, cond, 10, x, 0))
    out["a2_lpips_vs_baseline"] = metrics.lpips_distance(a2, base_img)

    # (a3) record the baseline trajectory step by step, then restart from the middle.
    noise_gen, vae_gen = fd.generators(s)
    cond = fd.encode_image(prev, generator=vae_gen)
    noise = fd.initial_noise(noise_gen)
    sched = fd.scheduler
    sched.set_timesteps(10, device=dev)
    xs = noise * sched.init_noise_sigma
    states = {0: xs.clone()}
    cnd = gbuf.to(fd.controlnet.dtype)
    for i, tt in enumerate(sched.timesteps.clone()):
        mi = sched.scale_model_input(xs, tt)
        down, mid = fd.controlnet(mi, tt, encoder_hidden_states=fd.prompt_embeds, controlnet_cond=cnd,
                                  conditioning_scale=1.0, return_dict=False)
        npred = fd.unet(mi, tt, encoder_hidden_states=fd.prompt_embeds, extra_conditions=[cond],
                        controlnet_down_block_res_samples=down, controlnet_mid_block_res_sample=mid,
                        return_dict=False)[0]
        xs = sched.step(npred, tt, xs, return_dict=False)[0]
        states[i + 1] = xs.clone()
    full = fd.decode_latent(states[10])
    out["a3_recorded_equals_baseline"] = bool(torch.equal(states[10], base_lat))
    out["a3"] = {}
    for start in (2, 4, 6, 8):
        restarted = fd.decode_latent(fd.denoise_from(gbuf, cond, 10, states[start], start))
        out["a3"][f"N{10 - start}_lpips"] = metrics.lpips_distance(restarted, full)
        out["a3"][f"N{10 - start}_psnr"] = metrics.psnr(restarted, full)

    # (b) static camera, N = 2, aligned, 12 frames closed loop.
    seq_s = load_pack(C.REPO / cfg["pack"] / "static", n_frames=12)
    img, _ = frame0(fd, seq_s, conv, seed)
    prev = quantize8(img)
    gb_prev = seq_s.gb[0].to(dev)
    prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq_s.poses[0]), conv)["basecolor"]
    b_lp, b_valid = [], []
    for t in range(1, 12):
        gb_cur = seq_s.gb[t].to(dev)
        gbuf, base_disp = gbuffer_tensor(gb_cur, seq_s.poses[t], conv, prev, prev_base)
        warp = reproject(prev[0], gb_prev, gb_cur, seq_s.poses[t - 1], seq_s.poses[t], seq_s.K)
        filled = fill_invalid(warp.warped, warp.valid, base_disp)[None]
        img, _ = render_warp_start(fd, gbuf, prev, 2, frame_seed(seed, t), "pixel_aligned", warped_filled=filled)
        b_lp.append(metrics.lpips_distance(img, prev))
        b_valid.append(float(warp.valid.float().mean()))
        prev, prev_base, gb_prev = quantize8(img), base_disp, gb_cur
    out["b_lpips_vs_prev_per_frame"] = b_lp
    out["b_lpips_vs_prev_mean"] = float(np.mean(b_lp))
    out["b_frac_valid_static"] = b_valid
    out["b_floor_reference_same_prev"] = 0.063

    runlog.write_summary(run_dir, out)
    runlog.append_index(run_dir, config=cfg_path, gpu=torch.cuda.get_device_name(0), precision=cfg["precision"],
                        scene=cfg.get("scene", ""), method="check", seed=seed,
                        notes=f"warp start checks: a={out['a_bit_identical']} b_mean={out['b_lpips_vs_prev_mean']:.4f} PROVISIONAL")
    print(json.dumps(out, indent=1))
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
