"""G-M2: UNet acceleration on the LOCAL RTX 3070. Variants tried in the preregistered order, each fully logged.

  python scripts/unet_accel.py configs/m2_speed.yaml [--variants eager,compile_default,compile_ro,compile_ro_fused]

For each variant:
  * UNet stage time: the UNet forward alone on a captured real input (first timestep of a 3 step schedule), CUDA events,
    20 warm-up + 200 timed calls, p50/p95.  (the ControlNet is not in this number)
  * quality: 3 step denoise + full VAE decode for N frames with the SAME seed and SAME inputs (open loop, fixed history:
    the frame 0 output), LPIPS (AlexNet) against the fp16 eager output of the same frame.
Failures are caught and written to the result with the traceback tail.
"""
import argparse, json, sys, time, traceback
import numpy as np
import torch

from wpr import config as C
from wpr import runlog
from wpr.diffusion.methods import frame0
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.eval import metrics
from wpr.eval import references as ref
from wpr.raster import gbuffer_io as gio
from wpr.seqio import load_pack, to_raw_frame


def pct(x, q):
    return float(np.percentile(np.asarray(x), q))


@torch.no_grad()
def capture_unet_inputs(fd, gbuf, cond, noise, steps=3):
    sched = fd.scheduler
    sched.set_timesteps(steps, device=fd.device)
    t = sched.timesteps[0]
    lat = noise * sched.init_noise_sigma
    model_in = sched.scale_model_input(lat, t)
    down, mid = fd.controlnet(model_in.to(fd.controlnet.dtype), t, encoder_hidden_states=fd.prompt_embeds.to(fd.controlnet.dtype),
                              controlnet_cond=gbuf.to(fd.controlnet.dtype), conditioning_scale=1.0, return_dict=False)
    return dict(sample=model_in.to(fd.unet.dtype), timestep=t, encoder_hidden_states=fd.prompt_embeds.to(fd.unet.dtype),
                extra_conditions=[cond.to(fd.unet.dtype)], controlnet_down_block_res_samples=[d.to(fd.unet.dtype) for d in down],
                controlnet_mid_block_res_sample=mid.to(fd.unet.dtype), return_dict=False)


@torch.no_grad()
def time_unet(fd, inputs, n=200, warm=20):
    for _ in range(warm):
        fd.unet(**inputs)
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fd.unet(**inputs); b.record(); b.synchronize()
        ts.append(a.elapsed_time(b))
    return {"p50_ms": pct(ts, 50), "p95_ms": pct(ts, 95), "n": n}


@torch.no_grad()
def render_set(fd, cases, steps=3):
    outs = []
    for gbuf, cond, noise in cases:
        lat = fd.denoise(gbuf, cond, steps, noise.clone())
        outs.append(fd.decode_latent(lat))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--variants", default="eager,compile_default,compile_ro,compile_ro_fused")
    ap.add_argument("--frames", type=int, default=8)
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    gpu = torch.cuda.get_device_name(0)
    assert "3070" in gpu
    run_dir = runlog.new_run("unet_accel", dict(cfg, variants=args.variants, frames=args.frames), args.config)
    seq = load_pack(C.REPO / cfg["pack"] / "fast_turn", n_frames=args.frames + 1)
    dev, seed = fd.device, cfg["seed"]
    img0, _ = frame0(fd, seq, conv, seed)
    prev = quantize8(img0)
    gb0 = seq.gb[0].to(dev)
    base0 = gio.to_fd_channels(to_raw_frame(gb0, seq.poses[0]), conv)["basecolor"]
    cases = []
    for t in range(1, args.frames + 1):
        gbuf, _ = ref.gbuffer_for(seq.gb[t].to(dev), seq.poses[t], conv, prev, base0)
        ng, vg = fd.generators(frame_seed(seed, t))
        cond = fd.encode_image(prev, generator=vg)
        cases.append((gbuf, cond, fd.initial_noise(ng, *gbuf.shape[-2:])))
    inputs = capture_unet_inputs(fd, *cases[0])
    orig_forward = fd.unet.forward
    res, eager_out = {"gpu": gpu, "torch": torch.__version__, "variants": {}}, None
    for name in args.variants.split(","):
        r = {}
        try:
            t0 = time.time()
            torch._dynamo.reset()
            fd.unet.forward = orig_forward
            if name != "eager" and "fused" in name and not getattr(fd, "_fused", False):
                fd.pipe.fuse_lora(); fd._fused = True
            if name == "eager":
                pass
            elif name == "eager_fused":
                pass
            elif name.startswith("compile"):
                mode = {"compile_default": "default", "compile_ro": "reduce-overhead", "compile_ro_fused": "reduce-overhead",
                        "compile_default_fused": "default", "compile_mat_fused": "max-autotune-no-cudagraphs",
                        "compile_ro_fused_cl": "reduce-overhead"}[name]
                if name.endswith("_cl"):
                    fd.unet.to(memory_format=torch.channels_last)
                fd.unet.forward = torch.compile(orig_forward, mode=mode, fullgraph=False, dynamic=False)
            else:
                raise ValueError(name)
            # first calls trigger compilation
            outs = render_set(fd, cases)
            r["first_pass_seconds_incl_compile"] = time.time() - t0
            r["unet_stage"] = time_unet(fd, inputs)
            if name == "eager":
                eager_out = outs
            lp = [metrics.lpips_distance(a, b) for a, b in zip(outs, eager_out)]
            r["lpips_vs_eager_per_frame"] = lp
            r["lpips_vs_eager_mean"] = float(np.mean(lp)); r["lpips_vs_eager_max"] = float(np.max(lp))
            r["max_abs_pixel_diff_max"] = float(max((a - b).abs().max() for a, b in zip(outs, eager_out)))
            if "eager" in res["variants"]:
                r["speedup_vs_eager_p50"] = res["variants"]["eager"]["unet_stage"]["p50_ms"] / r["unet_stage"]["p50_ms"]
            r["vram_peak_mb"] = torch.cuda.max_memory_reserved() / 2**20
            r["status"] = "ok"
        except Exception as e:  # logged, not fatal
            r["status"] = "failed"; r["error"] = repr(e)[:400]; r["traceback_tail"] = traceback.format_exc()[-1500:]
        res["variants"][name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k != "lpips_vs_eager_per_frame"}, indent=1), flush=True)
        (run_dir / "summary.json").write_text(json.dumps(res, indent=1))
        torch.cuda.empty_cache()
    print("run dir:", run_dir)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
