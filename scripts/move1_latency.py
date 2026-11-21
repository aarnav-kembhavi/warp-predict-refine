"""Move 1 latency on the LOCAL RTX 3070 only (nothing else running on the GPU). Same protocol as scripts/m2_speed.py:
closed loop on bistro_interior fast_turn, 150 frames, 20 warm-up dropped, p50/p99 over the rest (pass 1, one synchronize per
frame) and per stage medians (pass 2, synchronised per stage).

  python scripts/move1_latency.py

Configurations (name: steps, decoder, post processing, UNet):
  B0              10 steps, full SD VAE
  k3_ft           3 steps, fine tuned TAESD (gdec_nog), TAESD encode of the history
  k3_ft_taa       + plain TAA (alpha 0.1, reference reprojection of the pipeline: PyTorch)
  k3_ft_gtaa_ref  + GTAA, PyTorch reference (reference reproject + clamp/blend)
  k3_ft_gtaa_cuda + GTAA, fused CUDA kernel
  full_stack      k3_ft + GTAA CUDA + accelerated UNet (ControlLoRA merged + channels_last + torch.compile reduce-overhead; irreversible so it runs last)
Stages: gbuffer_prep, controlnet, unet, scheduler, vae_encode, vae_decode, reprojection (PyTorch warp), gtaa (blend or fused
kernel; the fused kernel does its own reprojection inside, so its `reprojection` is 0), noise_init, taa.
"""
import json, sys, time
import numpy as np
import torch

from wpr import config as C
from wpr import runlog
from wpr.diffusion.methods import frame0
from wpr.diffusion.profiler import StageTimer
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.eval import references as ref
from wpr.kernels import ops
from wpr.raster import gbuffer_io as gio
from wpr.reproject.gtaa_ref import resolve_ref, taa_plain
from wpr.reproject.reproject import reproject
from wpr.seqio import load_pack, to_raw_frame

sys.path.insert(0, str(C.REPO / "scripts"))
from decoder_eval import gdec, taesd  # noqa: E402

DEC = "runs/kaggle/m2-gdec-nog-t025/runs/gdec/gdec_nog.gdec"
ALPHA = 0.1
VARIANTS = [
    {"name": "B0", "steps": 10, "dec": "sd", "post": None},
    {"name": "k3_ft", "steps": 3, "dec": DEC, "post": None},
    {"name": "k3_ft_taa", "steps": 3, "dec": DEC, "post": "taa"},
    {"name": "k3_ft_gtaa_ref", "steps": 3, "dec": DEC, "post": "gtaa_ref"},
    {"name": "k3_ft_gtaa_cuda", "steps": 3, "dec": DEC, "post": "gtaa_cuda"},
    {"name": "full_stack", "steps": 3, "dec": DEC, "post": "gtaa_cuda", "accel": "compile"},
    {"name": "full_stack_trt", "steps": 3, "dec": DEC, "post": "gtaa_cuda", "accel": "trt"},
]


def run_variant(fd, seq, conv, v, seed, timer):
    dev, dt = fd.device, fd.vae.dtype
    steps, d, post = v["steps"], v["dec"], v["post"]
    model = None if d == "sd" else gdec(fd, d)
    enc = "sd" if d == "sd" else "taesd"
    img0, _ = frame0(fd, seq, conv, seed)
    prev = quantize8(img0)
    gb_prev = seq.gb[0].to(dev)
    prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[0]), conv)["basecolor"]
    secs = []
    for t in range(1, len(seq.gb)):
        gb_cur = seq.gb[t].to(dev)
        ng, vg = fd.generators(frame_seed(seed, t))
        torch.cuda.synchronize()
        timer.begin_frame()
        t0 = time.perf_counter()
        with timer.stage("gbuffer_prep"):
            gbuf, base = ref.gbuffer_for(gb_cur, seq.poses[t], conv, prev, prev_base)
        with timer.stage("vae_encode"):
            cond = taesd(fd).encode(prev.to(dt) * 2 - 1).latents if enc == "taesd" else fd.encode_image(prev, generator=vg)
        with timer.stage("noise_init"):
            noise = fd.initial_noise(ng, *gbuf.shape[-2:])
        lat = fd.denoise(gbuf, cond, steps, noise, timer)
        with timer.stage("vae_decode"):
            out = fd.decode_latent(lat) if model is None else model(lat.to(dt), gbuf[:, :9].to(dt) * model.gscale).float().clamp(0, 1)
        if post == "taa" or post == "gtaa_ref":
            with timer.stage("reprojection"):
                w = reproject(prev[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
            with timer.stage("gtaa" if post == "gtaa_ref" else "taa"):
                out = (resolve_ref(out[0], w.warped, w.valid, ALPHA) if post == "gtaa_ref"
                       else taa_plain(out[0], w.warped, w.valid, ALPHA))[None]
        elif post == "gtaa_cuda":
            with timer.stage("gtaa"):
                out = ops.gtaa_cuda(out[0], prev[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K, ALPHA)[0][None]
        torch.cuda.synchronize()
        secs.append(time.perf_counter() - t0)
        timer.end_frame(steps=steps)
        prev, prev_base, gb_prev = quantize8(out), base, gb_cur
    return secs


@torch.no_grad()
def validity_cases(fd, seq, conv, seed, n=8):
    """3 step full-VAE decoded frames from the fixed history (frame 0 output), same seeds and inputs for every call."""
    dev = fd.device
    img0, _ = frame0(fd, seq, conv, seed)
    prev = quantize8(img0)
    base0 = gio.to_fd_channels(to_raw_frame(seq.gb[0].to(dev), seq.poses[0]), conv)["basecolor"]
    outs = []
    for t in range(1, n + 1):
        gbuf, _ = ref.gbuffer_for(seq.gb[t].to(dev), seq.poses[t], conv, prev, base0)
        ng, vg = fd.generators(frame_seed(seed, t))
        cond = fd.encode_image(prev, generator=vg)
        outs.append(fd.decode_latent(fd.denoise(gbuf, cond, 3, fd.initial_noise(ng, 512, 512))))
    return outs


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma separated variant names")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-instrumented", action="store_true")
    args = ap.parse_args()
    cfg = C.load_config("configs/m2_speed.yaml")
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    gpu = torch.cuda.get_device_name(0)
    assert "3070" in gpu, f"latency only from the local RTX 3070, not {gpu}"
    run_dir = runlog.new_run("move1_latency" + args.tag, dict(cfg, variants=VARIANTS, alpha=ALPHA, only=args.only), "configs/m2_speed.yaml")
    seq = load_pack(C.REPO / cfg["pack"] / "fast_turn", n_frames=150)
    warm, out = 20, {"gpu": gpu, "torch": torch.__version__, "trajectory": "fast_turn", "variants": {}}
    ops.ext()  # build/load before timing
    for v in VARIANTS:
        if args.only and v["name"] not in args.only.split(","):
            continue
        if v.get("accel"):  # irreversible, so these run last. compile: merged LoRA + channels_last + torch.compile(reduce-overhead); trt: merged LoRA + TensorRT UNet and ControlNet
            eager_imgs = validity_cases(fd, seq, conv, cfg["seed"])
            fd.pipe.fuse_lora()
            if v["accel"] == "compile":
                fd.unet.to(memory_format=torch.channels_last)
                fd.unet.forward = torch.compile(fd.unet.forward, mode="reduce-overhead", fullgraph=False, dynamic=False)
            else:
                import trt_engines
                trt_engines.install(fd)
            acc_imgs = validity_cases(fd, seq, conv, cfg["seed"])
            from wpr.eval import metrics
            lp = [metrics.lpips_distance(a, b) for a, b in zip(acc_imgs, eager_imgs)]
            out.setdefault("validity_lpips_vs_eager", {})[v["name"]] = {"per_frame": lp, "max": float(max(lp)), "mean": float(np.mean(lp))}
            print(v["name"], "LPIPS vs fp16 eager (8 frames): max", max(lp), flush=True)
        import contextlib
        # TensorRT warns that enqueue on the legacy default stream adds synchronisations: run the TRT variant on a side stream
        side = torch.cuda.Stream() if v.get("accel") == "trt" else None
        sctx = (lambda: torch.cuda.stream(side)) if side is not None else contextlib.nullcontext
        with sctx():
            secs = run_variant(fd, seq, conv, v, cfg["seed"], StageTimer(enabled=False))
        timed = secs[warm:]
        assert len(timed) >= 100
        tim = StageTimer(enabled=True)
        if not args.no_instrumented or v.get("accel") or v["name"] == "k3_ft":
            with sctx():
                run_variant(fd, seq, conv, v, cfg["seed"], tim)
        stages = {}
        for rec in tim.frames[warm:]:
            for k2, x in rec.items():
                if k2 != "steps":
                    stages.setdefault(k2, []).append(x * 1e3)
        o = {"steps": v["steps"], "timed_frames": len(timed), "ms_p50": float(np.percentile(timed, 50) * 1e3),
             "ms_p99": float(np.percentile(timed, 99) * 1e3),
             "stage_ms_median_instrumented": {k2: float(np.median(x)) for k2, x in stages.items()},
             "vram_peak_mb": float(torch.cuda.max_memory_reserved() / 2**20)}
        out["variants"][v["name"]] = o
        print(f"{v['name']:18s} p50 {o['ms_p50']:7.1f} p99 {o['ms_p99']:7.1f} " +
              " ".join(f"{k}={x:.1f}" for k, x in o["stage_ms_median_instrumented"].items()), flush=True)
        (run_dir / "latency.json").write_text(json.dumps(out, indent=1))
    print("run dir:", run_dir)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
