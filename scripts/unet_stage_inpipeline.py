"""G-M2, in-pipeline measure: the `unet` stage of the stage breakdown (StageTimer, synchronised, summed over the 3 steps of a frame)
for each acceleration variant, plus frame LPIPS vs the unmerged eager output (same seed, same inputs). LOCAL RTX 3070.
  python scripts/unet_stage_inpipeline.py   -> runs/<date>_unet_stage_inpipeline/summary.json
"""
import json, sys, numpy as np, torch
from wpr import config as C
from wpr import runlog
from wpr.diffusion.methods import frame0
from wpr.diffusion.profiler import StageTimer
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.eval import metrics
from wpr.eval import references as ref
from wpr.raster import gbuffer_io as gio
from wpr.seqio import load_pack, to_raw_frame

cfg = C.load_config("configs/m2_speed.yaml"); conv = C.convention(cfg); fd = C.build_frame_diffuser(cfg)
assert "3070" in torch.cuda.get_device_name(0)
run_dir = runlog.new_run("unet_stage_inpipeline", dict(cfg), "configs/m2_speed.yaml")
seq = load_pack(C.REPO / cfg["pack"] / "fast_turn", n_frames=9); dev = fd.device
img0, _ = frame0(fd, seq, conv, 0); prev = quantize8(img0)
base0 = gio.to_fd_channels(to_raw_frame(seq.gb[0].to(dev), seq.poses[0]), conv)["basecolor"]
cases = []
for t in range(1, 9):
    gbuf, _ = ref.gbuffer_for(seq.gb[t].to(dev), seq.poses[t], conv, prev, base0)
    ng, vg = fd.generators(frame_seed(0, t)); cases.append((gbuf, fd.encode_image(prev, generator=vg), fd.initial_noise(ng, 512, 512)))
orig = fd.unet.forward
res = {"gpu": torch.cuda.get_device_name(0), "variants": {}}
eager_out = None
for name in ["eager", "eager_fused", "compile_ro_fused", "compile_ro_fused_cl", "eager_again"]:
    torch._dynamo.reset(); fd.unet.forward = orig
    if "fused" in name and not getattr(fd, "_fused", False):
        fd.pipe.fuse_lora(); fd._fused = True
    if name.startswith("compile"):
        if name.endswith("_cl"):
            fd.unet.to(memory_format=torch.channels_last)
        fd.unet.forward = torch.compile(orig, mode="reduce-overhead", fullgraph=False, dynamic=False)
    outs = [fd.decode_latent(fd.denoise(g, c, 3, n.clone())) for g, c, n in cases]  # warm-up / compile + quality
    tm = StageTimer(enabled=True); fr = []
    import time
    for i in range(40):
        g, c, n = cases[i % 8]
        torch.cuda.synchronize(); t0 = time.perf_counter(); tm.begin_frame()
        fd.denoise(g, c, 3, n.clone(), tm); torch.cuda.synchronize(); fr.append((time.perf_counter() - t0) * 1e3); tm.end_frame()
    r = {"unet_stage_ms_p50": float(np.median([f["unet"] * 1e3 for f in tm.frames[10:]])),
         "controlnet_stage_ms_p50": float(np.median([f["controlnet"] * 1e3 for f in tm.frames[10:]])),
         "denoise_total_ms_p50": float(np.median(fr[10:]))}
    if name == "eager": eager_out = outs
    r["lpips_vs_eager_max"] = float(max(metrics.lpips_distance(a, b) for a, b in zip(outs, eager_out)))
    res["variants"][name] = r
    print(name, r, flush=True)
    (run_dir / "summary.json").write_text(json.dumps(res, indent=1))
e = res["variants"]["eager"]["unet_stage_ms_p50"]
for k, v in res["variants"].items():
    v["unet_stage_speedup_vs_eager"] = e / v["unet_stage_ms_p50"]
(run_dir / "summary.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: round(v["unet_stage_speedup_vs_eager"], 3) for k, v in res["variants"].items()}), run_dir)
