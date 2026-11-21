"""Why is the UNet stage 78 ms in an isolated call (unet_accel.py) but ~185 ms per step inside the pipeline (move1_latency)?"""
import sys, json, numpy as np, torch
from wpr import config as C
from wpr.diffusion.methods import frame0
from wpr.diffusion.profiler import StageTimer
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.eval import references as ref
from wpr.raster import gbuffer_io as gio
from wpr.seqio import load_pack, to_raw_frame
sys.path.insert(0, str(C.REPO / "scripts"))
from unet_accel import capture_unet_inputs, time_unet

cfg = C.load_config("configs/m2_speed.yaml"); conv = C.convention(cfg); fd = C.build_frame_diffuser(cfg)
seq = load_pack(C.REPO / cfg["pack"] / "fast_turn", n_frames=12); dev = fd.device
img0, _ = frame0(fd, seq, conv, 0); prev = quantize8(img0)
base0 = gio.to_fd_channels(to_raw_frame(seq.gb[0].to(dev), seq.poses[0]), conv)["basecolor"]
gbuf, _ = ref.gbuffer_for(seq.gb[1].to(dev), seq.poses[1], conv, prev, base0)
ng, vg = fd.generators(frame_seed(0, 1)); cond = fd.encode_image(prev, generator=vg)
noise = fd.initial_noise(ng, 512, 512)
inp = capture_unet_inputs(fd, gbuf, cond, noise)
res = {}
res["isolated_unet_ms"] = time_unet(fd, inp)
for label in ("pipeline_unet_stage_3steps_total_ms", "pipeline_again"):
    tm = StageTimer(enabled=True); xs = []
    for i in range(30):
        tm.begin_frame(); fd.denoise(gbuf, cond, 3, noise.clone(), tm); tm.end_frame()
    xs = [f["unet"] * 1e3 for f in tm.frames[10:]]; cs = [f["controlnet"] * 1e3 for f in tm.frames[10:]]
    res[label] = {"unet_p50": float(np.median(xs)), "controlnet_p50": float(np.median(cs))}
# (1) isolated, but synchronise after every call (what the stage timer does)
import time
ts = []
for _ in range(60):
    torch.cuda.synchronize(); t0 = time.perf_counter(); fd.unet(**inp); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
res["isolated_sync_each_call_ms_p50"] = float(np.median(ts[10:]))
# (2) event timing of the unet forward inside denoise, no StageTimer
orig = fd.unet.forward; ev = []
def spy(*a, **k):
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record(); r = orig(*a, **k); e1.record(); ev.append((e0, e1)); return r
fd.unet.forward = spy
for i in range(10): fd.denoise(gbuf, cond, 3, noise.clone())
torch.cuda.synchronize(); fd.unet.forward = orig
res["inpipeline_events_ms_p50"] = float(np.median([a.elapsed_time(b) for a, b in ev[6:]]))
# isolated again, but with the real per-step inputs of step 2 and 3 (different t / latents)
res["isolated_after"] = time_unet(fd, inp)
from wpr import runlog
run_dir = runlog.new_run("unet_diag", dict(cfg), "configs/m2_speed.yaml")
res["gpu"] = torch.cuda.get_device_name(0)
(run_dir / "summary.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1), run_dir)
