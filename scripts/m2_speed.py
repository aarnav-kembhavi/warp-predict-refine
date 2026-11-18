"""measurement-v2 Step 4d: frame time and stage breakdown on the LOCAL RTX 3070 only.

  python scripts/m2_speed.py configs/m2_speed.yaml

Per variant, closed loop on one trajectory (default fast_turn, 150 frames):
  pass 1 (uninstrumented): one cuda.synchronize per frame; frames 1..20 are warm up and dropped; median
          and p99 over the rest (>= 100 frames).
  pass 2 (instrumented): synchronize around every stage, for the stage breakdown (medians per stage).
The G-buffer of frame t (and t-1) is moved to the GPU before the timer starts: it stands in for the
rasterizer output, which is already on the GPU. Timed: G-buffer assembly, reprojection (only when a
variant needs it: TAA or a temporal decoder), condition encode (or none with cond: latent), denoising,
decode, TAA blend. Not timed: metrics, saving.
Variant keys as in decoder_eval.py, plus `steps`.
"""

import json
import sys
import time

import numpy as np
import torch

from wpr import config as C
from wpr import runlog
from wpr.diffusion.methods import frame0
from wpr.diffusion.profiler import StageTimer
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.eval import references as ref
from wpr.raster import gbuffer_io as gio
from wpr.reproject.reproject import reproject
from wpr.seqio import load_pack, to_raw_frame

sys.path.insert(0, str(C.REPO / "scripts"))
from decoder_eval import gdec, taesd  # noqa: E402


def run_variant(fd, seq, conv, v, seed, timer):
    dev, dt = fd.device, fd.vae.dtype
    steps = v["steps"]
    d = v.get("dec", "sd")
    enc = v.get("enc", "sd" if d == "sd" else "taesd")
    model = None if d in ("sd", "taesd") else gdec(fd, d)
    need_warp = "taa" in v or (model is not None and model.temporal)
    img0, lat0 = frame0(fd, seq, conv, seed)
    prev, prev_lat = quantize8(img0), lat0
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
        warp = None
        if need_warp:
            with timer.stage("reproject"):
                warp = reproject(prev[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
        with timer.stage("vae_encode"):
            if v.get("cond", "image") == "latent":
                cond = prev_lat
            elif enc == "taesd":
                cond = taesd(fd).encode(prev.to(dt) * 2 - 1).latents
            else:
                cond = fd.encode_image(prev, generator=vg)
        with timer.stage("noise_init"):
            noise = fd.initial_noise(ng, *gbuf.shape[-2:])
        lat = fd.denoise(gbuf, cond, steps, noise, timer)
        with timer.stage("vae_decode"):
            if d == "sd":
                out = fd.decode_latent(lat)
            elif d == "taesd":
                out = (taesd(fd).decode(lat.to(dt)).sample.float() / 2 + 0.5).clamp(0, 1)
            elif model.temporal:
                vm = warp.valid[None, None].to(dt)
                out = model(lat.to(dt), gbuf[:, :9].to(dt) * model.gscale, warp.warped[None].to(dt) * vm, vm).float().clamp(0, 1)
            else:
                out = model(lat.to(dt), gbuf[:, :9].to(dt) * model.gscale).float().clamp(0, 1)
        if "taa" in v:
            with timer.stage("taa"):
                a = float(v["taa"])
                m = warp.valid[None, None].float()
                out = (m * (a * out + (1 - a) * warp.warped[None]) + (1 - m) * out).clamp(0, 1)
        torch.cuda.synchronize()
        secs.append(time.perf_counter() - t0)
        timer.end_frame(steps=steps)
        prev, prev_lat, prev_base, gb_prev = quantize8(out), lat, base, gb_cur
    return secs


def main():
    cfg = C.load_config(sys.argv[1])
    assert cfg["precision"] == "fp16"
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    gpu = torch.cuda.get_device_name(0)
    assert "3070" in gpu, f"latency is reported from the local RTX 3070 only, not {gpu}"
    traj = cfg["trajectories"][0]
    run_dir = runlog.new_run(f"{cfg['name']}_{traj}", dict(cfg, trajectory=traj), sys.argv[1])
    seq = load_pack(C.REPO / cfg["pack"] / traj, n_frames=cfg["frames"])
    warm = cfg.get("warmup", 20)
    out = {"gpu": gpu, "trajectory": traj, "warmup_frames_dropped": warm, "variants": {}}
    for v in cfg["variants"]:
        secs = run_variant(fd, seq, conv, v, cfg["seed"], StageTimer(enabled=False))
        timed = secs[warm:]
        assert len(timed) >= 100, "need at least 100 timed frames"
        tim = StageTimer(enabled=True)
        run_variant(fd, seq, conv, v, cfg["seed"], tim)
        stages = {}
        for rec in tim.frames[warm:]:
            for k2, x in rec.items():
                if k2 != "steps":
                    stages.setdefault(k2, []).append(x * 1e3)
        out["variants"][v["name"]] = {
            "steps": v["steps"], "timed_frames": len(timed),
            "ms_p50": float(np.percentile(timed, 50) * 1e3), "ms_p99": float(np.percentile(timed, 99) * 1e3),
            "fps_p50": float(1.0 / np.percentile(timed, 50)),
            "stage_ms_median_instrumented": {k2: float(np.median(x)) for k2, x in stages.items()},
            "vram_peak_mb": float(torch.cuda.max_memory_reserved() / 2**20),
        }
        o = out["variants"][v["name"]]
        print(f"{v['name']:24s} p50 {o['ms_p50']:7.1f} ms  p99 {o['ms_p99']:7.1f} ms  ({o['timed_frames']} frames)  "
              + " ".join(f"{k2} {x:.1f}" for k2, x in o["stage_ms_median_instrumented"].items()), flush=True)
        (run_dir / "speed.json").write_text(json.dumps(out, indent=1))
    plot(out, run_dir)
    print("run dir:", run_dir, flush=True)


def plot(out, run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["gbuffer_prep", "reproject", "vae_encode", "noise_init", "controlnet", "unet", "scheduler", "vae_decode", "taa"]
    colors = ["#8c8c8c", "#b07aa1", "#4e79a7", "#bab0ac", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948"]
    names = list(out["variants"])
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(names), 4.2))
    bottom = np.zeros(len(names))
    for s, c in zip(order, colors):
        vals = np.array([out["variants"][n]["stage_ms_median_instrumented"].get(s, 0.0) for n in names])
        if vals.any():
            ax.bar(names, vals, bottom=bottom, color=c, label=s, width=0.6)
            bottom += vals
    for i, n in enumerate(names):
        ax.text(i, bottom[i] + 15, f"p50 {out['variants'][n]['ms_p50']:.0f} ms", ha="center", fontsize=8)
    ax.set_ylabel("ms per frame (stage medians, instrumented)")
    ax.set_title(f"Stage breakdown, {out['gpu']}, fp16, {out['trajectory']}")
    ax.legend(fontsize=7, ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=15, fontsize=8)
    plt.tight_layout()
    fig.savefig(run_dir / "stage_breakdown.png", dpi=150)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
