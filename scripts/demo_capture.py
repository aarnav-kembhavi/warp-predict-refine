"""Capture frames, per-frame timings and GPU telemetry for the side-by-side demo page (demo/index.html).

For each interior trajectory, two closed-loop pipelines from the same shared frame 0 and the same seed per frame:
  ref   10 denoising steps from noise, full VAE (the reference B0)
  fast  3 steps from noise, full VAE, then reprojected temporal accumulation (a = 0.4); the accumulated frame is
        fed back as the next frame's condition. Both the raw 3-step frame and the accumulated frame are saved.
The paper's full fast configuration also uses a fine-tuned tiny decoder, merged adapters, CUDA graphs and TensorRT;
those weights and engines are not on this machine, so the timings here are for the subset above, on this GPU.

Usage (WSL, repo root):  bash scripts/wsl_run.sh python scripts/demo_capture.py [frames=60]
Output: demo/frames/<traj>/<variant>/<t>.jpg and demo/data.js
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image

from wpr import config as C
from wpr.diffusion.methods import frame0, gbuffer_tensor
from wpr.diffusion.sequence import frame_seed, quantize8
from wpr.raster import gbuffer_io as gio
from wpr.reproject.reproject import reproject
from wpr.seqio import load_pack, to_raw_frame

CFG = "configs/gate3_bistro_int.yaml"
TRAJS = ["fast_turn", "slow_forward", "static"]
ALPHA = 0.4
OUT = C.REPO / "demo"
SMI = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm",
       "--format=csv,noheader,nounits", "-lms", "100"]


def save_jpg(img01: torch.Tensor, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (img01[0].clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    Image.fromarray(arr).save(path, quality=86)


class Telemetry:
    """nvidia-smi sampled every 100 ms in a subprocess; each line is stamped on arrival."""

    def __init__(self):
        self.proc = subprocess.Popen(SMI, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.t0 = time.perf_counter()
        self.rows = []
        import threading
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.proc.stdout:
            parts = [p.strip() for p in line.split(",")]
            try:
                util, mem, total, power, temp, sm = (float(p) for p in parts)
            except ValueError:
                continue
            self.rows.append({"t": round(time.perf_counter() - self.t0, 3), "util": util, "mem": mem,
                              "mem_total": total, "power": power, "temp": temp, "sm": sm})

    def stop(self):
        self.proc.terminate()
        self.proc.wait(timeout=5)
        self.thread.join(timeout=2)
        return self.rows


def main():
    n_frames = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    cfg = C.load_config(CFG)
    conv = C.convention(cfg)
    fd = C.build_frame_diffuser(cfg)
    dev = fd.device
    data = {"gpu": torch.cuda.get_device_name(0), "alpha": ALPHA, "frames": n_frames, "scenes": {}}

    for traj in TRAJS:
        seq = load_pack(C.REPO / cfg["pack"] / traj, n_frames=n_frames + 1)
        img0, _ = frame0(fd, seq, conv, cfg["seed"])
        img0 = quantize8(img0)
        for v in ("ref", "fast_raw", "fast"):
            save_jpg(img0, OUT / "frames" / traj / v / "000.jpg")
        scene = {"frames": len(seq.gb), "methods": {}}

        for name, steps in (("ref", 10), ("fast", 3)):
            # Warm-up on frame 1 so the first timed frame is not a cold start.
            gb_prev, gb_cur = seq.gb[0].to(dev), seq.gb[1].to(dev)
            prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[0]), conv)["basecolor"]
            gbuf, _ = gbuffer_tensor(gb_cur, seq.poses[1], conv, img0, prev_base)
            for _ in range(2):
                fd.render_frame(gbuf, img0, steps, frame_seed(cfg["seed"], 1))
                if name == "fast":
                    reproject(img0[0], gb_prev, gb_cur, seq.poses[0], seq.poses[1], seq.K)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            tel = Telemetry()
            time.sleep(0.3)
            run_t0 = time.perf_counter() - tel.t0
            prev = img0
            ms, done_at = [], []
            for t in range(1, len(seq.gb)):
                torch.cuda.synchronize()
                t_start = time.perf_counter()
                gb_prev, gb_cur = seq.gb[t - 1].to(dev), seq.gb[t].to(dev)
                prev_base = gio.to_fd_channels(to_raw_frame(gb_prev, seq.poses[t - 1]), conv)["basecolor"]
                gbuf, _ = gbuffer_tensor(gb_cur, seq.poses[t], conv, prev, prev_base)
                image, _ = fd.render_frame(gbuf, prev, steps, frame_seed(cfg["seed"], t))
                raw = image
                if name == "fast":
                    warp = reproject(prev[0], gb_prev, gb_cur, seq.poses[t - 1], seq.poses[t], seq.K)
                    valid = warp.valid[None, None].to(image.dtype)
                    blended = ALPHA * image + (1 - ALPHA) * warp.warped[None].to(image.dtype)
                    image = valid * blended + (1 - valid) * image
                prev = quantize8(image)
                torch.cuda.synchronize()
                ms.append(round((time.perf_counter() - t_start) * 1000, 1))
                done_at.append(round(time.perf_counter() - tel.t0, 3))
                if name == "ref":
                    save_jpg(prev, OUT / "frames" / traj / "ref" / f"{t:03d}.jpg")
                else:
                    save_jpg(quantize8(raw), OUT / "frames" / traj / "fast_raw" / f"{t:03d}.jpg")
                    save_jpg(prev, OUT / "frames" / traj / "fast" / f"{t:03d}.jpg")
            time.sleep(0.3)
            rows = tel.stop()
            scene["methods"][name] = {
                "steps": steps, "ms": ms, "done_at": done_at, "run_start": round(run_t0, 3),
                "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
                "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
                "telemetry": rows,
            }
            med = sorted(ms)[len(ms) // 2]
            print(f"[{traj}] {name}: median {med} ms/frame over {len(ms)} frames", flush=True)
        data["scenes"][traj] = scene
        (OUT / "data.js").write_text("window.DEMO = " + json.dumps(data) + ";\n")
    print(f"wrote {OUT / 'data.js'}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
