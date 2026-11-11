"""Sprint 0 smoke test: does this machine run the pipeline, and how fast?

  bash scripts/wsl_run.sh python scripts/smoke_test.py [--env Hillside] [--frames 5]

Prints GPU, VRAM, peak memory used, and seconds per frame of the fp16 10 step baseline on a
synthetic G-buffer (no assets needed). Copy the printed line into docs/HARDWARE.md.
Timings from this script are for orientation only; report numbers come from Person 1's card with
the full protocol (TEAM_PLAN.md Section 5, rule 1).
"""

import argparse
import os
import platform
import statistics
import time

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="Hillside")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    print(f"python {platform.python_version()}, torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("No CUDA device: the diffusion model cannot run here. Track G work is still possible.")
        return
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 2**30
    print(f"GPU: {props.name}, VRAM {vram_gb:.2f} GiB, compute capability {props.major}.{props.minor}")
    if vram_gb < 5.5:
        print("Less than ~5.5 GiB VRAM: fp16 inference needed 4.95 GB reserved on a 3070. Skipping the model run.")
        return

    try:
        import cupy as cp

        x = torch.ones(4, device="cuda")
        assert cp.from_dlpack(x).data.ptr == x.data_ptr()
        print("CuPy + DLPack zero copy: ok")
    except Exception as e:  # CuPy is needed by Track G only
        print(f"CuPy check failed: {e}")

    from wpr import config as C
    from wpr.diffusion.fd_wrapper import FrameDiffuser

    env_dir = os.path.join(C.models_dir(), args.env)
    if not os.path.isdir(env_dir):
        print(f"Weights not found in {env_dir}. Run: bash scripts/download_weights.sh {args.env}")
        return
    fd = FrameDiffuser(env_dir, prompt="Interior of a modern apartment at night", dtype=torch.float16)

    # Synthetic but valid 10 channel input: grey floor and wall split, near-white depth.
    h = w = 512
    g = torch.zeros(1, 10, h, w, device="cuda")
    g[:, 0:3] = 0.5
    g[:, 5, h // 2 :] = 1.0  # floor: normal +Z (Unreal up)
    g[:, 4, : h // 2] = 1.0  # wall: normal +Y
    g[:, 6] = 0.95
    g[:, 7] = 0.7
    g[:, 9] = 0.5
    g = g * 2 - 1
    prev = torch.full((1, 3, h, w), 0.5, device="cuda")

    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(args.warmup + args.frames):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        prev, _ = fd.render_frame(g, prev, 10, seed=i)
        torch.cuda.synchronize()
        if i >= args.warmup:
            times.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_reserved() / 2**30
    med = statistics.median(times)
    print(f"fp16, 10 steps, 512x512: {med:.2f} s/frame median over {len(times)} frames "
          f"(min {min(times):.2f}, max {max(times):.2f}); peak VRAM reserved {peak:.2f} GiB")
    print(f"HARDWARE.md row: | <name> | {props.name} | {vram_gb:.1f} GiB | {med:.2f} s | {peak:.2f} GiB | <driver/OS> |")


if __name__ == "__main__":
    main()
