"""Target program for Nsight Compute and for the fallback timing (Closeout step 4).

  ncu --set full -o runs/ncu_<id> python scripts/ncu_target.py ncu        # one launch of every kernel variant
  python scripts/ncu_target.py time --out runs/<dir>                     # CUDA event timing + correctness for every variant

Variants (reproject kernel): fp64 / fp32 geometry x coalesced / naive thread mapping; (GTAA): fused with / without shared memory x fp64 / fp32,
unfused (reproject + resolve). Correctness against the PyTorch reference (src/wpr/reproject) on a real Bistro pair.
"""
import argparse, json, sys
import numpy as np
import torch

from wpr import runlog
from wpr.kernels import ops
from wpr.reproject.gtaa_ref import gtaa_ref
from wpr.reproject.reproject import GBuffer, reproject
from wpr.seqio import load_pack

import torch.nn.functional as F


def resize_gb(gb, h, w):
    r = lambda x, m: F.interpolate(x[None].float(), size=(h, w), mode=m)[0]  # noqa: E731
    d = F.interpolate(gb.depth[None, None], size=(h, w), mode="nearest")[0, 0]
    return GBuffer(depth=d, normal=r(gb.normal, "nearest"), basecolor=r(gb.basecolor, "nearest"),
                   roughness=r(gb.roughness, "nearest"), metallic=r(gb.metallic, "nearest"), mask=d > 0)


def setup(size):
    seq = load_pack(runlog.REPO / "data/seq/bistro_interior/slow_forward", n_frames=30, device="cpu")
    t, dev = 20, "cuda"
    g0, g1 = seq.gb[t - 1].to(dev), seq.gb[t].to(dev)
    K = seq.K.clone()
    if size != 512:
        h, w = (1080, 1920) if size == 1080 else (size, size)
        g0, g1 = resize_gb(g0, h, w), resize_gb(g1, h, w)
        K[0] *= w / 512
        K[1] *= h / 512
    gen = torch.Generator(device=dev).manual_seed(0)
    img = lambda g, n: (g.basecolor.clamp(0, 1) ** (1 / 2.2) + n * torch.randn(g.basecolor.shape, device=dev, generator=gen)).clamp(0, 1)  # noqa: E731
    return g0, g1, seq.poses[t - 1], seq.poses[t], K, img(g1, 0.05), img(g0, 0.0)


VARIANTS = {
    "reproject_fp64_coalesced": lambda a: ops.reproject_cuda(a["hist"], a["g0"], a["g1"], a["p0"], a["p1"], a["K"], params=a["prm"], fp64=True, naive=False),
    "reproject_fp64_naive": lambda a: ops.reproject_cuda(a["hist"], a["g0"], a["g1"], a["p0"], a["p1"], a["K"], params=a["prm"], fp64=True, naive=True),
    "reproject_fp32_coalesced": lambda a: ops.reproject_cuda(a["hist"], a["g0"], a["g1"], a["p0"], a["p1"], a["K"], params=a["prm"], fp64=False, naive=False),
    "reproject_fp32_naive": lambda a: ops.reproject_cuda(a["hist"], a["g0"], a["g1"], a["p0"], a["p1"], a["K"], params=a["prm"], fp64=False, naive=True),
    "gtaa_fused_smem_fp64": lambda a: ops.gtaa_cuda(a["cur"], a["hist"], a["g0"], a["g1"], a["p0"], a["p1"], a["K"], 0.1, params=a["prm"], smem=True, fp64=True),
    "gtaa_fused_nosmem_fp64": lambda a: ops.gtaa_cuda(a["cur"], a["hist"], a["g0"], a["g1"], a["p0"], a["p1"], a["K"], 0.1, params=a["prm"], smem=False, fp64=True),
    "gtaa_fused_smem_fp32": lambda a: ops.gtaa_cuda(a["cur"], a["hist"], a["g0"], a["g1"], a["p0"], a["p1"], a["K"], 0.1, params=a["prm"], smem=True, fp64=False),
    "gtaa_fused_nosmem_fp32": lambda a: ops.gtaa_cuda(a["cur"], a["hist"], a["g0"], a["g1"], a["p0"], a["p1"], a["K"], 0.1, params=a["prm"], smem=False, fp64=False),
    "gtaa_unfused_2kernels_fp64": lambda a: ops.gtaa_unfused_cuda(a["cur"], a["hist"], a["g0"], a["g1"], a["p0"], a["p1"], a["K"], 0.1, params=a["prm"]),
}


def timeit(fn, n=200, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize()
        ts.append(a.elapsed_time(b))
    return {"p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95)), "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ncu", "time"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.mode == "ncu":
        g0, g1, p0, p1, K, cur, hist = setup(512)
        a = dict(g0=g0, g1=g1, p0=p0, p1=p1, K=K, cur=cur, hist=hist, prm=ops.geo_params(p0, p1, K))
        ops.ext()
        for n, f in VARIANTS.items():
            f(a)
        torch.cuda.synchronize()
        return
    run_dir = runlog.new_run("kernel_variants", {"variants": list(VARIANTS)})
    res = {"gpu": torch.cuda.get_device_name(0), "sizes": {}}
    for size in (512, 1080):
        g0, g1, p0, p1, K, cur, hist = setup(size)
        H, W = g1.depth.shape
        a = dict(g0=g0, g1=g1, p0=p0, p1=p1, K=K, cur=cur, hist=hist, prm=ops.geo_params(p0, p1, K))
        ref_w = reproject(hist, g0, g1, p0, p1, K)
        ref_g, ref_valid, _ = gtaa_ref(cur, hist, g0, g1, p0, p1, K, 0.1)
        rows = {}
        for n, f in VARIANTS.items():
            out = f(a)
            if n.startswith("reproject"):
                warped, valid = out[0], out[1]
                err = float((warped - ref_w.warped).abs().max())
                agree = float((valid == ref_w.valid).float().mean())
            else:
                o, valid = out[0], out[1]
                err = float((o - ref_g).abs().max())
                agree = float((valid == ref_valid).float().mean())
            t = timeit(lambda: f(a))
            # bytes moved (lower bound, ideal caching): per pixel reads depth_c, normal_c(3), base_c(3), mask_c + gathered history taps
            px = H * W
            if n.startswith("reproject"):
                b = px * (4 + 12 + 12 + 1 + 4 * (4 + 1) + 12 + 4 * 12 + 12) + px * (12 + 1 + 4)  # reads + writes (see NSIGHT.md)
            elif "unfused" in n:
                b = px * (4 + 12 + 12 + 1 + 4 * (4 + 1) + 12 + 4 * 12 + 12) + px * (12 + 1 + 4) + px * (12 + 12 + 1 + 12)
            else:
                b = px * (4 + 12 + 12 + 1 + 4 * (4 + 1) + 12 + 4 * 12 + 12 + 12) + px * (12 + 1)
            rows[n] = {**t, "max_abs_err_vs_ref": err, "mask_agreement": agree, "ideal_bytes": b,
                       "effective_GBps_at_p50": b / (t["p50_ms"] * 1e-3) / 1e9}
            print(size, n, rows[n], flush=True)
        res["sizes"][str(size)] = rows
    (run_dir / "summary.json").write_text(json.dumps(res, indent=1))
    print(run_dir)


if __name__ == "__main__":
    main()
