"""G-K1 / G-K2 on real Bistro G-buffer pairs, plus the microbenchmark for kernels/BENCH.md.

Run (WSL):  source scripts/wsl_cuda_env.sh; python scripts/kernel_gate.py [--no-bench]
Writes runs/<date>_<id>_kernel_gate/{config.yaml,commit.txt,frames.csv,summary.json}.
Inputs to GTAA here are STAND-INS (display-encoded base colour + noise as 'current', same without noise as history):
kernel correctness does not depend on the content; model outputs are used in the Move 1 eval, not here.
Latency: local RTX 3070 only, run with nothing else on the GPU.
"""
import argparse, json, statistics, sys
import numpy as np
import torch
import torch.nn.functional as F

from wpr import runlog
from wpr.kernels import ops
from wpr.reproject.gtaa_ref import gtaa_ref, resolve_ref
from wpr.reproject.reproject import GBuffer, reproject
from wpr.seqio import load_pack

PACKS = ["bistro_interior/fast_turn", "bistro_interior/slow_forward", "bistro_interior/static",
         "bistro_exterior/fast_turn", "bistro_exterior/slow_forward", "bistro_exterior_st/static"]


def standin(gb, gen, noise):
    img = gb.basecolor.clamp(0, 1) ** (1 / 2.2)
    return (img + noise * torch.randn(img.shape, device=img.device, generator=gen)).clamp(0, 1)


def pct(x, q):
    return float(np.percentile(np.asarray(x), q))


def timeit(fn, n=200, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize()
        ts.append(a.elapsed_time(b))
    return {"p50_ms": pct(ts, 50), "p95_ms": pct(ts, 95), "n": n}


def resize_gb(gb, h, w):
    r = lambda x, m: F.interpolate(x[None].float(), size=(h, w), mode=m)[0]  # noqa: E731
    d = F.interpolate(gb.depth[None, None], size=(h, w), mode="nearest")[0, 0]
    return GBuffer(depth=d, normal=r(gb.normal, "nearest"), basecolor=r(gb.basecolor, "nearest"),
                   roughness=r(gb.roughness, "nearest"), metallic=r(gb.metallic, "nearest"), mask=d > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()
    run_dir = runlog.new_run("kernel_gate", {"packs": PACKS, "alpha": 0.1, "stride": args.stride})
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(0)
    rows = []
    for pk in PACKS:
        seq = load_pack(runlog.REPO / "data/seq" / pk, device="cpu")
        K, T = seq.K, len(seq.gb)
        for t in range(1, T, args.stride):
            g0, g1 = seq.gb[t - 1].to(dev), seq.gb[t].to(dev)
            p0, p1 = seq.poses[t - 1], seq.poses[t]
            cur, hist = standin(g1, gen, 0.05), standin(g0, gen, 0.0)
            ref = reproject(hist, g0, g1, p0, p1, K)
            warped, valid, reason, motion = ops.reproject_cuda(hist, g0, g1, p0, p1, K)
            r_out, r_valid, _ = gtaa_ref(cur, hist, g0, g1, p0, p1, K, 0.1)
            k_out, k_valid, _ = ops.gtaa_cuda(cur, hist, g0, g1, p0, p1, K, 0.1)
            diff = (k_out - r_out).abs().amax(0)
            rows.append({"pack": pk, "frame": t,
                         "k1_max_abs_warp": float((warped - ref.warped).abs().max()),
                         "k1_mask_agree": float((valid == ref.valid).float().mean()),
                         "k1_reason_agree": float((reason == ref.reason).float().mean()),
                         "k1_n_mask_diff": int((valid != ref.valid).sum()),
                         "k2_max_abs": float(diff.max()),
                         "k2_n_gt_1e3": int((diff > 1e-3).sum()),
                         "frac_valid": float(ref.valid.float().mean())})
    runlog.write_frames_csv(run_dir, rows)
    s = {"k1": {"max_abs_warp_over_all_pairs": max(r["k1_max_abs_warp"] for r in rows),
                "min_mask_agree": min(r["k1_mask_agree"] for r in rows),
                "mean_mask_agree": statistics.mean(r["k1_mask_agree"] for r in rows),
                "pairs": len(rows)},
         "k2": {"max_abs_over_all_pairs": max(r["k2_max_abs"] for r in rows),
                "pairs_with_error_gt_1e-3": sum(r["k2_max_abs"] > 1e-3 for r in rows),
                "pixels_gt_1e-3_total": sum(r["k2_n_gt_1e3"] for r in rows)},
         "per_pack": {}}
    for pk in PACKS:
        rr = [r for r in rows if r["pack"] == pk]
        s["per_pack"][pk] = {"pairs": len(rr), "k1_max_abs": max(r["k1_max_abs_warp"] for r in rr),
                             "k1_min_mask_agree": min(r["k1_mask_agree"] for r in rr),
                             "k2_max_abs": max(r["k2_max_abs"] for r in rr)}
    s["gpu"] = torch.cuda.get_device_name(0)
    s["torch"] = torch.__version__

    if not args.no_bench:
        seq = load_pack(runlog.REPO / "data/seq/bistro_interior/slow_forward", n_frames=30, device="cpu")
        t = 20
        bench = {}
        for name, (h, w) in {"512x512": (512, 512), "1920x1080": (1080, 1920)}.items():
            g0, g1 = seq.gb[t - 1].to(dev), seq.gb[t].to(dev)
            Kk = seq.K.clone()
            if (h, w) != (512, 512):
                g0, g1 = resize_gb(g0, h, w), resize_gb(g1, h, w)
                Kk[0] *= w / 512; Kk[1] *= h / 512
            p0, p1 = seq.poses[t - 1], seq.poses[t]
            cur, hist = standin(g1, gen, 0.05), standin(g0, gen, 0.0)
            prm = ops.geo_params(p0, p1, Kk)
            b = {}
            b["reproject_ref_pytorch"] = timeit(lambda: reproject(hist, g0, g1, p0, p1, Kk))
            b["reproject_cuda"] = timeit(lambda: ops.reproject_cuda(hist, g0, g1, p0, p1, Kk, params=prm))
            b["gtaa_ref_pytorch"] = timeit(lambda: gtaa_ref(cur, hist, g0, g1, p0, p1, Kk, 0.1))
            b["gtaa_cuda_fused_smem"] = timeit(lambda: ops.gtaa_cuda(cur, hist, g0, g1, p0, p1, Kk, 0.1, params=prm, smem=True))
            b["gtaa_cuda_fused_nosmem"] = timeit(lambda: ops.gtaa_cuda(cur, hist, g0, g1, p0, p1, Kk, 0.1, params=prm, smem=False))
            b["gtaa_cuda_unfused_2kernels"] = timeit(lambda: ops.gtaa_unfused_cuda(cur, hist, g0, g1, p0, p1, Kk, 0.1, params=prm))
            bench[name] = b
        s["bench"] = bench
    (run_dir / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1)); print(run_dir)


if __name__ == "__main__":
    main()
