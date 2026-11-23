"""DRAFT: compare kernels/raster.cu with the Blender G-buffers of the Bistro interior packs (PLAN.md Phase 1 criteria, reported, not claimed).
  python scripts/raster_vs_blender.py [--frames 0,30,60]   (mesh from scripts/blender_export_mesh.py)
Run dir: runs/<date>_raster_vs_blender/{config.yaml,commit.txt,frames.csv,summary.json}.
Criteria quoted from PLAN.md Phase 1: coverage IoU > 0.995; depth relative error < 1e-3 on >= 99.5% of pixels; normal angular error < 1 degree (median).
Albedo: the draft outputs a CONSTANT mean colour per material, not texture samples, so albedo is reported as information only.
"""
import argparse, time
import numpy as np
import torch

from wpr import runlog
from wpr.kernels.raster import rasterize
from wpr.seqio import load_pack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="0,30,60,100,140")
    ap.add_argument("--trajs", default="fast_turn,slow_forward")
    ap.add_argument("--mesh", default="bistro_interior_mesh.npz")
    ap.add_argument("--normal-maps", action="store_true")
    args = ap.parse_args()
    run_dir = runlog.new_run("raster_vs_blender", vars(args))
    m = np.load(runlog.REPO / "data/raster" / args.mesh)
    dev = "cuda"
    pos, nrm = torch.from_numpy(m["pos"]).to(dev), torch.from_numpy(m["nrm"]).to(dev)
    mat, mc = torch.from_numpy(m["mat"]).to(dev), torch.from_numpy(m["mat_color"]).to(dev)
    extra = {}
    if args.normal_maps:
        extra = dict(uv=torch.from_numpy(m["uv"]).to(dev), mat_nmap=torch.from_numpy(m["mat_nmap"]).to(dev), nmap=torch.from_numpy(m["nmap"]).to(dev))
    print("triangles", pos.shape[0], "normal maps", int(m["nmap"].shape[0]) if "nmap" in m else 0, flush=True)
    rows = []
    for tr in args.trajs.split(","):
        seq = load_pack(runlog.REPO / "data/seq/bistro_interior" / tr, device="cpu")
        H, W = seq.gb[0].depth.shape
        for t in [int(x) for x in args.frames.split(",")]:
            gb = seq.gb[t]
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = rasterize(pos, nrm, mat, mc, seq.poses[t].numpy(), seq.K.numpy(), H, W, **extra)
            torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1e3
            d_r, n_r, a_r = out["depth"].cpu(), out["normal"].cpu(), out["albedo"].cpu()
            d_b, n_b, a_b = gb.depth, gb.normal, gb.basecolor
            hit_r, hit_b = d_r > 0, d_b > 0
            inter, union = (hit_r & hit_b).sum().item(), (hit_r | hit_b).sum().item()
            both = hit_r & hit_b
            rel = ((d_r - d_b).abs() / d_b.clamp(min=1e-6))[both]
            cosang = (n_r * n_b).sum(0).clamp(-1, 1)[both]
            ang = torch.rad2deg(torch.arccos(cosang))
            rows.append({"traj": tr, "frame": t, "raster_ms_incl_binning": ms, "iou": inter / max(union, 1),
                         "frac_raster_only": ((hit_r & ~hit_b).sum() / union).item(), "frac_blender_only": ((~hit_r & hit_b).sum() / union).item(),
                         "depth_rel_err_median": rel.median().item(), "depth_frac_lt_1e-3": (rel < 1e-3).float().mean().item(),
                         "normal_deg_median": ang.median().item(), "normal_deg_p90": ang.quantile(0.9).item(),
                         "albedo_mean_abs_err_info": (a_r - a_b).abs()[:, both].mean().item()})
            print(rows[-1], flush=True)
    runlog.write_frames_csv(run_dir, rows)
    import json
    s = {k: float(np.median([r[k] for r in rows])) for k in rows[0] if k not in ("traj", "frame")}
    s["n_frames"] = len(rows); s["triangles"] = int(pos.shape[0])
    (run_dir / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1), run_dir)


if __name__ == "__main__":
    main()
