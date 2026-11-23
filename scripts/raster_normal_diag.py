"""Diagnose the normal mismatch between kernels/raster.cu and the Blender normal pass (Closeout step 5): conventions or normal maps?
Per pixel angle between the Blender normal and (a) the interpolated vertex normal, (b) the flat face normal, (c) the negated interpolated normal;
per material medians; fraction of pixels above 5 / 20 degrees. Run dir runs/<date>_raster_normal_diag."""
import json
import numpy as np
import torch

from wpr import runlog
from wpr.kernels.raster import rasterize
from wpr.seqio import load_pack

m = np.load(runlog.REPO / "data/raster/bistro_interior_mesh.npz")
dev = "cuda"
pos, nrm = torch.from_numpy(m["pos"]).to(dev), torch.from_numpy(m["nrm"]).to(dev)
mat, mc = torch.from_numpy(m["mat"]).to(dev), torch.from_numpy(m["mat_color"]).to(dev)
res = {}
rd = runlog.new_run("raster_normal_diag", {"views": "fast_turn 0,30,60,140; slow_forward 30"})
for tr, ts in (("fast_turn", (0, 30, 60, 140)), ("slow_forward", (30,))):
    seq = load_pack(runlog.REPO / "data/seq/bistro_interior" / tr, device="cpu")
    for t in ts:
        gb = seq.gb[t]
        out = rasterize(pos, nrm, mat, mc, seq.poses[t].numpy(), seq.K.numpy(), *gb.depth.shape)
        tid = out["tri_id"].cpu()
        hit = (tid >= 0) & (gb.depth > 0)
        ti = tid[hit].long().to(dev)
        p = pos[ti]
        fn = torch.nn.functional.normalize(torch.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], dim=1), dim=1).cpu()
        n_r = out["normal"].cpu()[:, hit].T
        n_b = gb.normal[:, hit].T
        sgn = torch.sign((fn * n_r).sum(1, keepdim=True)); sgn[sgn == 0] = 1
        fn = fn * sgn
        ang = lambda a, b: torch.rad2deg(torch.arccos((a * b).sum(1).clamp(-1, 1)))  # noqa: E731
        a_i, a_f, a_neg = ang(n_r, n_b), ang(fn, n_b), ang(-n_r, n_b)
        mats = mat[ti].cpu()
        pm = {}
        for k in mats.unique().tolist():
            s = mats == k
            if s.sum() > 500:
                pm[k] = {"pixels": int(s.sum()), "median_deg_interp": float(a_i[s].median()), "median_deg_face": float(a_f[s].median()), "p90_interp": float(a_i[s].quantile(0.9))}
        res[f"{tr}_{t}"] = {"median_interp": float(a_i.median()), "median_face": float(a_f.median()), "median_negated": float(a_neg.median()),
                            "frac_interp_gt5": float((a_i > 5).float().mean()), "frac_interp_gt20": float((a_i > 20).float().mean()),
                            "frac_face_gt5": float((a_f > 5).float().mean()),
                            "frac_pixels_from_materials_with_median_gt3": float(sum(v["pixels"] for v in pm.values() if v["median_deg_interp"] > 3) / hit.sum()),
                            "n_materials_over_500px": len(pm), "worst_materials": sorted(pm.items(), key=lambda kv: -kv[1]["pixels"] * kv[1]["median_deg_interp"])[:5]}
        print(tr, t, {k: v for k, v in res[f"{tr}_{t}"].items() if k != "worst_materials"}, flush=True)
(rd / "summary.json").write_text(json.dumps(res, indent=1))
print(rd)
