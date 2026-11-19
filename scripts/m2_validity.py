"""Validity of a candidate replication viewpoint from G-buffers only (no diffusion, no oracle).

  python scripts/m2_validity.py <pack dir> [--name X]

Criteria fixed in docs/SESSION_LOG.md ("FINAL replication attempt: PREREGISTRATION"):
 (a) at most 5 of 150 frames are all-sky (no pixel with depth > 0);
 (b) max fraction disoccluded over frames 1..149 >= 0.06;
 (c) population std of fraction disoccluded over frames 1..149 >= 0.5 x 0.0351 = 0.01755 (original fast_turn).
Fraction disoccluded is references.frame_features on the same reproject warp as the oracle.
"""
import json
import sys

import numpy as np
import torch

from wpr import runlog
from wpr.eval import references as ref
from wpr.reproject.reproject import reproject
from wpr.seqio import load_pack

STD_ORIG = 0.0351  # original fast_turn, runs/kaggle/m2-oracle-ext-ft/... frames.csv (SESSION_LOG)


def main():
    pack = sys.argv[1]
    s = load_pack(pack)
    n = len(s.gb)
    sky = [int((g.depth > 0).sum() == 0) for g in s.gb]
    rows = []
    for t in range(1, n):
        w = reproject(torch.zeros(3, *s.gb[t].depth.shape), s.gb[t - 1], s.gb[t], s.poses[t - 1], s.poses[t], s.K)
        f = ref.frame_features(w, s.poses[t - 1], s.poses[t])
        rows.append({"frame": t, "all_sky": sky[t], **{k: f[k] for k in ("frac_disoccluded", "depth_edge_density", "frac_valid")}})
    x = np.array([r["frac_disoccluded"] for r in rows])
    res = {"pack": pack, "frames": n, "all_sky_frames": int(sum(sky)),
           "disocc_max": float(x.max()), "disocc_std": float(x.std()), "disocc_mean": float(x.mean()),
           "edges_mean": float(np.mean([r["depth_edge_density"] for r in rows])),
           "valid_mean": float(np.mean([r["frac_valid"] for r in rows])),
           "a_all_sky_le_5": bool(sum(sky) <= 5), "b_max_ge_0.06": bool(x.max() >= 0.06),
           "c_std_ge_half_orig": bool(x.std() >= 0.5 * STD_ORIG)}
    res["VALID"] = bool(res["a_all_sky_le_5"] and res["b_max_ge_0.06"] and res["c_std_ge_half_orig"])
    d = runlog.new_run("m2_validity", {"pack": pack, "criteria": "SESSION_LOG final preregistration"})
    runlog.write_frames_csv(d, rows)
    (d / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("run dir:", d)


if __name__ == "__main__":
    main()
