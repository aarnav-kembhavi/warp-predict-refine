"""Compare two raw Blender G-buffer directories frame by frame (the Kaggle vs local consistency check).

  python scripts/compare_gbuffer_raw.py <ref dir> <new dir> <first> <last> --out summary.json

Criterion (fixed in docs/SESSION_LOG.md before the Kaggle result was fetched): depth and position max abs difference
<= 1e-3 of the frame's value range; normal <= 1e-3 absolute; basecolor, roughness, metallic <= 1/255. All passes,
all frames. Reports per pass and frame the max abs difference and the number of pixels above tolerance.
"""
import argparse
import json
import sys

import numpy as np

from wpr.raster.gbuffer_io import read_exr

PASSES = {"depth": ("range", 1e-3), "position": ("range", 1e-3), "normal": ("abs", 1e-3),
          "basecolor": ("abs", 1 / 255), "roughness": ("abs", 1 / 255), "metallic": ("abs", 1 / 255)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("first", type=int)
    ap.add_argument("last", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    res, ok = [], True
    for i in range(a.first, a.last + 1):
        for p, (kind, tol) in PASSES.items():
            r = read_exr(f"{a.ref}/{p}_{i:04d}.exr").astype(np.float64)
            n = read_exr(f"{a.new}/{p}_{i:04d}.exr").astype(np.float64)
            if r.shape != n.shape:
                res.append({"frame": i, "pass": p, "error": f"shape {r.shape} vs {n.shape}"})
                ok = False
                continue
            d = np.abs(r - n)
            fin = np.isfinite(r) & np.isfinite(n)
            nonfin_mismatch = int((np.isfinite(r) != np.isfinite(n)).sum())
            rf = r[np.isfinite(r) & (np.abs(r) < 1e5)]  # Cycles writes about 1e10 for sky depth; exclude it from the range
            thr = tol * (float(np.ptp(rf)) if kind == "range" else 1.0)
            if kind == "range":
                fin = fin & (np.abs(r) < 1e5) & (np.abs(n) < 1e5)
            dm = float(d[fin].max())
            bad = int((d[fin] > thr).sum()) + nonfin_mismatch
            passed = bad == 0
            ok &= passed
            res.append({"frame": i, "pass": p, "max_abs": dm, "tolerance": thr, "pixels_over": bad,
                        "total": int(d.size), "passed": passed})
            print(f"frame {i} {p:10s} max_abs {dm:.3e}  tol {thr:.3e}  over {bad}/{d.size}  {'ok' if passed else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    if a.out:
        json.dump({"passed": ok, "rows": res}, open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
