"""Apply G-M1 (preregistered, docs/GATES.md + operationalisation in docs/SESSION_LOG.md) to move1_eval run dirs.
  python scripts/move1_gate_report.py <label>=<run_dir> ...   -> prints markdown tables and writes <run_dir>/gm1.json
"""
import json, sys
import numpy as np
import pandas as pd

def one(run):
    df = pd.read_csv(f"{run}/frames.csv")
    out = {"frames": len(df)}
    med = lambda c: float(np.nanmedian(df[c]))  # noqa: E731
    red = lambda n: 1 - df[f"{n}.flicker"] / df["raw.flicker"]  # noqa: E731
    for a in ("0.1", "0.2", "0.4"):
        t, g = f"taa{a}", f"gtaa_ref{a}"
        out[a] = {
            "a_flicker_reduction_median": {"taa": float(np.nanmedian(red(t))), "gtaa": float(np.nanmedian(red(g)))},
            "b_err_invalid_lpipsmap_median": {"taa": med(f"{t}.err_inv"), "gtaa": med(f"{g}.err_inv"),
                                              "gtaa_rel_lower": 1 - med(f"{g}.err_inv") / med(f"{t}.err_inv")},
            "b_ring_supplementary_median": {"taa": med(f"{t}.err_ring"), "gtaa": med(f"{g}.err_ring")},
            "c_q_raw_median": {"taa": med(f"{t}.q_raw"), "gtaa": med(f"{g}.q_raw")},
            "q_b0_median_supplementary": {"taa": med(f"{t}.q_b0"), "gtaa": med(f"{g}.q_b0")},
        }
        o = out[a]
        o["pass_a"] = o["a_flicker_reduction_median"]["gtaa"] >= o["a_flicker_reduction_median"]["taa"]
        o["pass_b"] = o["b_err_invalid_lpipsmap_median"]["gtaa_rel_lower"] >= 0.10
        o["pass_c"] = o["c_q_raw_median"]["gtaa"] <= o["c_q_raw_median"]["taa"]
        o["G-M1"] = bool(o["pass_a"] and o["pass_b"] and o["pass_c"])
        for base in ("freeze", "blur"):  # (d): per frame pass of (a) and (c) against plain TAA at the same alpha
            ok = (red(base) >= red(t)) & (df[f"{base}.q_raw"] <= df[f"{t}.q_raw"])
            o[f"d_{base}_frames_passing_a_and_c"] = float(ok.mean())
        o["d_valid"] = bool(o["d_freeze_frames_passing_a_and_c"] <= 0.1 and o["d_blur_frames_passing_a_and_c"] <= 0.1)
    out["gtaa_cuda_vs_ref_max_abs_in_chain"] = float(df["gtaa_cuda_vs_ref_max_abs"].max())
    out["gtaa_cuda_vs_ref_frames_over_1e-3"] = int((df["gtaa_cuda_vs_ref_max_abs"] > 1e-3).sum())
    # supplementary: matched flicker, is GTAA(0.1) below the TAA curve?
    out["supp_gtaa0.1_vs_taa0.4"] = {"flicker": [med("gtaa_ref0.1.flicker"), med("taa0.4.flicker")],
                                     "q_raw": [med("gtaa_ref0.1.q_raw"), med("taa0.4.q_raw")]}
    return out

for arg in sys.argv[1:]:
    label, run = arg.split("=")
    r = one(run)
    json.dump(r, open(f"{run}/gm1.json", "w"), indent=1)
    print(label, json.dumps(r, indent=1))
