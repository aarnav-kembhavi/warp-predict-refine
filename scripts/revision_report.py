"""Builds docs/REVISION_RESULTS.md from docs/revision_csv/*.csv (re-runnable as more jobs finish). CPU only, no torch.

  python scripts/revision_analyze.py && python scripts/revision_report.py
"""
import glob
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CSV = REPO / "docs" / "revision_csv"
ALL = ["int_slow_forward", "int_fast_turn", "int_static", "ext_slow_forward", "ext_static", "ext_turn_A", "ext_turn_B", "ext_turn_C"]


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        return "nan" if np.isnan(v) else "%.4g" % v
    return str(v)


def md(df, cols=None):
    if df is None or len(df) == 0:
        return "(no data yet)\n\n"
    cols = cols or list(df.columns)
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        s += "| " + " | ".join(fmt(r[c]) for c in cols) + " |\n"
    return s + "\n"


def rd(name):
    p = CSV / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def main():
    e5 = sorted(glob.glob(str(REPO / "runs" / "*rev_e5_sweep*" / "e5_sweep.csv")))
    out = ["# REVISION_RESULTS.md: paper revision experiments E1 to E6 (branch exp/paper-revision)\n",
           "Criteria: `docs/PREREG_REVISION.md` (commit e48ed94, written before any run, unchanged). Every table below is generated from `docs/revision_csv/*.csv` by `scripts/revision_report.py`; each row names its run directory. No push.\n"]
    valid = rd("e_valid")
    have = set(valid.traj) if valid is not None else set()
    out.append("## 0. Status and deviations\n")
    out.append("| trajectory | E1/E2/E3 job | run directory |\n|---|---|---|\n")
    for t in ALL:
        r = valid[valid.traj == t] if valid is not None else None
        out.append("| %s | %s | %s |\n" % (t, "DONE" if t in have else "NOT AVAILABLE", r.run.iloc[0] if t in have else "-"))
    out.append("\n")
    if e5:
        CSV.mkdir(exist_ok=True, parents=True)
        shutil.copy(e5[-1], CSV / "e5_sweep.csv")
    out.append("## Validity of the new jobs against the stored same-seed runs\n\nMax abs difference between the recomputed LPIPS (seed 1 floor, step k = 3, FREEZE, BLUR) and the stored `frames.csv` of the existing oracle run of the same trajectory (same GPU type, T4):\n\n")
    out.append(md(valid))
    out.append("## E1. Multi-seed seed floor\n\n### Floor distribution (median over seeds 1..10 vs the single seed 1 floor)\n\n")
    out.append(md(rd("e_dist")))
    out.append("### R_k with the single seed floor and with the median floor (near zero floors, m < 0.01, excluded; the clamped columns include them with floor 0.01)\n\n")
    out.append(md(rd("e_rk")))
    out.append("### FREEZE and BLUR pass fractions and validity of each threshold\n\n")
    out.append(md(rd("e_valtab")))
    out.append("### Fraction of frames with R_3 below 1 and below 0.5\n\n")
    out.append(md(rd("e_frac")))
    out.append("### Oracle k histograms (frames per k)\n\n")
    out.append(md(rd("e_oracle")))
    out.append("### Outdoor replication rule (turns A, B, C), oracle 0.5x\n\n")
    out.append(md(rd("e_rep")))
    out.append("### Acceptance decisions: single seed floor vs median floor\n\n")
    dec = rd("e_dec")
    out.append(md(dec))
    if dec is not None and len(dec):
        ch = dec[dec.changed]
        out.append("**Decisions that change: %d of %d.**\n\n" % (len(ch), len(dec)))
        out.append(md(ch) if len(ch) else "None change.\n\n")
    out.append("## E2. Second metrics (DISTS, linear space RMSE) with the same protocol\n\n")
    out.append(md(rd("e_e2")))
    out.append("## E3. Closed loop of the fast configuration\n\n### Per trajectory\n\n")
    out.append(md(rd("e_e3")))
    out.append("### Per window\n\n")
    out.append(md(rd("e_e3w")))
    out.append("## E4. Exterior decoder\n\n")
    s4 = CSV / "e4_summary.csv"
    out.append(md(pd.read_csv(s4)) if s4.exists() else "NOT AVAILABLE: see section 0 and the deviations log.\n\n")
    out.append("## E5. Decomposition sensitivity (radius x epsilon)\n\nRun directory: `%s`. The (8, 1e-3) row reproduces the Gate A run `2026-11-20_162030_gate_a_demod_indoor` (M1 and flicker shares equal to 6 decimals).\n\n" % (Path(e5[-1]).parent.name if e5 else "none"))
    if e5:
        d = pd.read_csv(e5[-1])
        out.append(md(d))
        rows = []
        for (r, e), g in d.groupby(["radius", "eps"]):
            sl, st = g[g.traj == "slow_forward"].iloc[0], g[g.traj == "static"].iloc[0]
            rows.append(dict(radius=r, eps=e, slow_high_gt_low=sl.flick_high > sl.flick_low, static_high_gt_low=st.flick_high > st.flick_low,
                             slow_high_minus_low=sl.flick_high - sl.flick_low, static_high_minus_low=st.flick_high - st.flick_low, holds=bool(sl.flick_high > sl.flick_low and st.flick_high > st.flick_low)))
        out.append("### Does fine scale > smooth hold on slow_forward and static?\n\n" + md(pd.DataFrame(rows)))
    out.append("## E6. Relative latency on a T4\n\n")
    lat = sorted(glob.glob(str(REPO / "runs" / "kaggle" / "*e6*" / "runs" / "*" / "latency_t4.json")))
    if not lat:
        out.append("NOT AVAILABLE.\n\n")
    else:
        import json
        d = json.loads(Path(lat[-1]).read_text())
        rd_ = Path(lat[-1]).parent.name
        out.append("Run directory `runs/kaggle/rev-e6-t4/runs/%s` (%s, labelled T4; never compared with 3070 numbers). Interior fast_turn, 129 timed frames per pass, passes alternate B0, fast, B0, fast. Fast stack = 3 steps, TAESD encode, gdec_nog decode, plain accumulation a = 0.4, eager.\n\n" % (rd_, d["gpu"]))
        out.append(md(pd.DataFrame(d["passes"])))
        out.append("B0 / fast p50 ratio per pair: %s; median %.2f.\n\n" % (", ".join("%.2f" % x for x in d["ratio_pairs"]), d["ratio_median"]))
    tail = REPO / "scripts" / "revision_final_text.md"
    out.append(tail.read_text(encoding="utf-8") if tail.exists() else "")
    (REPO / "docs" / "REVISION_RESULTS.md").write_text("".join(out), encoding="utf-8")
    print("written", len("".join(out)))


if __name__ == "__main__":
    main()
