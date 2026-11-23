"""Generates docs/CODEC_RESULTS.md and docs/codec_csv/*.csv for E7, E8, E9 (docs/PREREG_CODEC.md). CPU only, no torch.

  python scripts/codec_report.py
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from revision_analyze import find_new, spearman  # noqa: E402

CSV = REPO / "docs" / "codec_csv"
E78 = {"int_slow_forward": "cdc-e78-sf", "int_fast_turn": "cdc-e78-ft", "int_static": "cdc-e78-st"}
E9K = {"int_slow_forward": "cdc-e9-int-sf", "int_fast_turn": "cdc-e9-int-ft", "int_static": "cdc-e9-int-st", "ext_slow_forward": "cdc-e9-ext-sf", "ext_static": "cdc-e9-ext-st",
       "ext_turn_A": "cdc-e9-fta", "ext_turn_B": "cdc-e9-ftb", "ext_turn_C": "cdc-e9-ftc"}
SEQ_ORDER = ["input", "codec_sdvae", "codec_taesd", "codec_ft_sdenc", "codec_ft_taesdenc", "b0", "frozen10", "ar3", "frozen3"]
CODECS = ["codec_sdvae", "codec_taesd", "codec_ft_sdenc", "codec_ft_taesdenc"]
COMP = ["low", "high", "R"]
ARMS = ["A1_steps", "A2_decoder", "A3_accum", "A5_encoder", "A4_fast_rawfeedback"]


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        return "nan" if np.isnan(v) else "%.4g" % v
    return str(v)


def md(df, cols=None):
    if df is None or len(df) == 0:
        return "(no data)\n\n"
    cols = cols or list(df.columns)
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        s += "| " + " | ".join(fmt(r[c]) for c in cols) + " |\n"
    return s + "\n"


LOCAL = {"cdc-e78-sf": "*codec_e78_bistro_interior_slow_forward", "cdc-e78-ft": "*codec_e78_bistro_interior_fast_turn", "cdc-e78-st": "*codec_e78_bistro_interior_static",
         "cdc-e9-int-ft": "*codec_e9_bistro_interior_fast_turn", "cdc-e9-int-st": "*codec_e9_bistro_interior_static", "cdc-e9-ftc": "*codec_e9_bistro_exterior_fast_turn_c1"}


def run_dir(kernel, pat):
    """Kaggle output of `kernel` if it has results, else (and for the kernel's duplicate `-b`) the local run of the same job."""
    need = "pairs_baseline.csv" if "e78" in kernel else "A5_encoder.csv"
    names = [kernel] + ([kernel + "-b"] if kernel == "cdc-e78-ft" else [])
    for n in names:
        h = [x for x in sorted(glob.glob(str(REPO / "runs" / "kaggle" / n / "runs" / pat))) if (Path(x) / need).exists()]
        if h:
            return Path(h[-1])
    if kernel in LOCAL:
        h = [x for x in sorted(glob.glob(str(REPO / "runs" / LOCAL[kernel]))) if (Path(x) / need).exists()]
        if h:
            return Path(h[-1])
    return None


def save(df, name):
    CSV.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV / f"{name}.csv", index=False)


def comp_stats(g, c):
    s = g[f"share_{c}"]
    return {"share_median": s.median(), "share_p10": s.quantile(0.1), "share_p90": s.quantile(0.9), "share_min": s.min(), "share_max": s.max(),
            "frac_share_lt0": float((s < 0).mean()), "frac_share_gt1": float((s > 1).mean()),
            "abs_share_median": g[f"abs_share_{c}"].median(), "direct_median": g[f"direct_{c}"].median()}


def e78_tables(out):
    base, grid, spec, summ = [], [], [], {}
    for label, k in E78.items():
        d = run_dir(k, "*codec_e78*")
        if d is None or not (d / "pairs_baseline.csv").exists():
            continue
        b = pd.read_csv(d / "pairs_baseline.csv")
        b["traj"], b["run"] = label, d.name
        base.append(b)
        if (d / "pairs_grid.csv").exists():
            g = pd.read_csv(d / "pairs_grid.csv")
            g["traj"], g["run"] = label, d.name
            grid.append(g)
        summ[label] = (d.name, json.loads((d / "summary.json").read_text()))
        if (d / "spectrum_radial.csv").exists():
            s = pd.read_csv(d / "spectrum_radial.csv")
            s["traj"] = label
            spec.append(s)
    rgbx = glob.glob(str(REPO / "runs" / "*codec_rgbx" / "pairs_baseline.csv"))
    rg = None
    if rgbx:
        rg = pd.read_csv(rgbx[-1])
        rg["traj"] = rg["traj"]
        rg["run"] = Path(rgbx[-1]).parent.name
    if not base:
        out.append("## E7 and E8\n\nNO DATA YET.\n\n")
        return None, None
    B = pd.concat(base)
    # ---------------- E7 flicker table
    rows, lines = [], []
    for label in E78:
        if label not in set(B.traj):
            continue
        g = B[B.traj == label]
        fl = {s: g[g.seq == s].flicker_disp for s in SEQ_ORDER if s in set(g.seq)}
        fin, fb0 = fl["input"].mean(), fl["b0"].mean()
        for s, v in fl.items():
            r = {"traj": label, "run": g.run.iloc[0], "seq": s, "flicker_mean": v.mean(), "flicker_median": v.median(), "excess_vs_input": v.mean() - fin}
            if s in CODECS:
                den = fb0 - fin
                r["R_codec"] = (v.mean() - fin) / den if abs(den) > 1e-6 else np.nan
            rows.append(r)
        sd = [r for r in rows if r["traj"] == label and r["seq"] == "codec_sdvae"][0]["R_codec"]
        verdict = "explains" if sd >= 0.5 else ("negligible" if sd <= 0.15 else "partial")
        lines.append((label, sd, verdict))
    T = pd.DataFrame(rows)
    save(T, "e7_flicker")
    out.append("## E7. Codec floor on Bistro\n\nInput = base colour x Lambert shading (`l = normalize(0.3, 0.8, 0.5)`, gain so the median covered luminance of frame 0 is 0.18); a Cycles sequence does not exist (only frame 0 of each pack has a render), skipped. Each frame goes independently through the codec. Flicker = paper Eq. 3 (display space, exact reprojection, valid pixels), mean and median over frames 1 to 149. `R_codec = (flicker_codec - flicker_input) / (flicker_B0 - flicker_input)`; B0 = the closed loop B0 recomputed in the same job (bit identical to `runs/kaggle/rev2-int-*`, checked below).\n\n")
    out.append(md(T))
    out.append("### Preregistered reading (SD VAE): explains if R_codec >= 0.5, negligible if <= 0.15, otherwise partial\n\n" + md(pd.DataFrame(lines, columns=["path", "R_codec_sdvae", "reading"])))
    chk = [{"traj": l, "run": summ[l][0], **{k: v for k, v in summ[l][1]["max_abs_consecutive_difference"].items()}} for l in summ]
    out.append("### Static check: max abs difference between consecutive outputs (identical input frames should give identical outputs; expectation confirmed if <= 1e-6 for every codec on the static path)\n\n" + md(pd.DataFrame(chk)))
    # ---------------- decomposition baseline
    rows = []
    for (label, s), g in B.groupby(["traj", "seq"]):
        for c in COMP:
            rows.append({"traj": label, "run": g.run.iloc[0], "seq": s, "component": c, "F_lin_median": g.F_lin.median(), "flicker_disp_mean": g.flicker_disp.mean(), **comp_stats(g, c)})
    if rg is not None:
        for (label, s), g in rg.groupby(["traj", "seq"]):
            for c in COMP:
                rows.append({"traj": label, "run": g.run.iloc[0], "seq": s, "component": c, "F_lin_median": g.F_lin.median(), "flicker_disp_mean": g.flicker_disp.mean(), **comp_stats(g, c)})
    D = pd.DataFrame(rows)
    D["seq"] = pd.Categorical(D.seq, SEQ_ORDER + ["rgbx_c1", "rgbx_c2"])
    D = D.sort_values(["traj", "seq", "component"])
    save(D, "decomp_baseline")
    out.append("### Decomposition (paper Section VII code, radius 8, eps 1e-3, all 149 frame pairs): shares with their per frame range, F_lin (linear L1 of the frame difference), absolute share magnitude (share x F_lin) and direct L1 of the component's difference\n\nRGB<->X rows (`rgbx_c1` = config (i) / run 1 renders, `rgbx_c2` = config (ii)) are the stored outputs, not rerun.\n\n")
    out.append(md(D))
    # ---------------- grid
    if grid:
        G = pd.concat(grid)
        rows = []
        for (label, s, r, e), g in G.groupby(["traj", "seq", "radius", "eps"]):
            rows.append({"traj": label, "seq": s, "radius": r, "eps": e, "n_pairs": len(g), "F_lin_median": g.F_lin.median(),
                         **{f"share_{c}": g[f"share_{c}"].median() for c in COMP}, **{f"direct_{c}": g[f"direct_{c}"].median() for c in COMP}})
        GT = pd.DataFrame(rows)
        save(GT, "decomp_grid")
        out.append("### Radius x epsilon grid (every third frame pair, median over frames; sequences input, SD VAE codec, B0, frozen 10 step)\n\n" + md(GT))
    # ---------------- spectrum
    rows = []
    for (label, s), g in B.groupby(["traj", "seq"]):
        rows.append({"traj": label, "seq": s, "band_frac_mean": g.band_frac.mean(), "band_frac_median": g.band_frac.median(), "n_frames_defined": int(g.band_frac.notna().sum())})
    S = pd.DataFrame(rows)
    save(S, "spectrum_band")
    if spec:
        save(pd.concat(spec), "spectrum_radial")
    out.append("### Spectrum: fraction of the total power of the reprojected luminance difference in the band 1/8 cycles/px +- 10% (per frame, then mean and median over frames; NaN = zero difference energy). The radially averaged profiles are in `docs/codec_csv/spectrum_radial.csv`.\n\n" + md(S))
    # ---------------- E8
    rows = []
    for label in E78:
        if label not in set(B.traj):
            continue
        g = B[B.traj == label]
        for s in ("b0", "frozen10", "ar3", "frozen3"):
            if s not in set(g.seq):
                continue
            x = g[g.seq == s]
            row = {"traj": label, "run": x.run.iloc[0], "seq": s, "flicker_disp_mean": x.flicker_disp.mean(), "F_lin_median": x.F_lin.median()}
            for c in COMP:
                row[f"direct_{c}"] = x[f"direct_{c}"].median()
                row[f"abs_share_{c}"] = x[f"abs_share_{c}"].median()
                row[f"share_{c}"] = x[f"share_{c}"].median()
            rows.append(row)
    E = pd.DataFrame(rows)
    save(E, "e8_table")
    out.append("## E8. Within-model autoregression control\n\n`b0` autoregressive 10 steps; `frozen10` / `frozen3` previous-frame input (condition image and irradiance source) frozen to frame 0's B0 output with frame 0's base colour; `ar3` autoregressive 3 step full VAE (same generation as E9 arm A1). Medians over frames of the shares, of F_lin, of the absolute share magnitudes and of the direct component magnitudes.\n\n")
    out.append(md(E))
    rr = []
    for label in E78:
        for a, b, tag in (("frozen10", "b0", "10 steps vs B0"), ("frozen3", "ar3", "3 steps vs ar3")):
            xa, xb = E[(E.traj == label) & (E.seq == a)], E[(E.traj == label) & (E.seq == b)]
            if len(xa) and len(xb):
                r = {"traj": label, "comparison": tag}
                for c in COMP:
                    r[f"ratio_direct_{c}"] = xa[f"direct_{c}"].iloc[0] / xb[f"direct_{c}"].iloc[0]
                    r[f"ratio_abs_share_{c}"] = xa[f"abs_share_{c}"].iloc[0] / xb[f"abs_share_{c}"].iloc[0]
                r["ratio_flicker"] = xa.flicker_disp_mean.iloc[0] / xb.flicker_disp_mean.iloc[0]
                rr.append(r)
    R = pd.DataFrame(rr)
    save(R, "e8_ratios")
    out.append("### Ratios frozen / autoregressive (preregistered rule on `ratio_direct_X`: suppresses X if >= 1.3 on at least 2 of 3 paths, no effect if in [0.85, 1.15] on at least 2 of 3 paths)\n\n" + md(R))
    verd = []
    for tag in ("10 steps vs B0", "3 steps vs ar3"):
        x = R[R.comparison == tag]
        for c in COMP:
            v = x[f"ratio_direct_{c}"]
            if len(v) == 3:
                verd.append({"comparison": tag, "component": c, "paths_ge_1.3": int((v >= 1.3).sum()), "paths_in_0.85_1.15": int(((v >= 0.85) & (v <= 1.15)).sum()),
                             "reading": "suppressed by autoregression" if (v >= 1.3).sum() >= 2 else ("no effect" if ((v >= 0.85) & (v <= 1.15)).sum() >= 2 else "inconclusive")})
    out.append("### Preregistered E8 reading\n\n" + (md(pd.DataFrame(verd)) if verd else "(needs all three interior paths)\n\n"))
    return B, lines


def e9_tables(out):
    rows, sumrows = [], []
    for label, k in E9K.items():
        d = run_dir(k, "*codec_e9*")
        e3d = find_new(label)
        if d is None or e3d is None or not (e3d / "e3.csv").exists():
            continue
        e3 = pd.read_csv(e3d / "e3.csv")
        F = e3["floor_cl_a_b"].values
        ok = F >= 0.02
        t = e3["frame"].values
        qs = {"FAST (E3)": e3["lpips_fast_b0a"].values / F}
        for a in ARMS:
            f = d / f"{a}.csv"
            if f.exists():
                qs[a] = pd.read_csv(f)["lpips_disp_b0a"].values / F
        med = {a: float(np.median(q[ok])) for a, q in qs.items()}
        for a, q in qs.items():
            r = {"traj": label, "arm": a, "run": d.name if a != "FAST (E3)" else e3d.name, "n_used": int(ok.sum()), "q_median": med[a], "spearman_t_q": spearman(t[ok], q[ok])}
            for lo, hi in [(1, 30), (31, 60), (61, 90), (91, 120), (121, 149)]:
                m = ok & (t >= lo) & (t <= hi)
                r[f"q_{lo}_{hi}"] = float(np.median(q[m])) if m.any() else np.nan
            first, last = float(np.median(q[ok & (t <= 30)])), float(np.median(q[ok & (t >= 91)]))
            r.update(first_window=first, last_window=last, rel_change=(last - first) / first, drift_flag=bool((last - first) / first > 0.25))
            rows.append(r)
        fast = med["FAST (E3)"]
        s = {"traj": label, "q_FAST": fast, "excess_FAST": fast - 1}
        for a in ARMS:
            if a in med and a != "A4_fast_rawfeedback":
                s[f"excess_{a}"] = med[a] - 1
                s[f"main_cause_{a}"] = bool(fast - 1 > 0 and (med[a] - 1) >= 0.6 * (fast - 1))
        if "A4_fast_rawfeedback" in med:
            s["q_A4"] = med["A4_fast_rawfeedback"]
            s["feedback_main_cause"] = bool(fast - 1 > 0 and (fast - med["A4_fast_rawfeedback"]) >= 0.6 * (fast - 1))
        sumrows.append(s)
    out.append("## E9. Closed loop ablation of the fast configuration\n\nFeeding back: in the fast configuration the model receives the ACCUMULATED frame (SESSION_LOG.md, code quoted). Arms: A1 steps only (3 steps, SD VAE, no accumulation), A2 decoder only (10 steps, gdec_nog), A3 accumulation only (10 steps, SD VAE, a = 0.4, accumulated frame fed back), A5 conditioning encoder only (10 steps, TAESD encode of the history; not requested, the fast configuration also changes it), A4 fast configuration with the raw frame fed back. `q = LPIPS(displayed frame, B0 loop a) / F_t`, `F_t` = E3 closed loop floor (two independent B0 loops, `e3.csv` of the path's revision run); frames with F_t < 0.02 are excluded. FAST = the E3 run (`rev2-*` run directory named in the row).\n\n")
    if not rows:
        out.append("NO DATA YET.\n\n")
        return None
    A = pd.DataFrame(rows)
    save(A, "e9_arms")
    S = pd.DataFrame(sumrows)
    save(S, "e9_main_cause")
    out.append(md(A))
    out.append("### Preregistered reading: a component is the main cause of the E3 gap on a path if `(median q_arm - 1) >= 0.6 x (median q_FAST - 1)`; the feedback of the accumulated frame is a main cause if `(q_FAST - q_A4) >= 0.6 x (q_FAST - 1)`\n\n" + md(S))
    return S


def main():
    out = ["# CODEC_RESULTS.md: E7 codec floor, E8 autoregression control, E9 closed loop ablation (branch exp/codec-control)\n\nCriteria: `docs/PREREG_CODEC.md` (commit 4db2f87, amendment 1 appended before any job was submitted). All tables are generated from run directories by `scripts/codec_report.py`; CSVs are in `docs/codec_csv/`. The paper is not edited. No push.\n\n"]
    B, lines = e78_tables(out)
    e9_tables(out)
    if lines:
        out.append("## Codec share of flicker, one line per path (SD VAE round trip; codec flicker minus input flicker over B0 flicker minus input flicker)\n\n")
        T = pd.read_csv(CSV / "e7_flicker.csv")
        for label in E78:
            x = T[T.traj == label]
            if len(x):
                out.append("- **%s** (run `%s`): " % (label, x.run.iloc[0]) + "; ".join("%s R_codec = %s" % (r.seq.replace("codec_", ""), fmt(r.R_codec)) for r in x[x.seq.isin(CODECS)].itertuples()) + "; input flicker %s, B0 flicker %s.\n" % (fmt(x[x.seq == "input"].flicker_mean.iloc[0]), fmt(x[x.seq == "b0"].flicker_mean.iloc[0])))
        out.append("\n")
    tail = REPO / "scripts" / "codec_final_text.md"
    out.append(tail.read_text(encoding="utf-8") if tail.exists() else "")
    (REPO / "docs" / "CODEC_RESULTS.md").write_text("".join(out), encoding="utf-8")
    print("written", len("".join(out)))


if __name__ == "__main__":
    main()
